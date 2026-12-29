"""Record torchvision's Swin3D-T on three real clips: tokens after every block, the small windows in space and time, the sums behind
one example token, how far one token is felt, and the real answers when the windows stop shifting."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.video import MViT_V2_S_Weights, S3D_Weights, Swin3D_B_Weights, Swin3D_S_Weights, Swin3D_T_Weights, swin3d_t
from torchvision.models.video.swin_transformer import _compute_attention_mask_3d, _get_window_and_shift_size

from common import quantize, write_pack
from video_clips import CLIPS, frames

torch.set_num_threads(4)
W = Swin3D_T_Weights.KINETICS400_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "swin3d_t-7615ae03.pth" and file.exists(), "the weights must be on disk already"
net = swin3d_t(weights=W).eval()
names, prepare = W.meta["categories"], W.transforms()
T, RATE, STEPS, WIN, SHIFT = 32, 15, 16, (8, 7, 7), (4, 3, 3)  # frames and speed as in the library's own measurement
ROWS, TOP, ANSWERS, PLACES, ET = 8, 4, 8, 3, 8  # the example token stands in the middle, in step 9 of 16
stages = [m for m in net.features if isinstance(m, torch.nn.Sequential)]
merges = [m for m in net.features if not isinstance(m, torch.nn.Sequential)]
BLOCKS = [(s, b) for s, stage in enumerate(stages) for b in stage]
MODES = {"on": (1, 1), "space": (1, 0), "time": (0, 1), "none": (0, 0)}  # which shifts stay: (time, space)
place = lambda i, side: int((i + 0.5) / PLACES * side)


def setup(mode):
    t, s = MODES[mode]
    for i, (_, b) in enumerate(BLOCKS):
        odd = [j for st in stages for j, c in enumerate(st) if c is b][0] % 2
        b.attn.shift_size = [4 * t * odd, 3 * s * odd, 3 * s * odd]


def attention(a, x):
    """shifted_window_attention_3d, keeping only what the page shows. x is (T, H, W, C) and the sides are multiples of the window."""
    size, c = list(x.shape[:3]), x.shape[3]
    win, sh = _get_window_and_shift_size(a.shift_size.copy(), size, a.window_size.copy())
    n = [size[i] // win[i] for i in range(3)]
    cut = lambda y: torch.roll(y, [-s for s in sh], (0, 1, 2)).view(n[0], win[0], n[1], win[1], n[2], win[2], -1).permute(0, 2, 4, 1, 3, 5, 6).reshape(-1, win[0] * win[1] * win[2], y.shape[-1])
    join = lambda y: torch.roll(y.view(*n, *win, -1).permute(0, 3, 1, 4, 2, 5, 6).reshape(*size, -1), sh, (0, 1, 2))
    q, k, v = (cut(p).view(-1, 392, a.num_heads, c // a.num_heads).transpose(1, 2) for p in a.qkv(x).chunk(3, -1))
    pos = a.get_relative_position_bias(win)
    score = q @ k.transpose(-1, -2) * (c // a.num_heads) ** -0.5 + pos
    if sum(sh):
        score = score + _compute_attention_mask_3d(x, size, win, sh).unsqueeze(1)
    share = score.softmax(-1)
    mix = share @ v
    y = a.proj(join(mix.transpose(1, 2).reshape(-1, 392, c)))
    where = lambda p: ([(p[i] - sh[i]) % size[i] for i in range(3)])
    def slot(p):  # window and place in it of a token
        r = where(p)
        w, s = [r[i] // win[i] for i in range(3)], [r[i] % win[i] for i in range(3)]
        return (w[0] * n[1] + w[1]) * n[2] + w[2], (s[0] * win[1] + s[1]) * win[2] + s[2]
    def back(w, s):  # the other way round
        ws, ss = np.unravel_index(w, n), np.unravel_index(s, win)
        return [int((ws[i] * win[i] + ss[i] + sh[i]) % size[i]) for i in range(3)]
    # The full tables are large (hundreds of MB), so only the rows of the asked tokens are kept, as copies.
    looks = [slot([t, place(p // PLACES, size[1]), place(p % PLACES, size[1])]) for t in range(STEPS) for p in range(PLACES**2)]
    look = torch.stack([share[w, :, j].mean(0) for w, j in looks])
    w, me = slot([ET, place(1, size[1]), place(1, size[1])])
    one = {"q": q[w, :, me], "k": k[w], "v": v[w], "pos": pos[0][:, me], "score": score[w, :, me], "share": share[w, :, me], "mix": mix[w, :, me]}
    return {**{n: t.clone() for n, t in one.items()}, "look": look, "y": y, "slot": slot, "back": back, "w": w, "me": me, "shift": sh, "side": size[1]}


def run(x):
    """All values of the network for one clip (3, T, H, W)."""
    conv = net.patch_embed.proj(x[None])[0].permute(1, 2, 3, 0)
    y = tokens = net.patch_embed.norm(conv)
    recs, joined, i = [], [], 0
    for s, stage in enumerate(stages):
        for b in stage:
            r = attention(b.attn, b.norm1(y))
            mid = y + r["y"]
            hidden = F.gelu(b.mlp[0](b.norm2(mid)))
            change = b.mlp[3](hidden)
            y = r["out"] = mid + change
            h = place(1, r["side"])
            r.update({n: t[ET, h, h].clone() for n, t in (("mid", mid), ("hidden", hidden), ("mlp", change))})
            del r["y"]
            recs.append(r)
        if s < 3:
            m = merges[s]
            four = torch.cat([y[:, 0::2, 0::2], y[:, 1::2, 0::2], y[:, 0::2, 1::2], y[:, 1::2, 1::2]], -1)
            normed = m.norm(four)
            y = m.reduction(normed)
            joined.append((normed, y))
    return conv, tokens, recs, joined, net.norm(y).mean((0, 1, 2))


def grid(a, chans):
    """(chans, steps, side, side), at most 28 wide."""
    a = a[..., chans].permute(3, 0, 1, 2)
    return F.avg_pool2d(a, 2).numpy() if a.shape[-1] == 56 else a.numpy()


def top(parts, n=TOP):
    i = parts.abs().topk(n).indices
    return i.tolist(), (parts.sum() - parts[i].sum()).item()


def answers(x):
    p = net(x[None]).softmax(1)[0]
    k = p.topk(5)
    return p, [[i, round(v, 5)] for v, i in zip(k.values.tolist(), k.indices.tolist())]


def felt(x):
    """Which tokens change after each block when the pixels of the example token turn grey."""
    grey = x.clone()
    grey[:, ET * 2 : ET * 2 + 2, 112:116, 112:116] = 0
    seen = []
    hooks = [b.register_forward_hook(lambda _m, _i, o: seen.append(o[0].clone())) for _, b in BLOCKS]
    net(x[None]), net(grey[None])
    for h in hooks:
        h.remove()
    return [(a != b).any(-1) for a, b in zip(seen[:12], seen[12:])]


used = set()
with torch.no_grad():
    loaded, recs = {}, {}
    for key in CLIPS:
        clip, start = frames(key, T, RATE)
        x = prepare(clip)
        mean, std = torch.tensor(prepare.mean).view(3, 1, 1, 1), torch.tensor(prepare.std).view(3, 1, 1, 1)
        loaded[key] = ((x * std + mean).clamp(0, 1).permute(1, 0, 2, 3) * 255, x, start)
        recs[key] = run(x)
    vary = lambda maps, n: sum(F.normalize(m.flatten(0, -2).std(0), dim=0) for m in maps).topk(n).indices.sort().values.tolist()
    PATCH = vary([r[1] for r in recs.values()], ROWS)
    # The shortcuts keep the numbers of a token in place inside a stage, so one choice serves all its blocks.
    STAGE = [vary([r[2][i]["out"] for r in recs.values() for i in range(12) if BLOCKS[i][0] == s], ROWS) for s in range(4)]
    clips, reach = [], {}
    for key, (raw, x, start) in loaded.items():
        conv, tokens, bs, joined, last = recs[key]
        logits = net.head(last)
        assert torch.allclose(logits, net(x[None])[0], atol=2e-3), "the split-up run must equal the real model"
        probs = logits.softmax(0)
        classes = logits.topk(ANSWERS).indices.tolist()
        used.update(classes)
        small = F.adaptive_avg_pool2d(raw, 80).round().clamp(0, 255).to(torch.uint8)
        arrays = {"pixels": small.permute(0, 2, 3, 1).numpy(), "patch.map": quantize(grid(tokens, PATCH), symmetric=True)}
        # Patch: one number of the example token's first list, a 2 x 4 x 4 filter over three colours, then the layer norm.
        ch = PATCH[max(range(ROWS), key=lambda i: abs(tokens[ET, 28, 28, PATCH[i]].item()))]
        win = x[:, ET * 2 : ET * 2 + 2, 112:116, 112:116]
        proj, ln, z = net.patch_embed.proj, net.patch_embed.norm, conv[ET, 28, 28]
        part = win * proj.weight[ch]
        assert abs(part.sum().item() + proj.bias[ch].item() - z[ch].item()) < 1e-3
        slope = (ln.weight[ch] / torch.sqrt(z.var(unbiased=False) + ln.eps)).item()
        shift = (ln.bias[ch] - z.mean() * slope).item()
        co, fr = divmod(part.sum((2, 3)).abs().argmax().item(), 2)
        arrays["patch.sums"] = part.sum((2, 3)).numpy()  # (colour, frame)
        arrays["patch.values"], arrays["patch.weights"] = win[co, fr].numpy(), proj.weight[ch, co, fr].numpy()
        patch = {"map": ch, "color": co, "part": fr, "bias": proj.bias[ch].item(), "sum": z[ch].item(), "slope": slope, "shift": shift, "value": tokens[ET, 28, 28, ch].item()}
        assert abs(patch["sum"] * slope + shift - patch["value"]) < 1e-3
        examples = []
        for i, r in enumerate(bs):
            s, b = BLOCKS[i]
            side, c, heads = r["side"], r["out"].shape[-1], b.attn.num_heads
            arrays[f"b{i}.out"] = quantize(grid(r["out"], STAGE[s]), symmetric=True)
            # Shares of 9 places in all 16 steps, over the 8 x 7 x 7 places of their window. Mean of the heads.
            look = r["look"]
            peak = look.amax(1)
            arrays[f"b{i}.look"] = ((look / peak[:, None]) * 255).round().to(torch.uint8).numpy().reshape(STEPS, PLACES**2, 392)
            arrays[f"b{i}.peak"] = peak.reshape(STEPS, -1).numpy()
            # One example token, step by step, in the head with its largest share.
            at = [ET, place(1, side), place(1, side)]
            w, me = r["w"], r["me"]
            assert r["slot"](at) == (w, me) and r["back"](w, me) == at
            head = r["share"].amax(1).argmax().item()
            row, qv, v = r["share"][head], r["q"][head], r["v"][head]
            kk = row.argmax().item()
            kv = r["k"][head, kk]
            prod = qv * kv
            chans, rest = top(prod)
            score, pos = r["score"][head, kk].item(), r["pos"][head, kk].item()
            assert abs(prod.sum().item() / 32**0.5 + pos - score) < 2e-3 and c // heads == 32
            e = r["mix"][head].abs().argmax().item()
            keys, mrest = top(row * v[:, e])
            d = max(STAGE[s], key=lambda j: abs(r["mlp"][j].item()))
            lin = b.mlp[3]
            hs, hrest = top(r["hidden"] * lin.weight[d])
            examples.append({
                "head": head, "key": r["back"](w, kk),
                "match": {"chans": chans, "q": qv[chans].tolist(), "k": kv[chans].tolist(), "rest": rest, "sum": prod.sum().item(), "pos": pos, "score": score, "expSum": r["score"][head].double().exp().sum().item(), "share": row[kk].item()},
                "mix": {"chan": e, "keys": [r["back"](w, k) for k in keys], "shares": row[keys].tolist(), "values": v[keys, e].tolist(), "rest": mrest, "value": r["mix"][head, e].item()},
                "mlp": {"chan": d, "hidden": hs, "values": r["hidden"][hs].tolist(), "weights": lin.weight[d, hs].tolist(), "rest": hrest, "bias": lin.bias[d].item(), "sum": r["mlp"][d].item(), "before": r["mid"][d].item(), "value": r["out"][tuple(at)][d].item()},
            })
        # Merging: four neighbours are joined, normed, and mixed into a list twice as long.
        merged = []
        for s, (normed, y) in enumerate(joined):
            h = place(1, y.shape[1])
            d = max(STAGE[s + 1], key=lambda j: abs(y[ET, h, h, j].item()))
            part = (normed[ET, h, h] * merges[s].reduction.weight[d]).view(4, -1)
            assert abs(part.sum().item() - y[ET, h, h, d].item()) < 1e-3
            best = part.abs().argmax(1)
            merged.append({"chan": d, "sums": part.sum(1).tolist(), "nums": best.tolist(), "values": [normed[ET, h, h].view(4, -1)[j, n].item() for j, n in enumerate(best)], "weights": [merges[s].reduction.weight[d].view(4, -1)[j, n].item() for j, n in enumerate(best)], "value": y[ET, h, h, d].item()})
        why = []
        for k in classes:
            part = last * net.head.weight[k]
            best = part.topk(8).indices
            why.append({"channels": best.tolist(), "average": last[best].tolist(), "weight": net.head.weight[k][best].tolist(), "rest": (part.sum() - part[best].sum()).item(), "bias": net.head.bias[k].item(), "score": logits[k].item()})
        runs = {}
        for mode in MODES:
            setup(mode)
            p, b = answers(x)
            used.update(i for i, _ in b)
            runs[mode] = {"probs": [round(v, 6) for v in p[classes].tolist()], "best": b}
            if mode in ("on", "none"):
                f = felt(x)
                reach[mode] = [a | b for a, b in zip(reach[mode], f)] if mode in reach else f
        setup("on")
        write_pack("swin3d", key, arrays, {"classes": classes, "probs": [round(v, 6) for v in probs[classes].tolist()], "expSum": logits.double().exp().sum().item(), "why": why, "patch": patch, "examples": examples, "merged": merged, "runs": runs})
        clips.append({"id": key, "start": round(start, 2), **CLIPS[key]})
        print(key, {m: [(names[i], v) for i, v in r["best"][:3]] + [r["probs"][0]] for m, r in runs.items()})
    blocks = [{"side": r["side"], "dim": r["out"].shape[-1], "heads": b.attn.num_heads, "stage": s, "shift": r["shift"]} for (s, b), r in zip(BLOCKS, recs["horse-1"][2])]
    print({m: [round(f.float().mean().item(), 4) for f in v] for m, v in reach.items()}, blocks, sep="\n")
    compare = []
    for name, w, n, page in (("Video Swin T", W, 32, "swin3d"), ("Video Swin S", Swin3D_S_Weights.KINETICS400_V1, 32, ""), ("Video Swin B", Swin3D_B_Weights.KINETICS400_V1, 32, ""), ("MViT V2 S", MViT_V2_S_Weights.KINETICS400_V1, 16, "mvit"), ("S3D", S3D_Weights.KINETICS400_V1, 128, "s3d")):
        q = w.meta["_metrics"]["Kinetics-400"]
        compare.append({"name": name, "params": w.meta["num_params"], "ops": w.meta["_ops"], "top1": q["acc@1"], "top5": q["acc@5"], "frames": n, "page": page})
    arrays = {"thumbs": np.stack([F.adaptive_avg_pool2d(loaded[k][0][T // 2 : T // 2 + 1], 56)[0].round().permute(1, 2, 0).numpy().astype(np.uint8) for k in CLIPS])}
    for m, v in reach.items():
        arrays[f"reach.{m}"] = np.packbits(np.concatenate([f.numpy().ravel() for f in v]))
    write_pack("swin3d", "model", arrays, {"clips": clips, "names": {i: names[i] for i in sorted(used)}, "patch": PATCH, "stage": STAGE, "blocks": blocks, "compare": compare, "rate": RATE, "weights": str(W), "torch": torch.__version__})
