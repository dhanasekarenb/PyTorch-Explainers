"""Record torchvision's MViT V2-S on three real clips: tokens after every block, queries, keys and values, who looks where, the sums
behind one example token, and the real answers when the most or least looked-at parts of the clip are covered."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.video import MViT_V1_B_Weights, MViT_V2_S_Weights, Swin3D_T_Weights, mvit_v2_s
from torchvision.models.video.mvit import _add_rel_pos

from common import quantize, write_pack
from video_clips import CLIPS, frames

torch.set_num_threads(4)
W = MViT_V2_S_Weights.KINETICS400_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "mvit_v2_s-ae3be167.pth" and file.exists(), "the weights must be on disk already"
net = mvit_v2_s(weights=W).eval()
names, prepare = W.meta["categories"], W.transforms()
T, RATE, STEPS, KEY = 16, 7.5, 8, 7  # as in the library's own measurement; shares are drawn on 8 x 7 x 7 places
ROWS, TOP, ANSWERS, PLACES = 8, 4, 8, 5
COVER = [39, 98, 196]  # about 10%, 25% and 50% of the 392 places


def attention(a, x, thw):
    """MultiscaleAttention.forward with everything kept."""
    B, N, _ = x.shape
    q0, k0, v0 = a.qkv(x).reshape(B, N, 3, a.num_heads, a.head_dim).transpose(1, 3).unbind(dim=2)
    k, kt = a.pool_k(k0, thw)
    v = a.pool_v(v0, thw)[0]
    q, qt = a.pool_q(q0, thw)
    dot = (a.scaler * q) @ k.transpose(2, 3)
    score = _add_rel_pos(dot.clone(), q, qt, kt, a.rel_pos_h, a.rel_pos_w, a.rel_pos_t)
    share = score.softmax(-1)
    mix = share @ v
    out = mix.clone()
    out[:, :, 1:] += q[:, :, 1:]
    y = a.project(out.transpose(1, 2).reshape(B, -1, a.output_dim))
    return {"k0": k0, "q": q, "k": k, "v": v, "dot": dot, "score": score, "share": share, "mix": mix, "head": out, "y": y, "thw": qt, "keys": kt, "from": thw}


def block(b, x, thw):
    n = b.norm1(x)
    r = attention(b.attn, n, thw)
    skip = x if b.project is None else b.project(n)
    if b.pool_skip is not None:
        skip = b.pool_skip(skip, thw)[0]
    mid = skip + r["y"]
    n2 = b.norm2(mid)
    hidden = F.gelu(b.mlp[0](n2))
    m = b.mlp[3](hidden)
    r.update(mid=mid, hidden=hidden, mlp=m, out=mid + m)
    return r


def run(x):
    p = net.conv_proj(x)
    y = net.pos_encoding(p.flatten(2).transpose(1, 2))
    thw, recs = (STEPS, 56, 56), []
    for b in net.blocks:
        r = block(b, y, thw)
        y, thw = r["out"], r["thw"]
        recs.append({k: v for k, v in r.items()})
    last = net.norm(y)[0, 0]
    return p, recs, last


def grid(tokens, thw, chans):
    """(chans, steps, side, side) of a token list without its class token, at most 28 wide."""
    a = tokens[1:, chans].T.reshape(len(chans), *thw)
    return F.avg_pool2d(a, 2).numpy() if thw[1] == 56 else a.numpy()


def coarse(share, keys):
    """Shares on 8 x 7 x 7 places. Where there are 14 x 14 keys in a step, four neighbours are added up."""
    a = share.reshape(-1, *keys)
    return F.avg_pool2d(a, 2) * 4 if keys[1] == 14 else a


def place(i, side):
    """Token row or column under the i-th of five places."""
    return int((i + 0.5) / PLACES * side)


def token(t, r, c, side):
    return 1 + (t * side + place(r, side)) * side + place(c, side)


def answers(x):
    p = net(x[None]).softmax(1)[0]
    k = p.topk(5)
    return p, [[i, round(v, 5)] for v, i in zip(k.values.tolist(), k.indices.tolist())]


def top(parts, n=TOP):
    i = parts.abs().topk(n).indices
    return i.tolist(), (parts.sum() - parts[i].sum()).item()


used = set()
with torch.no_grad():
    loaded, recs = {}, {}
    for key in CLIPS:
        clip, start = frames(key, T, RATE)
        x = prepare(clip)
        raw = (x.permute(1, 0, 2, 3) * prepare.std[0] + prepare.mean[0]).clamp(0, 1) * 255
        loaded[key] = (raw, x, start)
        recs[key] = run(x[None])
    vary = lambda maps, n: sum(F.normalize(m.std(0), dim=0) for m in maps).topk(n).indices.sort().values.tolist()
    STAGE_OF = [0 if b.attn.output_dim == 96 else 1 if b.attn.output_dim == 192 else 2 if b.attn.output_dim == 384 else 3 for b in net.blocks]
    PATCH = vary([r[0][0].flatten(1).T for r in recs.values()], ROWS)
    # The shortcuts keep the numbers of a token in place inside a stage, so one choice serves all its blocks.
    STAGE = [vary([r[1][i]["out"][0, 1:] for r in recs.values() for i in range(16) if STAGE_OF[i] == s], ROWS) for s in range(4)]
    HEAD = [[vary([r[1][i][n][0, 0, 1:] for r in recs.values()], 2) for n in "qkv"] for i in range(16)]
    clips = []
    for key, (raw, x, start) in loaded.items():
        patch, bs, last = recs[key]
        logits = net.head[1](last)
        assert torch.allclose(logits, net(x[None])[0], atol=2e-3), "the split-up run must equal the real model"
        probs = logits.softmax(0)
        classes = logits.topk(ANSWERS).indices.tolist()
        used.update(classes)
        small = F.adaptive_avg_pool2d(raw, 96).round().clamp(0, 255).to(torch.uint8)
        arrays = {"pixels": small.permute(0, 2, 3, 1).numpy(), "patch.map": quantize(F.avg_pool2d(patch[0, PATCH], 2).numpy(), symmetric=True)}
        final = coarse(bs[15]["share"][0, :, 0, 1:], bs[15]["keys"]).mean(0)
        # The example token: the middle of the picture, in the fifth step of eight. The same for every clip.
        et, er, ec = 4, 2, 2
        examples = []
        # Patch: one number of the example token's first list. The 3 x 7 x 7 filter, by frame and colour.
        tr, tc = place(er, 56), place(ec, 56)
        ch = PATCH[max(range(ROWS), key=lambda i: abs(patch[0, PATCH[i], et, tr, tc].item()))]
        win = F.pad(x, (3, 3, 3, 3, 1, 1))[:, et * 2 : et * 2 + 3, tr * 4 : tr * 4 + 7, tc * 4 : tc * 4 + 7]
        part = win * net.conv_proj.weight[ch]
        bias = net.conv_proj.bias[ch].item()
        assert abs(part.sum().item() + bias - patch[0, ch, et, tr, tc].item()) < 1e-3
        fr = part.sum((0, 2, 3)).abs().argmax().item()
        co = part[:, fr].sum((1, 2)).abs().argmax().item()
        arrays["patch.sums"] = part.sum((2, 3)).numpy()  # (colour, frame)
        arrays["patch.values"], arrays["patch.weights"] = win[co, fr].numpy(), net.conv_proj.weight[ch, co, fr].numpy()
        example_patch = {"map": ch, "row": tr, "col": tc, "frame": et * 2 - 1 + fr, "part": fr, "color": co, "bias": bias, "value": patch[0, ch, et, tr, tc].item()}
        for i, r in enumerate(bs):
            b, a, thw, old = net.blocks[i], net.blocks[i].attn, r["thw"], r["from"]
            side = thw[1]
            arrays[f"b{i}.out"] = quantize(grid(r["out"][0], thw, STAGE[STAGE_OF[i]]), symmetric=True)
            for j, n in enumerate("qkv"):
                arrays[f"b{i}.{n}"] = quantize(grid(r[n][0, 0], thw if n == "q" else r["keys"], HEAD[i][j]), symmetric=True)
            share, ks = r["share"][0], r["keys"][1]
            arrays[f"b{i}.class"] = quantize(coarse(share[:, 0, 1:], r["keys"]).numpy(), bits=16)
            q = [token(t, y, z, side) for t in range(STEPS) for y in range(PLACES) for z in range(PLACES)]
            look = coarse(share[:, q, 1:].mean(0), r["keys"]).reshape(len(q), -1)
            peak = look.amax(1)
            arrays[f"b{i}.look"] = ((look / peak[:, None]) * 255).round().to(torch.uint8).numpy().reshape(STEPS, PLACES * PLACES, STEPS * KEY * KEY)
            arrays[f"b{i}.peak"] = peak.reshape(STEPS, -1).numpy()
            # One example token, step by step. The head is the one with the largest share on a place.
            me = token(et, er, ec, side)
            head = share[:, me, 1:].amax(1).argmax().item()
            kk = 1 + share[head, me, 1:].argmax().item()
            qv, kv = r["q"][0, head, me], r["k"][0, head, kk]
            prod = qv * kv
            chans, rest = top(prod)
            zero = lambda p: torch.zeros_like(p)
            pos = []
            for keep in range(3):
                tables = [p if j == keep else zero(p) for j, p in enumerate((a.rel_pos_h, a.rel_pos_w, a.rel_pos_t))]
                pos.append(_add_rel_pos(torch.zeros(1, 1, r["q"].shape[2], 1 + STEPS * ks * ks), r["q"][:, head : head + 1], thw, r["keys"], *tables)[0, 0, me, kk].item())
            score = r["score"][0, head, me, kk].item()
            assert abs(prod.sum().item() * a.scaler + sum(pos) - score) < 2e-3
            exp_sum = r["score"][0, head, me].double().exp().sum().item()
            # Pooling: the strongest number of that key, before layer norm, from 27 tokens.
            d = chans[0]
            p = a.pool_k.pool
            full = r["k0"][0, head, 1:, d].reshape(old)
            s = p.stride[1]
            kt, ky, kx = np.unravel_index(kk - 1, r["keys"])
            w27 = F.pad(full, (1, 1, 1, 1, 1, 1))[kt : kt + 3, ky * s : ky * s + 3, kx * s : kx * s + 3]
            z = p(r["k0"][0, head, 1:].T.reshape(1, a.head_dim, *old))[0, :, kt, ky, kx]
            assert abs((w27 * p.weight[d, 0]).sum().item() - z[d].item()) < 1e-3
            ln = a.pool_k.norm_act[0]
            slope = (ln.weight[d] / torch.sqrt(z.var(unbiased=False) + ln.eps)).item()
            shift = (ln.bias[d] - z.mean() * slope).item()
            assert abs(z[d].item() * slope + shift - kv[d].item()) < 1e-3
            # Mixing: one number of the new list, the shares times the values.
            res = r["head"][0, head, me]
            e = res.abs().argmax().item()
            each = share[head, me] * r["v"][0, head, :, e]
            keys, mrest = top(each)
            # The small network behind it, for one of the drawn numbers.
            c = max(STAGE[STAGE_OF[i]], key=lambda j: abs(r["mlp"][0, me, j].item()))
            lin = b.mlp[3]
            hid = r["hidden"][0, me] * lin.weight[c]
            hs, hrest = top(hid)
            examples.append({
                "head": head, "key": kk, "keySide": ks, "side": side, "from": old[1], "stride": s,
                "pool": {"chan": d, "sum": z[d].item(), "slope": slope, "shift": shift, "value": kv[d].item()},
                "match": {"chans": chans, "q": qv[chans].tolist(), "k": kv[chans].tolist(), "rest": rest, "sum": prod.sum().item(), "pos": pos, "score": score, "expSum": exp_sum, "share": share[head, me, kk].item()},
                "mix": {"chan": e, "keys": keys, "shares": share[head, me][keys].tolist(), "values": r["v"][0, head, keys, e].tolist(), "rest": mrest, "sum": r["mix"][0, head, me, e].item(), "own": qv[e].item(), "value": res[e].item()},
                "mlp": {"chan": c, "hidden": hs, "values": r["hidden"][0, me, hs].tolist(), "weights": lin.weight[c, hs].tolist(), "rest": hrest, "bias": lin.bias[c].item(), "sum": r["mlp"][0, me, c].item(), "before": r["mid"][0, me, c].item(), "value": r["out"][0, me, c].item()},
            })
            arrays[f"b{i}.pool27"] = np.stack([w27.numpy(), p.weight[d, 0].numpy()])
        fc = net.head[1]
        why = []
        for k in classes:
            part = last * fc.weight[k]
            best = part.topk(8).indices
            why.append({"channels": best.tolist(), "average": last[best].tolist(), "weight": fc.weight[k][best].tolist(), "rest": (part.sum() - part[best].sum()).item(), "bias": fc.bias[k].item(), "score": logits[k].item()})
        # The experiment: cover places of the clip with grey, those the class token looks at most or least.
        order = final.flatten().argsort(descending=True)
        arrays["order"] = order.numpy().astype(np.uint16)
        def cover(ids):
            keep = torch.ones(STEPS * KEY * KEY)
            keep[ids] = 0
            m = keep.reshape(STEPS, 1, KEY, KEY).repeat_interleave(2, 0)
            return x * F.interpolate(m, scale_factor=32, mode="nearest").permute(1, 0, 2, 3)
        pack = lambda rs: [{"probs": [round(v, 6) for v in p[classes].tolist()], "best": b} for p, b in rs]
        most, least = [answers(cover(order[:n])) for n in COVER], [answers(cover(order[-n:])) for n in COVER]
        for _, b in [*most, *least]:
            used.update(i for i, _ in b)
        write_pack("mvit", key, arrays, {"classes": classes, "probs": [round(v, 6) for v in probs[classes].tolist()], "expSum": logits.double().exp().sum().item(), "why": why, "place": [et, er, ec], "patch": example_patch,
            "examples": examples, "most": pack(most), "least": pack(least), "covered": [sum(final.flatten()[order[:n]]).item() for n in COVER]})
        clips.append({"id": key, "start": round(start, 2), **CLIPS[key]})
        print(key, [(names[c], round(probs[c].item(), 3)) for c in classes[:4]], "place", et, er, ec)
        for n, rs in (("most", most), ("least", least)):
            print("  ", n, [(names[b[0][0]], round(b[0][1], 3), round(p[classes[0]].item(), 3)) for p, b in rs])
    blocks = []
    for i, (b, r) in enumerate(zip(net.blocks, recs["horse-1"][1])):
        blocks.append({"side": r["thw"][1], "from": r["from"][1], "keySide": r["keys"][1], "dim": b.attn.output_dim, "inDim": b.attn.embed_dim, "heads": b.attn.num_heads, "stage": STAGE_OF[i], "strideQ": b.attn.pool_q.pool.stride[1], "strideK": b.attn.pool_k.pool.stride[1]})
    compare = []
    for name, w, n, page in (("MViT V1 B", MViT_V1_B_Weights.KINETICS400_V1, 16, ""), ("MViT V2 S", W, 16, "mvit"), ("Video Swin T", Swin3D_T_Weights.KINETICS400_V1, 32, "swin3d")):
        q = w.meta["_metrics"]["Kinetics-400"]
        compare.append({"name": name, "params": w.meta["num_params"], "ops": w.meta["_ops"], "top1": q["acc@1"], "top5": q["acc@5"], "frames": n, "page": page})
    print(blocks, STAGE, sep="\n")
    thumbs = np.stack([F.adaptive_avg_pool2d(loaded[k][0][T // 2 : T // 2 + 1], 56)[0].round().permute(1, 2, 0).numpy().astype(np.uint8) for k in CLIPS])
    write_pack("mvit", "model", {"thumbs": thumbs}, {"clips": clips, "names": {i: names[i] for i in sorted(used)}, "patch": PATCH, "stage": STAGE, "head": HEAD, "blocks": blocks, "compare": compare, "cover": COVER,
        "rate": RATE, "weights": str(W), "torch": torch.__version__})
