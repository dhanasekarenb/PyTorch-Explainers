"""Record torchvision's R(2+1)D-18 on three real clips: every block's space and time step, the sums behind the drawn maps, and the
real answers when the clip is frozen, played backwards or shuffled."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.video import MC3_18_Weights, R2Plus1D_18_Weights, R3D_18_Weights, mc3_18, r2plus1d_18, r3d_18

from common import quantize, write_pack
from video_clips import CLIPS, frames

torch.set_num_threads(4)
W = R2Plus1D_18_Weights.KINETICS400_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "r2plus1d_18-91a641e6.pth" and file.exists(), "the weights must be on disk already"
net = r2plus1d_18(weights=W).eval()
names, prepare = W.meta["categories"], W.transforms()
T, RATE = 16, 15.0  # as in the library's own measurement
ROWS, TOP, ANSWERS = 8, 4, 8
BLOCKS = [(s, i, getattr(net, f"layer{s}")[i]) for s in range(1, 5) for i in range(2)]


def pixels(clip):
    """The transform without its last step, as bytes. Rounding to bytes happens in the library's transform too."""
    v = F.interpolate(clip.float(), size=(128, 171), mode="bilinear", align_corners=False).round().clamp(0, 255)
    t, l = round((128 - 112) / 2), round((171 - 112) / 2)
    return v[:, :, t : t + 112, l : l + 112].to(torch.uint8)


def halves(conv, x):
    """One (2+1)D step: raw space sums, after norm and ReLU, raw time sums."""
    z = conv[0](x)
    mid = F.relu(conv[1](z))
    return z, mid, conv[3](mid)


def block(b, x):
    a = halves(b.conv1[0], x)
    y = F.relu(b.conv1[1](a[2]))
    c = halves(b.conv2[0], y)
    change = b.conv2[1](c[2])
    skip = x if b.downsample is None else b.downsample(x)
    return {"in": x, "h1": a, "y": y, "h2": c, "change": change, "skip": skip, "out": F.relu(skip + change)}


def run(x, record=None):
    st = net.stem
    z1 = st[0](x)
    m = F.relu(st[1](z1))
    z2 = st[3](m)
    x = F.relu(st[4](z2))
    if record is not None:
        record.update(stem=(z1, m, z2, x), blocks=[])
    for _, _, b in BLOCKS:
        r = block(b, x)
        x = r["out"]
        if record is not None:
            record["blocks"].append(r)
    return x


def line(bn, c):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = (bn.weight[c] / torch.sqrt(bn.running_var[c] + bn.eps)).item()
    return slope, (bn.bias[c] - bn.running_mean[c] * slope).item()


def time_sum(conv, bn, mid, z, c, t, y, x, relu):
    """Sum of time map c at one cell: [t, y, x, sum, slope, shift, value, rest], then for the strongest input maps: map, 3 values, 3 weights."""
    s = conv.stride[0]
    v = F.pad(mid[0, :, :, y, x], (1, 1))[:, t * s : t * s + 3]
    w = conv.weight[c, :, :, 0, 0]
    part = (v * w).sum(1)
    total, (slope, shift) = part.sum().item(), line(bn, c)
    assert abs(total - z[0, c, t, y, x].item()) < 1e-3
    top = part.abs().topk(TOP).indices
    value = total * slope + shift
    row = [t, y, x, total, slope, shift, max(0, value) if relu else value, (part.sum() - part[top].sum()).item()]
    for m in top.tolist():
        row += [m, *v[m].tolist(), *w[m].tolist()]
    m = top[0].item()
    k = max((j for j in range(3) if 0 <= t * s - 1 + j < mid.shape[2]), key=lambda j: abs((v[m, j] * w[m, j]).item()))
    return row, m, t * s - 1 + k


def space_sum(conv, bn, x_in, z, m, t, y, x):
    """Sum of space map m at one cell: [t, y, x, sum, slope, shift, value, rest, strongest input map, 9 values, 9 weights]."""
    s = conv.stride[1]
    v = F.pad(x_in[0, :, t], (1, 1, 1, 1))[:, y * s : y * s + 3, x * s : x * s + 3]
    part = v * conv.weight[m, :, 0]
    total, (slope, shift) = part.sum().item(), line(bn, m)
    assert abs(total - z[0, m, t, y, x].item()) < 1e-3
    i = part.sum((1, 2)).abs().argmax().item()
    return [t, y, x, total, slope, shift, max(0, total * slope + shift), total - part[i].sum().item(), i, *v[i].flatten().tolist(), *conv.weight[m, i, 0].flatten().tolist()]


def small(maps):
    """Drawn maps, at most 28 cells wide. (N, T, H, W)"""
    return F.avg_pool2d(maps, 2) if maps.shape[-1] == 56 else maps


def answers(x):
    p = net(x[None]).softmax(1)[0]
    k = p.topk(5)
    return p, [[i, round(v, 5)] for v, i in zip(k.values.tolist(), k.indices.tolist())]


used = set()
with torch.no_grad():
    loaded, recs, feats = {}, {}, {}
    for key in CLIPS:
        clip, start = frames(key, T, RATE)
        px = pixels(clip)
        x = prepare(clip)
        mine = (px.float() / 255 - torch.tensor(prepare.mean)[:, None, None]) / torch.tensor(prepare.std)[:, None, None]
        assert (mine.permute(1, 0, 2, 3) - x).abs().max() < 0.03, "the shown pixels must be the model's input"
        x = mine.permute(1, 0, 2, 3)  # so that the browser's own first layer starts from exactly the same numbers
        loaded[key] = (px, x, start)
        recs[key] = {}
        feats[key] = run(x[None], recs[key])
    varied = lambda maps, n: sorted(sum(F.normalize(m.std((1, 2, 3)), dim=0) for m in maps).topk(n).indices.tolist())
    # In the stem, prefer maps whose time weights differ over the three steps: they react to motion.
    tw = net.stem[3].weight[:, :, :, 0, 0]
    moving = (tw - tw.mean(2, keepdim=True)).norm(dim=(1, 2)) / tw.norm(dim=(1, 2))
    score = sum(F.normalize(r["stem"][3][0].std((1, 2, 3)), dim=0) for r in recs.values()) * moving
    STEM = sorted(score.topk(ROWS).indices.tolist())
    STEM_MID, seen = [], set()
    for c in STEM:
        m = next(i for i in tw[c].norm(dim=1).argsort(descending=True).tolist() if i not in seen)
        seen.add(m)
        STEM_MID.append(m)
    STAGE = [varied([r["blocks"][i][k][0] for r in recs.values() for i in (2 * s, 2 * s + 1) for k in ("out",)], ROWS) for s in range(4)]
    FIRST = [varied([r["blocks"][i]["y"][0] for r in recs.values()], ROWS) for i in range(8)]
    clips = []
    for key, (px, x, start) in loaded.items():
        rec, feat = recs[key], feats[key]
        pooled = feat.mean((2, 3, 4))[0]
        logits = net.fc(pooled[None])
        assert torch.allclose(logits, net(x[None]), atol=1e-4), "the split-up run must equal the real model"
        probs = logits.softmax(1)[0]
        classes = logits[0].topk(ANSWERS).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px.permute(0, 2, 3, 1).numpy()}
        for i, (s, _, b) in enumerate(BLOCKS):
            r = rec["blocks"][i]
            for h, (conv, bn, inp, half, chans, relu) in enumerate(((b.conv1[0], b.conv1[1], r["in"], r["h1"], FIRST[i], True), (b.conv2[0], b.conv2[1], r["y"], r["h2"], STAGE[s - 1], False))):
                z, mid, zt = half
                after = r["y"] if h == 0 else r["change"]
                times, spaces, mids = [], [], []
                for c in chans:
                    big = after[0, c] if relu else after[0, c].abs()
                    at = np.unravel_index(big.argmax().item(), big.shape)
                    row, m, t0 = time_sum(conv[3], bn, mid, zt, c, *map(int, at), relu)
                    times.append(row)
                    spaces.append(space_sum(conv[0], conv[1], inp, z, m, t0, int(at[1]), int(at[2])))
                    mids.append(m)
                    assert abs(spaces[-1][6] - row[9 + t0 - (int(at[0]) * conv[3].stride[0] - 1)]) < 1e-3, "both cards must show the same value"
                arrays[f"b{i}.space{h}"] = quantize(small(mid[0, mids]).numpy())
                arrays[f"b{i}.time{h}"] = quantize(small(after[0, chans]).numpy(), symmetric=h == 1)
                arrays[f"b{i}.t{h}"], arrays[f"b{i}.s{h}"] = np.array(times, np.float32), np.array(spaces, np.float32)
            arrays[f"b{i}.out"] = quantize(small(r["out"][0, STAGE[s - 1]]).numpy())
            # The shortcut at the cell the second time card explains: input, change, result.
            adds = [[r[k][0, c, int(q[0]), int(q[1]), int(q[2])].item() for k in ("skip", "change", "out")] for c, q in zip(STAGE[s - 1], arrays[f"b{i}.t1"])]
            arrays[f"b{i}.add"] = np.array(adds, np.float32)
        why = []
        for j, k in enumerate(classes):
            part = pooled * net.fc.weight[k]
            best = part.topk(ROWS).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": net.fc.weight[k][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": net.fc.bias[k].item(), "score": logits[0, k].item()})
            arrays[f"why{j}"] = quantize(feat[0, best].numpy(), bits=16)
        arrays["average"] = pooled[STAGE[3]].numpy()
        # The experiment: the same frames in another order, and one frame repeated.
        freeze = [answers(x[:, t : t + 1].repeat(1, T, 1, 1)) for t in range(T)]
        orders = [list(range(T))[::-1]] + [torch.randperm(T, generator=torch.Generator().manual_seed(s)).tolist() for s in range(5)]
        order_runs = [answers(x[:, o]) for o in orders]
        pack = lambda rs: [{"probs": [round(v, 6) for v in p[classes].tolist()], "best": b} for p, b in rs]
        for _, b in [*freeze, *order_runs]:
            used.update(i for i, _ in b)
        z1, m, z2, y = rec["stem"]
        arrays["ref.space"] = m[0, STEM_MID][:, ::5, ::9, ::9].numpy()
        arrays["ref.time"] = y[0, STEM][:, ::5, ::9, ::9].numpy()
        write_pack("video-resnet", key, arrays, {"classes": classes, "probs": [round(v, 6) for v in probs[classes].tolist()], "expSum": logits.double().exp().sum().item(), "why": why,
            "freeze": pack(freeze), "reverse": pack(order_runs[:1])[0], "shuffle": [{**r, "order": o} for r, o in zip(pack(order_runs[1:]), orders[1:])]})
        clips.append({"id": key, "start": round(start, 2), **CLIPS[key]})
        print(key, [(names[c], round(probs[c].item(), 3)) for c in classes[:3]])
        print("  freeze", [(names[b[0][0]], round(b[0][1], 2)) for _, b in freeze])
        print("  reverse, shuffles", [(names[b[0][0]], round(b[0][1], 2)) for _, b in order_runs])

    compare = []
    for name, w, make in (("R(2+1)D", W, r2plus1d_18), ("R3D", R3D_18_Weights.KINETICS400_V1, r3d_18), ("MC3", MC3_18_Weights.KINETICS400_V1, mc3_18)):
        with torch.device("meta"):
            params = sum(p.numel() for p in make().parameters())
        assert params == w.meta["num_params"]
        q = w.meta["_metrics"]["Kinetics-400"]
        compare.append({"name": name, "params": params, "ops": w.meta["_ops"], "top1": q["acc@1"], "top5": q["acc@5"]})
    blocks = []
    for s, i, b in BLOCKS:
        r = recs["horse-1"]["blocks"][len(blocks)]
        blocks.append({"name": f"{s}.{i + 1}", "stage": s, "steps": r["out"].shape[2], "side": r["out"].shape[3], "inSteps": r["in"].shape[2], "inSide": r["in"].shape[3],
                       "in": b.conv1[0][0].in_channels, "mid": b.conv1[0][0].out_channels, "mid2": b.conv2[0][0].out_channels, "out": b.conv1[0][3].out_channels, "stride": b.conv1[0][3].stride[0],
                       "split": sum(c[k].weight.numel() for c in (b.conv1[0], b.conv2[0]) for k in (0, 3)), "projection": b.downsample is not None})
    st = net.stem
    print(STEM, STEM_MID, blocks, compare, sep="\n")
    thumbs = np.stack([F.avg_pool2d(loaded[k][0][T // 2].float()[None], 2)[0].round().permute(1, 2, 0).numpy().astype(np.uint8) for k in CLIPS])
    write_pack("video-resnet", "model", {"thumbs": thumbs, "stem.space": st[0].weight[:, :, 0].numpy(), "stem.time": st[3].weight[:, :, :, 0, 0].numpy(),
        "stem.line0": np.array([line(st[1], c) for c in range(45)], np.float32), "stem.line1": np.array([line(st[4], c) for c in range(64)], np.float32)},
        {"clips": clips, "names": {i: names[i] for i in sorted(used)}, "stem": STEM, "stemMid": STEM_MID, "stage": STAGE, "first": FIRST, "blocks": blocks, "compare": compare,
         "mean": prepare.mean, "std": prepare.std, "rate": RATE, "frames": T, "weights": str(W), "torch": torch.__version__})
