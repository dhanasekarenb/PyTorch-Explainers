"""Record torchvision's S3D on three real clips: the four paths of every module, the sums behind the drawn maps, a score for every
moment, and the real answers when the network gets fewer frames."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.video import MViT_V2_S_Weights, R2Plus1D_18_Weights, S3D_Weights, Swin3D_T_Weights, s3d

from common import quantize, write_pack
from video_clips import CLIPS, frames

torch.set_num_threads(4)
W = S3D_Weights.KINETICS400_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "s3d-d76dad2f.pth" and file.exists(), "the weights must be on disk already"
net = s3d(weights=W).eval()
names, prepare = W.meta["categories"], W.transforms()
T, RATE = 64, 15.0  # the clips are too short for the 128 frames of the library's measurement
FILM = 16  # drawn moments: frames 2, 6, 10, ... of the 64
FRAME = torch.arange(FILM) * 4 + 2
ROWS, TOP, ANSWERS, PER = 10, 4, 8, [2, 4, 2, 2]
MODULES = {"3b": 5, "3c": 6, "4b": 8, "4c": 9, "4d": 10, "4e": 11, "4f": 12, "5b": 14, "5c": 15}
f = net.features


def steps(n):
    """Which of a layer's n steps in time belong to the 16 drawn moments."""
    return FRAME // (T // n) if n > 8 else torch.arange(8)


def line(bn, c):
    slope = (bn.weight[c] / torch.sqrt(bn.running_var[c] + bn.eps)).item()
    return slope, (bn.bias[c] - bn.running_mean[c] * slope).item()


def conv(layer, x):
    """Convolution, batch norm, ReLU: what the library calls Conv3dNormActivation."""
    z = layer[0](x)
    return z, F.relu(layer[1](z))


def window(x, at, kernel, stride, pad):
    """The input cells under a kernel, with zeros outside. (C, kt, ky, kx)"""
    p = F.pad(x[0], (pad[2], pad[2], pad[1], pad[1], pad[0], pad[0]))
    return p[(slice(None), *(slice(a * s, a * s + k) for a, s, k in zip(at, stride, kernel)))]


def explain(layer, x, z, c, at, top, used=()):
    """[t, y, x, sum, slope, shift, value, rest] and for the strongest input maps: map, values, weights. Also the map and cell the next card explains."""
    q = layer[0]
    v = window(x, at, q.kernel_size, q.stride, q.padding)
    part = v * q.weight[c]
    each = part.sum((1, 2, 3))
    total, (slope, shift) = each.sum().item(), line(layer[1], c)
    assert abs(total - z[(0, c, *at)].item()) < 1e-3
    best = each.abs().topk(min(top, len(each))).indices.tolist()
    if q.kernel_size[0] == 1:
        lead = best[0]
        if top == TOP:
            lead = next((m for m in best if m not in used), best[0])
    else:
        mid = q.kernel_size[0] // 2
        order = sorted(best, key=lambda m: -abs(part[m, mid].sum().item()))
        lead = next((m for m in order if m not in used), order[0])
    row = [*at, total, slope, shift, max(0, total * slope + shift), total - each[best].sum().item()]
    for m in best:
        row += [m, *v[m].flatten().tolist(), *q.weight[c, m].flatten().tolist()]
    here = part[lead].abs()
    if q.kernel_size[0] > 1:
        here = here[mid : mid + 1]
        off = [mid, 0, 0]
    else:
        _, i, j = np.unravel_index(here.argmax().item(), here.shape)
        off = [0, int(i), int(j)]
    return row, lead, tuple(a * s - p + o for a, s, p, o in zip(at, q.stride, q.padding, off))


def strongest(maps, c):
    """The largest value of a map at one of the drawn moments, away from the edges, where zeros from outside would take part."""
    t = steps(maps.shape[2])
    a = maps[0, c][t].clone()
    m = 1 if a.shape[-1] < 50 else 6
    a[[0, -1]] = a[:, :m] = a[:, -m:] = a[:, :, :m] = a[:, :, -m:] = -1
    i, y, x = np.unravel_index(a.argmax().item(), a.shape)
    return int(t[i]), int(y), int(x)


def drawn(maps, chans):
    """(N, moments, side, side), at most 28 cells wide."""
    a = maps[0, chans][:, steps(maps.shape[2])]
    return quantize(F.avg_pool2d(a, a.shape[-1] // 28).numpy() if a.shape[-1] > 28 else a.numpy())


def module(m, x):
    b0 = conv(m.branch0, x)
    out = {"in": x, "one0": b0}
    for k, b in ((1, m.branch1), (2, m.branch2)):
        one = conv(b[0], x)
        space = conv(b[1][0], one[1])
        out[f"one{k}"], out[f"space{k}"], out[f"time{k}"] = one, space, conv(b[1][1], space[1])
    pool = m.branch3[0](x)
    out["pool"], out["one3"] = pool, conv(m.branch3[1], pool)
    out["out"] = torch.cat([b0[1], out["time1"][1], out["time2"][1], out["one3"][1]], 1)
    return out


def run(x):
    r = {"x": x}
    r["space1"] = conv(f[0][0], x)
    r["time1"] = conv(f[0][1], r["space1"][1])
    r["pool1"] = f[1](r["time1"][1])
    r["one"] = conv(f[2], r["pool1"])
    r["space2"] = conv(f[3][0], r["one"][1])
    r["time2"] = conv(f[3][1], r["space2"][1])
    x = r["pool2"] = f[4](r["time2"][1])
    for n, i in MODULES.items():
        if i in (8, 14):
            x = r[f"pool{i}"] = f[i - 1](x)
        r[n] = module(f[i], x)
        x = r[n]["out"]
    return r


def answers(x):
    p = net(x[None]).softmax(1)[0]
    k = p.topk(5)
    return p, [[i, round(v, 5)] for v, i in zip(k.values.tolist(), k.indices.tolist())]


def pool_example(layer, x, c):
    """One maximum: [map, t, y, x, result, inputs...], outside cells are left out by the library, here -1."""
    k, s, p = ([v] * 3 if isinstance(v, int) else list(v) for v in (layer.kernel_size, layer.stride, layer.padding))
    y = layer(x)
    at = strongest(y, c)
    return [c, *at, y[(0, c, *at)].item(), *window(x + 1, at, k, s, p)[c].sub(1).flatten().tolist()]


used = set()
RUNS = {"all": list(range(64)), "mid32": list(range(16, 48)), "mid16": list(range(24, 40)), "every2": list(range(0, 64, 2)), "every4": list(range(0, 64, 4))}
with torch.no_grad():
    loaded, recs = {}, {}
    for key in CLIPS:
        clip, start = frames(key, T, RATE)
        x = prepare(clip)
        raw = (x.permute(1, 0, 2, 3) * torch.tensor(prepare.std)[:, None, None] + torch.tensor(prepare.mean)[:, None, None]).clamp(0, 1) * 255
        loaded[key] = (raw, x, start)
        recs[key] = run(x[None])
    # Maps that vary most away from their edges, so that every card has something to explain.
    inner = lambda m: m[0][:, 1:-1, (k := 1 if m.shape[-1] < 50 else 6) : -k, k:-k]
    varied = lambda maps, n: sum(F.normalize(inner(m).std((1, 2, 3)), dim=0) for m in maps).topk(n).indices.sort().values.tolist()
    tw = f[0][1][0].weight[:, :, :, 0, 0]
    moving = (tw - tw.mean(2, keepdim=True)).norm(dim=(1, 2)) / tw.norm(dim=(1, 2))
    TIME1 = (sum(F.normalize(inner(r["time1"][1]).std((1, 2, 3)), dim=0) for r in recs.values()) * moving).topk(ROWS).indices.sort().values.tolist()
    TIME2 = varied([r["time2"][1] for r in recs.values()], ROWS)
    BRANCH = {n: [varied([r[n][k][1] for r in recs.values()], PER[b]) for b, k in enumerate(("one0", "time1", "time2", "one3"))] for n in MODULES}

    def chain(plan, chans, x_of):
        """Follow a drawn map back through its layers. `plan` lists (name, layer, input, result) from last to first."""
        sums, maps, cells = {}, {}, None
        for i, (name, layer, inp, res, top) in enumerate(plan):
            used_, rows, lead, nxt = set(), [], [], []
            for j, c in enumerate(chans):
                at = strongest(res[1], c) if cells is None else cells[j]
                row, m, cell = explain(layer, inp, res[0], c, at, top, used_)
                used_.add(m)
                rows.append(row), lead.append(m), nxt.append(cell)
            sums[name], maps[name] = np.array(rows, np.float32), chans
            chans, cells = lead, nxt
        return sums, maps, chans, cells

    clips, info = [], {}
    for key, (raw, x, start) in loaded.items():
        r = recs[key]
        feat = r["5c"]["out"]
        pooled = net.avgpool(feat)[0, :, :, 0, 0]  # (1024, 7)
        fc = net.classifier[1]
        each = fc.weight[:, :, 0, 0, 0] @ pooled + fc.bias[:, None]  # (400, 7)
        logits = each.mean(1)
        assert torch.allclose(logits, net(x[None])[0], atol=1e-4), "the split-up run must equal the real model"
        probs = logits.softmax(0)
        classes = logits.topk(ANSWERS).indices.tolist()
        used.update(classes)
        small = F.adaptive_avg_pool2d(raw[FRAME], 96).round().clamp(0, 255).to(torch.uint8)
        arrays, shown = {"pixels": small.permute(0, 2, 3, 1).numpy()}, {}

        def save(prefix, sums, maps, res):
            for k in sums:
                arrays[f"{prefix}{k}.sum"] = sums[k]
                arrays[f"{prefix}{k}.map"] = drawn(res[k][1], maps[k])
                shown[f"{prefix}{k}"] = maps[k]

        s, m, _, _ = chain([("time1", f[0][1], r["space1"][1], r["time1"], TOP), ("space1", f[0][0], r["x"], r["space1"], 1)], TIME1, None)
        save("stem.", s, m, r)
        s, m, _, _ = chain([("time2", f[3][1], r["space2"][1], r["time2"], TOP), ("space2", f[3][0], r["one"][1], r["space2"], 1), ("one", f[2], r["pool1"], r["one"], TOP)], TIME2, None)
        save("stem.", s, m, r)
        for n, i in MODULES.items():
            q, mod = r[n], f[i]
            s, m, _, _ = chain([("one0", mod.branch0, q["in"], q["one0"], TOP)], BRANCH[n][0], None)
            save(f"{n}.", s, m, q)
            for k, b in ((1, mod.branch1), (2, mod.branch2)):
                s, m, _, _ = chain([(f"time{k}", b[1][1], q[f"space{k}"][1], q[f"time{k}"], TOP), (f"space{k}", b[1][0], q[f"one{k}"][1], q[f"space{k}"], 1), (f"one{k}", b[0], q["in"], q[f"one{k}"], TOP)], BRANCH[n][k], None)
                save(f"{n}.", s, m, q)
            s, m, lead, cells = chain([("one3", mod.branch3[1], q["pool"], q["one3"], TOP)], BRANCH[n][3], None)
            save(f"{n}.", s, m, q)
            arrays[f"{n}.pool.map"] = drawn(q["pool"], lead)
            shown[f"{n}.pool"] = lead
            rows = []
            for c, at in zip(lead, cells):
                v = window(q["in"] + 1, at, (3, 3, 3), (1, 1, 1), (1, 1, 1))[c] - 1
                assert abs(v.max().item() - q["pool"][(0, c, *at)].item()) < 1e-4
                rows.append([*at, v.max().item(), *v.flatten().tolist()])
            arrays[f"{n}.pool.sum"] = np.array(rows, np.float32)
        # The four poolings between the parts, one real maximum each.
        out3, out4 = BRANCH["3c"][1][0] + 128, BRANCH["4f"][1][0] + 256
        for j, (layer, inp, c) in enumerate(((f[1], r["time1"][1], TIME1[2]), (f[4], r["time2"][1], TIME2[2]), (f[7], r["3c"]["out"], out3), (f[13], r["4f"]["out"], out4))):
            arrays[f"pool{j}"] = np.array(pool_example(layer, inp, c), np.float32)
        starts = np.cumsum([0, *[r["5c"][k][1].shape[1] for k in ("one0", "time1", "time2")]])
        last = [int(starts[b]) + c for b in range(4) for c in BRANCH["5c"][b]]
        arrays["average"] = pooled[last].numpy()  # (10, 7)
        arrays["moments"] = each[classes].numpy()  # (8, 7)
        mean = pooled.mean(1)
        why = []
        for k in classes:
            part = mean * fc.weight[k, :, 0, 0, 0]
            best = part.topk(8).indices
            why.append({"channels": best.tolist(), "average": mean[best].tolist(), "weight": fc.weight[k, best, 0, 0, 0].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": fc.bias[k].item(), "score": logits[k].item()})
        runs = []
        for name, order in RUNS.items():
            p, b = answers(x[:, order])
            used.update(i for i, _ in b)
            runs.append({"id": name, "probs": [round(v, 6) for v in p[classes].tolist()], "best": b})
        write_pack("s3d", key, arrays, {"classes": classes, "probs": [round(v, 6) for v in probs[classes].tolist()], "expSum": logits.double().exp().sum().item(), "why": why, "runs": runs, "maps": shown, "last": last})
        clips.append({"id": key, "start": round(start, 2), **CLIPS[key]})
        print(key, start, [(q["id"], names[q["best"][0][0]], round(q["best"][0][1], 3), round(q["probs"][0], 3)) for q in runs])
        print("  per moment", [names[i] for i in each.argmax(0).tolist()])

    count = lambda m: sum(p.numel() for p in m.parameters())
    mods = []
    for n, i in MODULES.items():
        q, m = recs["horse-1"][n], f[i]
        mods.append({"name": n, "in": q["in"].shape[1], "steps": q["out"].shape[2], "side": q["out"].shape[3], "out": q["out"].shape[1],
                     "one": [m.branch0[0].out_channels, m.branch1[0][0].out_channels, m.branch2[0][0].out_channels, m.branch3[1][0].out_channels],
                     "wide": [m.branch1[1][0][0].out_channels, m.branch2[1][0][0].out_channels],
                     "weights": sum(p.numel() for p in m.parameters() if p.dim() == 5)})
    pairs = [(3, 64, 7), (64, 192, 3)] + [(m["one"][k], m["wide"][k - 1], 3) for m in mods for k in (1, 2)]
    split = sum(a * b * k * k + b * b * k for a, b, k in pairs)
    whole = sum(a * b * k**3 for a, b, k in pairs)
    real = sum(p.numel() for n, p in net.named_parameters() if p.dim() == 5 and p.shape[2:] != (1, 1, 1))
    assert split == real, (split, real)
    compare = []
    for name, w, n, side, page in (("S3D", W, 128, 224, "s3d"), ("R(2+1)D", R2Plus1D_18_Weights.KINETICS400_V1, 16, 112, "video-resnet"), ("MViT V2 S", MViT_V2_S_Weights.KINETICS400_V1, 16, 224, "mvit"), ("Video Swin T", Swin3D_T_Weights.KINETICS400_V1, 32, 224, "swin3d")):
        q = w.meta["_metrics"]["Kinetics-400"]
        compare.append({"name": name, "params": w.meta["num_params"], "ops": w.meta["_ops"], "top1": q["acc@1"], "top5": q["acc@5"], "frames": n, "side": side, "page": page})
        print(name, w.meta.get("recipe"), w.meta.get("_docs", "")[:300])
    assert count(net) == W.meta["num_params"]
    print(mods, split, whole, count(net), compare, sep="\n")
    thumbs = np.stack([F.adaptive_avg_pool2d(loaded[k][0][32:33], 56)[0].round().permute(1, 2, 0).numpy().astype(np.uint8) for k in CLIPS])
    write_pack("s3d", "model", {"thumbs": thumbs}, {"clips": clips, "names": {i: names[i] for i in sorted(used)}, "modules": mods, "compare": compare, "split": split, "whole": whole, "params": count(net),
        "runs": RUNS, "rate": RATE, "frames": T, "weights": str(W), "torch": torch.__version__})
