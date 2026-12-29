"""Record torchvision's pretrained EfficientNetV2-S on sample photos: early blocks that join widening and filter in one normal 3x3,
later blocks that keep the split with dials, what each block would cost as the other kind, and how long one training step takes."""
import time
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import (EfficientNet_B0_Weights, EfficientNet_B1_Weights, EfficientNet_B4_Weights, EfficientNet_B7_Weights, EfficientNet_V2_L_Weights,
                                EfficientNet_V2_M_Weights, EfficientNet_V2_S_Weights)
from torchvision.models.efficientnet import FusedMBConv, FusedMBConvConfig, MBConv, MBConvConfig

from common import quantize, write_pack
from mobilenet_v3 import (CREDITS, PHOTOS, because, block_cost, block_meta, cost, distinct, fine, line, load, model_block, outcome,
                          photo_block, ready, rest, samples, split, step)

N, G, SMALL = 8, 6, 32  # drawn maps, spots per side that can be explained in the large layers, side of their pictures
W = EfficientNet_V2_S_Weights.IMAGENET1K_V1
net = ready(models.efficientnet_v2_s, W, "efficientnet_v2_s-dd5fe13b.pth")
names, tf = W.meta["categories"], W.transforms()
first, end = net.features[0], net.features[-1]
STAGES = list(net.features)[1:-1]
BLOCKS = [b for s in STAGES for b in s]
GROUP = [g for g, s in enumerate(STAGES) for _ in s]
K, FUSED = len(BLOCKS), sum(isinstance(b, FusedMBConv) for b in BLOCKS)
assert (K, FUSED) == (40, 10) and all(isinstance(b, FusedMBConv) for b in BLOCKS[:10]) and all(isinstance(b, MBConv) for b in BLOCKS[10:])
assert not any("Squeeze" in type(m).__name__ for b in BLOCKS[:10] for m in b.modules())
S = [None if i < FUSED else split(b) for i, b in enumerate(BLOCKS)]
norm = partial(nn.BatchNorm2d, eps=1e-3)
spots = lambda side: [int((i + 0.5) * side / G) for i in range(G)]


def fused_step(b, x):
    """A fused block taken apart: the normal 3x3 after batch norm, after the curve, and the 1x1 that narrows it. The first two do not widen."""
    conv = b.block[0]
    raw = conv[1](conv[0](x))
    wide = F.silu(raw)
    change = b.block[1][1](b.block[1][0](wide)) if len(b.block) == 2 else wide
    out = change + x if b.use_res_connect else change
    return {"in": x[0], "raw": raw[0], "dw": wide[0], "change": change[0], "out": out[0]}, out


def windows(maps, spot, stride):
    """The 3x3 cells each map gives to each spot of the result, with 0 around the edge. spots x maps x 9"""
    pad = F.pad(maps, (1, 1, 1, 1))
    return torch.stack([pad[:, r * stride:r * stride + 3, c * stride:c * stride + 3].flatten(1) for r in spot for c in spot])


def at_spots(maps, spot):
    return torch.stack([maps[:, r, c] for r in spot for c in spot])


def picture(maps):
    """Neighbouring cells averaged: only to look at."""
    return quantize(F.adaptive_avg_pool2d(maps, SMALL).numpy(), symmetric=True)


def twin(i, kind):
    """A new block with the shape of block i, of either kind. Untrained: only to count and to time."""
    c = CONF[i]
    make, conf = (FusedMBConv, FusedMBConvConfig) if kind == "fused" else (MBConv, MBConvConfig)
    return make(conf(c["ratio"], 3, c["stride"], c["in"], c["out"], 1), 0.0, norm)


def train_ms(kinds, shape, rounds=25):
    """The fastest of many training steps (forward and backward, 8 pictures at once) on the graphics card, taking turns."""
    x = torch.randn(8, *shape, device="cuda", requires_grad=True)
    mods, best = [m.cuda().train() for m in kinds], [1e9] * len(kinds)
    for r in range(rounds + 4):
        for j, m in enumerate(mods):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(x).sum().backward()
            torch.cuda.synchronize()
            if r > 3:
                best[j] = min(best[j], (time.perf_counter() - t) * 1000)
    return best


def without(i, mode, m):
    """Changes the network m in place and returns how to undo it. skip: a block adds nothing. open: all dials of a block at 1."""
    undo = []
    bs = [b for s in list(m.features)[1:-1] for b in s]
    for k, b in enumerate(bs):
        if i is not None and k != i:
            continue
        if mode == "skip" and b.use_res_connect:
            undo.append(b.register_forward_hook(lambda _, v, o: v[0].clone()))
        if mode == "open" and k >= FUSED:
            undo.append(b.block[2].register_forward_hook(lambda _, v, o: v[0]))
    return undo


if __name__ == "__main__":
    with torch.no_grad():
        loaded = {k: load(p, tf) for k, p in PHOTOS.items()}
        taken = {}
        for k, (_, x) in loaded.items():
            start_raw = first[1](first[0](x))
            y = start = F.silu(start_raw)
            recs = []
            for i, b in enumerate(BLOCKS):
                r, y = fused_step(b, y.clone()) if i < FUSED else step(S[i], y)
                recs.append(r)
            z = end[1](end[0](y))
            taken[k] = {"raw": start_raw[0], "first": start[0], "recs": recs, "z": z[0], "last": F.silu(z)[0], "avg": F.silu(z).mean((2, 3))[0]}
        T = list(taken.values())
        CONF = [{"in": r["in"].shape[0], "out": r["out"].shape[0], "ratio": r["dw"].shape[0] / r["in"].shape[0], "stride": r["in"].shape[1] // r["dw"].shape[1]} for r in T[0]["recs"]]
        pooled = lambda m: F.adaptive_avg_pool2d(m, min(48, m.shape[-1]))
        OUT = [distinct([torch.cat([pooled(t["recs"][i]["out"]) for i in range(K) if GROUP[i] == g and T[0]["recs"][i]["out"].shape[1] == T[0]["recs"][GROUP.index(g)]["out"].shape[1]], 2) for t in T], N) for g in range(6)]
        INNER = [OUT[0] if i < 2 else distinct([pooled(t["recs"][i]["dw"]) for t in T], N) for i in range(K)]
        LAST = []  # sparse maps: those that each photo lights up most
        for n in range(4):
            for t in T:
                LAST += [c for c in t["avg"].argsort(descending=True).tolist() if c not in LAST][:1]
        LAST = sorted(LAST[:N])
        # The first two blocks add their input, so the first layer shows the same maps as they do.
        SRC = [OUT[0]] + [OUT[GROUP[i - 1]] for i in range(1, K)]

        arrays, blocks = {}, []
        arrays["conv1"] = first[0].weight[OUT[0]].flatten(1).numpy()
        arrays["conv1.slope"], arrays["conv1.shift"] = line(first[1], OUT[0])
        zero = {"weights": 0, "mults": 0}
        for i, b in enumerate(BLOCKS):
            r = T[0]["recs"][i]
            other = cost(twin(i, "split" if i < FUSED else "fused").eval(), r["in"][None])
            if i < FUSED:
                conv = b.block[0]
                arrays[f"b{i}.fused"] = conv[0].weight[INNER[i]][:, SRC[i]].flatten(1).numpy()
                arrays[f"b{i}.fused.slope"], arrays[f"b{i}.fused.shift"] = line(conv[1], INNER[i])
                if len(b.block) == 2:
                    arrays[f"b{i}.narrow"] = b.block[1][0].weight[OUT[GROUP[i]]][:, INNER[i], 0, 0].numpy()
                    arrays[f"b{i}.narrow.slope"], arrays[f"b{i}.narrow.shift"] = line(b.block[1][1], OUT[GROUP[i]])
                c = {"widen": cost(conv, r["in"][None]), "depth": zero, "dials": zero, "narrow": cost(b.block[1], r["dw"][None]) if len(b.block) == 2 else zero}
                meta = {"in": r["in"].shape[0], "wide": r["dw"].shape[0], "out": r["out"].shape[0], "kernel": 3, "stride": CONF[i]["stride"], "from": r["in"].shape[1],
                        "side": r["dw"].shape[1], "shortcut": b.use_res_connect, "widen": len(b.block) == 2, "squeeze": 0, "curve": "silu"}
            else:
                model_block(arrays, i, S[i], SRC[i], INNER[i], OUT[GROUP[i]])
                c, meta = block_cost(S[i], r), block_meta(S[i], r)
            real = cost(b, r["in"][None])
            assert sum(v["mults"] for v in c.values()) == real["mults"] and sum(v["weights"] for v in c.values()) == real["weights"]
            assert cost(twin(i, "fused" if i < FUSED else "split").eval(), r["in"][None]) == real, "the counted twin must be the real block"
            blocks.append({"group": GROUP[i], "fused": i < FUSED, **meta, "cost": c, "other": other})
        arrays["last"] = end[0].weight[LAST][:, OUT[5], 0, 0].numpy()
        arrays["last.slope"], arrays["last.shift"] = line(end[1], LAST)
        whole = cost(net, loaded["cat"][1])
        assert abs(whole["mults"] / 1e9 - W.meta["_ops"]) < 2e-3, "must agree with the number torchvision publishes"
        ends = [cost(first[0], loaded["cat"][1]), cost(end[0], T[0]["recs"][-1]["out"][None]), cost(net.classifier[1], T[0]["avg"][None])]

    # Time: one training step for every shape of block, as both kinds.
    shapes, steps = {}, []
    for i, c in enumerate(CONF):
        key = (c["in"], c["out"], c["stride"], c["ratio"])
        if key not in shapes:
            shape = tuple(T[0]["recs"][i]["in"].shape)
            runs = [train_ms([twin(i, "fused"), twin(i, "split")], shape) for _ in range(2)]
            shapes[key] = [min(v) for v in zip(*runs)]
            print(i + 1, key, "fused/split ms", [[round(v, 2) for v in r] for r in runs])
        steps.append(shapes[key])
    torch.cuda.empty_cache()

    with torch.no_grad():
        photo_meta, used = [], set()
        kept = {m: [0, 0, 0] for m in ("skip", "open")}
        for key, (px, x) in loaded.items():
            t = taken[key]
            fc = net.classifier[1]
            logits = fc(t["avg"][None])[0]
            assert torch.allclose(logits, net(x)[0], atol=1e-4), "the split-up run must equal the real model"
            probs = logits.softmax(0)
            classes = logits.topk(N).indices.tolist()
            used.update(classes)
            small = torch.tensor(px.copy()).permute(2, 0, 1)[None].float()
            sp = spots(192)
            a = {"pixels": F.avg_pool2d(small, 3)[0].permute(1, 2, 0).round().byte().numpy(), "first.win": windows(x[0], sp, 2).numpy().astype("float32"),
                 "first.map": picture(t["first"][OUT[0]]), "ref.first": at_spots(t["first"][OUT[0]], sp).numpy()}
            for i, b in enumerate(BLOCKS):
                r, c, o, src = t["recs"][i], INNER[i], OUT[GROUP[i]], SRC[i]
                if i >= FUSED:
                    photo_block(a, i, S[i], r, src, c, o, 4)
                    continue
                sp, w = spots(r["dw"].shape[1]), b.block[0][0].weight
                a[f"b{i}.win"] = fine(windows(r["in"][src], sp, CONF[i]["stride"]))
                more = rest(r["in"].shape[0], src)
                a[f"b{i}.others"] = torch.einsum("sck,rck->sr", windows(r["in"][more], sp, CONF[i]["stride"]), w[c][:, more].flatten(2)).numpy()
                a[f"ref.b{i}.raw"] = at_spots(r["raw"][c], sp).numpy()
                a[f"b{i}.changemap"] = picture(r["change"][o])
                if len(b.block) == 2:
                    a[f"b{i}.widemap"] = picture(r["dw"][c])
                    more = rest(r["dw"].shape[0], c)
                    a[f"b{i}.left"] = torch.einsum("sc,rc->sr", at_spots(r["dw"][more], sp), b.block[1][0].weight[o][:, more, 0, 0]).numpy()
                a[f"ref.b{i}.change"], a[f"ref.b{i}.out"] = at_spots(r["change"][o], sp).numpy(), at_spots(r["out"][o], sp).numpy()
                a[f"ref.b{i}.outmap"] = F.adaptive_avg_pool2d(F.adaptive_avg_pool2d(r["out"][o], SMALL), 4).numpy()
            # The first split block reads whole maps.
            for j, c in enumerate(OUT[2]):
                a[f"start{j}"] = fine(t["recs"][FUSED - 1]["out"][c])
            for j, c in enumerate(LAST):
                a[f"last{j}"] = fine(t["z"][c])
            more = rest(256, OUT[5])
            a["ref.last"] = samples(torch.einsum("oc,chw->ohw", end[0].weight[LAST][:, more, 0, 0], t["recs"][-1]["out"][more]), 4)
            a["ref.averages"] = t["avg"][LAST].numpy()
            why = because(a, classes, t["avg"], fc, logits, N, t["last"])
            off = {}
            for mode in kept:
                off[mode] = []
                for i in range(K):
                    # Everything before the changed block stays the same, so the run starts there.
                    b, y = BLOCKS[i], t["recs"][i]["in"][None]
                    if (mode == "skip" and not b.use_res_connect) or (mode == "open" and i < FUSED):
                        off[mode].append(None)
                        continue
                    if mode == "open":
                        y = step({**S[i], "se": None}, y)[1]
                    for b in BLOCKS[i + 1:]:
                        y = b(y)
                    off[mode].append(outcome(net.classifier(end(y).mean((2, 3))).softmax(1)[0], classes, used))
                for i in (None, 20):
                    undo = without(i, mode, net)
                    r = outcome(net(x).softmax(1)[0], classes, used)
                    [h.remove() for h in undo]
                    if i is None:
                        off[mode].append(r)
                    else:  # one change made both ways
                        assert np.allclose(r["probs"], off[mode][i]["probs"], atol=1e-4), mode
                ok = [r["best"][0] == classes[0] for r in off[mode] if r]
                kept[mode] = [kept[mode][0] + sum(ok[:-1]), kept[mode][1] + len(ok) - 1, kept[mode][2] + ok[-1]]
            write_pack("efficientnetv2", key, a, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(), "why": why, "off": off})
            photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
            print(key, [(names[c], round(probs[c].item(), 3)) for c in classes[:4]])
            for mode, runs in off.items():
                print("  ", mode, " ".join("-" if o is None else f"{o['probs'][0]:.2f}" + ("" if o["best"][0] == classes[0] else "x") for o in runs))
    info = lambda n, w, link=None: {"name": n, "link": link, "params": w.meta["num_params"], "ops": w.meta["_ops"], "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "side": w.transforms().crop_size[0]}
    compare = [info("V1, B0", EfficientNet_B0_Weights.IMAGENET1K_V1, "efficientnet"), info("V1, B4", EfficientNet_B4_Weights.IMAGENET1K_V1), info("V1, B7", EfficientNet_B7_Weights.IMAGENET1K_V1),
               info("V2, small", W), info("V2, medium", EfficientNet_V2_M_Weights.IMAGENET1K_V1), info("V2, large", EfficientNet_V2_L_Weights.IMAGENET1K_V1)]
    for i, b in enumerate(blocks):
        real = {k: sum(v[k] for v in b["cost"].values()) for k in zero}
        print(i + 1, "fused" if b["fused"] else "split", b["in"], b["wide"], b["out"], b["side"], b["shortcut"], real, b["other"], [round(v, 1) for v in steps[i]])
    print(whole, ends, compare, kept)
    write_pack("efficientnetv2", "model", arrays, {"photos": photo_meta, "blocks": blocks, "inner": INNER, "outs": OUT, "last": LAST, "whole": whole, "ends": ends,
        "steps": [[round(v, 3) for v in s] for s in steps], "card": torch.cuda.get_device_name(), "kept": kept, "compare": compare,
        "names": {i: names[i] for i in sorted(used)}, "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})
