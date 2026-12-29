"""Record torchvision's pretrained MNASNet 0.5 on sample photos: the pattern the search found, what each block costs in
multiplications and in real time on this computer, and the answer when filters are cut down or shortcuts taken out."""
import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MNASNet0_5_Weights, MNASNet0_75_Weights, MNASNet1_0_Weights, MNASNet1_3_Weights, MobileNet_V2_Weights
from torchvision.models.mnasnet import _InvertedResidual

from common import write_pack
from mobilenet_v3 import (CREDITS, PHOTOS, because, block_cost, block_meta, cost, distinct, fine, line, load, model_block, outcome,
                          photo_block, ready, rest, samples, split, step)

N = 10
W = MNASNet0_5_Weights.IMAGENET1K_V1
net = ready(models.mnasnet0_5, W, "mnasnet0.5_top1_67.823-3ffadce67e.pth")
names, tf = W.meta["categories"], W.transforms()
L = net.layers
assert "B1 variant" in models.MNASNet.__doc__ and not any("Squeeze" in type(m).__name__ for m in net.modules())
STACKS = [m for m in L if isinstance(m, nn.Sequential)]
BLOCKS = [nn.Sequential(*L[3:8])] + [b for s in STACKS for b in s]
GROUP = [0] + [g + 1 for g, s in enumerate(STACKS) for _ in s]
S = [{"widen": None, "depth": (L[3], L[4]), "curve": L[5], "se": None, "narrow": (L[6], L[7]), "shortcut": False}] + [split(b) for b in BLOCKS[1:]]
K = len(S)
assert K == 17 and all(isinstance(b, _InvertedResidual) for b in BLOCKS[1:])


def clock(pairs, rounds=60):
    """The fastest of many runs of each module on one processor core, in milliseconds. Turns are mixed, so that other work on the
    computer does not hit one module only."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    best = [1e9] * len(pairs)
    for r in range(rounds + 3):
        for i, (m, x) in enumerate(pairs):
            t = time.perf_counter()
            m(x)
            t = time.perf_counter() - t
            if r > 2:
                best[i] = min(best[i], t * 1000)
    torch.set_num_threads(threads)
    return best


def cut(i, mode):
    """A copy of the network with block i changed, or all blocks when i is None. ring: only the inner part of the filters is kept,
    3x3 of a 5x5 and 1x1 of a 3x3. shortcut: the input is not added."""
    m, hits = copy.deepcopy(net), 0
    depth = [m.layers[3]] + [b.layers[3] for s in m.layers if isinstance(s, nn.Sequential) for b in s]
    blocks = [None] + [b for s in m.layers if isinstance(s, nn.Sequential) for b in s]
    for k in range(K):
        if i is not None and k != i:
            continue
        if mode == "ring" and (i is not None or depth[k].kernel_size[0] == 5):  # all at once means all 5x5 filters
            inner = torch.zeros_like(depth[k].weight)
            inner[:, :, 1:-1, 1:-1] = depth[k].weight[:, :, 1:-1, 1:-1]
            depth[k].weight.copy_(inner)
            hits += 1
        if mode == "shortcut" and blocks[k] is not None and blocks[k].apply_residual:
            blocks[k].apply_residual = False
            hits += 1
    return m if hits else None


with torch.no_grad():
    loaded = {k: load(p, tf) for k, p in PHOTOS.items()}
    taken = {}
    for k, (_, x) in loaded.items():
        y = start = F.relu(L[1](L[0](x)))
        recs = []
        for s in S:
            r, y = step(s, y)
            recs.append(r)
        z = L[-2](L[-3](y))
        taken[k] = {"first": start[0], "recs": recs, "z": z[0], "last": F.relu(z)[0], "avg": F.relu(z).mean((2, 3))[0]}
    T = list(taken.values())
    outs = [r["out"].shape[0] for r in T[0]["recs"]]
    OUT = [distinct([torch.cat([t["recs"][i]["out"] for i in range(K) if GROUP[i] == g], 2) for t in T], min(N, outs[GROUP.index(g)])) for g in range(7)]
    INNER = [distinct([t["recs"][i]["dw"] for t in T], N) for i in range(K)]
    LAST = []  # sparse maps: two that each photo lights up most
    for t in T:
        LAST += [c for c in t["avg"].argsort(descending=True).tolist() if c not in LAST][:2]
    LAST.sort()
    SRC = [INNER[0]] + [OUT[GROUP[i - 1]] for i in range(1, K)]

    arrays, blocks = {}, []
    arrays["conv1"] = L[0].weight[INNER[0]].numpy()
    arrays["conv1.slope"], arrays["conv1.shift"] = line(L[1], INNER[0])
    for i, s in enumerate(S):
        r = T[0]["recs"][i]
        model_block(arrays, i, s, SRC[i], INNER[i], OUT[GROUP[i]])
        c = block_cost(s, r)
        assert sum(v["mults"] for v in c.values()) == cost(BLOCKS[i], r["in"][None])["mults"]
        blocks.append({"group": GROUP[i], **block_meta(s, r), "cost": c})
    assert OUT[0] == list(range(8))
    for k, (layer, bn) in {"first": (L[0], L[1]), "filter": (L[3], L[4]), "narrow": (L[6], L[7])}.items():
        arrays[f"every.{k}"] = layer.weight.flatten(1).numpy()
        arrays[f"every.{k}.slope"], arrays[f"every.{k}.shift"] = line(bn)
    arrays["last"] = L[-3].weight[LAST][:, OUT[6], 0, 0].numpy()
    arrays["last.slope"], arrays["last.shift"] = line(L[-2], LAST)
    x = loaded["cat"][1]
    whole = cost(net, x)
    assert abs(whole["mults"] / 1e9 - W.meta["_ops"]) < 1e-3, "must agree with the number torchvision publishes"

    # Time. The first layer, the 17 blocks and the last layer, as they are.
    parts = [(nn.Sequential(*L[:3]), x)] + [(b, r["in"][None]) for b, r in zip(BLOCKS, T[0]["recs"])] + [(nn.Sequential(*L[-3:]), T[0]["recs"][-1]["out"][None])]
    times, again = clock(parts), clock(parts)
    print("ms", [round(t, 2) for t in times], "\nagain", [round(t, 2) for t in again])
    first_cost, last_cost = cost(L[0], x), cost(L[-3], T[0]["recs"][-1]["out"][None])
    # One 5x5 block against two 3x3 blocks, which look equally far. Same maps in and out, untrained, only counted and timed.
    reach = []
    for i, b in enumerate(blocks):
        if b["kernel"] != 5:
            reach.append(None)
            continue
        make = lambda k, a, s: _InvertedResidual(a, b["out"], k, s, b["wide"] // b["in"]).eval()
        inp = T[0]["recs"][i]["in"][None]
        one, three = make(5, b["in"], b["stride"]), make(3, b["in"], b["stride"])
        two = nn.Sequential(make(3, b["in"], b["stride"]), make(3, b["out"], 1))
        ms = clock([(one, inp), (three, inp), (two, inp)], 40)
        reach.append([{**cost(m, inp), "ms": t} for m, t in zip((one, three, two), ms)])
    print("5x5, 3x3, two 3x3:", [r and [(round(v["mults"] / 1e6, 2), round(v["ms"], 2)) for v in r] for r in reach])

    photo_meta, used = [], set()
    kept = {m: {"3": [0, 0], "5": [0, 0], "all": 0} for m in ("ring", "shortcut")}
    for key, (px, x) in loaded.items():
        t = taken[key]
        fc = net.classifier[1]
        logits = fc(t["avg"][None])[0]
        assert torch.allclose(logits, net(x)[0], atol=1e-4), "the split-up run must equal the real model"
        probs = logits.softmax(0)
        classes = logits.topk(N).indices.tolist()
        used.update(classes)
        a = {"pixels": px, "ref.first": samples(t["first"][INNER[0]])}
        for i, s in enumerate(S):
            photo_block(a, i, s, t["recs"][i], SRC[i], INNER[i], OUT[GROUP[i]])
        # The browser calculates the two layers with the largest maps itself, from all their inputs.
        for k in [k for k in a if k.startswith(("b0.change", "b1.wide"))]:
            del a[k]
        for j, c in enumerate(LAST):
            a[f"last{j}"] = fine(t["z"][c])
        more = rest(160, OUT[6])
        a["ref.last"] = torch.einsum("oc,chw->ohw", L[-3].weight[LAST][:, more, 0, 0], t["recs"][-1]["out"][more]).numpy()
        a["ref.averages"] = t["avg"][LAST].numpy()
        why = because(a, classes, t["avg"], fc, logits, N, t["last"])
        off = {}
        for mode in kept:
            off[mode] = []
            for i in [*range(K), None]:
                m = cut(i, mode)
                r = None if m is None else outcome(m(x).softmax(1)[0], classes, used)
                off[mode].append(r)
                if r and i is None:
                    kept[mode]["all"] += r["best"][0] == classes[0]
                elif r:
                    v = kept[mode][str(blocks[i]["kernel"])]
                    v[0] += r["best"][0] == classes[0]
                    v[1] += 1
        # The same two changes made a second way, with hooks in the untouched model.
        b, i = BLOCKS[5], 5
        h = b.register_forward_hook(lambda m, v, o: o - v[0])
        p = net(x).softmax(1)[0, classes]
        h.remove()
        assert torch.allclose(p, torch.tensor(off["shortcut"][i]["probs"]), atol=1e-4)
        d = b.layers[3]
        h = d.register_forward_hook(lambda m, v, o: F.conv2d(v[0], m.weight[:, :, 1:-1, 1:-1], None, m.stride, 1, 1, m.groups))
        p = net(x).softmax(1)[0, classes]
        h.remove()
        assert torch.allclose(p, torch.tensor(off["ring"][i]["probs"]), atol=1e-4)
        write_pack("mnasnet", key, a, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(), "why": why, "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        print(key, [(names[c], round(probs[c].item(), 3)) for c in classes[:4]])
        for mode, runs in off.items():
            print("  ", mode, [None if o is None else (round(o["probs"][0], 2), "=" if o["best"][0] == classes[0] else names[o["best"][0]]) for o in runs])

ring = [round(((d := s["depth"][0].weight).abs().sum() - d[:, :, 1:-1, 1:-1].abs().sum()).item() / d.abs().sum().item(), 3) for s in S]  # share of the outer ring
print("outer ring share", ring, kept)
info = lambda n, w, link=None: {"name": n, "link": link, "params": w.meta["num_params"], "ops": w.meta["_ops"], "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"]}
compare = [info("MNASNet 0.5", W), info("MNASNet 0.75", MNASNet0_75_Weights.IMAGENET1K_V1), info("MNASNet 1.0", MNASNet1_0_Weights.IMAGENET1K_V1),
           info("MNASNet 1.3", MNASNet1_3_Weights.IMAGENET1K_V1), info("MobileNet V2", MobileNet_V2_Weights.IMAGENET1K_V1, "mobilenet-v2")]
for b in blocks:
    print({k: v for k, v in b.items() if k != "cost"}, sum(c["mults"] for c in b["cost"].values()))
print(whole, compare)
write_pack("mnasnet", "model", arrays, {"photos": photo_meta, "blocks": blocks, "inner": INNER, "outs": OUT, "last": LAST, "whole": whole,
    "ends": [first_cost, last_cost, cost(net.classifier[1], T[0]["avg"][None])], "ms": times, "reach": reach, "ring": ring, "kept": kept,
    "compare": compare, "names": {i: names[i] for i in sorted(used)}, "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})
