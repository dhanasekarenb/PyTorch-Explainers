"""Record torchvision's pretrained RegNetY-400MF on sample photos, the rule that draws the whole family, and the real answers when blocks
of the same shape change places or are left out."""
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models import regnet as lib

from common import write_pack
from resnext import CREDITS, PHOTOS, TOP, best, first_filters, load, pretrained, put_line, put_maps, put_runs, rest, samples, spread, why

LANES, EACH, GROUP = 5, 2, 8  # groups drawn per block, maps drawn per group, maps in a group
N = LANES * EACH
SIZES = ["400mf", "800mf", "1_6gf", "3_2gf", "8gf", "16gf", "32gf", "128gf"]


def family():
    """Every member in the library: the numbers its author function hands to the rule, the shape that comes out, and its published facts."""
    real, seen, out = lib.BlockParams.from_init_params.__func__, [], []

    def spy(cls, **k):
        with torch.device("cpu"):
            seen.append((k, real(cls, **k)))
        return seen[-1][1]

    lib.BlockParams.from_init_params = classmethod(spy)
    for kind in "xy":
        for size in SIZES[: 8 if kind == "y" else 7]:
            with torch.device("meta"):
                m = getattr(models, f"regnet_{kind}_{size}")()
            k, shape = seen[-1]
            W = models.get_model_weights(f"regnet_{kind}_{size}")
            w = W.IMAGENET1K_SWAG_LINEAR_V1 if size == "128gf" else W.IMAGENET1K_V2
            assert sum(p.numel() for p in m.parameters()) == w.meta["num_params"]
            assert [len(s) for s in m.trunk_output] == shape.depths
            out.append({"name": f"RegNet{kind.upper()}-{size.upper().replace('_', '.')}", "rule": [k["depth"], k["w_0"], k["w_a"], k["w_m"], k["group_width"], int("se_ratio" in k)],
                        "depths": shape.depths, "widths": shape.widths, "groups": shape.group_widths, "params": w.meta["num_params"], "ops": w.meta["_ops"],
                        "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "swag": size == "128gf"})
    lib.BlockParams.from_init_params = classmethod(real)
    return out


def drawn_rules(n):
    """Random settings, and the shape that torchvision's rule gives, to check the page's own copy of the rule."""
    r, out = np.random.default_rng(0), []
    for _ in range(n):
        k = {"depth": int(r.integers(8, 33)), "w_0": 8 * int(r.integers(1, 61)), "w_a": round(r.uniform(0, 200), 2), "w_m": round(r.uniform(1.5, 3.5), 2), "group_width": 8 * int(r.integers(1, 34))}
        s = lib.BlockParams.from_init_params(**k)
        out.append([list(k.values()), s.depths, s.widths, s.group_widths])
    return out


@torch.no_grad()
def main():
    W = models.RegNet_Y_400MF_Weights.IMAGENET1K_V2
    net = pretrained(models.regnet_y_400mf, W, "regnet_y_400mf-e6988f5f.pth")
    names, tf = W.meta["categories"], W.transforms()
    stages = [list(s) for s in net.trunk_output]
    BLOCKS = [(s, b) for s, bs in enumerate(stages) for b in bs]
    assert [len(s) for s in stages] == [1, 3, 6, 6] and all(b.f.b[0].in_channels // b.f.b[0].groups == GROUP for _, b in BLOCKS)
    COUNT = len(BLOCKS)

    def record(x):
        first = x = net.stem(x)
        rec = []
        for _, b in BLOCKS:
            f = b.f
            a = f.a[1](f.a[0](x))
            g = f.b[1](f.b[0](F.relu(a)))
            on = F.relu(g)
            average = on.mean((2, 3))[0]
            hidden = f.se.fc1(average[None, :, None, None])[0, :, 0, 0]
            dial = torch.sigmoid(f.se.fc2(F.relu(hidden)[None, :, None, None]))[0, :, 0, 0]
            turned = on * dial[None, :, None, None]
            change = f.c[1](f.c[0](turned))
            skip = x if b.proj is None else b.proj(x)
            y = F.relu(skip + change)
            rec.append({"in": x[0], "a": a[0], "b": g[0], "average": average, "hidden": hidden, "dial": dial, "turned": turned[0], "change": change[0], "skip": skip[0], "out": y[0]})
            x = y
        return first[0], rec, net.fc(x.mean((2, 3)))[0]

    loaded = {k: load(p, W) for k, p in PHOTOS.items()}
    taken = {k: record(x) for k, (_, x) in loaded.items()}
    for k, (_, x) in loaded.items():
        assert torch.allclose(taken[k][2], net(x)[0], atol=1e-4), "the split-up run must equal the real model"
    FILTERS = first_filters(net.stem[0].weight, N)
    OUT = [best(spread([t[1][i]["out"] for t in taken.values() for i in range(COUNT) if BLOCKS[i][0] == s]), N) for s in range(4)]
    lanes = []
    for i in range(COUNT):
        lively = spread([F.relu(t[1][i]["b"]) for t in taken.values()])
        groups = best(lively.view(-1, GROUP).topk(EACH, 1).values.sum(1), LANES)
        lanes.append([{"group": g, "outs": [g * GROUP + c for c in best(lively[g * GROUP:(g + 1) * GROUP], EACH)]} for g in groups])

    arrays, meta_blocks = {}, []
    put_line(arrays, "conv1", net.stem[0].weight, net.stem[1], slice(None))
    # Block 1 in full, so that the browser can calculate it and what block 2 makes of it.
    b0, b1 = BLOCKS[0][1], BLOCKS[1][1]
    every = slice(None)
    put_line(arrays, "all.a", b0.f.a[0].weight[:, :, 0, 0], b0.f.a[1], every)
    put_line(arrays, "all.b", b0.f.b[0].weight, b0.f.b[1], every)
    put_line(arrays, "all.c", b0.f.c[0].weight[:, :, 0, 0], b0.f.c[1], every)
    put_line(arrays, "all.skip", b0.proj[0].weight[:, :, 0, 0], b0.proj[1], every)
    picks = []
    for i, (s, b) in enumerate(BLOCKS):
        inp = FILTERS if i == 0 else OUT[BLOCKS[i - 1][0]]
        outs = [c for l in lanes[i] for c in l["outs"]]
        members = [l["group"] * GROUP + m for l in lanes[i] for m in range(GROUP)]
        picks.append((inp, outs, members))
        f = b.f
        put_line(arrays, f"b{i}.a", f.a[0].weight[members][:, inp, 0, 0], f.a[1], members)
        put_line(arrays, f"b{i}.b", f.b[0].weight[outs], f.b[1], outs)
        put_line(arrays, f"b{i}.c", f.c[0].weight[OUT[s]][:, outs, 0, 0], f.c[1], OUT[s])
        if i == 1:
            put_line(arrays, "all.a1", f.a[0].weight[members][:, :, 0, 0], f.a[1], members)
        # The dials: from the averages of the drawn channels to the small layer, and from that to the drawn dials.
        arrays[f"b{i}.small"], arrays[f"b{i}.small.bias"] = f.se.fc1.weight[:, outs, 0, 0].numpy(), f.se.fc1.bias.numpy()
        arrays[f"b{i}.dial"], arrays[f"b{i}.dial.bias"] = f.se.fc2.weight[outs][:, :, 0, 0].numpy(), f.se.fc2.bias[outs].numpy()
        r = taken["cat"][1][i]
        assert f.a[0].out_channels == f.c[0].out_channels == f.se.fc1.in_channels
        meta_blocks.append({"stage": s, "in": f.a[0].in_channels, "mid": f.a[0].out_channels, "out": f.c[0].out_channels, "groups": f.b[0].groups, "small": f.se.fc1.out_channels,
                            "stride": f.b[0].stride[0], "from": r["in"].shape[-1], "side": r["out"].shape[-1], "projection": b.proj is not None})

    # Blocks after the first of a stage all have the same shape, so any two can change places, and any one can be left out.
    start = [0, 1, 4, 10]
    runs = [{"stage": s, "skip": start[s] + a} if a == b else {"stage": s, "swap": [start[s] + a, start[s] + b]}
            for s in range(1, 4) for a in range(1, len(stages[s])) for b in range(a, len(stages[s]))]
    assert len(runs) == sum(len(list(combinations(range(len(s) - 1), 2))) + len(s) - 1 for s in stages[1:])

    def changed(x, run):
        order = list(range(COUNT))
        if "skip" in run:
            order.remove(run["skip"])
        else:
            a, b = run["swap"]
            order[a], order[b] = b, a
        x = net.stem(x)
        for i in order:
            x = BLOCKS[i][1](x)
        return net.fc(x.mean((2, 3)))[0].softmax(0)

    photo_meta, used, stay, dials = [], set(), [0] * len(runs), {}
    for key, (px, x) in loaded.items():
        first, rec, logits = taken[key]
        probs = logits.softmax(0)
        classes = logits.topk(TOP).indices.tolist()
        used.update(classes)
        out = {"pixels": px}
        for i, (s, b) in enumerate(BLOCKS):
            r, (inp, outs, members), f = rec[i], picks[i], b.f
            out[f"b{i}.dials"], out[f"b{i}.hidden"] = r["dial"].numpy(), r["hidden"].numpy()
            if i > 1:
                put_maps(out, f"b{i}.a", r["a"][members])
            if i > 0:
                put_maps(out, f"b{i}.c", r["change"][OUT[s]])
                if b.proj is not None:
                    put_maps(out, f"b{i}.skip", r["skip"][OUT[s]])
            out[f"ref.b{i}.a"] = rest(f.a[0].weight[members], r["in"], inp)
            out[f"ref.b{i}.b"] = samples(r["b"][outs])
            out[f"ref.b{i}.average"] = r["average"][outs].numpy()
            more = [c for c in range(len(r["average"])) if c not in outs]
            out[f"ref.b{i}.small"] = (f.se.fc1.weight[:, more, 0, 0] @ r["average"][more]).numpy()
            out[f"ref.b{i}.c"] = rest(f.c[0].weight[OUT[s]], r["turned"], outs)
            out[f"ref.b{i}.out"] = samples(r["out"][OUT[s]])
        out["ref.first"] = samples(first[FILTERS])
        out["ref.averages"] = rec[-1]["out"].mean((1, 2))[OUT[3]].numpy()
        dials[key] = [r["dial"] for r in rec]
        p = torch.stack([changed(x, r) for r in runs])
        top = put_runs(out, "runs", p, classes, used)
        for j, t in enumerate(top.tolist()):
            stay[j] += t == classes[0]
        reasons = why(out, rec[-1]["out"], net.fc, logits, classes)
        write_pack("regnet", key, out, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(), "why": reasons})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        print(key, [(names[c], round(probs[c].item(), 3)) for c in classes[:3]], "kept", int((top == classes[0]).sum()), "of", len(runs))
    print("kept of 5 photos, per run", [(r.get("skip", r.get("swap")), n) for r, n in zip(runs, stay)])
    print("dials per block, lowest and highest", [(round(min(d[i].min().item() for d in dials.values()), 2), round(max(d[i].max().item() for d in dials.values()), 2)) for i in range(COUNT)])

    members = family()
    print(*members, sep="\n")
    write_pack("regnet", "model", arrays, {"photos": photo_meta, "family": members, "blocks": meta_blocks, "names": {i: names[i] for i in sorted(used)}, "filters": FILTERS, "outs": OUT, "lanes": lanes,
        "runs": runs, "stay": stay, "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})
    write_pack("regnet", "rules", {}, {"rules": drawn_rules(1500)})  # only for the check, the page does not load it


if __name__ == "__main__":
    main()
