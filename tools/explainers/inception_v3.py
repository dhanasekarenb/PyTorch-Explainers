"""Record torchvision's pretrained Inception V3 on sample photos: every step of every branch in all eleven modules, the sums behind
the drawn maps, and the real answer when one branch of one module is set to zero. Run with a Python that has PyTorch installed."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import GoogLeNet_Weights, Inception_V3_Weights
from torchvision.transforms import functional as TF

from common import quantize, write_pack

torch.set_num_threads(4)
W = Inception_V3_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "inception_v3_google-0cc3c7bd.pth" and file.exists(), "the weights must be on disk already"
net = models.inception_v3(weights=W).eval()
assert net.transform_input and net.AuxLogits is not None
names, T = W.meta["categories"], W.transforms()
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as ResNet. Only photos whose licence allows showing them. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
N, TOP = 10, 5  # maps drawn per layer, inputs listed per 1x1 sum
MODULES = ["5b", "5c", "5d", "6a", "6b", "6c", "6d", "6e", "7a", "7b", "7c"]
# The branches of each kind of module, as the names torchvision gives their layers. Two names in one place work side by side.
# Role 0 is the plain 1x1, 1 the shorter look around, 2 the longer look around, 3 the pooling.
POOL = [["avg"], ["branch_pool"]]
KINDS = {
    "InceptionA": {0: [["branch1x1"]], 1: [["branch5x5_1"], ["branch5x5_2"]],
                   2: [["branch3x3dbl_1"], ["branch3x3dbl_2"], ["branch3x3dbl_3"]], 3: POOL},
    "InceptionB": {1: [["branch3x3"]], 2: [["branch3x3dbl_1"], ["branch3x3dbl_2"], ["branch3x3dbl_3"]], 3: [["max"]]},
    "InceptionC": {0: [["branch1x1"]], 1: [[f"branch7x7_{i}"] for i in (1, 2, 3)], 2: [[f"branch7x7dbl_{i}"] for i in (1, 2, 3, 4, 5)], 3: POOL},
    "InceptionD": {1: [["branch3x3_1"], ["branch3x3_2"]], 2: [[f"branch7x7x3_{i}"] for i in (1, 2, 3, 4)], 3: [["max"]]},
    "InceptionE": {0: [["branch1x1"]], 1: [["branch3x3_1"], ["branch3x3_2a", "branch3x3_2b"]],
                   2: [["branch3x3dbl_1"], ["branch3x3dbl_2"], ["branch3x3dbl_3a", "branch3x3dbl_3b"]], 3: POOL},
}
# How the ten drawn maps are spread over the roles.
ROWS = {"InceptionA": {0: 2, 1: 3, 2: 3, 3: 2}, "InceptionB": {1: 4, 2: 4, 3: 2}, "InceptionC": {0: 2, 1: 3, 2: 3, 3: 2},
        "InceptionD": {1: 4, 2: 4, 3: 2}, "InceptionE": {0: 1, 1: 4, 2: 4, 3: 1}}


def basic(b, x):
    """Convolution, batch norm, ReLU. Returns the raw sums too."""
    z = b.conv(x)
    return z, F.relu(b.bn(z))


def line(bn, c):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = (bn.weight[c] / torch.sqrt(bn.running_var[c] + bn.eps)).item()
    return slope, (bn.bias[c] - bn.running_mean[c] * slope).item()


def step(m, name, x):
    if name == "avg":
        return None, F.avg_pool2d(x, 3, 1, 1)
    if name == "max":
        return None, F.max_pool2d(x, 3, 2)
    return basic(getattr(m, name), x)


def branches(m, x):
    """Every step of every branch: role -> list of steps -> list of (raw sums, values)."""
    out = {}
    for role, steps in KINDS[type(m).__name__].items():
        now, out[role] = x, []
        for s in steps:
            res = [step(m, n, now) for n in s]
            out[role].append(res)
            now = torch.cat([r[1] for r in res], 1)
    return out


def run(x, record):
    """The whole network, step by step."""
    record["input"] = x = net._transform_input(x)
    for key, layer in (("1a", net.Conv2d_1a_3x3), ("2a", net.Conv2d_2a_3x3), ("2b", net.Conv2d_2b_3x3)):
        record[f"z{key}"], x = basic(layer, x)
        record[key] = x
    record["p1"] = x = net.maxpool1(x)
    record["z3b"], x = basic(net.Conv2d_3b_1x1, x)
    record["3b"] = x
    record["z4a"], x = basic(net.Conv2d_4a_3x3, x)
    record["4a"] = x
    record["p2"] = x = net.maxpool2(x)
    record["modules"] = []
    for n in MODULES:
        m = getattr(net, f"Mixed_{n}")
        b = branches(m, x)
        record["modules"].append({"in": x, "steps": b})
        x = torch.cat([r[1] for steps in b.values() for r in steps[-1]], 1)
    return x


def one(b, x, z, c, r, q):
    """The 1x1 sum of map c at one cell: row, col, sum, slope, shift, value, rest | the biggest inputs: map, value, weight."""
    v, w = x[0, :, r, q], b.conv.weight[c, :, 0, 0]
    part = v * w
    top = part.abs().topk(TOP).indices
    total, (slope, shift) = part.sum().item(), line(b.bn, c)
    assert abs(total - z[0, c, r, q].item()) < 2e-3
    return [r, q, total, slope, shift, max(0.0, total * slope + shift), (part.sum() - part[top].sum()).item(),
            *top.tolist(), *v[top].tolist(), *w[top].tolist()]


def wide(b, x, z, c, r, q, used):
    """A sum over a window at one cell of map c: row, col, sum, slope, shift, value, rest, one strong input map, the place of its
    biggest product | the cells | the weights. `used` keeps the input maps of one branch different from each other."""
    (h, w), (sy, sx), (py, px) = b.conv.kernel_size, b.conv.stride, b.conv.padding
    top, left = r * sy - py, q * sx - px
    cut = lambda a: F.pad(a, (px, px, py, py))[..., top + py : top + py + h, left + px : left + px + w]
    window = cut(x)[0]
    part = window * b.conv.weight[c]
    m = next(i for i in part.sum((1, 2)).abs().argsort(descending=True).tolist() if i not in used)
    used.add(m)
    inside = cut(torch.ones(1, 1, *x.shape[-2:]))[0, 0]
    place = (part[m].abs() + inside).where(inside > 0, torch.tensor(-1.0)).argmax().item()
    total, (slope, shift) = part.sum().item(), line(b.bn, c)
    assert abs(total - z[0, c, r, q].item()) < 2e-3
    return [r, q, total, slope, shift, max(0.0, total * slope + shift), total - part[m].sum().item(), m, place,
            *window[m].flatten().tolist(), *b.conv.weight[c, m].flatten().tolist()], m, (top + place // w, left + place % w)


def strongest(z, c):
    return divmod(z[0, c].argmax().item(), z.shape[-1])


def chain(m, b, role, variant, c, used):
    """One drawn map, traced back through its branch: the sum behind it, the sum behind the input that mattered most there, and so
    on to the first step. Returns the sums and the maps, first step first."""
    steps, sums, maps = KINDS[type(m).__name__][role], [], []
    outs = b["steps"][role]
    if steps == [["max"]]:
        return [], [b["in"][0, c]]
    z, y = outs[-1][variant]
    cell = strongest(z, c)
    for k in range(len(steps) - 1, -1, -1):
        name = steps[k][variant if k == len(steps) - 1 else 0]
        if name == "avg":
            maps.insert(0, b["in"][0, c])  # the input map before pooling; the browser pools it
            break
        z, y = outs[k][variant if k == len(steps) - 1 else 0]
        x = outs[k - 1][0][1] if k else b["in"]
        layer = getattr(m, name)
        maps.insert(0, y[0, c])
        if layer.conv.kernel_size == (1, 1):
            row = one(layer, x, z, c, *cell)
            c = int(row[7])
        else:
            row, c, cell = wide(layer, x, z, c, *cell, used.setdefault(k, set()))
        sums.insert(0, row)
    return sums, maps


def distinct_filters():
    """Ten clear and different first filters."""
    w = net.Conv2d_1a_3x3.conv.weight
    unit = F.normalize(w.flatten(1), dim=1)
    chosen = []
    for f in w.flatten(1).norm(dim=1).argsort(descending=True).tolist():
        if all((unit[f] @ unit[c]).abs() < 0.8 for c in chosen):
            chosen.append(f)
    assert len(chosen) >= N, len(chosen)
    return sorted(chosen[:N])


def load(path):
    """The transform that belongs to the weights, stopping once at the picture's bytes so that the page can show them."""
    im = TF.center_crop(TF.resize(Image.open(path).convert("RGB"), T.resize_size, T.interpolation), T.crop_size)
    x = TF.normalize(TF.to_tensor(im), T.mean, T.std)
    assert torch.equal(x, T(Image.open(path).convert("RGB")))
    return np.array(im), x[None]


with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: {} for k in loaded}
    feats = {k: run(x, recs[k]) for k, (_, x) in loaded.items()}

    def most_varied(pick, n):
        """The maps that vary most over the photos; the same ones for every photo."""
        score = sum(F.normalize(pick(r)[0].std((1, 2)), dim=0) for r in recs.values())
        return sorted(score.topk(n).indices.tolist())

    STEM = {"1a": distinct_filters(), **{k: most_varied(lambda r: r[k], N) for k in ("2a", "2b", "3b", "4a")}}
    MOD = [getattr(net, f"Mixed_{n}") for n in MODULES]
    # Per module, the ten drawn rows: role, which of two side-by-side layers, map within that layer's output.
    DRAWN = []
    for i, m in enumerate(MOD):
        rows = []
        for role, count in ROWS[type(m).__name__].items():
            variants = len(KINDS[type(m).__name__][role][-1])
            for v in range(variants):
                rows += [[role, v, c] for c in most_varied(lambda r: r["modules"][i]["steps"][role][-1][v][1], count // variants)]
        assert len(rows) == N
        DRAWN.append(rows)

    # Every module's branches with their real sizes.
    modules = []
    for i, m in enumerate(MOD):
        b = recs["cat"]["modules"][i]
        out = []
        for role, steps in KINDS[type(m).__name__].items():
            listed, maps = [], b["in"].shape[1]
            for s, res in zip(steps, b["steps"][role]):
                made = sum(r[1].shape[1] for r in res)
                side = res[0][1].shape[-1]
                if s[0] in ("avg", "max"):
                    listed.append([{"pool": s[0], "h": 3, "w": 3, "stride": 1 if s[0] == "avg" else 2, "in": maps, "out": made, "side": side}])
                else:
                    layers = [getattr(m, n).conv for n in s]
                    assert all(l.weight.numel() == l.kernel_size[0] * l.kernel_size[1] * maps * l.out_channels and l.bias is None for l in layers)
                    listed.append([{"h": l.kernel_size[0], "w": l.kernel_size[1], "stride": l.stride[0], "in": maps, "out": l.out_channels, "side": side} for l in layers])
                maps = made
            out.append({"role": role, "steps": listed, "out": maps})
        modules.append({"name": MODULES[i], "kind": type(m).__name__[-1], "in": b["in"].shape[1], "side": b["in"].shape[-1],
                        "sideOut": b["steps"][3][-1][0][1].shape[-1], "branches": out})

    # Each branch off, inside the untouched torchvision model, for all photos at once.
    batch = torch.cat([x for _, x in loaded.values()])
    whole = net(batch)
    off = []
    for m, info in zip(MOD, modules):
        start, row = 0, {}
        for b in info["branches"]:
            def zero(_, __, out, a=start, z=start + b["out"]):
                out = out.clone()
                out[:, a:z] = 0
                return out
            hook = m.register_forward_hook(zero)
            row[b["role"]] = net(batch).softmax(1)
            hook.remove()
            start += b["out"]
        off.append(row)

    photo_meta, used = [], set()
    stay = [[None if r not in o else 0 for r in range(4)] for o in off]
    for p, (key, (px, x)) in enumerate(loaded.items()):
        rec, feat = recs[key], feats[key]
        pooled = feat.mean((2, 3))[0]
        logits = net.fc(pooled[None])
        assert torch.allclose(logits, net(x), atol=1e-4) and torch.allclose(logits[0], whole[p], atol=1e-3), "the split-up run must equal the real model"
        classes = logits[0].topk(N).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px, "2b": quantize(rec["2b"][0, STEM["2b"]].numpy()), "3b": quantize(rec["3b"][0, STEM["3b"]].numpy(), bits=16),
                  "4a": quantize(rec["4a"][0, STEM["4a"]].numpy(), bits=16)}
        for k, layer, src in (("2a", net.Conv2d_2a_3x3, "1a"), ("2b", net.Conv2d_2b_3x3, "2a"), ("4a", net.Conv2d_4a_3x3, "3b")):
            rows = [wide(layer, rec[src], rec[f"z{k}"], c, *strongest(rec[f"z{k}"], c), set()) for c in STEM[k]]
            arrays[f"{k}.sums"] = np.array([r[0] for r in rows], np.float32)
        arrays["3b.sums"] = np.array([one(net.Conv2d_3b_1x1, rec["p1"], rec["z3b"], c, *strongest(rec["z3b"], c)) for c in STEM["3b"]], np.float32)
        for i, m in enumerate(MOD):
            b = rec["modules"][i]
            inner, outer, sums, seen = [], [], [], {}
            for role, v, c in DRAWN[i]:
                s, maps = chain(m, b, role, v, c, seen.setdefault((role, v), {}))
                last = [] if KINDS[type(m).__name__][role] == [["max"]] else [maps.pop()]
                if KINDS[type(m).__name__][role][0] == ["avg"]:
                    maps = [b["in"][0, int(s[0][7])]]
                inner += maps
                outer += last
                sums += [n for row in s for n in row]
            # Inner maps all have the module's input size; the last ones may be smaller.
            assert all(a.shape[-1] == modules[i]["side"] for a in inner)
            arrays[f"in{i}"], arrays[f"out{i}"] = quantize(torch.stack(inner).numpy(), bits=16), quantize(torch.stack(outer).numpy(), bits=16)
            arrays[f"sums{i}"] = np.array(sums, np.float32)
        why = []
        for j, k in enumerate(classes):
            part = pooled * net.fc.weight[k]
            best = part.topk(N).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": net.fc.weight[k][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": net.fc.bias[k].item(), "score": logits[0, k].item()})
            arrays[f"why{j}"] = quantize(feat[0, best].numpy(), bits=16)
        runs = []
        for i, o in enumerate(off):
            runs.append([None] * 4)
            for role, q in o.items():
                t = q[p].argmax().item()
                used.add(t)
                stay[i][role] += t == classes[0]
                runs[i][role] = {"probs": [round(v, 6) for v in q[p][classes].tolist()], "best": [t, round(q[p][t].item(), 6)]}
        # Values straight from the model, to check what the page calculates.
        arrays["ref.1a"] = rec["1a"][0, STEM["1a"]].numpy()[:, ::16, ::16]
        arrays["ref.z1a"] = rec["z1a"][0, STEM["1a"]].numpy()[:, ::16, ::16]
        arrays["ref.2a"] = rec["2a"][0, STEM["2a"]].numpy()[:, ::16, ::16]
        arrays["ref.p1"] = rec["p1"][0, STEM["2b"]].numpy()[:, ::8, ::8]
        arrays["ref.p2"] = rec["p2"][0, STEM["4a"]].numpy()[:, ::5, ::5]
        for i, m in enumerate(MOD):
            b, rows = rec["modules"][i], [d for d in DRAWN[i] if d[0] == 3]
            if modules[i]["branches"][-1]["steps"][0][0]["pool"] == "max":
                a = b["steps"][3][0][0][1][0, [c for _, _, c in rows]]
            else:
                src = [int(one(m.branch_pool, b["steps"][3][0][0][1], b["steps"][3][1][0][0], c, *strongest(b["steps"][3][1][0][0], c))[7]) for _, _, c in rows]
                a = b["steps"][3][0][0][1][0, src]
            arrays[f"ref.pool{i}"] = a.numpy()[:, ::3, ::3]
        probs = logits.softmax(1)[0, classes].tolist()
        write_pack("inception-v3", key, arrays, {"classes": classes, "probs": probs, "expSum": logits.double().exp().sum().item(), "why": why, "off": runs})
        photo_meta.append({"id": key, "credit": CREDITS[key]})
        print(key, [(names[c], round(q, 3)) for c, q in zip(classes[:3], probs)])
        for role in range(4):
            print("   role", role, [None if r[role] is None else f"{r[role]['probs'][0]:.2f}" + ("" if r[role]["best"][0] == classes[0] else " " + names[r[role]["best"][0]]) for r in runs])

    # The 7x7 (or 5x5) pattern a pair of small filters makes together, leaving out what stands between them: the gradient of the
    # second filter's result by the first filter's input. Checked for the first drawn row of every branch that has such a pair.
    pairs = {}
    for i, m in enumerate(MOD):
        sums, seen = {}, {}
        for r, (role, v, c) in enumerate(DRAWN[i]):
            steps = KINDS[type(m).__name__][role]
            s, _ = chain(m, recs["cat"]["modules"][i], role, v, c, seen.setdefault((role, v), {}))
            k = {("A", 2): 2, ("C", 1): 2, ("C", 2): 4, ("D", 2): 2}.get((modules[i]["kind"], role))
            if k is None or role in sums:
                continue
            sums[role] = True
            first, second = getattr(m, steps[k - 1][0]).conv, getattr(m, steps[k][0]).conv
            out_map = c if k == len(steps) - 1 else int(s[k + 1][7])
            mid, src = int(s[k][7]), int(s[k - 1][7])
            with torch.enable_grad():
                a = torch.zeros(1, 1, 15, 15, requires_grad=True)
                y = F.conv2d(F.conv2d(a, first.weight[mid, src][None, None]), second.weight[out_map, mid][None, None])
                y[0, 0, 4, 4].backward()
            h, w = first.kernel_size[0] + second.kernel_size[0] - 1, first.kernel_size[1] + second.kernel_size[1] - 1
            pairs[f"ref.pair{i}.{r}"] = a.grad[0, 0, 4 : 4 + h, 4 : 4 + w].numpy()

    params = sum(p.numel() for p in net.parameters())
    helper = sum(p.numel() for p in net.AuxLogits.parameters())
    assert params == W.meta["num_params"]
    gw = GoogLeNet_Weights.IMAGENET1K_V1
    with torch.device("meta"):
        goog = models.googlenet(init_weights=False, aux_logits=False)
    assert sum(p.numel() for p in goog.parameters()) == gw.meta["num_params"]
    convs = lambda model: sum(isinstance(l, torch.nn.Conv2d) for n, l in model.named_modules() if not n.startswith("Aux"))
    compare = [{"name": n, "photo": w.transforms().crop_size[0], "modules": k, "convs": convs(model), "last": model.fc.in_features, "params": q, "ops": w.meta["_ops"],
                "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "top5": w.meta["_metrics"]["ImageNet-1K"]["acc@5"]}
               for n, w, model, k, q in (("GoogLeNet", gw, goog, 9, gw.meta["num_params"]), ("Inception V3", W, net, 11, params - helper))]
    print(*compare, helper, W.meta["_docs"], stay, *modules, sep="\n")
    a, b = net.Conv2d_1a_3x3, net.Conv2d_2a_3x3
    bn = lambda l, k: {f"{k}.{n}": getattr(l.bn, t).numpy() for n, t in (("weight", "weight"), ("bias", "bias"), ("mean", "running_mean"), ("var", "running_var"))}
    write_pack("inception-v3", "model", {"1a.kernels": a.conv.weight.numpy(), **bn(a, "1a"), "2a.kernels": b.conv.weight[STEM["2a"]].numpy(), **bn(b, "2a"), **pairs},
        {"photos": photo_meta, "names": {i: names[i] for i in sorted(used)}, "eps": a.bn.eps, "stem": STEM, "drawn": DRAWN, "modules": modules,
         "stay": stay, "compare": compare, "helper": helper, "weights": str(W), "torch": torch.__version__})
