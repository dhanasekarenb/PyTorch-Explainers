"""Record torchvision's pretrained GoogLeNet on sample photos: the four branches of all nine inception modules, the sums behind
the drawn maps, and the real answer when one branch of one module is set to zero."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import AlexNet_Weights, GoogLeNet_Weights

from common import quantize, write_pack

torch.set_num_threads(4)
W = GoogLeNet_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "googlenet-1378be20.pth" and file.exists(), "the weights must be on disk already"
net = models.googlenet(weights=W).eval()
assert net.transform_input and net.aux1 is None and net.aux2 is None
names = W.meta["categories"]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
NAMES = ["3a", "3b", "4a", "4b", "4c", "4d", "4e", "5a", "5b"]
MODULES = [getattr(net, f"inception{n}") for n in NAMES]
POOL_AFTER = {1: net.maxpool3, 6: net.maxpool4}
N, SHARE, TOP = 10, (3, 3, 2, 2), 5  # maps drawn per layer, how they are spread over the branches, inputs listed per 1x1 sum


def basic(b, x):
    """Convolution, batch norm, ReLU. Returns the raw sums too."""
    z = b.conv(x)
    return z, F.relu(b.bn(z))


def line(bn, c):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = (bn.weight[c] / torch.sqrt(bn.running_var[c] + bn.eps)).item()
    return slope, (bn.bias[c] - bn.running_mean[c] * slope).item()


def branches(m, x):
    """Every step of the four branches."""
    mid3, mid5, pooled = basic(m.branch2[0], x), basic(m.branch3[0], x), m.branch4[0](x)
    ends = [basic(m.branch1, x), basic(m.branch2[1], mid3[1]), basic(m.branch3[1], mid5[1]), basic(m.branch4[1], pooled)]
    return {"in": x, "mid": [None, mid3, mid5, None], "pooled": pooled, "z": [e[0] for e in ends], "out": [e[1] for e in ends]}


def run(x, off=None, record=None):
    """The whole network, step by step. `off` is a (module, branch) whose maps become 0 just before joining."""
    x = net._transform_input(x)
    z1, y1 = basic(net.conv1, x)
    p1 = net.maxpool1(y1)
    z2, y2 = basic(net.conv2, p1)
    z3, y3 = basic(net.conv3, y2)
    x_in, x = x, net.maxpool2(y3)
    if record is not None:
        record.update(input=x_in, z1=z1, p1=p1, z2=z2, y2=y2, z3=z3, y3=y3, p2=x, modules=[])
    for i, m in enumerate(MODULES):
        b = branches(m, x)
        x = torch.cat([torch.zeros_like(o) if (i, j) == off else o for j, o in enumerate(b["out"])], 1)
        if record is not None:
            record["modules"].append(b)
        if i in POOL_AFTER:
            x = POOL_AFTER[i](x)
    return x


def one(b, x, c, r, q):
    """The 1x1 sum of map c at one cell: row, col, sum, slope, shift, value, rest | the biggest inputs: map, value, weight."""
    v, w = x[0, :, r, q], b.conv.weight[c, :, 0, 0]
    part = v * w
    top = part.abs().topk(TOP).indices
    z, (slope, shift) = part.sum().item(), line(b.bn, c)
    value, rest = max(0.0, z * slope + shift), (part.sum() - part[top].sum()).item()
    real_z, real = basic(b, x)
    assert abs(z - real_z[0, c, r, q].item()) < 1e-3 and abs(value - real[0, c, r, q].item()) < 1e-3
    return [r, q, z, slope, shift, value, rest, *top.tolist(), *v[top].tolist(), *w[top].tolist()]


def three(b, x, z, c, used):
    """The 3x3 sum at the strongest cell of map c: row, col, sum, slope, shift, value, rest, one strong middle map, the place of its
    biggest product | nine cells | nine weights. `used` keeps the middle maps of one branch different from each other."""
    side = z.shape[-1]
    r, q = divmod(z[0, c].argmax().item(), side)
    window = F.pad(x, (1, 1, 1, 1))[0, :, r : r + 3, q : q + 3]
    part = window * b.conv.weight[c]
    m = next(i for i in part.sum((1, 2)).abs().argsort(descending=True).tolist() if i not in used)
    used.add(m)
    inside = F.pad(torch.ones(side, side), (1, 1, 1, 1))[r : r + 3, q : q + 3]
    place = (part[m].abs() + inside).where(inside > 0, torch.tensor(-1.0)).argmax().item()
    total, (slope, shift) = part.sum().item(), line(b.bn, c)
    assert abs(total - z[0, c, r, q].item()) < 1e-3
    cell = (r - 1 + place // 3, q - 1 + place % 3)
    return [r, q, total, slope, shift, max(0.0, total * slope + shift), total - part[m].sum().item(), m, place,
            *window[m].flatten().tolist(), *b.conv.weight[c, m].flatten().tolist()], m, cell


def first_filters():
    """Ten clear and different filters: smooth ones (neighbouring weights agree), none too similar to another."""
    w = net.conv1.conv.weight
    smooth = (w[:, :, :6, :6] * (w[:, :, :6, 1:] + w[:, :, 1:, :6])).sum((1, 2, 3))
    unit = F.normalize(w.flatten(1), dim=1)
    chosen = []
    for f in smooth.argsort(descending=True).tolist():
        if all((unit[f] @ unit[c]).abs() < 0.55 for c in chosen):
            chosen.append(f)
        if len(chosen) == N:
            break
    return sorted(chosen)


def load(path):
    im = Image.open(path).convert("RGB")
    s = 224 / min(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.BICUBIC)
    l, t = (im.width - 224) // 2, (im.height - 224) // 2
    px = np.asarray(im.crop((l, t, l + 224, t + 224)), np.uint8)
    return px, torch.tensor(((px / np.float32(255) - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]


def strongest(z, c):
    return divmod(z[0, c].argmax().item(), z.shape[-1])


photo_meta, used = [], set()
stay = [[0] * 4 for _ in NAMES]  # on how many photos the answer survives without a branch
with torch.no_grad():
    FILTERS = first_filters()
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: {} for k in loaded}
    feats = {k: run(x, record=recs[k]) for k, (_, x) in loaded.items()}

    def most_varied(pick, n):
        """The maps that vary most over the photos; the same ones for every photo."""
        score = sum(F.normalize(pick(r)[0].std((1, 2)), dim=0) for r in recs.values())
        return sorted(score.topk(n).indices.tolist())

    SECOND, THIRD = most_varied(lambda r: r["y2"], N), most_varied(lambda r: r["y3"], N)
    CHANNELS = [[most_varied(lambda r: r["modules"][i]["out"][j], SHARE[j]) for j in range(4)] for i in range(9)]
    for key, (px, x) in loaded.items():
        rec, feat = recs[key], feats[key]
        pooled = feat.mean((2, 3))[0]
        logits = net.fc(pooled[None])
        assert torch.allclose(logits, net(x), atol=1e-4), "the split-up run must equal the real model"
        classes = logits[0].topk(N).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px, "conv2": quantize(rec["y2"][0, SECOND].numpy(), bits=16), "conv3": quantize(rec["y3"][0, THIRD].numpy(), bits=16)}
        arrays["conv2.one"] = np.array([one(net.conv2, rec["p1"], c, *strongest(rec["z2"], c)) for c in SECOND], np.float32)
        arrays["conv3.three"] = np.array([three(net.conv3, rec["y2"], rec["z3"], c, set())[0] for c in THIRD], np.float32)
        for i, (m, b) in enumerate(zip(MODULES, rec["modules"])):
            ones, threes, mids, sources = [], [], [], []
            for j in range(4):
                seen = set()
                for c in CHANNELS[i][j]:
                    if j in (1, 2):
                        first, second = (m.branch2, m.branch3)[j - 1]
                        row, mid, cell = three(second, b["mid"][j][1], b["z"][j], c, seen)
                        threes.append(row)
                        mids.append(b["mid"][j][1][0, mid])
                        ones.append(one(first, b["in"], mid, *cell))
                        assert abs(ones[-1][5] - row[9 + row[8]]) < 1e-3, "both cards must show the same value"
                    else:
                        layer, inp = (m.branch1, b["in"]) if j == 0 else (m.branch4[1], b["pooled"])
                        ones.append(one(layer, inp, c, *strongest(b["z"][j], c)))
                        if j == 3:
                            sources.append(b["in"][0, int(ones[-1][7])])  # the input that added most, before pooling
            arrays[f"out{i}"] = quantize(torch.cat([o[0, c] for o, c in zip(b["out"], CHANNELS[i])]).numpy(), bits=16)
            arrays[f"mid{i}"] = quantize(torch.stack(mids).numpy(), bits=16)
            arrays[f"src{i}"] = quantize(torch.stack(sources).numpy(), bits=16)
            arrays[f"one{i}"], arrays[f"three{i}"] = np.array(ones, np.float32), np.array(threes, np.float32)
        why = []
        for j, k in enumerate(classes):
            part = pooled * net.fc.weight[k]
            best = part.topk(N).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": net.fc.weight[k][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": net.fc.bias[k].item(), "score": logits[0, k].item()})
            arrays[f"why{j}"] = quantize(feat[0, best].numpy(), bits=16)
        # Each branch off, inside the untouched torchvision model. A second way of doing it must agree.
        off = []
        for i, m in enumerate(MODULES):
            off.append([])
            for j in range(4):
                hook = getattr(m, f"branch{j + 1}").register_forward_hook(lambda *a: torch.zeros_like(a[2]))
                p = net(x).softmax(1)[0]
                hook.remove()
                if j == i % 4:
                    assert torch.allclose(p, net.fc(run(x, off=(i, j)).mean((2, 3))).softmax(1)[0], atol=1e-4)
                t = p.argmax().item()
                used.add(t)
                stay[i][j] += t == classes[0]
                off[i].append({"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]})
        # Values straight from the model, to check what the page calculates.
        arrays["ref.conv1"] = rec["z1"][0, :4, ::16, ::16].numpy()
        arrays["ref.pool1"] = rec["p1"][0, FILTERS].numpy()[:, ::5, ::5]
        arrays["ref.pool2"] = rec["p2"][0, THIRD].numpy()[:, ::3, ::3]
        for i in POOL_AFTER:
            flat = [c + sum(o.shape[1] for o in rec["modules"][i]["out"][:j]) for j in range(4) for c in CHANNELS[i][j]]
            arrays[f"ref.after{i}"] = rec["modules"][i + 1]["in"][0, flat].numpy()
        for i in range(9):
            c = [int(v) for v in arrays[f"one{i}"][8:, 7]]
            arrays[f"ref.pooled{i}"] = rec["modules"][i]["pooled"][0, c].numpy()[:, ::3, ::3]
        arrays["ref.average"] = pooled[[c + sum(o.shape[1] for o in rec["modules"][8]["out"][:j]) for j in range(4) for c in CHANNELS[8][j]]].numpy()
        probs = logits.softmax(1)[0, classes].tolist()
        write_pack("googlenet", key, arrays, {"classes": classes, "probs": probs, "expSum": logits.double().exp().sum().item(), "why": why, "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        print(key, [(names[c], round(p, 3)) for c, p in zip(classes[:3], probs)])
        for j in range(4):
            print("   branch", j + 1, [f"{o[j]['probs'][0]:.2f}" + ("" if o[j]["best"][0] == classes[0] else " " + names[o[j]["best"][0]]) for o in off])

    modules = []
    for n, m, b in zip(NAMES, MODULES, recs["cat"]["modules"]):
        side = b["in"].shape[-1]
        layers = [m.branch1, *m.branch2, *m.branch3, m.branch4[1]]
        assert m.branch3[1].conv.kernel_size == (3, 3)
        modules.append({"name": n, "in": b["in"].shape[1], "side": side, "out": [o.shape[1] for o in b["out"]],
                        "mid": [m.branch2[0].conv.out_channels, m.branch3[0].conv.out_channels],
                        "ops": [l.conv.weight.numel() * side * side for l in layers]})
    alex = AlexNet_Weights.IMAGENET1K_V1
    compare = []
    for name, year, w, model in (("GoogLeNet", 2014, W, net), ("AlexNet", 2012, alex, models.alexnet())):
        params = sum(p.numel() for p in model.parameters())
        assert params == w.meta["num_params"]
        full = sum(p.numel() for l in model.modules() if isinstance(l, torch.nn.Linear) for p in l.parameters())
        compare.append({"name": name, "year": year, "params": params, "full": full, "ops": w.meta["_ops"],
                        "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "top5": w.meta["_metrics"]["ImageNet-1K"]["acc@5"]})
    print(modules, compare, stay, sep="\n")
    c1 = net.conv1
    write_pack("googlenet", "model", {"conv1.weight": c1.conv.weight.numpy(), "bn1.weight": c1.bn.weight.numpy(), "bn1.bias": c1.bn.bias.numpy(),
        "bn1.mean": c1.bn.running_mean.numpy(), "bn1.var": c1.bn.running_var.numpy()},
        {"photos": photo_meta, "compare": compare, "modules": modules, "eps": c1.bn.eps, "names": {i: names[i] for i in sorted(used)}, "filters": FILTERS,
         "second": SECOND, "third": THIRD, "channels": CHANNELS, "stay": stay, "weights": str(W), "torch": torch.__version__})
