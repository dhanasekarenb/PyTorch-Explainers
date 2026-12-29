"""Record torchvision's pretrained DenseNet-121 on sample photos: every dense layer, the sums behind the drawn maps, and what
happens to the answer when the new maps of a layer are set to zero for everything after it."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import DenseNet121_Weights, ResNet50_Weights

from common import quantize, write_pack

torch.set_num_threads(4)
W = DenseNet121_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "densenet121-a639ec97.pth" and file.exists(), "the weights must be on disk already"
net = models.densenet121(weights=W).eval()  # torchvision's own loader renames the old keys
f = net.features
names = W.meta["categories"]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
BLOCKS = [list(getattr(f, f"denseblock{i}").values()) for i in range(1, 5)]
TRANS = [getattr(f, f"transition{i}") for i in range(1, 4)]
GROW, N = 32, 10  # new maps per layer, and how many of them are drawn


def first(x):
    return f.pool0(f.relu0(f.norm0(f.conv0(x))))


def run(x, start=0, off=(), record=None):
    """The network from dense block `start` on. `off` holds the (block, layer) pairs whose new maps become 0."""
    for k in range(start, 4):
        begin, news = x, []
        for i, layer in enumerate(BLOCKS[k]):
            # Join all earlier maps, then 1x1 and 3x3 convolutions make 32 new ones.
            mid = layer.conv1(layer.relu1(layer.norm1(torch.cat([begin, *news], 1))))
            new = layer.conv2(layer.relu2(layer.norm2(mid)))
            news.append(torch.zeros_like(new) if (k, i) in off else new)
        x = torch.cat([begin, *news], 1)
        if k < 3:
            t = TRANS[k]
            wide = t.conv(t.relu(t.norm(x)))
            y = t.pool(wide)
        else:
            wide, y = None, F.relu(f.norm5(x))
        if record is not None:
            record.append({"begin": begin[0], "news": [n[0] for n in news], "joined": x[0], "wide": None if wide is None else wide[0], "end": y[0]})
        x = y
    return x


def answer(feat):
    return net.classifier(feat.mean((2, 3)))


def norm_line(bn, c=slice(None)):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return slope[c], (bn.bias - bn.running_mean * slope)[c]


def how(k, i, rec, channels):
    """For the strongest cell of each drawn map: which earlier maps it came from. One row of numbers per map:
    row, col, value, rest | 9 inputs, 9 weights of the strongest middle map | its place in the window, z, slope, shift | the sum per source."""
    layer = BLOCKS[k][i]
    joined = torch.cat([rec["begin"], *rec["news"][:i]])
    read = F.relu(layer.norm1(joined[None]))[0]
    mid = layer.conv1(read[None])
    after = F.pad(layer.relu2(layer.norm2(mid)), (1, 1, 1, 1))[0]
    side, rows = joined.shape[1], []
    for c in channels:
        new = rec["news"][i][c]
        r, q = divmod(new.abs().argmax().item(), side)
        window = after[:, r : r + 3, q : q + 3]
        part = window * layer.conv2.weight[c]
        m = part.sum((1, 2)).abs().argmax().item()
        value = new[r, q].item()
        assert abs(part.sum().item() - value) < 1e-3
        place = part[m].abs().argmax().item()
        y, x = r - 1 + place // 3, q - 1 + place % 3
        terms = read[:, y, x] * layer.conv1.weight[m, :, 0, 0]
        b = rec["begin"].shape[0]
        sources = [terms[:b].sum().item()] + [terms[b + j * GROW : b + (j + 1) * GROW].sum().item() for j in range(i)]
        slope, shift = (v.item() for v in norm_line(layer.norm2, m))
        z = mid[0, m, y, x].item()
        assert abs(sum(sources) - z) < 1e-3 and abs(max(0, z * slope + shift) - window[m].flatten()[place].item()) < 1e-3
        rows.append([r, q, value, value - part[m].sum().item(), *window[m].flatten().tolist(), *layer.conv2.weight[c, m].flatten().tolist(),
                     place, z, slope, shift, *sources])
    return np.array(rows, np.float32)


def first_filters():
    """Ten clear and different filters: smooth ones (neighbouring weights agree), none too similar to another."""
    w = f.conv0.weight
    smooth = (w[:, :, :6, :6] * (w[:, :, :6, 1:] + w[:, :, 1:, :6])).sum((1, 2, 3))
    unit = F.normalize(w.flatten(1), dim=1)
    chosen = []
    for c in smooth.argsort(descending=True).tolist():
        if all((unit[c] @ unit[d]).abs() < 0.55 for d in chosen):
            chosen.append(c)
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


def kept_for_training(model, x):
    """Bytes of values PyTorch really keeps from the way forward, so that it can train on one photo. Weights are not counted."""
    own = {p.untyped_storage().data_ptr() for p in [*model.parameters(), *model.buffers()]}
    kept = {}

    def pack(t):
        s = t.untyped_storage()
        if s.data_ptr() not in own:
            kept[s.data_ptr()] = s.nbytes()
        return t

    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(x)
    assert out.requires_grad
    return sum(kept.values())


photo_meta, used = [], set()
with torch.no_grad():
    FILTERS = first_filters()
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: [] for k in loaded}
    feats = {k: run(first(x), record=recs[k]) for k, (_, x) in loaded.items()}

    def most_varied(pick):
        """The ten maps that vary most over the photos; the same ones for every photo."""
        score = sum(F.normalize(pick(r).std((1, 2)), dim=0) for r in recs.values())
        return sorted(score.topk(N).indices.tolist())

    CHANNELS = [[most_varied(lambda r: r[k]["news"][i]) for i in range(len(BLOCKS[k]))] for k in range(4)]
    ENDS = [most_varied(lambda r: r[k]["end"]) for k in range(4)]
    for key, (px, x) in loaded.items():
        rec, feat = recs[key], feats[key]
        logits = answer(feat)
        assert torch.allclose(logits, net(x), atol=1e-4), "the split-up run must equal the real model"
        pooled = feat.mean((2, 3))[0]
        classes = logits[0].topk(N).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px}
        for k in range(4):
            for i in range(len(BLOCKS[k])):
                arrays[f"new{k}.{i}"] = quantize(rec[k]["news"][i][CHANNELS[k][i]].numpy(), symmetric=True, bits=16)
                arrays[f"how{k}.{i}"] = how(k, i, rec[k], CHANNELS[k][i])
            if k < 3:
                arrays[f"wide{k}"] = quantize(rec[k]["wide"][ENDS[k]].numpy(), symmetric=True, bits=16)
            arrays[f"end{k}"] = quantize(rec[k]["end"][ENDS[k]].numpy(), symmetric=True, bits=16)
        why = []
        for j, c in enumerate(classes):
            part = pooled * net.classifier.weight[c]
            best = part.topk(N).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": net.classifier.weight[c][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": net.classifier.bias[c].item(), "score": logits[0, c].item()})
            arrays[f"why{j}"] = quantize(feat[0, best].numpy(), bits=16)
        off = {"one": [], "rest": []}
        for k in range(4):
            begin = rec[k]["begin"][None]
            n = len(BLOCKS[k])
            for mode in off:
                off[mode].append([])
                for i in range(n):
                    gone = {(k, j) for j in range(i, i + 1 if mode == "one" else n)}
                    p = answer(run(begin, k, gone)).softmax(1)[0]
                    t = p.argmax().item()
                    used.add(t)
                    off[mode][k].append({"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]})
        # One removal done a second way, inside the untouched torchvision model.
        hook = BLOCKS[1][3].register_forward_hook(lambda *a: torch.zeros_like(a[2]))
        again = net(x).softmax(1)[0, classes]
        hook.remove()
        assert np.allclose(again.numpy(), off["one"][1][3]["probs"], atol=1e-4)
        arrays["ref.conv1"] = f.conv0(x)[0, :4, ::16, ::16].numpy()
        arrays["ref.pool"] = first(x)[0, FILTERS].numpy()[:, ::8, ::8]
        probs = logits.softmax(1)[0, classes].tolist()
        write_pack("densenet", key, arrays, {"classes": classes, "probs": probs, "expSum": logits.double().exp().sum().item(), "why": why, "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        print(key, names[classes[0]], round(probs[0], 3))
        for mode in off:
            print("  ", mode, "same answer:", [sum(o["best"][0] == classes[0] for o in b) for b in off[mode]])
            print("      best prob:", [[round(o["probs"][0], 2) for o in b] for b in off[mode]])

sizes = []
for n in (121, 169, 201, 161):
    w = getattr(models, f"DenseNet{n}_Weights").DEFAULT
    with torch.device("meta"):
        m = getattr(models, f"densenet{n}")()
    bl = [getattr(m.features, f"denseblock{i}") for i in range(1, 5)]
    sizes.append({"depth": n, "blocks": [len(b) for b in bl], "growth": bl[0].denselayer1.conv2.out_channels, "params": w.meta["num_params"],
                  "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": w.meta["_ops"]})
res = ResNet50_Weights.IMAGENET1K_V1
x = loaded["cat"][1]
compare = [{"name": "DenseNet-121", "params": W.meta["num_params"], "top1": W.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": W.meta["_ops"], "kept": kept_for_training(net, x)},
           {"name": "ResNet-50", "params": res.meta["num_params"], "top1": res.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": res.meta["_ops"], "kept": kept_for_training(models.resnet50().eval(), x)}]
print(sizes, compare, sep="\n")
blocks = [{"layers": len(b), "in": b[0].norm1.num_features, "side": recs["cat"][k]["begin"].shape[1], "end": recs["cat"][k]["end"].shape[0]} for k, b in enumerate(BLOCKS)]
write_pack("densenet", "model", {"conv1.weight": f.conv0.weight.detach().numpy(), "bn1.weight": f.norm0.weight.detach().numpy(),
    "bn1.bias": f.norm0.bias.detach().numpy(), "bn1.mean": f.norm0.running_mean.numpy(), "bn1.var": f.norm0.running_var.numpy()},
    {"photos": photo_meta, "sizes": sizes, "compare": compare, "dense": blocks, "growth": GROW, "mid": BLOCKS[0][0].conv1.out_channels,
     "names": {i: names[i] for i in sorted(used)}, "filters": FILTERS, "channels": CHANNELS, "ends": ENDS,
     "mean": MEAN.tolist(), "std": STD.tolist(), "weights": str(W), "torch": torch.__version__})
