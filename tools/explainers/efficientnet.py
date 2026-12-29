"""Record torchvision's pretrained EfficientNet-B0 on sample photos: every block, its channel dials (squeeze and excitation), and the
answer when a block's dials are held still. B1 to B7 are only built without weights, to read their real sizes."""
import inspect
import re
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights
from torchvision.models.efficientnet import MBConv

from common import quantize, write_pack

torch.set_num_threads(4)
W = EfficientNet_B0_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "efficientnet_b0_rwightman-7f5810bc.pth" and file.exists(), "the weights must be on disk already"
net = models.efficientnet_b0()
net.load_state_dict(torch.load(file, weights_only=True))
net.eval()
names = W.meta["categories"]
tf = W.transforms()
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
N = 10  # channels drawn per layer
BLOCKS = [(s, b) for s in range(1, 8) for b in net.features[s]]
STAGE = [s - 1 for s, _ in BLOCKS]


def parts(b):
    """widen (or None), depthwise, squeeze and excitation, narrow."""
    p = list(b.block)
    return p if len(p) == 4 else [None, *p]


def line(bn, c=slice(None)):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return slope[c].numpy(), (bn.bias - bn.running_mean * slope)[c].numpy()


def load(path):
    im = Image.open(path).convert("RGB")
    crop = TF.center_crop(TF.resize(im, tf.resize_size, interpolation=tf.interpolation, antialias=tf.antialias), tf.crop_size)
    px = np.asarray(crop, np.uint8)
    x = tf(im)
    assert torch.allclose(TF.normalize(torch.tensor(px).permute(2, 0, 1) / 255, tf.mean, tf.std), x, atol=1e-6)
    return px, x[None]


def record(x):
    """The network taken apart. `wide` and `change` are after batch norm and before any curve."""
    x = first = net.features[0](x)
    rec = []
    for _, b in BLOCKS:
        widen, depth, se, narrow = parts(b)
        wide = None if widen is None else widen[1](widen[0](x))
        read = x if wide is None else F.silu(wide)
        dw = depth(read)
        avg = dw.mean((2, 3), keepdim=True)
        hidden = se.fc1(avg)
        dial = torch.sigmoid(se.fc2(F.silu(hidden)))
        turned = dw * dial
        raw = narrow[0](turned)
        change = narrow[1](raw)
        y = change + x if b.use_res_connect else change
        rec.append({"in": x[0], "wide": None if wide is None else wide[0], "dw": dw[0], "avg": avg[0, :, 0, 0], "hidden": hidden[0, :, 0, 0],
                    "dial": dial[0, :, 0, 0], "turned": turned[0], "raw": raw[0], "change": change[0], "out": y[0]})
        x = y
    last = net.features[8][1](net.features[8][0](x))
    return first, rec, last


def held(x, dials):
    """17 runs of the untouched torchvision model: one with the dials of each block held, and one with all of them held.
    Blocks that are not held set their own dials from what reaches them, as always."""
    def hook(i, d):
        def replace(module, args, o):
            o = o.clone()
            o[[i, 16]] = d[:, None, None]
            return o
        return replace
    hooks = [parts(BLOCKS[i][1])[2].scale_activation.register_forward_hook(hook(i, d)) for i, d in enumerate(dials)]
    p = net(x.expand(17, -1, -1, -1)).softmax(1)
    for h in hooks:
        h.remove()
    return p


def held_alone(x, i, d):
    """One such run on its own, to check the batch."""
    h = parts(BLOCKS[i][1])[2].scale_activation.register_forward_hook(lambda m, a, o: d.view(1, -1, 1, 1))
    p = net(x).softmax(1)[0]
    h.remove()
    return p


def spread(maps):
    """How much each map varies, made comparable between photos."""
    return sum(F.normalize(m.flatten(1).std(1), dim=0) for m in maps)


def samples(a, n=7):
    """A few cells of each map, for the check on the page's sums."""
    k = a.shape[-1] // n
    return a[:, ::k, ::k].numpy()


photo_meta, used = [], set()
kept = {m: [0, 0] for m in ("one", "same", "usual")}  # same answer, over all photos: single blocks, and all 16 held at once
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    taken = {k: record(x) for k, (_, x) in loaded.items()}
    # A shortcut keeps each channel in its place, so one stage shows the same ten channels in all its blocks.
    OUT = [sorted(spread([t[1][i]["out"] for t in taken.values() for i in range(16) if STAGE[i] == s]).topk(N).indices.tolist()) for s in range(7)]
    # Inside a block: of the busier half of the channels, the ten whose dials differ most between the photos.
    INNER = []
    for i in range(16):
        busy = spread([t[1][i]["dw"] for t in taken.values()])
        dial = torch.stack([t[1][i]["dial"] for t in taken.values()])
        INNER.append(sorted(torch.where(busy >= busy.median(), dial.max(0).values - dial.min(0).values, -1.0).topk(N).indices.tolist()))
    LAST = sorted(spread([F.silu(t[2][0]) for t in taken.values()]).topk(N).indices.tolist())
    usual = [torch.stack([t[1][i]["dial"] for t in taken.values()]).mean(0) for i in range(16)]

    model_arrays, blocks = {}, []
    c0 = net.features[0]
    model_arrays["conv1"] = c0[0].weight.numpy()
    model_arrays["conv1.slope"], model_arrays["conv1.shift"] = line(c0[1])
    for i, (s, b) in enumerate(BLOCKS):
        widen, depth, se, narrow = parts(b)
        inp = INNER[0] if i == 0 else OUT[STAGE[i - 1]]
        c, o = INNER[i], OUT[STAGE[i]]
        if widen is not None:
            # Block 2 reads the 16 maps of block 1, which the browser makes itself, so it gets every weight.
            model_arrays[f"b{i}.widen"] = widen[0].weight[c][:, inp, 0, 0].numpy()
            model_arrays[f"b{i}.widen.slope"], model_arrays[f"b{i}.widen.shift"] = line(widen[1], c)
            if i == 1:
                model_arrays["b1.widen.all"] = widen[0].weight[c][:, :, 0, 0].numpy()
        d = slice(None) if i == 0 else c
        model_arrays[f"b{i}.depth"] = depth[0].weight[d][:, 0].numpy()
        model_arrays[f"b{i}.depth.slope"], model_arrays[f"b{i}.depth.shift"] = line(depth[1], d)
        model_arrays[f"b{i}.fc1"], model_arrays[f"b{i}.fc1.bias"] = se.fc1.weight[:, c, 0, 0].numpy(), se.fc1.bias.numpy()
        model_arrays[f"b{i}.fc2"], model_arrays[f"b{i}.fc2.bias"] = se.fc2.weight[c][:, :, 0, 0].numpy(), se.fc2.bias[c].numpy()
        model_arrays[f"b{i}.narrow"] = narrow[0].weight[o][:, c, 0, 0].numpy()
        model_arrays[f"b{i}.narrow.slope"], model_arrays[f"b{i}.narrow.shift"] = line(narrow[1], o)
        if i == 0:
            model_arrays["b0.narrow.all"] = narrow[0].weight[:, :, 0, 0].numpy()
            model_arrays["b0.narrow.all.slope"], model_arrays["b0.narrow.all.shift"] = line(narrow[1])
        r = taken["cat"][1][i]
        blocks.append({"stage": s - 1, "in": r["in"].shape[0], "wide": r["dw"].shape[0], "out": r["out"].shape[0], "squeeze": se.fc1.out_channels,
                       "kernel": depth[0].kernel_size[0], "stride": depth[0].stride[0], "from": r["in"].shape[1], "side": r["dw"].shape[1],
                       "shortcut": b.use_res_connect, "widen": widen is not None})
    model_arrays["last"] = net.features[8][0].weight[LAST][:, OUT[6], 0, 0].numpy()
    model_arrays["last.slope"], model_arrays["last.shift"] = line(net.features[8][1], LAST)

    for key, (px, x) in loaded.items():
        first, rec, last = taken[key]
        feat = F.silu(last)
        pooled = feat.mean((2, 3))[0]
        fc = net.classifier[1]
        logits = fc(pooled[None])
        assert torch.allclose(logits, net(x), atol=1e-4), "the split-up run must equal the real model"
        probs = logits.softmax(1)[0]
        classes = logits[0].topk(N).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px}
        for i, r in enumerate(rec):
            c, o = INNER[i], OUT[STAGE[i]]
            se = parts(BLOCKS[i][1])[2]
            if i > 1:
                # A range of its own for each map: the sums that are read back from these values need the precision.
                for j, k in enumerate(c):
                    arrays[f"b{i}.wide{j}"] = quantize(r["wide"][k].numpy(), symmetric=True, bits=16)
            if i > 0:
                arrays[f"b{i}.change"] = quantize(r["change"][o].numpy(), symmetric=True, bits=16)
            arrays[f"b{i}.dials"] = r["dial"].numpy()
            arrays[f"b{i}.averages"] = r["avg"].numpy()
            arrays[f"b{i}.hidden"] = r["hidden"].numpy()
            others = torch.ones(len(r["avg"]), dtype=bool)
            others[c] = False
            # What all channels that are not drawn add to each number of the first small layer.
            arrays[f"b{i}.others"] = (se.fc1.weight[:, others, 0, 0] @ r["avg"][others]).numpy()
            arrays[f"ref.b{i}.dw"], arrays[f"ref.b{i}.out"] = samples(r["dw"][c]), samples(r["out"][o])
            # The part of the 1x1 sums that comes from channels that are not drawn, added up on its own.
            arrays[f"ref.b{i}.narrow"] = samples(torch.einsum("oc,chw->ohw", parts(BLOCKS[i][1])[3][0].weight[o][:, others, 0, 0], r["turned"][others]))
            if i > 0:
                more = torch.ones(r["in"].shape[0], dtype=bool)
                more[OUT[STAGE[i - 1]]] = False
                arrays[f"ref.b{i}.widen"] = samples(torch.einsum("oc,chw->ohw", parts(BLOCKS[i][1])[0][0].weight[c][:, more, 0, 0], r["in"][more]))
        arrays["last"] = quantize(last[0, LAST].numpy(), symmetric=True, bits=16)
        more = torch.ones(320, dtype=bool)
        more[OUT[6]] = False
        arrays["ref.last"] = torch.einsum("oc,chw->ohw", net.features[8][0].weight[LAST][:, more, 0, 0], rec[15]["out"][more]).numpy()
        arrays["ref.first"] = samples(first[0])
        arrays["ref.averages"] = pooled[LAST].numpy()
        # Why each class got its score: the ten channels that added most to it, and everything else together.
        why = []
        for j, k in enumerate(classes):
            part = pooled * fc.weight[k]
            best = part.topk(N).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": fc.weight[k][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": fc.bias[k].item(), "score": logits[0, k].item()})
            arrays[f"why{j}"] = quantize(feat[0, best].numpy(), symmetric=True, bits=16)
        # one: every dial at 1. same: every channel gets the block's average dial. usual: each channel keeps its average over the photos.
        hold = {"one": [torch.ones_like(r["dial"]) for r in rec], "same": [torch.full_like(r["dial"], r["dial"].mean().item()) for r in rec], "usual": usual}
        real = [r["dial"] for r in rec]
        assert torch.allclose(held(x, real), probs.expand(17, -1), atol=1e-4)
        off = {}
        for mode, dials in hold.items():
            off[mode] = []
            runs = held(x, dials)
            assert all(torch.allclose(runs[i], held_alone(x, i, dials[i]), atol=1e-4) for i in (0, 7))
            for p in runs:
                t = p.argmax().item()
                used.add(t)
                kept[mode][len(off[mode]) == 16] += t == classes[0]
                off[mode].append({"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]})
        write_pack("efficientnet", key, arrays, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(), "why": why, "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key], "dials": [[round(r["dial"][c].item(), 5) for c in INNER[i]] for i, r in enumerate(rec)]})
        print(key, [(names[c], round(probs[c].item(), 3)) for c in classes[:3]])
        for mode in off:
            print("  ", mode, "same answer", sum(o["best"][0] == classes[0] for o in off[mode][:16]), [round(o["probs"][0], 2) for o in off[mode]], names[off[mode][16]["best"][0]])

    for i in range(16):
        d = torch.stack([t[1][i]["dial"] for t in taken.values()])
        print(i + 1, "dials min/mean/max %.3f %.3f %.3f" % (d.min(), d.mean(), d.max()), "drawn, by photo:", d[:, INNER[i][:4]].numpy().round(2).tolist())

    sizes = []
    for n in range(8):
        w = getattr(models, f"EfficientNet_B{n}_Weights").IMAGENET1K_V1  # facts only, nothing is loaded
        make = getattr(models, f"efficientnet_b{n}")
        with torch.device("meta"):
            m = make()
        assert sum(p.numel() for p in m.parameters()) == w.meta["num_params"]
        width, depth = (float(re.search(rf"{k}_mult=([\d.]+)", inspect.getsource(make))[1]) for k in ("width", "depth"))
        sizes.append({"name": f"B{n}", "width": width, "depth": depth, "blocks": [len(m.features[s]) for s in range(1, 8)],
                      "channels": [m.features[s][0].out_channels for s in range(1, 8)], "first": m.features[0][0].out_channels, "last": m.features[8][0].out_channels,
                      "layers": sum(isinstance(k, (torch.nn.Conv2d, torch.nn.Linear)) for k in m.modules()), "picture": w.transforms().crop_size[0],
                      "params": w.meta["num_params"], "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": w.meta["_ops"]})
        print(sizes[-1])
assert all(isinstance(b, MBConv) for _, b in BLOCKS)
write_pack("efficientnet", "model", model_arrays, {"photos": photo_meta, "sizes": sizes, "blocks": blocks, "names": {i: names[i] for i in sorted(used)},
    "inner": INNER, "outs": OUT, "last": LAST, "kept": kept, "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})
