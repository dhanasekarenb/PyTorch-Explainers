"""Record torchvision's pretrained ConvNeXt-Tiny on sample photos: ten maps of every step of all 18 blocks, the full sums at one
place per block, and what happens to the answer when a part of a block is taken out or its 7x7 filter is cut to 3x3."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import ConvNeXt_Base_Weights, ConvNeXt_Large_Weights, ConvNeXt_Small_Weights, ConvNeXt_Tiny_Weights, ResNet50_Weights, ViT_B_16_Weights
from torchvision.models.convnext import CNBlock

from common import quantize, write_pack

torch.set_num_threads(4)
W = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "convnext_tiny-983f1562.pth" and file.exists(), "the weights must be on disk already"
net = models.convnext_tiny()
net.load_state_dict(torch.load(file, weights_only=True))
net.eval()
names = W.meta["categories"]
prepare = W.transforms()
MEAN, STD = np.array(prepare.mean, np.float32), np.array(prepare.std, np.float32)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
PATCH, STAGES, SHRINKS = net.features[0], [net.features[i] for i in (1, 3, 5, 7)], [net.features[i] for i in (2, 4, 6)]
BLOCKS = [b for s in STAGES for b in s]
assert [len(s) for s in STAGES] == [3, 3, 9, 3] and all(isinstance(b, CNBlock) for b in BLOCKS)
STAGE_OF = [i for i, s in enumerate(STAGES) for _ in s]
FIRST_OF = [0, 3, 6, 15]
ROWS = 10  # maps drawn per layer
EPS = 1e-6


def parts(b):
    """(7x7 depthwise filter, layer norm, widen, narrow) of a block."""
    conv, _, norm, widen, act, narrow, _ = b.block
    assert conv.groups == conv.in_channels and norm.eps == EPS and isinstance(act, nn.GELU)
    return conv, norm, widen, narrow


def filtered(conv, x, keep):
    """The depthwise filter; with keep = 3 or 5 only the middle of its 7x7 weights is left."""
    w = conv.weight
    if keep:
        e = (7 - keep) // 2
        mask = torch.zeros(7, 7)
        mask[e : 7 - e, e : 7 - e] = 1
        w = w * mask
    return F.conv2d(x, w, conv.bias, padding=3, groups=conv.groups)


def run(x, start=0, off=None, mode=None, record=None):
    """The blocks from `start` on, for a map stack as it enters block `start`. `off` is the changed block, or "all"."""
    for i in range(start, 18):
        if i in FIRST_OF[1:] and i != start:
            y = SHRINKS[STAGE_OF[i] - 1](x)
            if record is not None:
                record["shrinks"].append({"in": x[0], "normed": SHRINKS[STAGE_OF[i] - 1][0](x)[0], "out": y[0]})
            x = y
        conv, norm, widen, narrow = parts(BLOCKS[i])
        hit = off == "all" or i == off
        f = filtered(conv, x, int(mode[1]) if hit and mode[0] == "k" else 0)
        n = norm(f.permute(0, 2, 3, 1))
        z = widen(n)
        g = F.gelu(z)
        t = narrow(g).permute(0, 3, 1, 2)
        change = BLOCKS[i].layer_scale * t
        y = change if hit and mode == "shortcut" else x if hit and mode == "change" else x + change
        if record is not None:
            back = lambda a: a[0].permute(2, 0, 1).contiguous()
            record["blocks"].append({"in": x[0], "filter": f[0], "norm": back(n), "wide": back(z), "gelu": back(g), "narrow": t[0], "change": change[0], "out": y[0]})
        x = y
    return x


def answer(x):
    return net.classifier(x.mean((2, 3), keepdim=True))


def load(path):
    x = prepare(Image.open(path).convert("RGB"))
    px = np.round((x.numpy().transpose(1, 2, 0) * STD + MEAN) * 255).astype(np.uint8)
    again = torch.tensor(((px / np.float32(255) - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)
    assert torch.allclose(again, x, atol=1e-5), "the stored pixels must give the model's own input"
    return px, again[None]


def distinct(stacks, n, calm=False):
    """The n channels that vary most over the photos, without near copies of each other. `stacks` holds one C x H x W per photo.
    `calm` prefers maps with shapes in them: not one flat colour, and not only fine grain."""
    flat = torch.cat([s.flatten(1) for s in stacks], 1)
    if calm:
        shapes = sum(F.avg_pool2d(s[None], 2)[0].flatten(1).std(1) / s.flatten(1).std(1) for s in stacks)
        score = shapes / len(stacks) - flat.mean(1).abs() / flat.std(1)
    else:
        score = sum(F.normalize(s.flatten(1).std(1), dim=0) for s in stacks)
    unit = F.normalize(flat - flat.mean(1, keepdim=True), dim=1)
    chosen = []
    for c in score.argsort(descending=True).tolist():
        if all((unit[c] @ unit[d]).abs() < 0.8 for d in chosen):
            chosen.append(c)
        if len(chosen) == n:
            return sorted(chosen)
    raise AssertionError("not enough different maps")


def spread(f):
    """What layer norm subtracts and divides by, at every place."""
    return f.mean(0), torch.sqrt(f.var(0, unbiased=False) + EPS)


def busiest(strength):
    """The strongest place of an H x W map, away from its border."""
    side = strength.shape[0]
    e = side // 4
    at = strength[e : side - e, e : side - e].flatten().argmax().item()
    return e + at // (side - 2 * e), e + at % (side - 2 * e)


def pick(maps):
    """12 evenly spaced cells per map, to check the browser's sums."""
    f = maps.flatten(1)
    return f[:, :: f.shape[1] // 12][:, :12].numpy()


def params(m):
    return sum(p.numel() for p in m.parameters())


photo_meta, used = [], set()
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: {"shrinks": [], "blocks": []} for k in loaded}
    begin = {k: PATCH(x) for k, (_, x) in loaded.items()}
    feats = {k: run(b, record=recs[k]) for k, b in begin.items()}
    # A row keeps its channel through a whole stage, because the shortcut adds each map to itself.
    THIN = [distinct([torch.cat([recs[k]["blocks"][i]["out"] for i in range(18) if STAGE_OF[i] == s], 2) for k in recs], ROWS, calm=True) for s in range(4)]
    WIDE = [distinct([recs[k]["blocks"][i]["gelu"] for k in recs], ROWS) for i in range(18)]

    for key, (px, x) in loaded.items():
        rec = recs[key]
        logits = answer(feats[key])
        assert torch.allclose(logits, net(x), atol=1e-4), "the split-up run must equal the real model"
        classes = logits[0].topk(10).indices.tolist()
        used.update(classes)
        arrays, refs = {"pixels": px}, {"filter": [], "norm": [], "gelu": [], "out": []}
        raw = PATCH[0](x)[0]
        arrays["patch.mean"], arrays["patch.sd"] = [quantize(v.numpy(), bits=16) for v in spread(raw)]
        arrays["ref.patch.raw"], arrays["ref.patch"] = pick(raw[THIN[0]]), pick(begin[key][0, THIN[0]])
        spots = []
        for i, r in enumerate(rec["blocks"]):
            tc = THIN[STAGE_OF[i]]
            side = r["in"].shape[1]
            for name, v in zip(("mean", "sd"), spread(r["filter"])):
                arrays[f"{name}{i}"] = quantize(v.numpy(), bits=16)
            arrays[f"wide{i}"] = quantize(r["wide"][WIDE[i]].numpy(), symmetric=True, bits=16)
            arrays[f"narrow{i}"] = quantize(r["narrow"][tc].numpy(), symmetric=True, bits=16)
            # One place per block, where the change is largest. All channels are kept there, so every sum can be redone.
            y, c = busiest(r["change"].norm(dim=0))
            spots.append([y, c])
            at = y * side + c
            arrays[f"spot{i}.filter"] = r["filter"].flatten(1)[:, at].numpy()
            arrays[f"spot{i}.gelu"] = r["gelu"].flatten(1)[:, at].numpy()
            arrays[f"ref.spot{i}.wide"] = r["wide"].flatten(1)[WIDE[i], at].numpy()
            arrays[f"ref.spot{i}.narrow"] = r["narrow"].flatten(1)[tc, at].numpy()
            for name, rows in (("filter", tc), ("norm", tc), ("gelu", WIDE[i]), ("out", tc)):
                refs[name].append(pick(r[name][rows]))
        for name, v in refs.items():
            arrays[f"ref.{name}"] = np.stack(v)
        shrink_spots = []
        for s, r in enumerate(rec["shrinks"]):
            rows = THIN[s + 1]
            arrays[f"shrink{s}"] = quantize(r["out"][rows].numpy(), symmetric=True, bits=16)
            y, c = busiest(r["out"][rows].abs().sum(0))
            shrink_spots.append([y, c])
            arrays[f"shrink{s}.in"] = r["normed"][:, 2 * y : 2 * y + 2, 2 * c : 2 * c + 2].contiguous().numpy()
            arrays[f"ref.shrink{s}"] = r["out"][rows, y, c].numpy()

        norm, _, fc = net.classifier
        pooled = feats[key][0].mean((1, 2))
        normed = norm(pooled[None, :, None, None])[0, :, 0, 0]
        mean, sd = [v.item() for v in spread(pooled[:, None])]
        why = []
        for j, c in enumerate(classes):
            part = normed * fc.weight[c]
            best = part.topk(8).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "normed": normed[best].tolist(), "weight": fc.weight[c][best].tolist(),
                        "slope": norm.weight[best].tolist(), "shift": norm.bias[best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": fc.bias[c].item(), "score": logits[0, c].item()})
            arrays[f"why{j}"] = quantize(feats[key][0, best].numpy(), bits=16)

        def result(p):
            t = p.argmax().item()
            used.add(t)
            return {"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]}

        off = {m: [result(answer(run(rec["blocks"][i]["in"][None], i, i, m)).softmax(1)[0]) for i in range(18)] for m in ("change", "shortcut", "k3")}
        everywhere = {m: result(answer(run(begin[key], 0, "all", m)).softmax(1)[0]) for m in ("k3", "k5")}
        # The same changes made a second way, inside the untouched torchvision model.
        for mode, i, edit in (("shortcut", 7, lambda m, a, y: y - a[0]), ("change", 4, lambda m, a, y: a[0])):
            hook = BLOCKS[i].register_forward_hook(edit)
            again = net(x).softmax(1)[0, classes]
            hook.remove()
            assert np.allclose(again.numpy(), off[mode][i]["probs"], atol=1e-4), (mode, i)
        copy = models.convnext_tiny().eval()
        copy.load_state_dict(net.state_dict())
        for b in copy.modules():
            if isinstance(b, CNBlock):
                w = b.block[0].weight
                small = nn.Conv2d(w.shape[0], w.shape[0], 3, padding=1, groups=w.shape[0])
                small.weight.copy_(w[:, :, 2:5, 2:5])
                small.bias.copy_(b.block[0].bias)
                b.block[0] = small
        assert np.allclose(copy(x).softmax(1)[0, classes].numpy(), everywhere["k3"]["probs"], atol=1e-4), "a real 3x3 layer must agree"

        probs = logits.softmax(1)[0, classes].tolist()
        write_pack("convnext", key, arrays, {"classes": classes, "probs": probs, "expSum": logits.double().exp().sum().item(), "why": why, "end": [mean, sd],
                                             "off": off, "all": everywhere, "spots": spots, "shrinkSpots": shrink_spots})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        print(key, [(names[c], round(p, 3)) for c, p in zip(classes[:3], probs)], {m: (names[r["best"][0]], round(r["best"][1], 2)) for m, r in everywhere.items()})
        for mode in off:
            print("  ", mode, [(round(o["probs"][0], 2), names[o["best"][0]] if o["best"][0] != classes[0] else "=") for o in off[mode]])

    weights = {"patch.weight": PATCH[0].weight[THIN[0]].numpy(), "patch.bias": PATCH[0].bias[THIN[0]].numpy(),
               "patch.line": torch.stack([PATCH[1].weight, PATCH[1].bias], 1)[THIN[0]].numpy()}
    blocks = []
    for i, b in enumerate(BLOCKS):
        conv, norm, widen, narrow = parts(b)
        tc, wc = THIN[STAGE_OF[i]], WIDE[i]
        weights[f"filter{i}.weight"], weights[f"filter{i}.bias"] = conv.weight[tc, 0].numpy(), conv.bias[tc].numpy()
        weights[f"norm{i}"] = torch.stack([norm.weight, norm.bias], 1).numpy()
        weights[f"widen{i}.weight"], weights[f"widen{i}.bias"] = quantize(widen.weight[wc].numpy(), symmetric=True, bits=16), widen.bias[wc].numpy()
        weights[f"narrow{i}.weight"], weights[f"narrow{i}.bias"] = quantize(narrow.weight[tc].numpy(), symmetric=True, bits=16), narrow.bias[tc].numpy()
        weights[f"scale{i}"] = b.layer_scale[tc, 0, 0].numpy()
        size = conv.weight.abs()
        blocks.append({"maps": conv.in_channels, "wide": widen.out_features, "side": recs["cat"]["blocks"][i]["in"].shape[1], "stage": STAGE_OF[i],
                       "weights": params(b), "steps": [params(conv), params(norm), params(widen), params(narrow), b.layer_scale.numel()],
                       "scale": [b.layer_scale.min().item(), b.layer_scale.max().item()],
                       "middle": (size[:, :, 2:5, 2:5].sum() / size.sum()).item()})
    for s, d in enumerate(SHRINKS):
        weights[f"shrink{s}.weight"], weights[f"shrink{s}.bias"] = quantize(d[1].weight[THIN[s + 1]].numpy(), symmetric=True, bits=16), d[1].bias[THIN[s + 1]].numpy()

# The two blocks ConvNeXt is compared with, counted from torchvision's own models.
res, vit = models.resnet50().layer1[1], models.vit_b_16().encoder.layers[0]
blocks_of = {"resnet": params(res), "convnext": blocks[0]["weights"], "vit": params(vit)}
assert (res.conv1.in_channels, res.conv2.in_channels, res.conv2.groups) == (256, 64, 1) and vit.mlp[0].in_features == 768 and vit.mlp[0].out_features == 3072
sizes = [{"name": n, "params": w.meta["num_params"], "ops": w.meta["_ops"], "file": w.meta["_file_size"], "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"]}
         for n, w in (("ConvNeXt-Tiny", W), ("ConvNeXt-Small", ConvNeXt_Small_Weights.IMAGENET1K_V1), ("ConvNeXt-Base", ConvNeXt_Base_Weights.IMAGENET1K_V1),
                      ("ConvNeXt-Large", ConvNeXt_Large_Weights.IMAGENET1K_V1), ("ResNet-50", ResNet50_Weights.IMAGENET1K_V2), ("ViT-B/16", ViT_B_16_Weights.IMAGENET1K_V1))]
assert params(net) == W.meta["num_params"]
print(blocks_of, [round(b["middle"], 2) for b in blocks], [[round(v, 3) for v in b["scale"]] for b in blocks], sep="\n")
write_pack("convnext", "model", weights,
    {"photos": photo_meta, "blocks": blocks, "compare": blocks_of, "sizes": sizes, "names": {i: names[i] for i in sorted(used)}, "thin": THIN, "wide": WIDE,
     "mean": MEAN.tolist(), "std": STD.tolist(), "weights": str(W), "torch": torch.__version__})
