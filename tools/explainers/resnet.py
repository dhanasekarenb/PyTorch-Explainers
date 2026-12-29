"""Record torchvision's pretrained ResNet-50 on sample photos: every block, plus what happens when a path is switched off."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import ResNet50_Weights

from common import OUT, quantize, write_pack

torch.set_num_threads(8)
ck = Path.home() / ".cache/torch/hub/checkpoints"
sd = torch.load(ck / "resnet50-11ad3fa6.pth", weights_only=True)
# resnet50-11ad3fa6 is torchvision's IMAGENET1K_V2 file.
W = ResNet50_Weights.IMAGENET1K_V2
assert W.url.endswith("resnet50-11ad3fa6.pth"), W.url
net = models.resnet50()
net.load_state_dict(sd)
net.eval()
names = W.meta["categories"]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# Only photos whose licence allows showing them. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
blocks = [(f"layer{s}.{i}", b) for s in range(1, 5) for i, b in enumerate(getattr(net, f"layer{s}"))]


def paths(b, x):
    """The two paths of a bottleneck block: the shortcut and the learned change."""
    skip = x if b.downsample is None else b.downsample(x)
    r = b.relu(b.bn1(b.conv1(x)))
    r = b.relu(b.bn2(b.conv2(r)))
    return skip, b.bn3(b.conv3(r))


def run(x, off=None, mode=None, record=None):
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    for i, (_, b) in enumerate(blocks):
        skip, res = paths(b, x)
        if i == off:
            y = F.relu(res if mode == "shortcut" else skip)
        else:
            y = F.relu(skip + res)
        if record is not None:
            record.append((skip[0], res[0], y[0]))
        x = y
    return x


N = 10  # channels drawn per layer, as rows of the picture


def first_filters():
    """Ten clear and different filters: smooth ones (neighbouring weights agree), none too similar to another."""
    w = net.conv1.weight.detach()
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


photo_meta, used = [], set()
FILTERS = first_filters()
stage_of = [int(n[5]) - 1 for n, _ in blocks]
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs, feats = {}, {}
    for k, (_, x) in loaded.items():
        recs[k] = []
        feats[k] = run(x, record=recs[k])
    # A shortcut keeps each channel in its place, so one stage shows the same ten channels in all its blocks.
    # They are the ones that vary most over the photos, and are the same for every photo.
    CHANNELS = []
    for st in range(4):
        score = sum(F.normalize(recs[k][i][2].std((1, 2)), dim=0) for k in recs for i in range(16) if stage_of[i] == st)
        CHANNELS.append(sorted(score.topk(N).indices.tolist()))
    for key, (px, x) in loaded.items():
        rec, feat = recs[key], feats[key]
        pooled = feat.mean((2, 3))[0]
        logits = net.fc(pooled[None])
        assert torch.allclose(logits, net(x), atol=1e-4), "the split-up run must equal the real model"
        classes = logits[0].topk(N).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px}
        for i, (skip, res, y) in enumerate(rec):
            c = CHANNELS[stage_of[i]]
            # The shortcut is the block before, except where a new stage resizes it.
            if blocks[i][1].downsample is not None:
                arrays[f"b{i}.skip"] = quantize(skip[c].numpy(), symmetric=True, bits=16)
            arrays[f"b{i}.change"] = quantize(res[c].numpy(), symmetric=True, bits=16)
            arrays[f"b{i}.out"] = quantize(y[c].numpy(), bits=16)
        # Why each class got its score: the ten channels that added most to it, and everything else together.
        why = []
        for j, k in enumerate(classes):
            part = pooled * net.fc.weight[k]
            best = part.topk(N).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": net.fc.weight[k][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": net.fc.bias[k].item(), "score": logits[0, k].item()})
            arrays[f"why{j}"] = quantize(feat[0, best].numpy(), bits=16)
        off = {}
        for m in ("shortcut", "change"):
            off[m] = []
            for i in range(len(blocks)):
                p = net.fc(run(x, i, m).mean((2, 3))).softmax(1)[0]
                t = p.argmax().item()
                used.add(t)
                off[m].append({"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]})
        arrays["ref.conv1"] = net.conv1(x)[0, :4, ::16, ::16].numpy()
        arrays["ref.pool"] = net.maxpool(net.relu(net.bn1(net.conv1(x))))[0, FILTERS].numpy()[:, ::8, ::8]
        write_pack("resnet", key, arrays, {"classes": classes, "probs": logits.softmax(1)[0, classes].tolist(),
            "expSum": logits.double().exp().sum().item(), "why": why, "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        keep = {m: sum(o["best"][0] == classes[0] for o in off[m]) for m in off}
        print(key, names[classes[0]], round(logits.softmax(1)[0, classes[0]].item(), 3), "answer survives", keep)

sizes = []
for n in (18, 34, 50, 101, 152):
    w = getattr(models, f"ResNet{n}_Weights").DEFAULT
    m = getattr(models, f"resnet{n}")
    with torch.device("meta"):
        k = m()
    sizes.append({"depth": n, "blocks": [len(getattr(k, f"layer{i}")) for i in range(1, 5)],
                  "kind": type(k.layer1[0]).__name__, "params": w.meta["num_params"],
                  "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": w.meta["_ops"], "weights": str(w)})
bl = [{"name": n, "in": b.conv1.in_channels, "mid": b.conv2.out_channels, "out": b.conv3.out_channels,
       "stride": b.conv2.stride[0], "projection": b.downsample is not None} for n, b in blocks]
write_pack("resnet", "model", {"conv1.weight": net.conv1.weight.detach().numpy(), "bn1.weight": net.bn1.weight.detach().numpy(),
    "bn1.bias": net.bn1.bias.detach().numpy(), "bn1.mean": net.bn1.running_mean.numpy(), "bn1.var": net.bn1.running_var.numpy()},
    {"photos": photo_meta, "sizes": sizes, "blocks": bl, "names": {i: names[i] for i in sorted(used)},
     "filters": FILTERS, "channels": CHANNELS, "mean": MEAN.tolist(), "std": STD.tolist(), "weights": str(W), "torch": torch.__version__})
