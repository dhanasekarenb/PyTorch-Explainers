"""Export torchvision's pretrained SqueezeNet 1.1 for the browser: all weights at 16 bits, the sample photos, and values from
PyTorch that check.mjs compares the browser's own run with. Run with a Python that has PyTorch installed."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import AlexNet_Weights, SqueezeNet1_0_Weights, SqueezeNet1_1_Weights
from torchvision.transforms import functional as T

from common import quantize, write_pack

torch.set_num_threads(4)
W = SqueezeNet1_1_Weights.IMAGENET1K_V1
assert W.url.endswith("squeezenet1_1-b8a52dc0.pth"), W.url
net = models.squeezenet1_1()
net.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/squeezenet1_1-b8a52dc0.pth", weights_only=True))
net.eval()
names = W.meta["categories"]
prep = W.transforms()
MEAN, STD = np.array(prep.mean, np.float32), np.array(prep.std, np.float32)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as ResNet. Only photos whose licence allows showing them. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
FIRES = [3, 4, 6, 7, 9, 10, 11, 12]  # places in net.features; the paper calls them fire2 to fire9
POOLS = {1: 5, 3: 8}  # which fire modules have a pooling layer after them
N, NS = 10, 4  # maps drawn per layer, and per squeeze layer
STRIDE = 397  # every 397th value of every layer is saved for the check
fire = [net.features[k] for k in FIRES]


def shrink(im):
    """torchvision's own steps for this model: shorter side to 256, then the middle 224 by 224."""
    return np.asarray(T.center_crop(T.resize(im, prep.resize_size, interpolation=prep.interpolation), prep.crop_size), np.uint8)


def load(path):
    im = Image.open(path).convert("RGB")
    px = shrink(im)
    x = torch.tensor(((px / np.float32(255) - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]
    assert torch.allclose(x, prep(im)[None], atol=1e-5), "must be the official transform"
    return px, x


def first_filters():
    """Ten clear and different filters: strong ones, none too similar to another."""
    w = net.features[0].weight.detach()
    unit = F.normalize(w.flatten(1), dim=1)
    chosen = []
    for f in w.flatten(1).norm(dim=1).argsort(descending=True).tolist():
        if all((unit[f] @ unit[c]).abs() < 0.6 for c in chosen):
            chosen.append(f)
        if len(chosen) == N:
            break
    assert len(chosen) == N
    return sorted(chosen)


def run(x, cut=None):
    """The network by hand, keeping every layer. `cut` = (module, half) sets one half of one module's result to 0."""
    rec = {"conv1": net.features[0](x)}
    x = rec["pool1"] = net.features[2](F.relu(rec["conv1"]))
    for i, f in enumerate(fire):
        s = rec[f"squeeze{i}"] = f.squeeze(x)
        s = F.relu(s)
        a, b = f.expand1x1(s), f.expand3x3(s)
        rec[f"expand{i}"] = torch.cat([a, b], 1)
        a, b = F.relu(a), F.relu(b)
        if cut and cut[0] == i:
            a, b = (a * 0, b) if cut[1] == "one" else (a, b * 0)
        x = rec[f"out{i}"] = torch.cat([a, b], 1)
        if i in POOLS:
            x = net.features[POOLS[i]](x)
    rec["conv10"] = net.classifier[1](x)
    rec["scores"] = F.relu(rec["conv10"]).mean((2, 3))
    return rec


count = lambda m: sum(p.numel() for p in m.parameters())
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: run(x) for k, (_, x) in loaded.items()}
    for k, (_, x) in loaded.items():
        assert torch.allclose(recs[k]["scores"], net(x), atol=1e-4), "the split-up run must equal the real model"

    # Later layers show the channels that vary most over the photos, the same for every photo.
    def vary(key, lo, hi, n):
        score = sum(F.normalize(F.relu(r[key][0, lo:hi]).std((1, 2)), dim=0) for r in recs.values())
        return sorted((score.topk(n).indices + lo).tolist())
    channels = {"conv1": first_filters(), "fires": []}
    for i, f in enumerate(fire):
        s, e = f.squeeze.out_channels, f.expand1x1.out_channels
        channels["fires"].append({"squeeze": vary(f"squeeze{i}", 0, s, NS), "expand": vary(f"out{i}", 0, e, N // 2) + vary(f"out{i}", e, 2 * e, N // 2)})

    stay = {h: [0] * len(fire) for h in ("one", "three")}
    photo_meta = []
    for key, (px, x) in loaded.items():
        rec = recs[key]
        p = rec["scores"].softmax(1)[0]
        cuts = {h: [] for h in stay}
        for h in stay:
            for i in range(len(fire)):
                q = run(x, (i, h))["scores"].softmax(1)[0]
                t = q.argmax().item()
                stay[h][i] += t == p.argmax().item()
                cuts[h].append({"best": t, "prob": q[t].item(), "was": q[p.argmax()].item()})
        write_pack("squeezenet", key, {"pixels": px, "ref.scores": rec["scores"][0].numpy(),
            **{f"ref.{k}": v.flatten()[::STRIDE].numpy() for k, v in rec.items() if k != "scores"}}, {"probs": p.topk(N).values.tolist(), "classes": p.topk(N).indices.tolist(), "cuts": cuts})
        photo_meta.append({"id": key, "credit": CREDITS[key]})
        print(key, [(names[c], round(p[c].item(), 3)) for c in p.topk(4).indices.tolist()])
        for h in stay:
            print("  without", h, [(names[c["best"]][:18], round(c["prob"], 2)) for c in cuts[h]])
    print("same answer", stay)

    # Pictures made from a formula, so the browser's resizing can be compared with torchvision's without storing photos.
    resized = {}
    for w, h in ((641, 427), (300, 533), (120, 91)):
        yy, xx = np.mgrid[0:h, 0:w]
        im = np.stack([(xx * 7 + yy * 13 + c * 50 + (xx * yy % 97) * 2) % 256 for c in range(3)], -1).astype(np.uint8)
        resized[f"ref.resize{w}x{h}"] = shrink(Image.fromarray(im))[::8, ::8].copy()

    layers = [{"name": "conv1", "weights": count(net.features[0])}]
    for f, n in zip(fire, range(2, 10)):
        plain = torch.nn.Conv2d(f.squeeze.in_channels, f.expand1x1.out_channels * 2, 3, padding=1, device="meta")
        layers.append({"name": f"fire {n}", "weights": count(f), "squeeze": count(f.squeeze), "one": count(f.expand1x1), "three": count(f.expand3x3), "plain": count(plain)})
    layers.append({"name": "conv10", "weights": count(net.classifier[1])})
    total = sum(l["weights"] for l in layers)
    assert total == W.meta["num_params"] == count(net)
    sizes = [{"name": n, "year": y, "params": w.meta["num_params"], "ops": w.meta["_ops"], "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "top5": w.meta["_metrics"]["ImageNet-1K"]["acc@5"]}
             for n, y, w in (("AlexNet", 2012, AlexNet_Weights.IMAGENET1K_V1), ("SqueezeNet 1.0", 2016, SqueezeNet1_0_Weights.IMAGENET1K_V1), ("SqueezeNet 1.1", 2016, W))]
    print(sizes, layers)

    weights = {}
    parts = {"conv1": net.features[0], "conv10": net.classifier[1]}
    for i, f in enumerate(fire):
        parts.update({f"squeeze{i}": f.squeeze, f"one{i}": f.expand1x1, f"three{i}": f.expand3x3})
    for k, m in parts.items():
        weights[f"{k}.weight"] = quantize(m.weight.numpy(), symmetric=True, bits=16)
        weights[f"{k}.bias"] = m.bias.numpy()
    write_pack("squeezenet", "model", {**weights, **resized},
        {"photos": photo_meta, "names": names, "channels": channels, "mean": MEAN.tolist(), "std": STD.tolist(), "layers": layers, "total": total,
         "sizes": sizes, "stay": stay, "stride": STRIDE, "weights": str(W), "torch": torch.__version__})
