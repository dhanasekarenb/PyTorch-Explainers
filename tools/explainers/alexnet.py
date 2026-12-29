"""Record torchvision's pretrained AlexNet on sample photos: every layer, how single values are made, and what happens when
small weights are removed. Run with a Python that has PyTorch installed."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import AlexNet_Weights

from common import quantize, write_pack

torch.set_num_threads(4)
W = AlexNet_Weights.IMAGENET1K_V1
assert W.url.endswith("alexnet-owt-7be5be79.pth"), W.url
sd = torch.load(Path.home() / ".cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth", weights_only=True)
net = models.alexnet()
net.load_state_dict(sd)
net.eval()
names = W.meta["categories"]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as ResNet. Only photos whose licence allows showing them. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
CONVS = [0, 3, 6, 8, 10]  # places in net.features
POOLS = {0: 2, 1: 5, 4: 12}  # which convolutions have a pooling layer after their ReLU
FCS = [1, 4, 6]  # places in net.classifier
N = 10  # channels, neurons and answers drawn per layer
TOP = 5  # input maps shown for one later filter
ADDS = 8  # contributions shown for one fully connected neuron
KEEP = [1, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01]


def load(path):
    im = Image.open(path).convert("RGB")
    s = 224 / min(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.BICUBIC)
    l, t = (im.width - 224) // 2, (im.height - 224) // 2
    px = np.asarray(im.crop((l, t, l + 224, t + 224)), np.uint8)
    return px, torch.tensor(((px / np.float32(255) - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]


def first_filters():
    """Ten clear and different filters: smooth ones (neighbouring weights agree), none too similar to another."""
    w = net.features[0].weight.detach()
    k = w.shape[-1] - 1
    smooth = (w[:, :, :k, :k] * (w[:, :, :k, 1:] + w[:, :, 1:, :k])).sum((1, 2, 3))
    unit = F.normalize(w.flatten(1), dim=1)
    chosen = []
    for f in smooth.argsort(descending=True).tolist():
        if all((unit[f] @ unit[c]).abs() < 0.55 for c in chosen):
            chosen.append(f)
        if len(chosen) == N:
            break
    return sorted(chosen)


def run(x):
    """The network by hand, keeping what goes into and comes out of every layer with weights."""
    rec = {}
    for i, k in enumerate(CONVS):
        rec[f"in{i}"] = x
        rec[f"conv{i}"] = x = net.features[k](x)
        x = F.relu(x)
        if i in POOLS:
            x = net.features[POOLS[i]](x)
            rec[f"pool{i}"] = x
    x = net.avgpool(x).flatten(1)
    for i, k in enumerate(FCS):
        rec[f"fcin{i}"] = x
        rec[f"fc{i}"] = x = net.classifier[k](x)
        x = F.relu(x) if i < 2 else x
    return rec


def pruned(layers, keep):
    """The real network with only the largest `keep` share of the weights of each given layer; the others are set to 0."""
    m = models.alexnet()
    m.load_state_dict(sd)
    m.eval()
    left = 0
    for part, k in layers:
        w = getattr(m, part)[k].weight
        n = max(1, round(w.numel() * keep))
        if n < w.numel():
            cut = w.abs().flatten().kthvalue(w.numel() - n).values
            w.data[w.abs() <= cut] = 0
        left += int((w != 0).sum()) if n < w.numel() else w.numel()
    return m, left


with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: run(x) for k, (_, x) in loaded.items()}
    for k, (_, x) in loaded.items():
        assert torch.allclose(recs[k]["fc2"], net(x), atol=1e-4), "the split-up run must equal the real model"
    # Layer 1 shows clear filters. Later layers show the channels that vary most over the photos, the same for every photo.
    CHANNELS = [first_filters()]
    for i in range(1, 5):
        score = sum(F.normalize(F.relu(r[f"conv{i}"][0]).std((1, 2)), dim=0) for r in recs.values())
        CHANNELS.append(sorted(score.topk(N).indices.tolist()))

    classes = {k: r["fc2"][0].topk(N).indices.tolist() for k, r in recs.items()}
    used = {c for v in classes.values() for c in v}
    # Remove small weights and run everything again.
    cuts = {k: {} for k in PHOTOS}
    kept = {}
    for group, layers in {"full": [("classifier", k) for k in FCS], "conv": [("features", k) for k in CONVS]}.items():
        kept[group] = []
        for share in KEEP:
            m, left = pruned(layers, share)
            kept[group].append(left)
            for k, (_, x) in loaded.items():
                p = m(x).softmax(1)[0]
                t = p.argmax().item()
                used.add(t)
                cuts[k].setdefault(group, []).append({"probs": [round(v, 6) for v in p[classes[k]].tolist()], "best": [t, round(p[t].item(), 6)]})
        for k in PHOTOS:
            print(group, k, [(names[c["best"][0]], round(c["best"][1], 2)) for c in cuts[k][group]])

    photo_meta = []
    for key, (px, x) in loaded.items():
        rec = recs[key]
        arrays, inputs = {"pixels": px}, []
        for i in range(1, 5):
            conv, xin, chans = net.features[CONVS[i]], rec[f"in{i}"], CHANNELS[i]
            y = rec[f"conv{i}"][0, chans]
            arrays[f"conv{i}"] = quantize(y.numpy(), symmetric=True, bits=16)
            sets, maps, kernels, rests = [], [], [], []
            for r, f in enumerate(chans):
                w = conv.weight[f]
                # What each input map adds to this filter's result, before they are all summed.
                part = F.conv2d(xin, w[:, None], padding=conv.padding, groups=w.shape[0])[0]
                assert torch.allclose(part.sum(0) + conv.bias[f], y[r], atol=1e-3)
                best = part.abs().amax((1, 2)).topk(TOP).indices
                others = w.clone()
                others[best] = 0
                rests.append(F.conv2d(xin, others[None], padding=conv.padding)[0, 0])
                sets.append(best.tolist())
                maps.append(xin[0, best])
                kernels.append(w[best])
            inputs.append(sets)
            arrays[f"conv{i}.maps"] = quantize(torch.stack(maps).numpy(), bits=16)
            arrays[f"conv{i}.kernels"] = torch.stack(kernels).numpy()
            arrays[f"conv{i}.rest"] = quantize(torch.stack(rests).numpy(), symmetric=True, bits=16)
        neurons = []
        for i, k in enumerate(FCS):
            layer, xin, y = net.classifier[k], rec[f"fcin{i}"][0], rec[f"fc{i}"][0]
            arrays[f"fc{i}"] = quantize((F.relu(y) if i < 2 else y).numpy(), symmetric=i == 2, bits=16)
            rows = []
            for n in y.topk(N).indices.tolist() if i == 2 else sorted(y.topk(N).indices.tolist()):
                part = xin * layer.weight[n]
                best = part.abs().topk(ADDS).indices
                rows.append({"index": n, "from": best.tolist(), "value": xin[best].tolist(), "weight": layer.weight[n][best].tolist(),
                             "rest": (part.sum() - part[best].sum()).item(), "bias": layer.bias[n].item(), "score": y[n].item()})
            neurons.append(rows)
        assert [r["index"] for r in neurons[2]] == classes[key]
        for i in POOLS:
            arrays[f"ref.pool{i}"] = rec[f"pool{i}"][0, CHANNELS[i]].numpy()
        arrays["ref.conv0"] = rec["conv0"][0, CHANNELS[0]].numpy()[:, ::6, ::6]
        logits = rec["fc2"].double()
        write_pack("alexnet", key, arrays, {"classes": classes[key], "probs": logits.softmax(1)[0, classes[key]].tolist(),
            "expSum": logits.exp().sum().item(), "inputs": inputs, "neurons": neurons, "cuts": cuts[key],
            "zeros": [(rec[f"fc{i}"] <= 0).float().mean().item() for i in range(2)]})
        photo_meta.append({"id": key, "credit": CREDITS[key]})
        print(key, [(names[c], round(p, 3)) for c, p in zip(classes[key][:4], logits.softmax(1)[0, classes[key]].tolist())])

    layers = []
    for part, ks in (("features", CONVS), ("classifier", FCS)):
        for k in ks:
            l = getattr(net, part)[k]
            layers.append({"weights": l.weight.numel(), "bias": l.bias.numel(), "shape": list(l.weight.shape)})
    total = sum(l["weights"] + l["bias"] for l in layers)
    assert total == W.meta["num_params"]
    # What later networks did with their weights. All with torchvision's first ImageNet weights, trained in a similar way.
    sizes = []
    for name, title, year in (("alexnet", "AlexNet", 2012), ("vgg16", "VGG-16", 2014), ("googlenet", "GoogLeNet", 2014), ("resnet50", "ResNet-50", 2015)):
        w = models.get_model_weights(name).IMAGENET1K_V1
        with torch.device("meta"):
            m = models.get_model(name, **({"init_weights": False, "aux_logits": False} if name == "googlenet" else {}))
        params = sum(p.numel() for p in m.parameters())
        assert params == w.meta["num_params"]
        full = sum(p.numel() for l in m.modules() if isinstance(l, torch.nn.Linear) for p in l.parameters())
        sizes.append({"name": title, "year": year, "params": params, "full": full, "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"]})
    # On how many photos the first answer stays the same after a cut.
    stay = {g: [sum(cuts[k][g][j]["best"][0] == classes[k][0] for k in PHOTOS) for j in range(len(KEEP))] for g in kept}
    print(sizes, stay, kept)
    f = CHANNELS[0]
    write_pack("alexnet", "model", {"conv0.weight": net.features[0].weight[f].numpy(), "conv0.bias": net.features[0].bias[f].numpy(),
        **{f"conv{i}.bias": net.features[CONVS[i]].bias[CHANNELS[i]].numpy() for i in range(1, 5)}},
        {"photos": photo_meta, "names": {i: names[i] for i in sorted(used)}, "channels": CHANNELS, "mean": MEAN.tolist(), "std": STD.tolist(),
         "layers": layers, "total": total, "keep": KEEP, "kept": kept, "stay": stay, "sizes": sizes, "top1": W.meta["_metrics"]["ImageNet-1K"]["acc@1"],
         "top5": W.meta["_metrics"]["ImageNet-1K"]["acc@5"], "weights": str(W), "torch": torch.__version__})
