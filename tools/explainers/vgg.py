"""Record torchvision's pretrained VGG11 on sample photos: every layer, how single values are made, and what happens when the
strongest maps of one convolution are removed. Run with a Python that has PyTorch installed."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import VGG11_Weights
from torchvision.transforms import functional as TF

from common import quantize, write_pack

torch.set_num_threads(4)
W = VGG11_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "vgg11-8a719046.pth" and file.exists(), "the weights must be on disk already"
with torch.device("meta"):
    net = models.vgg11()
net.load_state_dict(torch.load(file, weights_only=True, mmap=True), assign=True)
net.eval()
names = W.meta["categories"]
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as ResNet. Only photos whose licence allows showing them. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
CONVS = [i for i, l in enumerate(net.features) if isinstance(l, torch.nn.Conv2d)]  # places in net.features
POOLED = [isinstance(net.features[k + 2], torch.nn.MaxPool2d) for k in CONVS]
FCS = [0, 3, 6]  # places in net.classifier
N = 10  # channels, neurons and answers drawn per layer
TOP = 4  # input maps shown for one later filter
ADDS = 8  # contributions shown for one fully connected neuron
REMOVE = [0, 0.05, 0.1, 0.25, 0.5]  # share of one layer's maps that is removed, strongest first
assert len(CONVS) == 8 and sum(POOLED) == 5 and all(isinstance(net.classifier[k], torch.nn.Linear) for k in FCS)
assert all(net.features[k].kernel_size == (3, 3) and net.features[k].stride == (1, 1) and net.features[k].padding == (1, 1) for k in CONVS)
T = W.transforms()


def load(path):
    """The transform that belongs to the weights, stopping once at the picture's bytes so that the page can show them."""
    im = TF.center_crop(TF.resize(Image.open(path).convert("RGB"), T.resize_size, T.interpolation), T.crop_size)
    x = TF.normalize(TF.to_tensor(im), T.mean, T.std)
    assert torch.equal(x, T(Image.open(path).convert("RGB")))
    return np.array(im), x[None]


def first_filters():
    """Ten clear and different filters: strong ones, none too similar to another."""
    w = net.features[0].weight
    unit = F.normalize(w.flatten(1), dim=1)
    chosen = []
    for f in w.flatten(1).norm(dim=1).argsort(descending=True).tolist():
        if all((unit[f] @ unit[c]).abs() < 0.6 for c in chosen):
            chosen.append(f)
        if len(chosen) == N:
            break
    assert len(chosen) == N
    return sorted(chosen)


def run(x):
    """The network by hand, keeping what goes into and comes out of every layer with weights."""
    rec = {}
    for i, k in enumerate(CONVS):
        rec[f"in{i}"] = x
        rec[f"conv{i}"] = x = net.features[k](x)
        x = F.relu(x)
        if POOLED[i]:
            rec[f"pool{i}"] = x = net.features[k + 2](x)
    assert x.shape[-2:] == (7, 7) and torch.equal(net.avgpool(x), x), "at this photo size the averaging step does nothing"
    x = x.flatten(1)
    for i, k in enumerate(FCS):
        rec[f"fcin{i}"] = x
        rec[f"fc{i}"] = x = net.classifier[k](x)
        x = F.relu(x) if i < 2 else x
    return rec


def blocks(model):
    """A VGG's convolution layers, split at every pooling."""
    out = [[]]
    for l in model.features:
        out[-1].append(l)
        if isinstance(l, torch.nn.MaxPool2d):
            out.append([])
    return out[:-1]


def without(rec, layer):
    """The real answers when the strongest maps of one convolution are 0, one run per share in REMOVE. Strong means a large
    average after ReLU for this photo."""
    a = F.relu(rec[f"conv{layer}"])
    order = a[0].mean((1, 2)).argsort(descending=True)
    batch = a.repeat(len(REMOVE), 1, 1, 1)
    counts = [round(share * a.shape[1]) for share in REMOVE]
    for b, n in zip(batch, counts):
        b[order[:n]] = 0
    x = net.features[CONVS[layer] + 2 :](batch)
    return net.classifier(net.avgpool(x).flatten(1)).softmax(1), order.argsort(), counts


with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: run(x) for k, (_, x) in loaded.items()}
    for k, (_, x) in loaded.items():
        assert torch.allclose(recs[k]["fc2"], net(x), atol=1e-4), "the split-up run must equal the real model"
    # Layer 1 shows clear filters. Later layers show the channels that vary most over the photos, the same for every photo.
    CHANNELS = [first_filters()]
    for i in range(1, 8):
        score = sum(F.normalize(F.relu(r[f"conv{i}"][0]).std((1, 2)), dim=0) for r in recs.values())
        CHANNELS.append(sorted(score.topk(N).indices.tolist()))
    classes = {k: r["fc2"][0].topk(N).indices.tolist() for k, r in recs.items()}
    used = {c for v in classes.values() for c in v}
    stay = [[0] * len(REMOVE) for _ in CONVS]
    photo_meta = []
    for key, (px, x) in loaded.items():
        rec = recs[key]
        arrays, inputs = {"pixels": px}, []
        for i in range(1, 8):
            conv, xin, chans = net.features[CONVS[i]], rec[f"in{i}"], CHANNELS[i]
            y = rec[f"conv{i}"][0, chans]
            arrays[f"conv{i}"] = quantize(y.numpy(), symmetric=True, bits=16)
            sets, kernels, rests, sides = [], [], [], y.shape[-1]
            for r, f in enumerate(chans):
                w = conv.weight[f]
                part = F.conv2d(xin, w[:, None], padding=1, groups=w.shape[0])[0]  # what each input map adds
                best = part.abs().amax((1, 2)).topk(TOP).indices
                rest = part.sum(0) - part[best].sum(0)
                assert torch.allclose(part.sum(0) + conv.bias[f], y[r], atol=2e-3)
                sets.append(best.tolist())
                kernels.append(w[best])
                rests.append(rest[:: sides // 7, :: sides // 7])
            inputs.append(sets)
            arrays[f"conv{i}.kernels"] = torch.stack(kernels).numpy()
            arrays[f"ref.rest{i}"] = torch.stack(rests).numpy()
            if i > 1:  # the browser makes the first pooled maps itself; each other input map is stored once
                need = sorted({m for s in sets for m in s})
                arrays[f"conv{i}.maps"] = quantize(xin[0, need].numpy(), bits=16)
                inputs[-1] = {"sets": sets, "stored": need}
            else:
                inputs[-1] = {"sets": sets, "stored": []}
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
        off = []
        for i in range(8):
            p, rank, counts = without(rec, i)
            runs = []
            for j, q in enumerate(p):
                t = q.argmax().item()
                used.add(t)
                stay[i][j] += t == classes[key][0]
                runs.append({"probs": [round(v, 6) for v in q[classes[key]].tolist()], "best": [t, round(q[t].item(), 6)]})
            off.append({"runs": runs, "rank": rank[CHANNELS[i]].tolist()})
        # One of the runs again, inside the untouched torchvision model.
        k = CONVS[5] + 1
        gone = F.relu(rec["conv5"][0]).mean((1, 2)).topk(round(REMOVE[2] * 512)).indices
        def zero(_, __, out):
            out = out.clone()
            out[:, gone] = 0
            return out
        hook = net.features[k].register_forward_hook(zero)
        again = net(x).softmax(1)[0, classes[key]]
        hook.remove()
        assert np.allclose(again.numpy(), off[5]["runs"][2]["probs"], atol=1e-4)
        for i in range(8):
            if POOLED[i]:
                s = max(1, rec[f"pool{i}"].shape[-1] // 14)
                arrays[f"ref.pool{i}"] = rec[f"pool{i}"][0, CHANNELS[i]].numpy()[:, ::s, ::s]
        arrays["ref.conv0"] = rec["conv0"][0, CHANNELS[0]].numpy()[:, ::20, ::20]
        logits = rec["fc2"].double()
        probs = logits.softmax(1)[0, classes[key]].tolist()
        write_pack("vgg", key, arrays, {"classes": classes[key], "probs": probs, "expSum": logits.exp().sum().item(), "inputs": inputs,
            "neurons": neurons, "off": off, "zeros": [(rec[f"fc{i}"] <= 0).float().mean().item() for i in range(2)]})
        photo_meta.append({"id": key, "credit": CREDITS[key]})
        print(key, [(names[c], round(p, 3)) for c, p in zip(classes[key][:4], probs)])
        for i, o in enumerate(off):
            print("   conv", i + 1, [f"{names[r['best'][0]]} {r['best'][1]:.2f}" for r in o["runs"]])
    print("answers kept", stay)

    # Which pixels really reach one cell: the gradient of a middle cell of conv8 is 0 outside its patch.
    probe = torch.zeros(1, 3, 224, 224)
    fields = []
    for i in range(8):
        with torch.enable_grad():
            a = probe.clone().requires_grad_()
            y = a
            for l in net.features[: CONVS[i] + 1]:
                # Averages instead of maxima and no ReLU, and all weights 1: every path from pixel to cell counts.
                if isinstance(l, torch.nn.Conv2d):
                    y = F.conv2d(y.sum(1, keepdim=True), torch.ones(1, 1, 3, 3), padding=1)
                elif isinstance(l, torch.nn.MaxPool2d):
                    y = F.avg_pool2d(y, 2)
            m = y.shape[-1] // 2
            y[0, 0, m, m].backward()
        ys, xs = a.grad[0, 0].nonzero(as_tuple=True)
        fields.append([m, xs.min().item(), xs.max().item()])
        assert ys.min() == xs.min() and ys.max() == xs.max()
    print("fields", fields)

    layers = []
    for part, ks in (("features", CONVS), ("classifier", FCS)):
        for k in ks:
            l = getattr(net, part)[k]
            layers.append({"weights": l.weight.numel(), "bias": l.bias.numel(), "shape": list(l.weight.shape)})
    total = sum(l["weights"] + l["bias"] for l in layers)
    assert total == W.meta["num_params"]
    family = []
    for name, title, year in (("vgg11", "VGG11", 2014), ("vgg13", "VGG13", 2014), ("vgg16", "VGG16", 2014), ("vgg19", "VGG19", 2014),
                              ("alexnet", "AlexNet", 2012), ("googlenet", "GoogLeNet", 2014)):
        w = models.get_model_weights(name).IMAGENET1K_V1
        with torch.device("meta"):
            m = models.get_model(name, **({"init_weights": False, "aux_logits": False} if name == "googlenet" else {}))
        params = sum(p.numel() for p in m.parameters())
        assert params == w.meta["num_params"]
        full = sum(p.numel() for l in m.modules() if isinstance(l, torch.nn.Linear) for p in l.parameters())
        convs = [sum(isinstance(l, torch.nn.Conv2d) for l in b) for b in blocks(m)] if name.startswith("vgg") else []
        family.append({"name": title, "year": year, "convs": convs, "params": params, "full": full, "ops": w.meta["_ops"],
                       "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "top5": w.meta["_metrics"]["ImageNet-1K"]["acc@5"]})
    print(*family, sep="\n")
    write_pack("vgg", "model", {"conv0.weight": net.features[0].weight.numpy(), "conv0.bias": net.features[0].bias.numpy(),
        **{f"conv{i}.bias": net.features[CONVS[i]].bias[CHANNELS[i]].numpy() for i in range(1, 8)}},
        {"photos": photo_meta, "names": {i: names[i] for i in sorted(used)}, "channels": CHANNELS, "mean": T.mean, "std": T.std,
         "layers": layers, "total": total, "remove": REMOVE, "stay": stay, "family": family, "fields": fields,
         "weights": str(W), "torch": torch.__version__})
