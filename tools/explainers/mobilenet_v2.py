"""Record torchvision's pretrained MobileNet V2 on sample photos: the thin and wide maps of all 17 blocks, the sums behind them,
what a block costs, and what happens to the answer when a part of a block is taken out or changed."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models import MobileNet_V2_Weights, ResNet50_Weights
from torchvision.models.mobilenetv2 import InvertedResidual

from common import quantize, write_pack

torch.set_num_threads(4)
W = MobileNet_V2_Weights.IMAGENET1K_V2
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "mobilenet_v2-7ebf99e0.pth" and file.exists(), "the weights must be on disk already"
net = models.mobilenet_v2()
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
FIRST, BLOCKS, LAST = net.features[0], list(net.features)[1:-1], net.features[-1]
assert len(BLOCKS) == 17 and all(isinstance(b, InvertedResidual) for b in BLOCKS)
GROUPS, seen = [], 0  # torchvision's own setting: widening, channels, repeats, first stride
for t, c, n, s in [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]:
    GROUPS.append(list(range(seen, seen + n)))
    assert all(b.out_channels == c for b in BLOCKS[seen : seen + n])
    seen += n
assert seen == 17
GROUP_OF = [g for g, b in enumerate(GROUPS) for _ in b]
WIDE, THIN = 10, 5  # maps drawn per wide and per thin layer


def split(b):
    """(widen or None, depthwise, narrow), each as (conv, batch norm)."""
    parts = list(b.conv)
    narrow = (parts[-2], parts[-1])
    steps = [(p[0], p[1]) for p in parts[:-2]]
    return (steps[0] if len(steps) == 2 else None), steps[-1], narrow


STEPS = [split(b) for b in BLOCKS]


def run(x, start=0, off=None, mode=None, record=None):
    """The blocks from `start` on. `off` is one block that runs without its shortcut, without its change, or with a ReLU6 added
    after its narrow layer."""
    for i in range(start, 17):
        widen, depth, narrow = STEPS[i]
        wide = F.relu6(widen[1](widen[0](x))) if widen else x
        filtered = F.relu6(depth[1](depth[0](wide)))
        change = narrow[1](narrow[0](filtered))
        used = F.relu6(change) if i == off and mode == "relu" else change
        if not BLOCKS[i].use_res_connect:
            y = used
        elif i == off and mode == "shortcut":
            y = used
        elif i == off and mode == "change":
            y = x
        else:
            y = x + used
        if record is not None:
            record.append({"in": x[0], "wide": wide[0], "filtered": filtered[0], "change": change[0], "out": y[0]})
        x = y
    return x


def answer(x):
    return net.classifier(LAST(x).mean((2, 3)))


def line(bn, c):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return torch.stack([slope, bn.bias - bn.running_mean * slope], 1)[c].numpy()


def load(path):
    im = Image.open(path).convert("RGB")
    x = prepare(im)
    px = np.round((x.numpy().transpose(1, 2, 0) * STD + MEAN) * 255).astype(np.uint8)
    again = torch.tensor(((px / np.float32(255) - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)
    assert torch.allclose(again, x, atol=1e-5), "the stored pixels must give the model's own input"
    return px, again[None]


def distinct(stacks, n):
    """The n channels that vary most over the photos, without near copies of each other. `stacks` holds one C x H x W per photo."""
    score = sum(F.normalize(s.std((1, 2)), dim=0) for s in stacks)
    flat = torch.cat([s.flatten(1) for s in stacks], 1)
    unit = F.normalize(flat - flat.mean(1, keepdim=True), dim=1)
    chosen = []
    for c in score.argsort(descending=True).tolist():
        if all((unit[c] @ unit[d]).abs() < 0.8 for d in chosen):
            chosen.append(c)
        if len(chosen) == n:
            return sorted(chosen)
    raise AssertionError("not enough different maps")


def spots(maps):
    """The strongest cell of each map, as flat positions."""
    return maps.abs().flatten(1).argmax(1)


def cost(module, x):
    """Weights and multiplications of all convolutions and linear layers, counted while PyTorch runs them."""
    total = {"weights": 0, "mults": 0}

    def count(m, _, out):
        total["weights"] += m.weight.numel()
        total["mults"] += m.weight.numel() * (out.shape[2] * out.shape[3] if out.dim() == 4 else 1)

    hooks = [m.register_forward_hook(count) for m in module.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    module(x)
    for h in hooks:
        h.remove()
    return total


def ordinary():
    """The same network with every depthwise filter replaced by a normal one that reads all maps."""
    m = models.mobilenet_v2().eval()
    for b in [m.features[i] for i in range(1, 18)]:
        d = b.conv[-3]
        d[0] = nn.Conv2d(d[0].in_channels, d[0].out_channels, 3, d[0].stride, 1, bias=False)
    return m


photo_meta, used = [], set()
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: [] for k in loaded}
    begin = {k: FIRST(x) for k, (_, x) in loaded.items()}
    feats = {k: run(b, record=recs[k]) for k, b in begin.items()}
    lasts = {k: LAST(f)[0] for k, f in feats.items()}
    # One wide channel keeps its place from widening through filtering, and one thin channel through a whole group.
    WIDES = [distinct([torch.cat([F.interpolate(r[i]["wide"][None], r[i]["filtered"].shape[1:], mode="area")[0], r[i]["filtered"]], 2) for r in recs.values()], WIDE) for i in range(17)]
    THINS = [distinct([torch.cat([r[i]["out"] for i in g], 2) for r in recs.values()], THIN) for g in GROUPS]
    # The last layer is sparse: two maps that each photo lights up most, so no photo shows ten empty ones.
    LASTS = []
    for v in lasts.values():
        LASTS += [c for c in v.mean((1, 2)).argsort(descending=True).tolist() if c not in LASTS][:2]
    LASTS.sort()

    for key, (px, x) in loaded.items():
        rec, last = recs[key], lasts[key]
        logits = net.classifier(last.mean((1, 2))[None])
        assert torch.allclose(logits, net(x), atol=1e-4), "the split-up run must equal the real model"
        pooled = last.mean((1, 2))
        classes = logits[0].topk(10).indices.tolist()
        used.update(classes)
        arrays, refs = {"pixels": px}, []
        for i, r in enumerate(rec):
            wc, tc = WIDES[i], THINS[GROUP_OF[i]]
            widen, depth, narrow = STEPS[i]
            if widen:
                maps = r["wide"][wc]
                arrays[f"wide{i}"] = (np.round(maps.numpy().astype(np.float64) / 6 * 65535).clip(0, 65535).astype(np.uint16), 0, 6)
                raw = widen[0](r["in"][None])[0, wc]
                z = widen[1](widen[0](r["in"][None]))[0, wc]
                at = z.flatten(1).argmax(1)
                arrays[f"widen{i}.at"] = at.numpy().astype(np.float32)
                arrays[f"widen{i}.in"] = r["in"].flatten(1)[:, at].T.contiguous().numpy()
                arrays[f"widen{i}.sum"] = raw.flatten(1)[range(WIDE), at].numpy()
            # The browser calculates the filtered maps itself. A few cells are kept to check it.
            f = r["filtered"][wc].flatten(1)
            refs.append(f[:, :: max(1, f.shape[1] // 49)][:, :49].numpy())
            arrays[f"change{i}"] = quantize(r["change"][tc].numpy(), symmetric=True, bits=16)
            at = spots(r["change"][tc])
            arrays[f"narrow{i}.at"] = at.numpy().astype(np.float32)
            inputs = r["filtered"].flatten(1)[:, at].T.contiguous()
            arrays[f"narrow{i}.in"] = (np.round(inputs.numpy().astype(np.float64) / 6 * 65535).clip(0, 65535).astype(np.uint16), 0, 6)
            arrays[f"narrow{i}.sum"] = narrow[0](r["filtered"][None])[0, tc].flatten(1)[range(THIN), at].numpy()
            arrays[f"ref.out{i}"] = r["out"][tc].flatten(1)[:, ::max(1, r["out"][0].numel() // 49)][:, :49].numpy()
        arrays["ref.filtered"] = np.stack(refs)
        z = LAST[1](LAST[0](feats[key]))[0, LASTS]
        at = z.flatten(1).argmax(1)
        arrays["last"] = (np.round(last[LASTS].numpy().astype(np.float64) / 6 * 65535).clip(0, 65535).astype(np.uint16), 0, 6)
        arrays["last.at"] = at.numpy().astype(np.float32)
        arrays["last.in"] = feats[key][0].flatten(1)[:, at].T.contiguous().numpy()
        arrays["last.sum"] = LAST[0](feats[key])[0, LASTS].flatten(1)[range(WIDE), at].numpy()
        why = []
        fc = net.classifier[1]
        for j, c in enumerate(classes):
            part = pooled * fc.weight[c]
            best = part.topk(10).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": fc.weight[c][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": fc.bias[c].item(), "score": logits[0, c].item()})
            arrays[f"why{j}"] = quantize(last[best].numpy(), bits=16)
        off = {"shortcut": [], "change": [], "relu": []}
        for mode in off:
            for i in range(17):
                if mode != "relu" and not BLOCKS[i].use_res_connect:
                    off[mode].append(None)
                    continue
                p = answer(run(rec[i]["in"][None], i, i, mode)).softmax(1)[0]
                t = p.argmax().item()
                used.add(t)
                off[mode].append({"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]})
        # The same three changes made a second way, inside the untouched torchvision model.
        for mode, i, edit in (("shortcut", 7, lambda m, a, y: y - a[0]), ("change", 7, lambda m, a, y: a[0]), ("relu", 2, lambda m, a, y: a[0] + F.relu6(y - a[0]))):
            hook = BLOCKS[i].register_forward_hook(edit)
            again = net(x).softmax(1)[0, classes]
            hook.remove()
            assert np.allclose(again.numpy(), off[mode][i]["probs"], atol=1e-4), (mode, i)
        raw = FIRST[0](x)[0, WIDES[0]]
        arrays["ref.conv"] = raw[:, ::16, ::16].numpy()
        arrays["ref.relu"] = begin[key][0, WIDES[0]][:, ::16, ::16].numpy()
        probs = logits.softmax(1)[0, classes].tolist()
        write_pack("mobilenet-v2", key, arrays, {"classes": classes, "probs": probs, "expSum": logits.double().exp().sum().item(), "why": why, "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        print(key, names[classes[0]], round(probs[0], 3), [round((v == 6).float().mean().item(), 4) for v in begin[key][0, WIDES[0]]])
        for mode in off:
            print("  ", mode, [None if o is None else (round(o["probs"][0], 2), names[o["best"][0]] if o["best"][0] != classes[0] else "=") for o in off[mode]])

    x = loaded["cat"][1]
    blocks, weights = [], {"conv1.weight": FIRST[0].weight[WIDES[0]].numpy(), "conv1.line": line(FIRST[1], WIDES[0]),
                           "last.weight": LAST[0].weight[LASTS, :, 0, 0].numpy(), "last.line": line(LAST[1], LASTS)}
    for i, b in enumerate(BLOCKS):
        widen, depth, narrow = STEPS[i]
        r, s = recs["cat"][i], b.stride
        here, wide = r["in"].shape[0], r["wide"].shape[0]
        assert depth[0].groups == depth[0].in_channels == depth[0].out_channels == wide
        if widen:
            weights[f"widen{i}.weight"] = widen[0].weight[WIDES[i], :, 0, 0].numpy()
            weights[f"widen{i}.line"] = line(widen[1], WIDES[i])
        weights[f"depth{i}.weight"] = depth[0].weight[WIDES[i], 0].numpy()
        weights[f"depth{i}.line"] = line(depth[1], WIDES[i])
        tc = THINS[GROUP_OF[i]]
        weights[f"narrow{i}.weight"] = narrow[0].weight[tc, :, 0, 0].numpy()
        weights[f"narrow{i}.line"] = line(narrow[1], tc)
        blocks.append({"in": here, "wide": wide, "out": b.out_channels, "stride": s, "sideIn": r["in"].shape[1], "side": r["out"].shape[1],
                       "widens": widen is not None, "shortcut": b.use_res_connect,
                       "cost": {"block": cost(b, r["in"][None]),
                                "steps": [cost(widen[0], r["in"][None]) if widen else None, cost(depth[0], r["wide"][None]), cost(narrow[0], r["filtered"][None])],
                                "normal": cost(nn.Conv2d(wide, wide, 3, s, 1, bias=False), r["wide"][None]),
                                "plain": cost(nn.Conv2d(here, b.out_channels, 3, s, 1, bias=False), r["in"][None])}})
    whole = {"real": cost(net, x), "normal": cost(ordinary(), x)}
    assert abs(whole["real"]["mults"] / 1e9 - W.meta["_ops"]) < 1e-3, "must agree with the number torchvision publishes"

R = ResNet50_Weights.IMAGENET1K_V2
compare = [{"name": n, "params": w.meta["num_params"], "ops": w.meta["_ops"], "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"],
            "first": v.meta["_metrics"]["ImageNet-1K"]["acc@1"]}
           for n, w, v in (("MobileNet V2", W, MobileNet_V2_Weights.IMAGENET1K_V1), ("ResNet-50", R, ResNet50_Weights.IMAGENET1K_V1))]
print(compare, whole, sep="\n")
print([(b["cost"]["block"]["weights"], b["cost"]["normal"]["weights"], b["cost"]["plain"]["weights"]) for b in blocks])
write_pack("mobilenet-v2", "model", weights,
    {"photos": photo_meta, "groups": GROUPS, "blocks": blocks, "whole": whole, "compare": compare, "names": {i: names[i] for i in sorted(used)},
     "wide": WIDES, "thin": THINS, "last": LASTS, "mean": MEAN.tolist(), "std": STD.tolist(), "weights": str(W), "torch": torch.__version__})
