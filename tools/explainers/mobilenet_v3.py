"""Record torchvision's pretrained MobileNet V3 (small) on sample photos: every block with its own mix of filter size, curve and
channel dials, what each part costs, and the answer when curves are swapped or dials are taken away.
The helpers at the top are also used by mnasnet.py and efficientnetv2.py."""
import copy
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import models
from torchvision.models import MobileNet_V2_Weights, MobileNet_V3_Large_Weights, MobileNet_V3_Small_Weights
from torchvision.ops.misc import SqueezeExcitation

from common import quantize, write_pack

torch.set_num_threads(3)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}


def ready(make, weights, name):
    """The model with weights that are on disk already. Nothing is downloaded."""
    file = Path.home() / ".cache/torch/hub/checkpoints" / weights.url.rsplit("/", 1)[1]
    assert file.name == name and file.exists(), "the weights must be on disk already"
    net = make()
    net.load_state_dict(torch.load(file, weights_only=True))
    return net.eval()


def load(path, tf):
    """The photo as the model's own transform crops it, and the model's input."""
    im = Image.open(path).convert("RGB")
    crop = TF.center_crop(TF.resize(im, tf.resize_size, interpolation=tf.interpolation, antialias=tf.antialias), tf.crop_size)
    px = np.asarray(crop, np.uint8)
    x = tf(im)
    assert torch.allclose(TF.normalize(torch.tensor(px.copy()).permute(2, 0, 1) / 255, tf.mean, tf.std), x, atol=1e-6)
    return px, x[None]


def line(bn, c=slice(None)):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return slope[c].numpy(), (bn.bias - bn.running_mean * slope)[c].numpy()


def spread(maps):
    """How much each map varies, made comparable between photos."""
    return sum(F.normalize(m.flatten(1).std(1), dim=0) for m in maps)


def distinct(maps, n):
    """The n channels that vary most over the photos, without near copies of each other. One C x H x W per photo."""
    flat = torch.cat([F.normalize(m.flatten(1) - m.flatten(1).mean(1, keepdim=True), dim=1) for m in maps], 1)
    unit = F.normalize(flat, dim=1)
    chosen, order = [], spread(maps).argsort(descending=True).tolist()
    for c in order:
        if all((unit[c] @ unit[d]).abs() < 0.85 for d in chosen):
            chosen.append(c)
        if len(chosen) == n:
            break
    chosen += [c for c in order if c not in chosen][: n - len(chosen)]
    return sorted(chosen)


def samples(a, n=7):
    """A few cells of each map, for the check on the page's sums."""
    k = a.shape[-1] // n
    return a[:, ::k, ::k][:, :n, :n].contiguous().numpy()


def fine(a):
    return quantize(a.numpy(), bits=16)


def split(b):
    """A widen, filter, (dials,) narrow block of any of the three networks, as named parts. `curve` follows the first two."""
    p = list(b.block) if hasattr(b, "block") else None
    if p is None:  # MNASNet keeps its layers in one flat list
        q = list(b.layers)
        return {"widen": (q[0], q[1]), "depth": (q[3], q[4]), "curve": q[2], "se": None, "narrow": (q[6], q[7]), "shortcut": b.apply_residual}
    se = next((m for m in p if isinstance(m, SqueezeExcitation)), None)
    convs = [m for m in p if m is not se]
    *first, depth, narrow = convs
    return {"widen": (first[0][0], first[0][1]) if first else None, "depth": (depth[0], depth[1]), "curve": depth[2], "se": se,
            "narrow": (narrow[0], narrow[1]), "shortcut": b.use_res_connect}


def step(s, x):
    """One block taken apart. `wide` and `change` are after batch norm and before any curve."""
    curve = lambda v: copy.deepcopy(s["curve"])(v.clone())
    wide = None if s["widen"] is None else s["widen"][1](s["widen"][0](x))
    read = x if wide is None else curve(wide)
    dw = curve(s["depth"][1](s["depth"][0](read)))
    r = {"in": x[0], "wide": None if wide is None else wide[0], "read": read[0], "dw": dw[0]}
    turned = dw
    if s["se"] is not None:
        avg = dw.mean((2, 3), keepdim=True)
        hidden = s["se"].fc1(avg)
        dial = s["se"].scale_activation(s["se"].fc2(s["se"].activation(hidden.clone())))
        turned = dw * dial
        r.update(avg=avg[0, :, 0, 0], hidden=hidden[0, :, 0, 0], dial=dial[0, :, 0, 0])
    change = s["narrow"][1](s["narrow"][0](turned))
    out = change + x if s["shortcut"] else change
    r.update(turned=turned[0], change=change[0], out=out[0])
    return r, out


def rest(n, c):
    m = torch.ones(n, dtype=bool)
    m[c] = False
    return m


def model_block(arrays, i, s, src, c, o):
    """The weights the page needs for block i: channels `src` come in, `c` are drawn inside and `o` go out."""
    if s["widen"] is not None:
        arrays[f"b{i}.widen"] = s["widen"][0].weight[c][:, src, 0, 0].numpy()
        arrays[f"b{i}.widen.slope"], arrays[f"b{i}.widen.shift"] = line(s["widen"][1], c)
    arrays[f"b{i}.depth"] = s["depth"][0].weight[c][:, 0].numpy()
    arrays[f"b{i}.depth.slope"], arrays[f"b{i}.depth.shift"] = line(s["depth"][1], c)
    if s["se"] is not None:
        a, b = s["se"].fc1, s["se"].fc2
        arrays[f"b{i}.fc1"], arrays[f"b{i}.fc1.bias"] = a.weight[:, c, 0, 0].numpy(), a.bias.numpy()
        arrays[f"b{i}.fc2"], arrays[f"b{i}.fc2.bias"] = b.weight[c][:, :, 0, 0].numpy(), b.bias[c].numpy()
    arrays[f"b{i}.narrow"] = s["narrow"][0].weight[o][:, c, 0, 0].numpy()
    arrays[f"b{i}.narrow.slope"], arrays[f"b{i}.narrow.shift"] = line(s["narrow"][1], o)


def photo_block(arrays, i, s, r, src, c, o, n=7):
    """The values of block i the page cannot calculate from the drawn channels alone, and a few to check it against."""
    if r["wide"] is not None:
        # A range of its own for each map: the sums that are read back from these values need the precision.
        for j, k in enumerate(c):
            arrays[f"b{i}.wide{j}"] = fine(r["wide"][k])
        more = rest(r["in"].shape[0], src)
        arrays[f"ref.b{i}.widen"] = samples(torch.einsum("oc,chw->ohw", s["widen"][0].weight[c][:, more, 0, 0], r["in"][more]), n)
    for j, k in enumerate(o):
        arrays[f"b{i}.change{j}"] = fine(r["change"][k])
    others = rest(r["dw"].shape[0], c)
    if s["se"] is not None:
        arrays[f"b{i}.dials"] = quantize(r["dial"].numpy(), bits=16)
        # What all channels that are not drawn add to each number of the first small layer.
        arrays[f"b{i}.others"] = (s["se"].fc1.weight[:, others, 0, 0] @ r["avg"][others]).numpy()
        arrays[f"ref.b{i}.hidden"], arrays[f"ref.b{i}.dial"] = r["hidden"].numpy(), r["dial"][c].numpy()
    arrays[f"ref.b{i}.dw"], arrays[f"ref.b{i}.out"] = samples(r["dw"][c], n), samples(r["out"][o], n)
    arrays[f"ref.b{i}.narrow"] = samples(torch.einsum("oc,chw->ohw", s["narrow"][0].weight[o][:, others, 0, 0], r["turned"][others]), n)


def block_meta(s, r):
    d = s["depth"][0]
    return {"in": r["in"].shape[0], "wide": r["dw"].shape[0], "out": r["out"].shape[0], "kernel": d.kernel_size[0], "stride": d.stride[0],
            "from": r["in"].shape[1], "side": r["dw"].shape[1], "shortcut": bool(s["shortcut"]), "widen": s["widen"] is not None,
            "squeeze": s["se"].fc1.out_channels if s["se"] is not None else 0,
            "curve": {"Hardswish": "hardswish", "ReLU": "relu", "SiLU": "silu"}[type(s["curve"]).__name__]}


def cost(module, x):
    """Weights and multiplications of all convolutions and linear layers, counted while PyTorch runs them. No biases, no batch norm."""
    total = {"weights": 0, "mults": 0}

    def count(m, _, out):
        total["weights"] += m.weight.numel()
        total["mults"] += m.weight.numel() * (out.shape[2] * out.shape[3] if out.dim() == 4 else 1)

    hooks = [m.register_forward_hook(count) for m in module.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    module(x)
    for h in hooks:
        h.remove()
    return total


def block_cost(s, r):
    one = lambda m, x: cost(m, x[None])
    dw = {"weights": 0, "mults": 0} if s["se"] is None else one(s["se"], r["dw"])
    return {"widen": one(s["widen"][0], r["in"]) if s["widen"] else {"weights": 0, "mults": 0}, "depth": one(s["depth"][0], r["read"]),
            "dials": dw, "narrow": one(s["narrow"][0], r["turned"])}


def because(arrays, classes, values, fc, logits, n, maps=None):
    """Why each class got its score: the n inputs that added most to it, and everything else together."""
    why = []
    for j, k in enumerate(classes):
        part = values * fc.weight[k]
        best = part.topk(n).indices
        why.append({"channels": best.tolist(), "average": values[best].tolist(), "weight": fc.weight[k][best].tolist(),
                    "rest": (part.sum() - part[best].sum()).item(), "bias": fc.bias[k].item(), "score": logits[k].item()})
        if maps is not None:
            arrays[f"why{j}"] = fine(maps[best])
    return why


def outcome(p, classes, used):
    t = p.argmax().item()
    used.add(t)
    return {"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]}


def swapped(net, i, mode):
    """A copy of the network with one block changed, or with every part changed when i is None. None if the block has no such part."""
    m, hits = copy.deepcopy(net), 0
    for parent in list((m if i is None else m.features[i + 1]).modules()):
        for name, child in list(parent.named_children()):
            new = {("smooth", nn.Hardswish): nn.SiLU, ("smooth", nn.Hardsigmoid): nn.Sigmoid, ("relu", nn.Hardswish): nn.ReLU}.get((mode, type(child)))
            if mode == "open" and isinstance(child, SqueezeExcitation):
                new = nn.Identity
            if new:
                setattr(parent, name, new())
                hits += 1
    return m if hits else None


def main():
    N = 10
    W = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    net = ready(models.mobilenet_v3_small, W, "mobilenet_v3_small-047dcff4.pth")
    names, tf = W.meta["categories"], W.transforms()
    S = [split(b) for b in net.features[1:-1]]
    first, end = net.features[0], net.features[-1]
    assert len(S) == 11 and type(first[2]) is type(end[2]) is type(net.classifier[1]) is nn.Hardswish
    # Blocks that make the same number of maps are one group.
    outs = [s["narrow"][0].out_channels for s in S]
    GROUP = [sorted(set(outs)).index(o) for o in outs]
    with torch.no_grad():
        loaded = {k: load(p, tf) for k, p in PHOTOS.items()}
        taken = {}
        for k, (_, x) in loaded.items():
            y = start = first(x)
            recs = []
            for s in S:
                r, y = step(s, y)
                recs.append(r)
            z = end[1](end[0](y))
            last = F.hardswish(z)
            avg = last.mean((2, 3))
            raw = net.classifier[0](avg)
            taken[k] = {"first": start[0], "recs": recs, "z": z[0], "last": last[0], "avg": avg[0], "raw": raw[0], "hidden": F.hardswish(raw)[0]}
        T = list(taken.values())
        OUT = [distinct([torch.cat([F.interpolate(t["recs"][i]["out"][None], T[0]["recs"][GROUP.index(g)]["out"].shape[1:])[0] for i in range(11) if GROUP[i] == g], 2) for t in T], N) for g in range(5)]
        INNER = [distinct([t["recs"][i]["dw"] for t in T], N) for i in range(11)]
        LAST = distinct([t["last"] for t in T], N)
        TAIL = sorted(torch.stack([t["hidden"] for t in T]).std(0).topk(N).indices.tolist())
        SRC = [INNER[0]] + [OUT[GROUP[i - 1]] for i in range(1, 11)]

        arrays, blocks = {}, []
        arrays["conv1"] = first[0].weight[INNER[0]].numpy()
        arrays["conv1.slope"], arrays["conv1.shift"] = line(first[1], INNER[0])
        for i, s in enumerate(S):
            model_block(arrays, i, s, SRC[i], INNER[i], OUT[GROUP[i]])
            blocks.append({"group": GROUP[i], **block_meta(s, T[0]["recs"][i]), "cost": block_cost(s, T[0]["recs"][i])})
        arrays["last"] = end[0].weight[LAST][:, OUT[4], 0, 0].numpy()
        arrays["last.slope"], arrays["last.shift"] = line(end[1], LAST)
        x = loaded["cat"][1]
        whole = cost(net, x)
        assert abs(whole["mults"] / 1e9 - W.meta["_ops"]) < 1e-3, "must agree with the number torchvision publishes"
        tail = [cost(end[0], T[0]["recs"][-1]["out"][None]), cost(net.classifier[0], T[0]["avg"][None]), cost(net.classifier[3], T[0]["hidden"][None])]
        # The same wide layer in front of the average, where it would have to run at every one of the 49 spots.
        early = nn.Conv2d(576, 1024, 1)
        early_cost = cost(early, T[0]["last"][None])

        photo_meta, used = [], set()
        kept = {m: [0, 0, 0] for m in ("smooth", "relu", "open")}  # same answer in single blocks, number of such runs, same answer everywhere
        for key, (px, x) in loaded.items():
            t = taken[key]
            logits = net.classifier[3](t["hidden"][None])[0]
            assert torch.allclose(logits, net(x)[0], atol=1e-4), "the split-up run must equal the real model"
            probs = logits.softmax(0)
            classes = logits.topk(N).indices.tolist()
            used.update(classes)
            a = {"pixels": px, "ref.first": samples(t["first"][INNER[0]])}
            for i, s in enumerate(S):
                photo_block(a, i, s, t["recs"][i], SRC[i], INNER[i], OUT[GROUP[i]])
            for j, c in enumerate(LAST):
                a[f"last{j}"] = fine(t["z"][c])
            more = rest(96, OUT[4])
            a["ref.last"] = torch.einsum("oc,chw->ohw", end[0].weight[LAST][:, more, 0, 0], t["recs"][-1]["out"][more]).numpy()
            a["ref.averages"] = t["avg"][LAST].numpy()
            # The 1,024 numbers after the average: what the ten strongest averages add to each drawn one, and the rest together.
            fc = net.classifier[0]
            tails = because(a, TAIL, t["avg"], fc, t["raw"], N)
            why = because(a, classes, t["hidden"], net.classifier[3], logits, N)
            off = {}
            for mode in ("smooth", "relu", "open"):
                off[mode] = []
                for i in [*range(11), None]:
                    m = swapped(net, i, mode)
                    off[mode].append(None if m is None else outcome(m(x).softmax(1)[0], classes, used))
                ok = [r["best"][0] == classes[0] for r in off[mode] if r]
                kept[mode] = [kept[mode][0] + sum(ok[:-1]), kept[mode][1] + len(ok) - 1, kept[mode][2] + ok[-1]]
            # One change of each kind made a second way, with a hook in the untouched model.
            for mode, mod, new in (("smooth", net.features[6].block[1][2], F.silu), ("relu", net.features[6].block[1][2], F.relu)):
                h = [mod.register_forward_hook(lambda m, v, o, new=new: new(v[0]))]
                net.features[6].block[1][2].inplace = net.features[6].block[0][2].inplace = False
                h.append(net.features[6].block[0][2].register_forward_hook(lambda m, v, o, new=new: new(v[0])))
                if mode == "smooth":
                    h.append(net.features[6].block[2].scale_activation.register_forward_hook(lambda m, v, o: torch.sigmoid(v[0])))
                p = net(x).softmax(1)[0]
                [q.remove() for q in h]
                assert np.allclose(p[classes].numpy(), off[mode][5]["probs"], atol=1e-4), mode
            h = net.features[6].block[2].register_forward_hook(lambda m, v, o: v[0])
            assert np.allclose(net(x).softmax(1)[0, classes].numpy(), off["open"][5]["probs"], atol=1e-4)
            h.remove()
            write_pack("mobilenet-v3", key, a, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(),
                                               "why": why, "tail": tails, "off": off})
            photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
            print(key, [(names[c], round(probs[c].item(), 3)) for c in classes[:4]])
            for mode, runs in off.items():
                print("  ", mode, [None if o is None else (round(o["probs"][0], 2), "=" if o["best"][0] == classes[0] else names[o["best"][0]]) for o in runs])
        for i in range(11):
            if S[i]["se"] is not None:
                d = torch.stack([t["recs"][i]["dial"] for t in T])
                print(i + 1, "dials min/mean/max %.2f %.2f %.2f" % (d.min(), d.mean(), d.max()), "shut %.3f open %.3f" % ((d == 0).float().mean(), (d == 1).float().mean()))
    info = lambda n, w, link=None: {"name": n, "link": link, "params": w.meta["num_params"], "ops": w.meta["_ops"], "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"]}
    compare = [info("MobileNet V2", MobileNet_V2_Weights.IMAGENET1K_V1, "mobilenet-v2"), info("MobileNet V3 small", W), info("MobileNet V3 large", MobileNet_V3_Large_Weights.IMAGENET1K_V1)]
    for b in blocks:
        print({k: v for k, v in b.items() if k != "cost"}, {k: tuple(v.values()) for k, v in b["cost"].items()})
    print(whole, tail, early_cost, compare, kept)
    write_pack("mobilenet-v3", "model", arrays, {"photos": photo_meta, "blocks": blocks, "inner": INNER, "outs": OUT, "last": LAST, "tail": TAIL,
        "whole": whole, "tailCost": tail, "early": early_cost, "kept": kept, "compare": compare, "names": {i: names[i] for i in sorted(used)},
        "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
