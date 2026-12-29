"""Record torchvision's 8-bit MobileNet V2 on sample photos: its whole-number maps, the scale and zero point of every layer, full
whole-number sums, what happens when the weights get even fewer bits, and two fair comparisons of 8-bit and decimal numbers."""
import copy
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import MobileNet_V2_Weights
from torchvision.models import quantization as tq
from torchvision.models.quantization import MobileNet_V2_QuantizedWeights

from common import write_pack

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(4)
assert "qnnpack" in torch.backends.quantized.supported_engines
W, D = MobileNet_V2_QuantizedWeights.IMAGENET1K_QNNPACK_V1, MobileNet_V2_Weights.IMAGENET1K_V2
CACHE = Path.home() / ".cache/torch/hub/checkpoints"
FILE, DECIMAL_FILE = [CACHE / w.url.rsplit("/", 1)[1] for w in (W, D)]
assert FILE.name == "mobilenet_v2_qnnpack_37f702c5.pth" and DECIMAL_FILE.name == "mobilenet_v2-7ebf99e0.pth" and FILE.exists() and DECIMAL_FILE.exists()
names = W.meta["categories"]


def load_model():
    m = tq.mobilenet_v2(quantize=True)
    torch.backends.quantized.engine = "qnnpack"
    m.load_state_dict(torch.load(FILE, weights_only=True))
    return m.eval()


torch.backends.quantized.engine = "qnnpack"
net = load_model()
prepare = W.transforms()
MEAN, STD = np.array(prepare.mean, np.float32), np.array(prepare.std, np.float32)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
BLOCKS = list(net.features)[1:-1]
assert len(BLOCKS) == 17
GROUPS, seen = [], 0  # torchvision's own setting: channels, repeats
for c, n in [(16, 1), (24, 2), (32, 3), (64, 4), (96, 3), (160, 3), (320, 1)]:
    GROUPS.append(list(range(seen, seen + n)))
    assert all(b.out_channels == c for b in BLOCKS[seen : seen + n])
    seen += n
GROUP_OF = [g for g, b in enumerate(GROUPS) for _ in b]
WIDE, THIN = 10, 5  # maps drawn per wide and per thin layer
BITS = [6, 4, 3, 2]


def split(b):
    """(widen or None, depthwise, narrow) of a block. Batch norm and ReLU are already part of them."""
    parts = [m for m in b.conv.modules() if hasattr(m, "set_weight_bias")]
    return (parts[0] if len(parts) == 3 else None), parts[-2], parts[-1]


STEPS = [split(b) for b in BLOCKS]
FIRST, LAST, FC = net.features[0][0], net.features[-1][0], net.classifier[1]


def ints(q):
    return q.int_repr()


def full(module, scale_in):
    """The weights as whole numbers, their scale, and the bias as a 32-bit whole number, as the 8-bit engine uses them."""
    w = module.weight()
    assert w.qscheme() == torch.per_tensor_affine and w.q_zero_point() == 0 and w.dtype == torch.qint8
    return ints(w), w.q_scale(), torch.round(module.bias().double() / (scale_in * w.q_scale()))


def signed(a):
    """int8 as bytes, with a range that gives the same whole numbers back."""
    a = a.numpy()
    assert a.dtype == np.int8
    return (a.astype(np.int16) + 128).astype(np.uint8), -128, 127


def grid(q):
    return {"scale": q.q_scale(), "zero": q.q_zero_point()}


def fewer(weight, bits, per_filter):
    """Weights rounded to `bits` bits: 2^(bits-1) - 1 steps on each side of 0, with one scale for the layer or one per filter."""
    w, s = ints(weight).numpy().astype(np.float64), weight.q_scale()
    n = 2 ** (bits - 1) - 1
    if not per_filter:
        top = np.abs(w).max()
        return torch._make_per_tensor_quantized_tensor(torch.tensor(np.rint(w * n / top).astype(np.int8)), top * s / n, 0)
    top = np.maximum(np.abs(w.reshape(len(w), -1)).max(1), 1)
    level = np.rint(w * n / top.reshape(-1, *[1] * (w.ndim - 1))).astype(np.int8)
    return torch._make_per_channel_quantized_tensor(torch.tensor(level), torch.tensor(top * s / n), torch.zeros(len(top), dtype=torch.long), 0)


def layers(m):
    return [x for x in m.modules() if hasattr(x, "set_weight_bias") and callable(getattr(x, "weight", None))]


def smaller(bits, per_filter):
    m = load_model()
    for x in layers(m):
        x.set_weight_bias(fewer(x.weight(), bits, per_filter), x.bias())
    return m


def twin(x):
    """The same network with decimal sums: the 8-bit weights turned back into decimals, and no rounding of the maps."""
    conv = lambda m, x, relu: (lambda y: F.relu(y) if relu else y)(F.conv2d(x, m.weight().dequantize(), m.bias(), m.stride, m.padding, 1, m.groups))
    x = conv(FIRST, x, True)
    for b, (widen, depth, narrow) in zip(BLOCKS, STEPS):
        y = conv(widen, x, True) if widen else x
        y = conv(narrow, conv(depth, y, True), False)
        x = x + y if b.use_res_connect else y
    return F.linear(conv(LAST, x, True).mean((2, 3)), FC.weight().dequantize(), FC.bias())


def load(path):
    x = prepare(Image.open(path).convert("RGB"))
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


def record(x):
    r = {"input": net.quant(x)}
    y = r["first"] = net.features[0](r["input"])
    r["blocks"] = []
    for b, (widen, depth, narrow) in zip(BLOCKS, STEPS):
        wide = widen(y) if widen else y
        filtered = depth(wide)
        change = narrow(filtered)
        out = b.skip_add.add(y, change) if b.use_res_connect else change
        r["blocks"].append({"in": y, "wide": wide, "filtered": filtered, "change": change, "out": out})
        y = out
    r["last"] = LAST(y)
    r["average"] = F.adaptive_avg_pool2d(r["last"], (1, 1))
    r["score"] = FC(torch.flatten(r["average"], 1))
    return r


photo_meta, used = [], set()
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: record(x) for k, (_, x) in loaded.items()}
    real = lambda q: q.dequantize()[0]
    WIDES = [distinct([torch.cat([F.interpolate(real(r["blocks"][i]["wide"])[None], r["blocks"][i]["filtered"].shape[2:], mode="area")[0], real(r["blocks"][i]["filtered"])], 2) for r in recs.values()], WIDE) for i in range(17)]
    THINS = [distinct([torch.cat([real(r["blocks"][i]["out"]) for i in g], 2) for r in recs.values()], THIN) for g in GROUPS]
    LASTS = []  # two maps that each photo lights up most, so no photo shows ten empty ones
    for r in recs.values():
        LASTS += [c for c in real(r["last"]).mean((1, 2)).argsort(descending=True).tolist() if c not in LASTS][:2]
    LASTS.sort()

    small = {(b, p): smaller(b, p) for b in BITS for p in (False, True)}

    # A fair before and after: the decimal file of torchvision (trained with another, newer recipe) rounded to 8 bits here.
    decimal = tq.mobilenet_v2(quantize=False)
    decimal.load_state_dict(torch.load(DECIMAL_FILE, weights_only=True))
    decimal.eval()
    torch.backends.quantized.engine = "qnnpack"
    resized = D.transforms()
    own_input = {k: resized(Image.open(p).convert("RGB"))[None] for k, p in PHOTOS.items()}
    ours = copy.deepcopy(decimal)
    ours.fuse_model(is_qat=False)
    ours.qconfig = torch.ao.quantization.get_default_qconfig("qnnpack")
    torch.ao.quantization.prepare(ours, inplace=True)
    for x in own_input.values():
        ours(x)  # calibration: only these five photos
    torch.ao.quantization.convert(ours, inplace=True)
    with tempfile.TemporaryDirectory() as t:
        torch.save(ours.state_dict(), Path(t) / "ours.pth")
        ours_size = os.path.getsize(Path(t) / "ours.pth")

    def result(p, classes):
        t = p.argmax().item()
        used.add(t)
        return {"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]}

    for key, (px, x) in loaded.items():
        r = recs[key]
        assert torch.equal(ints(r["score"]), ints(net.classifier(torch.flatten(r["average"], 1)))) and torch.equal(r["score"].dequantize(), net(x)), "the split-up run must equal the real model"
        logits = r["score"].dequantize()[0]
        order = logits.topk(10).indices.tolist()
        used.update(order)
        q = {n: ints(r[n])[0] for n in ("input", "first", "last")}
        arrays, refs = {"pixels": px, "ref.input": q["input"].flatten()[::37].numpy(), "ref.first": q["first"][WIDES[0]].flatten()[::37].numpy()}, {"filtered": [], "out": []}
        for i, b in enumerate(r["blocks"]):
            wc, tc = WIDES[i], THINS[GROUP_OF[i]]
            v = {n: ints(m)[0] for n, m in b.items()}
            if STEPS[i][0]:
                arrays[f"wide{i}"] = v["wide"][wc].numpy()
                at = v["wide"][wc].flatten(1).argmax(1)
                arrays[f"widen{i}.at"] = at.numpy().astype(np.float32)
                arrays[f"widen{i}.in"] = v["in"].flatten(1)[:, at].T.contiguous().numpy()
            refs["filtered"].append(v["filtered"][wc].flatten()[:: v["filtered"][wc].numel() // 240][:240].numpy())
            arrays[f"change{i}"] = v["change"][tc].numpy()
            at = (v["change"][tc].int() - b["change"].q_zero_point()).abs().flatten(1).argmax(1)
            arrays[f"narrow{i}.at"] = at.numpy().astype(np.float32)
            arrays[f"narrow{i}.in"] = v["filtered"].flatten(1)[:, at].T.contiguous().numpy()
            refs["out"].append(v["out"][tc].flatten()[:: max(1, v["out"][tc].numel() // 240)][:240].numpy())
        arrays["ref.filtered"], arrays["ref.out"] = [np.stack(refs[n]) for n in ("filtered", "out")]
        at = q["last"][LASTS].flatten(1).argmax(1)
        arrays["last"], arrays["last.at"] = q["last"][LASTS].numpy(), at.numpy().astype(np.float32)
        arrays["last.in"] = ints(r["blocks"][-1]["out"])[0].flatten(1)[:, at].T.contiguous().numpy()
        average = ints(r["average"]).flatten()
        arrays["average"] = average[LASTS].numpy()

        w, ws, bias = full(FC, r["average"].q_scale())
        values = average.long() - r["average"].q_zero_point()
        why = []
        for j, c in enumerate(order):
            part = values * w[c].long()
            best = part.topk(8).indices
            why.append({"channels": best.tolist(), "average": average[best].tolist(), "weight": w[c][best].tolist(), "rest": (part.sum() - part[best].sum()).item(),
                        "bias": int(bias[c]), "score": ints(r["score"])[0, c].item()})
            arrays[f"why{j}"] = q["last"][best].numpy()
        probs = logits.softmax(0)
        decimals = twin(x).softmax(1)[0]
        fewer_bits = {str(b): {"layer": result(small[b, False](x).softmax(1)[0], order), "filter": result(small[b, True](x).softmax(1)[0], order)} for b in BITS}
        before, after = decimal(own_input[key]).softmax(1)[0], ours(own_input[key]).softmax(1)[0]
        shown = before.topk(4).indices.tolist()
        used.update(shown)
        write_pack("quantization", key, arrays, {"classes": order, "probs": probs[order].tolist(), "expSum": logits.double().exp().sum().item(), "why": why, "bits": fewer_bits,
                                                 "twin": result(decimals, order), "fair": {"classes": shown, "before": result(before, shown), "after": result(after, shown)}})
        photo_meta.append({"id": key, "best": order[0], "credit": CREDITS[key]})
        say = lambda r: f"{names[r['best'][0]]} {r['best'][1]:.3f}"
        print(key, names[order[0]], round(probs[order[0]].item(), 3), "| twin", say(result(decimals, order)), "| decimal file", say(result(before, shown)), "| rounded by us", say(result(after, shown)))
        print("  ", {b: (say(v["layer"]), say(v["filter"])) for b, v in fewer_bits.items()})

    r = recs["cat"]
    weights, blocks = {}, []

    def store(name, module, rows, scale_in, scale_out):
        """The drawn filters of one layer as whole numbers; returns its scales."""
        w, s, bias = full(module, scale_in)
        weights[f"{name}.weight"] = signed(w[rows])
        weights[f"{name}.bias"] = bias[rows].numpy().astype(np.float32)
        assert np.array_equal(weights[f"{name}.bias"].astype(np.float64), bias[rows].numpy()), "the 32-bit bias must survive storing"
        flat = w.flatten(1).int()
        weights[f"{name}.hist"] = torch.bincount(w.flatten().int() + 128, minlength=256).numpy().astype(np.float32)
        weights[f"{name}.top"] = flat.abs().amax(1)[rows].numpy().astype(np.float32)
        for b in BITS:
            n = 2 ** (b - 1) - 1
            weights[f"{name}.hist{b}"] = torch.bincount(ints(fewer(module.weight(), b, True)).flatten().int() + n, minlength=2 * n + 1).numpy().astype(np.float32)
        return {"scale": s, "top": flat.abs().max().item(), "count": w.numel(), "filters": w.shape[0]}

    first = store("first", FIRST, WIDES[0], r["input"].q_scale(), r["first"].q_scale())
    for i, b in enumerate(r["blocks"]):
        widen, depth, narrow = STEPS[i]
        tc = THINS[GROUP_OF[i]]
        blocks.append({"in": b["in"].shape[1], "wide": b["wide"].shape[1], "out": b["out"].shape[1], "stride": depth.stride[0], "sideIn": b["in"].shape[2], "side": b["out"].shape[2],
                       "widens": widen is not None, "shortcut": BLOCKS[i].use_res_connect,
                       "grids": {n: grid(b[n]) for n in ("in", "wide", "filtered", "change", "out")},
                       "weights": {"widen": store(f"widen{i}", widen, WIDES[i], b["in"].q_scale(), None) if widen else None,
                                   "filter": store(f"filter{i}", depth, WIDES[i], b["wide"].q_scale(), None),
                                   "narrow": store(f"narrow{i}", narrow, tc, b["filtered"].q_scale(), None)}})
    last = store("last", LAST, LASTS, r["blocks"][-1]["out"].q_scale(), None)
    all_layers = layers(net)
    counts = {"weights": sum(m.weight().numel() for m in all_layers), "biases": sum(m.bias().numel() for m in all_layers), "layers": len(all_layers)}

offers = []
for n, e in (("MobileNet V2", "MobileNet_V2"), ("MobileNet V3 Large", "MobileNet_V3_Large"), ("ShuffleNet V2 x0.5", "ShuffleNet_V2_X0_5"), ("ShuffleNet V2 x1.0", "ShuffleNet_V2_X1_0"),
             ("ShuffleNet V2 x1.5", "ShuffleNet_V2_X1_5"), ("ShuffleNet V2 x2.0", "ShuffleNet_V2_X2_0"), ("GoogLeNet", "GoogLeNet"), ("ResNet-18", "ResNet18"), ("ResNet-50", "ResNet50"),
             ("Inception V3", "Inception_V3"), ("ResNeXt-101 32x8d", "ResNeXt101_32X8D"), ("ResNeXt-101 64x4d", "ResNeXt101_64X4D")):
    w = getattr(tq, f"{e}_QuantizedWeights").DEFAULT
    d = w.meta["unquantized"]
    acc = lambda x: x.meta["_metrics"]["ImageNet-1K"]["acc@1"]
    offers.append({"name": n, "size": w.meta["_file_size"], "from": d.meta["_file_size"], "top1": acc(w), "fromTop1": acc(d)})
assert W.meta["num_params"] >= counts["weights"]
files = {"eight": os.path.getsize(FILE), "decimal": os.path.getsize(DECIMAL_FILE), "ours": ours_size}
print(files, counts, {k: round(255 * v["scale"], 2) for k, v in {"in": grid(r["input"]), "first": grid(r["first"]), "last": grid(r["last"]), "score": grid(r["score"])}.items()})
print([[(round(-b["grids"][n]["zero"] * b["grids"][n]["scale"], 1), round((255 - b["grids"][n]["zero"]) * b["grids"][n]["scale"], 1)) for n in ("wide", "filtered", "change", "out")] for b in blocks])
write_pack("quantization", "model", weights,
    {"photos": photo_meta, "groups": GROUPS, "blocks": blocks, "first": first, "last": last, "head": {"scale": full(FC, 1)[1]},
     "grids": {n: grid(r[n]) for n in ("input", "first", "last", "average", "score")}, "counts": counts, "files": files, "offers": offers,
     "names": {i: names[i] for i in sorted(used)}, "wide": WIDES, "thin": THINS, "lastMaps": LASTS, "mean": MEAN.tolist(), "std": STD.tolist(), "weights": str(W), "torch": torch.__version__})
