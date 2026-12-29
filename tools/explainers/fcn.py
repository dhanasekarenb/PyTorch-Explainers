"""Record torchvision's pretrained FCN (ResNet-50) on sample photos: the head's sums, the 21 score maps, and the real answers for the
same photo at other sizes. The helpers are shared with deeplabv3.py and lraspp.py."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import segmentation
from torchvision.transforms import functional as TF

from common import OUT, quantize, write_pack

torch.set_num_threads(4)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
PHOTOS = {"astronaut": (sk / "astronaut.png", "NASA, public domain"), "cat": (sk / "chelsea.png", "Stefan van der Walt, CC0"),
          "coffee": (sk / "coffee.png", "Rachel Michetti, CC0"), "flower": (sl / "flower.jpg", "vultilion on Flickr, CC BY 2.0")}
N = 10  # maps drawn per layer
NAMES = {"__background__": "background", "aeroplane": "airplane", "diningtable": "dining table", "motorbike": "motorbike",
         "pottedplant": "potted plant", "tvmonitor": "tv monitor"}


def load(name, weights):
    file = Path.home() / ".cache/torch/hub/checkpoints" / weights.url.rsplit("/", 1)[1]
    assert file.exists(), "the weights must be on disk already"
    return getattr(segmentation, name)(weights=weights).eval()


def classes(weights):
    return [NAMES.get(c, c) for c in weights.meta["categories"]]


def photo(folder, key, weights):
    """The photo as the weights' own transform sees it. The page shows the resized photo as a JPEG."""
    im = Image.open(PHOTOS[key][0]).convert("RGB")
    x = weights.transforms()(im)[None]
    out = OUT / folder
    out.mkdir(parents=True, exist_ok=True)
    TF.resize(im, [520], antialias=True).save(out / f"{key}.jpg", quality=88)
    return im, x


def line(bn, c):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = bn.weight[c] / torch.sqrt(bn.running_var[c] + bn.eps)
    return torch.stack([slope, bn.bias[c] - bn.running_mean[c] * slope], -1)


def strongest(maps, weight, n=N):
    """The n input maps that move the given outputs most: spread of the map times size of the weight, over all photos."""
    size = weight.abs().flatten(2).sum(2) if weight.dim() == 4 else weight.abs()
    move = sum(m[0].std((1, 2)) * size.sum(0) for m in maps)
    return sorted(move.topk(n).indices.tolist())


def telling(maps, scores, weight, found, n=N):
    """The n maps that tell the found classes from the rest: how much more they add inside the area of a class than outside it."""
    lists = []
    for k in found:
        gain = 0
        for m, s in zip(maps, scores):
            area = s[0].argmax(0) == k
            if area.sum() > 20 and (~area).sum() > 20:
                gain = gain + (m[0][:, area].mean(1) - m[0][:, ~area].mean(1)) * weight[k]
        if not isinstance(gain, int):
            lists.append(gain.argsort(descending=True).tolist())
    chosen = []
    for rank in range(n):
        for order in lists:
            if order[rank] not in chosen and len(chosen) < n:
                chosen.append(order[rank])
    return sorted(chosen)


def partner(maps, weight, drawn, used=()):
    """The drawn input map that moves one 3x3 output most."""
    move = sum(m[0, drawn].std((1, 2)) * weight[drawn].abs().sum((1, 2)) for m in maps)
    return next(i for i in move.argsort(descending=True).tolist() if i not in used)


def winners(scores, size):
    return F.interpolate(scores, size=size, mode="bilinear", align_corners=False)[0]


def counts(full):
    return torch.bincount(full.argmax(0).flatten(), minlength=21).tolist()


def spots(h, w, n=40, seed=0):
    g = np.random.default_rng(seed)
    return np.stack([g.integers(0, h, n), g.integers(0, w, n)], 1)


def answer_refs(arrays, name, full):
    """The finished scores at 40 pixels, straight from the model, to check the page's enlarging and softmax."""
    at = spots(*full.shape[1:])
    arrays[f"ref.{name}.at"] = at.astype(np.float32)
    arrays[f"ref.{name}.score"] = full[:, at[:, 0], at[:, 1]].T.numpy()
    arrays[f"ref.{name}.share"] = full.softmax(0)[:, at[:, 0], at[:, 1]].T.numpy()


def thin(maps, most=98):
    """Values for a small drawing: every k-th cell of a big map. Nothing is averaged."""
    k = max(1, round(maps.shape[-1] / most))
    return quantize(maps[:, ::k, ::k].numpy())


def q16(a):
    return quantize(a.numpy(), bits=16)


def cost(net, x):
    """Weights in use and multiplications for one photo, counted layer by layer. The helper head used in training is left out."""
    total, hooks = [0], []
    for m in net.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            def count(mod, _, out):
                per = mod.weight[0].numel()
                total[0] += per * out.numel()
            hooks.append(m.register_forward_hook(count))
    aux, params = getattr(net, "aux_classifier", None), sum(p.numel() for p in net.parameters())
    if aux is not None:
        params -= sum(p.numel() for p in aux.parameters())
        net.aux_classifier = None
    net(x)
    for h in hooks:
        h.remove()
    if aux is not None:
        net.aux_classifier = aux
    return {"params": params, "mults": total[0]}


def main():
    W = segmentation.FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    net = load("fcn_resnet50", W)
    names, body, head = classes(W), net.backbone, net.classifier
    conv, bn, last = head[0], head[1], head[4]
    stages = [body.layer1, body.layer2, body.layer3, body.layer4]
    gaps = [s[-1].conv2.dilation[0] for s in stages]
    assert gaps == [1, 1, 2, 4] and [s[0].conv2.dilation[0] for s in stages] == [1, 1, 1, 2]
    assert [s[0].conv2.stride[0] for s in stages] == [1, 2, 1, 1]
    recs = {}
    with torch.no_grad():
        for key in PHOTOS:
            im, x = photo("fcn", key, W)
            r = {"im": im, "x": x}
            r["conv1"] = body.relu(body.bn1(body.conv1(x)))
            r["pool"] = h = body.maxpool(r["conv1"])
            r["stage"], r["gap_in"], r["gap_z"] = [], [], []
            for s in stages:
                h = s[:-1](h) if len(s) > 1 else h
                b = s[-1]
                a = b.relu(b.bn1(b.conv1(h)))
                r["gap_in"].append(a)
                r["gap_z"].append(b.conv2(a))
                h = b(h)
                r["stage"].append(h)
            r["z"] = conv(h)
            r["head"] = F.relu(bn(r["z"]))
            r["score"] = last(r["head"])
            r["full"] = net(x)["out"][0]
            assert torch.allclose(winners(r["score"], x.shape[-2:]), r["full"], atol=1e-4), "the split-up run must equal the real model"
            recs[key] = r
            print(key, tuple(x.shape), tuple(r["score"].shape))
        found = sorted({c for r in recs.values() for c, n in enumerate(counts(r["full"])) if n > 0.002 * r["full"][0].numel()})
        all_recs = list(recs.values())
        HEAD = telling([r["head"] for r in all_recs], [r["score"] for r in all_recs], last.weight[:, :, 0, 0], found)
        DEEP = strongest([r["stage"][3] for r in all_recs], conv.weight[HEAD])
        pair = [partner([r["stage"][3] for r in all_recs], conv.weight[c], DEEP) for c in HEAD]
        varied = lambda maps: sorted(sum(F.normalize(m[0].std((1, 2)), dim=0) for m in maps).topk(N).indices.tolist())
        FIRST = varied([r["conv1"] for r in all_recs])
        STAGE = [varied([r["stage"][i] for r in all_recs]) for i in range(3)] + [DEEP]
        gap = []  # one filter with its spacing in the last block of every stage: the output that varies most, the input that moves it most
        for i, s in enumerate(stages):
            w = s[-1].conv2.weight
            made = [F.relu(s[-1].bn2(r["gap_z"][i])) for r in all_recs]
            busy = sum((m[0] > 0.2 * m[0].amax((1, 2), keepdim=True)).float().mean((1, 2)) for m in made) / len(made)  # neither empty nor full
            c = sum(F.normalize(m[0].std((1, 2)), dim=0) for m in made).where((busy > 0.1) & (busy < 0.4), torch.tensor(0.0)).argmax().item()
            m = partner([r["gap_in"][i] for r in all_recs], w[c], list(range(w.shape[1])))
            gap.append((c, m))
        meta_photos = []
        for key, r in recs.items():
            H, Wd = r["x"].shape[-2:]
            arrays = {"conv1": thin(r["conv1"][0, FIRST], 49), "pool": thin(r["pool"][0, FIRST], 49), "stage0": thin(r["stage"][0][0, STAGE[0]], 49),
                      "stage1": thin(r["stage"][1][0, STAGE[1]]), "stage2": thin(r["stage"][2][0, STAGE[2]]),
                      "deep": q16(r["stage"][3][0, DEEP]), "z": q16(r["z"][0, HEAD]), "score": q16(r["score"][0])}
            for i, (c, m) in enumerate(gap):
                arrays[f"gap{i}.in"], arrays[f"gap{i}.z"] = q16(r["gap_in"][i][0, m]), q16(r["gap_z"][i][0, c])
                b, a = stages[i][-1], r["gap_in"][i]
                g, (gh, gw) = gaps[i], a.shape[-2:]
                pad, w, rest, value = F.pad(a, (g, g, g, g))[0], b.conv2.weight[c], [], []
                for y, q in ((0, 0), (gh // 2, gw // 2), (gh - 1, gw - 1)):
                    part = (pad[:, y:y + 2 * g + 1:g, q:q + 2 * g + 1:g] * w).sum((1, 2))
                    rest.append((part.sum() - part[m]).item())
                    value.append(b.relu(b.bn2(r["gap_z"][i]))[0, c, y, q].item())
                arrays[f"ref.gap{i}"], arrays[f"ref.gapValue{i}"] = np.array(rest, np.float32), np.array(value, np.float32)
            sh, sw = r["score"].shape[-2:]
            at = spots(sh, sw, 12, 1)
            y, q = at[:, 0], at[:, 1]
            arrays["ref.cells"] = at.astype(np.float32)
            arrays["ref.head"] = r["head"][0, HEAD][:, y, q].T.numpy()
            # What all maps that are not drawn add, summed by PyTorch.
            other = [c for c in range(512) if c not in HEAD]
            arrays["ref.classRest"] = torch.einsum("cn,kc->nk", r["head"][0, other][:, y, q], last.weight[:, other, 0, 0]).numpy()
            pad = F.pad(r["stage"][3], (1, 1, 1, 1))[0]
            rest = []
            for a, b in at.tolist():
                win = pad[:, a:a + 3, b:b + 3]
                rest.append([((win * conv.weight[c]).sum() - (win[DEEP[p]] * conv.weight[c, DEEP[p]]).sum()).item() for c, p in zip(HEAD, pair)])
            arrays["ref.headRest"] = np.array(rest, np.float32)
            answer_refs(arrays, "s520", r["full"])
            runs = []
            for side in (130, 260, 520, 780):
                xs = r["x"] if side == 520 else TF.normalize(TF.to_tensor(TF.resize(r["im"], [side], antialias=True)), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])[None]
                hooked = []
                hk = last.register_forward_hook(lambda m, i, o: hooked.append(o))
                full = net(xs)["out"][0]
                hk.remove()
                if side != 520:
                    arrays[f"score{side}"] = quantize(hooked[0][0].numpy()) if side == 780 else q16(hooked[0][0])  # the largest run in 8 bits
                    answer_refs(arrays, f"s{side}", full)
                runs.append({"side": side, "size": list(full.shape[1:]), "map": list(hooked[0].shape[2:]), "counts": counts(full)})
                n = full[0].numel()
                print("  ", key, side, {names[c]: round(100 * v / n, 1) for c, v in enumerate(counts(full)) if v})
            write_pack("fcn", key, arrays, {"size": [H, Wd], "map": [sh, sw], "runs": runs,
                       "sizes": [list(t.shape[2:]) for t in (r["conv1"], r["pool"], *r["stage"])]})
            meta_photos.append({"id": key, "credit": PHOTOS[key][1]})
        c = cost(net, torch.zeros(1, 3, 520, 520))
        print(c, W.meta["_ops"])
        write_pack("fcn", "model", {
            "head.weight": torch.stack([conv.weight[c, DEEP[p]] for c, p in zip(HEAD, pair)]).numpy(), "head.line": line(bn, HEAD).numpy(),
            "class.weight": last.weight[:, HEAD, 0, 0].numpy(), "class.bias": last.bias.numpy(),
            "gap.weight": torch.stack([s[-1].conv2.weight[c, m] for s, (c, m) in zip(stages, gap)]).numpy(),
            "gap.line": torch.stack([line(s[-1].bn2, c) for s, (c, m) in zip(stages, gap)]).numpy()},
            {"photos": meta_photos, "classes": names, "first": FIRST, "stage": STAGE, "head": HEAD, "pair": pair,
             "gap": [{"out": c, "in": m, "gap": g, "maps": s[-1].conv2.in_channels, "blocks": len(s)} for s, (c, m), g in zip(stages, gap, gaps)],
             "allParams": W.meta["num_params"], "ops": W.meta["_ops"], "metrics": W.meta["_metrics"]["COCO-val2017-VOC-labels"], "cost": c,
             "headParams": sum(p.numel() for p in head.parameters()), "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
