"""Record torchvision's pretrained ResNeXt-50 (32x4d) on sample photos: every block with its groups, and the real answer when groups
are switched off. The helpers at the top are shared with wide_resnet.py and regnet.py."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import models

from common import quantize, write_pack

torch.set_num_threads(4)
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # full 32-bit sums, so that runs equal the processor's
GPU = "cuda" if torch.cuda.is_available() else "cpu"
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
TOP = 10  # classes listed, and maps listed per class


def pretrained(make, W, file):
    """A model with weights that are on disk already. Nothing is downloaded."""
    path = Path.home() / ".cache/torch/hub/checkpoints" / file
    assert W.url.endswith(file) and path.exists(), "the weights must be on disk already"
    net = make()
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval()


def load(path, W):
    """The photo as the weights' own transform cuts it, as bytes and as the network's input."""
    tf = W.transforms()
    im = Image.open(path).convert("RGB")
    crop = TF.center_crop(TF.resize(im, tf.resize_size, interpolation=tf.interpolation, antialias=tf.antialias), tf.crop_size)
    px, x = np.asarray(crop, np.uint8), tf(im)
    assert torch.allclose(TF.normalize(torch.tensor(px).permute(2, 0, 1) / 255, tf.mean, tf.std), x, atol=1e-6)
    return px, x[None]


def line(bn, c=slice(None)):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return slope[c].detach().numpy(), (bn.bias - bn.running_mean * slope)[c].detach().numpy()


def put_line(arrays, key, weight, bn, c):
    arrays[key] = weight.detach().numpy()
    arrays[f"{key}.slope"], arrays[f"{key}.shift"] = line(bn, c)


def put_maps(arrays, key, maps):
    """A range of its own for each map: sums that are read back from the values need the precision."""
    for j, m in enumerate(maps):
        arrays[f"{key}{j}"] = quantize(m.numpy(), symmetric=True, bits=16)


def spread(maps):
    """How much each map varies, made comparable between photos."""
    return sum(F.normalize(m.flatten(1).std(1), dim=0) for m in maps)


def best(score, n):
    return sorted(score.topk(n).indices.tolist())


def samples(a, n=7):
    """A few cells of each map, for the check on the page's sums."""
    k = a.shape[-1] // n
    return a[:, ::k, ::k].flatten(1)[:, ::5].numpy()


def without(n, c):
    """A mask of the channels that are not in c."""
    more = torch.ones(n, dtype=bool)
    more[c] = False
    return more


def rest(weight, maps, c):
    """The part of 1x1 sums that comes from the channels that are not in c, added up on its own."""
    more = without(maps.shape[0], c)
    return samples(torch.einsum("oc,chw->ohw", weight[:, more, 0, 0], maps[more]))


def first_filters(w, n):
    """Clear and different filters: smooth ones (neighbouring weights agree), none too similar to another."""
    smooth = (w[:, :, :-1, :-1] * (w[:, :, :-1, 1:] + w[:, :, 1:, :-1])).sum((1, 2, 3))
    unit, chosen = F.normalize(w.flatten(1), dim=1), []
    for f in smooth.argsort(descending=True).tolist():
        if all((unit[f] @ unit[c]).abs() < 0.55 for c in chosen):
            chosen.append(f)
        if len(chosen) == n:
            break
    return sorted(chosen)


def why(arrays, feat, fc, logits, classes):
    """Why each class got its score: the ten channels that added most to it, and everything else together."""
    pooled, out = feat.mean((1, 2)), []
    for j, k in enumerate(classes):
        part = pooled * fc.weight[k]
        c = part.topk(TOP).indices
        out.append({"channels": c.tolist(), "average": pooled[c].tolist(), "weight": fc.weight[k][c].tolist(),
                    "rest": (part.sum() - part[c].sum()).item(), "bias": fc.bias[k].item(), "score": logits[k].item()})
        arrays[f"why{j}"] = quantize(feat[c].numpy(), symmetric=True, bits=16)
    return out


def blocks_of(net):
    return [(s, b) for s in range(4) for b in getattr(net, f"layer{s + 1}")]


def record(net, x):
    """A bottleneck network taken apart. `a`, `b` and `change` are after batch norm and before any ReLU."""
    first = F.relu(net.bn1(net.conv1(x)))
    x = pool = net.maxpool(first)
    rec = []
    for _, k in blocks_of(net):
        a = k.bn1(k.conv1(x))
        b = k.bn2(k.conv2(F.relu(a)))
        change = k.bn3(k.conv3(F.relu(b)))
        skip = x if k.downsample is None else k.downsample(x)
        y = F.relu(skip + change)
        rec.append({"in": x[0], "a": a[0], "b": b[0], "change": change[0], "skip": skip[0], "out": y[0]})
        x = y
    logits = net.fc(x.mean((2, 3)))
    return first[0], pool[0], rec, logits[0]


def same(a, b, tol=2e-4):
    """Shares from the graphics card against the processor."""
    worst = (a - b).abs().max().item()
    assert worst < tol, f"the graphics card differs by {worst}"


def masked(net, x, masks, size=32):
    """Runs of the untouched torchvision model. `masks` holds, for some blocks, a row per run of 1 (keep) and 0 (remove) for each
    middle channel. It is applied after the 3x3 layer's batch norm, which is the same as after its ReLU."""
    n = len(next(iter(masks.values())))
    out = []
    for at in range(0, n, size):
        hooks = [b.bn2.register_forward_hook(lambda m, i, o, k=masks[i][at:at + size].to(x): o * k[:, :, None, None])
                 for i, (_, b) in enumerate(blocks_of(net)) if i in masks]
        out.append(net(x.expand(min(size, n - at), -1, -1, -1)).softmax(1).cpu())
        for h in hooks:
            h.remove()
    return torch.cat(out)


def put_runs(arrays, key, p, classes, used):
    """Runs as arrays: the shares of the listed classes, and the best answer with its share. Returns the best answers."""
    share, top = p.max(-1)
    used.update(top.unique().tolist())
    arrays[key] = (np.round(p[..., classes].numpy() * 65535).astype(np.uint16), 0, 1)
    arrays[f"{key}.best"] = top.numpy().astype(np.uint16)
    arrays[f"{key}.share"] = (np.round(share.numpy() * 65535).astype(np.uint16), 0, 1)
    return top


def layers_of(b, side):
    """Weights and multiplications of the three layers in the middle path of a block; `side` is the side of the maps that come in."""
    n = side // b.conv2.stride[0]
    return {"weights": [c.weight.numel() for c in (b.conv1, b.conv2, b.conv3)],
            "ops": [b.conv1.weight.numel() * side * side, b.conv2.weight.numel() * n * n, b.conv3.weight.numel() * n * n]}


def size_of(name, make, W, **more):
    """Facts about one library model. It is built without weights."""
    with torch.device("meta"):
        m = make()
    assert sum(p.numel() for p in m.parameters()) == W.meta["num_params"]
    return {"name": name, "blocks": [len(getattr(m, f"layer{i}")) for i in range(1, 5)], "params": W.meta["num_params"], "ops": W.meta["_ops"],
            "top1": W.meta["_metrics"]["ImageNet-1K"]["acc@1"], "weights": str(W).split(".")[-1], **more}


def stem_arrays(net, filters):
    a = {}
    put_line(a, "conv1", net.conv1.weight[filters], net.bn1, filters)
    return a


def whole_block(a, b, outs):
    """Every weight the first block needs to make the drawn maps, so that the browser can calculate it from the photo."""
    put_line(a, "all.a", b.conv1.weight[:, :, 0, 0], b.bn1, slice(None))
    put_line(a, "all.b", b.conv2.weight, b.bn2, slice(None))
    put_line(a, "all.c", b.conv3.weight[outs][:, :, 0, 0], b.bn3, outs)
    put_line(a, "all.skip", b.downsample[0].weight[outs][:, :, 0, 0], b.downsample[1], outs)


@torch.no_grad()
def main():
    W = models.ResNeXt50_32X4D_Weights.IMAGENET1K_V2
    net = pretrained(models.resnext50_32x4d, W, "resnext50_32x4d-1a0047aa.pth")
    names, tf = W.meta["categories"], W.transforms()
    BLOCKS, GROUPS = blocks_of(net), 32
    assert len(BLOCKS) == 16 and all(b.conv2.groups == GROUPS for _, b in BLOCKS)
    LANES, EACH, MEMBERS = 4, 2, 4  # groups drawn per block, maps drawn per group, and maps of the group that are stored
    N = LANES * EACH
    loaded = {k: load(p, W) for k, p in PHOTOS.items()}
    taken = {k: record(net, x) for k, (_, x) in loaded.items()}
    for k, (_, x) in loaded.items():
        assert torch.allclose(taken[k][3], net(x)[0], atol=1e-4), "the split-up run must equal the real model"
    FILTERS = first_filters(net.conv1.weight, N)
    # A shortcut keeps each channel in its place, so one stage shows the same channels in all its blocks.
    OUT = [best(spread([t[2][i]["out"] for t in taken.values() for i in range(16) if BLOCKS[i][0] == s]), N) for s in range(4)]
    lanes = []
    for i, (_, b) in enumerate(BLOCKS):
        each = b.conv2.out_channels // GROUPS
        lively = spread([F.relu(t[2][i]["b"]) for t in taken.values()])
        busy = sum(F.relu(t[2][i]["a"]).mean((1, 2)) for t in taken.values())
        lanes.append([])
        for g in best(lively.view(GROUPS, each).topk(EACH, 1).values.sum(1), LANES):
            outs = [g * each + c for c in best(lively[g * each:(g + 1) * each], EACH)]
            # Of the maps this group reads: the four that matter most to the two drawn results.
            reach = b.conv2.weight[outs].abs().sum((0, 2, 3)) * busy[g * each:(g + 1) * each]
            lanes[-1].append({"group": g, "outs": outs, "members": [g * each + c for c in reach.topk(MEMBERS).indices.tolist()]})

    model_arrays, meta_blocks = stem_arrays(net, slice(None)), []
    whole_block(model_arrays, BLOCKS[0][1], OUT[0])
    for i, (s, b) in enumerate(BLOCKS):
        each = b.conv2.out_channels // GROUPS
        inp = FILTERS if i == 0 else OUT[BLOCKS[i - 1][0]]
        outs = [c for l in lanes[i] for c in l["outs"]]
        members = [c for l in lanes[i] for c in l["members"]]
        put_line(model_arrays, f"b{i}.a", b.conv1.weight[members][:, inp, 0, 0], b.bn1, members)
        own = torch.stack([b.conv2.weight[o][[m - l["group"] * each for m in l["members"]]] for l in lanes[i] for o in l["outs"]])
        put_line(model_arrays, f"b{i}.b", own, b.bn2, outs)
        put_line(model_arrays, f"b{i}.c", b.conv3.weight[OUT[s]][:, outs, 0, 0], b.bn3, OUT[s])
        r = taken["cat"][2][i]
        meta_blocks.append({"stage": s, "in": b.conv1.in_channels, "mid": b.conv2.out_channels, "out": b.conv3.out_channels, "each": each,
                            "stride": b.conv2.stride[0], "from": r["in"].shape[-1], "side": r["out"].shape[-1],
                            "projection": b.downsample is not None, **layers_of(b, r["in"].shape[-1])})
    with torch.device("meta"):
        plain = models.resnet50()
    for m, (_, b) in zip(meta_blocks, blocks_of(plain)):
        m["plain"] = {"mid": b.conv2.out_channels, **layers_of(b, m["from"])}

    fast = pretrained(models.resnext50_32x4d, W, "resnext50_32x4d-1a0047aa.pth").to(GPU)
    photo_meta, used, stay, lasts = [], set(), [0] * 16, []
    eye = torch.ones(GROUPS, GROUPS) - torch.eye(GROUPS)
    wide = lambda i, m: m.repeat_interleave(meta_blocks[i]["each"], 1)
    for key, (px, x) in loaded.items():
        first, pool, rec, logits = taken[key]
        probs = logits.softmax(0)
        classes = logits.topk(TOP).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px}
        for i, (s, b) in enumerate(BLOCKS):
            r, each = rec[i], meta_blocks[i]["each"]
            outs = [c for l in lanes[i] for c in l["outs"]]
            members = [c for l in lanes[i] for c in l["members"]]
            if i > 0:  # the browser calculates the first block itself
                put_maps(arrays, f"b{i}.a", r["a"][members])
                put_maps(arrays, f"b{i}.c", r["change"][OUT[s]])
                if b.downsample is not None:
                    put_maps(arrays, f"b{i}.skip", r["skip"][OUT[s]])
            if each > MEMBERS:  # else the page has every map of the group and makes these itself
                put_maps(arrays, f"b{i}.b", r["b"][outs])
                ref = []
                for l in lanes[i]:
                    more = [m for m in range(l["group"] * each, (l["group"] + 1) * each) if m not in l["members"]]
                    ref.append(F.conv2d(F.relu(r["a"][more])[None], b.conv2.weight[l["outs"]][:, [m - l["group"] * each for m in more]], stride=b.conv2.stride, padding=1)[0])
                arrays[f"ref.b{i}.group"] = samples(torch.cat(ref))
            arrays[f"ref.b{i}.a"] = rest(b.conv1.weight[members], r["in"], FILTERS if i == 0 else OUT[BLOCKS[i - 1][0]])
            arrays[f"ref.b{i}.b"], arrays[f"ref.b{i}.out"] = samples(r["b"][outs]), samples(r["out"][OUT[s]])
            arrays[f"ref.b{i}.c"] = rest(b.conv3.weight[OUT[s]], F.relu(r["b"]), outs)
        arrays["ref.first"], arrays["ref.pool"] = samples(first[FILTERS]), samples(pool[FILTERS])
        arrays["ref.averages"] = rec[15]["out"].mean((1, 2))[OUT[3]].numpy()

        # Real runs. One group off; then more and more groups off, starting from the group that alone changes the share least or most.
        gx = x.to(GPU)
        whole = masked(fast, gx, {0: wide(0, torch.ones(1, GROUPS))})[0]
        same(whole, probs)
        one = torch.stack([masked(fast, gx, {i: wide(i, eye)}) for i in range(16)])
        alone = net.layer1[1].bn2.register_forward_hook(lambda m, a, o: o * wide(1, eye)[5][None, :, None, None])
        same(net(x).softmax(1)[0], one[1, 5])
        alone.remove()
        order = one[:, :, classes[0]].argsort(1, descending=True)  # the group that is missed least comes first
        many = {}
        for name, o in (("weak", order), ("strong", order.flip(1))):
            m = torch.ones(16, GROUPS + 1, GROUPS)
            for i in range(16):
                for n in range(GROUPS + 1):
                    m[i, n, o[i, :n]] = 0
            many[name] = torch.cat([torch.stack([masked(fast, gx, {i: wide(i, m[i])}) for i in range(16)]),
                                    masked(fast, gx, {i: wide(i, m[i]) for i in range(16)})[None]])
        top = put_runs(arrays, "one", one, classes, used)
        arrays["order"] = order.numpy().astype(np.uint8)
        for i in range(16):
            stay[i] += int((top[i] == classes[0]).sum())
        for name, p in many.items():
            t = put_runs(arrays, f"many.{name}", p, classes, used)
            # The largest number of groups up to which the answer never changes.
            holds = [int((t[i] == classes[0]).int().cumprod(0).sum()) - 1 for i in range(17)]
            lasts.append((key, name, holds))
            print(key, name, "answer holds up to n groups off:", holds)
        reasons = why(arrays, rec[15]["out"], net.fc, logits, classes)
        write_pack("resnext", key, arrays, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(),
                                            "why": reasons, "holds": {n: h for k, n, h in lasts if k == key}})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        print(key, [(names[c], round(probs[c].item(), 3)) for c in classes[:3]], "one group off, lowest share per block", one[:, :, classes[0]].min(1).values.numpy().round(2).tolist())
    print("same answer with one group off, of 160 per block:", stay)

    sizes = [size_of("ResNet-50", models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, groups=1, each=64),
             size_of("ResNeXt-50 32×4d", models.resnext50_32x4d, W, groups=32, each=4),
             size_of("ResNet-101", models.resnet101, models.ResNet101_Weights.IMAGENET1K_V2, groups=1, each=64),
             size_of("ResNeXt-101 32×8d", models.resnext101_32x8d, models.ResNeXt101_32X8D_Weights.IMAGENET1K_V2, groups=32, each=8),
             size_of("ResNeXt-101 64×4d", models.resnext101_64x4d, models.ResNeXt101_64X4D_Weights.IMAGENET1K_V1, groups=64, each=4)]
    print(*sizes, sep="\n")
    write_pack("resnext", "model", model_arrays, {"photos": photo_meta, "sizes": sizes, "blocks": meta_blocks, "names": {i: names[i] for i in sorted(used)},
        "filters": FILTERS, "outs": OUT, "lanes": lanes, "groups": GROUPS, "stay": stay, "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
