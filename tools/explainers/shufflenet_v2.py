"""Record torchvision's pretrained ShuffleNet V2 (1.0x) on sample photos: every unit, the sums behind the drawn channels, where the
shuffle sends each channel, and what happens to the answer when shuffles are skipped."""
import copy
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.models.shufflenetv2 import channel_shuffle

from common import quantize, write_pack

torch.set_num_threads(4)
W = models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints/shufflenetv2_x1-5666bf0f80.pth"
assert W.url.endswith(file.name) and file.exists(), "the weights must be on disk already"
net = models.shufflenet_v2_x1_0()
net.load_state_dict(torch.load(file, weights_only=True))
net.eval()
names = list(W.meta["categories"])
names[names.index("nipple")] = "baby bottle nipple"  # what this ImageNet class shows; its short name misleads
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
STAGES = [list(net.stage2), list(net.stage3), list(net.stage4)]
N = 8  # channels drawn per unit, as rows of the picture
HALF = N // 2
K = 5  # terms of a 1x1 sum shown one by one; the others are one number


def first(x):
    return net.maxpool(net.conv1(x))


def join(u, x):
    """Both halves of a unit next to each other, before the shuffle. Same as torchvision's InvertedResidual.forward."""
    if u.stride == 1:
        kept, work = x.chunk(2, dim=1)
        return torch.cat((kept, u.branch2(work)), 1)
    return torch.cat((u.branch1(x), u.branch2(x)), 1)


def run(x, start=0, skip=(), record=None):
    """The three stages from stage `start` on. `skip` holds the (stage, unit) pairs that are joined but not shuffled."""
    for k in range(start, 3):
        for i, u in enumerate(STAGES[k]):
            both = join(u, x)
            y = both if (k, i) in skip else channel_shuffle(both, 2)
            if record is not None:
                record[k].append({"in": x[0], "joined": both[0], "out": y[0]})
            x = y
    return x


def answer(x):
    return net.fc(net.conv5(x).mean((2, 3)))


def line(bn, c):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = bn.weight[c] / torch.sqrt(bn.running_var[c] + bn.eps)
    return [slope.item(), (bn.bias[c] - bn.running_mean[c] * slope).item()]


def mix(conv, bn, c, column, offset=0):
    """A 1x1 convolution at one spot: sum, slope, shift, what the small terms add, then the largest terms: channel, value, weight."""
    w = conv.weight[c, :, 0, 0]
    part = column * w
    top = part.abs().topk(K).indices
    z = part.sum().item()
    return [z, *line(bn, c), z - part[top].sum().item(), *(top + offset).tolist(), *column[top].tolist(), *w[top].tolist()], top[0].item()


def how(u, x, place):
    """How a worked channel got its strongest cell, from the last sum back to the first. `place` is its place in the joined order.
    Numbers: row, col, value | last 1x1 | nine cells, nine weights, sum, slope, shift of the 3x3 | place in the window | first 1x1.
    Also the middle channel that added most, before and after its 3x3. The first unit's other branch has no first 1x1."""
    h = u.branch2[5].out_channels
    if u.stride == 1:
        assert place >= h
        x = x[h:]
        c, branch = place - h, list(u.branch2)
    else:
        c, branch = place % h, list(u.branch1 if place < h else u.branch2)
    begin = branch[:3] if len(branch) == 8 else None
    dw, dwn, pw, pwn, _ = branch[-5:]
    before = x[None] if begin is None else begin[2](begin[1](begin[0](x[None])))
    after = dwn(dw(before))
    score = pwn(pw(after))[0, c]
    r, q = divmod(score.argmax().item(), score.shape[1])
    last, m = mix(pw, pwn, c, after[0, :, r, q])
    s = dw.stride[0]
    window = F.pad(before, (1, 1, 1, 1))[0, m, r * s : r * s + 3, q * s : q * s + 3]
    part = (window * dw.weight[m, 0]).flatten()
    at = part.abs().argmax().item() if part.abs().max() > 0 else 4
    out = [r, q, max(0.0, score[r, q].item()), *last, *window.flatten().tolist(), *dw.weight[m, 0].flatten().tolist(), part.sum().item(), *line(dwn, m), at]
    assert abs(max(0, last[0] * last[1] + last[2]) - out[2]) < 1e-3
    assert abs(part.sum().item() * out[-3] + out[-2] - after[0, m, r, q].item()) < 1e-3
    if begin:
        y, z = r * s - 1 + at // 3, q * s - 1 + at % 3
        extra, _ = mix(begin[0], begin[1], m, x[:, y, z], h if u.stride == 1 else 0)
        assert abs(max(0, extra[0] * extra[1] + extra[2]) - window.flatten()[at].item()) < 1e-3
        out += extra
    return np.array(out, np.float32), before[0, m].numpy(), after[0, m].numpy()


def load(path):
    im = Image.open(path).convert("RGB")
    s = 224 / min(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.BICUBIC)
    l, t = (im.width - 224) // 2, (im.height - 224) // 2
    px = np.asarray(im.crop((l, t, l + 224, t + 224)), np.uint8)
    return px, torch.tensor(((px / np.float32(255) - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]


def order(c):
    """Where each joined place goes, asked from torchvision's own function."""
    from_place = channel_shuffle(torch.arange(c).view(1, c, 1, 1), 2).flatten()
    to = torch.empty(c, dtype=torch.long)
    to[from_place] = torch.arange(c)
    return to.tolist()


def drawn(k, recs):
    """The places drawn after each unit of a stage. They follow the real shuffle, so every drawn path connects, and they keep the order
    and the halves of a small shuffle of N channels. Among all such choices: the one whose maps vary most over the photos."""
    c = STAGES[k][0].branch2[5].out_channels * 2
    to, small, n = order(c), order(N), len(STAGES[k])
    vary = [sum(F.normalize(r[k][i]["out"].std((1, 2)), dim=0) for r in recs.values()) for i in range(n)]
    even = [round(j * (c - 1) / (N - 1)) for j in range(N)]
    rng, best = np.random.default_rng(0), None
    for t in range(60000):
        near = 0 if t == 0 else rng.integers(-(c // 24), c // 24 + 1, N)
        rows = [(np.array(even) + near).tolist()]
        ok = True
        for _ in range(n):
            a = rows[-1]
            ok = a[0] >= 0 and a[-1] < c and all(p < q for p, q in zip(a, a[1:])) and a[HALF - 1] < c // 2 <= a[HALF]
            if not ok:
                break
            b = [0] * N
            for j, p in enumerate(a):
                b[small[j]] = to[p]
            rows.append(b)
        if not ok or any(p >= q for p, q in zip(rows[-1], rows[-1][1:])):
            continue
        score = sum(min(vary[i][p].item(), 0.35) ** 0.5 for i in range(n) for p in rows[i + 1])
        if best is None or score > best[0]:
            best = (score, rows)
    return best[1]


def reach():
    """How many places information from one channel can get to, after each normal unit of a stage. Measured by sending one channel at a
    time through torchvision's own units, with all weights positive and batch norm switched to a plain copy, so nothing can cancel out."""
    test = copy.deepcopy(net)
    for mod in test.modules():
        if isinstance(mod, torch.nn.Conv2d):
            mod.weight.copy_(torch.ones_like(mod.weight) / mod.weight[0].numel())
        elif isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.zero_(), mod.running_var.fill_(1), mod.weight.fill_(1), mod.bias.zero_()
    out = {}
    follow = [test.stage3[0], test.stage4[0], test.conv5]
    for k, stage in enumerate([test.stage2, test.stage3, test.stage4]):
        c = stage[0].branch2[5].out_channels * 2
        for name in ("with", "without"):
            x = torch.eye(c, dtype=torch.float64)[:, :, None, None].expand(c, c, 3, 3).contiguous()
            counts = [torch.ones(c)]
            for u in list(stage)[1:]:
                x = u.double()(x)
                if name == "without":
                    x = channel_shuffle(x, c // 2)  # undoes the shuffle
                x = (x.amax((2, 3), keepdim=True) > 0).double().expand(c, c, 3, 3).contiguous()
                counts.append(x[:, :, 0, 0].sum(1))
            assert (follow[k].double()(x).amax((2, 3)) > 0).all(), "whatever reads the stage next reads every channel"
            out[f"reach{k}.{name}"] = torch.stack(counts, 1).numpy().astype(np.uint16)
    return out


photo_meta, used = [], set()
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    recs = {k: [[], [], []] for k in loaded}
    starts = {k: net.conv1(x) for k, (_, x) in loaded.items()}
    feats = {k: run(first(x), record=recs[k]) for k, (_, x) in loaded.items()}

    def most_varied(maps, n=N):
        return sorted(sum(F.normalize(m.std((1, 2)), dim=0) for m in maps).topk(n).indices.tolist())

    FILTERS = most_varied([net.maxpool(s)[0] for s in starts.values()])
    LAST = most_varied([net.conv5(f)[0] for f in feats.values()])
    PLACES = [drawn(k, recs) for k in range(3)]
    print("drawn places", *PLACES, sep="\n")
    for key, (px, x) in loaded.items():
        rec, feat = recs[key], feats[key]
        last = net.conv5(feat)
        pooled = last.mean((2, 3))[0]
        logits = answer(feat)
        assert torch.allclose(logits, net(x), atol=1e-4), "the split-up run must equal the real model"
        classes = logits[0].topk(10).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px}
        for k in range(3):
            for i, u in enumerate(STAGES[k]):
                r = rec[k][i]
                arrays[f"out{k}.{i}"] = quantize(r["out"][PLACES[k][i + 1]].numpy(), bits=16)
                # Rows whose channel was worked on: all of them in a first unit, the lower half in the others.
                rows = range(N) if i == 0 else range(HALF, N)
                for j in rows:
                    h, before, after = how(u, r["in"], PLACES[k][i][j])
                    arrays[f"how{k}.{i}.{j}"] = h
                    arrays[f"mid{k}.{i}.{j}"] = quantize(before, bits=16)
                    arrays[f"deep{k}.{i}.{j}"] = quantize(after, symmetric=True, bits=16)
        arrays["last"] = quantize(last[0, LAST].numpy(), bits=16)
        rows = []
        score = net.conv5[1](net.conv5[0](feat))[0]
        for c in LAST:
            r, q = divmod(score[c].argmax().item(), 7)
            rows.append([r, q, max(0.0, score[c, r, q].item()), *mix(net.conv5[0], net.conv5[1], c, feat[0, :, r, q])[0]])
        arrays["lasthow"] = np.array(rows, np.float32)
        why = []
        for j, c in enumerate(classes):
            part = pooled * net.fc.weight[c]
            best = part.topk(8).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": net.fc.weight[c][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": net.fc.bias[c].item(), "score": logits[0, c].item()})
            arrays[f"why{j}"] = quantize(last[0, best].numpy(), bits=16)

        def without(k, skip):
            p = answer(run(rec[k][0]["in"][None], k, skip)).softmax(1)[0]
            t = p.argmax().item()
            used.add(t)
            return {"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]}

        off = {"one": [[without(k, {(k, i)}) for i in range(len(STAGES[k]))] for k in range(3)],
               "stage": [without(k, {(k, i) for i in range(len(STAGES[k]))}) for k in range(3)]}
        # One skip done a second way: the untouched torchvision model, with a hook that puts the channels back in the joined order.
        for hooked, saved in (([STAGES[1][3]], off["one"][1][3]), (STAGES[1], off["stage"][1])):
            hooks = [u.register_forward_hook(lambda m, a, y: channel_shuffle(y, y.shape[1] // 2)) for u in hooked]
            again = net(x).softmax(1)[0, classes]
            for g in hooks:
                g.remove()
            assert np.allclose(again.numpy(), saved["probs"], atol=1e-4)
        arrays["ref.conv1"] = net.conv1[0](x)[0, FILTERS][:, ::16, ::16].numpy()
        arrays["ref.pool"] = first(x)[0, FILTERS].numpy()[:, ::8, ::8]
        probs = logits.softmax(1)[0, classes].tolist()
        write_pack("shufflenet-v2", key, arrays, {"classes": classes, "probs": probs, "expSum": logits.double().exp().sum().item(), "why": why, "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
        print(key, [(names[c], round(p, 3)) for c, p in zip(classes[:3], probs)])
        print("   one  ", [[(names[o["best"][0]], round(o["probs"][0], 2)) for o in s] for s in off["one"]])
        print("   stage", [(names[o["best"][0]], round(o["best"][1], 2), round(o["probs"][0], 3)) for o in off["stage"]])
    far = reach()

sizes = []
for n in ("0_5", "1_0", "1_5", "2_0"):
    w = getattr(models, f"ShuffleNet_V2_X{n}_Weights").DEFAULT
    with torch.device("meta"):
        m = getattr(models, f"shufflenet_v2_x{n}")()
    sizes.append({"name": n.replace("_", "."), "channels": [s[0].branch2[5].out_channels * 2 for s in (m.stage2, m.stage3, m.stage4)], "last": m.conv5[0].out_channels,
                  "params": sum(p.numel() for p in m.parameters()), "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": w.meta["_ops"]})
    assert sizes[-1]["params"] == w.meta["num_params"]
print(*sizes, sep="\n")
stages = [{"units": len(s), "in": s[0].branch1[0].in_channels, "channels": s[0].branch2[5].out_channels * 2, "side": recs["cat"][k][0]["out"].shape[1],
           "params": [sum(p.numel() for n, p in u.named_parameters() if p.dim() > 1) for u in s]} for k, s in enumerate(STAGES)]
bn = net.conv1[1]
write_pack("shufflenet-v2", "model", {"conv1.weight": net.conv1[0].weight.detach().numpy(), "bn1.weight": bn.weight.detach().numpy(),
    "bn1.bias": bn.bias.detach().numpy(), "bn1.mean": bn.running_mean.numpy(), "bn1.var": bn.running_var.numpy(), **far,
    **{f"order{k}": np.array(order(s["channels"]), np.uint16) for k, s in enumerate(stages)}},
    {"photos": photo_meta, "sizes": sizes, "stages": stages, "places": PLACES, "filters": FILTERS, "last": LAST,
     "names": {i: names[i] for i in sorted(used)}, "mean": MEAN.tolist(), "std": STD.tolist(), "weights": str(W), "torch": torch.__version__})
