"""Record torchvision's pretrained Swin-T on sample photos: queries, keys and values of chosen heads and windows in all 12 blocks, the
sums behind patch embedding, shortcuts, MLP, patch merging and the answer, and real runs without the shift or the position bias."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import models
from torchvision.models import Swin_T_Weights
from torchvision.models.swin_transformer import PatchMerging, SwinTransformerBlock, _patch_merging_pad

from common import quantize, write_pack

torch.set_num_threads(4)
W = Swin_T_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "swin_t-704ceda3.pth" and file.exists(), "the weights must be on disk already"
net = models.swin_t()
net.load_state_dict(torch.load(file, weights_only=True))
net.eval()
names = W.meta["categories"]
tf = W.transforms()
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The same photos as the ResNet explainer. Credits are shown on the page.
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}
N = 10  # channels drawn per layer
K = 3  # heads kept per block
V = 8  # of the 32 numbers of a value, how many are kept
WIN, D = 7, 32
STAGES = [net.features[i] for i in (1, 3, 5, 7)]
MERGES = [net.features[i] for i in (2, 4, 6)]
BLOCKS = [(s, b) for s, st in enumerate(STAGES) for b in st]
STAGE = [s for s, _ in BLOCKS]
SIDE = [56, 28, 14, 7]
WIDTH = [96, 192, 384, 768]
assert all(isinstance(b, SwinTransformerBlock) for _, b in BLOCKS) and all(isinstance(m, PatchMerging) for m in MERGES)
assert all(b.attn.window_size == [WIN, WIN] for _, b in BLOCKS)


def shift_of(i):
    """A map that is one single window is never shifted, whatever the block was built with."""
    return 0 if SIDE[STAGE[i]] == WIN else BLOCKS[i][1].attn.shift_size[0]


def load(path):
    im = Image.open(path).convert("RGB")
    crop = TF.center_crop(TF.resize(im, tf.resize_size, interpolation=tf.interpolation, antialias=tf.antialias), tf.crop_size)
    px = np.asarray(crop, np.uint8)
    x = tf(im)
    assert torch.allclose(TF.normalize(torch.tensor(px).permute(2, 0, 1) / 255, tf.mean, tf.std), x, atol=1e-6)
    return px, x[None]


def windows(x, shift):
    """(side, side, C) to (windows, 49, C), rolled first as torchvision does."""
    s, c = x.shape[0], x.shape[-1]
    x = torch.roll(x, (-shift, -shift), (0, 1)).view(s // WIN, WIN, s // WIN, WIN, c)
    return x.permute(0, 2, 1, 3, 4).reshape(-1, WIN * WIN, c)


def unwindows(x, side, shift):
    n = side // WIN
    return torch.roll(x.view(n, n, WIN, WIN, -1).permute(0, 2, 1, 3, 4).reshape(side, side, -1), (shift, shift), (0, 1))


def mask_of(side, shift):
    """Which pairs in each window were neighbours before the roll: -100 blocks the others."""
    at = torch.arange(side)
    piece = (at >= side - WIN).long() + (at >= side - shift).long() if shift else torch.zeros(side, dtype=torch.long)
    p = (piece[:, None] * 3 + piece[None]).float()
    p = p.view(side // WIN, WIN, side // WIN, WIN).permute(0, 2, 1, 3).reshape(-1, WIN * WIN)
    return torch.where(p[:, None] == p[:, :, None], 0.0, -100.0)


def attend(b, x, side, shift):
    a = b.attn
    q, k, v = a.qkv(windows(b.norm1(x), shift)).view(-1, WIN * WIN, 3, a.num_heads, D).permute(2, 0, 3, 1, 4)
    share = (q @ k.transpose(-2, -1) / D**0.5 + a.get_relative_position_bias() + mask_of(side, shift)[:, None]).softmax(-1)
    heads = (share @ v).transpose(1, 2)  # windows, patches, heads, 32
    out = unwindows(a.proj(heads.flatten(2)), side, shift)
    return q, k, v, share, heads, out


def record(x):
    first = x = net.features[0](x)[0]
    rec, merged = [], []
    for i, (s, b) in enumerate(BLOCKS):
        q, k, v, share, heads, a = attend(b, x, SIDE[s], shift_of(i))
        mid = x + a
        pre = b.mlp[0](b.norm2(mid))
        m = b.mlp[3](F.gelu(pre))
        y = mid + m
        assert torch.allclose(y, b(x[None])[0], atol=2e-4), "the split-up block must equal the real one"
        rec.append({"in": x, "q": q, "k": k, "v": v, "share": share, "heads": heads, "attn": a, "pre": pre, "mlp": m, "out": y})
        x = y
        if i + 1 < len(BLOCKS) and BLOCKS[i + 1][0] != s:
            four = _patch_merging_pad(x)
            x = MERGES[s](x[None])[0]
            merged.append({"four": MERGES[s].norm(four), "out": x})
    return first, rec, merged, net.norm(x)


def spread(maps):
    """How much each channel varies over a map, made comparable between photos."""
    return sum(F.normalize(m.flatten(0, 1).std(0), dim=0) for m in maps)


def top(part, k=N):
    i = part.abs().topk(k).indices
    return i, (part.sum() - part[i].sum()).item()


def short(v):
    """Seven digits are all a float32 has."""
    if isinstance(v, float):
        return float(f"{v:.7g}")
    return [short(a) for a in v] if isinstance(v, (list, tuple)) else {k: short(a) for k, a in v.items()} if isinstance(v, dict) else v


def maps(arrays, name, chw, bits=16):
    """Every map keeps a range of its own: one strong channel must not cost the others their precision."""
    chw = chw.numpy()
    scale = np.abs(chw).max((1, 2))
    arrays[name] = quantize(np.concatenate([(chw / scale[:, None, None]).ravel(), [-1, 1]]), bits=bits)
    arrays[name] = (arrays[name][0][:-2].reshape(chw.shape), -1, 1)
    arrays[f"{name}.scale"] = scale


def changed(x, only, shift, bias):
    """One run of the untouched torchvision model with block `only` changed, or with all blocks changed. Then everything is put back."""
    kept = []
    for i, (_, b) in enumerate(BLOCKS):
        if only in (i, None):
            a = b.attn
            kept.append((a, a.shift_size, a.relative_position_bias_table.data))
            if shift:
                a.shift_size = [0, 0]
            if bias:
                a.relative_position_bias_table.data = torch.zeros_like(a.relative_position_bias_table)
    p = net(x).softmax(1)[0]
    for a, size, table in kept:
        a.shift_size, a.relative_position_bias_table.data = size, table
    return p


XY = torch.stack(torch.meshgrid(torch.arange(WIN), torch.arange(WIN), indexing="ij"), -1).view(-1, 2).float()
DIST = torch.cdist(XY, XY)
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    taken = {k: record(x) for k, (_, x) in loaded.items()}
    # A shortcut keeps each channel in its place, so one stage shows the same ten channels in all its blocks.
    CH = [sorted(spread([t[1][i]["out"] for t in taken.values() for i in range(12) if STAGE[i] == s]).topk(N).indices.tolist()) for s in range(4)]

    # Three heads per block: the one that looks nearest, the one that looks furthest, and the one with the most uneven shares.
    HEADS, FACTS = [], []
    for i, (s, b) in enumerate(BLOCKS):
        n = b.attn.num_heads
        far = sum((t[1][i]["share"] * DIST).sum(-1).mean((0, 2)) for t in taken.values()) / len(taken)
        peak = sum(t[1][i]["share"].max(-1).values.mean((0, 2)) for t in taken.values()) / len(taken)
        near, wide = far.argmin().item(), far.argmax().item()
        sharp = next(h for h in peak.argsort(descending=True).tolist() if h not in (near, wide))
        HEADS.append([near, wide, sharp])
        FACTS.append([[round(far[h].item(), 3), round(peak[h].item(), 4)] for h in HEADS[-1]])
        print("block", i + 1, "heads", n, "kept", HEADS[-1], FACTS[-1], "all distances", far.numpy().round(1))

    def area(px, stage):
        """The two by two windows with the most detail. Their shifted versions must not wrap around the edge."""
        s = SIDE[stage]
        n = s // WIN
        if n <= 2:
            return 0, 0
        g = torch.tensor(px).float().mean(-1)
        g = F.avg_pool2d(g[None, None], 224 // s)[0, 0]
        detail = F.avg_pool2d(((g[1:, :-1] - g[:-1, :-1]).abs() + (g[:-1, 1:] - g[:-1, :-1]).abs())[None, None], WIN * 2, WIN, padding=0, ceil_mode=True)[0, 0]
        best = detail[: n - 2, : n - 2]
        return tuple(int(v) for v in np.unravel_index(int(best.argmax()), best.shape))

    model_arrays = {"embed": net.features[0][0].weight.numpy(), "embed.bias": net.features[0][0].bias.numpy(),
                    "embed.norm": net.features[0][2].weight.numpy(), "embed.norm.bias": net.features[0][2].bias.numpy()}
    blocks = []
    for i, (s, b) in enumerate(BLOCKS):
        model_arrays[f"b{i}.bias"] = b.attn.relative_position_bias_table[:, HEADS[i]].T.numpy()  # 3 x 169
        blocks.append({"stage": s, "side": SIDE[s], "channels": b.norm1.normalized_shape[0], "wide": b.mlp[0].out_features, "heads": b.attn.num_heads,
                       "kept": HEADS[i], "facts": FACTS[i], "shift": shift_of(i), "built": b.attn.shift_size[0]})

    photo_meta, used = [], set()
    VARIANTS = {"shift": (True, False), "bias": (False, True), "both": (True, True)}
    keeps = {k: [0, 0] for k in VARIANTS}
    for key, (px, x) in loaded.items():
        first, rec, merged, final = taken[key]
        pooled = final.mean((0, 1))
        logits = net.head(pooled)
        assert torch.allclose(logits, net(x)[0], atol=1e-3), "the split-up run must equal the real model"
        probs = logits.softmax(0)
        classes = logits.topk(N).indices.tolist()
        used.update(classes)
        arrays, spots = {"pixels": px}, []
        areas = [area(px, s) for s in range(4)]
        arrays["ref.first"] = first[::8, ::8][:, :, CH[0]].numpy()
        for i, r in enumerate(rec):
            s, side, shift, c = STAGE[i], SIDE[STAGE[i]], shift_of(i), CH[STAGE[i]]
            n = side // WIN
            r0, c0 = areas[s]
            keep = [(r0 + a) * n + c0 + b for a in range(min(2, n)) for b in range(min(2, n))]
            pick = lambda t: t[keep][:, HEADS[i]].numpy()  # windows, heads, 49, 32
            arrays[f"b{i}.q"] = quantize(pick(r["q"]), symmetric=True, bits=16)
            arrays[f"b{i}.k"] = quantize(pick(r["k"]), symmetric=True, bits=16)
            arrays[f"b{i}.v"] = quantize(pick(r["v"])[..., :V], symmetric=True, bits=16)
            # Every head and window at one patch, for the check of the page's sums.
            arrays[f"ref.b{i}.share"] = quantize(r["share"][keep][:, HEADS[i]][:, :, 17].numpy(), bits=16)
            arrays[f"ref.b{i}.head"] = r["heads"][keep][:, 17, HEADS[i], :V].numpy()
            # Maps of the ten drawn channels. Large maps are only pictures here, and their exact sums are kept for the recorded windows.
            big = side > 14
            chw = lambda t: t[..., c].permute(2, 0, 1)
            maps(arrays, f"b{i}.out", chw(r["out"]), bits=8 if big else 16)
            for part in ("in", "attn", "mlp"):
                m = chw(r[part])
                if big:
                    m = m[:, r0 * WIN + shift : r0 * WIN + shift + 14, c0 * WIN + shift : c0 * WIN + shift + 14]
                elif part == "in" and i and STAGE[i - 1] == s:
                    continue  # the same as the result of the block before
                maps(arrays, f"b{i}.{part}", m)
            if big:
                arrays[f"ref.b{i}.out"] = chw(r["out"])[:, r0 * WIN + shift : r0 * WIN + shift + 14, c0 * WIN + shift : c0 * WIN + shift + 14][:, ::3, ::3].numpy()
            else:
                arrays[f"ref.b{i}.out"] = chw(r["out"])[:, ::3, ::3].numpy()
            # One spot per drawn channel, where the MLP changes it most: the ten hidden numbers that matter most there.
            fc = BLOCKS[i][1].mlp[3]
            proj = BLOCKS[i][1].attn.proj
            info = []
            for ch in c:
                at = r["mlp"][..., ch].abs().argmax().item()
                pre = r["pre"][at // side, at % side]
                part = F.gelu(pre) * fc.weight[ch]
                j, rest = top(part)
                hat = r["attn"][..., ch].abs().argmax().item()
                roll = torch.roll(torch.arange(side * side).view(side, side), (-shift, -shift), (0, 1)).view(n, WIN, n, WIN).permute(0, 2, 1, 3).reshape(-1, WIN * WIN)
                w, p = (int(v[0]) for v in torch.where(roll == hat))
                each = (r["heads"][w, p].flatten() * proj.weight[ch]).view(-1, D).sum(1)
                info.append({"at": at, "hidden": j.tolist(), "pre": pre[j].tolist(), "weight": fc.weight[ch][j].tolist(), "rest": rest, "bias": fc.bias[ch].item(),
                             "sum": r["mlp"][..., ch].flatten()[at].item(), "headsAt": hat, "each": each.tolist(), "projBias": proj.bias[ch].item(), "attn": r["attn"][..., ch].flatten()[hat].item()})
            spots.append(info)
        merges = []
        for s, m in enumerate(merged):
            c, red = CH[s + 1], MERGES[s].reduction.weight
            side = m["out"].shape[0]
            maps(arrays, f"m{s}.out", m["out"][..., c].permute(2, 0, 1))
            info = []
            for j, ch in enumerate(c):
                at = m["out"][..., ch].abs().argmax().item()
                part = m["four"][at // side, at % side] * red[ch]
                t, rest = top(part)
                # torchvision puts the four neighbours in this order: top left, bottom left, top right, bottom right.
                info.append({"at": at, "from": (t // WIDTH[s]).tolist(), "channel": (t % WIDTH[s]).tolist(),
                             "value": m["four"][at // side, at % side][t].tolist(), "weight": red[ch][t].tolist(), "rest": rest, "sum": m["out"][..., ch].flatten()[at].item()})
            merges.append(info)
        why = []
        for j, k in enumerate(classes):
            part = pooled * net.head.weight[k]
            best = part.topk(N).indices
            why.append({"channels": best.tolist(), "average": pooled[best].tolist(), "weight": net.head.weight[k][best].tolist(),
                        "rest": (part.sum() - part[best].sum()).item(), "bias": net.head.bias[k].item(), "score": logits[k].item()})
            maps(arrays, f"why{j}", final[..., best].permute(2, 0, 1))
        maps(arrays, "last", final[..., CH[3]].permute(2, 0, 1))
        arrays["ref.averages"] = pooled[CH[3]].numpy()
        off = {}
        for mode, what in VARIANTS.items():
            off[mode] = []
            for only in [*range(12), None]:
                p = changed(x, only, *what)
                t = p.argmax().item()
                used.add(t)
                keeps[mode][len(off[mode]) == 12] += t == classes[0]
                off[mode].append({"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]})
        assert torch.allclose(net(x).softmax(1)[0], probs, atol=1e-5), "the model must be back to normal"
        write_pack("swin", key, arrays, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(),
                   "areas": areas, "spots": short(spots), "merges": short(merges), "why": short(why), "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key], "off": {k: v[12]["best"] for k, v in off.items()}})
        print(key, areas, [(names[c], round(probs[c].item(), 3)) for c in classes[:3]])
        for mode in off:
            print("  ", mode, [round(o["probs"][0], 2) for o in off[mode]], names[off[mode][12]["best"][0]])

sizes = []
for n in ("swin_t", "swin_s", "swin_b", "swin_v2_t", "swin_v2_s", "swin_v2_b"):
    w = models.get_model_weights(n).IMAGENET1K_V1  # facts only, nothing is loaded
    with torch.device("meta"):
        m = getattr(models, n)()
    assert sum(p.numel() for p in m.parameters()) == w.meta["num_params"]
    st = [m.features[i] for i in (1, 3, 5, 7)]
    sizes.append({"name": n, "blocks": [len(b) for b in st], "channels": [b[0].norm1.normalized_shape[0] for b in st], "heads": [b[0].attn.num_heads for b in st],
                  "window": st[0][0].attn.window_size[0], "picture": w.transforms().crop_size[0], "params": w.meta["num_params"],
                  "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": w.meta["_ops"]})
    print(sizes[-1])
write_pack("swin", "model", model_arrays, {"photos": photo_meta, "blocks": blocks, "sizes": sizes, "names": {i: names[i] for i in sorted(used)}, "channels": CH,
           "kept": keeps, "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})
