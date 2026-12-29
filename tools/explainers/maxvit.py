"""Record torchvision's pretrained MaxViT-T on sample photos: in each of the 11 blocks the convolution with its channel dials, attention
inside a 7 x 7 block and attention across a wide 7 x 7 grid, and real runs with the block step or the grid step left out."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import models
from torchvision.models import MaxVit_T_Weights
from torchvision.models.maxvit import MaxVitLayer

from common import quantize, write_pack

torch.set_num_threads(4)
W = MaxVit_T_Weights.IMAGENET1K_V1
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "maxvit_t-bc5ab103.pth" and file.exists(), "the weights must be on disk already"
net = models.maxvit_t()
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
N, K, V, D = 10, 2, 8, 32  # drawn channels, heads kept per step, kept numbers of a value, numbers per head
SIDE = [56, 28, 14, 7]
STEPS = {"w": "window_attention", "g": "grid_attention"}
LAYERS = [(s, l) for s, b in enumerate(net.blocks) for l in b.layers]
STAGE = [s for s, _ in LAYERS]
assert all(isinstance(l, MaxVitLayer) for _, l in LAYERS)


def part(l, name):
    return getattr(l.layers, name)


def line(bn, c=slice(None)):
    """Batch norm in use is a line per channel: slope * x + shift."""
    slope = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return slope[c], (bn.bias - bn.running_mean * slope)[c]


def load(path):
    im = Image.open(path).convert("RGB")
    crop = TF.center_crop(TF.resize(im, tf.resize_size, interpolation=tf.interpolation, antialias=tf.antialias), tf.crop_size)
    px = np.asarray(crop, np.uint8)
    x = tf(im)
    assert torch.allclose(TF.normalize(torch.tensor(px).permute(2, 0, 1) / 255, tf.mean, tf.std), x, atol=1e-6)
    return px, x[None]


def convolve(m, x):
    """MBConv taken apart."""
    s = m.layers
    read = s.conv_a(s.pre_norm(x))
    raw = s.conv_b[0](read)
    dw = s.conv_b[2](s.conv_b[1](raw))
    se = s.squeeze_excitation
    avg = dw.mean((2, 3), keepdim=True)
    hidden = se.fc1(avg)
    dial = torch.sigmoid(se.fc2(F.silu(hidden)))
    turned = dw * dial
    change = s.conv_c(turned)
    short = m.proj(x)
    return {"read": read[0], "raw": raw[0], "dw": dw[0], "avg": avg[0, :, 0, 0], "hidden": hidden[0, :, 0, 0], "dial": dial[0, :, 0, 0],
            "turned": turned[0], "short": short[0], "conv": (short + change)[0]}


def attend(p, x):
    """One attention step taken apart. x is (1, C, side, side)."""
    side = x.shape[-1]
    n = side // p.p
    back = lambda t: p.departition_op(p.departition_swap(t), p.p, n, n)[0]
    g = p.partition_swap(p.partition_op(x, p.p))  # (1, groups, 49, C)
    norm, a = p.attn_layer[0], p.attn_layer[1]
    q, k, v = a.to_qkv(norm(g))[0].view(-1, 49, 3, a.n_heads, D).permute(2, 0, 3, 1, 4)
    share = (q @ k.transpose(-2, -1) * a.scale_factor + a.get_relative_positional_bias()[0]).softmax(-1)
    heads = (share @ v).transpose(1, 2)
    change = a.merge(heads.flatten(2))[None]
    mid = g + change
    pre = p.mlp_layer[1](p.mlp_layer[0](mid))
    mlp = p.mlp_layer[3](F.gelu(pre))
    return {"q": q, "k": k, "v": v, "share": share, "heads": heads, "attn": back(change), "mlp": back(mlp), "pre": back(pre), "out": back(mid + mlp)}


def record(x):
    first = net.stem[0](x)
    x = net.stem(x)
    rec = []
    for _, l in LAYERS:
        r = convolve(l.layers.MBconv, x)
        for t, name in STEPS.items():
            r[t] = attend(part(l, name), (r["conv"] if t == "w" else r["w"]["out"])[None])
        y = l(x)
        assert torch.allclose(y[0], r["g"]["out"], atol=1e-3, rtol=1e-4), "the split-up block must equal the real one"
        rec.append(r)
        x = y
    return first[0], rec


def skipped(x, only, steps):
    """One run of the untouched torchvision model where the named steps of block `only` (or of all blocks) hand their input on unchanged."""
    hooks = [part(l, STEPS[t]).register_forward_hook(lambda m, a, o: a[0]) for i, (_, l) in enumerate(LAYERS) if only in (i, None) for t in steps]
    p = net(x).softmax(1)[0]
    for h in hooks:
        h.remove()
    return p


def spread(maps):
    """How much each map varies, made comparable between photos."""
    return sum(F.normalize(m.flatten(1).std(1), dim=0) for m in maps)


def picture(arrays, name, chw, bits, side=None):
    """Every map keeps a range of its own: one strong channel must not cost the others their precision."""
    if side and chw.shape[-1] > side:
        chw = F.avg_pool2d(chw[None], chw.shape[-1] // side)[0]
    chw = chw.numpy()
    scale = np.abs(chw).max((1, 2)) + 1e-12
    a = quantize(np.concatenate([(chw / scale[:, None, None]).ravel(), [-1, 1]]), bits=bits)[0]
    arrays[name], arrays[f"{name}.scale"] = (a[:-2].reshape(chw.shape), -1, 1), scale


def short(v):
    """Seven digits are all a float32 has."""
    if isinstance(v, float):
        return float(f"{v:.7g}")
    return [short(a) for a in v] if isinstance(v, (list, tuple)) else {k: short(a) for k, a in v.items()} if isinstance(v, dict) else v


def spots_of(px):
    """In each quarter of the photo, the place with the most detail. On the 56 x 56 map, most detail first."""
    g = torch.tensor(px).float().mean(-1)
    d = F.avg_pool2d(((g[1:, :-1] - g[:-1, :-1]).abs() + (g[:-1, 1:] - g[:-1, :-1]).abs())[None, None], 12, 4, padding=4)[0, 0][:56, :56]
    out = []
    for a in (0, 1):
        for b in (0, 1):
            q = d[a * 28 + 4 : a * 28 + 24, b * 28 + 4 : b * 28 + 24]
            r, c = np.unravel_index(int(q.argmax()), q.shape)
            out.append((float(q.max()), int(r) + a * 28 + 4, int(c) + b * 28 + 4))
    return [[r, c] for _, r, c in sorted(out, reverse=True)]


def group(t, side, r, c):
    """The group of 49 patches a patch belongs to, and its place in it."""
    if t == "w":
        return (r // 7) * (side // 7) + c // 7, (r % 7) * 7 + c % 7
    p = side // 7
    return (r % p) * p + c % p, (r // p) * 7 + c // p


XY = torch.stack(torch.meshgrid(torch.arange(7), torch.arange(7), indexing="ij"), -1).view(-1, 2).float()
DIST = torch.cdist(XY, XY)
with torch.no_grad():
    loaded = {k: load(p) for k, p in PHOTOS.items()}
    taken = {k: record(x) for k, (_, x) in loaded.items()}
    # A shortcut keeps each channel in its place, so one stage shows the same ten channels in all its blocks.
    CH = [sorted(spread([t[1][i]["g"]["out"] for t in taken.values() for i in range(11) if STAGE[i] == s]).topk(N).indices.tolist()) for s in range(4)]
    FIRST = sorted(spread([t[0] for t in taken.values()]).topk(N).indices.tolist())
    model_arrays, layers, INNER, HEADS = {}, [], [], []
    c0 = net.stem[0]
    model_arrays["first"] = c0[0].weight[FIRST].numpy()
    model_arrays["first.slope"], model_arrays["first.shift"] = (a.numpy() for a in line(c0[1], FIRST))
    for i, (s, l) in enumerate(LAYERS):
        m = l.layers.MBconv
        # Inside the convolution: of the busier half of the channels, the ten whose dials differ most between the photos.
        busy = spread([t[1][i]["dw"] for t in taken.values()])
        dial = torch.stack([t[1][i]["dial"] for t in taken.values()])
        inner = sorted(torch.where(busy >= busy.median(), dial.max(0).values - dial.min(0).values, -1.0).topk(N).indices.tolist())
        INNER.append(inner)
        se = m.layers.squeeze_excitation
        model_arrays[f"l{i}.fc2"], model_arrays[f"l{i}.fc2.bias"] = se.fc2.weight[inner][:, :, 0, 0].numpy(), se.fc2.bias[inner].numpy()
        kept, facts = {}, {}
        for t, name in STEPS.items():
            a = part(l, name).attn_layer[1]
            far = sum((q[1][i][t]["share"] * DIST).sum(-1).mean((0, 2)) for q in taken.values()) / len(taken)
            kept[t] = [far.argmin().item(), far.argmax().item()]
            facts[t] = [round(far[h].item(), 3) for h in kept[t]]
            model_arrays[f"l{i}.{t}.bias"] = a.relative_position_bias_table[:, kept[t]].T.numpy()  # 2 x 169
            assert abs(a.scale_factor - (a.n_heads * D) ** -0.5) < 1e-9
        HEADS.append(kept)
        r = taken["cat"][1][i]
        layers.append({"stage": s, "side": SIDE[s], "in": m.layers.pre_norm.num_features, "wide": r["dw"].shape[0], "out": r["conv"].shape[0], "squeeze": se.fc1.out_channels,
                       "stride": m.layers.conv_b[0].stride[0], "heads": part(l, "window_attention").n_heads, "hidden": part(l, "window_attention").mlp_layer[1].out_features, "kept": kept, "facts": facts})
        print("block", i + 1, layers[-1])

    photo_meta, used = [], set()
    MODES = {"block": "w", "grid": "g", "both": "wg"}
    keeps = {k: [0, 0] for k in MODES}
    for key, (px, x) in loaded.items():
        first, rec = taken[key]
        last = rec[-1]["g"]["out"]
        pooled = last.mean((1, 2))
        head = net.classifier
        feat = head[4](head[3](head[2](pooled)))
        logits = head[5](feat)
        assert torch.allclose(logits, net(x)[0], atol=1e-3), "the split-up run must equal the real model"
        probs = logits.softmax(0)
        classes = logits.topk(N).indices.tolist()
        used.update(classes)
        spots = spots_of(px)
        arrays = {"pixels": px, "ref.first": first[FIRST][:, ::16, ::16].numpy()}
        for i, r in enumerate(rec):
            s, l = LAYERS[i]
            side, c, inner, m = SIDE[s], CH[s], INNER[i], l.layers.MBconv.layers
            whole = side <= 14
            # Pictures.
            picture(arrays, f"l{i}.conv", r["conv"][c], 16 if whole else 8, None if whole else 28)
            picture(arrays, f"l{i}.mid", r["w"]["out"][c], 16 if whole else 8, None if whole else 28)
            picture(arrays, f"l{i}.out", r["g"]["out"][c], 16 if whole else 8)
            picture(arrays, f"l{i}.dw", r["dw"][inner], 8, 14)
            here = [[p * side // 56 for p in at] for at in spots]
            if whole:
                for t in STEPS:
                    picture(arrays, f"l{i}.{t}.attn", r[t]["attn"][c], 16)
                    picture(arrays, f"l{i}.{t}.mlp", r[t]["mlp"][c], 16)
            else:
                parts = [r["conv"], r["w"]["attn"], r["w"]["mlp"], r["w"]["out"], r["g"]["attn"], r["g"]["mlp"], r["g"]["out"]]
                arrays[f"l{i}.at"] = torch.stack([torch.stack([p[c, a, b] for p in parts]) for a, b in here]).numpy()  # patch, part, channel
            # Queries, keys and values: of every group in the small maps, of the four chosen patches in the large ones.
            for t in STEPS:
                e, h = r[t], HEADS[i][t]
                where = [group(t, side, a, b) for a, b in here]
                gs = slice(None) if whole else [w for w, _ in where]
                q = e["q"][gs][:, h]
                if not whole:
                    q = torch.stack([q[j, :, cell] for j, (_, cell) in enumerate(where)])
                arrays[f"l{i}.{t}.q"] = quantize(q.numpy(), symmetric=True, bits=16)
                arrays[f"l{i}.{t}.k"] = quantize(e["k"][gs][:, h].numpy(), symmetric=True, bits=16)
                arrays[f"l{i}.{t}.v"] = quantize(e["v"][gs][:, h][..., :V].numpy(), symmetric=True, bits=16)
                arrays[f"ref.l{i}.{t}.share"] = quantize(torch.stack([e["share"][w, h, cell] for w, cell in where]).numpy(), bits=16)
                arrays[f"ref.l{i}.{t}.head"] = torch.stack([e["heads"][w, cell][h, :V] for w, cell in where]).numpy()
                # One place per drawn channel, where the MLP changes it most: place, sum, rest, bias, then number, input and weight of ten.
                fc = part(l, STEPS[t]).mlp_layer[3]
                rows = []
                for ch in c:
                    at = r[t]["mlp"][ch].abs().argmax().item()
                    pre = e["pre"][:, at // side, at % side]
                    add = F.gelu(pre) * fc.weight[ch]
                    j = add.abs().topk(N).indices
                    rows.append([at, e["mlp"][ch].flatten()[at].item(), (add.sum() - add[j].sum()).item(), fc.bias[ch].item(), *j.tolist(), *pre[j].tolist(), *fc.weight[ch][j].tolist()])
                arrays[f"l{i}.{t}.hidden"] = np.array(rows, np.float32)
            # The 3 x 3 filter of each drawn inner channel, at the place where it answers most.
            slope, shift = line(m.conv_b[1], inner)
            stride, rows = m.conv_b[0].stride[0], []
            padded = F.pad(r["read"][inner], (1, 1, 1, 1))
            for j, ch in enumerate(inner):
                at = r["dw"][ch].abs().argmax().item()
                a, b = at // side * stride, at % side * stride
                rows.append([at, r["dw"][ch].flatten()[at].item(), slope[j].item(), shift[j].item(), *padded[j, a : a + 3, b : b + 3].flatten().tolist(), *m.conv_b[0].weight[ch, 0].flatten().tolist()])
            arrays[f"l{i}.filter"] = np.array(rows, np.float32)
            arrays[f"l{i}.squeezed"] = r["hidden"].numpy()
            arrays[f"l{i}.average"] = r["avg"][inner].numpy()
            # Narrow and add the shortcut, at one place per drawn channel.
            cc, rows = m.conv_c, []
            for ch in c:
                change = r["conv"][ch] - r["short"][ch]
                at = change.abs().argmax().item()
                add = r["turned"][:, at // side, at % side] * cc.weight[ch, :, 0, 0]
                j = add.abs().topk(N).indices
                rows.append([at, r["conv"][ch].flatten()[at].item(), (add.sum() - add[j].sum()).item(), cc.bias[ch].item(), r["short"][ch].flatten()[at].item(),
                             *j.tolist(), *r["turned"][j, at // side, at % side].tolist(), *cc.weight[ch, j, 0, 0].tolist()])
            arrays[f"l{i}.narrow"] = np.array(rows, np.float32)
        arrays["averages"] = pooled[CH[3]].numpy()
        why = []
        w = head[5].weight
        for k in classes:
            add = feat * w[k]
            best = add.topk(N).indices
            why.append({"hidden": best.tolist(), "value": feat[best].tolist(), "weight": w[k][best].tolist(), "rest": (add.sum() - add[best].sum()).item(), "score": logits[k].item()})
        off = {}
        for mode, steps in MODES.items():
            off[mode] = []
            for only in [*range(11), None]:
                p = skipped(x, only, steps)
                t = p.argmax().item()
                used.add(t)
                keeps[mode][len(off[mode]) == 11] += t == classes[0]
                off[mode].append({"probs": [round(v, 6) for v in p[classes].tolist()], "best": [t, round(p[t].item(), 6)]})
        assert torch.allclose(net(x).softmax(1)[0], probs, atol=1e-5), "the model must be back to normal"
        write_pack("maxvit", key, arrays, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(), "spots": spots, "why": short(why), "off": off})
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key], "off": {k: v[11]["best"] for k, v in off.items()},
                           "dials": [[round(v, 5) for v in r["dial"][INNER[i]].tolist()] for i, r in enumerate(rec)]})
        print(key, spots, [(names[c], round(probs[c].item(), 3)) for c in classes[:3]])
        for mode in off:
            print("  ", mode, [round(o["probs"][0], 2) for o in off[mode]], names[off[mode][11]["best"][0]])

facts = {"params": W.meta["num_params"], "top1": W.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": W.meta["_ops"], "picture": tf.crop_size[0],
         "blocks": [len(b.layers) for b in net.blocks], "channels": [b.layers[0].layers.MBconv.layers.conv_c.out_channels for b in net.blocks], "stem": net.stem[0].out_channels}
assert sum(p.numel() for p in net.parameters()) == facts["params"]
# Other models on this site, for the table. Facts only, nothing is loaded.
others = []
for n in ("resnet50", "efficientnet_b4", "swin_t", "vit_b_16"):
    w = models.get_model_weights(n).IMAGENET1K_V1
    others.append({"name": n, "params": w.meta["num_params"], "top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"], "ops": w.meta["_ops"], "picture": w.transforms().crop_size[0]})
print(facts, others)
write_pack("maxvit", "model", model_arrays, {"photos": photo_meta, "layers": layers, "facts": facts, "others": others, "names": {i: names[i] for i in sorted(used)}, "channels": CH,
           "inner": INNER, "first": FIRST, "kept": keeps, "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})
