"""Record torchvision's small RAFT on pairs of frames made from known photos, so the true motion of every pixel is known:
both feature maps in full (the browser multiplies them), the guess after every step, the gates, and runs with ever larger motion."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import map_coordinates
from torchvision.models.optical_flow import Raft_Large_Weights, Raft_Small_Weights, raft_large, raft_small
from torchvision.models.optical_flow._utils import make_coords_grid, upsample_flow

from common import quantize, write_pack

torch.set_num_threads(4)
W = Raft_Small_Weights.C_T_V2
file = Path.home() / ".cache/torch/hub/checkpoints" / W.url.rsplit("/", 1)[1]
assert file.name == "raft_small_C_T_V2-01064c6d.pth" and file.exists(), "the weights must be on disk already"
net = raft_small(weights=W).eval()
prepare = W.transforms()
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, changed", "temple": "danielbuechele on Flickr, CC BY 2.0, changed"}
FW, FH = 288, 192  # frame size; a multiple of 8
w, h = FW // 8, FH // 8
STEPS, USUAL = 24, 12
MAPS = 4  # drawn per layer and frame
SIZES = [8, 16, 32, 48, 64, 96, 128, 160]


def source(path, scale):
    """The whole photo, `scale` times as large as is needed to fill a frame."""
    im = Image.open(path).convert("RGB")
    s = max(FW / im.width, FH / im.height) * scale
    return np.asarray(im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.BICUBIC), np.float32)


def sample(src, x, y):
    assert x.min() >= 0 and y.min() >= 0 and x.max() <= src.shape[1] - 1 and y.max() <= src.shape[0] - 1, "outside the photo"
    out = np.stack([map_coordinates(src[..., c], [y, x], order=1) for c in range(3)], -1)
    return out.round().clip(0, 255).astype(np.uint8)


gx, gy = np.meshgrid(np.arange(FW, dtype=np.float64), np.arange(FH, dtype=np.float64))


def moved(cx, cy, turn=0.0, zoom=1.0, dx=0.0, dy=0.0):
    """The motion as a matrix: turn (degrees, clockwise on screen) and zoom around (cx, cy), then move."""
    a = np.deg2rad(turn)
    m = zoom * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    t = np.array([cx + dx, cy + dy]) - m @ np.array([cx, cy])
    return np.column_stack([m, t])


def put(m, x, y):
    return m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]


def back(m):
    r = np.linalg.inv(m[:, :2])
    return np.column_stack([r, -r @ m[:, 2]])


def make_pair(src, left, top, motion, disc=None, inner=None):
    """Frame 1 is a crop. Frame 2 is the same photo after `motion`; inside `disc` (x, y, radius) after `inner` instead."""
    one = sample(src, gx + left, gy + top)
    bx, by = put(back(motion), gx, gy)
    tx, ty = put(motion, gx, gy)
    hidden = np.zeros((FH, FW), bool)
    if disc:
        ix, iy = put(back(inner), gx, gy)
        at = lambda x, y: (x - disc[0]) ** 2 + (y - disc[1]) ** 2 <= disc[2] ** 2
        inside = at(ix, iy)
        bx, by = np.where(inside, ix, bx), np.where(inside, iy, by)
        start = at(gx, gy)
        jx, jy = put(inner, gx, gy)
        # Table that ends up under the disc cannot be seen in frame 2.
        rx, ry = put(back(inner), tx, ty)
        hidden = ~start & at(rx, ry)
        tx, ty = np.where(start, jx, tx), np.where(start, jy, ty)
    two = sample(src, bx + left, by + top)
    true = np.stack([tx - gx, ty - gy]).astype(np.float32)
    seen = (tx >= 0) & (ty >= 0) & (tx <= FW - 1) & (ty <= FH - 1) & ~hidden
    return one, two, true, seen


def ready(one, two):
    a, b = prepare(*(torch.tensor(f.transpose(2, 0, 1).copy()) for f in (one, two)))
    return a[None], b[None]


def run(one, two, steps, record=None):
    """RAFT step by step. Every step of the result must equal torchvision's own run."""
    a, b = ready(one, two)
    f1, f2 = net.feature_encoder(torch.cat([a, b])).chunk(2)
    net.corr_block.build_pyramid(f1, f2)
    raw = net.context_encoder(a)
    mem, context = torch.tanh(raw[:, :96]), F.relu(raw[:, 96:])
    zero = make_coords_grid(1, h, w)
    at = zero.clone()
    flows, looks, gates = [], [], []
    gru = net.update_block.recurrent_block.convgru1
    for _ in range(steps):
        look = net.corr_block.index_pyramid(at)
        x = torch.cat([context, net.update_block.motion_encoder(at - zero, look)], 1)
        hx = torch.cat([mem, x], 1)
        z, r = torch.sigmoid(gru.convz(hx)), torch.sigmoid(gru.convr(hx))
        q = torch.tanh(gru.convq(torch.cat([r * mem, x], 1)))
        mem = (1 - z) * mem + z * q
        at = at + net.update_block.flow_head(mem)
        flows.append(at - zero)
        looks.append(look[0])
        gates.append((z[0], r[0], q[0], mem[0]))
    if record is not None:
        record.update(f1=f1[0], f2=f2[0], raw=raw[0], pyramid=net.corr_block.corr_pyramid, looks=looks, gates=gates)
    return flows


def errors(flows, true, seen):
    """Average distance to the truth in pixels, for pixels that can be seen in frame 2 and for all."""
    out = []
    for f in [torch.zeros(1, 2, h, w), *flows]:
        d = np.linalg.norm(upsample_flow(f)[0].numpy() - true, axis=0)
        out.append([float(d[seen].mean()), float(d.mean())])
    return out


enc = net.feature_encoder
assert (net.corr_block.radius, net.corr_block.num_levels, net.mask_predictor) == (3, 4, None)


def encoder(x):
    """The drawn stages: first layer, then the second block of each stage as input + change."""
    first = enc.convnormrelu(x)
    stages, y = [], first
    for layer in (enc.layer1, enc.layer2, enc.layer3):
        mid = layer[0](y)
        b = layer[1]
        change = b.convnormrelu3(b.convnormrelu2(b.convnormrelu1(mid)))
        y = F.relu(mid + change)
        stages.append((mid, change, y))
    return first, stages, enc.conv(y)


with torch.no_grad():
    MOTIONS = {}
    srcs = {k: source(p, 1.3) for k, p in PHOTOS.items()}
    c = (FW / 2, FH / 2)
    middle = lambda k: ((srcs[k].shape[1] - FW) / 2, (srcs[k].shape[0] - FH) / 2)
    specs = {
        "coffee": dict(motion=moved(*c, dx=-9, dy=0), disc=(141, 100, 75), inner=moved(141, 100, turn=14)),
        "cat": dict(motion=moved(*c, dx=22, dy=9)),
        "flower": dict(motion=moved(*c, turn=10)),
        "rocket": dict(motion=moved(150, 110, zoom=1.16)),
        "temple": dict(motion=moved(*c, turn=-5, zoom=0.92, dx=-10, dy=4)),
    }
    pairs = {k: make_pair(srcs[k], *middle(k), **s) for k, s in specs.items()}
    recs, all_flows = {}, {}
    for k, (one, two, true, seen) in pairs.items():
        recs[k] = {}
        all_flows[k] = run(one, two, STEPS, recs[k])
        real = net(*ready(one, two), num_flow_updates=STEPS)
        assert max((upsample_flow(f) - r).abs().max().item() for f, r in zip(all_flows[k], real)) < 1e-3, "the split-up run must equal the real model"
    varied = lambda maps, n: sorted(sum(F.normalize(m.std((1, 2)), dim=0) for m in maps).topk(n).indices.tolist())
    encs = {k: encoder(torch.cat(ready(p[0], p[1]))) for k, p in pairs.items()}
    fw = enc.convnormrelu[0].weight
    FIRST = varied([e[0][0] for e in encs.values()], MAPS)
    STAGE = [varied([e[1][s][2][0] for e in encs.values()], MAPS) for s in range(3)]
    FEATURE = varied([r["f1"] for r in recs.values()], MAPS)
    MEMORY = varied([g[3] for r in recs.values() for g in r["gates"][:USUAL]], MAPS)
    CONTEXT = varied([F.relu(r["raw"][96:]) for r in recs.values()], MAPS)

    # Larger and larger moves, for every photo: a strip as wide as the frame plus the largest move.
    far, far_one = {}, []
    for k, p in PHOTOS.items():
        s = source(p, 1.56)
        top = (s.shape[0] - FH) // 2
        far[k] = []
        for d in SIZES:
            one, two, true, seen = make_pair(s, 0, top, moved(*c, dx=-d))
            fl = run(one, two, STEPS)
            if d == SIZES[0]:
                far_one.append(one)
            far[k].append({"size": d, "seen": float(seen.mean()), "errors": [round(e[0], 4) for e in errors(fl, true, seen)], "flow": fl[USUAL - 1][0]})
        print(k, "far", [(f["size"], round(f["errors"][USUAL], 2)) for f in far[k]])

    meta_pairs = []
    for k, (one, two, true, seen) in pairs.items():
        r, fl = recs[k], all_flows[k]
        err = errors(fl, true, seen)
        # A clear place to start with: textured, seen in frame 2, moving a lot, and followed well.
        small = F.avg_pool2d(torch.tensor(true)[None], 8)[0]
        good = F.avg_pool2d(torch.tensor(seen[None, None].astype(np.float32)), 8)[0, 0] == 1
        good[:3] = good[-3:] = False
        good[:, :3] = good[:, -3:] = False
        miss = (fl[USUAL - 1][0] * 8 - small).norm(dim=0)
        peak = r["pyramid"][0].reshape(h * w, -1)
        sharp = (peak.max(1).values - peak.mean(1)) / peak.std(1)
        score = sharp.reshape(h, w) + small.norm(dim=0) / 8 - miss * 2
        start = divmod(score.where(good, torch.tensor(-1e9)).argmax().item(), w)
        arrays = {"one": one, "two": two, "f1": quantize(r["f1"].numpy(), bits=16), "f2": quantize(r["f2"].numpy(), bits=16),
                  "flow": quantize(torch.cat(fl).numpy(), symmetric=True, bits=16),
                  "raw": quantize(torch.cat([r["raw"][MEMORY], r["raw"][96:][CONTEXT]]).numpy(), symmetric=True, bits=16),
                  "z": quantize(torch.stack([g[0][MEMORY] for g in r["gates"]]).numpy()[:USUAL], bits=16),
                  "r": quantize(torch.stack([g[1][MEMORY] for g in r["gates"]]).numpy()[:USUAL]),
                  "q": quantize(torch.stack([g[2][MEMORY] for g in r["gates"]]).numpy()[:USUAL], bits=16)}
        first, stages, _ = encs[k]
        for s, (mid, change, out) in enumerate(stages):
            ch = STAGE[s]
            arrays[f"stage{s}"] = quantize(out[:, ch].numpy())
            sums = []
            for i in range(2):
                for m in ch:
                    y, x = divmod(out[i, m].argmax().item(), out.shape[-1])
                    sums.append([y, x, mid[i, m, y, x].item(), change[i, m, y, x].item(), out[i, m, y, x].item()])
            arrays[f"sum{s}"] = np.array(sums, np.float32)
        # Values straight from the model, to check what the page calculates.
        conv = enc.convnormrelu[0](torch.cat(ready(one, two)))
        arrays["ref.first"] = conv[:, FIRST].numpy()[:, :, ::12, ::12]
        arrays["ref.firstout"] = first[:, FIRST].numpy()[:, :, ::12, ::12]
        arrays["ref.score"] = r["pyramid"][0][::97, 0].numpy()
        for lv in range(1, 4):
            arrays[f"ref.level{lv}"] = r["pyramid"][lv][::97, 0].numpy()
        arrays["ref.look"] = torch.stack([r["looks"][s][:, ::5, ::7] for s in (0, 3, 11)]).numpy()
        arrays["ref.memory"] = torch.stack([g[3][MEMORY] for g in r["gates"][:USUAL]])[:, :, ::5, ::7].numpy()
        arrays["ref.up"] = upsample_flow(fl[USUAL - 1])[0, :, ::13, ::17].numpy()
        arrays["ref.true"] = true[:, ::13, ::17]
        s = specs[k]
        write_pack("raft", k, arrays, {"errors": [[round(v, 4) for v in e] for e in err], "start": list(start), "seen": float(seen.mean()),
            "motion": s["motion"].tolist(), "disc": s.get("disc"), "inner": s["inner"].tolist() if "inner" in s else None})
        meta_pairs.append({"id": k, "credit": CREDITS[k]})
        print(k, "start", start, "seen", round(float(seen.mean()), 2), [round(e[0], 2) for e in err])

    models_ = []
    for name, wt, m in (("Small", W, net), ("Large", Raft_Large_Weights.C_T_V2, raft_large())):
        q = wt.meta["_metrics"]
        assert sum(p.numel() for p in m.parameters()) == wt.meta["num_params"]
        models_.append({"name": name, "params": wt.meta["num_params"], "ops": wt.meta["_ops"], "clean": q["Sintel-Train-Cleanpass"]["epe"],
                        "final": q["Sintel-Train-Finalpass"]["epe"], "kitti": q["Kitti-Train"]["per_image_epe"], "weights": str(wt),
                        "features": m.feature_encoder.output_dim, "memory": m.update_block.hidden_state_size, "reach": m.corr_block.radius})
    sizes = {n: sum(p.numel() for p in getattr(net, n).parameters()) for n in ("feature_encoder", "context_encoder", "update_block")}
    print(models_, sizes)
    arrays = {"conv.weight": fw[FIRST].numpy(), "conv.bias": enc.convnormrelu[0].bias[FIRST].numpy(),
              "far.flow": quantize(torch.stack([f["flow"] for k in far for f in far[k]]).numpy(), symmetric=True, bits=16)}
    # Small copies for the picker, so only the chosen pair has to be loaded.
    arrays["thumbs"] = np.stack([np.asarray(Image.fromarray(pairs[k][0]).resize((72, 48), Image.Resampling.LANCZOS)) for k in pairs])
    # The frame that is moved in that experiment, in the order of the pairs.
    arrays["far.one"] = np.stack([far_one[list(far).index(k)] for k in pairs])
    for k in far:
        for f in far[k]:
            del f["flow"]
    write_pack("raft", "model", arrays, {"pairs": meta_pairs, "models": models_, "parts": sizes, "first": FIRST, "stage": STAGE, "feature": FEATURE,
        "memory": MEMORY, "context": CONTEXT, "eps": enc.convnormrelu[1].eps, "steps": STEPS, "usual": USUAL, "far": far, "weights": str(W), "torch": torch.__version__})
