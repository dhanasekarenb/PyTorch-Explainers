"""Train a small U-Net to find drawn cells, run it with its bridges cut, and export weights and reference values.
The script draws all of its pictures itself."""
import itertools
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn

from common import quantize, write_pack

SIDE, WIDTHS = 96, [8, 16, 24, 32]
TRAIN, TEST = 4000, 500
torch.set_num_threads(4)
dev = "cuda" if torch.cuda.is_available() else "cpu"
yy, xx = np.mgrid[:SIDE, :SIDE].astype(np.float32)


def draw(rng):
    """One made-up microscope picture: cells that often touch, and small dots that are not cells."""
    ids = np.zeros((SIDE, SIDE), np.int32)
    edge = np.full((SIDE, SIDE), 99.0, np.float32)  # distance to the nearest cell outline, about
    light = np.zeros((SIDE, SIDE), np.float32)
    want, n = rng.integers(5, 12), 0
    spots = []
    for _ in range(80):
        if n == want:
            break
        r = rng.uniform(8, 14)
        if spots and rng.random() < 0.65:  # next to an earlier cell, so that they touch
            cx0, cy0, r0 = spots[rng.integers(len(spots))]
            a = rng.uniform(0, 2 * np.pi)
            cx, cy = cx0 + np.cos(a) * (r + r0) * 0.93, cy0 + np.sin(a) * (r + r0) * 0.93
        else:
            cx, cy = rng.uniform(6, SIDE - 6, 2)
        if not (4 < cx < SIDE - 4 and 4 < cy < SIDE - 4):
            continue
        t = np.arctan2(yy - cy, xx - cx)
        rim = r * (1 + sum(rng.uniform(0, 0.09) * np.cos(k * t + rng.uniform(0, 6.3)) for k in (2, 3, 4)))
        d = np.hypot(yy - cy, xx - cx) - rim
        inside = d < 0
        if (ids[inside] > 0).mean() > 0.12:
            continue
        inside &= ids == 0
        n += 1
        ids[inside] = n
        light[inside] = rng.uniform(0.02, 0.2)
        edge = np.minimum(edge, np.abs(d))
        spots.append((cx, cy, r))
    ids_all = ids.copy()
    im = 0.62 + rng.uniform(-0.12, 0.12) * (xx / SIDE - 0.5) + rng.uniform(-0.12, 0.12) * (yy / SIDE - 0.5)
    soft = ndimage.gaussian_filter(rng.normal(size=(SIDE, SIDE)), 2.2)
    im = im + np.where(ids > 0, light + soft * 0.35, soft * 0.12)
    im = im - 0.33 * np.exp(-(edge / 1.1) ** 2)
    for x, y, r in spots:  # a darker core
        im = im - 0.16 * np.exp(-(((xx - x - rng.uniform(-2, 2)) ** 2 + (yy - y - rng.uniform(-2, 2)) ** 2) / (r * 0.3) ** 2) ** 2)
    for _ in range(rng.integers(3, 9)):  # dust: small dark rings that are not cells
        x, y, r = *rng.uniform(3, SIDE - 3, 2), rng.uniform(1.4, 3)
        if ids[int(y), int(x)] == 0:
            im = im - 0.3 * np.exp(-((np.hypot(xx - x, yy - y) - r) / 0.9) ** 2)
    im = ndimage.gaussian_filter(im, 0.6) + rng.normal(size=(SIDE, SIDE)) * 0.045
    # The answer: inside of each cell, without its outline, so cells that touch stay apart.
    truth = np.zeros((SIDE, SIDE), bool)
    count = 0
    for k in range(1, n + 1):
        core = ndimage.binary_erosion(ids_all == k, iterations=2, border_value=1)
        lab, m = ndimage.label(core)
        if m:
            core = lab == 1 + np.argmax(ndimage.sum(core, lab, range(1, m + 1)))
        if core.sum() >= 12:
            truth |= core
            count += 1
    return (im.clip(0, 1) * 255).astype(np.uint8), truth, count


class Double(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b)
        self.c2, self.b2 = nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b)

    def forward(self, x, keep=None):
        a = F.relu(self.b1(self.c1(x)))
        b = F.relu(self.b2(self.c2(a)))
        if keep is not None:
            keep += [a, b]
        return b


class UNet(nn.Module):
    def __init__(self, bridges=True):
        super().__init__()
        self.bridges = bridges
        w = WIDTHS
        self.down = nn.ModuleList(Double(a, b) for a, b in zip([1] + w[:-1], w))
        self.up = nn.ModuleList(nn.ConvTranspose2d(w[k + 1], w[k], 2, stride=2) for k in range(3))
        self.join = nn.ModuleList(Double(w[k] * (2 if bridges else 1), w[k]) for k in range(3))
        self.out = nn.Conv2d(w[0], 1, 1)

    def forward(self, x, cut=(), keep=None):
        saved = []
        for k, d in enumerate(self.down):
            x = d(x if k == 0 else F.max_pool2d(x, 2), keep)
            saved.append(x)
        for k in (2, 1, 0):
            x = self.up[k](x)
            if keep is not None:
                keep.append(x)
            if self.bridges:
                x = torch.cat([x, saved[k] * (0 if k in cut else 1)], 1)
            x = self.join[k](x, keep)
        return self.out(x)


t0 = time.time()
rng = np.random.default_rng(5)
made = [draw(rng) for _ in range(TRAIN + TEST)]
px = np.stack([m[0] for m in made])
truth = np.stack([m[1] for m in made])
counts = np.array([m[2] for m in made])
print("drawn", round(time.time() - t0), "s, cells per picture", counts.mean(), "inside", truth.mean(), flush=True)
MEAN, STD = float(px[:TRAIN].mean() / 255), float(px[:TRAIN].std() / 255)
X = torch.tensor((px / np.float32(255) - MEAN) / STD, dtype=torch.float32)[:, None]
Y = torch.tensor(truth, dtype=torch.float32)[:, None]
STEPS, B = 2000, 32


def train(bridges):
    torch.manual_seed(3)
    net = UNet(bridges).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=STEPS)
    xs, ys = X[:TRAIN].to(dev), Y[:TRAIN].to(dev)
    t = time.time()
    for s in range(STEPS):
        i = torch.randint(TRAIN, (B,), device=dev)
        a, b = xs[i], ys[i]
        if s % 2:
            a, b = a.flip(3), b.flip(3)
        if s % 4 > 1:
            a, b = a.flip(2), b.flip(2)
        if s % 8 > 3:
            a, b = a.transpose(2, 3), b.transpose(2, 3)
        loss = F.binary_cross_entropy_with_logits(net(a), b)
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
        if s % 500 == 499:
            print("bridges" if bridges else "no bridges", s + 1, round(loss.item(), 4), flush=True)
    return net.eval().cpu(), time.time() - t


def cells(mask):
    """Groups of 12 or more touching pixels (sides, not corners), as the page counts them."""
    lab, n = ndimage.label(mask)
    return int((np.bincount(lab.ravel())[1:] >= 12).sum()) if n else 0


@torch.no_grad()
def judge(net, cut=()):
    z = torch.cat([net(x, cut) for x in X[TRAIN:].split(50)])[:, 0].numpy() > 0
    t = truth[TRAIN:]
    found = np.array([cells(m) for m in z])
    return {"overlap": float((z & t).sum() / (z | t).sum()), "right": int((found == counts[TRAIN:]).sum()), "off": float(np.abs(found - counts[TRAIN:]).mean())}, z


net, secs = train(True)
plain, secs2 = train(False)
runs, masks = {}, {}
for n in range(4):
    for cut in itertools.combinations(range(3), n):
        key = "".join(map(str, cut))
        runs[key], masks[key] = judge(net, cut)
        print("cut", cut, runs[key])
without, plain_mask = judge(plain)
print("trained without bridges", without)

# Examples nobody trained on: four usual ones, one crowded, and the one with the largest counting mistake.
full = np.array([cells(m) for m in masks[""]])
err = np.abs(full - counts[TRAIN:])
crowd = np.argsort(-counts[TRAIN:], kind="stable")
pick = [i for i in range(40) if err[i] == 0][:3] + [int(next(i for i in crowd if err[i] == 0))] + [int(err.argmax())]
arrays, examples = {}, []
for k, v in net.state_dict().items():
    if "num_batches" in k or ".b1." in k or ".b2." in k:
        continue
    arrays[k] = v.numpy()
for name, mod in net.named_modules():
    if isinstance(mod, nn.BatchNorm2d):
        slope = mod.weight / (mod.running_var + mod.eps).sqrt()
        arrays[f"{name}.slope"] = slope.detach().numpy()
        arrays[f"{name}.shift"] = (mod.bias - mod.running_mean * slope).detach().numpy()
for j, i in enumerate(pick):
    with torch.no_grad():
        keep = []
        z = net(X[TRAIN + i][None], keep=keep)[0, 0].numpy()
    arrays[f"x{j}"], arrays[f"y{j}"] = px[TRAIN + i], truth[TRAIN + i].astype(np.uint8)
    arrays[f"plain{j}"] = np.packbits(plain_mask[i]).astype(np.uint8)
    arrays[f"ref{j}"] = z[::5, ::5].copy()
    for cut in ("0", "1", "2", "012"):
        arrays[f"ref{j}.{cut}"] = net(X[TRAIN + i][None], [int(c) for c in cut]).detach()[0, 0, ::5, ::5].numpy().copy()
    for n, a in enumerate(keep):
        arrays[f"mid{j}.{n}"] = a[0, ::3, ::7, ::7].numpy().copy()
    examples.append({"cells": int(counts[TRAIN + i]), "found": {k: cells(masks[k][i]) for k in masks}, "plain": cells(plain_mask[i])})
# The eight maps drawn per layer: those that vary most over the examples.
drawn = []
with torch.no_grad():
    keep = []
    net(X[[TRAIN + i for i in pick]], keep=keep)
    for a in keep:
        drawn.append(sorted(a.std((2, 3)).mean(0).topk(8).indices.tolist()))
params = sum(p.numel() for p in net.parameters())
write_pack("unet", "model", arrays, {"side": SIDE, "widths": WIDTHS, "mean": MEAN, "std": STD, "examples": examples, "drawn": drawn,
    "runs": runs, "without": without, "params": params, "plainParams": sum(p.numel() for p in plain.parameters()), "train": TRAIN, "test": TEST,
    "steps": STEPS, "batch": B, "seconds": round(secs), "device": torch.cuda.get_device_name() if dev == "cuda" else "CPU", "torch": torch.__version__})
print("params", params, "seconds", secs, secs2, examples)
import sys
if len(sys.argv) > 1:
    from PIL import Image
    rows = [np.concatenate([px[TRAIN + i], truth[TRAIN + i] * 255, masks[""][i] * 255, masks["0"][i] * 255, masks["1"][i] * 255, masks["2"][i] * 255, masks["012"][i] * 255, plain_mask[i] * 255], 1) for i in pick]
    Image.fromarray(np.concatenate(rows).astype(np.uint8)).resize((1536, 960), 0).save(sys.argv[1])
