"""Train a small variational autoencoder on Fashion-MNIST with two numbers in the middle, once with and once without the loss
that shapes the map. Export both sets of weights, where test pictures land, and reference values."""
import gzip
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import write_pack

NAMES = ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "trainer", "bag", "ankle boot"]
torch.set_num_threads(4)


def fashion(part):
    d = Path.home() / ".cache/explainer-models/data/fashion-mnist"
    with gzip.open(d / f"{part}-images-idx3-ubyte.gz") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(d / f"{part}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return x, y


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2 = nn.Conv2d(1, 16, 4, 2, 1), nn.Conv2d(16, 32, 4, 2, 1)
        self.e3, self.mean, self.logvar = nn.Linear(1568, 64), nn.Linear(64, 2), nn.Linear(64, 2)
        self.d1, self.d2 = nn.Linear(2, 64), nn.Linear(64, 1568)
        self.d3, self.d4 = nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ConvTranspose2d(16, 1, 4, 2, 1)

    def encode(self, x):
        h = F.relu(self.e3(F.relu(self.e2(F.relu(self.e1(x)))).flatten(1)))
        return self.mean(h), self.logvar(h)

    def decode(self, z):
        h = F.relu(self.d2(F.relu(self.d1(z)))).view(-1, 32, 7, 7)
        return self.d4(F.relu(self.d3(h)))  # sigmoid of this is the picture

    def forward(self, x, dice):
        m, v = self.encode(x)
        return self.decode(m + torch.exp(v / 2) * dice), m, v


def losses(net, x, dice):
    out, m, v = net(x, dice)
    picture = F.binary_cross_entropy_with_logits(out, x, reduction="none").sum((1, 2, 3))
    shape = 0.5 * (m**2 + v.exp() - 1 - v).sum(1)
    return picture, shape


EPOCHS, B = 20, 256


def train(shape_weight, X, dev):
    torch.manual_seed(1)
    net = VAE().to(dev)
    steps = EPOCHS * (len(X) // B)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    t = time.time()
    for e in range(EPOCHS):
        order = torch.randperm(len(X), device=dev)
        for s in range(len(X) // B):
            x = X[order[s * B : s * B + B]].float()[:, None] / 255
            a, b = losses(net, x, torch.randn(B, 2, device=dev))
            loss = (a + shape_weight * b).mean()
            opt.zero_grad(); loss.backward(); opt.step(); plan.step()
        if e % 5 == 4:
            print(shape_weight, e + 1, round(a.mean().item(), 1), round(b.mean().item(), 2), flush=True)
    return net.eval(), time.time() - t


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xtr, ytr = fashion("train")
    xte, yte = fashion("t10k")
    X, T = torch.tensor(xtr.copy(), device=dev), torch.tensor(xte.copy(), device=dev)
    arrays, models = {}, []
    pick = [int(np.flatnonzero(yte == k)[0]) for k in range(10)]
    rng = np.random.default_rng(0)
    dots = np.sort(rng.choice(len(xte), 1500, replace=False))
    for name, w in (("shaped", 1.0), ("free", 0.0)):
        net, secs = train(w, X, dev)
        with torch.no_grad():
            torch.manual_seed(2)
            x = T.float()[:, None] / 255
            dice = torch.randn(len(x), 2, device=dev)
            parts = [torch.cat(p) for p in zip(*[losses(net, a, d) for a, d in zip(x.split(1000), dice.split(1000))])]
            m, v = net.encode(x)
            # Random places from the bell curve, decoded: how far is the nearest training picture, per pixel?
            def nearest(made):
                flat = X.flatten(1).float() / 255
                return torch.cat([torch.cdist(p, flat).min(1).values ** 2 / 784 for p in made.flatten(1).split(100)]).mean().item()
            made = torch.sigmoid(net.decode(torch.randn(1000, 2, device=dev)))
            back = torch.sigmoid(net.decode(m[:1000]))
            info = {"name": name, "seconds": round(secs), "picture": parts[0].mean().item(), "shape": parts[1].mean().item(),
                    "spread": torch.exp(v / 2).mean().item(), "reach": m.abs().max().item(), "middle": m.abs().median().item(),
                    "madeGap": nearest(made), "backGap": nearest(back)}
            print(info, flush=True)
        net = net.cpu()
        for k, a in net.state_dict().items():
            arrays[f"{name}.{k}"] = a.numpy()
        arrays[f"{name}.dots"] = m[torch.tensor(dots, device=dev)].cpu().numpy()
        with torch.no_grad():
            x = torch.tensor(xte[pick].copy()).float()[:, None] / 255
            dice = torch.tensor([[0.8, -0.5]]).expand(10, 2)
            m, v = net.encode(x)
            out = net.decode(m + torch.exp(v / 2) * dice)
            a, b = losses(net, x, dice)
            arrays[f"{name}.ref.mean"], arrays[f"{name}.ref.logvar"] = m.numpy(), v.numpy()
            arrays[f"{name}.ref.out"] = torch.sigmoid(out)[:, 0, ::3, ::3].numpy().copy()
            info["ref"] = {"dice": [0.8, -0.5], "picture": a.tolist(), "shape": b.tolist()}
        models.append(info)
    arrays["x"] = xte[pick]
    arrays["dots.label"] = yte[dots]
    write_pack("vae", "model", arrays, {"names": NAMES, "labels": list(range(10)), "models": models, "epochs": EPOCHS, "batch": B, "train": len(xtr),
        "test": len(xte), "params": sum(p.numel() for p in net.parameters()), "torch": torch.__version__})
