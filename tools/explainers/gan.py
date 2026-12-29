"""Train a small GAN on Fashion-MNIST, save both networks at several moments of the contest, and see what the forger does when
the detective stops learning. Weights are stored in 16 bits; the reference values come from PyTorch with those same weights."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import quantize, write_pack
from vae import fashion

NOISE, G1, G2, D1, D2 = 16, 64, 32, 24, 48
ROUNDS = [0, 100, 300, 1000, 3000, 6000, 12000]
FREEZE, FROZEN = 1000, [3000]  # the detective stops at the first, the forger goes on to the others
B = 128
torch.set_num_threads(4)


class Forger(nn.Module):
    def __init__(self):
        super().__init__()
        self.g1, self.n1 = nn.Linear(NOISE, G1 * 49, bias=False), nn.BatchNorm2d(G1)
        self.g2, self.n2 = nn.ConvTranspose2d(G1, G2, 4, 2, 1, bias=False), nn.BatchNorm2d(G2)
        self.g3 = nn.ConvTranspose2d(G2, 1, 4, 2, 1)

    def forward(self, z):
        h = F.relu(self.n1(self.g1(z).view(-1, G1, 7, 7)))
        return torch.sigmoid(self.g3(F.relu(self.n2(self.g2(h)))))


class Detective(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1, self.d2, self.d3 = nn.Conv2d(1, D1, 4, 2, 1), nn.Conv2d(D1, D2, 4, 2, 1), nn.Linear(D2 * 49, 1)

    def forward(self, x, drop=0.0):
        h = F.dropout(F.leaky_relu(self.d1(x), 0.2), drop)
        h = F.dropout(F.leaky_relu(self.d2(h), 0.2), drop)
        return self.d3(h.flatten(1))[:, 0]


dev = "cuda" if torch.cuda.is_available() else "cpu"
xtr, _ = fashion("train")
xte, yte = fashion("t10k")
X = torch.tensor(xtr.copy(), device=dev)
one, nil = torch.ones(B, device=dev), torch.zeros(B, device=dev)
real_batch = lambda: X[torch.randint(len(X), (B,), device=dev)].float()[:, None] / 255
bce = F.binary_cross_entropy_with_logits


def play(g, d, start, stop, learn=True, history=None, saves=None):
    """The contest from one step to another. With learn=False only the forger improves."""
    og = torch.optim.Adam(g.parameters(), 2e-4 * 2, betas=(0.5, 0.999))
    od = torch.optim.Adam(d.parameters(), 2e-4, betas=(0.5, 0.999))
    for s in range(start, stop):
        fake = g(torch.randn(B, NOISE, device=dev))
        if learn:
            a, b = d(real_batch(), 0.3), d(fake.detach(), 0.3)
            loss = bce(a, one) + bce(b, nil)
            od.zero_grad(); loss.backward(); od.step()
        lie = d(fake, 0.3 if learn else 0.0)
        cheat = bce(lie, one)
        og.zero_grad(); cheat.backward(); og.step()
        if history is not None and s % 100 == 99:
            history.append([a.sigmoid().mean().item(), b.sigmoid().mean().item()])
        if saves is not None and s + 1 in saves:
            saves[s + 1] = (copy.deepcopy(g), copy.deepcopy(d))


torch.manual_seed(4)
g, d = Forger().to(dev), Detective().to(dev)
saves = {r: None for r in ROUNDS}
saves[0] = (copy.deepcopy(g), copy.deepcopy(d))
history, t0 = [], time.time()
play(g, d, 0, ROUNDS[-1], history=history, saves=saves)
secs = time.time() - t0
print("contest", round(secs), "s", history[::20], flush=True)
frozen = {r: None for r in FROZEN}
gf, df = copy.deepcopy(saves[FREEZE])
play(gf, df, FREEZE, FROZEN[-1], learn=False, saves=frozen)

flat = X.flatten(1).float() / 255
rng = torch.Generator().manual_seed(11)
many = torch.randn(1000, NOISE, generator=rng)
few = many[:24]


@torch.no_grad()
def gap(made):
    return torch.cat([torch.cdist(p, flat).min(1).values ** 2 / 784 for p in made.to(dev).flatten(1).split(100)])


arrays, rounds = {}, []
last_d = copy.deepcopy(saves[ROUNDS[-1]][1]).eval().cpu()
test = torch.tensor(xte.copy()).float()[:, None] / 255
for name, step, (gg, dd) in [(f"r{s}", s, v) for s, v in saves.items()] + [(f"f{s}", s, v) for s, v in frozen.items()]:
    gg, dd = gg.eval().cpu(), dd.eval().cpu()
    # Only what the browser needs: batch norm as one stretch and one shift per map.
    for net, tag in ((gg, "g"), (dd, "d")):
        for k, m in net.named_modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                for p in ("weight", "bias"):
                    v = getattr(m, p)
                    if v is not None:
                        q = quantize(v.detach().numpy(), symmetric=True, bits=16) if p == "weight" else v.detach().numpy()
                        if p == "weight":
                            v.data = torch.tensor((q[1] + q[0].astype(np.float64) * (q[2] - q[1]) / 65535).astype(np.float32)).view_as(v)
                        arrays[f"{name}.{k}.{p}"] = q
    for k, n in (("g1", gg.n1), ("g2", gg.n2)):
        slope = n.weight / (n.running_var + n.eps).sqrt()
        arrays[f"{name}.{k}.slope"], arrays[f"{name}.{k}.shift"] = slope.detach().numpy(), (n.bias - n.running_mean * slope).detach().numpy()
    with torch.no_grad():
        made = gg(many)
        far = gap(made)
        view = made.flatten(1)
        variety = (torch.cdist(view, view) ** 2 / 784).sum().item() / (1000 * 999)
        info = {"name": name, "step": step, "real": dd(test[:1000]).sigmoid().mean().item(), "fake": dd(made).sigmoid().mean().item(),
                "realSeen": (dd(test[:1000]) > 0).float().mean().item(), "fooled": (dd(made) > 0).float().mean().item(),
                "lastFooled": (last_d(made) > 0).float().mean().item(), "gap": far.mean().item(), "variety": variety,
                "worst": far.topk(8).indices.tolist()}
        arrays[f"{name}.ref.made"] = made[:4, 0, ::3, ::3].numpy().copy()
        arrays[f"{name}.ref.judge"] = torch.stack([dd(made[:4]), dd(test[:4])]).numpy()
    rounds.append(info)
    print({k: v for k, v in info.items() if k != "worst"}, flush=True)
v = test[:1000].flatten(1)
reality = {"gap": gap(test[:1000]).mean().item(), "variety": (torch.cdist(v, v) ** 2 / 784).sum().item() / (1000 * 999)}
print("real test pictures", reality)
final = rounds[len(ROUNDS) - 1]
# 24 noises anyone would get, then the eight whose final pictures are furthest from any training picture.
arrays["noise"] = torch.cat([few, many[final["worst"]]]).numpy()
real_pick = [int(np.flatnonzero(yte == k)[2]) for k in range(10)]
arrays["real"] = xte[real_pick]
arrays["ref.real"] = xte[:4]
write_pack("gan", "model", arrays, {"rounds": rounds, "history": np.round(history, 4).tolist(), "freeze": FREEZE, "batch": B, "seconds": round(secs), "reality": reality,
    "forger": sum(p.numel() for p in g.parameters()), "detective": sum(p.numel() for p in d.parameters()), "train": len(xtr), "torch": torch.__version__})
import sys
if len(sys.argv) > 1:
    from PIL import Image
    rows = []
    with torch.no_grad():
        for gg, _ in list(saves.values()) + list(frozen.values()):
            rows.append(np.concatenate(list(gg.eval().cpu()(torch.tensor(arrays["noise"]))[:, 0].numpy()), 1))
    Image.fromarray((np.concatenate(rows) * 255).astype(np.uint8)).resize((32 * 56, 56 * len(rows)), 0).save(sys.argv[1])
