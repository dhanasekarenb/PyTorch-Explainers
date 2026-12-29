"""Train a small nn.RNN (tanh) to guess the next letter, export weights and reference values.

Text, letters, sizes, split and training plan are the ones in lstm.py, so the two models can be compared fairly.
Also measured here, with PyTorch only: how much an earlier letter still matters, for this model and for the finished LSTM.
"""
import ast
import json
import re
import sysconfig
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import OUT, write_pack

torch.manual_seed(3)
dev = "cuda" if torch.cuda.is_available() else "cpu"
CHARS = "\n abcdefghijklmnopqrstuvwxyz.,'"
ids = {c: i for i, c in enumerate(CHARS)}
V, E, H = len(CHARS), 16, 64

# The same text as lstm.py: English help text inside Python's own standard library. Nothing is downloaded.
texts = []
for f in sorted(Path(sysconfig.get_paths()["stdlib"]).rglob("*.py")):
    if any(p in f.parts for p in ("site-packages", "test", "tests", "idle_test", "lib2to3")):
        continue
    try:
        tree = ast.parse(f.read_text("utf8"))
    except (SyntaxError, UnicodeDecodeError):
        continue
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and (doc := ast.get_docstring(node)):
            for para in re.split(r"\n\s*\n", doc):
                s = " ".join(para.split()).lower()
                if len(s) > 30 and re.fullmatch(r"[a-z .,']+", s):
                    texts.append(s)
text = "\n".join(dict.fromkeys(texts))
data = torch.tensor([ids[c] for c in text])
cut = int(len(data) * 0.95)
train, val = data[:cut].to(dev), data[cut:].to(dev)

lstm_index = json.loads((OUT / "lstm" / "model.json").read_text())
lm = lstm_index["meta"]
assert (lm["trainChars"], lm["valChars"], lm["chars"], lm["embed"], lm["hidden"]) == (len(train), len(val), CHARS, E, H), "not the LSTM's text"


class NextLetter(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.embed, self.rnn, self.head = nn.Embedding(V, E), kind(E, H, batch_first=True), nn.Linear(H, V)

    def forward(self, i, s=None):
        o, s = self.rnn(self.embed(i), s)
        return self.head(o), s


def grade(m):
    with torch.no_grad():
        out, _ = m(val[None, :-1])
        return (nn.functional.cross_entropy(out[0], val[1:]).item(), (out[0].argmax(1) == val[1:]).float().mean().item(),
                (out[0].topk(3).indices == val[1:, None]).any(1).float().mean().item())


m = NextLetter(nn.RNN).to(dev)
STEPS, T = 5000, 96
opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=STEPS)
norms = []
for step in range(STEPS):
    p = torch.randint(0, len(train) - T - 1, (96,), device=dev)
    b = train[p[:, None] + torch.arange(T + 1, device=dev)]
    out, _ = m(b[:, :-1])
    loss = nn.functional.cross_entropy(out.flatten(0, 1), b[:, 1:].flatten())
    opt.zero_grad(); loss.backward()
    norms.append(nn.utils.clip_grad_norm_(m.parameters(), 1.0)); opt.step(); sched.step()
m.eval()
vl, top1, top3 = grade(m)
norms = torch.stack(norms).cpu()
print(f"rnn  train {loss.item():.3f} val {vl:.3f} top1 {top1:.4f} top3 {top3:.4f}; steps clipped {(norms > 1).float().mean():.3f}, largest {norms.max():.1f}")

# The finished LSTM, from its own exported file.
blob = (OUT / "lstm" / "model.bin").read_bytes()
old = NextLetter(nn.LSTM).to(dev).eval()
old.load_state_dict({k.replace("lstm.", "rnn."): torch.from_numpy(np.frombuffer(blob, np.float32, int(np.prod(e["shape"])), e["offset"]).reshape(e["shape"]).copy())
    for k, e in lstm_index["arrays"].items() if not k.startswith("ref.")})
print("lstm val %.3f top1 %.4f top3 %.4f" % grade(old), "saved", round(lm["top1"], 4))


# How much one changed letter still moves the guess, by distance, on text neither model has seen.
GAPS, WARM, PLACES = 40, 30, 400


@torch.no_grad()
def by_distance(m):
    g = torch.Generator().manual_seed(5)
    start = torch.randint(0, len(val) - WARM - GAPS - 1, (PLACES,), generator=g).to(dev)
    a = val[start[:, None] + torch.arange(WARM + GAPS + 1, device=dev)]
    b = a.clone()
    b[:, WARM] = (a[:, WARM] + torch.randint(1, V, (PLACES,), generator=g).to(dev)) % V  # another letter, picked evenly
    pa, pb = (torch.softmax(m(x)[0][:, WARM:], -1) for x in (a, b))
    return ((pa - pb).abs().sum(-1) / 2).mean(0).cpu().numpy()


far, far_lstm = by_distance(m), by_distance(old)
print("moves the guess, rnn ", np.round(far[[0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 40]], 4))
print("moves the guess, lstm", np.round(far_lstm[[0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 40]], 4))


m = m.cpu()
sample = "return the "
s = torch.tensor([[ids[c] for c in "\n" + sample]])
n = s.shape[1]
with torch.no_grad():
    o, _ = m(s)
    hs, st = [], None
    for i in range(n):  # one letter at a time, to record the memory after each
        _, st = m(s[:, i : i + 1], st)
        hs.append(st[0, 0])
    print(repr(sample), [CHARS[i] for i in o[0, -1].topk(5).indices])

# Slope of the memory after step t by the memory after step i, from autograd through nn.RNN itself.
gain, last = torch.zeros(n, n), None
for i in range(n):
    gain[i, i] = 1
    for t in range(i + 1, n):
        J = torch.autograd.functional.jacobian(lambda h: m.rnn(m.embed(s[:, i + 1 : t + 1]), h[None, None])[1][0, 0], hs[i])
        gain[t, i] = J.norm() / H**0.5  # how many times bigger a small random push arrives, on average (root mean square)
        if (t, i) == (n - 1, n - 5):
            last = J
# Every earlier letter swapped for every other one: average distance the memory and the next-letter chances move.
swap_h, swap_p = torch.zeros(n, n), torch.zeros(n, n)
with torch.no_grad():
    base_h, base_p = m.rnn(m.embed(s))[0][0], torch.softmax(o[0], -1)
    for i in range(1, n):
        b = s.repeat(V, 1); b[:, i] = torch.arange(V)
        b = b[torch.arange(V) != s[0, i]]
        hh = m.rnn(m.embed(b))[0]
        swap_h[i:, i] = (hh - base_h).pow(2).mean(-1).sqrt().mean(0)[i:]
        swap_p[i:, i] = ((torch.softmax(m.head(hh), -1) - base_p).abs().sum(-1) / 2).mean(0)[i:]
print("gain back from the last letter ", np.round(gain[-1].numpy()[::-1], 3))
print("swap, memory ", np.round(swap_h[-1].numpy()[::-1], 3))
print("swap, chances", np.round(swap_p[-1].numpy()[::-1], 3))
print("largest singular value of the memory weights", torch.linalg.matrix_norm(m.rnn.weight_hh_l0, 2).item(),
      "largest eigenvalue size", torch.linalg.eigvals(m.rnn.weight_hh_l0).abs().max().item())

arrays = {k: v.detach().numpy() for k, v in m.state_dict().items()}
arrays |= {"ref.logits": o[0].detach().numpy(), "ref.h": torch.stack(hs).numpy(), "ref.gain": gain.numpy(), "ref.jacobian": last.numpy(),
    "ref.swap_h": swap_h.numpy(), "ref.swap_p": swap_p.numpy(), "far.rnn": far, "far.lstm": far_lstm}
write_pack("rnn", "model", arrays, {"chars": CHARS, "embed": E, "hidden": H, "valLoss": vl, "top1": top1, "top3": top3,
    "trainChars": len(train), "valChars": len(val), "refText": sample, "params": sum(p.numel() for p in m.parameters()),
    "torch": torch.__version__, "farPlaces": PLACES, "clipped": (norms > 1).float().mean().item(), "largestGrad": norms.max().item(),
    "lstm": {"top1": lm["top1"], "top3": lm["top3"], "params": lm["params"]}})
