"""Train a small nn.LSTM to guess the next letter, export weights and reference values.

Text: the English help text (docstrings) inside Python's own standard library, so nothing is downloaded.
"""
import ast
import re
import sysconfig
from pathlib import Path

import torch
from torch import nn

from common import write_pack

torch.manual_seed(3)
dev = "cuda" if torch.cuda.is_available() else "cpu"
CHARS = "\n abcdefghijklmnopqrstuvwxyz.,'"
ids = {c: i for i, c in enumerate(CHARS)}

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
                # Prose only: whole sentences without code, numbers or symbols.
                if len(s) > 30 and re.fullmatch(r"[a-z .,']+", s):
                    texts.append(s)
text = "\n".join(dict.fromkeys(texts))
data = torch.tensor([ids[c] for c in text])
cut = int(len(data) * 0.95)
train, val = data[:cut].to(dev), data[cut:].to(dev)
print("characters", len(data))


class NextLetter(nn.Module):
    def __init__(self, v, e=16, h=64):
        super().__init__()
        self.embed, self.lstm, self.head = nn.Embedding(v, e), nn.LSTM(e, h, batch_first=True), nn.Linear(h, v)

    def forward(self, i, s=None):
        o, s = self.lstm(self.embed(i), s)
        return self.head(o), s


m = NextLetter(len(CHARS)).to(dev)
STEPS = 5000
opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=STEPS)
T = 96
for step in range(STEPS):
    p = torch.randint(0, len(train) - T - 1, (96,), device=dev)
    b = train[p[:, None] + torch.arange(T + 1, device=dev)]
    out, _ = m(b[:, :-1])
    loss = nn.functional.cross_entropy(out.flatten(0, 1), b[:, 1:].flatten())
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
m.eval()
with torch.no_grad():
    out, _ = m(val[None, :-1])
    vl = nn.functional.cross_entropy(out[0], val[1:]).item()
    top1 = (out[0].argmax(1) == val[1:]).float().mean().item()
    top3 = (out[0].topk(3).indices == val[1:, None]).any(1).float().mean().item()
print(f"train {loss.item():.3f} val {vl:.3f} top1 {top1:.3f} top3 {top3:.3f}")
m = m.cpu()
sample = "return the "
with torch.no_grad():
    s = torch.tensor([[ids[c] for c in "\n" + sample]])
    o, _ = m(s)
    cells, st, hs = [], None, []
    for i in range(s.shape[1]):  # one letter at a time, to record the memory after each
        _, st = m(s[:, i : i + 1], st)
        hs.append(st[0][0, 0]); cells.append(st[1][0, 0])
    print(repr(sample), [CHARS[i] for i in o[0, -1].topk(5).indices])
arrays = {k: v.numpy() for k, v in m.state_dict().items()}
arrays |= {"ref.logits": o[0].numpy(), "ref.h": torch.stack(hs).numpy(), "ref.c": torch.stack(cells).numpy()}
write_pack("lstm", "model", arrays, {"chars": CHARS, "embed": 16, "hidden": 64, "valLoss": vl, "top1": top1, "top3": top3,
    "trainChars": len(train), "valChars": len(val), "refText": sample, "params": sum(p.numel() for p in m.parameters()),
    "torch": torch.__version__})
