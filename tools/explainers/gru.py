"""Train a small nn.GRU to guess the next letter, export weights and reference values.

Text: the English help text (docstrings) inside Python's own standard library, so nothing is downloaded.
Text, letters, sizes and training are the same as in lstm.py, so the two models can be compared fairly.
"""
import ast
import copy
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
        self.embed, self.gru, self.head = nn.Embedding(v, e), nn.GRU(e, h, batch_first=True), nn.Linear(h, v)

    def forward(self, i, s=None):
        o, s = self.gru(self.embed(i), s)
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


def held(m, gate, value):
    """The same model with one gate held at exactly 0 or 1, by a huge bias, so nn.GRU itself runs the experiment."""
    c, h = copy.deepcopy(m), m.gru.hidden_size
    with torch.no_grad():
        c.gru.bias_ih_l0[{"reset": 0, "update": h}[gate] :][:h] = 1e4 if value else -1e4  # PyTorch's order: reset, update, new
    c.gru.flatten_parameters()
    return c


@torch.no_grad()
def grade(m):
    out, _ = m(val[None, :-1])
    return {
        "valLoss": nn.functional.cross_entropy(out[0], val[1:]).item(),
        "top1": (out[0].argmax(1) == val[1:]).float().mean().item(),
        "top3": (out[0].topk(3).indices == val[1:, None]).any(1).float().mean().item(),
    }


HOLDS = {f"{g}{v}": (g, v) for g in ("update", "reset") for v in (0, 1)}
normal, changed = grade(m), {k: grade(held(m, *v)) for k, v in HOLDS.items()}
print("train", round(loss.item(), 3), normal, changed, sep="\n")
m = m.cpu()
sample = "return the "
s = torch.tensor([[ids[c] for c in "\n" + sample]])
arrays = {k: v.detach().numpy() for k, v in m.state_dict().items()}
with torch.no_grad():
    for name, model in ({"": m} | {f"{k}.": held(m, *v) for k, v in HOLDS.items()}).items():
        o, _ = model.gru(model.embed(s))  # one layer, so its output is the memory after every letter
        arrays |= {f"ref.{name}h": o[0].numpy(), f"ref.{name}logits": model.head(o)[0].numpy()}
    print(repr(sample), [CHARS[i] for i in m(s)[0][0, -1].topk(5).indices])
write_pack("gru", "model", arrays, {"chars": CHARS, "embed": 16, "hidden": 64, **normal, "held": changed,
    "trainChars": len(train), "valChars": len(val), "refText": sample, "params": sum(p.numel() for p in m.parameters()),
    "torch": torch.__version__})
