"""Train a small torch.nn.Transformer to rewrite dates ("28 december 2026" to "2026-12-28"), export weights and reference
values. The script makes all of its data itself."""
import datetime as dt
import random
import re

import numpy as np
import torch
from torch import nn

from common import write_pack

random.seed(7)
torch.manual_seed(7)
torch.set_num_threads(4)
dev = "cuda" if torch.cuda.is_available() else "cpu"

MONTHS = "january february march april may june july august september october november december".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
SHORT = [m[:3] for m in MONTHS]
WORDS = list(dict.fromkeys(MONTHS + SHORT)) + DAYS + [d[:3] for d in DAYS] + ["the", "of", "st", "nd", "rd", "th"]
SRC = list("0123456789") + list(",./-") + WORDS
TGT = list("0123456789") + ["-", "edge"]  # "edge" is the start token when it is read and the end token when it is written
EDGE = 11
S = {t: i for i, t in enumerate(SRC)}
T = {t: i for i, t in enumerate(TGT)}
PAD = len(SRC)  # only for training in batches; never exported


def tokens(text):  # the same rule as tokenize() in engine.ts: words, single digits and separators; spaces are dropped
    return [S[t] for t in re.findall(r"[a-z]+|[0-9]|[,./-]", text)]


def nth(n):
    return f"{n}" + ("th" if 10 < n < 14 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


STYLES = [
    lambda d, m, y, w: f"{d} {MONTHS[m]} {y}",
    lambda d, m, y, w: f"{d} {SHORT[m]} {y}",
    lambda d, m, y, w: f"{MONTHS[m]} {d}, {y}",
    lambda d, m, y, w: f"{SHORT[m]} {d}, {y}",
    lambda d, m, y, w: f"{nth(d)} {MONTHS[m]} {y}",
    lambda d, m, y, w: f"{MONTHS[m]} {nth(d)}, {y}",
    lambda d, m, y, w: f"the {nth(d)} of {MONTHS[m]} {y}",
    lambda d, m, y, w: f"{DAYS[w]}, {d} {MONTHS[m]} {y}",
    lambda d, m, y, w: f"{DAYS[w]}, {MONTHS[m]} {nth(d)}, {y}",
    lambda d, m, y, w: f"{DAYS[w]}, the {nth(d)} of {MONTHS[m]} {y}",
    lambda d, m, y, w: f"{DAYS[w][:3]} {d} {SHORT[m]} {y}",
    lambda d, m, y, w: f"{m + 1}/{d}/{y}",
    lambda d, m, y, w: f"{m + 1:02}/{d:02}/{y}",
    lambda d, m, y, w: f"{d}.{m + 1}.{y}",
    lambda d, m, y, w: f"{d:02}.{m + 1:02}.{y}",
    lambda d, m, y, w: f"{d:02}-{m + 1:02}-{y}",
    lambda d, m, y, w: f"{y}-{m + 1:02}-{d:02}",
]
day0 = dt.date(1900, 1, 1)
dates = [day0 + dt.timedelta(i) for i in range((dt.date(2100, 1, 1) - day0).days)]
random.shuffle(dates)
HELD = 4000
held, seen = dates[:HELD], dates[HELD:]  # held-out dates are never trained on, in any style
write = lambda d, s: tokens(STYLES[s](d.day, d.month - 1, d.year, d.weekday()))
MAX_S, MAX_T = 12, 11


def tensorize(ds):
    """Every date in every style: sources (padded) and answers."""
    src = np.full((len(ds), len(STYLES), MAX_S), PAD, np.int64)
    for i, d in enumerate(ds):
        for s in range(len(STYLES)):
            t = write(d, s)
            src[i, s, : len(t)] = t
    ans = np.array([[T[c] for c in d.isoformat()] + [EDGE] for d in ds])
    return torch.tensor(src, device=dev), torch.tensor(ans, device=dev)


D = 32
pos = torch.arange(MAX_S).float()[:, None]
freq = 10000 ** (-torch.arange(0, D, 2).float() / D)
PE = torch.zeros(MAX_S, D)
PE[:, 0::2], PE[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
cfg = dict(d_model=D, nhead=4, num_encoder_layers=2, num_decoder_layers=2, dim_feedforward=64)


class Dates(nn.Module):
    def __init__(self):
        super().__init__()
        self.src_emb = nn.Embedding(len(SRC) + 1, D)
        self.tgt_emb = nn.Embedding(len(TGT), D)
        # Dropout also keeps the decoder looking at the right input tokens. Without it the encoder copies the month and the day
        # into neighbouring tokens, and cross-attention reads them there: as accurate, but hard to follow on the page.
        self.net = nn.Transformer(**cfg, dropout=0.1, batch_first=True)
        self.out = nn.Linear(D, len(TGT))
        self.register_buffer("pe", PE, persistent=False)
        self.register_buffer("mask", torch.triu(torch.full((MAX_T, MAX_T), -torch.inf), 1), persistent=False)

    def forward(self, src, tgt):
        n, pad = tgt.shape[1], src == PAD
        x = self.src_emb(src) + self.pe[: src.shape[1]]
        y = self.tgt_emb(tgt) + self.pe[:n]
        return self.out(self.net(x, y, tgt_mask=self.mask[:n, :n], src_key_padding_mask=pad, memory_key_padding_mask=pad))


model = Dates().to(dev)
start = torch.full((1, 1), EDGE, device=dev)
xs, ys = tensorize(seen)
STEPS, B = 2500, 512
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=STEPS, pct_start=0.1)
for step in range(STEPS):
    i = torch.randint(len(xs), (B,), device=dev)
    src, ans = xs[i, torch.randint(len(STYLES), (B,), device=dev)], ys[i]
    tgt = torch.cat([start.expand(B, 1), ans[:, :-1]], 1)
    loss = nn.functional.cross_entropy(model(src, tgt).flatten(0, 1), ans.flatten())
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 500 == 499:
        print(step + 1, round(loss.item(), 5), flush=True)

model.eval()


@torch.no_grad()
def generate(src):
    out = start.expand(len(src), 1)
    for _ in range(MAX_T):
        out = torch.cat([out, model(src, out)[:, -1].argmax(-1, keepdim=True)], 1)
    return out[:, 1:]


xh, yh = tensorize(held)
right = torch.stack([(generate(xh[:, s]) == yh).all(1) for s in range(len(STYLES))], 1)
exact = right.float().mean().item()
print("exact match on held-out dates", exact, "per style", right.float().mean(0).tolist())

# Reference values for the maths check, from PyTorch itself, on the CPU as the browser would run it.
model = model.cpu()
start = start.cpu()
REF = "monday, december 28th, 2026"
src = torch.tensor([tokens(REF)])
ref, answers = {}, {}
torch.backends.mha.set_fastpath_enabled(False)
with torch.no_grad():
    ans = generate(src)
    tgt = torch.cat([start, ans[:, :-1]], 1)
    x = model.src_emb(src) + PE[: src.shape[1]]
    y = model.tgt_emb(tgt) + PE[: tgt.shape[1]]
    weights = dict(need_weights=True, average_attn_weights=False)
    for i, l in enumerate(model.net.encoder.layers):
        ref[f"ref.enc{i}"] = l.self_attn(x, x, x, **weights)[1][0]
        x = l(x)
        ref[f"ref.encOut{i}"] = x[0]
    memory = model.net.encoder(model.src_emb(src) + PE[: src.shape[1]])
    ref["ref.memory"] = memory[0]
    n = tgt.shape[1]
    mask = model.mask[:n, :n]
    for i, l in enumerate(model.net.decoder.layers):
        a, ref[f"ref.self{i}"] = (t[0] if j else t for j, t in enumerate(l.self_attn(y, y, y, attn_mask=mask, **weights)))
        ref[f"ref.cross{i}"] = l.multihead_attn(l.norm1(y + a), memory, memory, **weights)[1][0]
        y = l(y, memory, tgt_mask=mask)
        ref[f"ref.decOut{i}"] = y[0]
    ref["ref.logits"] = model(src, tgt)[0]
    for d in held[:3]:
        for f in STYLES:
            text = f(d.day, d.month - 1, d.year, d.weekday())
            answers[text] = generate(torch.tensor([tokens(text)]))[0].tolist()

arrays = {k: v.numpy() for k, v in model.state_dict().items()}
arrays["src_emb.weight"] = arrays["src_emb.weight"][:-1]  # the padding row is only for training
arrays = arrays | {k: v.contiguous().numpy() for k, v in ref.items()}
write_pack("transformer", "model", arrays, {**cfg, "src": SRC, "tgt": TGT, "edge": EDGE, "maxSource": MAX_S, "maxTarget": MAX_T,
    "exact": exact, "right": int(right.sum()), "tests": right.numel(), "heldDates": HELD, "seenDates": len(seen), "styles": len(STYLES),
    "params": sum(v.numel() for v in model.parameters()) - D, "refText": REF, "refAnswer": ans[0].tolist(), "answers": answers,
    "torch": torch.__version__})
