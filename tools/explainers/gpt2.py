"""GPT-2 (small, 124M) for the Explainers: what it computes for a few ready sentences.

Run: HF_HUB_OFFLINE=1 python tools/explainers/gpt2.py
Reference: Hugging Face `transformers`, local files only. Other text exporters import the helpers at the top.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import torch

from common import quantize, write_pack

MODELS = Path.home() / ".cache" / "explainer-models"
BINS = 256


def tokenizer(name: str):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(MODELS / name / "tokenizer.json"))


def u16(a) -> tuple:
    return quantize(np.asarray(a), bits=16)


def np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def by_column(a) -> tuple[tuple, np.ndarray]:
    """16 bits with a scale of its own for every column, because a few columns are far larger than the others."""
    scale = np.abs(a).max(0) + 1e-9
    return quantize(a / scale, symmetric=True, bits=16), scale.astype(np.float32)


def rest_bins(scores: np.ndarray, keep: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The best `keep` pieces exactly, and how many of the others fall in each of BINS equal steps of score."""
    order = np.argsort(-scores, kind="stable")
    rest = scores[order[keep:]]
    lo, hi = float(rest.min()), float(rest.max())
    count, _ = np.histogram(rest, bins=BINS, range=(lo, hi))
    return order[:keep], count.astype(np.uint16), lo, hi


SENTENCES = [
    "My umbrella was broken, so I bought a new",
    "Monday, Tuesday, Wednesday,",
    "The red bike and the blue bike. The red",
    "When it rains, the streets get",
]
NEW = 6  # pieces written after each prompt
PATHS = 3  # the first piece can be one of the best three
KEEP = 60
SHOWN = 10
DIMS = 16


def main() -> None:
    from transformers import GPT2LMHeadModel

    tk = tokenizer("gpt2")
    model = GPT2LMHeadModel.from_pretrained(MODELS / "gpt2", attn_implementation="eager").eval()
    cfg = model.config
    L, H, D = cfg.n_layer, cfg.n_head, cfg.n_embd
    hd = D // H
    wte, wpe = model.transformer.wte.weight, model.transformer.wpe.weight
    name = lambda i: tk.decode([i], skip_special_tokens=False)
    seen: dict = {}
    off: dict = {}
    for b, block in enumerate(model.transformer.h):
        block.register_forward_pre_hook(lambda m, a, b=b: seen.__setitem__(f"pre{b}", a[0][0]))
        block.attn.c_attn.register_forward_hook(lambda m, a, o, b=b: seen.__setitem__(f"qkv{b}", o[0]))
        block.attn.register_forward_hook(lambda m, a, o, b=b: seen.__setitem__(f"att{b}", o[0][0]))
        block.mlp.register_forward_hook(lambda m, a, o, b=b: seen.__setitem__(f"mlp{b}", o[0]))
        block.mlp.c_fc.register_forward_hook(lambda m, a, o, b=b: seen.__setitem__(f"wide{b}", o[0]))

        def cut(m, a, b=b):
            if b not in off:
                return None
            x = a[0].clone()
            for h in off[b]:
                x[..., h * hd : (h + 1) * hd] = 0
            return (x,)

        block.attn.c_proj.register_forward_pre_hook(cut)
    model.transformer.ln_f.register_forward_hook(lambda m, a, o: seen.__setitem__("final", o[0]))

    @torch.no_grad()
    def run(ids: list[int], attn: bool = False):
        seen.clear()
        return model(torch.tensor([ids]), output_attentions=attn)

    # Numbers of a token shown in cards: spread over the 768, without the few that are far larger than all others.
    size = np32(wte.abs().mean(0) + wpe[:64].abs().mean(0))
    calm = [i for i in range(D) if size[i] < np.median(size) * 1.5]
    dims = [calm[int(i)] for i in np.linspace(3, len(calm) - 4, DIMS)]

    info = []
    for s, text in enumerate(SENTENCES):
        prompt = tk.encode(text).ids
        P = len(prompt)
        first = run(prompt).logits[0, -1].topk(PATHS).indices.tolist()
        N = P + PATHS * NEW
        q, k = np.zeros((L, H, N, hd), np.float32), np.zeros((L, H, N, hd), np.float32)
        part = {n: np.zeros((L, N, DIMS), np.float32) for n in ("pre", "att", "mlp")}
        active = np.zeros((L, N), np.uint16)
        nid, nin, nout = (np.zeros((L, N, 8), t) for t in (np.uint16, np.float32, np.float32))
        final = np.zeros((N, D), np.float32)
        emb, pos = np.zeros((N, DIMS), np.float32), np.zeros((N, DIMS), np.float32)
        ids, share = np.zeros(N, np.int64), []
        steps, pieces = [], []
        for c, start in enumerate(first):
            path = prompt + [start]
            while len(path) < P + NEW:
                path.append(int(run(path).logits[0, -1].argmax()))
            out = run(path, attn=True)
            rows = list(range(P)) + [P + c * NEW + j for j in range(NEW)]
            use = range(P + NEW) if c == 0 else range(P, P + NEW)
            for t in use:
                r = rows[t]
                ids[r] = path[t]
                emb[r], pos[r] = np32(wte[path[t]][dims]), np32(wpe[t][dims])
                final[r] = np32(seen["final"][t])
                for b in range(L):
                    a = np32(seen[f"qkv{b}"][t]).reshape(3, H, hd)
                    q[b, :, r], k[b, :, r] = a[0], a[1]
                    for n in part:
                        part[n][b, r] = np32(seen[f"{n}{b}"][t][dims])
                    wide = seen[f"wide{b}"][t]
                    act = torch.nn.functional.gelu(wide, approximate="tanh")
                    active[b, r] = int((wide > 0).sum())
                    top = act.topk(8).indices
                    nid[b, r], nin[b, r], nout[b, r] = top.numpy().astype(np.uint16), np32(wide[top]), np32(act[top])
            if c == 0:
                share = np.stack([np32(a[0]) for a in out.attentions])
            for t in range(P - 1, P + NEW):
                if t == P - 1 and c:
                    continue
                score = np32(out.logits[0, t])
                order, count, lo, hi = rest_bins(score, KEEP)
                soft = {T: np32((out.logits[0, t].double() / T).softmax(-1))[order[:3]].tolist() for T in (0.3, 0.7, 1.0, 1.5, 2.0)}
                # The guess if the network stopped after each block: same last norm, same piece lists.
                lens = []
                for b in range(L):
                    x = seen[f"pre{b + 1}"][t] if b + 1 < L else None
                    y = score if x is None else np32(model.lm_head(model.transformer.ln_f(x)))
                    p = np32(torch.tensor(y).softmax(-1))
                    lens.append([name(int(y.argmax())), round(float(p.max()), 5), round(float(p[order[0]]), 5)])
                steps.append(dict(row=rows[t], path=c, len=t + 1, names=[name(int(i)) for i in order], lo=lo, hi=hi, soft=soft, lens=lens))
                pieces.append((order, score[order], count))
        # Every head switched off, one at a time: the chances for the first new piece.
        base = run(prompt).logits[0, -1].softmax(-1)
        watch = steps[0]["names"][:SHOWN]
        w = torch.tensor(pieces[0][0][:SHOWN].copy())
        without = np.zeros((L, H, SHOWN), np.float32)
        best = []
        for b in range(L):
            for h in range(H):
                off[b] = [h]
                p = run(prompt).logits[0, -1].softmax(-1)
                without[b, h] = np32(p[w])
                best.append([name(int(p.argmax())), round(float(p.max()), 5)])
                off.clear()
        assert torch.allclose(run(prompt).logits[0, -1].softmax(-1), base)
        d = without[..., 0] - float(base[w[0]])
        print(repr(text), "next:", watch[:4], "strongest heads:", [(int(i // H) + 1, int(i % H) + 1, round(float(d.flat[i]), 3)) for i in np.argsort(-abs(d), axis=None)[:5]])
        for c in range(PATHS):
            print("   ", repr(tk.decode(prompt + [int(ids[P + c * NEW + j]) for j in range(NEW)])))
        lists = sorted({int(i) for o, _, _ in pieces for i in o[:SHOWN]})
        packed, scale = by_column(np32(wte[lists]))
        arrays = {
            "final": final,
            "lists": packed, "listScale": scale,
            "scores": np.stack([p[1] for p in pieces]),
            "bins": np.stack([p[2] for p in pieces]),
            "which": np.stack([[lists.index(int(i)) for i in p[0][:SHOWN]] for p in pieces]).astype(np.uint16),
            "emb": emb, "pos": pos, **part,
            "active": active, "nid": nid, "nin": nin, "nout": nout, "without": without,
        }
        for b in range(L):
            arrays[f"q{b}"], arrays[f"k{b}"] = u16(q[b]), u16(k[b])
        meta = dict(text=text, prompt=P, new=NEW, paths=PATHS, ids=ids.tolist(), names=[name(int(i)) for i in ids], steps=steps, best=best)
        write_pack("gpt2", f"s{s}", arrays, meta)
        write_pack("gpt2", f"check{s}", {"share": u16(share)}, {})
        info.append(dict(text=text))
    write_pack("gpt2", "model", {"dims": np.array(dims, np.uint16)}, dict(
        sentences=info, layers=L, heads=H, width=D, headSize=hd, wide=4 * D, vocab=cfg.vocab_size, context=cfg.n_positions,
        params=sum(p.numel() for p in model.parameters()), torch=torch.__version__, layerParams=sum(p.numel() for p in model.transformer.h[0].parameters()),
        tableParams=wte.numel(), posParams=wpe.numel()))


if __name__ == "__main__":
    main()
