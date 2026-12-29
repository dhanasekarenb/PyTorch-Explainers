"""BERT (base, uncased) for the Explainers: one word hidden in a few ready sentences, and what the model guesses.

Run: python tools/explainers/bert.py
"""
import numpy as np
import torch

from gpt2 import KEEP, MODELS, SHOWN, by_column, np32, rest_bins, tokenizer, u16
from common import write_pack

SENTENCES = [
    ("She opened the door with a small key.", ["opened", "door", "key"]),
    ("The tree lost its leaves in autumn.", ["tree", "leaves", "autumn"]),
    ("The dog wagged its tail when it saw the ball.", ["dog", "tail", "ball"]),
]
DIMS = 16
SIDES = 7


@torch.no_grad()
def main() -> None:
    from transformers import BertForMaskedLM, GPT2LMHeadModel

    gt = tokenizer("gpt2")
    gpt = GPT2LMHeadModel.from_pretrained(MODELS / "gpt2").eval()
    after = {}
    for text, words in SENTENCES:
        for w in words:
            left = text[: text.index(w)].rstrip()
            p = gpt(torch.tensor([gt.encode(left).ids])).logits[0, -1].softmax(-1).topk(SIDES)
            after[text, w] = dict(left=left, guesses=[[gt.decode([i]), round(v, 5)] for v, i in zip(p.values.tolist(), p.indices.tolist())])
    del gpt

    tk = tokenizer("bert")
    model = BertForMaskedLM.from_pretrained(MODELS / "bert", attn_implementation="eager").eval()
    cfg = model.config
    L, H, D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size
    hd = D // H
    emb = model.bert.embeddings
    head = model.cls.predictions
    wte = emb.word_embeddings.weight
    seen: dict = {}
    keep = lambda key, pick=lambda a, o: o: lambda m, a, o: seen.__setitem__(key, pick(a, o)[0])
    for b, layer in enumerate(model.bert.encoder.layer):
        s = layer.attention.self
        layer.attention.register_forward_pre_hook(lambda m, a, b=b: seen.__setitem__(f"pre{b}", a[0][0]))
        s.query.register_forward_hook(keep(f"q{b}"))
        s.key.register_forward_hook(keep(f"k{b}"))
        layer.attention.output.dense.register_forward_hook(keep(f"att{b}"))
        layer.attention.output.LayerNorm.register_forward_hook(keep(f"sum1{b}", lambda a, o: a[0]))
        layer.attention.output.register_forward_hook(keep(f"mid{b}"))
        layer.intermediate.dense.register_forward_hook(keep(f"wide{b}"))
        layer.output.dense.register_forward_hook(keep(f"mlp{b}"))
        layer.output.LayerNorm.register_forward_hook(keep(f"sum2{b}", lambda a, o: a[0]))
        layer.output.register_forward_hook(keep(f"out{b}"))
    emb.LayerNorm.register_forward_hook(keep("sum0", lambda a, o: a[0]))
    emb.register_forward_hook(keep("emb"))
    head.transform.register_forward_hook(keep("final"))
    # Shown in cards: 16 of the 768, without the few that are far larger than the others.
    size = np32(wte.abs().mean(0))
    calm = [i for i in range(D) if size[i] < np.median(size) * 1.5]
    dims = [calm[int(i)] for i in np.linspace(3, len(calm) - 4, DIMS)]
    mask_id = tk.token_to_id("[MASK]")
    name = tk.id_to_token

    def stats(x):
        return np.stack([np32(x.mean(-1)), np32((x.var(-1, unbiased=False) + cfg.layer_norm_eps).sqrt())], -1)

    sentences = []
    for s, (text, words) in enumerate(SENTENCES):
        e = tk.encode(text)
        sentences.append(dict(text=text, words=words))
        for w, word in enumerate(words):
            ids = list(e.ids)
            j = e.tokens.index(word)
            real = ids[j]
            ids[j] = mask_id
            n = len(ids)
            sides = {}
            for side, mask in (
                ("left", [int(i <= j or i == n - 1) for i in range(n)]),
                ("right", [int(i >= j or i == 0) for i in range(n)]),
                ("both", [1] * n),
            ):
                out = model(torch.tensor([ids]), attention_mask=torch.tensor([mask]), output_attentions=True)
                p = out.logits[0, j].softmax(-1)
                t = p.topk(SIDES)
                sides[side] = dict(real=round(float(p[real]), 5), rank=int((p > p[real]).sum()) + 1, guesses=[[name(i), round(v, 5)] for v, i in zip(t.values.tolist(), t.indices.tolist())])
            score = np32(out.logits[0, j])
            order, count, lo, hi = rest_bins(score, KEEP)
            soft = np32(out.logits[0, j].double().softmax(-1))[order[:5]].tolist()
            heads = lambda key: np.stack([np32(seen[f"{key}{b}"]).reshape(n, H, hd).transpose(1, 0, 2) for b in range(L)])
            q, k = heads("q"), heads("k")
            pick = lambda key: np.stack([np32(seen[f"{key}{b}"][:, dims]) for b in range(L)])
            wide = torch.stack([seen[f"wide{b}"] for b in range(L)])
            act = torch.nn.functional.gelu(wide)
            top = act.topk(8, -1).indices
            packed, scale = by_column(np32(wte[order[:SHOWN].copy()]))
            arrays = dict(
                final=np32(seen["final"][j]), lists=packed, listScale=scale, bias=np32(head.bias[order[:SHOWN].copy()]),
                scores=score[order], bins=count,
                piece=np32(wte[ids][:, dims]), place=np32(emb.position_embeddings.weight[:n][:, dims]), part=np32(emb.token_type_embeddings.weight[0][dims]),
                emb=np32(seen["emb"][:, dims]), embStat=stats(seen["sum0"]),
                pre=pick("pre"), att=pick("att"), mid=pick("mid"), mlp=pick("mlp"), out=pick("out"),
                stat1=np.stack([stats(seen[f"sum1{b}"]) for b in range(L)]), stat2=np.stack([stats(seen[f"sum2{b}"]) for b in range(L)]),
                active=np32((wide > 0).sum(-1)).astype(np.uint16), nid=top.numpy().astype(np.uint16), nin=np32(wide.gather(-1, top)), nout=np32(act.gather(-1, top)),
            )
            for b in range(L):
                arrays[f"q{b}"], arrays[f"k{b}"] = u16(q[b]), u16(k[b])
            write_pack("bert", f"s{s}w{w}", arrays, dict(text=text, word=word, at=j, names=[name(i) for i in ids], ids=ids, real=real, sides=sides, gpt=after[text, word], top=[name(int(i)) for i in order], lo=lo, hi=hi, soft=soft))
            write_pack("bert", f"check{s}w{w}", {"share": u16(np.stack([np32(a[0]) for a in out.attentions]))}, {})
            print("  ", word, {a: b["guesses"][:3] for a, b in sides.items()})
    norms = dict(
        w0=np32(emb.LayerNorm.weight[dims]), b0=np32(emb.LayerNorm.bias[dims]),
        w1=np.stack([np32(x.attention.output.LayerNorm.weight[dims]) for x in model.bert.encoder.layer]), b1=np.stack([np32(x.attention.output.LayerNorm.bias[dims]) for x in model.bert.encoder.layer]),
        w2=np.stack([np32(x.output.LayerNorm.weight[dims]) for x in model.bert.encoder.layer]), b2=np.stack([np32(x.output.LayerNorm.bias[dims]) for x in model.bert.encoder.layer]),
    )
    write_pack("bert", "model", norms, dict(
        sentences=sentences, layers=L, heads=H, width=D, headSize=hd, wide=cfg.intermediate_size, vocab=cfg.vocab_size, context=cfg.max_position_embeddings,
        params=sum(p.numel() for p in model.parameters()), layerParams=sum(p.numel() for p in model.bert.encoder.layer[0].parameters()), tableParams=wte.numel(), torch=torch.__version__))


if __name__ == "__main__":
    main()
