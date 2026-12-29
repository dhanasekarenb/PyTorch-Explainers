"""T5 (small) for the Explainers: a few tasks written as text, with every attention of the encoder and the decoder.

Run: python tools/explainers/t5.py
"""
import numpy as np
import torch

from gpt2 import KEEP, MODELS, SHOWN, by_column, np32, rest_bins, tokenizer, u16
from common import write_pack

GARDEN = "The garden is beautiful in spring."
RUNS = [
    ("Translate to German", "translate English to German: " + GARDEN),
    ("Translate to French", "translate English to French: " + GARDEN),
    ("Translate a longer one", "translate English to German: It is raining, so I will take my umbrella."),
    ("Summarize", "summarize: The old bridge was closed after the storm. Workers found two broken cables."),
    ("Answer a question", "question: Where does the dog sleep? context: The small dog sleeps under the table."),
]
PREFIXES = [
    ("translate English to German: ", GARDEN), ("translate English to French: ", GARDEN), ("translate English to Romanian: ", GARDEN), ("summarize: ", GARDEN),
    ("cola sentence: ", GARDEN), ("sst2 sentence: ", GARDEN), ("", GARDEN),
]
DIMS = 16


@torch.no_grad()
def main() -> None:
    from transformers import T5ForConditionalGeneration

    tk = tokenizer("t5")
    model = T5ForConditionalGeneration.from_pretrained(MODELS / "t5", attn_implementation="eager").eval()
    cfg = model.config
    L, H, D, hd = cfg.num_layers, cfg.num_heads, cfg.d_model, cfg.d_kv
    name = tk.id_to_token
    table = model.shared.weight
    enc_bias = model.encoder.block[0].layer[0].SelfAttention.relative_attention_bias
    dec_bias = model.decoder.block[0].layer[0].SelfAttention.relative_attention_bias

    def write(text: str, most: int = 40) -> list[int]:
        ids = tk.encode(text).ids
        out = [0]
        while len(out) < most and out[-1] != 1:
            out.append(int(model(input_ids=torch.tensor([ids]), decoder_input_ids=torch.tensor([out])).logits[0, -1].argmax()))
        return out

    say = lambda ids: tk.decode(ids)
    seen: dict = {}
    keep = lambda key: lambda m, a, o: seen.__setitem__(key, (o[0] if isinstance(o, tuple) else o)[0])
    for side, stack in (("enc", model.encoder), ("dec", model.decoder)):
        for b, block in enumerate(stack.block):
            block.register_forward_pre_hook(lambda m, a, k={}, key=f"{side}Pre{b}": seen.__setitem__(key, a[0][0]))
            parts = [("Self", block.layer[0].SelfAttention)] + ([("Cross", block.layer[1].EncDecAttention)] if side == "dec" else [])
            for p, att in parts:
                key = f"{side}{p}"
                att.q.register_forward_hook(keep(f"{key}Q{b}"))
                att.k.register_forward_hook(keep(f"{key}K{b}"))
                att.o.register_forward_hook(keep(f"{key}Out{b}"))
            ff = block.layer[-1].DenseReluDense
            ff.wi.register_forward_hook(keep(f"{side}Wide{b}"))
            ff.wo.register_forward_hook(keep(f"{side}Mlp{b}"))
            block.register_forward_hook(keep(f"{side}Block{b}"))
    model.lm_head.register_forward_pre_hook(lambda m, a: seen.__setitem__("final", a[0][0]))
    size = np32(table.abs().mean(0))
    calm = [i for i in range(D) if size[i] < np.median(size) * 1.5]
    dims = [calm[int(i)] for i in np.linspace(3, len(calm) - 4, DIMS)]

    runs = []
    for r, (title, text) in enumerate(RUNS):
        ids = tk.encode(text).ids
        written = write(text)
        read = written[:-1]
        out = model(input_ids=torch.tensor([ids]), decoder_input_ids=torch.tensor([read]), output_attentions=True)
        n, t = len(ids), len(read)
        arrays, refs = {}, {}
        for key, rows, cols in (("encSelf", n, n), ("decSelf", t, t), ("decCross", t, n)):
            heads = lambda x, c: np.stack([np32(seen[f"{key}{x}{b}"]).reshape(c, H, hd).transpose(1, 0, 2) for b in range(L)])
            q, k = heads("Q", rows), heads("K", cols)
            for b in range(L):
                arrays[f"{key}Q{b}"], arrays[f"{key}K{b}"] = u16(q[b]), u16(k[b])
        refs["encSelf"] = u16(np.stack([np32(a[0]) for a in out.encoder_attentions]))
        refs["decSelf"] = u16(np.stack([np32(a[0]) for a in out.decoder_attentions]))
        refs["decCross"] = u16(np.stack([np32(a[0]) for a in out.cross_attentions]))
        for side in ("enc", "dec"):
            pick = lambda key: np.stack([np32(seen[f"{side}{key}{b}"][:, dims]) for b in range(L)])
            wide = torch.stack([seen[f"{side}Wide{b}"] for b in range(L)])
            top = wide.topk(6, -1)
            arrays |= {f"{side}Pre": pick("Pre"), f"{side}SelfOut": pick("SelfOut"), f"{side}Mlp": pick("Mlp"), f"{side}Block": pick("Block"),
                       f"{side}Active": np32((wide > 0).sum(-1)).astype(np.uint16), f"{side}Nid": top.indices.numpy().astype(np.uint16), f"{side}Nout": np32(top.values)}
        arrays["decCrossOut"] = np.stack([np32(seen[f"decCrossOut{b}"][:, dims]) for b in range(L)])
        steps, orders, counts, tops = [], [], [], []
        for i in range(t):
            score = np32(out.logits[0, i])
            order, count, lo, hi = rest_bins(score, KEEP)
            orders.append(order), counts.append(count), tops.append(score[order])
            steps.append(dict(names=[name(int(j)) for j in order[:SHOWN]], lo=lo, hi=hi, soft=np32(out.logits[0, i].double().softmax(-1))[order[:3]].tolist()))
        lists = sorted({int(j) for o in orders for j in o[:6]})
        packed, scale = by_column(np32(table[lists]))
        arrays |= dict(final=np32(seen["final"]), lists=packed, listScale=scale, which=np.array([[lists.index(int(j)) for j in o[:6]] for o in orders], np.uint16), scores=np.stack(tops), bins=np.stack(counts))
        write_pack("t5", f"r{r}", arrays, dict(title=title, text=text, src=[name(i) for i in ids], srcIds=ids, tgt=[name(i) for i in written], out=say(written), steps=steps))
        write_pack("t5", f"check{r}", refs, {})
        runs.append(dict(title=title, text=text, out=say(written)))
        print(n, t, repr(text), "->", repr(say(written)))

    tasks = [dict(prefix=p, text=x, out=say(write(p + x))) for p, x in PREFIXES]
    # No distances: every bucket set to 0 in the encoder, in the decoder, or in both.
    old = enc_bias.weight.clone(), dec_bias.weight.clone()
    blind = []
    for _, text in RUNS:
        row = {}
        for key, (e, d) in dict(enc=(0, 1), dec=(1, 0), both=(0, 0)).items():
            enc_bias.weight.copy_(old[0] * e), dec_bias.weight.copy_(old[1] * d)
            ids = write(text, 24)
            row[key] = say(ids) + ("" if ids[-1] == 1 else " …")
        blind.append(row)
    enc_bias.weight.copy_(old[0]), dec_bias.weight.copy_(old[1])
    assert say(write(RUNS[0][1])) == runs[0]["out"]
    for x in tasks:
        print("  ", x)
    for x in blind:
        print("  ", x)
    write_pack("t5", "model", {"encBias": np32(old[0]).T, "decBias": np32(old[1]).T}, dict(
        runs=runs, tasks=tasks, blind=blind, layers=L, heads=H, width=D, headSize=hd, wide=cfg.d_ff, vocab=cfg.vocab_size, buckets=cfg.relative_attention_num_buckets, far=cfg.relative_attention_max_distance,
        params=sum(p.numel() for p in model.parameters()), tableParams=table.numel(), encParams=sum(p.numel() for p in model.encoder.block.parameters()), decParams=sum(p.numel() for p in model.decoder.block.parameters()), torch=torch.__version__))


if __name__ == "__main__":
    main()
