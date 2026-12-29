"""SmolLM2-135M, a small open model with the Llama design (not Meta's), for the Explainers.

Run: HF_HUB_OFFLINE=1 python tools/explainers/llama.py
Reference: Hugging Face `transformers` (LlamaForCausalLM), local files only.
Queries and keys are saved before they are turned: the page turns them itself.
"""
import numpy as np
import torch

from common import write_pack
from gpt2 import KEEP, MODELS, SHOWN, by_column, np32, rest_bins, tokenizer, u16

SENTENCES = ["The red bike and the blue bike. The red", "My umbrella was broken, so I bought a new", "When it rains, the streets get", "To bake bread you need flour, water, salt and"]
NEW = 5
DIMS = 16


@torch.no_grad()
def main() -> None:
    from transformers import AutoModelForCausalLM

    tk = tokenizer("llama")
    model = AutoModelForCausalLM.from_pretrained(MODELS / "llama", attn_implementation="eager", dtype=torch.float32).eval()
    cfg = model.config
    L, H, G, D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size
    hd = D // H
    core = model.model
    table = core.embed_tokens.weight
    assert model.lm_head.weight is table
    name = lambda i: tk.decode([i], skip_special_tokens=False)
    seen: dict = {}
    keep = lambda key: lambda m, a, o: seen.__setitem__(key, (o[0] if isinstance(o, tuple) else o)[0])
    for b, block in enumerate(core.layers):
        block.register_forward_pre_hook(lambda m, a, k={}, b=b: seen.__setitem__(f"pre{b}", a[0][0]))
        block.self_attn.q_proj.register_forward_hook(keep(f"q{b}"))
        block.self_attn.k_proj.register_forward_hook(keep(f"k{b}"))
        block.self_attn.register_forward_hook(keep(f"att{b}"))
        block.mlp.register_forward_hook(keep(f"mlp{b}"))
        block.mlp.gate_proj.register_forward_hook(keep(f"gate{b}"))
        block.mlp.up_proj.register_forward_hook(keep(f"up{b}"))
        block.input_layernorm.register_forward_hook(keep(f"n1{b}"))
        block.post_attention_layernorm.register_forward_hook(keep(f"n2{b}"))
    core.norm.register_forward_hook(keep("final"))

    def run(ids, at=None, attn=False):
        """`at`: the place of every piece, 0, 1, 2 ... unless given."""
        seen.clear()
        at = None if at is None else torch.tensor([at])
        return model(torch.tensor([ids]), position_ids=at, output_attentions=attn, use_cache=False)

    def write(ids, place=None, new=8):
        ids = list(ids)
        for _ in range(new):
            ids.append(int(run(ids, place and [place(i) for i in range(len(ids))]).logits[0, -1].argmax()))
        return ids

    size = np32(table.abs().mean(0))
    calm = [i for i in range(D) if size[i] < np.median(size) * 1.5]
    dims = [calm[int(i)] for i in np.linspace(3, len(calm) - 4, DIMS)]
    info = []
    for s, text in enumerate(SENTENCES):
        prompt = tk.encode(text).ids
        P = len(prompt)
        ids = write(prompt, new=NEW)
        N = len(ids)
        out = run(ids, attn=True)
        last = np32(seen["final"][P - 1:])  # before the hook runs again below
        every = lambda f: np.stack([np32(f(b)) for b in range(L)])
        rms = lambda x: (x.pow(2).mean(-1) + cfg.rms_norm_eps).sqrt()
        q = every(lambda b: seen[f"q{b}"].reshape(N, H, hd).transpose(0, 1))
        k = every(lambda b: seen[f"k{b}"].reshape(N, G, hd).transpose(0, 1))
        inner = [torch.nn.functional.silu(seen[f"gate{b}"]) * seen[f"up{b}"] for b in range(L)]
        top = [x.abs().topk(6, -1).indices for x in inner]
        arrays = dict(
            pre=every(lambda b: seen[f"pre{b}"][:, dims]), att=every(lambda b: seen[f"att{b}"][:, dims]), mlp=every(lambda b: seen[f"mlp{b}"][:, dims]),
            rms1=every(lambda b: rms(seen[f"pre{b}"])), rms2=every(lambda b: rms(seen[f"pre{b}"] + seen[f"att{b}"])),
            nid=np.stack([t.numpy() for t in top]).astype(np.uint16), gate=every(lambda b: seen[f"gate{b}"].gather(-1, top[b])), up=every(lambda b: seen[f"up{b}"].gather(-1, top[b])))
        norms = dict(n1=every(lambda b: seen[f"n1{b}"][:, dims]), n2=every(lambda b: seen[f"n2{b}"][:, dims]), inner=every(lambda b: inner[b].gather(-1, top[b])))
        for b in range(L):
            arrays[f"q{b}"], arrays[f"k{b}"] = u16(q[b]), u16(k[b])
        steps, tops, counts, orders = [], [], [], []
        for t in range(P - 1, N):
            score = np32(out.logits[0, t])
            order, count, lo, hi = rest_bins(score, KEEP)
            lens = []
            for b in range(L):
                y = score if b == L - 1 else np32(model.lm_head(core.norm(seen[f"pre{b + 1}"][t])))
                p = np32(torch.tensor(y).softmax(-1))
                lens.append([name(int(y.argmax())), round(float(p.max()), 5), round(float(p[order[0]]), 5)])
            steps.append(dict(len=t + 1, names=[name(int(i)) for i in order[:SHOWN]], lo=lo, hi=hi, soft=np32(out.logits[0, t].double().softmax(-1))[order[:3]].tolist(), lens=lens))
            tops.append(score[order]), counts.append(count), orders.append(order)
        arrays["final"] = last
        lists = sorted({int(i) for o in orders for i in o[:6]})
        packed, scale = by_column(np32(table[lists]))
        arrays |= dict(lists=packed, listScale=scale, which=np.array([[lists.index(int(i)) for i in o[:6]] for o in orders], np.uint16), scores=np.stack(tops), bins=np.stack(counts))
        shares = np.stack([np32(a[0]) for a in out.attentions])
        # The places changed: all later by 1,000, or all the same, so that nothing is turned.
        turn = {}
        for key, place in dict(as_is=None, later=lambda i: i + 1000, none=lambda i: 0).items():
            p = run(prompt, place and [place(i) for i in range(P)]).logits[0, -1].double().softmax(-1)
            best = p.topk(5)
            turn[key] = dict(out=tk.decode(write(prompt, place, 10)[P:]), best=[[name(int(i)), float(v)] for v, i in zip(*best)])
        print(repr(text), "->", repr(tk.decode(ids[P:])))
        for key, v in turn.items():
            print("   ", key, repr(v["out"]), [(n, round(x, 3)) for n, x in v["best"][:3]])
        back = [[float(np.mean([shares[b, h, t, t - 1] for t in range(2, N)])) for h in range(H)] for b in range(L)]
        print("    one back:", [(b + 1, h + 1, round(back[b][h], 2)) for b, h in sorted(np.ndindex(L, H), key=lambda x: -back[x[0]][x[1]])[:3]])
        if s == 0:
            r = P - 1
            # What followed an earlier copy of the last piece.
            goal = [j + 1 for j in range(r) if ids[j] == ids[r]]
            print("    ", [name(i) for i in ids], "copies then", goal, [(b + 1, h + 1, round(float(shares[b, h, r, goal[0]]), 2)) for b, h in sorted(np.ndindex(L, H), key=lambda x: -shares[x[0], x[1], r, goal[0]])[:6]])
        print("    lens", [(i + 1, x[0], round(x[1], 2)) for i, x in enumerate(steps[0]["lens"])][::3])
        write_pack("llama", f"s{s}", arrays, dict(text=text, prompt=P, new=NEW, ids=ids, names=[name(i) for i in ids], steps=steps, turn=turn))
        write_pack("llama", f"check{s}", {"share": u16(shares), **norms}, {})
        info.append(dict(text=text))
    a, m = core.layers[0].self_attn, core.layers[0].mlp
    n = lambda *x: sum(p.numel() for y in x for p in y.parameters())
    write_pack("llama", "model", dict(w1=np.stack([np32(x.input_layernorm.weight[dims]) for x in core.layers]), w2=np.stack([np32(x.post_attention_layernorm.weight[dims]) for x in core.layers])), dict(
        sentences=info, layers=L, heads=H, groups=G, width=D, headSize=hd, wide=cfg.intermediate_size, vocab=cfg.vocab_size, context=cfg.max_position_embeddings, theta=cfg.rope_parameters["rope_theta"],
        params=n(model), tableParams=table.numel(), layerParams=n(core.layers[0]), qParams=n(a.q_proj), kParams=n(a.k_proj), vParams=n(a.v_proj), oParams=n(a.o_proj), mlpParams=n(m), torch=torch.__version__))


if __name__ == "__main__":
    main()
