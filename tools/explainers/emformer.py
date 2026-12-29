"""Record the Emformer encoder of torchaudio's EMFORMER_RNNT_BASE_LIBRISPEECH: hearing in short pieces.

Uses the same weights as rnnt.py. The other ways of hearing (a shorter or longer past, no looking ahead, everything at once)
only change which moments attention may use. The model was not trained that way.
"""
import resource

import torch

from common import quantize, write_pack
from rnnt import BLANK, HOP, MELS, RIGHT, STRIDE, features, greedy, hear, livelies, load, spell
from tacotron2 import SOUNDS, read_wav, write_wav
from wav2vec2 import CLIPS, RATE

BACK = (0, 2, 5, 10, 15, 20, 25, 30, 60)
ID, SEG, AHEAD, LEFT, HEADS, LAYERS, OPEN = "emformer", 4, 1, 30, 8, 20, 7
WINDOW = LEFT + SEG + AHEAD


def window(way):
    """The mask of torchaudio with a part of the view closed or opened. True means blocked. Columns: look-ahead copies, then the steps."""

    def mask(utterance):
        T = utterance.size(0)
        S = -(-T // SEG)
        seg = torch.cat([torch.arange(S), torch.arange(T) // SEG])[:, None]  # rows: one look-ahead copy per segment, then the steps
        copy, step = torch.arange(S)[None], torch.arange(T)[None]
        ahead = copy == seg
        back = way if isinstance(way, int) else LEFT  # a number: how many steps of the past stay visible
        near = (step >= seg * SEG - back) & (step < (seg + 1) * SEG)
        if way == "late":  # no looking ahead
            ahead = torch.zeros_like(ahead)
        if way == "all":
            ahead, near = torch.zeros_like(ahead), torch.ones_like(near)
        return ~torch.cat([ahead, near], 1)

    return mask


def run(m, mel, way=None):
    """The encoder with everything that happens inside kept."""
    tr, keep, hooks = m.transcriber.transformer, [dict() for _ in range(LAYERS)], []
    if way is not None:
        tr._gen_attention_mask = window(way)
    for d, l in zip(keep, tr.emformer_layers):
        a = l.attention

        def probs(w, mask, pad, a=a, d=d):
            d["share"] = type(a)._gen_attention_probs(a, w, mask, pad)
            return d["share"]

        a._gen_attention_probs = probs
        hooks += [
            a.emb_to_query.register_forward_hook(lambda _m, _i, o, d=d: d.update(q=o[:, 0])),
            a.emb_to_key_value.register_forward_hook(lambda _m, _i, o, d=d: d.update(k=o[:, 0, : o.shape[2] // 2])),
            a.out_proj.register_forward_hook(lambda _m, _i, o, d=d: d.update(att=o[:, 0])),
            l.pos_ff.register_forward_hook(lambda _m, _i, o, d=d: d.update(ff=o[:, 0])),
            l.layer_norm_output.register_forward_hook(lambda _m, i, o, d=d: d.update(sum=i[0][:, 0], out=o[:, 0])),
        ]
    first = []
    hooks.append(m.transcriber.time_reduction.register_forward_hook(lambda _m, _i, o: first.append(o[0][0])))
    enc = hear(m, mel)
    [h.remove() for h in hooks]
    for l in tr.emformer_layers:
        del l.attention._gen_attention_probs
    if way is not None:
        del tr._gen_attention_mask
    return enc, first[0][: len(enc)], keep


def piecewise(m, mel):
    """The same recording the way it runs live: 160 ms at a time, with 40 ms of the future, and a stored past."""
    mel = torch.nn.functional.pad(mel, (0, 0, 0, RIGHT + SEG * STRIDE))
    state, out = None, []
    n = -(-(len(mel) - RIGHT - SEG * STRIDE) // (SEG * STRIDE))
    for s in range(n):
        x = mel[s * SEG * STRIDE : (s + 1) * SEG * STRIDE + RIGHT]
        y, _, state = m.transcribe_streaming(x[None], torch.tensor([len(x)]), state)
        out.append(y[0])
    return torch.cat(out)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    q16 = lambda t: quantize(t.numpy(), symmetric=True, bits=16)
    m, words = load()
    size = lambda x: sum(p.numel() for p in x.parameters())
    got, meta = {}, {"rate": RATE, "hop": HOP * STRIDE, "segment": SEG, "ahead": AHEAD, "left": LEFT, "heads": HEADS, "layers": LAYERS, "clips": [], "torch": torch.__version__.split('+')[0],
                     "params": {"all": size(m), "encoder": size(m.transcriber)}}
    for c, sec in zip(CLIPS, (3.4, 7.04)):
        x = read_wav(SOUNDS / c["file"])[1][:1, : round(sec * RATE)]
        T = x.shape[1] // (HOP * STRIDE * SEG) * SEG  # whole segments
        x = torch.tensor(write_wav(f"{ID}/{c['id']}.wav", RATE, x[:, : T * HOP * STRIDE]))[0]
        mel = features(x)[: T * STRIDE]
        enc, first, keep = run(m, mel)
        assert torch.allclose(enc, hear(m, mel))
        live = piecewise(m, mel)
        tokens, path, _ = greedy(m, enc)
        ways = {"live": spell(words, greedy(m, live)[0])}
        for way in (*BACK, "late", "all"):
            e, _, k = run(m, mel, way)
            if isinstance(way, int):  # the view really is as long as it says
                assert (k[0]["share"][0, -1, T // SEG :] > 0).sum() == min(T, way + SEG), way
            ways[str(way)] = spell(words, greedy(m, e)[0])
        assert ways[str(LEFT)] == ways["live"] == spell(words, tokens)
        got[c["id"]] = dict(mel=mel, enc=enc, first=first, keep=keep, all=k[OPEN]["share"][:, T // SEG :, T // SEG :].mean(0), T=T)
        meta["clips"].append({"id": c["id"], "words": c["words"], "steps": T, "seconds": T * HOP * STRIDE / RATE, "text": spell(words, tokens), "ways": ways, "off": (enc - live[:T]).abs().max().item(),
                              "said": [[t, words[k]] for t, _, k in path if k != BLANK]})
        print(c["id"], T, "steps; live differs by at most", (enc - live[:T]).abs().max().item(), *(f"{k}: {v}" for k, v in ways.items()), sep="\n  ")
    # Numbers that move with the sound in every layer, as in wav2vec2.py.
    score = 0
    for g in got.values():
        for d in g["keep"]:
            o = d["out"][g["T"] // SEG :]
            sd = o.std(0)
            score = score + torch.where(o.mean(0).abs() > 3 * sd, 0, sd / sd.mean()).clamp(max=3)
    dims = sorted(score.topk(10).indices.tolist())
    outs = livelies(torch.cat([g["enc"] for g in got.values()]))
    norms = [l.layer_norm_output for l in m.transcriber.transformer.emformer_layers]
    for k, g in got.items():
        T, S = g["T"], g["T"] // SEG
        all_ = lambda n: torch.stack([d[n][S:, dims].T for d in g["keep"]]).numpy()
        seg = torch.arange(T)[:, None] // SEG
        cols = seg * SEG - LEFT + torch.arange(LEFT + SEG)[None]  # the window of every step; before the start there is nothing
        share = []
        for d in g["keep"]:
            sh = d["share"]
            steps = torch.where(cols >= 0, sh[:, S:, S:].gather(2, cols.clamp(min=0)[None].expand(HEADS, -1, -1)), 0)
            share.append(torch.cat([steps, sh[:, S:, :S].gather(2, seg[None].expand(HEADS, -1, -1))], 2))
            assert (share[-1].sum(-1) - 1).abs().max() < 1e-4
        d = g["keep"][OPEN]
        z = [d_["sum"][S:] for d_ in g["keep"]]
        write_pack(ID, k, {
            "mel": quantize(g["mel"].T.numpy()), "first": g["first"][:, dims].T.numpy(), "att": all_("att"), "ff": all_("ff"), "out": all_("out"),
            "stats": torch.stack([torch.stack([v.mean(1), (v.var(1, unbiased=False) + 1e-5).sqrt()]) for v in z]).numpy(),
            "share": quantize(torch.stack(share).numpy()), "near": q16(share[OPEN]), "all": quantize(g["all"].numpy()), "q": q16(d["q"][S:]), "k": q16(d["k"]), "enc": q16(g["enc"][:, outs].T),
            "ref.share": share[OPEN][:, ::20].numpy()}, {})
    write_pack(ID, "model", {"g": torch.stack([n.weight[dims] for n in norms]).numpy(), "b": torch.stack([n.bias[dims] for n in norms]).numpy()}, {**meta, "open": OPEN, "back": BACK, "dims": dims, "outs": outs})
    print("peak MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
