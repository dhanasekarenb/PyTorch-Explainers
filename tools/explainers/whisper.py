"""Whisper tiny for the Explainers: two recordings of speech, from sound to text.

Run: HF_HUB_OFFLINE=1 python tools/explainers/whisper.py
Reference: Hugging Face `transformers`, local files only. Sounds: see `Credit` on the page.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from common import write_pack
from gpt2 import KEEP, MODELS, SHOWN, by_column, np32, rest_bins, tokenizer, u16
from tacotron2 import SOUNDS, read_wav, write_wav

SPEECH = [("voices", "speech-voices.wav", "I had that curiosity beside me at this moment"),
          ("libri", "speech-librispeech.wav", "I really was very much afraid of showing him how much shocked I was at some parts of what he said")]
GROUP = 8  # encoder attention is saved for groups of 8 steps
DIMS, CHANNELS, UNIT = 16, 24, 7
NOISE = [20, 5, 0, -5]  # decibels of speech above noise


def walk(cost: np.ndarray) -> np.ndarray:
    """Dynamic time warping: the cheapest way through tokens × steps that never goes back. Returns the first step of every token."""
    n, m = cost.shape
    total = np.full((n + 1, m + 1), np.inf)
    total[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            total[i, j] = cost[i - 1, j - 1] + min(total[i - 1, j - 1], total[i - 1, j], total[i, j - 1])
    i, j, first = n, m, np.zeros(n, int)
    while i > 0 and j > 0:
        first[i - 1] = j - 1
        i, j = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda x: total[x])
    return first


@torch.no_grad()
def main() -> None:
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

    tk = tokenizer("whisper")
    model = WhisperForConditionalGeneration.from_pretrained(MODELS / "whisper", attn_implementation="eager", dtype=torch.float32).eval()
    listen = WhisperFeatureExtractor.from_pretrained(MODELS / "whisper")
    gen = json.loads((MODELS / "whisper" / "generation_config.json").read_text())
    cfg, enc, dec = model.config, model.model.encoder, model.model.decoder
    L, H, D = cfg.decoder_layers, cfg.decoder_attention_heads, cfg.d_model
    hd = D // H
    table = dec.embed_tokens.weight
    says = {50257: "end", 50258: "start", 50259: "English", 50359: "write", 50363: "no times"}
    name = lambda i: says.get(int(i), tk.decode([int(i)], skip_special_tokens=False))
    START = [50258, 50259, 50359, 50363]
    seen, off = {}, {}
    keep = lambda key: lambda m, a, o: seen.__setitem__(key, (o[0] if isinstance(o, tuple) else o)[0])
    enc.conv1.register_forward_hook(keep("conv1"))
    enc.conv2.register_forward_hook(keep("conv2"))
    for b in range(L):
        enc.layers[b].register_forward_hook(keep(f"enc{b}"))
        x = dec.layers[b]
        x.register_forward_pre_hook(lambda m, a, k={}, b=b: seen.__setitem__(f"pre{b}", a[0][0]))
        for part, at in (("s", x.self_attn), ("c", x.encoder_attn)):
            at.q_proj.register_forward_hook(keep(f"{part}q{b}"))
            at.k_proj.register_forward_hook(keep(f"{part}k{b}"))
            at.register_forward_hook(keep(f"{part}out{b}"))
        x.fc2.register_forward_hook(keep(f"mlp{b}"))
        x.register_forward_hook(keep(f"out{b}"))

        def cut(m, a, b=b):
            if b not in off:
                return None
            y = a[0].clone()
            y[..., off[b] * hd : (off[b] + 1) * hd] = 0
            return (y,)

        x.encoder_attn.out_proj.register_forward_pre_hook(cut)
    dec.layer_norm.register_forward_hook(keep("final"))
    ears = lambda x: listen(x, sampling_rate=16000, return_tensors="pt").input_features
    say = lambda ids: tk.decode([i for i in ids if i < 50257]).strip()

    def write(feat, most=60):
        """The best piece each time. The pieces that Whisper's own settings forbid are left out."""
        heard, ids = model.model.encoder(feat), list(START)
        while len(ids) < most:
            y = model(encoder_outputs=heard, decoder_input_ids=torch.tensor([ids])).logits[0, -1].clone()
            y[gen["suppress_tokens"]] = -torch.inf
            if len(ids) == len(START):
                y[gen["begin_suppress_tokens"]] = -torch.inf
            ids.append(int(y.argmax()))
            if ids[-1] == 50257:
                break
        return ids

    runs = []
    rng = np.random.default_rng(0)
    size = np32(dec.embed_positions.weight.abs().mean(0) + table.abs().mean(0))
    calm = [i for i in range(D) if size[i] < np.median(size) * 1.5]
    dims = [calm[int(i)] for i in np.linspace(3, len(calm) - 4, DIMS)]
    for key, file, truth in SPEECH:
        rate, x = read_wav(SOUNDS / file)
        assert rate == 16000
        x = write_wav(f"whisper/{key}.wav", rate, np.clip(x[0], -1, 32767 / 32768))
        x = x.reshape(-1)
        feat = ears(x)
        ids = write(feat)
        read = ids[:-1]
        out = model(input_features=feat, decoder_input_ids=torch.tensor([read]), output_attentions=True)
        T, N = len(read), int(np.ceil(len(x) / 320))
        arrays = dict(mel=u16(np32(feat[0][:, : 2 * N + 2])), conv1=np32(seen["conv1"][UNIT, : 2 * N]), conv2=np32(F.gelu(seen["conv2"])[np.linspace(4, D - 5, CHANNELS).astype(int), :N]))
        calmest = [seen[f"enc{b}"][:N] for b in range(L)]
        pick = []
        for y in calmest:  # channels that are not far larger than all others, each brought to the same spread
            s = np32(y.std(0))
            ok = np.where(s < np.median(s) * 2)[0]
            z = np32(y[:, ok[np.linspace(2, len(ok) - 3, CHANNELS).astype(int)]].T)
            pick.append((z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True))
        arrays["enc"] = np.stack(pick).astype(np.float32)
        P = -(-N // GROUP)
        near = np.zeros((L, H, P, P), np.float32)
        for b, a in enumerate(out.encoder_attentions):
            a = np32(a[0][:, :N, :N])
            a = np.pad(a, ((0, 0), (0, 0), (0, P * GROUP - N))).reshape(H, N, P, GROUP).sum(-1)
            for g in range(P):
                near[b, :, g] = a[:, g * GROUP : (g + 1) * GROUP].mean(1)
        arrays["near"] = near
        split = lambda k, n: np.stack([np32(seen[f"{k}{b}"][:n].reshape(n, H, hd).transpose(0, 1)) for b in range(L)])
        q, k, sq, sk = split("cq", T), split("ck", 1500), split("sq", T), split("sk", T)
        full = q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2) / hd**0.5
        late = torch.logsumexp(torch.tensor(full[..., N:]), -1).numpy()
        arrays |= dict(cq=u16(q), ck=u16(k[:, :, :N]), sq=u16(sq), sk=u16(sk), late=late.astype(np.float32))
        for n, w in dict(pre="pre", self="sout", cross="cout", mlp="mlp").items():
            arrays[n] = np.stack([np32(seen[f"{w}{b}"][:, dims]) for b in range(L)])
        gap = max(float(np.abs(arrays["pre"][b] + arrays["self"][b] + arrays["cross"][b] + arrays["mlp"][b] - np32(seen[f"out{b}"][:, dims])).max()) for b in range(L))
        assert gap < 1e-3, gap
        steps, tops, counts, orders = [], [], [], []
        for t in range(len(START) - 1, T):
            score = np32(out.logits[0, t])
            order, count, lo, hi = rest_bins(score, KEEP)
            steps.append(dict(names=[name(i) for i in order[:SHOWN]], lo=lo, hi=hi, soft=np32(out.logits[0, t].double().softmax(-1))[order[:3]].tolist(), took=int(np.where(order == ids[t + 1])[0][0])))
            tops.append(score[order]), counts.append(count), orders.append(order)
        lists = sorted({int(j) for o in orders for j in o[:6]})
        packed, scale = by_column(np32(table[lists]))
        arrays |= dict(final=np32(seen["final"][len(START) - 1 :]), lists=packed, listScale=scale, which=np.array([[lists.index(int(j)) for j in o[:6]] for o in orders], np.uint16), scores=np.stack(tops), bins=np.stack(counts))
        cross = np.stack([np32(a[0]) for a in out.cross_attentions])
        # When was each piece said? The heads that OpenAI marked for this, brought to one scale, then the best way through.
        marks = np.stack([cross[b, h, len(START) - 1 :, :N] for b, h in gen["alignment_heads"]])
        marks = (marks - marks.mean(1, keepdims=True)) / (marks.std(1, keepdims=True) + 1e-9)
        first = walk(-marks.mean(0)).tolist()
        base = out.logits[0].softmax(-1)
        right = lambda p: float(np.mean([float(p[t, ids[t + 1]]) for t in range(len(START) - 1, T)]))
        heads, texts = np.zeros((L, H), np.float32), []
        for b in range(L):
            for h in range(H):
                off[b] = h
                heads[b, h] = right(model(input_features=feat, decoder_input_ids=torch.tensor([read])).logits[0].softmax(-1))
                texts.append(say(write(feat)))
                off.clear()
        noise = []
        for db in NOISE:
            y = x + rng.standard_normal(len(x)) * np.sqrt((x**2).mean() / 10 ** (db / 10))
            y = write_wav(f"whisper/{key}-{db}.wav", rate, y / max(1, np.abs(y).max() * 1.001)).reshape(-1)
            noise.append(dict(db=db, file=f"whisper/{key}-{db}.wav", text=say(write(ears(y)))))
        strong = sorted(((float(cross[b, h, len(START) - 1 :, :N].max(-1).mean()), b + 1, h + 1) for b in range(L) for h in range(H)), reverse=True)[:6]
        print(key, T, N, repr(say(ids)), "\n  strong", strong, "\n  base", round(right(base), 3), "\n", heads.round(3), "\n", [t for t in set(texts)], "\n", *[(n["db"], n["text"]) for n in noise])
        print("  first", [(name(ids[len(START) + i]), round(f * 0.02, 2)) for i, f in enumerate(first)], [s["took"] for s in steps])
        write_pack("whisper", key, {**arrays, "heads": heads}, dict(
            key=key, file=f"whisper/{key}.wav", truth=truth, text=say(ids), ids=ids, names=[name(i) for i in ids], start=len(START), steps=steps, frames=N, seconds=len(x) / rate, groups=P,
            top=float(feat.max()), first=first, base=right(base), texts=texts, noise=noise))
        write_pack("whisper", f"check-{key}", dict(cross=u16(cross[:, :, :, :N]), self=u16(np.stack([np32(a[0]) for a in out.decoder_attentions]))), {})
        runs.append(dict(key=key, text=say(ids)))
    quiet = {}
    for n, y in dict(silence=np.zeros(48000, np.float32), hiss=(rng.standard_normal(48000) * 0.05).astype(np.float32)).items():
        quiet[n] = say(write(ears(y)))
    print(quiet)
    n = lambda m: sum(p.numel() for p in m.parameters())
    write_pack("whisper", "model", dict(w=np32(enc.conv1.weight[UNIT])), dict(
        runs=runs, quiet=quiet, bias=float(enc.conv1.bias[UNIT]), unit=UNIT + 1, layers=L, heads=H, width=D, headSize=hd, wide=cfg.decoder_ffn_dim, vocab=cfg.vocab_size, marks=gen["alignment_heads"], group=GROUP, bands=cfg.num_mel_bins,
        params=n(model), encParams=n(enc), decParams=n(dec), convParams=n(enc.conv1) + n(enc.conv2), tableParams=table.numel(), torch=torch.__version__))


if __name__ == "__main__":
    main()
