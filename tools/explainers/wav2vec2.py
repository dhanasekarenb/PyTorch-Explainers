"""Record torchaudio's Wav2Vec2 speech reader (WAV2VEC2_ASR_BASE_960H) on two short recordings.

hubert.py imports `load`, `clips`, `front` and `blocks`: HuBERT has the same layers.
"""
import torch
from torchaudio.pipelines._wav2vec2 import utils

from common import quantize, write_pack
from tacotron2 import HUB, SOUNDS, need, read_wav, write_wav

RATE, HOP, SECONDS, ROWS = 16000, 320, 3.4, 10
CLIPS = [
    {"id": "voices", "file": "speech-voices.wav", "words": "I had that curiosity beside me at this moment"},
    {"id": "libri", "file": "speech-librispeech.wav", "words": "I really was very much afraid of showing him"},
]


def load(bundle):
    """The published weights, without going near the internet."""
    sd = torch.load(need(HUB / "checkpoints" / bundle._path), weights_only=True)
    if hasattr(bundle, "_remove_aux_axis"):
        utils._remove_aux_axes(sd, bundle._remove_aux_axis)
    m = utils._get_model(bundle._model_type, bundle._params)
    m.load_state_dict(sd)
    return m.eval()


def clips(folder):
    """The first 3.4 seconds of each recording, saved in 16 bits; the model hears exactly the saved samples."""
    out = {}
    for c in CLIPS:
        rate, x = read_wav(SOUNDS / c["file"])
        assert rate == RATE
        x = x[:1, : int(SECONDS * RATE)]
        assert x.shape[1] == SECONDS * RATE
        out[c["id"]] = torch.tensor(write_wav(f"{folder}/{c['id']}.wav", RATE, x))
    return out


def q16(t):
    return quantize(t.detach().numpy(), symmetric=True, bits=16)


def norm_parts(ln, x):
    """Mean and spread a layer norm divides by, per moment."""
    return x.mean(-1), (x.var(-1, unbiased=False) + ln.eps).sqrt()


@torch.no_grad()
def front(m, xs):
    """The seven convolutions, for ten channels per layer. Each layer shows the channels that matter most to the next one."""
    convs = m.feature_extractor.conv_layers
    raw, out = {}, {}
    for k, x in xs.items():
        h, raw[k], out[k] = x[:, None], [], []
        for c in convs:
            r = c.conv(h)
            h = torch.nn.functional.gelu(c.layer_norm(r) if c.layer_norm is not None else r)
            raw[k].append(r[0])
            out[k].append(h[0])
    spread = sum(o[6].std(1) for o in out.values())
    chosen = [None] * 6 + [sorted(spread.topk(ROWS).indices.tolist())]
    for i in range(5, -1, -1):
        reach = convs[i + 1].conv.weight[chosen[i + 1]].abs().sum(2).sum(0)
        score = reach * sum(o[i].std(1) for o in out.values())
        chosen[i] = sorted(score.topk(ROWS).indices.tolist())
    model = {}
    for i, c in enumerate(convs):
        w = c.conv.weight[chosen[i]]
        model[f"conv{i}.w"] = (w if i == 0 else w[:, chosen[i - 1]]).numpy()
    gn = convs[0].layer_norm
    model["gn.w"], model["gn.b"] = gn.weight[chosen[0]].numpy(), gn.bias[chosen[0]].numpy()
    per = {}
    for k in xs:
        # The first layer's values are tiny and are stretched afterwards, so 16 bits would show in the sums.
        a = per[k] = {"conv0": raw[k][0][chosen[0]].numpy()} | {f"conv{i}": q16(raw[k][i][chosen[i]]) for i in range(1, 7)}
        r = raw[k][0][chosen[0]]
        a["gn.mean"], a["gn.std"] = r.mean(1).numpy(), (r.var(1, unbiased=False) + gn.eps).sqrt().numpy()
        # For check.mjs: what the ten drawn inputs give together, and the finished value, at a few moments.
        for i in range(7):
            t = torch.linspace(0, raw[k][i].shape[1] - 1, 7).long()
            c = convs[i].conv
            src = xs[k] if i == 0 else out[k][i - 1][chosen[i - 1]]
            win = src.unfold(1, c.kernel_size[0], c.stride[0])[:, t]
            a[f"ref.part{i}"] = torch.einsum("oik,itk->ot", torch.tensor(model[f"conv{i}.w"]), win).numpy()
            a[f"ref.out{i}"] = out[k][i][chosen[i]][:, t].numpy()
    meta = {"channels": chosen, "kernels": [c.conv.kernel_size[0] for c in convs], "strides": [c.conv.stride[0] for c in convs],
            "lengths": [r.shape[1] for r in raw[k]], "width": convs[0].conv.out_channels}
    return model, per, meta


@torch.no_grad()
def blocks(m, xs):
    """Every transformer block: ten of the 768 numbers through each sum, and the average attention of the 12 heads."""
    enc, tr, runs = m.encoder, m.encoder.transformer, {}
    for k, x in xs.items():
        feat = m.feature_extractor(x, None)[0]
        p = enc.feature_projection(feat)
        pos = tr.pos_conv_embed(p)
        # torchaudio builds the base models with the extra layer norm before block 1, and none after block 12.
        assert tr.layer_norm_first
        h = tr.layer_norm(p + pos)
        r = {"p": p[0], "pos": pos[0], "in": h[0], "s0": norm_parts(tr.layer_norm, (p + pos)[0]), "layers": []}
        T = h.shape[1]
        for l in tr.layers:
            a = l.attention
            q, key = (f(h).view(T, 12, 64).transpose(0, 1) for f in (a.q_proj, a.k_proj))
            att = a(h)[0]
            y = h + att
            n = l.layer_norm(y)
            ff = l.feed_forward(n)
            z = n + ff
            h = l.final_layer_norm(z)
            r["layers"].append({"q": q, "k": key, "share": (q @ key.transpose(1, 2) / 8).softmax(-1), "att": att[0], "ff": ff[0], "out": h[0],
                                "s1": norm_parts(l.layer_norm, y[0]), "s2": norm_parts(l.final_layer_norm, z[0])})
        r["last"] = h[0]
        real = enc(feat)[0]
        assert torch.allclose(r["last"], real, atol=2e-3), (r["last"] - real).abs().max()
        runs[k] = r
    # Numbers that move with the sound in every block; a few that hardly move but are huge would hide the rest.
    score = 0
    for r in runs.values():
        for l in r["layers"]:
            sd = l["out"].std(0)
            score = score + torch.where(l["out"].mean(0).abs() > 3 * sd, 0, sd / sd.mean()).clamp(max=3)
    dims = sorted(score.topk(ROWS).indices.tolist())
    model = {f"b{i}.{n}": getattr(l, ln).get_parameter(w)[dims].numpy() for i, l in enumerate(tr.layers)
             for n, ln, w in (("g1", "layer_norm", "weight"), ("b1", "layer_norm", "bias"), ("g2", "final_layer_norm", "weight"), ("b2", "final_layer_norm", "bias"))}
    model |= {"in.g": tr.layer_norm.weight[dims].numpy(), "in.b": tr.layer_norm.bias[dims].numpy()}
    per = {}
    for k, r in runs.items():
        a = per[k] = {n: q16(r[n][:, dims].T) for n in ("p", "pos", "in")}
        a["in.stats"] = torch.stack(r["s0"]).numpy()
        for i, l in enumerate(r["layers"]):
            for n in ("att", "ff", "out"):
                a[f"b{i}.{n}"] = q16(l[n][:, dims].T)
            a[f"b{i}.stats"] = torch.stack([*l["s1"], *l["s2"]]).numpy()
            a[f"b{i}.share"] = quantize(l["share"].mean(0).numpy())
    return model, per, {"dims": dims}, runs


if __name__ == "__main__":
    from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H as B

    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    ID, OPEN = "wav2vec2", 4  # the block whose heads can be opened one by one
    net, labels, xs = load(B), B.get_labels(), clips(ID)
    best = lambda x: net(x)[0][0].argmax(-1).tolist()
    m1, p1, meta1 = front(net, xs)
    m2, p2, meta2, runs = blocks(net, xs)
    hide = {"width": 0.2, "every": 0.1, "runs": {}}
    for c in CLIPS:
        k = c["id"]
        r, a = runs[k], {**p1[k], **p2[k]}
        l = r["layers"][OPEN]
        a["q"], a["k"], a["last"] = q16(l["q"]), q16(l["k"]), q16(r["last"])
        logits = net(xs[k])[0][0]
        a["logits"], a["ref.share"] = logits.numpy(), l["share"][:, ::24].numpy()
        # The experiment: a fifth of a second of silence, moved along the recording.
        hide["runs"][k] = []
        for i in range(int((SECONDS - hide["width"]) / hide["every"] + 1e-6) + 1):
            y = xs[k].clone()
            s = round(i * hide["every"] * RATE)
            y[:, s : s + round(hide["width"] * RATE)] = 0
            hide["runs"][k].append(best(y))
        write_pack(ID, k, a, {"best": best(xs[k])})
    write_pack(ID, "model", {**m1, **m2, "aux.w": net.aux.weight.numpy(), "aux.b": net.aux.bias.numpy()},
        {**meta1, **meta2, "labels": labels, "clips": CLIPS, "seconds": SECONDS, "rate": RATE, "hop": HOP, "open": OPEN, "hide": hide,
         "params": sum(p.numel() for p in net.parameters()), "frontParams": sum(p.numel() for p in net.feature_extractor.parameters()),
         "torch": torch.__version__.split('+')[0]})
    text = lambda b: "".join(labels[c] for i, c in enumerate(b) if c and (i == 0 or b[i - 1] != c)).replace("|", " ")
    for k, rs in hide["runs"].items():
        print(k, text(best(xs[k])), *(f"{i * 0.1:.1f} {text(b)}" for i, b in enumerate(rs)), sep="\n  ")
