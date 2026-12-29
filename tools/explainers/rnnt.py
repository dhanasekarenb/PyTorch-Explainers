"""Record torchaudio's EMFORMER_RNNT_BASE_LIBRISPEECH writing down two recordings, for the RNN-T explainer.

emformer.py imports `load`, `hear`, `greedy` and `spell`.
"""
import json
import math

import torch
import torchaudio

from common import quantize, write_pack
from tacotron2 import HUB, SOUNDS, need, read_wav, write_wav
from wav2vec2 import CLIPS, RATE

BLANK, STRIDE, HOP, MELS, RIGHT, START = 4096, 4, 160, 80, 4, 4096


def pieces(path):
    """The 4096 word pieces, read straight from the SentencePiece file (a protobuf; field 1 holds the pieces)."""
    data, at, out = need(path).read_bytes(), 0, []

    def varint(b, i):
        v = s = 0
        while True:
            v |= (b[i] & 127) << s
            i, s = i + 1, s + 7
            if b[i - 1] < 128:
                return v, i

    while at < len(data):
        tag, at = varint(data, at)
        if tag & 7 == 0:
            _, at = varint(data, at)
            continue
        size, at = varint(data, at) if tag & 7 == 2 else ({5: 4, 1: 8}[tag & 7], at)
        if tag == 10:  # one piece: its text is field 1 inside
            assert data[at] == 10
            n, i = varint(data, at + 1)
            out.append(data[i : i + n].decode())
        at += size
    return out


def load():
    """The published weights and word pieces, without going near the internet or needing sentencepiece."""
    m = torchaudio.models.emformer_rnnt_base(num_symbols=BLANK + 1)
    m.load_state_dict(torch.load(need(HUB / "torchaudio" / "models" / "emformer_rnnt_base_librispeech.pt"), weights_only=True))
    words = pieces(HUB / "torchaudio" / "pipeline-assets" / "spm_bpe_4096_librispeech.model")
    assert len(words) == BLANK, len(words)
    return m.eval(), words


def features(wave):
    """What the pipeline of the bundle does to the sound: 80 pitch bands, logarithm, the statistics it was trained with."""
    stats = json.loads(need(HUB / "torchaudio" / "pipeline-assets" / "global_stats_rnnt_librispeech.json").read_text())
    from torchaudio.pipelines.rnnt_pipeline import _gain, _piecewise_linear_log

    mel = torchaudio.transforms.MelSpectrogram(sample_rate=RATE, n_fft=400, n_mels=MELS, hop_length=HOP)(wave).T
    return (_piecewise_linear_log(mel * _gain) - torch.tensor(stats["mean"])) * torch.tensor(stats["invstddev"])


def hear(m, x):
    """The encoder: one list of 1024 numbers every 40 ms. Four empty frames stand for the future at the end."""
    x = torch.nn.functional.pad(x, (0, 0, 0, RIGHT))
    return m.transcribe(x[None], torch.tensor([len(x) - RIGHT]))[0][0]


def say(m, token, state):
    """The predictor: hears nothing, only knows which pieces were written so far."""
    out, _, state = m.predict(torch.tensor([[token]]), torch.tensor([1]), state)
    return out[0, 0], state


def join(m, source, target):
    return m.joiner.linear(torch.relu(source + target))


def greedy(m, enc, deaf=False, cap=6):
    """Always take the best answer. Blank: go on listening. A piece: write it and ask again at the same moment.
    With `deaf`, the predictor is never told what was written."""
    target, state = say(m, BLANK, None)
    path, targets, tokens = [], [target], []
    for t in range(len(enc)):
        for _ in range(cap):
            k = int(join(m, enc[t], targets[-1]).argmax())
            path.append((t, len(tokens), k))
            if k == BLANK:
                break
            tokens.append(k)
            if deaf:
                targets.append(target)
            else:
                out, state = say(m, k, state)
                targets.append(out)
    return tokens, path, torch.stack(targets)


def spell(words, tokens):
    return "".join(words[t] for t in tokens).replace("\u2581", " ").strip()


def writer(m, tokens):
    """The predictor taken apart: what every LSTM layer does with every written piece."""
    p, st, rows = m.predictor, [None] * 3, []
    for tok in tokens:
        x = p.input_layer_norm(p.embedding(torch.tensor([tok])))
        row = {"embed": x[0], "layers": []}
        for i, l in enumerate(p.lstm_layers):
            h0, c0 = st[i] or (torch.zeros(1, l.hidden_dim), torch.zeros(1, l.hidden_dim))
            a, f, g, o = l.g_norm(l.x2g(x) + l.p2g(h0)).chunk(4, 1)
            a, f, g, o = a.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
            raw = f * c0 + a * g
            c = l.c_norm(raw)
            h = o * c.tanh()
            st[i] = (h, c)
            row["layers"].append({"in": a[0], "forget": f[0], "new": g[0], "out": o[0], "before": c0[0], "raw": raw[0], "cell": c[0], "h": h[0]})
            x = h
        row["target"] = p.output_layer_norm(p.linear(x))[0]
        rows.append(row)
    return rows


def livelies(x, n=10):
    """The numbers that change most from row to row, in order."""
    return sorted(x.std(0).topk(n).indices.tolist())


if __name__ == "__main__":
    import resource

    from torchaudio.models import RNNTBeamSearch

    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    ID = "rnnt"
    q16 = lambda t: quantize(t.numpy(), symmetric=True, bits=16)
    m, words = load()
    size = lambda x: sum(p.numel() for p in x.parameters())
    meta = {"rate": RATE, "hop": HOP * STRIDE, "blank": BLANK, "clips": [], "texts": {}, "torch": torch.__version__.split('+')[0],
            "params": {"all": size(m), "encoder": size(m.transcriber), "predictor": size(m.predictor), "joiner": size(m.joiner)}}
    got = {}
    for c, sec in zip(CLIPS, (3.4, 3.6)):
        x = torch.tensor(write_wav(f"{ID}/{c['id']}.wav", RATE, read_wav(SOUNDS / c["file"])[1][:1, : round(sec * RATE)]))[0]
        mel = features(x)
        layers = []
        hooks = [l.register_forward_hook(lambda _m, _i, o: layers.append(o[0][:, 0])) for l in m.transcriber.transformer.emformer_layers]
        enc = hear(m, mel)
        [h.remove() for h in hooks]
        tokens, path, targets = greedy(m, enc)
        rows = writer(m, [START, *tokens])
        assert torch.allclose(torch.stack([r["target"] for r in rows]), targets, atol=1e-4)
        beam = RNNTBeamSearch(m, BLANK)(torch.nn.functional.pad(mel, (0, 0, 0, RIGHT)), torch.tensor([len(mel)]), 10)
        deaf, _, _ = greedy(m, enc, deaf=True, cap=1)
        sum_ = torch.relu(enc[:, None] + targets[None])
        scores = m.joiner.linear(sum_)  # every moment with every number of written pieces
        got[c["id"]] = dict(x=x, mel=mel, layers=torch.stack(layers), enc=enc, tokens=tokens, path=path, targets=targets, rows=rows, scores=scores, deaf=deaf)
        meta["clips"].append({"id": c["id"], "words": c["words"], "seconds": sec, "steps": len(enc), "tokens": tokens, "path": path, "text": spell(words, tokens), "deaf": deaf,
                              "beam": [{"text": spell(words, h[0][1:]), "score": round(h[3], 2)} for h in beam[:4]]})
        print(spell(words, tokens), "| deaf:", spell(words, deaf), "| beam:", meta["clips"][-1]["beam"], len(enc), "steps")
    every = lambda f: torch.cat([f(g) for g in got.values()])
    dims = {"enc": livelies(every(lambda g: g["enc"])), "target": livelies(every(lambda g: g["targets"])), "layers": livelies(every(lambda g: g["layers"][:, :, :].flatten(0, 1) / g["layers"].std())),
            "embed": livelies(every(lambda g: torch.stack([r["embed"] for r in g["rows"]]))),
            "lstm": [livelies(every(lambda g: torch.stack([r["layers"][i]["h"] for r in g["rows"]]))) for i in range(3)]}
    # The numbers that decide are the same ones in the source, the target and their sum.
    joint = every(lambda g: torch.relu(g["enc"][:, None] + g["targets"][None]).flatten(0, 1))
    dims["enc"] = dims["target"] = sorted((joint.std(0) * m.joiner.linear.weight[BLANK].abs()).topk(10).indices.tolist())
    steps_in = {k: m.transcriber.time_reduction(m.transcriber.input_linear(torch.nn.functional.pad(g["mel"], (0, 0, 0, RIGHT)))[None], torch.tensor([len(g["mel"])]))[0][0] for k, g in got.items()}
    dims["step"] = livelies(torch.cat(list(steps_in.values())))
    used = set([BLANK])
    for k, g in got.items():
        T, U = g["scores"].shape[:2]
        top = g["scores"].topk(5, -1)
        used |= set(top.indices.flatten().tolist()) | set(g["tokens"])
        lstm = {n: q16(torch.stack([torch.stack([r["layers"][i][n][dims["lstm"][i]] for r in g["rows"]], 1) for i in range(3)])) for n in g["rows"][0]["layers"][0]}
        r = torch.arange(0, T * U, 37)
        write_pack(ID, k, {
            "mel": q16(g["mel"]), "step": q16(steps_in[k][:T, dims["step"]].T), "layers": q16(g["layers"][:, :T, dims["layers"]].transpose(1, 2)),
            "enc": g["enc"].numpy(), "target": g["targets"].numpy(), "embed": q16(torch.stack([r_["embed"][dims["embed"]] for r_ in g["rows"]], 1)), **{f"lstm.{n}": v for n, v in lstm.items()},
            "lse": g["scores"].logsumexp(-1).numpy(), "top": top.indices.numpy().astype("uint16"), "topShare": g["scores"].softmax(-1).gather(-1, top.indices).numpy(),
            "blank": g["scores"].softmax(-1)[..., BLANK].numpy(), "ref.top": top.values.flatten(0, 1)[r].numpy()}, {})
    used = sorted(used)
    lin = m.joiner.linear
    write_pack(ID, "model", {"join.w": lin.weight[used].numpy(), "join.b": lin.bias[used].numpy(), "in.w": m.transcriber.input_linear.weight[[d % 128 for d in dims["step"]]].numpy()},
               {**meta, "dims": dims, "used": used, "pieces": [words[i] if i < BLANK else "" for i in used]})
    print(len(used), "pieces kept, peak MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
