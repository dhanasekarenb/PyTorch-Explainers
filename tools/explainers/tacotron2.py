"""Tacotron2 explainer data, and the sound helpers that the other sound explainers import."""
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT  # noqa: E402

HUB = Path.home() / ".cache/torch/hub"
SOUNDS = Path.home() / ".cache/explainer-sounds"


def need(path: Path) -> Path:
    """Stops when a file is missing, so that no library downloads it quietly."""
    if not path.exists():
        raise SystemExit(f"Missing: {path}. Nothing is downloaded from here.")
    return path


def read_wav(path: Path) -> tuple:
    """(rate, float32 samples from -1 to 1, shaped (channels, time))."""
    rate, a = wavfile.read(need(path))
    a = a.astype(np.float32) / 32768 if a.dtype == np.int16 else a.astype(np.float32)
    return rate, a.reshape(len(a), -1).T.copy()


def write_wav(name: str, rate: int, samples) -> np.ndarray:
    """Writes `explainers-data/<name>` in 16 bits. Returns the samples exactly as the page will read them."""
    a = np.atleast_2d(np.asarray(samples, dtype=np.float64))
    assert np.abs(a).max() <= 1, (name, "too loud", np.abs(a).max())
    stored = np.round(a * 32768).clip(-32768, 32767).astype(np.int16)
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, rate, stored.T if len(stored) > 1 else stored[0])
    print(f"{name}: {path.stat().st_size / 1024:.0f} KB, {a.shape[1] / rate:.2f} s")
    return (stored / 32768).astype(np.float32)


def si_sdr(guess, truth) -> float:
    """Scale-invariant signal-to-distortion ratio in decibels."""
    g, t = (np.asarray(v, dtype=np.float64) - np.mean(v, dtype=np.float64) for v in (guess, truth))
    part = (g @ t) / (t @ t) * t
    return float(10 * np.log10((part @ part) / ((g - part) @ (g - part))))


SENTENCES = [
    {"id": "rain", "text": "Rain taps on the window."},
    {"id": "sea", "text": "Can you hear the sea?"},
    {"id": "boat", "text": "A small boat drifts home."},
]
# Three real runs of every sentence. `lost` never tells the attention which letters it has already read.
RUNS = [{"id": "normal", "seed": 0}, {"id": "again", "seed": 1}, {"id": "lost", "seed": 0}]
LOST_SHOWN, LOST_LIMIT = 160, 300
RATE, HOP = 22050, 275


def bundle():
    import torch
    from torchaudio.pipelines import TACOTRON2_WAVERNN_CHAR_LJSPEECH as bundle

    need(HUB / "checkpoints/tacotron2_english_characters_1500_epochs_wavernn_ljspeech.pth")
    need(HUB / "checkpoints/wavernn_10k_epochs_8bits_ljspeech.pth")
    torch.set_num_threads(4)
    return bundle


def main() -> None:
    import torch
    import torch.nn.functional as F
    from common import quantize, write_pack

    b = bundle()
    model, letters = b.get_tacotron2(), b.get_text_processor()
    dec, att = model.decoder, model.decoder.attention_layer
    n = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731

    def conv_parts(seq, x, rows):
        """What each of the five places under the filter adds, for some output channels: (rows, time, 5), plus the bias inside."""
        conv, bn = seq[0], seq[1]
        T = x.shape[-1]
        pad = F.pad(x[0], (2, 2))
        w = conv.weight[rows]
        parts = torch.stack([w[:, :, k] @ pad[:, k : k + T] for k in range(5)], -1)
        slope = bn.weight[rows] / torch.sqrt(bn.running_var[rows] + bn.eps)
        shift = bn.bias[rows] - bn.running_mean[rows] * slope
        return parts, torch.stack([conv.bias[rows], slope, shift], 1)

    def cell_parts(cell, blocks, h, units):
        """The sums inside an LSTM cell for some units: (units, gates i f g o, parts), the last part is the bias."""
        H = cell.hidden_size
        out, at = [], 0
        for v in blocks:
            size = v.shape[1]
            out.append(torch.stack([cell.weight_ih[[g * H + u for u in units], at : at + size] @ v[0] for g in range(4)], 1))
            at += size
        out.append(torch.stack([cell.weight_hh[[g * H + u for u in units]] @ h[0] for g in range(4)], 1))
        return torch.stack(out, -1)

    def cell_bias(cell, units):
        H = cell.hidden_size
        return torch.stack([(cell.bias_ih + cell.bias_hh)[[g * H + u for u in units]] for g in range(4)], 1)

    def encode(text):
        x, lengths = letters(text)
        e = model.embedding(x).transpose(1, 2)
        layers = [e]
        for conv in model.encoder.convolutions:
            layers.append(F.relu(conv(layers[-1])))
        return x, lengths, layers, model.encoder(e, lengths)

    def decode(memory, seed, lost, pick):
        """PyTorch's own `infer`, one frame at a time, keeping what happens inside."""
        torch.manual_seed(seed)
        frame = dec._get_go_frame(memory)
        mask = torch.zeros(1, memory.shape[1], dtype=torch.bool)
        ah, ac, dh, dc, a, cum, ctx, pm = dec._initialize_decoder_states(memory)
        keep = {k: [] for k in ("pre", "coin", "acell", "ac", "query", "alpha", "dcell", "dc", "mdec", "mctx", "gate", "mel")}
        wd = dec.linear_projection.weight
        gd = dec.gate_layer.weight
        for _ in range(LOST_LIMIT if lost else 1000):
            p = F.dropout(F.relu(dec.prenet.layers[0](frame)), 0.5, True)
            full = F.relu(dec.prenet.layers[1](p))
            p = F.dropout(full, 0.5, True)
            coin = torch.where(full > 0, p > 0, torch.ones_like(full, dtype=torch.bool))
            keep["pre"].append(full[0])
            keep["coin"].append(coin[0])
            keep["acell"].append(cell_parts(dec.attention_rnn, [p, ctx], ah, pick["ah"]))
            ah, ac = dec.attention_rnn(torch.cat((p, ctx), -1), (ah, ac))
            keep["ac"].append(ac[0, pick["ah"]])
            keep["query"].append(att.query_layer(ah)[0])
            seen = torch.stack((a, torch.zeros_like(cum) if lost else cum), 1)
            ctx, a = att(ah, memory, pm, seen, mask)
            cum = cum + a
            keep["alpha"].append(a[0])
            keep["dcell"].append(cell_parts(dec.decoder_rnn, [ah, ctx], dh, pick["dh"]))
            dh, dc = dec.decoder_rnn(torch.cat((ah, ctx), -1), (dh, dc))
            keep["dc"].append(dc[0, pick["dh"]])
            keep["mdec"].append(wd[:, :1024] @ dh[0])
            keep["mctx"].append(wd[:, 1024:] @ ctx[0])
            keep["gate"].append(torch.stack([gd[0, :1024] @ dh[0], gd[0, 1024:] @ ctx[0]]))
            frame = dec.linear_projection(torch.cat((dh, ctx), 1))
            keep["mel"].append(frame[0])
            if torch.sigmoid(dec.gate_layer(torch.cat((dh, ctx), 1))) > dec.gate_threshold:
                break
        return {k: torch.stack(v) for k, v in keep.items()}, pm

    with torch.inference_mode():
        # Units that move the most over the three sentences are drawn. The codes are half forward, half backward.
        enc = [encode(s["text"]) for s in SENTENCES]
        best = lambda a, k, lo=0: (a.std(1).topk(k).indices.sort().values + lo).tolist()  # noqa: E731
        pick = {
            "layers": [best(torch.cat([e[2][i][0] for e in enc], 1), 10) for i in range(4)],
            "codes": best(torch.cat([e[3][0].T for e in enc], 1)[:256], 5) + best(torch.cat([e[3][0].T for e in enc], 1)[256:], 5, 256),
        }
        # The two decoder memories: a first run finds the units that change the most.
        states = {"ah": [], "dh": []}
        hooks = [getattr(dec, m).register_forward_hook(lambda _m, _i, o, k=k: states[k].append(o[0][0].clone())) for m, k in (("attention_rnn", "ah"), ("decoder_rnn", "dh"))]
        torch.manual_seed(0)
        model.infer(enc[0][0], enc[0][1])
        for h in hooks:
            h.remove()
        for k in states:
            pick[k] = best(torch.stack(states[k], 1), 10)
        bands = list(range(2, 80, 5))

        info, mels, post = [], {}, None
        for s, (x, lengths, layers, memory) in zip(SENTENCES, enc):
            parts, consts = [], []
            for i, conv in enumerate(model.encoder.convolutions):
                p, c = conv_parts(conv, layers[i], pick["layers"][i + 1])
                parts.append(n(p))
                consts.append(n(c))
                check = F.relu((p.sum(-1) + c[:, :1]) * c[:, 1:2] + c[:, 2:])
                assert torch.allclose(check, layers[i + 1][0, pick["layers"][i + 1]], atol=1e-4)
            entry = {**s, "letters": [letters.tokens[i] for i in x[0].tolist()], "runs": []}
            for r in RUNS:
                lost = r["id"] == "lost"
                k, pm = decode(memory, r["seed"], lost, pick)
                mel = k["mel"].T[None]
                if not lost:
                    torch.manual_seed(r["seed"])
                    ref, count, walk = model.infer(x, lengths)
                    assert int(count) == len(k["mel"])
                    assert torch.allclose(ref, mel + model.postnet(mel), atol=2e-4), "differs from infer"
                    assert torch.allclose(walk[0], k["alpha"], atol=1e-5)
                total = len(k["mel"])
                T = min(total, LOST_SHOWN)
                k = {a: v[:T] for a, v in k.items()}
                mel = mel[:, :, :T]
                y, pp, post = mel, [], []
                for i, conv in enumerate(model.postnet.convolutions):
                    rows = bands if i == 4 else best(model.postnet.convolutions[i][1].weight[None].T * torch.tensor([[1.0, -1.0]]), 10)
                    p, c = conv_parts(conv, y, rows)
                    pp.append(n(p))
                    post.append({"rows": rows, "consts": n(c).tolist()})
                    y = conv(y) if i == 4 else torch.tanh(conv(y))
                final = mel + y
                mels[s["id"], r["id"]] = final[0]
                arrays = {
                    "enc.emb": n(layers[0][0, pick["layers"][0]]),
                    **{f"enc.conv{i}": p for i, p in enumerate(parts)},
                    "codes": n(memory[0]),
                    "memory": n(pm[0]),
                    "pre": quantize(n(k["pre"])),
                    "coin": np.packbits(k["coin"].numpy(), axis=1),
                    "acell": n(k["acell"]),
                    "ac": n(k["ac"]),
                    "query": n(k["query"]),
                    "alpha": n(k["alpha"]),
                    "dcell": n(k["dcell"]),
                    "dc": n(k["dc"]),
                    "mdec": quantize(n(k["mdec"]), bits=16),
                    "mctx": quantize(n(k["mctx"]), bits=16),
                    "gate": n(k["gate"]),
                    "change": quantize(n(y[0].T), bits=16),
                    **{f"post{i}": quantize(p, bits=16) for i, p in enumerate(pp)},
                    "ref.gate": n(torch.stack([(g + dec.gate_layer.bias) for g in k["gate"].sum(1, keepdim=True)])[:, 0]),
                    "ref.final": quantize(n(final[0].T), bits=16),
                }
                write_pack("tacotron2", f"{s['id']}-{r['id']}", arrays, {"frames": T, "total": total})
                entry["runs"].append({**r, "frames": T, "total": total, "stopped": not lost or total < LOST_LIMIT})
            info.append(entry)

        sizes = {name: sum(p.numel() for p in part.parameters()) for name, part in (("letters", model.embedding), ("encoder", model.encoder), ("decoder", dec), ("postnet", model.postnet))}
        write_pack(
            "tacotron2",
            "model",
            {
                "loc.conv": n(att.location_layer.location_conv.weight),
                "loc.dense": n(att.location_layer.location_dense.weight),
                "v": n(att.v.weight[0]),
                "mel.bias": n(dec.linear_projection.bias),
                "abias": n(cell_bias(dec.attention_rnn, pick["ah"])),
                "dbias": n(cell_bias(dec.decoder_rnn, pick["dh"])),
            },
            {
                "sentences": info,
                "pick": pick,
                "bands": bands,
                "conv": [c.tolist() for c in consts],
                "post": post,
                "gateBias": float(dec.gate_layer.bias),
                "symbols": list(letters.tokens),
                "params": sizes,
                "rate": RATE,
                "hop": HOP,
                "limit": LOST_LIMIT,
            },
        )
    torch.save({f"{a}|{c}": m.clone() for (a, c), m in mels.items()}, MELS)


MELS = Path(__import__("tempfile").gettempdir()) / "explainers-tacotron2/mels.pt"


def sounds() -> None:
    """WaveRNN turns the nine spectrograms into sound, all together: one at a time takes nine times as long."""
    import time

    import torch

    mels = torch.load(MELS)
    vocoder = bundle().get_vocoder()
    lengths = torch.tensor([m.shape[1] for m in mels.values()])
    batch = torch.nn.utils.rnn.pad_sequence([m.T for m in mels.values()], batch_first=True, padding_value=-11.5).transpose(1, 2)
    torch.manual_seed(0)
    start = time.time()
    with torch.inference_mode():
        waves, _ = vocoder(batch, lengths)
    print(f"{time.time() - start:.0f} s for nine sounds")
    for (key, m), w in zip(mels.items(), waves):
        write_wav(f"tacotron2/{key.replace('|', '-')}.wav", RATE, w[: m.shape[1] * HOP].numpy())


if __name__ == "__main__":
    MELS.parent.mkdir(parents=True, exist_ok=True)
    (sounds if "sounds" in sys.argv else main)()
