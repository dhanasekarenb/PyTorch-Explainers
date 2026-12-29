"""SQUIM Subjective explainer data: one sentence, damaged in seven ways, and three recordings to compare it with."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import quantize, write_pack  # noqa: E402
from tacotron2 import HUB, SOUNDS, need, read_wav, write_wav  # noqa: E402

RATE, N, RMS = 16000, 54400, 0.05
DRAWN, COLS = 8, 40
LOOK = [0, 5, 11]  # the attention layers that a card shows


def main() -> None:
    import torch
    import torch.nn.functional as F
    from scipy.signal import butter, sosfilt
    from torchaudio.pipelines import SQUIM_SUBJECTIVE as bundle

    need(HUB / "torchaudio/models/squim_subjective_bvcc_daps.pth")
    torch.set_num_threads(4)
    net = bundle.get_model().eval()
    ssl, pool = net.ssl_model, net.predictor.att_pool_layer
    n = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731
    level = lambda v: v / np.sqrt((v**2).mean()) * RMS  # noqa: E731
    one = level(read_wav(SOUNDS / "speech-librispeech.wav")[1][0][8000 : 8000 + N])
    two = level(read_wav(SOUNDS / "speech-voices.wav")[1][0][:N])
    rng = np.random.default_rng(0)
    hiss = level(rng.standard_normal(N))
    room = np.r_[1, rng.standard_normal(8000) * np.exp(-np.arange(8000) / 2500) * 0.08]
    cut = lambda v, order, hz, kind: sosfilt(butter(order, hz, kind, fs=RATE, output="sos"), v)  # noqa: E731
    damage = {
        "clean": lambda v: v,
        "hiss": lambda v: v + 0.1 * hiss,  # 20 dB below the voice
        "loud": lambda v: v + hiss,  # as strong as the voice
        "phone": lambda v: cut(v, 6, [300, 3000], "band"),
        "muffled": lambda v: cut(v, 8, 1000, "low"),
        "echo": lambda v: np.convolve(v, room)[:N],
        "coarse": lambda v: np.round(v / RMS) * RMS,
        "noise": lambda v: hiss,
    }
    clips = {k: level(f(one)) for k, f in damage.items()} | {"other": two, "noisy": level(two + hiss)}
    refs = ["other", "clean", "noisy"]
    clips = {k: write_wav(f"squim-subjective/{k}.wav", RATE, v)[0] for k, v in clips.items()}
    x = {k: torch.tensor(v, dtype=torch.float32)[None] for k, v in clips.items()}
    convs, blocks = ssl.feature_extractor.conv_layers, ssl.encoder.transformer.layers

    @torch.inference_mode()
    def run(sound):
        k = {}
        hooks = [m.register_forward_hook(lambda m, a, o, i=i: k.update({f"c{i}": o[0][0]})) for i, m in enumerate(convs)]
        hooks.append(convs[0].conv.register_forward_hook(lambda m, a, o: k.update(raw=o[0])))
        for i, m in enumerate(blocks):
            hooks.append(m.register_forward_hook(lambda m, a, o, i=i: k.update({f"t{i}": (o[0] if isinstance(o, tuple) else o)[0].T})))
            hooks.append(m.attention.register_forward_hook(lambda m, a, o, i=i: k.update({f"a{i}": (a[0], o[0] if isinstance(o, tuple) else o)})))
        k["feat"] = ssl.extract_features(sound)[0][-1][0]
        for h in hooks:
            h.remove()
        assert torch.allclose(k["feat"].T, k["t11"], atol=1e-5)
        k["proj"] = net.projector(k["feat"])
        # The attention shares, worked out again and checked with the layer's own answer.
        for i in LOOK:
            m, (a, out) = blocks[i].attention, k[f"a{i}"]
            split = lambda v: v.view(1, -1, m.num_heads, m.head_dim).transpose(1, 2)  # noqa: E731
            shares = torch.softmax(split(m.q_proj(a)) @ split(m.k_proj(a)).transpose(2, 3) / math.sqrt(m.head_dim), -1)
            again = m.out_proj((shares @ split(m.v_proj(a))).transpose(1, 2).reshape(1, -1, m.embed_dim))
            assert torch.allclose(again, out, atol=1e-3)
            k[f"shares{i}"] = shares[0].mean(0)
        return k

    kept = {name: run(v) for name, v in x.items()}
    T = kept["clean"]["feat"].shape[0]
    layers = [f"c{i}" for i in range(7)] + [f"t{i}" for i in range(12)]
    pick = {name: sorted(sum(kept[c][name].std(1) for c in ("clean", "loud", "muffled", "other")).topk(DRAWN).indices.tolist()) for name in layers}

    def cells(a):
        size = min(COLS, a.shape[1])
        big, small = F.adaptive_max_pool1d(a[None], size)[0], -F.adaptive_max_pool1d(-a[None], size)[0]
        return torch.where(big > -small, big, small)

    # Two things that one card follows: a filter of the first layer, and one of the 32 numbers.
    filt = max(pick["c0"], key=lambda c: float(kept["clean"]["c0"][c].std()))
    spread = torch.stack([kept[c]["proj"].std(0) for c in kept]).sum(0)
    out = int(spread.argmax())
    norm = convs[0].layer_norm
    w, b = net.projector.weight[out].detach(), net.projector.bias[out].item()
    for name, k in kept.items():
        raw = k["raw"][0, filt] if k["raw"].dim() == 3 else k["raw"][filt]
        mid = torch.arange(T) * 64 + 40  # one place of the first layer for every moment
        parts = k["feat"] * w
        top = parts.abs().topk(2, dim=1).indices
        firsts = parts.gather(1, top)
        write_pack("squim-subjective", name, {
            **{l: quantize(n(cells(k[l][pick[l]]))) for l in layers},
            **{f"s{i}": quantize(n(k[f"shares{i}"]), symmetric=False, bits=16) for i in LOOK},
            "proj": n(k["proj"]),
            "first": n(k["c0"][filt][mid]),
            "norm": n(torch.stack([raw.mean(), (raw.var(unbiased=False) + norm.eps).sqrt()])),
            "parts": n(torch.stack([top[:, 0], firsts[:, 0], top[:, 1], firsts[:, 1], k["proj"][:, out] - firsts.sum(1) - b]).T.contiguous()),
        }, {})

    @torch.inference_mode()
    def score(a, b):
        return float(net(a, b)[0])

    table = {t: [score(x[t], x[r]) for r in refs] for t in damage}
    for t, row in table.items():
        print(t, [round(v, 2) for v in row])
    # The other way round: the second voice is damaged and compared with the first.
    swapped = {t: score(torch.tensor(level(f(two)), dtype=torch.float32)[None], x["clean"]) for t, f in damage.items()}
    print({k: round(v, 2) for k, v in swapped.items()})
    size = lambda *m: sum(p.numel() for v in m for p in v.parameters())  # noqa: E731
    write_pack("squim-subjective", "model", {
        "att": n(torch.cat([pool.linear1.weight[0], pool.linear1.bias])),
        "five": n(torch.cat([pool.linear2.weight, pool.linear2.bias[:, None]], 1)),
        "filter": n(convs[0].conv.weight[filt, 0]),
    }, {
        "rate": RATE, "samples": N, "frames": T, "tests": list(damage), "refs": refs, "table": table, "swapped": swapped, "pick": pick,
        "filter": filt, "out": out, "outBias": b, "normScale": norm.weight[filt].item(), "normShift": norm.bias[filt].item(),
        "look": LOOK, "heads": blocks[0].attention.num_heads, "convs": [[c.conv.kernel_size[0], c.conv.stride[0]] for c in convs],
        "sizes": [list(kept["clean"][l].shape) for l in layers],
        "params": {"conv": size(ssl.feature_extractor), "transformer": size(ssl.encoder), "last": size(net.projector, net.predictor)},
    })


if __name__ == "__main__":
    main()
