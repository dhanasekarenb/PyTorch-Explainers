"""Hybrid Demucs explainer data: four seconds of a song, split into drums, bass, other and vocals."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import quantize, write_pack  # noqa: E402
from tacotron2 import HUB, SOUNDS, need, read_wav, si_sdr, write_wav  # noqa: E402

RATE, HOP = 44100, 1024
START, FRAMES = 192 * RATE, 172  # 3.99 s, a whole number of steps in every layer
PLAY = 22050  # the page plays mono sounds at half the rate, to keep the files small
DRAWN = 10
# `nowave` and `nospec`: one branch hears silence instead of the song.
RUNS = ["normal", "nowave", "nospec"]
MAP = (24, 43)  # rows and columns of a small picture


def main() -> None:
    import torch
    import torch.nn.functional as F
    from scipy.signal import resample_poly
    from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB as bundle

    need(HUB / "torchaudio/models/hdemucs_high_musdbhq_only.pt")
    torch.set_num_threads(4)
    net = bundle.get_model().eval()
    n = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731
    _, song = read_wav(SOUNDS / "bully/song.wav")
    x = torch.tensor(song[:, START : START + FRAMES * HOP])[None]
    # torchaudio's names for the layers: six on the way down, six on the way up, for each branch.
    down = {**{f"f{i}": m for i, m in enumerate(net.freq_encoder)}, **{f"w{i}": m for i, m in enumerate(net.time_encoder)}}
    up = {**{f"F{5 - i}": m for i, m in enumerate(net.freq_decoder)}, **{f"W{4 - i}": m for i, m in enumerate(net.time_decoder)}}

    @torch.inference_mode()
    def run(mode):
        k = {}
        hooks = []

        def silent(_, args):
            return (torch.zeros_like(args[0]), *args[1:])

        if mode == "nowave":
            hooks.append(net.time_encoder[0].register_forward_pre_hook(silent))
        if mode == "nospec":
            hooks.append(net.freq_encoder[0].register_forward_pre_hook(silent))
        for name, m in down.items():
            hooks.append(m.register_forward_hook(lambda _, a, o, name=name: k.update({f"{name}.in": a[0][0], f"{name}.inject": a[1][0] if len(a) > 1 and a[1] is not None else None, f"{name}.out": o[0]})))
            hooks.append(m.conv.register_forward_hook(lambda _, a, o, name=name: k.update({f"{name}.x": a[0][0], f"{name}.conv": o[0]})))
            if not m.empty:
                hooks.append(m.norm2.register_forward_hook(lambda _, a, o, name=name: k.update({f"{name}.glu": o[0]})))
        for name, m in up.items():
            hooks.append(m.register_forward_hook(lambda _, a, o, name=name: k.update({f"{name}.in": a[0][0], f"{name}.skip": None if a[1] is None else a[1][0], f"{name}.out": o[0][0], f"{name}.pre": o[1][0]})))
            if not m.empty:
                hooks.append(m.norm1.register_forward_hook(lambda _, a, o, name=name: k.update({f"{name}.glu": o[0]})))
        att = net.freq_encoder[4].dconv.layers[0][4]
        assert type(att).__name__ == "_LocalState"
        hooks.append(att.register_forward_hook(lambda _, a, o: k.update(att_in=a[0], att_out=o)))
        inverse = net._ispec
        net._ispec = lambda z, length=None: k.setdefault("spec", inverse(z, length))
        k["all"] = net(x)[0]
        del net._ispec
        k["spec"] = k["spec"][0]
        for h in hooks:
            h.remove()
        # The attention of the first of the two inner layers, worked out again.
        h, T = att.heads, FRAMES
        a = k["att_in"]
        q, key = att.query(a).view(1, h, -1, T), att.key(a).view(1, h, -1, T)
        dots = torch.einsum("bhct,bhcs->bhts", key, q) / math.sqrt(key.shape[2])
        far = (torch.arange(T)[:, None] - torch.arange(T)[None]).abs()
        decay = torch.sigmoid(att.query_decay(a).view(1, h, -1, T)) / 2
        dots += torch.einsum("fts,bhfs->bhts", -torch.arange(1, 5).view(-1, 1, 1) * far / 2.0, decay)
        dots.masked_fill_(torch.eye(T, dtype=torch.bool), -100)
        k["att"] = torch.softmax(dots, 2)[0]
        again = torch.einsum("hts,hct->hcs", k["att"], att.content(a).view(h, -1, T)).reshape(1, -1, T)
        assert torch.allclose(a + att.proj(again), k["att_out"], atol=1e-4)
        return k

    kept = {r: run(r) for r in RUNS}
    base = kept["normal"]
    for name in [*down, *up]:
        for r in RUNS:
            if kept[r][f"{name}.out"].dim() == 3 and kept[r][f"{name}.out"].shape[1] == 1:
                kept[r][f"{name}.out"] = kept[r][f"{name}.out"][:, 0]

    def cells(a, rows):
        """Small pictures that keep the strongest value of every cell, with its sign."""
        a = a if a.dim() == 3 else a[:, None]
        big, small = F.adaptive_max_pool2d(a[None], (min(rows, a.shape[1]), MAP[1]))[0], -F.adaptive_max_pool2d(-a[None], (min(rows, a.shape[1]), MAP[1]))[0]
        return torch.where(big > -small, big, small)

    # What is drawn: the ten channels that move the most, and for the sums one of them at its busiest pitch row.
    pick, row = {}, {}
    for name in [*down, *up]:
        out = base[f"{name}.out"]
        if name in ("F0", "W0"):
            continue  # these are the answers themselves
        pick[name] = sorted(out.flatten(1).std(1).topk(DRAWN).indices.tolist())
    for name in down:
        out = base[f"{name}.conv"]
        best = max(pick[name], key=lambda c: float(out[c].std()))
        if out.dim() == 3 and out.shape[1] > 1:
            row[name] = (best, int(out[best, 1:-1].std(1).argmax()) + 1)
        else:
            row[name] = (best, 0)
    for name in up:
        if name not in ("F0", "W0", "W4"):
            source = base[f"{name}.skip"]
            best = int(source.flatten(1).std(1).argmax())
            row[name] = (best, int(source[best].std(1).argmax()) if source.dim() == 3 else 0)

    def steps(length):
        """One place per frame: the middle of what this layer has for it."""
        return (torch.arange(FRAMES) * length // FRAMES + (length // FRAMES) // 2).clamp(max=length - 1)

    def taps(k, name):
        """The first convolution of a layer, split into what each place under the filter adds."""
        m, (c, r) = down[name], row[name]
        w, a = m.conv.weight[c], k[f"{name}.x"]
        size = w.shape[1]
        if a.dim() == 3:  # along pitch
            p = m.conv.padding[0]
            a = F.pad(a, (0, 0, p, p))
            at = r * m.conv.stride[0]
            parts = torch.einsum("ik,ikt->kt", w[:, :, 0], a[:, at : at + size])
            got = k[f"{name}.conv"][c, r]
        else:  # along time
            p = m.conv.padding[0]
            a = F.pad(a, (p, p + size))
            i = steps(k[f"{name}.conv"].shape[-1])
            parts = torch.stack([(w[:, j, None] * a[:, i * m.conv.stride[0] + j]).sum(0) for j in range(size)])
            got = k[f"{name}.conv"][c, i]
        assert torch.allclose(parts.sum(0) + m.conv.bias[c], got, atol=2e-3 * float(got.abs().max() + 1))
        return parts, got

    def place(a, name, c=None):
        c = row[name][0] if c is None else c
        if a.dim() == 3:
            return a[c, row[name][1]]
        return a[c, steps(a.shape[-1])]

    bias, info = {}, []
    halves = [resample_poly(v, 1, 2, axis=-1) for v in [x[0].mean(0).numpy()]]
    song_wav = write_wav("hdemucs/song.wav", PLAY, halves[0])[0]
    for r in RUNS:
        k = kept[r]
        arrays = {}
        for name in down:
            if name != "f4":
                arrays[f"{name}.map"] = quantize(n(cells(k[f"{name}.out"][pick[name]], MAP[0])))
            parts, got = taps(k, name)
            arrays[f"{name}.taps"], arrays[f"{name}.conv"] = n(parts), n(got)
            bias[name] = float(down[name].conv.bias[row[name][0]].item())
            if not down[name].empty:
                g = k[f"{name}.glu"]
                half = g.shape[0] // 2
                arrays[f"{name}.glu"] = n(torch.stack([place(g, name), place(g, name, row[name][0] + half)]))
                arrays[f"{name}.ref"] = n(place(k[f"{name}.out"], name))
        arrays["f4.map"] = quantize(n(k["f4.out"][pick["f4"]]))
        for name in up:
            if name in ("F0", "W0"):
                continue
            arrays[f"{name}.map"] = quantize(n(cells(k[f"{name}.out"][pick[name]], MAP[0])))
            if name in row:
                skip, came = k[f"{name}.skip"], k[f"{name}.in"]
                came = came.view(skip.shape)
                g = k[f"{name}.glu"]
                half = g.shape[0] // 2
                arrays[f"{name}.sum"] = n(torch.stack([place(came, name), place(skip, name)]))
                arrays[f"{name}.glu"] = n(torch.stack([place(g, name), place(g, name, row[name][0] + half)]))
                arrays[f"{name}.ref"] = n(place(k[f"{name}.pre"].view(g.shape[0] // 2, *g.shape[1:]), name))
        # Where the branches meet.
        arrays["join"] = n(torch.stack([k["f4.conv"][pick["f4"], 0], k["f4.inject"][pick["f4"]]]))
        arrays["att"] = quantize(n(k["att"]), bits=16)
        stems = n(k["all"])
        assert np.allclose(stems, n(k["spec"]) + (stems - n(k["spec"])))
        scores = []
        for s, stem in enumerate(net.sources):
            whole = resample_poly(stems[s].mean(0), 1, 2)
            write_wav(f"hdemucs/{r}-{stem}.wav", PLAY, whole)
            if r == "normal":
                write_wav(f"hdemucs/spec-{stem}.wav", PLAY, resample_poly(n(k["spec"])[s].mean(0), 1, 2))
            scores.append(si_sdr(stems[s].ravel(), n(base["all"])[s].ravel()) if r != "normal" else None)
        spec, wave = n(k["spec"]), stems - n(k["spec"])
        energy = [[float((a[s] ** 2).sum()) for s in range(4)] for a in (spec, wave)]
        info.append({
            "id": r, "like": scores,
            "share": [energy[1][s] / (energy[0][s] + energy[1][s]) for s in range(4)],
            "loud": [float(np.sqrt((stems[s] ** 2).mean())) for s in range(4)],
            "sum": si_sdr(stems.sum(0).ravel(), x[0].numpy().ravel()),
        })
        print(info[-1])
        write_pack("hdemucs", r, arrays, {})
        if r != "normal":
            k.clear()  # a run holds hundreds of megabytes
    # The spectrogram as the first layer sees it: sizes for the picture, and the two halves of some numbers.
    z = n(net._magnitude(net._spec(x))[0])
    size = np.sqrt(z[0] ** 2 + z[1] ** 2)
    edges = np.unique(np.round(np.geomspace(1, 2048, 97)).astype(int))
    bands = np.stack([size[a:b].max(0) for a, b in zip(edges[:-1], edges[1:])])
    bins = [int(b) for b in np.round(np.geomspace(5, 1100, DRAWN))]
    emb = net.freq_emb_scale * net.freq_emb.weight[row["f0"][1], row["f0"][0]].item()
    shape = lambda m: list(m.shape)  # noqa: E731
    write_pack("hdemucs", "model", {
        "bands": n(torch.tensor(bands)), "pairs": n(torch.tensor(z[:2, bins])),
    }, {
        "stems": net.sources, "runs": info, "rate": RATE, "hop": HOP, "frames": FRAMES, "play": PLAY, "start": START / RATE,
        "edges": edges.tolist(), "bins": bins, "map": MAP, "bias": bias, "pick": pick, "row": row, "emb": emb,
        "shapes": {name: shape(base[f"{name}.out"]) for name in [*down, *up]},
        "heads": 4,
        "params": {
            "spec": sum(p.numel() for m in (net.freq_encoder[:5], net.freq_decoder[1:], net.freq_emb) for p in m.parameters()),
            "wave": sum(p.numel() for m in (net.time_encoder, net.time_decoder) for p in m.parameters()),
            "shared": sum(p.numel() for m in (net.freq_encoder[5], net.freq_decoder[0]) for p in m.parameters()),
        },
        "peak": float(np.abs(song_wav).max()),
    })


if __name__ == "__main__":
    main()
