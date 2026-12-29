"""SQUIM Objective explainer data: one sentence with three kinds of noise at five levels, and three guessed scores."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import quantize, write_pack  # noqa: E402
from tacotron2 import HUB, SOUNDS, need, read_wav, si_sdr, write_wav  # noqa: E402

RATE = 16000
NOISES = ["hiss", "rumble", "voice"]
LEVELS = [None, 30, 20, 10, 0, -10]  # decibels of voice over noise
RMS = 0.05  # the model brings every sound to this loudness, so the page plays them like that too
DRAWN, IN_BRANCH, COLS = 10, 4, 100
SCORES = ["stoi", "pesq", "sisdr"]  # the order in which the model answers


def main() -> None:
    import torch
    import torch.nn.functional as F
    from torchaudio.pipelines import SQUIM_OBJECTIVE as bundle

    need(HUB / "torchaudio/models/squim_objective_dns2020.pth")
    torch.set_num_threads(4)
    net = bundle.get_model().eval()
    n = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731
    rms = lambda v: float(np.sqrt((v**2).mean()))  # noqa: E731
    voices = {"one": read_wav(SOUNDS / "speech-voices.wav")[1][0], "two": read_wav(SOUNDS / "speech-librispeech.wav")[1][0]}
    N = len(voices["one"])
    voices["two"] = voices["two"][8000 : 8000 + N]
    voices = {k: v / rms(v) * RMS for k, v in voices.items()}
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.standard_normal(N))
    noises = {"hiss": rng.standard_normal(N), "rumble": walk - np.convolve(walk, np.ones(400) / 400, "same")}
    noises = {k: v / rms(v) * RMS for k, v in noises.items()}

    def mix(who, kind, level):
        """Voice plus noise at a level, at the loudness that the model uses."""
        clean = voices[who]
        noise = noises[kind] if kind != "voice" else voices["two" if who == "one" else "one"]
        gain = 0 if level is None else 10 ** (-level / 20)
        both = clean + gain * noise
        scale = RMS / rms(both)
        return both * scale, scale, scale * gain

    @torch.inference_mode()
    def run(sound):
        k = {}
        x = torch.tensor(sound, dtype=torch.float32)[None]
        dp = net.dprnn
        hooks = [net.encoder.register_forward_hook(lambda m, a, o: k.update(enc=o[0])), dp.register_forward_hook(lambda m, a, o: k.update(merged=o[0].T))]
        adds = {}
        for b in range(2):
            for side, norms in (("row", dp.row_norm), ("col", dp.col_norm)):
                hooks.append(norms[b].register_forward_hook(lambda m, a, o, name=f"{side}{b}": adds.update({name: o[0]})))
        hooks.append(dp.conv.register_forward_hook(lambda m, a, o: k.update(last=a[0][0])))
        for i, branch in enumerate(net.branches):
            hooks.append(branch[0].register_forward_hook(lambda m, a, o, i=i: k.update({f"b{i}": o[0].T})))
            hooks.append(branch[1].register_forward_hook(lambda m, a, o, i=i: k.update({f"pool{i}": o[0]})))
            hooks.append(branch[2][1].register_forward_hook(lambda m, a, o, i=i: k.update({f"hid{i}": o[0]})))
        k["scores"] = [float(s[0]) for s in net(x)]
        for h in hooks:
            h.remove()
        # Four steps, each adding something to what came in. Pictures are (channel, place in the piece, piece).
        k["pieces"] = dp.chunking(k["enc"][None])[0][0]
        k["adds"] = torch.stack([adds[a] for a in ("row0", "col0", "row1", "col1")])
        k["stages"] = k["pieces"][None] + torch.cumsum(k["adds"], 0)
        assert torch.allclose(k["stages"][-1], k["last"], atol=1e-4)
        return k

    runs = {"clean": (None, None)} | {f"{kind}{level}": (kind, level) for kind in NOISES for level in LEVELS[1:]}
    # The same channels in every run: the ones that move the most, for clean and for very noisy sound together.
    look = [run(mix("one", *((runs[r][0] or "hiss"), runs[r][1]))[0]) for r in ("clean", "hiss0", "rumble0", "voice0")]
    moving = lambda get, size: sorted(sum(get(k).flatten(1).std(1) for k in look).topk(size).indices.tolist())  # noqa: E731
    pick = {
        "enc": moving(lambda k: k["enc"], DRAWN),
        "steps": moving(lambda k: k["adds"].sum(0), DRAWN),
        "merged": moving(lambda k: k["merged"], DRAWN),
    }
    weights = torch.stack([b[2][2].weight[0] for b in net.branches])
    for i in range(3):
        pick[f"b{i}"] = moving(lambda k: k[f"b{i}"], IN_BRANCH)
    main_step = max(pick["steps"], key=lambda c: float(sum(k["pieces"][c].std() for k in look)))
    main_enc = max(pick["enc"], key=lambda c: float(look[0]["enc"][c].std()))

    def cells(a, rows=1):
        """The strongest value of every cell, with its sign."""
        a = a if a.dim() == 3 else a[:, None]
        size = (rows, min(COLS, a.shape[2]))
        big, small = F.adaptive_max_pool2d(a[None], size)[0], -F.adaptive_max_pool2d(-a[None], size)[0]
        return torch.where(big > -small, big, small)

    sounds = {"noise-hiss": noises["hiss"], "noise-rumble": noises["rumble"], "noise-voice": voices["two"]}
    for name, v in sounds.items():
        write_wav(f"squim-objective/{name}.wav", RATE, v)
    write_wav("squim-objective/clean.wav", RATE, voices["one"])
    table = []
    for r, (kind, level) in runs.items():
        sound, a, b = mix("one", kind or "hiss", level)
        stored = write_wav(f"squim-objective/{r}.wav", RATE, sound)[0] if r != "clean" else np.round(sound * 32768).clip(-32768, 32767) / 32768
        k = run(stored)
        truth = None if level is None else si_sdr(stored, voices["one"])
        table.append({"id": r, "noise": kind, "level": level, "gains": [a, b], "scores": k["scores"], "true": truth})
        print(r, truth and round(truth, 2), [round(s, 2) for s in k["scores"]])
        write_pack("squim-objective", r, {
            "enc": quantize(n(cells(k["enc"][pick["enc"]])), bits=8),
            "encOne": quantize(n(k["enc"][main_enc])[None], bits=16),
            "steps": quantize(n(torch.stack([cells(s[pick["steps"]], 24) for s in k["stages"]])), bits=8),
            "piece": quantize(n(k["pieces"][main_step]), bits=16),
            "adds": quantize(n(k["adds"][:, main_step]), bits=16),
            "last": quantize(n(k["last"][main_step]), bits=16),
            "merged": quantize(n(cells(k["merged"][pick["merged"]])), bits=8),
            **{f"b{i}": quantize(n(k[f"b{i}"][pick[f"b{i}"]]), bits=16) for i in range(3)},
            "pool": n(torch.stack([k[f"pool{i}"] for i in range(3)])),
            "hid": n(torch.stack([k[f"hid{i}"] for i in range(3)])),
        }, {})
    # The other recording gets only scores.
    other = []
    for r, (kind, level) in runs.items():
        sound = mix("two", kind or "hiss", level)[0].astype(np.float32)
        with torch.inference_mode():
            scores = [float(s[0]) for s in net(torch.tensor(sound)[None])]
        other.append({"id": r, "noise": kind, "level": level, "scores": scores, "true": None if level is None else si_sdr(sound, voices["two"])})
        print("two", r, [round(s, 2) for s in scores])
    size = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    write_pack("squim-objective", "model", {
        "filters": n(net.encoder.conv1d.weight[pick["enc"], 0]), "weights": n(weights),
    }, {
        "rate": RATE, "samples": N, "noises": NOISES, "levels": LEVELS, "runs": table, "other": other, "pick": pick,
        "mainEnc": main_enc, "mainStep": main_step, "frames": look[0]["enc"].shape[1], "pieces": look[0]["pieces"].shape[2], "piece": net.dprnn.chunk_size,
        "rms": RMS, "alpha": [b[1].alpha.item() for b in net.branches], "bias": [b[2][2].bias.item() for b in net.branches],
        "ranges": [list(b[2][3].val_range) if len(b[2]) > 3 else None for b in net.branches],
        "params": {"enc": size(net.encoder), "dprnn": size(net.dprnn), "branch": size(net.branches[0])},
    })


if __name__ == "__main__":
    main()
