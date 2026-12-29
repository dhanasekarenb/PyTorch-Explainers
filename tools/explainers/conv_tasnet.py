"""Conv-TasNet explainer data: two voices mixed by us, so the true voices are known, and split again by the trained model."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import quantize, write_pack  # noqa: E402
from tacotron2 import HUB, SOUNDS, need, read_wav, si_sdr, write_wav  # noqa: E402

RATE, STRIDE, LENGTH = 8000, 8, 27200  # 3.4 s
DRAWN = 10
POOL = 10  # frames per column of the large pictures


def voices() -> dict:
    """Both recordings at 8,000 Hz, equally loud."""
    from scipy.signal import resample_poly

    out = {}
    for name in ("voices", "librispeech"):
        rate, a = read_wav(SOUNDS / f"speech-{name}.wav")
        a = resample_poly(a[0], 1, rate // RATE)
        out[name] = a / np.sqrt((a**2).mean()) * 0.06
    return out


def mixes() -> list:
    v = voices()
    a, b = v["voices"], v["librispeech"]
    return [
        {"id": "two", "true": [a[:LENGTH], b[:LENGTH]]},
        {"id": "quiet", "true": [a[:LENGTH] * 10 ** (-10 / 20), b[:LENGTH]]},
        {"id": "same", "true": [b[:LENGTH], b[LENGTH : 2 * LENGTH]]},
    ]


def main() -> None:
    import torch
    from torchaudio.pipelines import CONVTASNET_BASE_LIBRI2MIX as bundle

    need(HUB / "torchaudio/models/conv_tasnet_base_libri2mix.pt")
    torch.set_num_threads(4)
    net = bundle.get_model()
    gen = net.mask_generator
    n = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731

    filters = n(net.encoder.weight[:, 0])
    centre = np.abs(np.fft.rfft(filters, 512)).argmax(1) * RATE / 512
    order = np.lexsort((np.arange(512), centre))  # lowest pitch first

    @torch.inference_mode()
    def run(mix):
        x = torch.tensor(mix, dtype=torch.float32)[None, None]
        k = {"feats": net.encoder(x)}
        h = gen.input_conv(gen.input_norm(k["feats"]))
        k["state"], k["skip"], k["tap_in"], k["tap_out"], k["busy"] = [h[0]], [], [], [], []
        for block in gen.conv_layers:
            c = block.conv_layers
            before = c[2](c[1](c[0](h)))
            tapped = c[3](before)
            after = c[5](c[4](tapped))
            k["tap_in"].append(before[0])
            k["tap_out"].append(tapped[0])
            k["skip"].append(block.skip_out(after)[0])
            if block.res_out is not None:
                h = h + block.res_out(after)
                k["state"].append(h[0])
        k["sum"] = torch.stack(k["skip"]).sum(0)
        k["bent"] = gen.output_prelu(k["sum"])
        k["logits"] = gen.output_conv(k["bent"][None])[0].view(2, 512, -1)
        k["masks"] = torch.relu(k["logits"])
        k["masked"] = k["masks"] * k["feats"]
        out = net.decoder(k["masked"])[:, 0]
        # Only the frame that starts later in each pair: what frame t puts into its first eight samples.
        w = net.decoder.weight[:, 0]
        pieces = torch.einsum("sft,fk->stk", k["masked"], w)
        k["late"] = pieces[:, :-1, STRIDE:].reshape(2, -1)
        k["early"] = pieces[:, 1:, :STRIDE].reshape(2, -1)
        assert torch.allclose(k["late"] + k["early"], out, atol=2e-3 * float(out.abs().max()))
        # Against torchaudio's own forward pass.
        assert torch.allclose(net(x)[0], out, rtol=1e-3, atol=1e-3 * float(out.abs().max()))
        k["out"] = out
        k["feats"] = k["feats"][0]
        return k

    done = [(m, run(m["true"][0] + m["true"][1])) for m in mixes()]
    # Many filters only inform the mask network: their own mask is 0 all the time.
    never = torch.stack([(k["masks"] == 0).all(2).all(0) for _, k in done]).all(0).numpy()
    # Ten filters over the whole range of pitch: of each tenth, the one that carries the most sound to the outputs.
    power = torch.stack([k["masked"].pow(2).mean((0, 2)) for _, k in done]).sum(0).numpy()
    drawn = [int(part[power[part].argmax()]) for part in np.array_split(order, DRAWN)]
    # The rows of the 128 that move the most in the sum, and one middle row per block that uses all three taps.
    first = done[0][1]
    rows = sorted(first["bent"].std(1).topk(DRAWN).indices.tolist())
    one = int(first["bent"].std(1).argmax())
    middle = []
    for i, block in enumerate(gen.conv_layers):
        w = block.conv_layers[3].weight[:, 0].abs()
        middle.append(int((w.min(1).values * first["tap_in"][i].std(1)).argmax()))
    W = gen.output_conv.weight[:, :, 0]

    pool = lambda a: a[:, : a.shape[1] // POOL * POOL].reshape(a.shape[0], -1, POOL).mean(2)  # noqa: E731
    pairs = lambda a: a.reshape(256, 2, -1).mean(1)  # noqa: E731
    info = []
    for m, k in done:
        truth = [np.asarray(t, dtype=np.float32) for t in m["true"]]
        mix = truth[0] + truth[1]
        raw = n(k["out"])
        # The model does not say which voice is which: take the order that fits.
        best = max(((0, 1), (1, 0)), key=lambda p: sum(si_sdr(raw[p[i]], truth[i]) for i in (0, 1)))
        out = raw[list(best)]
        # Its loudness means nothing either, so each output is made as loud as the voice it should be.
        gain = [float(out[i] @ truth[i] / (out[i] @ out[i])) for i in (0, 1)]
        names = [("mix", mix)] + [(f"true{i + 1}", truth[i]) for i in (0, 1)] + [(f"out{i + 1}", out[i] * gain[i]) for i in (0, 1)]
        kept = {name: write_wav(f"conv-tasnet/{m['id']}-{name}.wav", RATE, a)[0] for name, a in names}
        score = {
            "before": [si_sdr(kept["mix"], kept[f"true{i}"]) for i in (1, 2)],
            "after": [si_sdr(kept[f"out{i}"], kept[f"true{i}"]) for i in (1, 2)],
        }
        assert np.allclose(score["after"], [si_sdr(out[i], truth[i]) for i in (0, 1)], atol=0.1)
        info.append({"id": m["id"], **score, "order": list(best), "gain": gain, "top": [float(np.quantile(n(k["masks"][b]), 0.995)) for b in best]})
        print(info[-1])
        F = n(k["feats"])
        write_pack("conv-tasnet", m["id"], {
            "feats": quantize(pairs(pool(np.abs(F[order])))),
            **{f"mask{i + 1}": quantize(pairs(pool(n(k["masks"][b])[order]))) for i, b in enumerate(best)},
            "f": quantize(F[drawn], bits=16),
            "logit": quantize(n(k["logits"][list(best)][:, drawn]), bits=16),
            "state": quantize(np.stack([pool(n(s[rows])) for s in k["state"]])),
            "taps": quantize(np.stack([n(k["tap_in"][i][c]) for i, c in enumerate(middle)]), bits=16),
            "tapped": quantize(np.stack([n(k["tap_out"][i][c]) for i, c in enumerate(middle)]), bits=16),
            "skip": quantize(np.stack([n(s[one]) for s in k["skip"]]), bits=16),
            "sum": quantize(n(k["sum"][rows]), bits=16),
            "late": quantize(n(k["late"][list(best)]) * np.array(gain, np.float32)[:, None], bits=16),
        }, {})
    tap = [b.conv_layers[3] for b in gen.conv_layers]
    write_pack("conv-tasnet", "model", {
        "enc": filters[drawn],
        "dec": n(net.decoder.weight[drawn, 0]),
        "tap.w": np.stack([n(t.weight[c, 0]) for t, c in zip(tap, middle)]),
        "tap.b": np.array([t.bias[c].item() for t, c in zip(tap, middle)], np.float32),
        "out.w": np.stack([n(W[[v * 512 + f for f in drawn]][:, rows]) for v in (0, 1)]),
        "out.b": np.stack([n(gen.output_conv.bias[[v * 512 + f for f in drawn]]) for v in (0, 1)]),
    }, {
        "mixes": info,
        "rate": RATE, "stride": STRIDE, "length": LENGTH, "frames": first["feats"].shape[1], "pool": POOL,
        "hz": [float(centre[f]) for f in drawn], "place": [int(np.where(order == f)[0][0]) for f in drawn],
        "never": int(never.sum()), "low": int((centre < 1000).sum()),
        "rows": rows, "one": rows.index(one), "gaps": [t.dilation[0] for t in tap],
        "bend": gen.output_prelu.weight.item(),
        "shut": [float((k["masks"] == 0).float().mean()) for _, k in done],
        "params": {
            "encoder": sum(p.numel() for p in net.encoder.parameters()),
            "first": sum(p.numel() for m in (gen.input_norm, gen.input_conv) for p in m.parameters()),
            "blocks": sum(p.numel() for p in gen.conv_layers.parameters()),
            "last": sum(p.numel() for m in (gen.output_prelu, gen.output_conv) for p in m.parameters()),
            "decoder": sum(p.numel() for p in net.decoder.parameters()),
        },
    })


if __name__ == "__main__":
    main()
