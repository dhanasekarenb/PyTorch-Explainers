"""WaveRNN explainer data: the same spectrograms as the Tacotron2 explainer, turned into sound one sample at a time."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import quantize, write_pack  # noqa: E402
from tacotron2 import HOP, MELS, RATE, SENTENCES, bundle, need, write_wav  # noqa: E402

STEPS = 100  # samples drawn at each of the four moments
# `dice`: a random pick by chance, as PyTorch does it. `sure`: always the most likely level.
RUNS = ["dice", "sure"]


def main() -> None:
    import torch
    import torch.nn.functional as F
    from torchaudio.functional import mu_law_decoding

    voc = bundle().get_vocoder()
    net = voc._model
    n = lambda t: t.detach().numpy().astype(np.float32)  # noqa: E731
    # Run tacotron2.py first: it leaves its spectrograms here.
    mels = [m.clone() for k, m in torch.load(need(MELS)).items() if k.endswith("|normal")]
    scaled = [((20 * torch.log10(torch.clamp(torch.exp(m), min=1e-5)) + 100) / 100).clamp(0, 1) for m in mels]
    frames = [m.shape[1] for m in mels]
    batch = torch.nn.utils.rnn.pad_sequence([m.T for m in scaled], batch_first=True).transpose(1, 2)
    B = len(mels)

    def step(x, m, a, h1, h2):
        """One turn of torchaudio's `WaveRNN.infer`, keeping every layer."""
        k = {"in": torch.cat([x, m, a[0]], 1)}
        k["fc"] = net.fc(k["in"])
        _, h1 = net.rnn1(k["fc"].unsqueeze(1), h1)
        k["h1"] = h1[0]
        k["r1"] = k["fc"] + h1[0]
        k["in2"] = torch.cat([k["r1"], a[1]], 1)
        _, h2 = net.rnn2(k["in2"].unsqueeze(1), h2)
        k["h2"] = h2[0]
        k["r2"] = k["r1"] + h2[0]
        k["f1"] = F.relu(net.fc1(torch.cat([k["r2"], a[2]], 1)))
        k["f2"] = F.relu(net.fc2(torch.cat([k["f1"], a[3]], 1)))
        k["logits"] = net.fc3(k["f2"])
        return k, h1, h2

    with torch.inference_mode():
        up, aux = net.upsample(F.pad(batch, (2, 2)))
        up, aux = up.repeat(2, 1, 1), aux.repeat(2, 1, 1)
        total = up.shape[2]
        h1 = torch.zeros(1, 2 * B, 512)
        h2 = torch.zeros(1, 2 * B, 512)
        x = torch.zeros(2 * B, 1)
        levels = torch.zeros(2 * B, total, dtype=torch.long)
        unsure = torch.zeros(2 * B, total)
        chance = torch.zeros(2 * B, total)
        states = []
        torch.manual_seed(0)
        start = time.time()
        for i in range(total):
            if i % HOP == 0:
                states.append((x.clone(), h1.clone(), h2.clone()))
            k, h1, h2 = step(x, up[:, :, i], [aux[:, 32 * j : 32 * j + 32, i] for j in range(4)], h1, h2)
            p = F.softmax(k["logits"], 1)
            pick = torch.cat([torch.multinomial(p[:B], 1), p[B:].argmax(1, keepdim=True)])
            levels[:, i] = pick[:, 0]
            chance[:, i] = p.gather(1, pick)[:, 0]
            unsure[:, i] = -(p * torch.log2(p.clamp(min=1e-20))).sum(1)
            x = 2 * pick.float() / 255 - 1
        print(f"{total} steps for {2 * B} sounds in {time.time() - start:.0f} s")

        # The same start with torchaudio's own function and the same seed.
        torch.manual_seed(0)
        own, _ = net.infer(batch[:, :, :26])
        same = 24 * HOP - 2 * HOP
        assert torch.equal(torch.round((own[:, 0, :same] + 1) * 255 / 2).long(), levels[:B, :same]), "differs from infer"
        start = time.time()
        torch.manual_seed(0)
        net.infer(scaled[0][None])
        alone = time.time() - start
        print(f"{SENTENCES[0]['id']}: {alone:.1f} s for {frames[0] * HOP / RATE:.2f} s of sound")

        # Decoded exactly as the bundle does: samples between levels are cut down to the level below.
        pipe = ((2 * levels.float() / 255 - 1 + 1) * 255 / 2).clamp(0, 255).int()
        waves = mu_law_decoding(pipe, 256)

        # What is drawn: units that move the most over the first sentence's moments.
        best = lambda a, c, lo=0: (a.std(0).topk(c).indices.sort().values + lo).tolist()  # noqa: E731
        net_in = F.pad(batch, (2, 2))
        layers = net.upsample.resnet.melresnet_model
        streams = [layers[2](layers[1](layers[0](net_in)))]
        for block in layers[3:13]:
            streams.append(block(streams[-1]))
        helpers = layers[13](streams[-1])
        rows = best(streams[-1][0].T, 10)
        cols = [best(helpers[0, 32 * j : 32 * j + 32].T, 5) for j in range(4)]
        moments, kept, info = [], {}, []
        for s in range(B):
            T = frames[s]
            w = waves[s, : T * HOP].reshape(T, HOP)
            loud = w.pow(2).mean(1).sqrt()
            u = unsure[s, : T * HOP].reshape(T, HOP).mean(1)
            # Which frames are worth a look: the first one, the loudest, the one with the most open choice, and the last.
            audible = torch.where(loud > 0.25 * loud.max(), u, torch.zeros(T))
            moments.append([0, int(loud.argmax()), int(audible.argmax()), T - 1])

        def replay(row, frame):
            """Runs one moment again from the saved state, with the saved picks."""
            x, h1, h2 = states[frame]
            x, h1, h2 = x[row : row + 1], h1[:, row : row + 1].contiguous(), h2[:, row : row + 1].contiguous()
            out = []
            for i in range(frame * HOP, frame * HOP + STEPS):
                a = [aux[row : row + 1, 32 * j : 32 * j + 32, i] for j in range(4)]
                k, n1, n2 = step(x, up[row : row + 1, :, i], a, h1, h2)
                k.update(b1=h1[0], b2=h2[0], a=torch.cat(a, 1))
                out.append({q: v[0].clone() for q, v in k.items()})
                h1, h2 = n1, n2
                x = 2 * levels[row, i].float().view(1, 1) / 255 - 1
            return {q: torch.stack([o[q] for o in out]) for q in out[0]}

        def gru(cell, x, h, units):
            """For some units: what the input and the old memory add to reset gate, update gate and new idea."""
            index = [g * 512 + u for g in range(3) for u in units]
            a = x @ cell.weight_ih_l0[index].T
            b = h @ cell.weight_hh_l0[index].T
            return torch.stack([a, b], -1).view(len(x), 3, len(units), 2)

        for s in range(B):
            for r in range(2):
                kept[s, r] = [replay(s + r * B, f) for f in moments[s]]
        def movers(q):
            """The units that move the most: four in quiet moments, three in the loudest, three in the most open. Many are busy in only one."""
            chosen = []
            for count, which in ((4, (0, 3)), (3, (1,)), (3, (2,))):
                spread = torch.cat([ms[i][q] for (s, r), ms in kept.items() if s == 0 for i in which]).std(0)
                spread[chosen] = -1
                chosen += spread.topk(count).indices.tolist()
            return sorted(chosen)

        units = {q: movers(q) for q in ("fc", "h1", "h2", "f1", "f2")}
        last_conv = net.upsample.upsample_layers[5]
        partly = net.upsample.upsample_layers[:4](net_in.unsqueeze(1))[:, 0]
        for s in range(B):
            T = frames[s]
            write_pack("wavernn", SENTENCES[s]["id"], {
                "mel": quantize(n(scaled[s]), bits=16),
                "streams": n(torch.stack([v[s, rows, :T] for v in streams])),
                "helpers": n(torch.stack([helpers[s, [32 * j + c for c in cols[j]], :T] for j in range(4)])),
                **{f"unsure.{RUNS[r]}": n(unsure[s + r * B, : T * HOP].reshape(T, HOP).mean(1)) for r in range(2)},
            }, {})
            for r in range(2):
                arrays = {}
                for q, (m, frame) in enumerate(zip(kept[s, r], moments[s])):
                    w1, w2, w0 = net.fc1.weight[units["f1"]], net.fc2.weight[units["f2"]], net.fc.weight[units["fc"]]
                    at = frame * HOP
                    assert torch.allclose(m["logits"].softmax(1).gather(1, levels[s + r * B, at : at + STEPS, None])[:, 0], chance[s + r * B, at : at + STEPS], atol=2e-4)
                    arrays.update({
                        f"{q}.levels": levels[s + r * B, at : at + STEPS].numpy().astype(np.uint8),
                        f"{q}.before": n(m["in"][:, 0]),
                        f"{q}.up": quantize(n(m["in"][:, 1:81]), bits=16),
                        # The last stretching step works on 25 values per frame; two frames of edge stay inside.
                        f"{q}.coarse": n(partly[s, :, (at + 2 * HOP) // 11 - 1 : (at + 2 * HOP) // 11 + STEPS // 11 + 2]),
                        f"{q}.a": n(m["a"][0][[32 * j + c for j in range(4) for c in cols[j]]]),
                        f"{q}.fc": n(torch.stack([m["in"][:, 1:81] @ w0[:, 1:81].T, m["in"][:, 81:] @ w0[:, 81:].T], -1)),
                        f"{q}.g1": n(gru(net.rnn1, m["fc"], m["b1"], units["h1"])),
                        f"{q}.b1": n(m["b1"][:, units["h1"]]),
                        f"{q}.x1": n(m["fc"][:, units["h1"]]),
                        f"{q}.g2": n(gru(net.rnn2, m["in2"], m["b2"], units["h2"])),
                        f"{q}.b2": n(m["b2"][:, units["h2"]]),
                        f"{q}.x2": n(m["r1"][:, units["h2"]]),
                        f"{q}.f1": n(torch.stack([m["r2"] @ w1[:, :512].T, m["a"][:, 64:96] @ w1[:, 512:].T], -1)),
                        f"{q}.f2": n(torch.stack([m["f1"] @ w2[:, :512].T, m["a"][:, 96:] @ w2[:, 512:].T], -1)),
                        f"{q}.logits": quantize(n(m["logits"]), bits=16),
                        f"{q}.ref": n(torch.cat([m[u][:, units[u]] for u in ("fc", "h1", "h2", "f1", "f2")], 1)),
                    })
                write_pack("wavernn", f"{SENTENCES[s]['id']}-{RUNS[r]}", arrays, {})
                w = write_wav(f"wavernn/{SENTENCES[s]['id']}-{RUNS[r]}.wav", RATE, waves[s + r * B, : T * HOP].numpy())
                lv, c = levels[s + r * B, : T * HOP], chance[s + r * B, : T * HOP]
                turns = torch.cat([torch.tensor([-1]), torch.nonzero(lv[1:] != lv[:-1])[:, 0], torch.tensor([len(lv) - 1])])
                info.append({"longest": int(turns.diff().max()), "id": SENTENCES[s]["id"], "run": RUNS[r], "loud": float(np.sqrt((w**2).mean())), "chance": float(c.mean()), "used": int(len(lv.unique())), "still": float((lv[1:] == lv[:-1]).float().mean())})
                print(info[-1])
        gb = lambda c, u: n((c.bias_ih_l0 + c.bias_hh_l0)[[g * 512 + k for g in range(3) for k in u]].view(3, 10))  # noqa: E731
        idea = lambda c, u: n(torch.stack([c.bias_ih_l0[[1024 + k for k in u]], c.bias_hh_l0[[1024 + k for k in u]]]))  # noqa: E731
        write_pack("wavernn", "model", {
            "fc.w": n(net.fc.weight[units["fc"], 0]),
            "fc.b": n(net.fc.bias[units["fc"]]),
            "g1.b": gb(net.rnn1, units["h1"]),
            "g1.idea": idea(net.rnn1, units["h1"]),
            "g2.b": gb(net.rnn2, units["h2"]),
            "g2.idea": idea(net.rnn2, units["h2"]),
            "f1.b": n(net.fc1.bias[units["f1"]]),
            "f2.b": n(net.fc2.bias[units["f2"]]),
            "fc3.w": n(net.fc3.weight[:, units["f2"]]),
            "fc3.b": n(net.fc3.bias),
            "smooth": n(last_conv.weight[0, 0, 0]),
        }, {
            "sentences": [{**s, "frames": f, "moments": m} for s, f, m in zip(SENTENCES, frames, moments)],
            "runs": info,
            "rows": rows,
            "units": units,
            "rate": RATE,
            "hop": HOP,
            "steps": STEPS,
            "timing": {"seconds": alone, "samples": frames[0] * HOP},
            "params": {
                "helpers": sum(p.numel() for p in net.upsample.resnet.parameters()),
                "stretch": sum(p.numel() for p in net.upsample.upsample_layers.parameters()),
                "input": sum(p.numel() for p in net.fc.parameters()),
                "grus": sum(p.numel() for m in (net.rnn1, net.rnn2) for p in m.parameters()),
                "output": sum(p.numel() for m in (net.fc1, net.fc2, net.fc3) for p in m.parameters()),
            },
        })


if __name__ == "__main__":
    main()
