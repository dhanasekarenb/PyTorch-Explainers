"""Record torchaudio's HUBERT_BASE on the two recordings of the Wav2Vec2 page, and group its features here.

The model is not fine-tuned: it gives 768 numbers every 20 ms and no text. The groups are OURS, made with k-means on
these two recordings, to show the idea HuBERT was trained with. They are not the groups its authors used.
"""
import json

import torch

from common import OUT, quantize, write_pack
from wav2vec2 import CLIPS, HOP, RATE, SECONDS, blocks, clips, front, load, q16

ID, LAYER, GROUPS = "hubert", 6, 12  # the layer the authors took the groups for this model from


def unit(x, mean):
    """Take away what all moments have in common, then give every moment the same length."""
    x = x - mean
    return x / x.norm(dim=1, keepdim=True)


def group(x, k, tries=20):
    """k-means: every moment joins the nearest centre, every centre moves to the middle of its moments. Best of a few starts."""
    best = None
    for seed in range(tries):
        g = torch.Generator().manual_seed(seed)
        c = x[torch.randint(len(x), (1,), generator=g)]
        while len(c) < k:  # later starts far away from earlier ones
            c = torch.cat([c, x[torch.multinomial(torch.cdist(x, c).min(1).values ** 2, 1, generator=g)]])
        steps = []
        while True:
            a = torch.cdist(x, c).argmin(1)
            steps.append((a, c))
            if len(steps) > 1 and torch.equal(a, steps[-2][0]):
                break
            c = torch.stack([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
        cost = (torch.cdist(x, c).min(1).values ** 2).sum().item()
        if best is None or cost < best[0]:
            best = (cost, steps)
    return best[1]


if __name__ == "__main__":
    from torchaudio.pipelines import HUBERT_BASE as B

    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    net, xs = load(B), clips(ID)
    m1, p1, meta1 = front(net, xs)
    m2, p2, meta2, runs = blocks(net, xs)
    T = runs["voices"]["last"].shape[0]
    # How alike any two moments of both recordings are, after the convolutions and after every block.
    layers = [[net.feature_extractor(xs[c["id"]], None)[0][0] for c in CLIPS]] + [[runs[c["id"]]["layers"][i]["out"] for c in CLIPS] for i in range(12)]
    model, alike = {**m1, **m2}, {}
    for i, l in enumerate(layers):
        x = torch.cat(l)
        u = unit(x, x.mean(0))
        alike[f"alike{i}"] = (((u @ u.T).clamp(-1, 1) + 1) / 2 * 255).round().byte().numpy(), -1, 1
    x = torch.cat(layers[LAYER])
    mean = x.mean(0)
    u = unit(x, mean)
    steps = group(u, GROUPS)
    # Largest group first, so that the numbers mean something.
    order = torch.bincount(steps[-1][0], minlength=GROUPS).argsort(descending=True, stable=True)
    rank = order.argsort()
    centres = steps[-1][1][order]
    # A flat map: the two directions in which the 768 numbers differ most.
    flat = torch.linalg.svd(u - u.mean(0), full_matrices=False)
    axes = flat.Vh[:2]
    onto = lambda v: (v - u.mean(0)) @ axes.T
    model |= {"unit": q16(u), "centres": centres.numpy(), "map": onto(u).numpy(),
              "km.group": torch.stack([rank[a] for a, _ in steps]).byte().numpy(), "km.map": torch.stack([onto(c[order]) for _, c in steps]).numpy()}
    near = lambda v: torch.cdist(v, centres).argmin(1)
    now = near(u)
    assert torch.equal(now, rank[steps[-1][0]])
    # The experiment: silence a fifth of a second, run the whole model again, see which group every moment falls in.
    hide = {"width": 0.2, "every": 0.1, "runs": {}}
    for n, c in enumerate(CLIPS):
        k, own = c["id"], u[n * T : (n + 1) * T]
        hide["runs"][k] = []
        for i in range(int((SECONDS - hide["width"]) / hide["every"] + 1e-6) + 1):
            y = xs[k].clone()
            s = round(i * hide["every"] * RATE)
            y[:, s : s + round(hide["width"] * RATE)] = 0
            v = unit(net.extract_features(y, num_layers=LAYER)[0][-1][0], mean)
            hide["runs"][k].append({"group": near(v).tolist(), "alike": [round(a, 3) for a in (v * own).sum(1).tolist()]})
        a = {**p1[k], **p2[k]}
        write_pack(ID, k, {n: v for n, v in a.items() if not n.endswith(".share")}, {})
    other = json.loads((OUT / "wav2vec2" / "model.json").read_text())["meta"]["labels"]
    letters = {c["id"]: json.loads((OUT / "wav2vec2" / f"{c['id']}.json").read_text())["meta"]["best"] for c in CLIPS}
    write_pack(ID, "alike", alike, {})
    write_pack(ID, "model", model, {**meta1, **meta2, "clips": CLIPS, "seconds": SECONDS, "rate": RATE, "hop": HOP, "layer": LAYER, "groups": GROUPS, "group": now.tolist(),
        "flat": (flat.S[:2].square().sum() / flat.S.square().sum()).item(), "hide": hide, "labels": other, "letters": letters,
        "params": sum(p.numel() for p in net.parameters()), "frontParams": sum(p.numel() for p in net.feature_extractor.parameters()), "torch": torch.__version__.split('+')[0]})
    count = lambda n: torch.bincount(now[n * T : (n + 1) * T], minlength=GROUPS).tolist()
    print("iterations", len(steps), "in map", flat.S[:2].square().sum() / flat.S.square().sum(), "\nA", count(0), "\nB", count(1))
    for n, c in enumerate(CLIPS):
        base = now[n * T : (n + 1) * T].tolist()
        text = "".join(" " if b == 0 else other[b] for b in letters[c["id"]])
        print(text, "\n" + "".join(chr(97 + g) for g in base))
        for i, r in enumerate(hide["runs"][c["id"]]):
            a = round(i * 0.1 * RATE / HOP)
            print(f"{i * 0.1:.1f}", "kept", sum(x == y for x, y in zip(r["group"][a : a + 10], base[a : a + 10])), "of 10, outside", sum(x != y for x, y in zip(r["group"], base)), "changed in all, alike", round(sum(r["alike"][a : a + 10]) / 10, 2))
