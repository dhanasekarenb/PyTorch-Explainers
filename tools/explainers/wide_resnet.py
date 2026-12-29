"""Record torchvision's pretrained Wide ResNet-50-2 on sample photos, and the real answers of it and of ResNet-50 when a share of the
middle channels is removed."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

from common import write_pack
from resnext import (CREDITS, GPU, PHOTOS, TOP, best, blocks_of, first_filters, layers_of, load, masked, pretrained, put_line, put_maps,
                     put_runs, record, rest, same, samples, size_of, spread, stem_arrays, why, without)

ROWS, MID, STEPS, DRAWS = 12, 6, 16, 5  # maps drawn outside and in the middle, shares of 1/16, random draws


def paper_weights(depth, k):
    """Weights of the paper's network for 32 x 32 pictures and 10 classes: three stages of blocks with two 3x3 layers each."""
    n, total, inp = (depth - 4) // 6, 3 * 16 * 9, 16
    for w in (16 * k, 32 * k, 64 * k):
        for _ in range(n):
            total += 9 * inp * w + 9 * w * w + 2 * inp + 2 * w + (inp * w if inp != w else 0)
            inp = w
    return total + 2 * inp + 10 * inp + 10


@torch.no_grad()
def main():
    W, WP = models.Wide_ResNet50_2_Weights.IMAGENET1K_V2, models.ResNet50_Weights.IMAGENET1K_V2
    net = pretrained(models.wide_resnet50_2, W, "wide_resnet50_2-9ba9bcbe.pth")
    names, tf = W.meta["categories"], W.transforms()
    assert names == WP.meta["categories"] and repr(tf) == repr(WP.transforms())
    BLOCKS = blocks_of(net)
    loaded = {k: load(p, W) for k, p in PHOTOS.items()}
    taken = {k: record(net, x) for k, (_, x) in loaded.items()}
    for k, (_, x) in loaded.items():
        assert torch.allclose(taken[k][3], net(x)[0], atol=1e-4), "the split-up run must equal the real model"
    FILTERS = first_filters(net.conv1.weight, ROWS)
    # A shortcut keeps each channel in its place, so one stage shows the same channels in all its blocks.
    OUT = [best(spread([t[2][i]["out"] for t in taken.values() for i in range(16) if BLOCKS[i][0] == s]), ROWS) for s in range(4)]
    A, B = [[best(spread([F.relu(t[2][i][k]) for t in taken.values()]), MID) for i in range(16)] for k in ("a", "b")]

    model_arrays, meta_blocks = stem_arrays(net, FILTERS), []
    with torch.device("meta"):
        plain = models.resnet50()
    before = [FILTERS if i == 0 else OUT[BLOCKS[i - 1][0]] for i in range(16)]
    for i, ((s, b), (_, p)) in enumerate(zip(BLOCKS, blocks_of(plain))):
        put_line(model_arrays, f"b{i}.a", b.conv1.weight[A[i]][:, before[i], 0, 0], b.bn1, A[i])
        put_line(model_arrays, f"b{i}.b", b.conv2.weight[B[i]][:, A[i]], b.bn2, B[i])
        put_line(model_arrays, f"b{i}.c", b.conv3.weight[OUT[s]][:, B[i], 0, 0], b.bn3, OUT[s])
        r = taken["cat"][2][i]
        side = r["in"].shape[-1]
        assert (p.conv1.in_channels, p.conv3.out_channels) == (b.conv1.in_channels, b.conv3.out_channels) and b.conv2.out_channels == 2 * p.conv2.out_channels
        meta_blocks.append({"stage": s, "in": b.conv1.in_channels, "mid": b.conv2.out_channels, "out": b.conv3.out_channels, "stride": b.conv2.stride[0],
                            "from": side, "side": r["out"].shape[-1], "projection": b.downsample is not None, **layers_of(b, side),
                            "plain": {"mid": p.conv2.out_channels, **layers_of(p, side)}})

    # Which middle channels go first: those whose 3x3 filter has the smallest weights, or a random draw.
    fast = {"wide": pretrained(models.wide_resnet50_2, W, "wide_resnet50_2-9ba9bcbe.pth").to(GPU),
            "plain": pretrained(models.resnet50, WP, "resnet50-11ad3fa6.pth").to(GPU)}
    gen = torch.Generator().manual_seed(0)
    masks = {}
    for k, m in fast.items():
        masks[k] = {}
        for i, (_, b) in enumerate(blocks_of(m)):
            n = b.conv2.out_channels
            orders = [b.conv2.weight.abs().sum((1, 2, 3)).argsort().cpu()] + [torch.randperm(n, generator=gen) for _ in range(DRAWS)]
            masks[k][i] = torch.ones(1 + DRAWS, STEPS, n)
            for d, o in enumerate(orders):
                for step in range(STEPS):
                    masks[k][i][d, step, o[: n * step // STEPS]] = 0

    # The first share at which each drawn middle channel is off, or 16 if it stays to the end.
    leaves = {o: [masks["wide"][i][d][:, B[i]].sum(0).int().tolist() for i in range(16)] for d, o in enumerate(("weak", "random"))}

    photo_meta, used = [], set()
    kept = {k: {o: [0] * STEPS for o in ("weak", "random")} for k in fast}  # photos (or photo draws) that keep the answer, all blocks cut
    single = {k: [0] * STEPS for k in fast}  # the same for one block at a time, weakest first
    for key, (px, x) in loaded.items():
        first, pool, rec, logits = taken[key]
        probs = logits.softmax(0)
        classes = logits.topk(TOP).indices.tolist()
        used.update(classes)
        arrays = {"pixels": px}
        for i, (s, b) in enumerate(BLOCKS):
            r = rec[i]
            put_maps(arrays, f"b{i}.a", r["a"][A[i]])
            put_maps(arrays, f"b{i}.b", r["b"][B[i]])
            put_maps(arrays, f"b{i}.c", r["change"][OUT[s]])
            if b.downsample is not None:
                put_maps(arrays, f"b{i}.skip", r["skip"][OUT[s]])
            more = without(b.conv2.in_channels, A[i])
            arrays[f"ref.b{i}.a"] = rest(b.conv1.weight[A[i]], r["in"], before[i])
            arrays[f"ref.b{i}.b"] = samples(F.conv2d(F.relu(r["a"][more])[None], b.conv2.weight[B[i]][:, more], stride=b.conv2.stride, padding=1)[0])
            arrays[f"ref.b{i}.c"] = rest(b.conv3.weight[OUT[s]], F.relu(r["b"]), B[i])
            arrays[f"ref.b{i}.out"] = samples(r["out"][OUT[s]])
        arrays["ref.first"], arrays["ref.pool"] = samples(first[FILTERS]), samples(pool[FILTERS])
        arrays["ref.averages"] = rec[15]["out"].mean((1, 2))[OUT[3]].numpy()

        gx = x.to(GPU)
        other = None
        for k, m in fast.items():
            whole = m(gx).softmax(1)[0].cpu()
            if k == "wide":
                same(whole, probs)
                goal = classes
            else:
                goal = [whole.argmax().item()]
                other = {"best": goal[0], "share": whole[goal[0]].item()}
            for d, name in enumerate(("weak", "random")):
                each = torch.stack([masked(m, gx, {i: masks[k][i][d]}) for i in range(16)])
                together = masked(m, gx, {i: masks[k][i][d] for i in range(16)})
                same(each[:, 0], whole.expand(16, -1))
                t = put_runs(arrays, f"{k}.{name}", torch.cat([each, together[None]]), goal, used)
                if d == 0:
                    single[k] = [a + b for a, b in zip(single[k], (t[:16] == goal[0]).sum(0).tolist())]
            draws = torch.stack([masked(m, gx, {i: masks[k][i][1 + d] for i in range(16)}) for d in range(DRAWS)])
            put_runs(arrays, f"{k}.draws", draws, goal[:1], used)
            weak = masked(m, gx, {i: masks[k][i][0] for i in range(16)})
            for step in range(STEPS):
                kept[k]["weak"][step] += int(weak[step].argmax() == goal[0])
                kept[k]["random"][step] += int((draws[:, step].argmax(1) == goal[0]).sum())
            print(key, k, names[goal[0]], "all blocks, weakest first", weak[:, goal[0]].numpy().round(2).tolist(), "random", draws[:, :, goal[0]].mean(0).numpy().round(2).tolist(), flush=True)
        reasons = why(arrays, rec[15]["out"], net.fc, logits, classes)
        write_pack("wide-resnet", key, arrays, {"classes": classes, "probs": probs[classes].tolist(), "expSum": logits.double().exp().sum().item(), "why": reasons, "plain": other})
        used.add(other["best"])
        photo_meta.append({"id": key, "best": classes[0], "credit": CREDITS[key]})
    print("kept", kept, "single", single, sep="\n")

    assert paper_weights(28, 10) == 36479194 and paper_weights(28, 1) == 369498  # the counts known for these two networks
    paper = [{"name": f"WRN-28-{k}", "times": k, "widths": [16 * k, 32 * k, 64 * k], "blocks": 4, "params": paper_weights(28, k)} for k in (1, 10)]
    sizes = [size_of("ResNet-50", models.resnet50, WP, middle=64), size_of("Wide ResNet-50-2", models.wide_resnet50_2, W, middle=128),
             size_of("ResNet-101", models.resnet101, models.ResNet101_Weights.IMAGENET1K_V2, middle=64),
             size_of("ResNet-152", models.resnet152, models.ResNet152_Weights.IMAGENET1K_V2, middle=64),
             size_of("Wide ResNet-101-2", models.wide_resnet101_2, models.Wide_ResNet101_2_Weights.IMAGENET1K_V2, middle=128)]
    print(*sizes, *paper, sep="\n")
    write_pack("wide-resnet", "model", model_arrays, {"photos": photo_meta, "sizes": sizes, "paper": paper, "blocks": meta_blocks, "names": {i: names[i] for i in sorted(used)},
        "filters": FILTERS, "outs": OUT, "a": A, "b": B, "leaves": leaves, "kept": kept, "single": single, "steps": STEPS, "draws": DRAWS,
        "mean": tf.mean, "std": tf.std, "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
