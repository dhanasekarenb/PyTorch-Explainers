"""Record torchvision's pretrained SSD300 on sample photos: its maps, every candidate box, the sums behind them, and what PyTorch
answers when one map size is left out. The helpers at the top are shared with ssdlite.py, retinanet.py and fcos.py."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import detection
from torchvision.transforms.functional import convert_image_dtype, pil_to_tensor

from common import OUT, quantize, write_pack

torch.set_num_threads(4)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
# The rocket photo of the other explainers is left out: none of the four models finds anything real in it.
PHOTOS = {"coffee": sk / "coffee.png", "cat": sk / "chelsea.png", "astronaut": sk / "astronaut.png",
          "temple": sl / "china.jpg", "flower": sl / "flower.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "astronaut": "NASA, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0, cropped", "temple": "danielbuechele on Flickr, CC BY 2.0, cropped"}


def load_net(build, weights, file):
    path = Path.home() / ".cache/torch/hub/checkpoints" / file
    assert weights.url.endswith(file) and path.exists(), "the weights must be on disk already"
    net = getattr(detection, build)(weights=None, weights_backbone=None)
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval()


def photo(key):
    return convert_image_dtype(pil_to_tensor(Image.open(PHOTOS[key]).convert("RGB")), torch.float)


def small(maps, most=76):
    """Maps for drawing only: big ones are averaged down."""
    k = max(1, int(np.ceil(max(maps.shape[1:]) / most)))
    return F.avg_pool2d(maps[None], k, ceil_mode=True)[0] if k > 1 else maps


def distinct(stacks, n):
    """The n channels that vary most over the photos, without near copies of each other. `stacks` holds one C x H x W per photo."""
    stacks = [small(s, 40) for s in stacks]
    score = sum(F.normalize(s.std((1, 2)) if s[0].numel() > 1 else s.flatten(1).abs().amax(1), dim=0) for s in stacks)
    flat = torch.cat([s.flatten(1) for s in stacks], 1)
    unit = F.normalize(flat - flat.mean(1, keepdim=True), dim=1)
    for near in (0.8, 0.95, 2):
        chosen = []
        for c in score.argsort(descending=True).tolist():
            if all((unit[c] @ unit[d]).abs() < near for d in chosen):
                chosen.append(c)
            if len(chosen) == n:
                return sorted(chosen)
    raise AssertionError("not enough maps")


def window(conv, x, r, k):
    """The values under a filter, C x 3 x 3. Outside the map counts as 0."""
    s, p, d = conv.stride[0], conv.padding[0], conv.dilation[0]
    out = torch.zeros(x.shape[0], conv.kernel_size[0], conv.kernel_size[1])
    for i in range(out.shape[1]):
        for j in range(out.shape[2]):
            y, z = r * s - p + i * d, k * s - p + j * d
            if 0 <= y < x.shape[1] and 0 <= z < x.shape[2]:
                out[:, i, j] = x[:, y, z]
    return out


def bn_line(bn, c):
    slope = bn.weight[c] / torch.sqrt(bn.running_var[c] + bn.eps)
    return [slope.item(), (bn.bias[c] - bn.running_mean[c] * slope).item()]


def explain(conv, x, c, r, k, top=6):
    """One output cell as a sum a reader can follow. A 3x3 filter: one subtotal per place, over all maps. A 1x1 filter: the
    strongest maps and the rest."""
    r, k = int(r), int(k)
    win = window(conv, x, r, k)
    bias = conv.bias[c].item() if conv.bias is not None else 0.0
    if conv.kernel_size[0] == 3:
        products = win * conv.weight[c]
        return {"cell": [r, k], "maps": x.shape[0], "parts": products.sum(0).flatten().tolist(), "bias": bias}
    v, w = win[:, 0, 0], conv.weight[c][:, 0, 0]
    order = (v * w).abs().topk(min(top, len(v))).indices
    return {"cell": [r, k], "maps": x.shape[0], "top": [[i, v[i].item(), w[i].item()] for i in order.tolist()],
            "rest": ((v * w).sum() - (v * w)[order].sum()).item(), "bias": bias}


def peak(m):
    i = m.abs().argmax().item()
    return i // m.shape[1], i % m.shape[1]


def rounded(o, digits=6):
    if isinstance(o, float):
        return round(o, digits)
    if isinstance(o, dict):
        return {k: rounded(v, digits) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rounded(v, digits) for v in o]
    return o


def pack_run(arrays, name, scores, deltas, limit, background, every=False):
    """All (box, class) pairs above `limit`. `every`: the page has the moves of all boxes already."""
    use = scores.clone()
    if background:
        use[:, 0] = 0
    a, label = torch.where(use > limit)
    boxes, at = a.unique(return_inverse=True)
    assert len(boxes) < 65536
    arrays[f"{name}.anchor"] = boxes.numpy().astype(np.float32)
    if not every:
        arrays[f"{name}.delta"] = deltas[boxes].numpy()
    arrays[f"{name}.at"] = at.numpy().astype(np.uint16)
    arrays[f"{name}.label"] = label.numpy().astype(np.uint8)
    arrays[f"{name}.score"] = use[a, label].numpy()
    return use


def pick(use, most=150):
    """The stronger candidates, for which every class score is saved."""
    best = use.max(1).values
    order = best.argsort(descending=True)[:most]
    return order[best[order] > 0.1]


def answers(net, finish, settings):
    """What PyTorch answers for each (score limit, overlap limit), as rows of box, label and score."""
    old, out = (net.score_thresh, net.nms_thresh), []
    for net.score_thresh, net.nms_thresh in settings:
        r = finish()
        out.append(torch.cat([r["boxes"], r["labels"][:, None].float(), r["scores"][:, None]], 1).numpy())
    net.score_thresh, net.nms_thresh = old
    return out


def add_answers(arrays, name, rows):
    for i, r in enumerate(rows):
        arrays[f"{name}.answer{i}"] = r.astype(np.float32) if len(r) else np.zeros((1, 6), np.float32)


def cost(module, *x):
    """Weights and multiplications of all convolutions, counted while PyTorch runs them."""
    total = {"weights": 0, "mults": 0}

    def count(m, _, out):
        total["weights"] += m.weight.numel()
        total["mults"] += m.weight.numel() * out.shape[2] * out.shape[3]

    hooks = [m.register_forward_hook(count) for m in module.modules() if isinstance(m, nn.Conv2d)]
    module(*x)
    for h in hooks:
        h.remove()
    return total


def published(weights):
    m = weights.meta
    return {"params": m["num_params"], "ops": m["_ops"], "map": m["_metrics"]["COCO-val2017"]["box_map"]}


def preset_levels(net, features, size):
    """Everything the page needs to place SSD's preset boxes itself."""
    g, levels, start = net.anchor_generator, [], 0
    for k, f in enumerate(features):
        wh = g._wh_pairs[k].clamp(0, 1) if g.clip else g._wh_pairs[k]
        rows, cols = f.shape[-2:]
        levels.append({"rows": rows, "cols": cols, "channels": f.shape[1], "start": start, "per": len(wh), "wh": wh.tolist(),
                       "cells": size / g.steps[k] if g.steps is not None else cols})
        start += rows * cols * len(wh)
    return levels


def main():
    W = detection.SSD300_VGG16_Weights.COCO_V1
    net = load_net("ssd300_vgg16", W, "ssd300_vgg16_coco-b556d3b4.pth")
    vgg, extra = net.backbone.features, net.backbone.extra
    names, LIMIT = W.meta["categories"], net.score_thresh
    # The columns on the board: the last convolution (and its ReLU) of each part of VGG that is drawn.
    COLUMNS = [("Part 1", 2), ("Part 2", 7), ("Part 3", 14), ("Part 4", 21)]
    MAKERS = {1: (extra[0], 7, 3), 2: (extra[1], None, 2), 3: (extra[2], None, 2), 4: (extra[3], None, 2), 5: (extra[4], None, 2)}
    SETTINGS = [(LIMIT, net.nms_thresh), (0.3, net.nms_thresh), (0.1, 0.3), (0.05, 0.7)]
    with torch.no_grad():
        recs = {}
        for key in PHOTOS:
            x = photo(key)
            images, _ = net.transform([x])
            y, seen = images.tensors, {}
            for i, layer in enumerate(vgg):
                if isinstance(layer, nn.Conv2d):
                    seen[i] = y[0]
                y = layer(y.clone())  # the ReLUs work in place
                seen[f"out{i}"] = y[0]
            features = list(net.backbone(images.tensors).values())
            recs[key] = {"x": x, "images": images, "seen": {k: v for k, v in seen.items() if k in [c for _, c in COLUMNS] + [f"out{c + 1}" for _, c in COLUMNS]}, "features": features}
        cols = [distinct([r["seen"][f"out{c + 1}"] for r in recs.values()], 10) for _, c in COLUMNS]
        used = [distinct([r["features"][k][0] for r in recs.values()], 4) for k in range(6)]
        photos = []
        for key, rec in recs.items():
            images, features, seen = rec["images"], rec["features"], rec["seen"]
            head = net.head(features)
            anchors = net.anchor_generator(images, features)
            logits, deltas = head["cls_logits"][0], head["bbox_regression"][0]
            arrays, sums = {"delta": deltas.numpy()}, {"cols": [], "used": []}
            for (_, c), chosen in zip(COLUMNS, cols):
                out = seen[f"out{c + 1}"][chosen]
                arrays[f"col{len(sums['cols'])}"] = quantize(small(out).numpy())
                sums["cols"].append([{**explain(vgg[c], seen[c], ch, *peak(m)), "act": "relu", "out": m[peak(m)].item()} for ch, m in zip(chosen, out)])
            raw = seen["out22"]
            length = raw.norm(dim=0)
            for k, chosen in enumerate(used):
                out = features[k][0][chosen]
                arrays[f"map{k}"] = quantize(out.numpy(), bits=16)
                if k == 0:  # map 1 is not a new convolution: every cell is brought to length 1, then each map gets its own learned scale
                    row = []
                    for ch, m in zip(chosen, out):
                        r, q = peak(m)
                        row.append({"cell": [r, q], "maps": 512, "raw": raw[ch, r, q].item(), "length": length[r, q].item(), "scale": net.backbone.scale_weight[ch].item(), "out": m[r, q].item()})
                else:
                    block, sub, last = MAKERS[k]
                    y = features[k - 1][0][None] if k > 1 else raw[None]
                    todo = list(block)[:-1] + list(block[sub]) if sub else list(block)
                    for layer in todo[: -2]:
                        y = layer(y.clone())
                    conv = todo[-2]
                    assert torch.allclose(F.relu(conv(y))[0], features[k][0], atol=1e-3)
                    row = [{**explain(conv, y[0], ch, *peak(m)), "act": "relu", "out": m[peak(m)].item()} for ch, m in zip(chosen, out)]
                sums["used"].append(row)
            scores = logits.softmax(1)
            use = pack_run(arrays, "run", scores, deltas, LIMIT, True, every=True)
            best = use.max(1)
            arrays["best.score"], arrays["best.label"] = best.values.numpy(), best.indices.numpy().astype(np.uint8)
            levels = preset_levels(net, features, 300)
            assert levels[-1]["start"] + levels[-1]["per"] == len(logits)
            picks = pick(use)
            parts = []
            for a in picks.tolist():
                k = max(i for i, l in enumerate(levels) if l["start"] <= a)
                l = levels[k]
                cell, slot = divmod(a - l["start"], l["per"])
                e = explain(net.head.classification_head.module_list[k], features[k][0], slot * 91 + best.indices[a].item(), *divmod(cell, l["cols"]))
                assert abs(sum(e["parts"]) + e["bias"] - logits[a, best.indices[a]].item()) < 1e-2
                parts.append(e["parts"] + [e["bias"]])
            arrays["pick.anchor"] = picks.numpy().astype(np.float32)
            arrays["pick.logits"] = logits[picks].numpy()
            arrays["pick.parts"] = np.array(parts, np.float32)
            size = [rec["x"].shape[-2:]]

            def finish(l=logits):
                return net.transform.postprocess(net.postprocess_detections({"cls_logits": l[None], "bbox_regression": deltas[None]}, anchors, images.image_sizes), images.image_sizes, size)[0]

            rows = answers(net, finish, SETTINGS)
            real = net([rec["x"]])[0]
            assert torch.equal(real["scores"], torch.tensor(rows[0][:, 5])) and torch.equal(real["boxes"], torch.tensor(rows[0][:, :4]))
            add_answers(arrays, "run", rows)
            # The experiment: the same network, but the boxes of one map size never reach the answer.
            for k, l in enumerate(levels):
                mask = torch.ones(len(logits), dtype=torch.bool)
                mask[l["start"] : l["start"] + l["rows"] * l["cols"] * l["per"]] = False
                r = net.transform.postprocess(net.postprocess_detections({"cls_logits": logits[None, mask], "bbox_regression": deltas[None, mask]}, [anchors[0][mask]], images.image_sizes), images.image_sizes, size)[0]
                add_answers(arrays, f"without{k}", [torch.cat([r["boxes"], r["labels"][:, None].float(), r["scores"][:, None]], 1).numpy()])
                print("  without", k + 1, [(names[a], round(s, 2)) for a, s in zip(r["labels"].tolist(), r["scores"].tolist()) if s > 0.3])
            pick_rows = np.linspace(0, len(logits) - 1, 200).astype(int)
            arrays["ref.at"], arrays["ref.box"] = pick_rows.astype(np.float32), net.box_coder.decode_single(deltas, anchors[0])[pick_rows].numpy()
            arrays["ref.preset"] = anchors[0][pick_rows].numpy()
            h, w = size[0]
            write_pack("ssd", key, arrays, {"sums": rounded(sums), "pairs": int((use > LIMIT).sum())})
            photos.append({"id": key, "credit": CREDITS[key], "w": w, "h": h, "net": [300, 300]})
            Image.open(PHOTOS[key]).convert("RGB").save(OUT / "ssd" / f"{key}.jpg", quality=90)
            print(key, [(names[a], round(s, 2)) for a, s in zip(real["labels"].tolist(), real["scores"].tolist()) if s > 0.3], len(picks))
        x = recs["cat"]["images"].tensors
        whole = cost(net.backbone, x), cost(net.head, recs["cat"]["features"])
    write_pack("ssd", "model", {"scale": net.backbone.scale_weight.detach().numpy()},
               {"photos": photos, "names": names, "levels": levels, "columns": [{"name": n, "channels": vgg[c].out_channels, "drawn": d, "side": recs["cat"]["seen"][f"out{c + 1}"].shape[-1]} for (n, c), d in zip(COLUMNS, cols)],
                "used": used, "coder": list(net.box_coder.weights), "limits": {"score": LIMIT, "iou": net.nms_thresh, "topk": net.topk_candidates, "most": net.detections_per_img},
                "settings": SETTINGS, "scales": net.anchor_generator.scales, "ratios": net.anchor_generator.aspect_ratios, "published": published(W), "cost": {"backbone": whole[0], "head": whole[1]},
                "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
