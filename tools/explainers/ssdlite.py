"""Record torchvision's pretrained SSDlite on sample photos: its maps, every candidate box, the cheap two-step heads and what they
cost next to SSD, and what PyTorch answers when the depthwise filters may not look at their neighbours."""
import copy

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import detection

from common import quantize, write_pack
from ssd import (CREDITS, PHOTOS, add_answers, answers, bn_line, cost, distinct, explain, load_net, pack_run, peak, photo, pick,
                 preset_levels, published, rounded, small)

W = detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
net = load_net("ssdlite320_mobilenet_v3_large", W, "ssdlite320_mobilenet_v3_large_coco-a79551df.pth")
names, front, tail, extra = W.meta["categories"], net.backbone.features[0], net.backbone.features[1], net.backbone.extra
LIMIT = 0.01  # the model's own limit of 0.001 lets nearly every box through; the page starts at 0.01 and says so
SETTINGS = [(LIMIT, net.nms_thresh), (0.3, net.nms_thresh), (0.1, 0.3), (0.05, 0.7)]
COLUMNS = [("First layer", 0), ("Block 3", 3), ("Block 6", 6), ("Block 12", 12)]
heads = net.head.classification_head.module_list, net.head.regression_head.module_list


def last_sum(module, x, c, m):
    """The last convolution of a block at the strongest cell: sum, batch norm, activation, shortcut."""
    at = peak(m)
    if hasattr(module, "block"):
        y, end, add = module.block[:-1](x[None])[0], module.block[-1], module.use_res_connect
    elif len(module) and isinstance(module[-1], nn.Sequential):
        y, end, add = module[:-1](x[None])[0], module[-1], False
    else:
        y, end, add = x, module, False
    act = {nn.Hardswish: "hardswish", nn.ReLU6: "relu6"}.get(type(end[-1]), "")
    return {**explain(end[0], y, c, *at), "line": bn_line(end[1], c), "act": act, "add": x[(c, *at)].item() if add else None, "out": m[at].item()}


with torch.no_grad():
    recs = {}
    for key in PHOTOS:
        x = photo(key)
        images, _ = net.transform([x])
        y, seen = images.tensors, {}
        for i, block in enumerate(front):
            if i in [c for _, c in COLUMNS]:
                seen[i] = y[0]
            if i == len(front) - 1:
                seen["map0"] = y[0]
            y = block(y)
            if i in seen:
                seen[f"out{i}"] = y[0]
        for i, block in enumerate(tail):
            if i == len(tail) - 1:
                seen["map1"] = y[0]
            y = block(y)
        recs[key] = {"x": x, "images": images, "seen": seen, "features": list(net.backbone(images.tensors).values())}
    cols = [distinct([r["seen"][f"out{c}"] for r in recs.values()], 10) for _, c in COLUMNS]
    used = [distinct([r["features"][k][0] for r in recs.values()], 4) for k in range(6)]
    weights = {}
    for k, chosen in enumerate(used):
        d = heads[0][k][0]
        weights[f"depth{k}"] = d[0].weight[chosen, 0].numpy()
        weights[f"line{k}"] = np.array([bn_line(d[1], c) for c in chosen], np.float32)
    alone = copy.deepcopy(net.head)  # the experiment: every depthwise filter keeps only its middle weight
    for m in alone.modules():
        if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
            middle = m.weight[:, :, 1, 1].clone()
            m.weight.zero_()
            m.weight[:, :, 1, 1] = middle
    photos = []
    for key, rec in recs.items():
        images, features, seen = rec["images"], rec["features"], rec["seen"]
        anchors, size = net.anchor_generator(images, features), [rec["x"].shape[-2:]]
        levels = preset_levels(net, features, 320)
        arrays, sums = {}, {"cols": [], "used": []}
        for j, ((_, c), chosen) in enumerate(zip(COLUMNS, cols)):
            out = seen[f"out{c}"][chosen]
            arrays[f"col{j}"] = quantize(small(out).numpy())
            sums["cols"].append([last_sum(front[c], seen[c], ch, m) for ch, m in zip(chosen, out)])
        for k, chosen in enumerate(used):
            out = features[k][0][chosen]
            arrays[f"map{k}"] = quantize(out.numpy(), bits=16)
            module, x = [(front[-1], seen["map0"]), (tail[-1], seen["map1"])][k] if k < 2 else (extra[k - 2], features[k - 1][0])
            sums["used"].append([last_sum(module, x, ch, m) for ch, m in zip(chosen, out)])
            f = heads[0][k][0](features[k])[0][chosen].flatten(1)
            arrays[f"ref.filtered{k}"] = f[:, :: max(1, f.shape[1] // 40)][:, :40].numpy()
        pairs = {}
        for name, head in (("run", net.head), ("alone", alone)):
            o = head(features)
            logits, deltas = o["cls_logits"][0], o["bbox_regression"][0]
            use = pack_run(arrays, name, logits.softmax(1), deltas, LIMIT, True, every=name == "run")
            pairs[name] = int((use > LIMIT).sum())

            def finish():
                return net.transform.postprocess(net.postprocess_detections({"cls_logits": logits[None], "bbox_regression": deltas[None]}, anchors, images.image_sizes), images.image_sizes, size)[0]

            add_answers(arrays, name, answers(net, finish, SETTINGS))
            r = finish()
            print(key, name, pairs[name], [(names[a], round(s, 2)) for a, s in zip(r["labels"].tolist(), r["scores"].tolist()) if s > 0.25][:9])
            picks, best = pick(use), use.max(1)
            arrays[f"{name}.pick.anchor"] = picks.numpy().astype(np.float32)
            arrays[f"{name}.pick.logits"] = logits[picks].numpy()
            if name == "alone":
                continue
            real = net([rec["x"]])[0]
            assert torch.equal(real["scores"], r["scores"]) and torch.equal(real["boxes"], r["boxes"]), "the split-up run must equal the real model"
            arrays["delta"] = deltas.numpy()
            arrays["best.score"], arrays["best.label"] = best.values.numpy(), best.indices.numpy().astype(np.uint8)
            at = np.linspace(0, len(logits) - 1, 200).astype(int)
            arrays["ref.at"], arrays["ref.box"], arrays["ref.preset"] = at.astype(np.float32), net.box_coder.decode_single(deltas, anchors[0])[at].numpy(), anchors[0][at].numpy()
            two = []
            for a in picks.tolist():
                k = max(i for i, l in enumerate(levels) if l["start"] <= a)
                cell, slot = divmod(a - levels[k]["start"], levels[k]["per"])
                r_, q = divmod(cell, levels[k]["cols"])
                depth, point = heads[0][k]
                filtered = depth(features[k])[0]
                e = explain(point, filtered, slot * 91 + best.indices[a].item(), r_, q)
                assert abs(sum(v * w for _, v, w in e["top"]) + e["rest"] + e["bias"] - logits[a, best.indices[a]].item()) < 1e-2
                c = e["top"][0][0]
                f = depth[0]
                v = torch.zeros(3, 3)
                pad = nn.functional.pad(features[k][0, c], (1, 1, 1, 1))
                v[:] = pad[r_ : r_ + 3, q : q + 3]
                line = bn_line(depth[1], c)
                assert abs(min(6, max(0, (v * f.weight[c, 0]).sum().item() * line[0] + line[1])) - filtered[c, r_, q].item()) < 1e-3
                two.append({"top": e["top"], "rest": e["rest"], "bias": e["bias"], "maps": e["maps"], "values": v.flatten().tolist(), "weights": f.weight[c, 0].flatten().tolist(), "line": line})
        h, w = size[0]
        write_pack("ssdlite", key, arrays, {"sums": rounded(sums), "pairs": pairs["run"], "two": rounded(two)})
        photos.append({"id": key, "credit": CREDITS[key], "w": w, "h": h, "net": [320, 320]})

    # Costs, counted by PyTorch. The SSD beside it needs no weights, only its shape.
    x, features = recs["cat"]["images"].tensors, recs["cat"]["features"]
    ssd = detection.ssd300_vgg16(weights=None, weights_backbone=None).eval()
    big = ssd.transform([recs["cat"]["x"]])[0].tensors
    ssd_maps = list(ssd.backbone(big).values())
    both = lambda h, k, f: [cost(h.classification_head.module_list[k], f[k]), cost(h.regression_head.module_list[k], f[k])]
    add = lambda a: {q: sum(v[q] for v in a) for q in ("weights", "mults")}
    head_cost = []
    for k, f in enumerate(features):
        normal = [nn.Conv2d(f.shape[1], h[k][1].out_channels, 3, padding=1) for h in heads]
        depth = [cost(h[k][0], f) for h in heads]
        point = [cost(h[k][1], h[k][0](f)) for h in heads]
        head_cost.append({"lite": add(both(net.head, k, features)), "depth": add(depth), "point": add(point), "normal": add([cost(m, f) for m in normal]), "ssd": add(both(ssd.head, k, ssd_maps)),
                          "out": [h[k][1].out_channels for h in heads], "ssdMap": list(ssd_maps[k].shape[1:]), "ssdOut": [h[k].out_channels for h in (ssd.head.classification_head.module_list, ssd.head.regression_head.module_list)]})
    whole = {"lite": {"backbone": cost(net.backbone, x), "head": cost(net.head, features)}, "ssd": {"backbone": cost(ssd.backbone, big), "head": cost(ssd.head, ssd_maps)}}
S = detection.SSD300_VGG16_Weights.COCO_V1
print(whole, published(W), published(S), [(c["lite"]["mults"], c["normal"]["mults"], c["ssd"]["mults"]) for c in head_cost])
write_pack("ssdlite", "model", weights,
           {"photos": photos, "names": names, "levels": levels, "used": used, "coder": list(net.box_coder.weights),
            "columns": [{"name": n, "channels": recs["cat"]["seen"][f"out{c}"].shape[0], "drawn": d, "side": recs["cat"]["seen"][f"out{c}"].shape[-1]} for (n, c), d in zip(COLUMNS, cols)],
            "limits": {"score": LIMIT, "own": net.score_thresh, "iou": net.nms_thresh, "topk": net.topk_candidates, "most": net.detections_per_img}, "settings": SETTINGS,
            "cost": {"heads": head_cost, "whole": whole}, "published": {"lite": published(W), "ssd": published(S)}, "weights": str(W), "torch": torch.__version__})
