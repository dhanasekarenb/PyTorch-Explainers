"""Record torchvision's pretrained RetinaNet on sample photos: the feature pyramid, the stronger candidates, the focal loss over all
of them, and what PyTorch answers when nothing flows down the pyramid. fcos.py shares the pyramid helpers."""
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import detection
from torchvision.ops import box_iou, sigmoid_focal_loss

from common import quantize, write_pack
from ssd import CREDITS, PHOTOS, add_answers, answers, bn_line, distinct, explain, load_net, pack_run, peak, photo, pick, published, rounded, small

COLUMNS = [("First layer", "relu", 64), ("Stage 1", "layer1", 256), ("Stage 2", "layer2", 512), ("Stage 3", "layer3", 1024), ("Stage 4", "layer4", 2048)]


def residual(block, x):
    """What the last convolution of a ResNet block reads."""
    y = F.relu(block.bn1(block.conv1(x)))
    return F.relu(block.bn2(block.conv2(y)))


def run_pyramid(net, x):
    """The backbone and its pyramid, step by step. Keeps what the page draws."""
    images, _ = net.transform([x])
    y, seen, stages = images.tensors, {}, {}
    for name, m in net.backbone.body.items():
        if name == "conv1":
            seen["first"] = y[0]
        if name.startswith("layer"):
            y = m[:-1](y)
            seen[f"{name}.in"], seen[f"{name}.mid"] = y[0], residual(m[-1], y)[0]
            m = m[-1]
        y = m(y)
        if name in ("relu", "layer1", "layer2", "layer3", "layer4"):
            seen[name] = y[0].clone()
        if name in ("layer2", "layer3", "layer4"):
            stages[name] = y
    fpn = net.backbone.fpn
    lateral = [conv(s)[0] for conv, s in zip(fpn.inner_blocks, stages.values())]
    merged = [None, None, lateral[2]]
    for k in (1, 0):
        merged[k] = lateral[k] + F.interpolate(merged[k + 1][None], size=lateral[k].shape[-2:], mode="nearest")[0]
    features = list(net.backbone(images.tensors).values())
    for k in range(3):
        assert torch.allclose(fpn.layer_blocks[k](merged[k][None]), features[k], atol=1e-3), "the split-up pyramid must equal the real one"
    return {"x": x, "images": images, "seen": seen, "lateral": lateral, "merged": merged, "features": features}


def without_top_down(net, rec):
    """The pyramid when nothing flows down: each size only gets its own ResNet stage. The two smallest maps are made as before."""
    fpn = net.backbone.fpn
    maps = [fpn.layer_blocks[k](rec["lateral"][k][None]) for k in range(3)]
    return fpn.extra_blocks(maps, [rec["seen"]["layer4"][None]], [])[0]


def choose(net):
    """Which maps are drawn. Only small copies are kept, so five big photos fit in memory."""
    recs = []
    for k in PHOTOS:
        r = run_pyramid(net, photo(k))
        recs.append({"seen": {n: small(r["seen"][n], 40) for _, n, _ in COLUMNS}, "merged": r["merged"], "features": r["features"][:2]})
    return {"cols": [distinct([r["seen"][n] for r in recs], 10) for _, n, _ in COLUMNS],
            "merged": distinct([F.interpolate(r["merged"][2][None], r["merged"][1].shape[1:])[0] + r["merged"][1] for r in recs], 3),
            "maps": distinct([r["features"][1][0] for r in recs], 4)}


def write_pyramid(net, rec, chosen, arrays):
    sums, seen, body, fpn = {"cols": [], "lateral": [], "maps": []}, rec["seen"], net.backbone.body, net.backbone.fpn
    for j, ((_, name, _), channels) in enumerate(zip(COLUMNS, chosen["cols"])):
        arrays[f"col{j}"] = quantize(small(seen[name][channels], 40).numpy())
        row = []
        for c in channels:
            m = seen[name][c]
            at = peak(m)
            if name == "relu":  # a 7x7 filter over three colours: one subtotal per colour
                conv = body["conv1"]
                pad = F.pad(seen["first"], (3, 3, 3, 3))
                win = pad[:, at[0] * 2 : at[0] * 2 + 7, at[1] * 2 : at[1] * 2 + 7]
                e = {"cell": list(at), "maps": 3, "colors": (win * conv.weight[c]).sum((1, 2)).tolist(), "bias": 0.0, "line": bn_line(body["bn1"], c), "add": None}
            else:
                b = body[name][-1]
                e = {**explain(b.conv3, seen[f"{name}.mid"], c, *at), "line": bn_line(b.bn3, c), "add": seen[f"{name}.in"][(c, *at)].item()}
            row.append({**e, "act": "relu", "out": m[at].item()})
        sums["cols"].append(row)
    for k in range(3):
        arrays[f"lateral{k}"] = quantize(rec["lateral"][k][chosen["merged"]].numpy(), bits=16)
        stage = seen[f"layer{k + 2}"]
        sums["lateral"].append([{**explain(fpn.inner_blocks[k][0], stage, c, *peak(rec["lateral"][k][c])), "out": rec["lateral"][k][(c, *peak(rec["lateral"][k][c]))].item()} for c in chosen["merged"]])
        m = rec["merged"][k][chosen["merged"]].flatten(1)
        arrays[f"ref.merged{k}"] = m[:, :: m.shape[1] // 60][:, :60].numpy()
    for k, f in enumerate(rec["features"]):
        arrays[f"map{k}"] = quantize(f[0][chosen["maps"]].numpy())
        if k < 3:
            conv, x = fpn.layer_blocks[k][0], rec["merged"][k]
        elif k == 3:
            conv, x = fpn.extra_blocks.p6, rec["features"][2][0]
        else:
            conv, x = fpn.extra_blocks.p7, F.relu(rec["features"][3][0])
        sums["maps"].append([{**explain(conv, x, c, *peak(f[0, c])), "out": f[0, c][peak(f[0, c])].item()} for c in chosen["maps"]])
    return sums


def level_list(rec, per):
    levels, start = [], 0
    H, W = rec["images"].tensors.shape[-2:]
    for f in rec["features"]:
        rows, cols = f.shape[-2:]
        levels.append({"rows": rows, "cols": cols, "channels": 256, "start": start, "per": per, "stride": [H // rows, W // cols]})
        start += rows * cols * per
    return levels


def split(t, levels):
    return list(t.split([l["rows"] * l["cols"] * l["per"] for l in levels], 1))


def logit_parts(net, rec, levels, picks, label, logits):
    """The last convolution of the class head for each picked candidate: nine subtotals and the bias."""
    head, towers, parts = net.head.classification_head, {}, []
    for a in picks.tolist():
        k = max(i for i, l in enumerate(levels) if l["start"] <= a)
        if k not in towers:
            towers[k] = head.conv(rec["features"][k])[0]
        cell, slot = divmod(a - levels[k]["start"], levels[k]["per"])
        e = explain(head.cls_logits, towers[k], slot * 91 + label[a].item(), *divmod(cell, levels[k]["cols"]))
        assert abs(sum(e["parts"]) + e["bias"] - logits[a, label[a]].item()) < 1e-2
        parts.append(e["parts"] + [e["bias"]])
    return np.array(parts, np.float32)


def model_meta(chosen):
    return {"columns": [{"name": n, "channels": c, "drawn": d} for (n, _, c), d in zip(COLUMNS, chosen["cols"])], "merged": chosen["merged"], "maps": chosen["maps"]}


# The right answers for the loss, drawn by hand in photo pixels. Nothing else in these photos was marked.
TRUTH = {"coffee": [("cup", 172, 17, 417, 307), ("spoon", 323, 66, 425, 327), ("dining table", 0, 0, 600, 400)], "cat": [("cat", 0, 2, 412, 299)],
         "astronaut": [("person", 14, 14, 366, 512)], "temple": [], "flower": []}
GAMMAS = [0, 0.5, 1, 2, 3, 5]


def focal(net, key, rec, logits, anchors, names, arrays):
    """Every one of the network's answers as easy or hard, with torchvision's own matching. Answers that should be 'no' are counted
    in fine steps of their score, so the page can redo the loss for any gamma."""
    size, inner = rec["x"].shape[-2:], rec["images"].image_sizes[0]
    boxes = torch.tensor([b[1:] for b in TRUTH[key]], dtype=torch.float).reshape(-1, 4) * torch.tensor([inner[1] / size[1], inner[0] / size[0]] * 2)
    labels = torch.tensor([names.index(b[0]) for b in TRUTH[key]], dtype=torch.long)
    match = net.proposal_matcher(box_iou(boxes, anchors)) if len(boxes) else torch.full((len(anchors),), -1)
    real = net.head.classification_head.compute_loss([{"labels": labels}], {"cls_logits": logits[None]}, [match])
    target = torch.zeros_like(logits)
    found = match >= 0
    target[found, labels[match[found]]] = 1
    valid = match != -2
    x, t = logits[valid], target[valid]
    loss = [[sigmoid_focal_loss(x[t == v], t[t == v], gamma=g, reduction="sum").item() for g in GAMMAS] for v in (0, 1)]
    count = max(1, int(found.sum()))
    assert abs((loss[0][3] + loss[1][3]) / count - real.item()) < 1e-3 * max(1, real.item())
    no = x[t == 0].double().numpy()
    step = np.floor(no / 0.01).astype(int)
    keys, where, counts = np.unique(step, return_inverse=True, return_counts=True)
    arrays["no.x"], arrays["no.count"] = (np.bincount(where, no) / counts).astype(np.float32), counts.astype(np.float32)
    arrays["yes.x"] = x[t == 1].numpy() if found.any() else np.zeros(1, np.float32)
    return {"truth": [[labels[i].item(), *b[1:]] for i, b in enumerate(TRUTH[key])], "yes": int(found.sum()), "no": int((t == 0).sum()), "background": int((match == -1).sum()),
            "between": int((match == -2).sum()), "sums": loss, "loss": real.item()}


def main():
    W = detection.RetinaNet_ResNet50_FPN_Weights.COCO_V1
    net = load_net("retinanet_resnet50_fpn", W, "retinanet_resnet50_fpn_coco-eeacb38b.pth")
    names = W.meta["categories"]
    SETTINGS = [(net.score_thresh, net.nms_thresh), (0.4, net.nms_thresh), (0.1, 0.3), (0.2, 0.7)]
    with torch.no_grad():
        chosen, photos = choose(net), []
        for key in PHOTOS:
            rec = run_pyramid(net, photo(key))
            arrays, images, size = {}, rec["images"], [rec["x"].shape[-2:]]
            sums, levels = write_pyramid(net, rec, chosen, arrays), level_list(rec, 9)
            anchors = net.anchor_generator(images, rec["features"])
            pairs, loss, runs = {}, None, {}
            for name, maps in (("run", rec["features"]), ("flat", without_top_down(net, rec))):
                o = net.head(maps)
                logits, deltas = o["cls_logits"][0], o["bbox_regression"][0]
                use = pack_run(arrays, name, logits.sigmoid(), deltas, net.score_thresh, False)
                pairs[name] = int((use > net.score_thresh).sum())
                parts = {k: split(v, levels) for k, v in o.items()}

                def finish():
                    return net.transform.postprocess(net.postprocess_detections(parts, [list(anchors[0].split([l["rows"] * l["cols"] * 9 for l in levels]))], images.image_sizes), images.image_sizes, size)[0]

                rows = answers(net, finish, SETTINGS)
                add_answers(arrays, name, rows)
                print(key, name, pairs[name], [(names[int(r[4])], round(float(r[5]), 2)) for r in rows[1]])
                picks, best = pick(use), use.max(1)
                arrays[f"{name}.pick.anchor"], arrays[f"{name}.pick.logits"] = picks.numpy().astype(np.float32), logits[picks].numpy()
                tops = best.values.reshape(-1, 9).max(1)  # the best of the nine boxes of every cell, over all maps
                arrays[f"{name}.cell"] = quantize(tops.values.numpy(), bits=16)
                arrays[f"{name}.move"] = quantize(deltas.reshape(-1, 9, 4)[torch.arange(len(tops.indices)), tops.indices].T.numpy())
                if name == "flat":
                    arrays["flat.map0"], arrays["flat.map1"] = (quantize(maps[k][0][chosen["maps"]].numpy()) for k in (0, 1))
                if name == "run":
                    real = net([rec["x"]])[0]
                    assert np.array_equal(real["boxes"].numpy(), rows[0][:, :4]) and np.array_equal(real["scores"].numpy(), rows[0][:, 5]), "the split-up run must equal the real model"
                    arrays["run.pick.parts"] = logit_parts(net, rec, levels, picks, best.indices, logits)
                    at = arrays["run.anchor"].astype(int)[:200]
                    arrays["ref.preset"], arrays["ref.box"] = anchors[0][at].numpy(), net.box_coder.decode_single(deltas[at], anchors[0][at]).numpy()
                    loss = focal(net, key, rec, logits, anchors[0], names, arrays)
                    print("   loss", {k: v for k, v in loss.items() if k != "truth"})
            h, w = size[0]
            write_pack("retinanet", key, arrays, {"sums": rounded(sums), "levels": levels, "pairs": pairs, "loss": loss, "boxes": levels[-1]["start"] + levels[-1]["rows"] * levels[-1]["cols"] * 9})
            photos.append({"id": key, "credit": CREDITS[key], "w": w, "h": h, "net": list(images.image_sizes[0]), "pad": list(images.tensors.shape[-2:])})
    write_pack("retinanet", "model", {"none": np.zeros(1, np.float32)},
               {"photos": photos, "names": names, **model_meta(chosen), "presets": [c.tolist() for c in net.anchor_generator.cell_anchors], "sizes": net.anchor_generator.sizes, "coder": list(net.box_coder.weights),
                "limits": {"score": net.score_thresh, "iou": net.nms_thresh, "topk": net.topk_candidates, "most": net.detections_per_img}, "settings": SETTINGS, "gammas": GAMMAS,
                "published": {"RetinaNet": published(W), "SSD300": published(detection.SSD300_VGG16_Weights.COCO_V1), "SSDlite": published(detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1)},
                "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
