"""Record torchvision's pretrained Mask R-CNN on sample photos: its pyramid, proposals and final boxes, every layer of the mask head for
the surest objects, the sums behind some of their cells, and what is found when one pyramid level may not propose regions."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import detection as D
from torchvision.ops import boxes as box_ops

from common import OUT, quantize, write_pack
from faster_rcnn import CREDITS, PHOTOS, dets, distinct, for_drawing, load_net, load_photo, propose, table

LEVELS = ("0", "1", "2", "3", "pool")


def trace(roi, cls, reg, proposals, shape):
    """torchvision's last step, but every box remembers its proposal."""
    share = cls.softmax(1)
    boxes = box_ops.clip_boxes_to_image(roi.box_coder.decode(reg, [proposals]), shape)
    index = torch.arange(len(cls))[:, None].expand(-1, cls.shape[1])
    label = torch.arange(cls.shape[1])[None].expand(len(cls), -1)
    b, s, l, i = boxes[:, 1:].reshape(-1, 4), share[:, 1:].reshape(-1), label[:, 1:].reshape(-1), index[:, 1:].reshape(-1)
    ok = torch.where(s > roi.score_thresh)[0]
    b, s, l, i = b[ok], s[ok], l[ok], i[ok]
    ok = box_ops.remove_small_boxes(b, min_size=1e-2)
    b, s, l, i = b[ok], s[ok], l[ok], i[ok]
    keep = box_ops.batched_nms(b, s, l, roi.nms_thresh)[: roi.detections_per_img]
    return b[keep], s[keep], l[keep], i[keep]


def front(net, x):
    """Everything up to the final boxes. The second half of the network can then run again without the backbone."""
    t, _ = net.transform([x])
    maps, h = [], t.tensors
    for name, layer in net.backbone.body.items():
        h = layer(h)
        if name.startswith("layer"):
            maps.append(h[0])
    feats = net.backbone(t.tensors)
    p = propose(net, t.tensors, t.image_sizes, feats)
    roi = net.roi_heads
    cls, reg = roi.box_predictor(roi.box_head(roi.box_roi_pool(feats, [p["boxes"]], t.image_sizes)))
    b, s, l, i = trace(roi, cls, reg, p["boxes"], t.image_sizes[0])
    raw = roi(feats, [p["boxes"]], t.image_sizes)[0]
    assert torch.equal(raw[0]["boxes"], b) and torch.equal(raw[0]["labels"], l), "the traced boxes must equal the real ones"
    out = net.transform.postprocess(raw, t.image_sizes, [tuple(x.shape[1:])])[0]
    return {"x": x, "t": t, "maps": maps, "feats": feats, "p": p, "boxes": b, "scores": s, "labels": l, "from": i, "out": out}


def proposal_table(net, r):
    """Per proposal: box, objectness, level, row, column, shape, and its anchor."""
    p, rows = r["p"], []
    start = np.cumsum([0] + p["per"])
    for box, score, a, lvl in zip(p["boxes"].tolist(), p["scores"].tolist(), p["anchor"].tolist(), p["level"].tolist()):
        cols, k = r["feats"][LEVELS[lvl]].shape[3], a - start[lvl]
        rows.append([*box, score, lvl, k // 3 // cols, k // 3 % cols, k % 3, *p["anchors"][a].tolist()])
    return np.array(rows, np.float32)


def without_level(net, r, level):
    """The proposals of one level are thrown away; the rest runs as always."""
    rpn, real = net.rpn, net.rpn._get_top_n_idx

    def some(objectness, per):
        idx = real(objectness, per)
        start = int(np.cumsum([0] + list(per))[level])
        return idx[:, (idx[0] < start) | (idx[0] >= start + per[level])]

    rpn._get_top_n_idx = some
    images = D.image_list.ImageList(r["t"].tensors, r["t"].image_sizes)
    boxes, _ = rpn(images, r["feats"])
    rpn._get_top_n_idx = real
    out = net.transform.postprocess(net.roi_heads(r["feats"], boxes, r["t"].image_sizes)[0], r["t"].image_sizes, [tuple(r["x"].shape[1:])])[0]
    keep = out["scores"] > 0.5
    return dets({k: v[keep] for k, v in out.items()})


CELLS = [2, 8, 14, 20, 26]


def main():
    W = D.MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    net = load_net(D.maskrcnn_resnet50_fpn, W, "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth")
    names, roi = W.meta["categories"], net.roi_heads
    convs, pred = [m[0] for m in roi.mask_head], roi.mask_predictor
    used = ["cat", "coffee", "flower", "temple", "astronaut"]
    recs = {}
    with torch.no_grad():
        rocket = net([load_photo("mask-rcnn", "rocket")])[0]
        (OUT / "mask-rcnn" / "rocket.jpg").unlink()
        skipped = [{"id": "rocket", "best": [names[rocket["labels"][0]], round(rocket["scores"][0].item(), 4)] if len(rocket["scores"]) else None}]
        print("rocket", skipped)
        for key in used:
            r = recs[key] = front(net, load_photo("mask-rcnn", key))
            n = min(6, max(1, int((r["scores"] > 0.3).sum())))
            crop = roi.mask_roi_pool(r["feats"], [r["boxes"]], r["t"].image_sizes)
            r["pick"] = (roi.mask_roi_pool.map_levels([r["boxes"]])).tolist()
            steps, h = [crop], crop
            for c in convs:
                h = F.relu(c(h))
                steps.append(h)
            up = F.relu(pred.conv5_mask(h))
            logits = pred.mask_fcn_logits(up)
            chosen = logits[torch.arange(len(logits)), r["labels"]]
            assert torch.allclose(pred(roi.mask_head(crop)), logits, atol=1e-4)
            r.update(n=n, steps=[s[:n] for s in steps], up=up[:n], logits=logits[:n], chosen=chosen, before_relu=[convs[i](steps[i][:n]) for i in range(4)])
            print(key, len(r["p"]["boxes"]), "proposals", len(r["boxes"]), "boxes", [(names[l], round(s.item(), 2), "level", k + 2) for l, s, k in zip(r["labels"][:n], r["scores"], r["pick"])])

        BACK = [distinct([r["maps"][i] for r in recs.values()], 6) for i in range(4)]
        PYR = distinct([torch.cat([r["feats"][l][0].flatten(1) for l in LEVELS[1:]], 1) for r in recs.values()], 4)
        HEAD = [distinct([r["steps"][i].transpose(0, 1).flatten(1) for r in recs.values()], 10) for i in range(5)]
        UP = distinct([r["up"].transpose(0, 1).flatten(1) for r in recs.values()], 10)

        photos = []
        for key, r in recs.items():
            arrays, n = {}, r["n"]
            for i, m in enumerate(r["maps"]):
                arrays[f"back{i}"] = quantize(for_drawing(m[BACK[i]], 110).numpy(), symmetric=True)
            for i, l in enumerate(LEVELS):
                arrays[f"level{i}"] = quantize(r["feats"][l][0, PYR[:2] if i == 0 else PYR].numpy(), symmetric=True)
            arrays["proposals"] = proposal_table(net, r)
            arrays["masks"] = quantize(r["chosen"].numpy(), bits=16)
            for i, s in enumerate(r["steps"]):
                arrays[f"head{i}"] = quantize(s[:, HEAD[i]].numpy(), bits=16)
                if i < 4:  # what the 3x3 filters read for the cell in the middle: 9 places in 256 maps
                    arrays[f"read{i}"] = quantize(s[:, :, 6:9, 6:9].flatten(1).numpy(), bits=16)
            arrays["up"] = quantize(r["up"][:, UP].numpy(), bits=16)
            arrays["read4"] = quantize(r["steps"][4][:, :, 7, 7].numpy(), bits=16)
            grid = torch.tensor(CELLS)
            arrays["cells"] = quantize(r["up"][:, :, grid][:, :, :, grid].flatten(2).transpose(1, 2).contiguous().numpy(), bits=16)  # object, cell, 256
            # The masks of ten classes for each object: its own, then the classes the box head finds next likely, then a fixed few.
            box_cls = roi.box_predictor(roi.box_head(roi.box_roi_pool(r["feats"], [r["p"]["boxes"]], r["t"].image_sizes)))[0]
            classes = []
            for k in range(n):
                order = [r["labels"][k].item()] + [c for c in box_cls[r["from"][k]].argsort(descending=True).tolist() if c and names[c] != "N/A"]
                classes.append(list(dict.fromkeys(order))[:10])
            arrays["byclass"] = quantize(np.stack([r["logits"][k, classes[k]].numpy() for k in range(n)]), bits=16)
            for i in range(4):
                arrays[f"ref.sum{i}"] = r["before_relu"][i][:, HEAD[i + 1], 7, 7].numpy()
            arrays["ref.up"] = pred.conv5_mask(r["steps"][4])[:, UP, 14, 14].numpy()
            pasted = r["out"]["masks"][:, 0]
            arrays["ref.pasted"] = pasted[:, ::20, ::20].numpy()
            arrays["ref.count"] = np.stack([(pasted > v).sum((1, 2)).numpy() for v in (0.3, 0.5, 0.8)]).astype(np.float32)
            arrays["boxes"] = r["out"]["boxes"].numpy()
            arrays["scores"] = r["out"]["scores"].numpy()
            arrays["resizedBoxes"] = r["boxes"].numpy()
            runs = [without_level(net, r, level) for level in range(5)]
            for level, run in enumerate(runs):
                print("  without level", level + 1, [(names[l], round(s, 2)) for l, s in zip(run["labels"], run["scores"])])
            write_pack("mask-rcnn", key, arrays, {
                "size": list(r["x"].shape[1:]), "resized": list(r["t"].image_sizes[0]), "padded": list(r["t"].tensors.shape[2:]),
                "real": [list(m.shape) for m in r["maps"]], "labels": r["labels"].tolist(), "from": r["from"].tolist(), "level": r["pick"],
                "detail": n, "classes": classes, "without": runs, "perLevel": r["p"]["level"].bincount(minlength=5).tolist()})
            photos.append({"id": key, "credit": CREDITS[key], "size": list(r["x"].shape[1:])})

    weights = {}
    for i, c in enumerate(convs):
        weights[f"conv{i}.weight"] = quantize(c.weight[HEAD[i + 1]].flatten(1).detach().numpy(), symmetric=True, bits=16)
        weights[f"conv{i}.bias"] = c.bias[HEAD[i + 1]].detach().numpy()
    weights["up.weight"] = pred.conv5_mask.weight[:, UP, 0, 0].T.contiguous().detach().numpy()
    weights["up.bias"] = pred.conv5_mask.bias[UP].detach().numpy()
    weights["mask.weight"] = quantize(pred.mask_fcn_logits.weight[:, :, 0, 0].detach().numpy(), symmetric=True, bits=16)
    weights["mask.bias"] = pred.mask_fcn_logits.bias.detach().numpy()
    write_pack("mask-rcnn", "model", weights, {
        "photos": photos, "skipped": skipped, "names": names, "back": BACK, "pyramid": PYR, "head": HEAD, "up": UP, "cells": CELLS,
        "compare": table(("Faster R-CNN, ResNet-50", D.FasterRCNN_ResNet50_FPN_Weights.COCO_V1), ("Mask R-CNN, ResNet-50", W),
                         ("Mask R-CNN, ResNet-50, version 2", D.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1)),
        "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
