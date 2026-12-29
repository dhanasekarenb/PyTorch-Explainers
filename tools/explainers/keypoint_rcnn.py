"""Record torchvision's pretrained Keypoint R-CNN on sample photos: its pyramid, proposals and final boxes, every layer of the keypoint
head for the surest people, all 17 heatmaps, the sums behind the hottest cells, and what is found when one joint is covered."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import detection as D
from torchvision.models.detection.roi_heads import heatmaps_to_keypoints
from torchvision.ops import box_iou

from common import OUT, quantize, write_pack
from faster_rcnn import CREDITS, distinct, for_drawing, load_net, load_photo, table
from mask_rcnn import LEVELS, front, proposal_table

GREY = torch.tensor([0.485, 0.456, 0.406])[:, None, None]  # the mean colour: after normalising it is exactly nothing


def covered(net, r):
    """A grey square is laid over one joint of the surest person, and the whole network runs again. Once per joint."""
    box, points = r["out"]["boxes"][0], r["out"]["keypoints"][0]
    side = max(4, round(0.2 * ((box[2] - box[0]) * (box[3] - box[1])).sqrt().item()))
    H, W = r["x"].shape[1:]
    runs = []
    for px, py, _ in points.tolist():
        x1, y1 = (int(min(max(0, round(v - side / 2)), n)) for v, n in ((px, W), (py, H)))
        x2, y2 = min(W, x1 + side), min(H, y1 + side)
        x = r["x"].clone()
        x[:, y1:y2, x1:x2] = GREY
        o = net([x])[0]
        same = box_iou(box[None], o["boxes"])[0] if len(o["boxes"]) else torch.zeros(0)
        ok = torch.where((same > 0.5) & (o["scores"] > 0.05))[0]  # the same person, wherever it now is in the list
        k = ok[0].item() if len(ok) else None
        runs.append({"square": [x1, y1, x2, y2], "score": None if k is None else round(o["scores"][k].item(), 4),
                     "points": None if k is None else [[*(round(v, 2) for v in p[:2]), round(s, 3)] for p, s in zip(o["keypoints"][k].tolist(), o["keypoints_scores"][k].tolist())]})
    return runs


def main():
    W = D.KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
    net = load_net(D.keypointrcnn_resnet50_fpn, W, "keypointrcnn_resnet50_fpn_coco-fc266e95.pth")
    roi, joints = net.roi_heads, W.meta["keypoint_names"]
    convs, low_layer = [m for m in roi.keypoint_head if isinstance(m, torch.nn.Conv2d)], roi.keypoint_predictor.kps_score_lowres
    assert len(convs) == 8 and len(joints) == 17
    recs, skipped = {}, []
    with torch.no_grad():
        for key in ("coffee", "rocket", "temple"):
            o = net([load_photo("keypoint-rcnn", key)])[0]
            (OUT / "keypoint-rcnn" / f"{key}.jpg").unlink()
            best = round(o["scores"][0].item(), 4) if len(o["scores"]) else None
            assert best is None or best < 0.5
            skipped.append({"id": key, "best": best})
        print("skipped", skipped)
        for key in ("astronaut", "cat", "flower"):
            r = recs[key] = front(net, load_photo("keypoint-rcnn", key))
            keep = int((r["scores"] > 0.05).sum())
            n = min(3, int((r["scores"] > 0.2).sum()))
            crop = roi.keypoint_roi_pool(r["feats"], [r["boxes"]], r["t"].image_sizes)
            r["pick"] = roi.keypoint_roi_pool.map_levels([r["boxes"]]).tolist()
            steps, before, h = [crop], [], crop
            for c in convs:
                before.append(c(h))
                h = F.relu(before[-1])
                steps.append(h)
            low = low_layer(h)
            heat = roi.keypoint_predictor(h)
            assert low.shape[2:] == (28, 28) and heat.shape[2:] == (56, 56)
            assert torch.allclose(F.interpolate(low, scale_factor=2, mode="bilinear", align_corners=False), heat, atol=1e-4)
            points, scores = heatmaps_to_keypoints(heat, r["boxes"])
            assert torch.allclose(scores, r["out"]["keypoints_scores"], atol=1e-3)
            r.update(n=n, keep=keep, steps=[s[:n] for s in steps], before=[b[:n] for b in before], low=low, heat=heat, inner=points)
            print(key, len(r["p"]["boxes"]), "proposals", len(r["boxes"]), "boxes", [round(s, 2) for s in r["scores"][:keep].tolist()], "levels", r["pick"][:n])
            for k in range(n):
                print("  ", {j: [round(v) for v in p[:2]] + [round(s, 1)] for j, p, s in zip(joints, r["out"]["keypoints"][k].tolist(), r["out"]["keypoints_scores"][k].tolist())})

        BACK = [distinct([r["maps"][i] for r in recs.values()], 6) for i in range(4)]
        PYR = distinct([torch.cat([r["feats"][l][0].flatten(1) for l in LEVELS[1:]], 1) for r in recs.values()], 4)
        HEAD = [distinct([r["steps"][i].transpose(0, 1).flatten(1) for r in recs.values()], 10) for i in range(9)]

        photos = []
        for key, r in recs.items():
            arrays, n, keep = {}, r["n"], r["keep"]
            for i, m in enumerate(r["maps"]):
                arrays[f"back{i}"] = quantize(for_drawing(m[BACK[i]], 110).numpy(), symmetric=True)
            for i, l in enumerate(LEVELS):
                arrays[f"level{i}"] = quantize(r["feats"][l][0, PYR[:2] if i == 0 else PYR].numpy(), symmetric=True)
            arrays["proposals"] = proposal_table(net, r)
            for i, s in enumerate(r["steps"]):
                arrays[f"head{i}"] = quantize(s[:, HEAD[i]].numpy(), bits=16)
                if i < 8:  # what the 3x3 filters read for the cell in the middle
                    arrays[f"read{i}"] = quantize(s[:, :, 6:9, 6:9].flatten(1).numpy(), bits=16)
                    arrays[f"ref.sum{i}"] = r["before"][i][:, HEAD[i + 1], 7, 7].numpy()
            arrays["low"] = r["low"][:n].numpy()
            if keep > n:
                arrays["lowRest"] = quantize(r["low"][n:keep].numpy(), bits=16)
            # The hottest of the 28x28 cells of each joint, and the 4 cells times 512 maps it is made from.
            last, reads, cells = F.pad(r["steps"][8], (1, 1, 1, 1)), [], []
            for k in range(n):
                for j in range(17):
                    row, col = divmod(r["low"][k, j].argmax().item(), 28)
                    a, b = (row + 1) // 2 - 1, (col + 1) // 2 - 1  # the first of two rows and columns read, from -1 to 13
                    cells.append([row, col, a, b])
                    reads.append(last[k, :, a + 1:a + 3, b + 1:b + 3].permute(1, 2, 0).flatten())
            arrays["reads"] = quantize(torch.stack(reads).numpy(), bits=16)  # person times joint, 4 cells x 512
            arrays["ref.heat"] = r["heat"][:n, :, ::5, ::5].contiguous().numpy()
            arrays["points"] = torch.cat([r["out"]["keypoints"][:keep, :, :2], r["out"]["keypoints_scores"][:keep, :, None]], 2).numpy()
            arrays["innerPoints"] = r["inner"][:keep, :, :2].contiguous().numpy()
            arrays["boxes"] = r["out"]["boxes"][:keep].numpy()
            arrays["scores"] = r["out"]["scores"][:keep].numpy()
            arrays["resizedBoxes"] = r["boxes"][:keep].numpy()
            runs = covered(net, r)
            base, old = r["out"]["keypoints_scores"][0].tolist(), r["out"]["keypoints"][0].tolist()
            for j, run in enumerate(runs):
                p = run["points"]
                gone = "person lost" if p is None else f"{base[j]:.1f} -> {p[j][2]:.1f}, moved {np.hypot(p[j][0] - old[j][0], p[j][1] - old[j][1]):.0f} px"
                print("  cover", joints[j], run["score"], gone)
            write_pack("keypoint-rcnn", key, arrays, {
                "size": list(r["x"].shape[1:]), "resized": list(r["t"].image_sizes[0]), "padded": list(r["t"].tensors.shape[2:]),
                "real": [list(m.shape) for m in r["maps"]], "from": r["from"][:keep].tolist(), "level": r["pick"][:keep], "detail": n,
                "cells": cells, "covered": runs, "perLevel": r["p"]["level"].bincount(minlength=5).tolist()})
            photos.append({"id": key, "credit": CREDITS[key], "size": list(r["x"].shape[1:])})

    weights = {}
    for i, c in enumerate(convs):
        weights[f"conv{i}.weight"] = quantize(c.weight[HEAD[i + 1]].flatten(1).detach().numpy(), symmetric=True, bits=16)
        weights[f"conv{i}.bias"] = c.bias[HEAD[i + 1]].detach().numpy()
    weights["low.weight"] = quantize(low_layer.weight.permute(1, 2, 3, 0).contiguous().detach().numpy(), symmetric=True, bits=16)  # joint, 4, 4, 512
    weights["low.bias"] = low_layer.bias.detach().numpy()
    write_pack("keypoint-rcnn", "model", weights, {
        "photos": photos, "skipped": skipped, "joints": joints, "back": BACK, "pyramid": PYR, "head": HEAD,
        "compare": table(("Faster R-CNN, ResNet-50", D.FasterRCNN_ResNet50_FPN_Weights.COCO_V1), ("Mask R-CNN, ResNet-50", D.MaskRCNN_ResNet50_FPN_Weights.COCO_V1),
                         ("Keypoint R-CNN, ResNet-50", W)),
        "weights": str(W), "torch": torch.__version__, "meta": {"params": W.meta["num_params"], "min_size": W.meta["min_size"]}})


if __name__ == "__main__":
    main()
