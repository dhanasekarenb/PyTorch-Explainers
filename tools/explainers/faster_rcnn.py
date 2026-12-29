"""Record torchvision's pretrained Faster R-CNN (MobileNet V3 Large, 320 pixels) on sample photos. The backbone and the two dense
layers of the box head are recorded; from the recorded values the browser makes proposals, crops, scores and final boxes itself,
and check.mjs compares them with the ones PyTorch made. Mask R-CNN and Keypoint R-CNN import the helpers at the top."""
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import detection as D
from torchvision.models.detection import image_list, rpn  # noqa: F401  (used as D.image_list, D.rpn)
from torchvision.ops import boxes as box_ops
from torchvision.transforms.functional import to_tensor

from common import OUT, quantize, write_pack

torch.set_num_threads(4)
sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg",
          "flower": sl / "flower.jpg", "temple": sl / "china.jpg", "astronaut": sk / "astronaut.png"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0", "temple": "danielbuechele on Flickr, CC BY 2.0",
           "astronaut": "NASA, public domain"}


def load_net(build, weights, file):
    path = Path.home() / ".cache/torch/hub/checkpoints" / file
    assert weights.url.endswith(file) and path.exists(), "the weights must be on disk already"
    net = build(weights=None, weights_backbone=None)
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval()


def load_photo(folder, key):
    """The photo as the model gets it. A JPEG copy is only for looking at."""
    im = Image.open(PHOTOS[key]).convert("RGB")
    (OUT / folder).mkdir(parents=True, exist_ok=True)
    im.save(OUT / folder / f"{key}.jpg", quality=88)
    return to_tensor(im)


def distinct(stacks, n):
    """The n channels that vary most over the photos, without near copies of each other."""
    score = sum(F.normalize(s.flatten(1).std(1), dim=0) for s in stacks)
    flat = torch.cat([s.flatten(1) for s in stacks], 1)
    unit = F.normalize(flat - flat.mean(1, keepdim=True), dim=1)
    chosen = []
    for limit in (0.8, 0.95):
        for c in score.argsort(descending=True).tolist():
            if len(chosen) < n and c not in chosen and all((unit[c] @ unit[d]).abs() < limit for d in chosen):
                chosen.append(c)
    assert len(chosen) == n
    return sorted(chosen)


def for_drawing(maps, widest):
    """Large maps are averaged down for drawing only; the page says so."""
    k = max(1, int(np.ceil(maps.shape[-1] / widest)))
    return F.avg_pool2d(maps[None], k, ceil_mode=True)[0] if k > 1 else maps


def propose(net, tensors, sizes, feats):
    """The region proposal network taken apart, so every proposal knows its anchor. Must equal the real one."""
    rpn, levels = net.rpn, list(feats.values())
    logits, deltas = rpn.head(levels)
    images = D.image_list.ImageList(tensors, sizes)
    anchors = rpn.anchor_generator(images, levels)[0]
    per = [o.shape[1] * o.shape[2] * o.shape[3] for o in logits]
    flat_o, flat_d = D.rpn.concat_box_prediction_layers(list(logits), list(deltas))
    flat_o = flat_o.flatten()
    boxes = rpn.box_coder.decode(flat_d, [anchors]).view(-1, 4)
    level = torch.cat([torch.full((n,), i) for i, n in enumerate(per)])
    top = rpn._get_top_n_idx(flat_o[None], per)[0]
    b = box_ops.clip_boxes_to_image(boxes[top], sizes[0])
    s = flat_o[top].sigmoid()
    ok = box_ops.remove_small_boxes(b, rpn.min_size)
    b, s, top = b[ok], s[ok], top[ok]
    ok = s >= rpn.score_thresh
    b, s, top = b[ok], s[ok], top[ok]
    keep = box_ops.batched_nms(b, s, level[top], rpn.nms_thresh)[: rpn.post_nms_top_n()]
    out = {"boxes": b[keep], "scores": s[keep], "anchor": top[keep], "level": level[top[keep]], "anchors": anchors, "per": per,
           "logits": logits, "deltas": deltas, "before": len(b)}
    real, _ = rpn(images, feats)
    assert torch.equal(real[0], out["boxes"]), "the taken-apart proposals must equal the real ones"
    return out


def dets(o):
    return {"boxes": [[round(v, 3) for v in b] for b in o["boxes"].tolist()], "labels": o["labels"].tolist(),
            "scores": [round(v, 5) for v in o["scores"].tolist()]}


def table(*weights):
    return [{"name": n, "params": w.meta["num_params"], "ops": w.meta["_ops"], **w.meta["_metrics"]["COCO-val2017"]} for n, w in weights]


def main():
    W = D.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
    net = load_net(D.fasterrcnn_mobilenet_v3_large_320_fpn, W, "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth")
    names, body, fpn, roi = W.meta["categories"], net.backbone.body, net.backbone.fpn, net.roi_heads
    print("the pyramid reads from", dict(body.return_layers))
    STAGES = [0, 3, 6, 12, 13, 16]  # the last layer at each size, and the two the pyramid reads
    recs, skipped = {}, []
    with torch.no_grad():
        for key in PHOTOS:
            x = load_photo("faster-rcnn", key)
            t, _ = net.transform([x])
            maps, h = [], t.tensors
            for i, layer in enumerate(body.values()):
                h = layer(h)
                if i in STAGES:
                    maps.append(h[0])
            tapped = list(body(t.tensors).values())
            assert torch.equal(tapped[0][0], maps[4]) and torch.equal(tapped[1][0], maps[5])
            feats = net.backbone(t.tensors)
            above = fpn.inner_blocks[1](tapped[1])
            side = fpn.inner_blocks[0](tapped[0])
            assert above.shape == side.shape, "both layers have one size here, so nothing has to be enlarged"
            assert torch.allclose(fpn.layer_blocks[0](side + above), feats["0"], atol=1e-4)
            assert torch.allclose(fpn.layer_blocks[1](above), feats["1"], atol=1e-4)
            assert torch.equal(F.max_pool2d(feats["1"], 1, 2, 0), feats["pool"])
            p = propose(net, t.tensors, t.image_sizes, feats)
            crops = roi.box_roi_pool(feats, [p["boxes"]], t.image_sizes)
            assert set(roi.box_roi_pool.map_levels([p["boxes"]]).tolist()) == {0}, "every crop comes from the first level"
            fc6 = F.relu(roi.box_head.fc6(crops.flatten(1)))
            fc7 = F.relu(roi.box_head.fc7(fc6))
            cls, reg = roi.box_predictor(fc7)
            real = net([x])[0]
            recs[key] = dict(x=x, t=t, maps=maps, feats=feats, above=above[0], side=side[0], p=p, crops=crops, fc7=fc7, cls=cls, reg=reg, real=real)
            strong = [(names[l], round(s.item(), 3)) for l, s in zip(real["labels"], real["scores"]) if s > 0.2]
            print(key, "candidates", p["before"], "proposals", len(p["boxes"]), "levels", p["level"].bincount().tolist(), strong)

        used = [k for k in PHOTOS if (recs[k]["real"]["scores"] > 0.5).any()]
        skipped = [{"id": k, "best": ([names[recs[k]["real"]["labels"][0]], round(recs[k]["real"]["scores"][0].item(), 4)] if len(recs[k]["real"]["scores"]) else None)}
                   for k in PHOTOS if k not in used]
        for k in PHOTOS:
            if k not in used:
                (OUT / "faster-rcnn" / f"{k}.jpg").unlink()
        some = [recs[k] for k in used]
        BACK = [distinct([r["maps"][i] for r in some], 6) for i in range(len(STAGES))]
        PYR = distinct([torch.cat([r["feats"][l][0].flatten(1) for l in ("0", "1", "pool")], 1) for r in some], 10)

        photos = []
        for key in used:
            r = recs[key]
            p, t = r["p"], r["t"]
            arrays = {}
            for i, m in enumerate(r["maps"]):
                arrays[f"back{i}"] = quantize(for_drawing(m[BACK[i]], 120).numpy(), symmetric=True)
            for i, l in enumerate(("0", "1", "pool")):
                arrays[f"level{i}"] = r["feats"][l][0, PYR].numpy()
                arrays[f"hidden{i}"] = quantize(net.rpn.head.conv(r["feats"][l])[0].numpy(), bits=16)
                arrays[f"logits{i}"] = p["logits"][i][0].numpy()
                arrays[f"deltas{i}"] = p["deltas"][i][0].numpy()
            arrays["side"] = r["side"][PYR].numpy()
            arrays["above"] = r["above"][PYR].numpy()
            arrays["fc7"] = quantize(r["fc7"].numpy(), bits=16)
            arrays["cls"] = r["cls"].numpy()
            arrays["reg"] = r["reg"].numpy()
            arrays["ref.proposals"] = p["boxes"].numpy()
            arrays["ref.objectness"] = p["scores"].numpy()
            arrays["ref.anchor"] = p["anchor"].numpy().astype(np.float32)
            arrays["ref.crops"] = r["crops"][:40][:, PYR].numpy()
            # The final step again with other limits, and the whole network with fewer proposals.
            limits = []
            for score, nms in ((0.05, 0.5), (0.5, 0.5), (0.2, 0.3), (0.05, 0.8), (0.05, 0.1), (0.7, 0.9)):
                roi.score_thresh, roi.nms_thresh = score, nms
                limits.append({"score": score, "overlap": nms, **dets(net([r["x"]])[0])})
            roi.score_thresh, roi.nms_thresh = 0.05, 0.5
            fewer = []
            for n in (150, 100, 50, 20, 10, 5, 3, 2, 1):
                net.rpn._post_nms_top_n["testing"] = n
                fewer.append({"proposals": n, **dets(net([r["x"]])[0])})
            net.rpn._post_nms_top_n["testing"] = 150
            print(key, [(f["proposals"], [(names[l], s) for l, s in zip(f["labels"], f["scores"]) if s > 0.5]) for f in fewer])
            write_pack("faster-rcnn", key, arrays, {
                "size": list(r["x"].shape[1:]), "resized": list(t.image_sizes[0]), "padded": list(t.tensors.shape[2:]),
                "real": [list(m.shape) for m in r["maps"]], "before": p["before"], "limits": limits, "fewer": fewer})
            photos.append({"id": key, "credit": CREDITS[key], "size": list(r["x"].shape[1:])})

    head = net.rpn.head
    write_pack("faster-rcnn", "model", {
        "score.weight": head.cls_logits.weight[:, :, 0, 0].detach().numpy(), "score.bias": head.cls_logits.bias.detach().numpy(),
        "move.weight": head.bbox_pred.weight[:, :, 0, 0].detach().numpy(), "move.bias": head.bbox_pred.bias.detach().numpy(),
        "cls.weight": quantize(roi.box_predictor.cls_score.weight.detach().numpy(), symmetric=True, bits=16),
        "cls.bias": roi.box_predictor.cls_score.bias.detach().numpy()},
        {"photos": photos, "skipped": skipped, "names": names, "back": BACK, "pyramid": PYR, "stages": STAGES,
         "anchorSizes": list(net.rpn.anchor_generator.sizes[0]), "anchorShapes": list(net.rpn.anchor_generator.aspect_ratios[0]),
         "rpn": {"before": net.rpn._pre_nms_top_n["testing"], "after": 150, "overlap": net.rpn.nms_thresh, "score": net.rpn.score_thresh},
         "baseAnchors": net.rpn.anchor_generator.cell_anchors[0].tolist(),
         "compare": table(("Faster R-CNN, MobileNet V3, 320 pixels", W), ("Faster R-CNN, MobileNet V3", D.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1),
                          ("Faster R-CNN, ResNet-50", D.FasterRCNN_ResNet50_FPN_Weights.COCO_V1), ("Faster R-CNN, ResNet-50, version 2", D.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1)),
         "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
