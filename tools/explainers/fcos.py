"""Record torchvision's pretrained FCOS on sample photos: the pyramid, and for every place its class, its four distances and its
centre score. Also what PyTorch answers when the centre score is not used."""
import numpy as np
import torch
from torchvision.models import detection

from common import quantize, write_pack
from retinanet import choose, level_list, logit_parts, model_meta, run_pyramid, split, write_pyramid
from ssd import CREDITS, PHOTOS, add_answers, answers, load_net, pack_run, photo, pick, published, rounded

W = detection.FCOS_ResNet50_FPN_Weights.COCO_V1
net = load_net("fcos_resnet50_fpn", W, "fcos_resnet50_fpn_coco-99b0c9b7.pth")
names = W.meta["categories"]
SETTINGS = [(net.score_thresh, net.nms_thresh), (0.5, net.nms_thresh), (0.25, 0.3), (0.3, 0.8)]

with torch.no_grad():
    chosen, photos = choose(net), []
    for key in PHOTOS:
        rec = run_pyramid(net, photo(key))
        arrays, images, size = {}, rec["images"], [rec["x"].shape[-2:]]
        sums, levels = write_pyramid(net, rec, chosen, arrays), level_list(rec, 1)
        counts = [l["rows"] * l["cols"] for l in levels]
        anchors = net.anchor_generator(images, rec["features"])
        o = net.head(rec["features"])
        logits, moves, centre = o["cls_logits"][0], o["bbox_regression"][0], o["bbox_ctrness"][0]
        pairs = {}
        for name, c in (("run", centre), ("plain", torch.full_like(centre, 100.0))):  # sigmoid(100) is 1: the centre score has no say
            scores = (logits.sigmoid() * c.sigmoid()).sqrt()
            use = pack_run(arrays, name, scores, moves, net.score_thresh, False, every=True)
            pairs[name] = int((use > net.score_thresh).sum())
            parts = {"cls_logits": split(logits[None], levels), "bbox_regression": split(moves[None], levels), "bbox_ctrness": split(c[None], levels)}

            def finish():
                return net.transform.postprocess(net.postprocess_detections(parts, [list(anchors[0].split(counts))], images.image_sizes), images.image_sizes, size)[0]

            rows = answers(net, finish, SETTINGS)
            add_answers(arrays, name, rows)
            print(key, name, pairs[name], [(names[int(r[4])], round(float(r[5]), 2)) for r in rows[1]])
            if name == "run":
                real = net([rec["x"]])[0]
                assert np.array_equal(real["boxes"].numpy(), rows[0][:, :4]) and np.array_equal(real["scores"].numpy(), rows[0][:, 5]), "the split-up run must equal the real model"
        best = logits.max(1)
        arrays["distance"], arrays["centre"] = moves.numpy(), centre[:, 0].numpy()
        arrays["best.logit"], arrays["best.label"] = best.values.numpy(), best.indices.numpy().astype(np.uint8)
        use = (logits.sigmoid() * centre.sigmoid()).sqrt()
        picks = pick(use)
        arrays["pick.anchor"], arrays["pick.logits"] = picks.numpy().astype(np.float32), logits[picks].numpy()
        arrays["pick.parts"] = logit_parts(net, rec, levels, picks, best.indices, logits)
        at = np.linspace(0, len(logits) - 1, 200).astype(int)
        arrays["ref.at"], arrays["ref.box"], arrays["ref.score"] = at.astype(np.float32), net.head.box_coder.decode(moves[at], anchors[0][at]).numpy(), use.max(1).values[at].numpy()
        h, w = size[0]
        write_pack("fcos", key, arrays, {"sums": rounded(sums), "levels": levels, "pairs": pairs, "boxes": len(logits)})
        photos.append({"id": key, "credit": CREDITS[key], "w": w, "h": h, "net": list(images.image_sizes[0]), "pad": list(images.tensors.shape[-2:])})
write_pack("fcos", "model", {"none": np.zeros(1, np.float32)},
           {"photos": photos, "names": names, **model_meta(chosen), "sizes": [s[0] for s in net.anchor_generator.sizes],
            "limits": {"score": net.score_thresh, "iou": net.nms_thresh, "topk": net.topk_candidates, "most": net.detections_per_img}, "settings": SETTINGS,
            "published": {"FCOS": published(W), "RetinaNet": published(detection.RetinaNet_ResNet50_FPN_Weights.COCO_V1), "SSD300": published(detection.SSD300_VGG16_Weights.COCO_V1)},
            "weights": str(W), "torch": torch.__version__})
