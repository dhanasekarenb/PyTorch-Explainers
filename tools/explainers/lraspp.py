"""Record torchvision's pretrained LRASPP (MobileNetV3) on sample photos: the two ways through its small head, the sums behind the drawn
maps, and the real answers without the early map and with every dial held at 1."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import segmentation

from common import write_pack
from fcn import N, PHOTOS, answer_refs, classes, cost, counts, line, load, photo, q16, spots, strongest, telling, thin, winners

KEYS = ("astronaut", "cat", "coffee")  # in the flower, the rocket and the temple it finds nothing
SHOW = [1, 3, 12]  # blocks of the body that are drawn, next to the early map (block 4) and the last map (block 16)


def main():
    W = segmentation.LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    net = load("lraspp_mobilenet_v3_large", W)
    names, head = classes(W), net.classifier
    conv, bn, squeeze = head.cbr[0], head.cbr[1], head.scale[1]
    low, high = head.low_classifier, head.high_classifier
    keys = net.backbone.return_layers
    assert dict(keys) == {"4": "low", "16": "high"}
    recs = {}
    with torch.no_grad():
        for key in KEYS:
            im, x = photo("lraspp", key, W)
            r, h = {"x": x, "body": []}, x
            for i, b in net.backbone.items():
                h = b(h)
                if int(i) in SHOW:
                    r["body"].append(h)
                if i == "4":
                    r["low"] = h
            r["high"] = h
            r["z"] = conv(h)
            r["maps"] = F.relu(bn(r["z"]))
            r["dz"] = squeeze(h.mean((2, 3), keepdim=True))
            r["dial"] = torch.sigmoid(r["dz"])
            r["turned"] = r["maps"] * r["dial"]
            r["late"] = high(r["turned"])  # scoring before or after enlarging gives the same numbers, because both are plain sums
            r["early"] = low(r["low"])
            size = r["low"].shape[-2:]
            up = lambda m: F.interpolate(m, size=size, mode="bilinear", align_corners=False)
            r["score"] = r["early"] + up(r["late"])
            r["full"] = net(x)["out"][0]
            assert torch.allclose(winners(r["score"], x.shape[-2:]), r["full"], atol=1e-4), "the split-up run must equal the real model"
            recs[key] = r
        R = list(recs.values())
        found = sorted({c for r in R for c, n in enumerate(counts(r["full"])) if n > 0.002 * r["full"][0].numel()})
        MAPS = telling([r["turned"] for r in R], [r["late"] for r in R], high.weight[:, :, 0, 0], found)
        HIGH = strongest([r["high"] for r in R], conv.weight[MAPS])
        LOW = strongest([r["low"] for r in R], low.weight[found])
        varied = lambda maps: sorted(sum(F.normalize(m[0].std((1, 2)), dim=0) for m in maps).topk(N).indices.tolist())
        BODY = [varied([r["body"][i] for r in R]) for i in range(len(SHOW))]
        photos = []
        for key, r in recs.items():
            H, Wd = r["x"].shape[-2:]
            (h, w), (lh, lw) = r["high"].shape[-2:], r["low"].shape[-2:]
            size = (lh, lw)  # "up" enlarges to this photo's early map
            arrays = {f"body{i}": thin(m[0, BODY[i]], 49) for i, m in enumerate(r["body"])}
            arrays.update(high=q16(r["high"][0, HIGH]), low=q16(r["low"][0, LOW]), z=q16(r["z"][0, MAPS]), late=q16(r["late"][0]), score=q16(r["score"][0]),
                          dials=r["dial"][0, :, 0, 0].numpy(), dialSums=r["dz"][0, MAPS, 0, 0].numpy(), average=r["high"].mean((2, 3))[0, HIGH].numpy())
            at, lat = spots(h, w, 12, 1), spots(lh, lw, 12, 2)
            arrays["ref.cells"], arrays["ref.lowCells"] = at.astype(np.float32), lat.astype(np.float32)
            def other(x, weight, drawn, cells):  # what the maps that are not drawn add to a 1x1 sum
                keep = torch.ones(weight.shape[1], dtype=torch.bool)
                keep[drawn] = False
                return (x[0, keep][:, cells[:, 0], cells[:, 1]].T @ weight[:, keep, 0, 0].T).numpy()
            arrays["ref.turned"] = r["turned"][0, MAPS][:, at[:, 0], at[:, 1]].T.numpy()
            arrays["ref.mapRest"] = other(r["high"], conv.weight[MAPS], HIGH, at)
            arrays["ref.lateRest"] = other(r["turned"], high.weight, MAPS, at)
            arrays["ref.earlyRest"] = other(r["low"], low.weight, LOW, lat)
            arrays["ref.dialRest"] = other(r["high"].mean((2, 3), keepdim=True), squeeze.weight[MAPS], HIGH, np.zeros((1, 2), int))[0]
            arrays["ref.early"] = r["early"][0][:, lat[:, 0], lat[:, 1]].T.numpy()
            arrays["ref.lateUp"] = up(r["late"])[0][:, lat[:, 0], lat[:, 1]].T.numpy()
            answer_refs(arrays, "all", r["full"])
            runs, base = [{"counts": counts(r["full"])}], r["full"].argmax(0)
            for name, module, hook in (("noEarly", low, lambda m, i, o: torch.zeros_like(o)), ("dials1", head.scale, lambda m, i, o: torch.ones_like(o))):
                got = []
                hooks = [module.register_forward_hook(hook), high.register_forward_hook(lambda m, i, o: got.append(o))]
                full = net(r["x"])["out"][0]
                for k in hooks:
                    k.remove()
                if name == "dials1":  # the page adds the early scores, which do not change
                    arrays["late1"] = q16(high(r["maps"])[0])
                    assert torch.allclose(got[0], up(high(r["maps"])), atol=1e-4)
                answer_refs(arrays, name, full)
                runs.append({"counts": counts(full), "same": (full.argmax(0) == base).float().mean().item()})
                print(key, name, {names[c]: round(100 * v / full[0].numel(), 1) for c, v in enumerate(counts(full)) if v}, round(runs[-1]["same"], 3))
            d = r["dial"].flatten()
            print(key, "dials", d.min().item(), d.mean().item(), d.max().item())
            write_pack("lraspp", key, arrays, {"size": [H, Wd], "high": [h, w], "low": [lh, lw], "runs": runs, "sizes": [list(m.shape[2:]) for m in r["body"]]})
            photos.append({"id": key, "credit": PHOTOS[key][1]})
        x = torch.zeros(1, 3, 520, 520)
        compare = [{"name": "LRASPP", "id": "lraspp", "body": "MobileNet V3", **cost(net, x), "head": sum(p.numel() for p in head.parameters()), "metrics": W.meta["_metrics"]["COCO-val2017-VOC-labels"]}]
        weights = {"model": {
            "map.weight": conv.weight[MAPS][:, HIGH, 0, 0].numpy(), "map.line": line(bn, MAPS).numpy(), "dial.weight": squeeze.weight[MAPS][:, HIGH, 0, 0].numpy(),
            "late.weight": high.weight[:, MAPS, 0, 0].numpy(), "late.bias": high.bias.numpy(), "early.weight": low.weight[:, LOW, 0, 0].numpy(), "early.bias": low.bias.numpy()}}
        meta = {"photos": photos, "classes": names, "body": BODY, "bodyMaps": [m.shape[1] for m in R[0]["body"]], "maps": MAPS, "high": HIGH, "low": LOW}
        del net, head
        for name, idn, weight in (("DeepLabV3", "deeplabv3", segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT), ("FCN", "fcn", segmentation.FCN_ResNet50_Weights.DEFAULT)):
            m = load("deeplabv3_mobilenet_v3_large" if idn == "deeplabv3" else "fcn_resnet50", weight)
            compare.append({"name": name, "id": idn, "body": "MobileNet V3" if idn == "deeplabv3" else "ResNet-50", **cost(m, x), "head": sum(p.numel() for p in m.classifier.parameters()), "metrics": weight.meta["_metrics"]["COCO-val2017-VOC-labels"]})
            del m
        print(compare)
        write_pack("lraspp", "model", weights["model"], {**meta, "compare": compare, "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
