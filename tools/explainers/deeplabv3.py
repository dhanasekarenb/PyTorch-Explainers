"""Record torchvision's pretrained DeepLabV3 (MobileNetV3) on sample photos: the five branches of its head, the sums behind the drawn
maps, and the real answers with one branch set to zero."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import segmentation

from common import write_pack
from fcn import N, PHOTOS, answer_refs, classes, cost, counts, line, load, partner, photo, q16, spots, strongest, telling, thin, winners

KEYS = ("astronaut", "cat", "coffee")  # in the flower, the rocket and the temple it finds nothing or a speck
SHOW = [1, 3, 6, 12]  # blocks of the body that are drawn: the last one of each size


def main():
    W = segmentation.DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    net = load("deeplabv3_mobilenet_v3_large", W)
    names, aspp = classes(W), net.classifier[0]
    conv, bn, last = net.classifier[1], net.classifier[2], net.classifier[4]
    pconv, pbn = aspp.project[0], aspp.project[1]
    first, gapped, average = aspp.convs[0], list(aspp.convs)[1:4], aspp.convs[4]
    gaps = [g[0].dilation[0] for g in gapped]
    assert gaps == [12, 24, 36] and len(aspp.convs) == 5
    width = aspp.convs[0][0].out_channels
    recs = {}
    with torch.no_grad():
        for key in KEYS:
            im, x = photo("deeplabv3", key, W)
            r, h = {"x": x, "body": []}, x
            for i, b in net.backbone.items():
                h = b(h)
                if int(i) in SHOW:
                    r["body"].append(h)
            r["deep"] = h
            r["bz"] = [b[0](h) for b in (first, *gapped)] + [average[1](average[0](h))]
            r["b"] = [F.relu(b[1](z)) for b, z in zip((first, *gapped), r["bz"])] + [F.relu(average[2](r["bz"][4])).expand(-1, -1, *h.shape[2:])]
            r["pz"] = pconv(torch.cat(r["b"], 1))
            r["p"] = F.relu(pbn(r["pz"]))
            r["z"] = conv(r["p"])
            r["head"] = F.relu(bn(r["z"]))
            r["score"] = last(r["head"])
            r["full"] = net(x)["out"][0]
            assert torch.allclose(winners(r["score"], x.shape[-2:]), r["full"], atol=1e-4), "the split-up run must equal the real model"
            recs[key] = r
        R = list(recs.values())
        found = sorted({c for r in R for c, n in enumerate(counts(r["full"])) if n > 0.002 * r["full"][0].numel()})
        LAST = telling([r["head"] for r in R], [r["score"] for r in R], last.weight[:, :, 0, 0], found)
        PROJ = strongest([r["p"] for r in R], conv.weight[LAST])
        pair = [partner([r["p"] for r in R], conv.weight[c], PROJ) for c in LAST]
        BR = []
        for j in range(5):
            w = pconv.weight[PROJ, j * width : (j + 1) * width, 0, 0].abs().sum(0)
            move = sum((r["b"][j][0].std((1, 2)) if j < 4 else r["b"][j][0].mean((1, 2))) * w for r in R)
            # two maps per branch that are strong in every photo, not only in one
            alive = torch.stack([(r["b"][j][0].amax((1, 2)) > 0) for r in R]).all(0)
            BR.append(sorted(move.where(alive, torch.tensor(-1.0)).topk(2).indices.tolist()))
        deep_w = torch.cat([g[0].weight[BR[j + 1]] for j, g in enumerate(gapped)])
        DEEP = strongest([r["deep"] for r in R], deep_w)
        gpair = []
        for j, g in enumerate(gapped):
            used = []
            for c in BR[j + 1]:
                used.append(partner([r["deep"] for r in R], g[0].weight[c], DEEP, used))
            gpair.append(used)
        varied = lambda maps: sorted(sum(F.normalize(m[0].std((1, 2)), dim=0) for m in maps).topk(N).indices.tolist())
        BODY = [varied([r["body"][i] for r in R]) for i in range(len(SHOW))]
        same, photos = [], []
        for key, r in recs.items():
            H, Wd = r["x"].shape[-2:]
            h, w = r["score"].shape[-2:]
            arrays = {f"body{i}": thin(m[0, BODY[i]], 49) for i, m in enumerate(r["body"])}
            arrays["deep"] = q16(r["deep"][0, DEEP])
            for j in range(4):
                arrays[f"branch{j}"] = q16(r["bz"][j][0, BR[j]])
            arrays["average.z"] = r["bz"][4][0, BR[4], 0, 0].numpy()
            arrays["average.in"] = r["deep"].mean((2, 3))[0, DEEP].numpy()
            parts = torch.stack([F.conv2d(r["b"][j], pconv.weight[PROJ, j * width : (j + 1) * width]) for j in range(5)], 2)[0]
            assert torch.allclose(parts.sum(1), r["pz"][0, PROJ], atol=1e-4)
            arrays["parts"] = q16(parts)
            arrays["z"], arrays["score"] = q16(r["z"][0, LAST]), q16(r["score"][0])
            at = spots(h, w, 12, 1)
            y, q = at[:, 0], at[:, 1]
            arrays["ref.cells"] = at.astype(np.float32)
            arrays["ref.branch"] = torch.cat([r["b"][j][0, BR[j]][:, y, q] for j in range(5)]).T.numpy()
            arrays["ref.project"] = r["p"][0, PROJ][:, y, q].T.numpy()
            arrays["ref.head"] = r["head"][0, LAST][:, y, q].T.numpy()
            def other(x, weight, drawn):  # what the maps that are not drawn add to a 1x1 sum
                keep = torch.ones(weight.shape[1], dtype=torch.bool)
                keep[drawn] = False
                return (x[0, keep][:, y, q].T @ weight[:, keep, 0, 0].T).numpy()
            arrays["ref.classRest"] = other(r["head"], last.weight, LAST)
            arrays["ref.oneRest"] = other(r["deep"], first[0].weight[BR[0]], DEEP)
            keep = torch.ones(960, dtype=torch.bool)
            keep[DEEP] = False
            arrays["ref.averageRest"] = (average[1].weight[BR[4]][:, keep, 0, 0] @ r["deep"].mean((2, 3))[0, keep]).numpy()
            def nine_rest(x, weight, g, m):
                pad, out = F.pad(x, (g, g, g, g))[0], []
                for a, b in at.tolist():
                    part = (pad[:, a : a + 2 * g + 1 : g, b : b + 2 * g + 1 : g] * weight).sum((1, 2))
                    out.append((part.sum() - part[m]).item())
                return out
            arrays["ref.gapRest"] = np.array([nine_rest(r["deep"], g[0].weight[c], gaps[j], DEEP[gpair[j][i]]) for j, g in enumerate(gapped) for i, c in enumerate(BR[j + 1])], np.float32)
            arrays["ref.headRest"] = np.array([nine_rest(r["p"], conv.weight[c], 1, PROJ[p]) for c, p in zip(LAST, pair)], np.float32)
            answer_refs(arrays, "all", r["full"])
            runs, base = [{"counts": counts(r["full"])}], r["full"].argmax(0)
            for j in range(5):
                got = []
                hooks = [aspp.convs[j].register_forward_hook(lambda m, i, o: torch.zeros_like(o)), last.register_forward_hook(lambda m, i, o: got.append(o))]
                full = net(r["x"])["out"][0]
                for k in hooks:
                    k.remove()
                arrays[f"off{j}"] = q16(got[0][0])
                answer_refs(arrays, f"off{j}", full)
                runs.append({"counts": counts(full), "same": (full.argmax(0) == base).float().mean().item()})
                print(key, "without", j, {names[c]: round(100 * v / full[0].numel(), 1) for c, v in enumerate(counts(full)) if v}, round(runs[-1]["same"], 3))
            same.append([r_["same"] for r_ in runs[1:]])
            write_pack("deeplabv3", key, arrays, {"size": [H, Wd], "map": [h, w], "runs": runs, "sizes": [list(m.shape[2:]) for m in (*r["body"], r["deep"])]})
            photos.append({"id": key, "credit": PHOTOS[key][1]})
        c = cost(net, torch.zeros(1, 3, 520, 520))
        print(c, W.meta["_ops"], "head", sum(p.numel() for p in net.classifier.parameters()))
        write_pack("deeplabv3", "model", {
            "one.weight": first[0].weight[BR[0]][:, DEEP, 0, 0].numpy(), "average.weight": average[1].weight[BR[4]][:, DEEP, 0, 0].numpy(),
            "gap.weight": torch.stack([g[0].weight[c, DEEP[gpair[j][i]]] for j, g in enumerate(gapped) for i, c in enumerate(BR[j + 1])]).numpy(),
            "branch.line": torch.cat([line(b, BR[j]) for j, b in enumerate((first[1], *(g[1] for g in gapped), average[2]))]).numpy(),
            "project.line": line(pbn, PROJ).numpy(),
            "head.weight": torch.stack([conv.weight[c, PROJ[p]] for c, p in zip(LAST, pair)]).numpy(), "head.line": line(bn, LAST).numpy(),
            "class.weight": last.weight[:, LAST, 0, 0].numpy(), "class.bias": last.bias.numpy()},
            {"photos": photos, "classes": names, "body": BODY, "bodyMaps": [m.shape[1] for m in R[0]["body"]], "deep": DEEP, "branch": BR, "gapPair": gpair, "gaps": gaps, "project": PROJ,
             "last": LAST, "pair": pair, "width": width, "allParams": W.meta["num_params"], "metrics": W.meta["_metrics"]["COCO-val2017-VOC-labels"],
             "cost": c, "headParams": sum(p.numel() for p in net.classifier.parameters()),
             "branchParams": [sum(p.numel() for p in b.parameters()) for b in aspp.convs], "weights": str(W), "torch": torch.__version__})


if __name__ == "__main__":
    main()
