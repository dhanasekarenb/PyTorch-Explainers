"""Record YOLOX-Tiny (Megvii, Apache 2.0) on five photos in three sizes: its maps, all 3,549 places, the features behind the answers.
The network is written here from the names and shapes in the weights file; load_state_dict checks that every weight is used."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import batched_nms

from common import quantize, write_pack
from ssd import CREDITS, PHOTOS, bn_line, distinct, explain, rounded, small

torch.set_num_threads(4)
SIZE, STRIDES, GRIDS = 416, (8, 16, 32), (52, 26, 13)
SCALES = (1, 0.5, 0.25)
SCORE, IOU = 0.3, 0.45


class Conv(nn.Module):
    def __init__(self, i, o, k=1, s=1):
        super().__init__()
        self.conv, self.bn = nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o, eps=1e-3)

    def forward(self, x):
        return F.silu(self.bn(self.conv(x)))


class Step(nn.Module):
    def __init__(self, c, add):
        super().__init__()
        self.conv1, self.conv2, self.add = Conv(c, c), Conv(c, c, 3), add

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x + y if self.add else y


class Block(nn.Module):
    """Two ways: one through the steps, one around them. Then both are joined."""
    def __init__(self, i, o, n, add):
        super().__init__()
        self.conv1, self.conv2, self.conv3 = Conv(i, o // 2), Conv(i, o // 2), Conv(o, o)
        self.m = nn.Sequential(*[Step(o // 2, add) for _ in range(n)])

    def forward(self, x):
        return self.conv3(torch.cat([self.m(self.conv1(x)), self.conv2(x)], 1))


class Pools(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1, self.conv2 = Conv(c, c // 2), Conv(c * 2, c)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [F.max_pool2d(x, k, 1, k // 2) for k in (5, 9, 13)], 1))


class Slice(nn.Module):
    """Takes every second pixel, four times: 3 x 416 x 416 becomes 12 x 208 x 208."""
    def __init__(self, o):
        super().__init__()
        self.conv = Conv(12, o, 3)

    def forward(self, x):
        return self.conv(torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Slice(24)
        self.dark2 = nn.Sequential(Conv(24, 48, 3, 2), Block(48, 48, 1, True))
        self.dark3 = nn.Sequential(Conv(48, 96, 3, 2), Block(96, 96, 3, True))
        self.dark4 = nn.Sequential(Conv(96, 192, 3, 2), Block(192, 192, 3, True))
        self.dark5 = nn.Sequential(Conv(192, 384, 3, 2), Pools(384), Block(384, 384, 1, False))


class Neck(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.lateral_conv0, self.C3_p4 = Conv(384, 192), Block(384, 192, 1, False)
        self.reduce_conv1, self.C3_p3 = Conv(192, 96), Block(192, 96, 1, False)
        self.bu_conv2, self.C3_n3 = Conv(96, 96, 3, 2), Block(192, 192, 1, False)
        self.bu_conv1, self.C3_n4 = Conv(192, 192, 3, 2), Block(384, 384, 1, False)

    def forward(self, x):
        b = self.backbone
        d3 = b.dark3(b.dark2(b.stem(x)))
        d4 = b.dark4(d3)
        up = lambda v: F.interpolate(v, scale_factor=2, mode="nearest")
        wide = self.lateral_conv0(b.dark5(d4))
        mid = self.reduce_conv1(self.C3_p4(torch.cat([up(wide), d4], 1)))
        fine = self.C3_p3(torch.cat([up(mid), d3], 1))
        middle = self.C3_n3(torch.cat([self.bu_conv2(fine), mid], 1))
        coarse = self.C3_n4(torch.cat([self.bu_conv1(middle), wide], 1))
        return fine, middle, coarse


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        two = lambda: nn.ModuleList([nn.Sequential(Conv(96, 96, 3), Conv(96, 96, 3)) for _ in range(3)])
        self.stems = nn.ModuleList([Conv(c, 96) for c in (96, 192, 384)])
        self.cls_convs, self.reg_convs = two(), two()
        self.cls_preds, self.reg_preds, self.obj_preds = (nn.ModuleList([nn.Conv2d(96, n, 1) for _ in range(3)]) for n in (80, 4, 1))

    def forward(self, maps):
        out = []
        for k, x in enumerate(maps):
            x = self.stems[k](x)
            c, r = self.cls_convs[k](x), self.reg_convs[k](x)
            out.append((self.reg_preds[k](r), self.obj_preds[k](r), self.cls_preds[k](c)))
        return out


class Yolox(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone, self.head = Neck(), Head()

    def forward(self, x):
        return self.head(self.backbone(x))


net = Yolox()
print(net.load_state_dict(torch.load(Path.home() / ".cache/explainer-models/yolox_tiny.pth", map_location="cpu", weights_only=True)["model"]))
net.eval()
count = lambda m: sum(p.numel() for p in m.parameters())

# COCO's 80 names, from torchvision's own list.
from torchvision.models.detection import SSD300_VGG16_Weights
NAMES = [n for n in SSD300_VGG16_Weights.DEFAULT.meta["categories"] if n not in ("__background__", "N/A")]
assert len(NAMES) == 80


def look(key, scale):
    """Megvii's preparation: fit into 416 x 416 at the top left, the rest is grey 114, colours in the order blue, green, red, values 0 to 255."""
    im = torch.from_numpy(np.array(Image.open(PHOTOS[key]).convert("RGB"))).permute(2, 0, 1).float()
    h, w = im.shape[1:]
    r = min(SIZE / h, SIZE / w) * scale
    nh, nw = int(h * r), int(w * r)
    # When it gets much smaller, neighbouring pixels are averaged first, as a photo program does.
    im = F.interpolate(im[None], (nh, nw), mode="bilinear", antialias=scale < 1)[0].round().clamp(0, 255)
    x = torch.full((3, SIZE, SIZE), 114.0)
    x[:, :nh, :nw] = im
    return x[[2, 1, 0]], (w, h), (nw, nh), r


where = torch.cat([torch.stack(torch.meshgrid(torch.arange(g), torch.arange(g), indexing="xy"), -1).reshape(-1, 2) for g in GRIDS])
stride = torch.cat([torch.full((g * g,), float(s)) for g, s in zip(GRIDS, STRIDES)])
level = torch.cat([torch.full((g * g,), k) for k, g in enumerate(GRIDS)])


def answers(raw, use=(0, 1, 2)):
    reg, obj, cls = (torch.cat([r[i][0].flatten(1).T for r in raw]) for i in range(3))
    mid, size = (where + reg[:, :2]) * stride[:, None], reg[:, 2:].exp() * stride[:, None]
    boxes = torch.cat([mid - size / 2, mid + size / 2], 1)
    p, label = cls.sigmoid().max(1)
    score = p * obj[:, 0].sigmoid()
    ok = (score > SCORE) & torch.isin(level, torch.tensor(use))
    idx = ok.nonzero()[:, 0]
    keep = idx[batched_nms(boxes[idx], score[idx], label[idx], IOU)]
    return {"reg": reg, "obj": obj[:, 0], "cls": cls, "boxes": boxes, "label": label, "score": score, "keep": keep, "strong": len(idx)}


def catch(module, store, name):
    return module.register_forward_hook(lambda m, i, o: store.__setitem__(name, (i[0][0], o[0])))


# The drawn layers, each a filter layer with batch norm and SiLU. Stem and block 1 are drawn as columns, the rest as squares of nine.
b = net.backbone.backbone
LAYERS = {"stem": b.stem.conv, "b1": b.dark2[1].conv3, "b2": b.dark3[1].conv3, "b3": b.dark4[1].conv3, "b4": b.dark5[2].conv3,
          "up3": net.backbone.lateral_conv0, "up2": net.backbone.C3_p4.conv3, "up1": net.backbone.C3_p3.conv3,
          "down2": net.backbone.C3_n3.conv3, "down3": net.backbone.C3_n4.conv3}
SUBSETS = [(0, 1, 2), (1, 2), (0, 2), (0, 1), (0,), (1,), (2,)]


def main():
    cases, photos = {}, []
    for key in PHOTOS:
        for scale in SCALES:
            x, (w, h), used, r = look(key, scale)
            seen = {}
            hooks = [catch(m, seen, n) for n, m in LAYERS.items()]
            for k in range(3):
                hooks += [catch(net.head.reg_convs[k], seen, f"reg{k}"), catch(net.head.cls_convs[k], seen, f"cls{k}")]
            raw = net(x[None])
            [q.remove() for q in hooks]
            cases[key, scale] = (x, used, r, seen, raw)
        photos.append({"id": key, "credit": CREDITS[key], "w": w, "h": h})
    drawn = {n: distinct([cases[key, 1][3][n][1] for key in PHOTOS], 8 if n in ("stem", "b1") else 9) for n in LAYERS}
    lost = {}
    for (key, scale), (x, used, r, seen, raw) in cases.items():
        a = answers(raw)
        arrays, sums = {}, {}
        for n, m in LAYERS.items():
            inp, out = seen[n]
            arrays[n] = quantize(small(out[drawn[n]], 52).numpy(), True)
            sums[n] = []
            for c in drawn[n]:
                i = int(out[c].abs().argmax())
                row, col = i // out.shape[2], i % out.shape[2]
                sums[n].append({**explain(m.conv, inp, c, row, col, 5), "line": bn_line(m.bn, c), "out": out[c, row, col].item()})
        patch = np.zeros((8, 3, 6, 6), np.float32)
        padded = F.pad(x, (2, 2, 2, 2))
        for i, t in enumerate(sums["stem"]):
            row, col = t["cell"]
            patch[i] = padded[:, 2 * row:2 * row + 6, 2 * col:2 * col + 6].numpy()
        best = a["cls"].topk(5, 1)
        arrays |= {"patch": patch, "reg": quantize(a["reg"].numpy(), bits=16), "obj": quantize(a["obj"].numpy(), bits=16),
                   "label": best.indices.numpy().astype(np.uint8), "logit": quantize(best.values.numpy(), bits=16)}
        # The 96 numbers behind each answer, and what the last layers made of them.
        n = len(a["keep"])
        if n:
            at = [(int(level[i]), *where[i].tolist()) for i in a["keep"]]
            arrays |= {"feat.reg": torch.stack([seen[f"reg{k}"][1][:, y, z] for k, z, y in at]).numpy(),
                       "feat.cls": torch.stack([seen[f"cls{k}"][1][:, y, z] for k, z, y in at]).numpy(),
                       "ref.raw": torch.cat([a["reg"], a["obj"][:, None], a["cls"].max(1, keepdim=True).values], 1)[a["keep"]].numpy()}
        ref = []
        for use in SUBSETS:
            q = answers(raw, use)
            ref.append([[int(i), int(q["label"][i]), q["score"][i].item(), *q["boxes"][i].tolist()] for i in q["keep"]])
        lost[f"{key}-{int(scale * 100)}"] = [[[r0[1], int(level[r0[0]])] for r0 in rows] for rows in ref]
        write_pack("yolo", f"{key}-{int(scale * 100)}", arrays, rounded({"used": used, "ratio": r, "keep": a["keep"].tolist(), "strong": a["strong"], "sums": sums, "ref": ref}, 9))
        print(key, scale, [[(NAMES[l], GRIDS[k]) for l, k in rows] for rows in lost[f"{key}-{int(scale * 100)}"][:4]])
    head = net.head
    stem = LAYERS["stem"].conv.weight[drawn["stem"]]
    write_pack("yolo", "model", {
        "stem": stem.numpy(), "w.reg": torch.stack([p.weight[:, :, 0, 0] for p in head.reg_preds]).numpy(), "b.reg": torch.stack([p.bias for p in head.reg_preds]).numpy(),
        "w.obj": torch.stack([p.weight[0, :, 0, 0] for p in head.obj_preds]).numpy(), "b.obj": torch.cat([p.bias for p in head.obj_preds]).numpy(),
        "w.cls": quantize(torch.stack([p.weight[:, :, 0, 0] for p in head.cls_preds]).numpy(), bits=16), "b.cls": torch.stack([p.bias for p in head.cls_preds]).numpy(),
    }, {"photos": photos, "names": NAMES, "drawn": drawn, "channels": {n: m.conv.out_channels for n, m in LAYERS.items()}, "subsets": SUBSETS, "found": lost,
        "limits": {"score": SCORE, "iou": IOU}, "size": SIZE, "torch": torch.__version__,
        "counts": {"backbone": count(b), "neck": count(net.backbone) - count(b), "head": count(head)}})


if __name__ == "__main__":
    with torch.no_grad():
        main()
