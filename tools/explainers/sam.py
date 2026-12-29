"""Record Meta's SAM ViT-B: the encoder once per photo, then a grid of points, and a second point that says "not this".
Run: HF_HUB_OFFLINE=1 python tools/explainers/sam.py [preview.png]"""
import sys
import time
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import SamConfig, SamModel

from common import OUT, quantize, write_pack

torch.set_num_threads(4)
SRC = Path.home() / ".cache/explainer-models/sam"
dev = "cuda" if torch.cuda.is_available() else "cpu"
config = SamConfig.from_pretrained(SRC)
config.vision_config._attn_implementation = "sdpa"  # same sums, less memory
config.mask_decoder_config._attn_implementation = "eager"
net = SamModel(config)
weights = load_file(SRC / "model.safetensors")
missing, unused = net.load_state_dict(weights, strict=False)
print("missing", missing, "unused", unused)
# The table that places are measured with is stored once and used twice.
if "prompt_encoder.shared_embedding.positional_embedding" in missing:
    net.prompt_encoder.shared_embedding.positional_embedding.data = weights["shared_image_embedding.positional_embedding"].clone()
assert not unused and all("shared" in m for m in missing)
net.eval().to(dev)
for block in net.mask_decoder.transformer.layers:
    block.cross_attn_token_to_image.config._attn_implementation = "eager"  # so that it hands out its shares
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg", "flower": sl / "flower.jpg", "temple": sl / "china.jpg"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain",
           "flower": "vultilion on Flickr, CC BY 2.0", "temple": "danielbuechele on Flickr, CC BY 2.0"}
FIRST = {"cat": (0.4, 0.5), "coffee": (0.5, 0.45), "rocket": (0.5, 0.55), "flower": (0.5, 0.5), "temple": (0.25, 0.4)}
COLS, DRAWN = 15, 8


def runs(mask):
    """Lengths of equal stretches, row by row, starting with a stretch of 0. A stretch of 255 or more takes several bytes."""
    flat = mask.flatten()
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flat, [1 - flat[-1]]])))
    out = []
    for n in np.diff(np.concatenate([[0], edges])):
        out += [255] * (n // 255) + [n % 255]
    return out


def row_shares(layer, x, y, py, px):
    """What one patch looks at in one layer, averaged over the heads, on the 64x64 map. Checked against the layer's own output."""
    a, side = layer.attn, x.shape[1]
    w = layer.window_size
    n, r, c = ((py // w) * 5 + px // w, py % w, px % w) if w else (0, py, px)
    qkv = a.qkv(x[n]).reshape(side * side, 3, a.num_attention_heads, -1).permute(1, 2, 0, 3)
    q, k, v = qkv[0][:, r * side + c], qkv[1], qkv[2]
    s = torch.einsum("hc,hnc->hn", q * a.scale, k)
    rh, rw = a.get_rel_pos(side, side, a.rel_pos_h)[r], a.get_rel_pos(side, side, a.rel_pos_w)[c]
    s = s + (torch.einsum("hc,kc->hk", q, rh)[:, :, None] + torch.einsum("hc,kc->hk", q, rw)[:, None, :]).flatten(1)
    p = s.softmax(-1)
    back = a.proj(torch.einsum("hn,hnc->hc", p, v).flatten())
    assert (back - y[n, r, c]).abs().max() < 2e-3 * max(1, y[n, r, c].abs().max().item()), (back - y[n, r, c]).abs().max()
    m = p.mean(0).view(side, side)
    if not w:
        return m
    full = torch.zeros(70, 70, device=m.device)
    full[py // w * w : py // w * w + w, px // w * w : px // w * w + w] = m
    return full[:64, :64]


@torch.no_grad()
def ask(embedding, points, labels, multi):
    """points: tries x points per try x 2, in the 1024 frame."""
    masks, scores, made = [], [], []
    hs = [m.register_forward_hook(lambda m, i, o: made.append(o[0].cpu())) for m in net.mask_decoder.output_hypernetworks_mlps]
    for p, l in zip(points.split(16), labels.split(16)):
        o = net(image_embeddings=embedding, input_points=p[None].to(dev), input_labels=l[None].to(dev), multimask_output=multi)
        masks.append(o.pred_masks[0].cpu())
        scores.append(o.iou_scores[0].cpu())
    for q in hs:
        q.remove()
    # The 32 numbers that each mask multiplies the enlarged maps with.
    each = torch.stack([torch.cat(made[i::4]) for i in range(4)], 1)
    return torch.cat(masks), torch.cat(scores), each


def hook(module, store, key):
    return module.register_forward_hook(lambda m, i, kw, o: store.setdefault(key, []).append((i, kw, o)), with_kwargs=True)


info, preview, times, totals = [], [], [], np.zeros(3, int)
filters = net.vision_encoder.patch_embed.projection
drawn_filters = drawn_maps = None
dec = net.mask_decoder
for name, path in PHOTOS.items():
    im = Image.open(path).convert("RGB")
    k = 1024 / max(im.size)
    w, h = int(im.width * k + 0.5), int(im.height * k + 0.5)
    big = np.asarray(im.resize((w, h), Image.BILINEAR))
    x = torch.zeros(1, 3, 1024, 1024)
    x[0, :, :h, :w] = torch.tensor((big.astype(np.float32) / 255 - MEAN) / STD).permute(2, 0, 1)
    x = x.to(dev)
    rows = round(COLS * h / w)
    grid = torch.tensor([[(c + 0.5) * w / COLS, (r + 0.5) * h / rows] for r in range(rows) for c in range(COLS)])
    grid = grid.round()
    want = torch.tensor([FIRST[name][0] * w, FIRST[name][1] * h])
    first = int(((grid - want) ** 2).sum(1).argmin())
    py, px = int(grid[first, 1] // 16), int(grid[first, 0] // 16)
    H = -(-h // 16)  # rows of the 64x64 maps that hold photo
    Q = -(-h // 4)
    with torch.no_grad():
        seen = {}
        hs = [hook(l.attn, seen, i) for i, l in enumerate(net.vision_encoder.layers)] + [hook(filters, seen, "patch")]
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        emb = net.get_image_embeddings(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time() - t
        for q in hs:
            q.remove()
        shares = torch.stack([row_shares(l, seen[i][0][1]["hidden_states"], seen[i][0][2][0], py, px) for i, l in enumerate(net.vision_encoder.layers)])
        patch = seen["patch"][0][2][0]
        if drawn_filters is None:
            drawn_filters = patch.std((1, 2)).topk(DRAWN).indices.sort().values
            drawn_maps = emb[0, :, :H].std((1, 2)).topk(DRAWN).indices.sort().values

        ones = torch.ones(len(grid), 1, dtype=torch.long)
        t2 = time.time()
        masks, scores, each = ask(emb, grid[:, None], ones, True)
        t2 = (time.time() - t2) / len(grid)
        times.append([t, t2])
        # The first point stays, the second says "not this". At the place of the first point itself: the first point alone.
        pair = torch.stack([grid[first].expand_as(grid), grid], 1)
        pm, ps, _ = ask(emb, pair, torch.tensor([[1, 0]]).expand(len(grid), 2), False)
        am, as_, _ = ask(emb, grid[first][None, None], ones[:1], False)
        pm[first], ps[first] = am[0], as_[0]

        # The first point once more, with everything written down.
        seen = {}
        mods = {"up": dec.upscale_conv2, "score": dec.iou_prediction_head.proj_out, **{f"hyper{i}": m for i, m in enumerate(dec.output_hypernetworks_mlps)},
                **{f"look{i}": l.cross_attn_token_to_image for i, l in enumerate(dec.transformer.layers)}, "prompt": net.prompt_encoder}
        hs = [hook(m, seen, key) for key, m in mods.items()]
        dm, ds, _ = ask(emb, grid[first][None, None], ones[:1], True)
        for q in hs:
            q.remove()
        up = dec.activation(seen["up"][0][2])[0]
        hyper = torch.stack([seen[f"hyper{i}"][0][2].flatten() for i in range(4)])
        assert ((hyper[1:] @ up.flatten(1)).view(3, 256, 256).cpu() - dm[0]).abs().max() < 1e-2
        # Alone and in a batch of 16, the GPU rounds a little differently. Say how much, and keep the run whose sums are recorded.
        d = (dm[0] - masks[first]).abs().max().item()
        print("alone against in a batch: largest logit difference", round(d, 4), "of", round(dm.abs().max().item(), 1), "pixels that change side", int(((dm[0] > 0) != (masks[first] > 0)).sum()))
        assert d < 5e-3 * dm.abs().max().item()
        masks[first], scores[first], each[first] = dm[0], ds[0], hyper.cpu()
        looks = torch.stack([seen[f"look{i}"][0][2][1][0].mean(0)[2:5] for i in range(2)]).view(2, 3, 64, 64)
        code = seen["prompt"][0][2][0][0, 0]

    # Did "not this" work? Of all second points inside the first mask: how many are outside the new one?
    cell = (grid // 4).long()
    alone_in = am[0, 0, cell[:, 1], cell[:, 0]] > 0
    still_in = pm[torch.arange(len(grid)), 0, cell[:, 1], cell[:, 0]] > 0
    alone_in[first] = False
    asked, obeyed = int(alone_in.sum()), int((alone_in & ~still_in).sum())
    kept_first = int((pm[alone_in, 0, cell[first, 1], cell[first, 0]] > 0).sum())
    print("second points inside the mask", asked, "given up", obeyed, "first point kept", kept_first)
    totals += [asked, obeyed, kept_first]
    stretches, at = [], [0]
    for m in [q.numpy().astype(np.uint8) for q in (masks[:, :, :Q] > 0).flatten(0, 1)] + [q.numpy().astype(np.uint8) for q in (pm[:, 0, :Q] > 0)]:
        stretches += runs(m)
        at.append(len(stretches))
    q16 = lambda t, s=False: quantize(t.detach().cpu().numpy(), s, 16)
    arrays = {"runs": np.array(stretches, np.uint8), "at": np.array(at, np.float32), "scores": scores.numpy(), "pairScores": ps[:, 0].numpy(),
              "shares": q16(shares[:, :H]), "looks": q16(looks[:, :, :H]), "patch": q16(patch[drawn_filters, :H], True), "maps": q16(emb[0, drawn_maps, :H], True),
              "pixels": x[0, :, py * 16 : py * 16 + 16, px * 16 : px * 16 + 16].cpu().numpy(), "up": q16(up[:, 2:Q:4, 2::4], True), "hyper": each[:, 1:].numpy(),
              "scoreIn": seen["score"][0][1].get("input", seen["score"][0][0][0] if seen["score"][0][0] else None).flatten().cpu().numpy(),
              "ref.logits": dm[0][:, 2:Q:4, 2::4].numpy(), "ref.code": code.detach().cpu().numpy(), "ref.area": (masks[:, :, :Q] > 0).sum((2, 3)).float().numpy(), "ref.pairArea": (pm[:, 0, :Q] > 0).sum((1, 2)).float().numpy()}
    write_pack("sam", name, arrays, {"w": w, "h": h, "rows": rows, "cols": COLS, "first": first, "points": grid.tolist(), "mapRows": H, "maskRows": Q, "place": [py, px], "asked": asked, "obeyed": obeyed, "keptFirst": kept_first})
    im.resize((640, round(640 * im.height / im.width)), Image.LANCZOS).save(OUT / "sam" / f"{name}.jpg", quality=86)
    info.append({"id": name, "w": w, "h": h, "credit": CREDITS[name]})
    best = scores.argmax(1)
    print(name, (w, h), "rows", rows, "first", first, "scores", ds[0].numpy().round(3), "alone", as_.flatten().numpy().round(3), "areas", [(m[:Q] > 0).float().mean().item() for m in dm[0]], "best picks", np.bincount(best.numpy(), minlength=3), "moved by second point", ((pm[:, 0, :Q] > 0).float().mean((1, 2)).quantile(torch.tensor([0, 0.25, 0.5, 0.75, 1.0]))).numpy().round(3))
    base = np.asarray(im.resize((256, round(256 * h / w)))).astype(np.float32)
    tint = lambda m: Image.fromarray(np.where(np.asarray(Image.fromarray((m[:Q].numpy() > 0).astype(np.uint8) * 255).resize((base.shape[1], base.shape[0])))[..., None] > 127, base * 0.5 + np.array([60, 120, 255]) * 0.5, base * 0.55).astype(np.uint8))
    far = (pm[:, 0, :Q] > 0).float().sum((1, 2))
    odd = int(((pm[:, 0, :Q] > 0) ^ (am[0, 0, :Q] > 0)).float().sum((1, 2)).argmax())
    preview.append([tint(dm[0][0]), tint(dm[0][1]), tint(dm[0][2]), tint(am[0, 0]), tint(pm[odd, 0])])
    print("   strongest second point", odd, grid[odd].tolist(), "score", round(ps[odd, 0].item(), 3))

count = lambda m: sum(p.numel() for p in m.parameters())
P = net.prompt_encoder
arrays = {"filters": quantize(filters.weight[drawn_filters].detach().cpu().numpy(), True, 16), "filterBias": filters.bias[drawn_filters].detach().cpu().numpy(),
          "table": P.shared_embedding.positional_embedding.detach().cpu().numpy(), "yes": P.point_embed[1].weight[0].detach().cpu().numpy(), "no": P.point_embed[0].weight[0].detach().cpu().numpy(),
          "score.w": dec.iou_prediction_head.proj_out.weight.detach().cpu().numpy(), "score.b": dec.iou_prediction_head.proj_out.bias.detach().cpu().numpy()}
c = config.vision_config
write_pack("sam", "model", arrays, {"photos": info, "filters": drawn_filters.tolist(), "maps": drawn_maps.tolist(), "everywhere": c.global_attn_indexes, "window": c.window_size,
    "counts": {"encoder": count(net.vision_encoder), "prompt": count(P) - P.shared_embedding.positional_embedding.numel(), "decoder": count(dec), "table": P.shared_embedding.positional_embedding.numel()},
    "ms": {"encoder": float(np.median([t[0] for t in times[1:]]) * 1000), "point": float(np.median([t[1] for t in times[1:]]) * 1000), "device": dev}, "totals": dict(zip(["asked", "obeyed", "keptFirst"], totals.tolist())), "torch": torch.__version__})
print("times", times, {"encoder": count(net.vision_encoder), "prompt": count(P), "decoder": count(dec)})
if dev == "cuda":
    print("GPU peak MB", torch.cuda.max_memory_allocated() // 2**20)
if len(sys.argv) > 1:
    s = Image.new("RGB", (5 * 256, len(preview) * 172))
    for r, row in enumerate(preview):
        for q, m in enumerate(row):
            s.paste(m, (q * 256, r * 172))
    s.save(sys.argv[1])
