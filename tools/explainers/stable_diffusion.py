"""The structure of Stable Diffusion v1, from its config files alone. The parts are built on torch's `meta` device: every layer has its real
shape and its real number of weights, but no values. Nothing is downloaded and the model is never run."""
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL, PNDMScheduler, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from common import OUT

SRC = Path.home() / ".cache/explainer-models/stable-diffusion"
PROMPTS = ["a small red house beside a lake", "an astronaut riding a horse", "a watercolour of a sleepy cat"]
read = lambda name: json.loads((SRC / name).read_text())
count = lambda m: sum(p.numel() for p in m.parameters())

with torch.device("meta"):
    unet = UNet2DConditionModel.from_config(read("unet/config.json"))
    vae = AutoencoderKL.from_config(read("vae/config.json"))
    text = CLIPTextModel(CLIPTextConfig(**{k: v for k, v in read("text_encoder/config.json").items() if k not in ("transformers_version", "torch_dtype", "architectures", "_name_or_path")}))
assert all(p.is_meta for m in (unet, vae, text) for p in m.parameters())

shapes, names = {}, {}
def watch(root, m):
    for n, x in m.named_modules():
        names[x] = f"{root}.{n}"
        def save(mod, args, kw, out, n=n):
            first = args[0] if args else kw.get("hidden_states", kw.get("sample"))
            out = getattr(out, "sample", out)
            out = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(first) and torch.is_tensor(out):
                shapes[f"{root}.{n}"] = (list(first.shape[1:]), list(out.shape[1:]))
        x.register_forward_hook(save, with_kwargs=True)
for root, m in (("unet", unet), ("vae", vae), ("text", text)):
    watch(root, m)
with torch.no_grad():
    states = torch.empty(1, 77, 768, device="meta")
    guess = unet(torch.empty(1, 4, 64, 64, device="meta"), torch.empty(1, device="meta"), states).sample
    picture = vae.decode(torch.empty(1, 4, 64, 64, device="meta")).sample
    print("shapes", guess.shape, picture.shape)
    try:
        print("text", text(torch.zeros(1, 77, dtype=torch.long, device="meta")).last_hidden_state.shape)
    except Exception as e:
        print("text did not run on meta:", e)


def tile(m, kind, skip=None):
    """One drawn part: its shapes, and every layer in it that has weights."""
    name = names[m]
    parts = []
    for n, x in m.named_modules():
        own = list(x.parameters(recurse=False))
        if own:
            w = getattr(x, "weight", own[0])
            i, o = shapes.get(names[x], (None, None))
            parts.append({"name": n or ("norm" if w.dim() == 1 else "conv"), "weight": list(w.shape), "bias": getattr(x, "bias", None) is not None, "count": sum(p.numel() for p in own), "in": i, "out": o})
    assert sum(p["count"] for p in parts) == count(m), name
    return {"id": name, "kind": kind, "in": shapes[name][0], "out": shapes[name][1], "count": count(m), "parts": parts, **({"skip": skip} if skip else {})}


def block(b, bridges=None):
    out = []
    for i, r in enumerate(b.resnets):
        out.append(tile(r, "res", bridges.pop() if bridges is not None else None))
        if getattr(b, "attentions", None) and i < len(b.attentions):
            out.append(tile(b.attentions[i], "attn"))
    for d in getattr(b, "downsamplers", None) or []:
        out.append(tile(d, "down"))
    for u in getattr(b, "upsamplers", None) or []:
        out.append(tile(u, "up"))
    return out


down, bridges = [], ["unet.conv_in"]
for b in unet.down_blocks:
    tiles = block(b)
    # A copy is kept after every pair and after every shrinking.
    for i, t in enumerate(tiles):
        if t["kind"] == "attn" or t["kind"] == "down" or (t["kind"] == "res" and not getattr(b, "attentions", None)):
            bridges.append(t["id"])
    down.append(tiles)
assert len(bridges) == 12
all_bridges = list(bridges)
r = unet.mid_block
mid = [tile(r.resnets[0], "res"), tile(r.attentions[0], "attn"), tile(r.resnets[1], "res")]
up = [block(b, bridges) for b in unet.up_blocks]
assert not bridges
tiles = [t for b in down + [mid] + up for t in b]
byid = {t["id"]: t for t in tiles} | {"unet.conv_in": tile(unet.conv_in, "conv")}
for t in tiles:
    if "skip" in t:
        t["skipShape"] = byid[t["skip"]]["out"]
        # What arrives from below and the copy are put side by side.
        assert t["parts"][1]["weight"][1] == t["in"][0], (t["parts"][1], t["in"])
d = vae.decoder
decoder = [tile(vae.post_quant_conv, "conv"), tile(d.conv_in, "conv"), {**tile(d.mid_block, "mid")}] + [tile(b, "block") for b in d.up_blocks]
last = {"id": "vae.out", "kind": "out", "in": shapes["vae.decoder.conv_norm_out"][0], "out": shapes["vae.decoder.conv_out"][1], "count": count(d.conv_norm_out) + count(d.conv_out),
        "parts": tile(d.conv_norm_out, "x")["parts"] + tile(d.conv_out, "x")["parts"]}
decoder.append(last)
assert sum(t["count"] for t in decoder) == count(d) + count(vae.post_quant_conv)
unet_in, unet_out = byid["unet.conv_in"], {"id": "unet.out", "kind": "out", "in": shapes["unet.conv_norm_out"][0], "out": shapes["unet.conv_out"][1],
    "count": count(unet.conv_norm_out) + count(unet.conv_out), "parts": tile(unet.conv_norm_out, "x")["parts"] + tile(unet.conv_out, "x")["parts"]}
time = {"count": count(unet.time_embedding), "parts": [{"name": n, "weight": list(x.weight.shape), "bias": True, "count": count(x), "in": None, "out": None} for n, x in unet.time_embedding.named_children() if count(x)]}
assert sum(t["count"] for t in tiles) + unet_in["count"] + unet_out["count"] + time["count"] == count(unet)

body = getattr(text, "text_model", text)
layer = body.encoder.layers[0]
parts_of = lambda m: [{"name": n, "weight": list(x.weight.shape), "bias": getattr(x, "bias", None) is not None, "count": count(x), "in": None, "out": None} for n, x in m.named_modules() if list(x.parameters(recurse=False))]
encoder = {"layer": parts_of(layer), "layers": len(body.encoder.layers), "layerCount": count(layer), "tables": parts_of(body.embeddings), "last": parts_of(body.final_layer_norm), "count": count(text), "heads": read("text_encoder/config.json")["num_attention_heads"]}
assert encoder["layers"] * encoder["layerCount"] + sum(p["count"] for p in encoder["tables"] + encoder["last"]) == count(text)

tok = CLIPTokenizer.from_pretrained(SRC / "tokenizer")
prompts = []
for p in PROMPTS:
    ids = tok(p, padding="max_length", max_length=77).input_ids
    prompts.append({"text": p, "ids": ids, "pieces": tok.convert_ids_to_tokens(ids)[:p.count(" ") + 6]})
    print(p, ids[:12], prompts[-1]["pieces"])

sch = PNDMScheduler.from_config(read("scheduler/scheduler_config.json"))
sch.set_timesteps(50)
meta = {"unet": {"conv_in": unet_in, "down": down, "mid": mid, "up": up, "out": unet_out, "time": time, "count": count(unet), "bridges": all_bridges, "heads": unet.config.attention_head_dim},
        "vae": {"tiles": decoder, "count": count(vae), "decoder": count(d) + count(vae.post_quant_conv)}, "text": encoder, "prompts": prompts,
        "scheduler": {**{k: v for k, v in read("scheduler/scheduler_config.json").items() if not k.startswith("_")}, "kept": [round(v, 7) for v in sch.alphas_cumprod.tolist()], "steps": [int(v) for v in sch.timesteps]}}
out = OUT / "stable-diffusion"
out.mkdir(parents=True, exist_ok=True)
(out / "model.json").write_text(json.dumps({"arrays": {}, "meta": meta}, separators=(",", ":")))
(out / "model.bin").write_bytes(b"\0" * 4)
print({"unet": count(unet), "vae": count(vae), "decoder": meta["vae"]["decoder"], "text": count(text)}, "attention layers", sum(t["kind"] == "attn" for t in tiles), "calls", len(sch.timesteps), sch.timesteps[:4].tolist(), sch.timesteps[-2:].tolist())
for b in down + [mid] + up:
    print([(t["kind"], t["in"], t["out"], t.get("skip"), t.get("skipShape")) for t in b])
print([(t["kind"], t["in"], t["out"], t["count"]) for t in decoder])
print(json.dumps(byid[tiles[1]["id"]])[:1800])
