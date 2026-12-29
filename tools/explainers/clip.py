"""Record OpenAI's CLIP ViT-B/32 on six photos and ten sentences, and what it makes of the same words in another order.
Run: HF_HUB_OFFLINE=1 python tools/explainers/clip.py"""
import random
from pathlib import Path

import numpy as np
import skimage
import sklearn
import torch
from PIL import Image
from transformers import CLIPConfig, CLIPModel, PreTrainedTokenizerFast

from common import quantize, write_pack

torch.set_num_threads(4)
SRC = Path.home() / ".cache/explainer-models/clip"
config = CLIPConfig.from_pretrained(SRC, attn_implementation="eager")
net = CLIPModel(config)
missing, unused = net.load_state_dict(torch.load(SRC / "pytorch_model.bin", weights_only=True), strict=False)
print("missing", missing, "unused", unused)
assert not missing and all("position_ids" in u for u in unused)
net.eval()
tok = PreTrainedTokenizerFast(tokenizer_file=str(SRC / "tokenizer.json"))
MEAN, STD = np.array([0.48145466, 0.4578275, 0.40821073], np.float32), np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

sk, sl = Path(skimage.__file__).parent / "data", Path(sklearn.__file__).parent / "datasets/images"
PHOTOS = {"cat": sk / "chelsea.png", "coffee": sk / "coffee.png", "rocket": sk / "rocket.jpg", "flower": sl / "flower.jpg", "temple": sl / "china.jpg", "astronaut": sk / "astronaut.png"}
CREDITS = {"cat": "Stefan van der Walt, CC0", "coffee": "Rachel Michetti, CC0", "rocket": "SpaceX, public domain", "flower": "vultilion on Flickr, CC BY 2.0, cropped",
           "temple": "danielbuechele on Flickr, CC BY 2.0, cropped", "astronaut": "NASA, public domain"}
# One sentence for each photo, in the same order, then four that name something more general or something else.
SENTENCES = ["a close photo of a cat with green eyes", "a cup of coffee and a small spoon on a red plate", "a white rocket standing between two towers at night",
             "an orange flower in front of dark green leaves", "an old tower with many roofs beside a lake", "an astronaut in an orange suit in front of a flag",
             "a dog", "something to drink", "a building", "a person"]
SWAPS = [["flower", "an orange flower and green leaves", "a green flower and orange leaves"], ["coffee", "a cup on a plate", "a plate on a cup"], ["coffee", "a spoon next to a cup", "a cup next to a spoon"]]
TRIES, DRAWN = 20, 10


def crop(path):
    im = Image.open(path).convert("RGB")
    k = 224 / min(im.size)
    im = im.resize((max(224, int(im.width * k)), max(224, int(im.height * k))), Image.BICUBIC)
    x, y = (im.width - 224) // 2, (im.height - 224) // 2
    return np.asarray(im.crop((x, y, x + 224, y + 224)))


def scores(layers, states, at, shares, causal):
    """The attention of one place, before softmax: its question times every key, for each layer and head."""
    out = []
    for l, layer in enumerate(layers):
        a, h = layer.self_attn, layer.layer_norm1(states[l])
        q = a.q_proj(h).unflatten(-1, (a.num_heads, a.head_dim))[torch.arange(len(at)), at]
        k = a.k_proj(h).unflatten(-1, (a.num_heads, a.head_dim))
        s = torch.einsum("bhd,bnhd->bhn", q, k) / a.head_dim**0.5
        full = s.clone()
        if causal:
            full[torch.arange(s.shape[-1])[None, None].expand_as(s) > at[:, None, None]] = -torch.inf
        want = shares[l][torch.arange(len(at)), :, at]
        assert (full.softmax(-1) - want).abs().max() < 1e-4
        out.append(s)
    return torch.stack(out, 1)  # sentence or photo, layer, head, place


@torch.no_grad()
def read(sentences):
    """End states before the projection, and the arrows, exactly as the library makes them."""
    ids = [tok(s)["input_ids"] for s in sentences]
    n = max(map(len, ids))
    end = tok.convert_tokens_to_ids("<|endoftext|>")
    batch = torch.tensor([i + [end] * (n - len(i)) for i in ids])
    at = batch.argmax(-1)  # the end mark has the highest number; the first one counts
    out = net.text_model(input_ids=batch, output_hidden_states=True, output_attentions=True)
    state = out.last_hidden_state[torch.arange(len(ids)), at]
    return ids, at, out, state


def main():
    pixels = np.stack([crop(p) for p in PHOTOS.values()])
    x = torch.tensor((pixels.astype(np.float32) / 255 - MEAN) / STD).permute(0, 3, 1, 2)
    arrays = {}
    with torch.no_grad():
        seen = net.vision_model(pixel_values=x, output_hidden_states=True, output_attentions=True)
        photo_state = seen.pooler_output
        looks = scores(net.vision_model.encoder.layers, seen.hidden_states, torch.zeros(len(x), dtype=torch.long), seen.attentions, False)
        ids, at, told, text_state = read(SENTENCES)
        reads = scores(net.text_model.encoder.layers, told.hidden_states, at, told.attentions, True)
        # The browser gets these states and projections in 16 bits and does the rest itself.
        VP, TP = quantize(net.visual_projection.weight.numpy(), True, 16), quantize(net.text_projection.weight.numpy(), True, 16)
        unit = lambda v: v / v.norm(dim=-1, keepdim=True)
        full = net(input_ids=torch.tensor([i + [ids[0][-1]] * (max(map(len, ids)) - len(i)) for i in ids]), pixel_values=x)
        arrow_p, arrow_t = unit(net.visual_projection(photo_state)), unit(net.text_projection(text_state))
        sim = arrow_p @ arrow_t.T
        scale = net.logit_scale.exp().item()
        assert (sim * scale - full.logits_per_image).abs().max() < 1e-3
        print("scale", scale)
        print(np.round(sim.numpy(), 3))
        print(np.round((sim * scale).softmax(-1).numpy(), 3))
        six = sim[:, :6] * scale
        y = torch.arange(6)
        ce = torch.nn.functional.cross_entropy
        print("loss of the six pairs", ce(six, y).item(), ce(six.T, y).item())

        # Experiment: the same words, shuffled.
        rnd, mixed = random.Random(3), []
        for s in SENTENCES[:6]:
            w, group = s.split(), set()
            while len(group) < TRIES:
                m = w[:]
                rnd.shuffle(m)
                if m != w:
                    group.add(" ".join(m))
            mixed.append(sorted(group))
        flat = [s for g in mixed for s in g]
        mixed_state = read(flat)[3]
        ms = unit(net.text_projection(mixed_state)) @ arrow_p.T
        right = ms.argmax(-1).view(6, TRIES) == y[:, None]
        own = torch.stack([ms.view(6, TRIES, 6)[i, :, i] for i in range(6)])
        shuffle = [{"kept": int(right[i].sum()), "mean": own[i].mean().item(), "low": own[i].min().item(), "high": own[i].max().item(), "normal": sim[i, i].item(), "other": max(sim[j, i].item() for j in range(6) if j != i)} for i in range(6)]
        for r in shuffle:
            print({k: round(v, 3) for k, v in r.items()})
        swap_state = read([s for _, a, b in SWAPS for s in (a, b)])[3]
        ss = unit(net.text_projection(swap_state)) @ arrow_p.T
        swaps = [{"photo": n, "a": a, "b": b, "simA": ss[2 * i, list(PHOTOS).index(n)].item(), "simB": ss[2 * i + 1, list(PHOTOS).index(n)].item()} for i, (n, a, b) in enumerate(SWAPS)]
        for s in swaps:
            print(s)

        filters = net.vision_model.embeddings.patch_embedding
        maps = filters(x)
        chosen = maps.std((0, 2, 3)).topk(DRAWN).indices.sort().values
        arrays.update({
            "pixels": pixels.astype(np.uint8), "filters": quantize(filters.weight[chosen].numpy(), True, 16), "patch": quantize(maps[:, chosen].numpy(), True, 16),
            "looks": quantize(looks.numpy(), False, 16), "reads": quantize(reads.numpy(), False, 16),
            "photo.state": photo_state.numpy(), "text.state": text_state.numpy(), "photo.project": VP, "text.project": TP,
            "mixed.state": quantize(mixed_state.numpy(), True, 16), "swap.state": quantize(swap_state.numpy(), True, 16),
            "ref.sim": sim.numpy(), "ref.mixed": ms.numpy(), "ref.swap": ss.numpy(), "ref.photo": arrow_p[:2].numpy(), "ref.text": arrow_t[:2].numpy(),
            "ref.share": torch.stack([a[:, :, 0].mean(1)[:, 1:] for a in seen.attentions], 1).numpy(),
        })
        # The first words' own lists: ten numbers of each, as drawn on the board.
        words = net.text_model.embeddings(input_ids=torch.tensor([i + [ids[0][-1]] * (max(map(len, ids)) - len(i)) for i in ids]))
        table = net.text_model.embeddings.token_embedding.weight
        pos = net.text_model.embeddings.position_embedding.weight
        batch = torch.tensor([i + [ids[0][-1]] * (max(map(len, ids)) - len(i)) for i in ids])
        assert (words - table[batch] - pos[: batch.shape[1]]).abs().max() < 1e-6
        arrays["words"], arrays["places"] = table[batch][:, :, :24].numpy(), pos[: batch.shape[1], :24].numpy()
        count = lambda m: sum(p.numel() for p in m.parameters())
        meta = {"photos": list(PHOTOS), "credits": CREDITS, "sentences": SENTENCES, "tokens": [tok.convert_ids_to_tokens(i) for i in ids], "ids": ids, "mean": MEAN.tolist(), "std": STD.tolist(),
                "drawn": chosen.tolist(), "scale": scale, "mixed": mixed, "shuffle": shuffle, "tries": TRIES, "swaps": swaps, "vocab": config.text_config.vocab_size,
                "counts": {"all": count(net), "patches": count(filters), "photoRest": count(net.vision_model) - count(filters), "photoProject": count(net.visual_projection),
                           "words": table.numel() + pos.numel(), "textRest": count(net.text_model) - table.numel() - pos.numel(), "textProject": count(net.text_projection)},
                "loss": [ce(six, y).item(), ce(six.T, y).item()], "torch": torch.__version__}
        write_pack("clip", "model", arrays, meta)
        print(meta["tokens"], meta["counts"])


main()
