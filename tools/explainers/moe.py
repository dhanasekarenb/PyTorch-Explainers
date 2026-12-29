"""A small mixture of experts for the Explainers, trained here on Shakespeare, letter by letter.

Run: python tools/explainers/moe.py
Trains three networks (with the balance loss, without it, and one with a plain MLP), keeps them in
~/.cache/explainer-models/moe and then saves what the first one computes. Delete that folder to train again.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import write_pack
from gpt2 import MODELS, np32, u16

L, H, D, E, TOP, WIDE, CONTEXT = 4, 4, 128, 4, 2, 256, 128
STEPS, BATCH, RATE, BALANCE = 3000, 64, 2e-3, 0.02
TEXTS = ["Ay, but the mustard is too hot", "The match is made, and all is", "And time it is, when raging war", "Some comet or unusual prodigy"]
T = 28
DIMS = 16


class Expert(nn.Sequential):
    def __init__(self, wide=WIDE):
        super().__init__(nn.Linear(D, wide), nn.GELU(), nn.Linear(wide, D))


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(D, E, bias=False)
        self.experts = nn.ModuleList(Expert() for _ in range(E))
        self.off = None

    def forward(self, x):
        score = self.router(x)
        if self.off is not None:
            score = score.index_fill(-1, torch.tensor([self.off], device=x.device), -torch.inf)
        best, who = score.topk(TOP, -1)
        weight = torch.zeros_like(score).scatter(-1, who, best.softmax(-1))
        # Every expert works on every letter here and the weights pick. That is slower than sending letters around, but equal.
        each = torch.stack([e(x) for e in self.experts], -2)
        self.seen = dict(x=x, score=score, weight=weight, each=each)
        # Balance: share of the places an expert gets × its mean chance, added over experts, × their number. 1 is even.
        load = (weight > 0).float().flatten(0, -2).mean(0) / TOP
        chance = score.softmax(-1).flatten(0, -2).mean(0)
        self.balance = E * (load.detach() * chance).sum()
        return (weight.unsqueeze(-1) * each).sum(-2)


class Block(nn.Module):
    def __init__(self, plain):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.join = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.mlp = Expert() if plain else Experts()

    def forward(self, x, drop):
        B, N, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, N, D)
        att = F.dropout(self.join(y), drop)
        mlp = F.dropout(self.mlp(self.n2(x + att)), drop)
        self.seen = dict(pre=x, q=q, k=k, att=att, mlp=mlp)
        return x + att + mlp


class Net(nn.Module):
    def __init__(self, letters, plain=False):
        super().__init__()
        self.letter, self.place = nn.Embedding(letters, D), nn.Embedding(CONTEXT, D)
        self.blocks = nn.ModuleList(Block(plain) for _ in range(L))
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, letters, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, ids):
        drop = 0.1 if self.training else 0.0
        x = self.letter(ids) + self.place(torch.arange(ids.shape[1], device=ids.device))
        for b in self.blocks:
            x = b(x, drop)
        self.last = self.norm(x)
        return self.head(self.last)

    def balance(self):
        return sum(b.mlp.balance for b in self.blocks) / L if isinstance(self.blocks[0].mlp, Experts) else torch.zeros(())


def main() -> None:
    text = (MODELS / "data" / "shakespeare.txt").read_text()
    chars = sorted(set(text))
    data = torch.tensor([chars.index(c) for c in text])
    cut = int(len(data) * 0.9)
    train, held = data[:cut].cuda(), data[cut:].cuda()
    n = (len(held) - 1) // CONTEXT
    hx, hy = held[: n * CONTEXT].view(n, CONTEXT), held[1 : n * CONTEXT + 1].view(n, CONTEXT)

    @torch.no_grad()
    def loss_of(net, every=1):
        net.eval()
        xs, ys = hx[::every], hy[::every]
        return float(np.mean([F.cross_entropy(net(x).flatten(0, 1), y.flatten()).item() * len(x) for x, y in zip(xs.split(64), ys.split(64))]) * len(xs.split(64)) / len(xs))

    def fit(name, weight, plain=False):
        file = MODELS / "moe" / f"{name}.pt"
        net = None
        if file.exists():
            net = Net(len(chars), plain).cuda()
            saved = torch.load(file, weights_only=True)
            net.load_state_dict(saved["net"])
            return net, saved["info"]
        torch.manual_seed(1)
        net = Net(len(chars), plain).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=RATE, betas=(0.9, 0.99), weight_decay=0.05)
        start, curve = time.time(), []
        for s in range(STEPS + 1):
            if s % 250 == 0:
                curve.append([s, loss_of(net, 8)])
                print(name, s, round(curve[-1][1], 3), f"{time.time() - start:.0f}s", flush=True)
            if s == STEPS:
                break
            net.train()
            for g in opt.param_groups:
                g["lr"] = RATE * min(1, (s + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / STEPS)))
            at = torch.randint(len(train) - CONTEXT - 1, (BATCH,), device="cuda")
            batch = train[at[:, None] + torch.arange(CONTEXT + 1, device="cuda")]
            loss = F.cross_entropy(net(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
            opt.zero_grad(set_to_none=True)
            (loss + weight * L * net.balance()).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        info = dict(seconds=round(time.time() - start), curve=curve, params=sum(p.numel() for p in net.parameters()))
        file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(net=net.state_dict(), info=info), file)
        return net, info

    @torch.no_grad()
    def loads(net):
        """Which expert every held-out letter goes to: counts by block, letter and expert, and the balance loss."""
        net.eval()
        count = torch.zeros(L, len(chars), E, device="cuda")
        first = torch.zeros(L, len(chars), E, device="cuda")
        chance = torch.zeros(L, E, device="cuda")
        for x in hx.split(64):
            net(x)
            for b, block in enumerate(net.blocks):
                s = block.mlp.seen
                w = s["weight"].flatten(0, 1)
                count[b].index_add_(0, x.flatten(), (w > 0).float())
                first[b].index_add_(0, x.flatten(), F.one_hot(w.argmax(-1), E).float())
                chance[b] += s["score"].softmax(-1).flatten(0, 1).sum(0)
        load = count.sum(1) / hx.numel() / TOP
        chance /= hx.numel()
        return count, first, load, chance

    nets = {name: fit(name, w, plain) for name, w, plain in (("balanced", BALANCE, False), ("free", 0.0, False), ("plain", 0.0, True))}
    result = {}
    for name, (net, info) in nets.items():
        result[name] = dict(info, loss=loss_of(net))
        if name != "plain":
            _, _, load, chance = loads(net)
            result[name] |= dict(load=np32(load).tolist(), chance=np32(chance).tolist(), balance=np32(E * (load * chance).sum(-1)).tolist())
        print(name, {k: v for k, v in result[name].items() if k != "curve"})
    net = nets["balanced"][0]
    count, first, load, _ = loads(net)
    print("letters by expert, block by block")
    for b in range(L):
        for e in range(E):
            f = first[b, :, e] / first[b].sum(-1).clamp(min=1)
            top = [(chars[i], round(float(f[i]), 2)) for i in f.argsort(descending=True).tolist() if first[b, i].sum() > 300][:14]
            print(b + 1, e + 1, top)
    # One expert closed: its letters go to the next best one.
    closed = np.zeros((L, E), np.float32)
    for b in range(L):
        for e in range(E):
            net.blocks[b].mlp.off = e
            closed[b, e] = loss_of(net)
            net.blocks[b].mlp.off = None
    print("one closed\n", closed.round(3))
    torch.manual_seed(3)
    ids = torch.tensor([[chars.index("\n")]], device="cuda")
    with torch.no_grad():
        for _ in range(240):
            ids = torch.cat([ids, torch.multinomial((net(ids[:, -CONTEXT:])[:, -1] / 0.8).softmax(-1), 1)], 1)
    sample = "".join(chars[i] for i in ids[0, 1:].tolist())
    print(sample)

    dims = [int(i) for i in np.linspace(2, D - 3, DIMS)]
    net.eval()
    for s, line in enumerate(TEXTS):
        assert line in text[cut:], line
        start = text.index(line, cut)
        x = data[start : start + T][None].cuda()
        with torch.no_grad():
            out = net(x)[0]
        every = lambda f: np.stack([np32(f(b)) for b in net.blocks])
        weight = every(lambda b: b.mlp.seen["weight"][0])
        who = np.argsort(-weight, -1, kind="stable")[..., :TOP]
        each = every(lambda b: b.mlp.seen["each"][0][..., dims])
        arrays = dict(
            q=u16(every(lambda b: b.seen["q"][0])), k=u16(every(lambda b: b.seen["k"][0])),
            pre=every(lambda b: b.seen["pre"][0][:, dims]), att=every(lambda b: b.seen["att"][0][:, dims]), mlp=every(lambda b: b.seen["mlp"][0][:, dims]),
            each=np.take_along_axis(each, who[..., None], 2), who=who.astype(np.uint8), x=u16(every(lambda b: b.mlp.seen["x"][0])), final=u16(np32(net.last[0])))
        write_pack("moe", f"t{s}", arrays, dict(text=line, letters=list(text[start : start + T + 1])))
        att = every(lambda b: (b.seen["q"][0] @ b.seen["k"][0].transpose(-1, -2) / (D // H) ** 0.5).masked_fill(torch.ones(T, T, device="cuda").triu(1).bool(), -torch.inf).softmax(-1))
        write_pack("moe", f"check{s}", dict(share=att, score=every(lambda b: b.mlp.seen["score"][0]), weight=weight, chance=np32(out.softmax(-1))), {})
        print(repr(line), "right:", "".join(chars[i] if i == j else "_" for i, j in zip(out.argmax(-1).tolist(), data[start + 1 : start + T + 1].tolist())))
    size = lambda m: sum(p.numel() for p in m.parameters())
    write_pack("moe", "model", dict(router=np.stack([np32(b.mlp.router.weight) for b in net.blocks]), head=np32(net.head.weight), first=np32(first), count=np32(count), closed=closed), dict(
        chars=chars, texts=TEXTS, layers=L, heads=H, width=D, headSize=D // H, experts=E, top=TOP, wide=WIDE, context=CONTEXT, slots=T, balance=BALANCE, steps=STEPS, batch=BATCH,
        trainLetters=cut, heldLetters=int(hx.numel()), result=result, sample=sample, expertParams=size(net.blocks[0].mlp.experts[0]), routerParams=size(net.blocks[0].mlp.router),
        blockParams=size(net.blocks[0]), torch=torch.__version__, card=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
