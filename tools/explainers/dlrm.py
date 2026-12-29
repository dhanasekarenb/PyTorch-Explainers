"""A small DLRM for the Explainers: will this person give this film 4 stars or more? Trained here on MovieLens.

Run: python tools/explainers/dlrm.py
Data: MovieLens ml-latest-small, GroupLens, University of Minnesota (read its README for the terms).
Only a handful of people are exported, under new numbers that are not those of the data set.
"""
import csv
import io
import re
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import write_pack
from gpt2 import MODELS, np32

DIM, WIDE, MID, FILMS, PEOPLE = 16, 32, 16, 120, 8
INPUTS = ["Person", "Film", "Genres", "Decade", "Numbers"]
DENSE = ["film’s mean stars", "film’s number of ratings", "person’s mean stars", "person’s number of ratings", "year of the film"]
PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]
PULL = 20  # a mean from few ratings is pulled to the mean of all, as if it had 20 more


class DLRM(nn.Module):
    def __init__(self, people, films, genres, decades, products=True):
        super().__init__()
        self.person, self.film, self.genre, self.decade = (nn.Embedding(n, DIM) for n in (people, films, genres, decades))
        for t in (self.person, self.film, self.genre, self.decade):
            nn.init.normal_(t.weight, std=0.1)
        self.b1, self.b2 = nn.Linear(len(DENSE), WIDE), nn.Linear(WIDE, DIM)
        self.products = products
        self.t1, self.t2, self.t3 = nn.Linear(DIM + len(PAIRS) if products else DIM * 5, WIDE), nn.Linear(WIDE, MID), nn.Linear(MID, 1)

    def vectors(self, who, film, bag, decade, dense):
        genres = bag @ self.genre.weight / bag.sum(1, keepdim=True)
        return torch.stack([self.person(who), self.film(film), genres, self.decade(decade), self.b2(F.relu(self.b1(dense)))], 1)

    def top(self, v, off=None, drop=0.0):
        """`off`: one of the five vectors, or a pair, whose numbers are set to 0."""
        if isinstance(off, int):
            v = v.clone()
            v[:, off] = 0
        if self.products:
            z = torch.stack([(v[:, i] * v[:, j]).sum(1) for i, j in PAIRS], 1)
            if isinstance(off, tuple):
                z = z.clone()
                z[:, PAIRS.index(off)] = 0
            x = torch.cat([v[:, 4], z], 1)
        else:
            x = v.flatten(1)
        h1 = F.relu(self.t1(x))
        h2 = F.relu(self.t2(F.dropout(h1, drop, self.training)))
        return self.t3(h2)[:, 0], x, h1, h2

    def forward(self, *a, off=None, drop=0.0):
        return self.top(self.vectors(*a), off, drop)[0]


def auc(score, y) -> float:
    """How often a liked film gets the higher chance than one that was not liked. Ties count half."""
    from scipy.stats import rankdata

    r, pos = rankdata(score), y > 0.5
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def main() -> None:
    z = zipfile.ZipFile(MODELS / "data" / "ml-latest-small.zip")
    read = lambda n: list(csv.DictReader(io.TextIOWrapper(z.open(f"ml-latest-small/{n}.csv"), "utf-8")))
    movies, ratings = read("movies"), read("ratings")
    at = {m["movieId"]: i for i, m in enumerate(movies)}
    genres = sorted({g for m in movies for g in m["genres"].split("|")})
    bag = np.zeros((len(movies), len(genres)), np.float32)
    year = np.zeros(len(movies))
    for i, m in enumerate(movies):
        for g in m["genres"].split("|"):
            bag[i, genres.index(g)] = 1
        y = re.search(r"\((\d{4})\)\s*$", m["title"])
        year[i] = int(y[1]) if y else 0
    decades = ["unknown"] + [str(d) for d in range(int(year[year > 0].min()) // 10 * 10, int(year.max()) + 1, 10)]
    decade = np.array([decades.index(str(int(y) // 10 * 10)) if y else 0 for y in year])
    year[year == 0] = np.median(year[year > 0])
    who = np.array([int(r["userId"]) - 1 for r in ratings])
    film = np.array([at[r["movieId"]] for r in ratings])
    stars = np.array([float(r["rating"]) for r in ratings], np.float32)
    when = np.array([int(r["timestamp"]) for r in ratings])
    like = (stars >= 4).astype(np.float32)
    people = who.max() + 1
    # The newest tenth of every person's ratings is kept back for the test, the tenth before it chooses when to stop.
    part = np.zeros(len(who), int)
    for p in range(people):
        mine = np.where(who == p)[0]
        mine = mine[np.argsort(when[mine], kind="stable")]
        n = max(1, round(len(mine) * 0.1))
        part[mine[-n:]], part[mine[-2 * n : -n]] = 2, 1
    tr = part == 0
    mean = stars[tr].mean()
    total = lambda key, n: (np.bincount(key[tr], stars[tr], n), np.bincount(key[tr], minlength=n))
    (fs, fn), (ps, pn) = total(film, len(movies)), total(who, people)

    def dense(w, f, own=None):
        """The five numbers. In training a rating never counts itself (`own`)."""
        s, one = (0, 0) if own is None else (own, 1)
        return np.stack([(fs[f] - s + PULL * mean) / (fn[f] - one + PULL), np.log1p(fn[f] - one), (ps[w] - s + PULL * mean) / (pn[w] - one + PULL), np.log1p(pn[w] - one), year[f]], 1)

    raw = dense(who, film)
    raw[tr] = dense(who[tr], film[tr], stars[tr])
    mid, spread = raw[tr].mean(0), raw[tr].std(0)
    ready = lambda w, f, d: [torch.tensor(w), torch.tensor(f), torch.tensor(bag[f]), torch.tensor(decade[f]), torch.tensor((d - mid) / spread, dtype=torch.float32)]
    sets = [ready(who[part == k], film[part == k], raw[part == k]) for k in range(3)]
    ys = [torch.tensor(like[part == k]) for k in range(3)]
    print("ratings", [len(y) for y in ys], "liked", [round(float(y.mean()), 3) for y in ys], "films", len(movies), "seen in training", int((fn > 0).sum()), "genres", len(genres), decades)
    judge = lambda s, y: dict(loss=float(F.binary_cross_entropy_with_logits(s, y)), auc=auc(s.numpy(), y.numpy()), right=float(((s > 0) == (y > 0.5)).float().mean()))

    def train(products):
        torch.manual_seed(0)
        net = DLRM(people, len(movies), len(genres), len(decades), products)
        tables = [p for n, p in net.named_parameters() if n.split(".")[0] in ("person", "film", "genre", "decade")]
        rest = [p for n, p in net.named_parameters() if n.split(".")[0] not in ("person", "film", "genre", "decade")]
        opt = torch.optim.Adam([dict(params=tables, weight_decay=1e-4), dict(params=rest, weight_decay=1e-5)], lr=1e-3)
        best, keep, start, curve = 9, None, time.time(), []
        for epoch in range(40):
            net.train()
            order, seen = torch.randperm(len(ys[0])), 0
            for i in range(0, len(order), 512):
                b = order[i : i + 512]
                loss = F.binary_cross_entropy_with_logits(net(*[x[b] for x in sets[0]], drop=0.2), ys[0][b])
                opt.zero_grad(), loss.backward(), opt.step()
                seen += loss.item() * len(b)
            net.eval()
            with torch.no_grad():
                v = judge(net(*sets[1]), ys[1])["loss"]
            curve.append([seen / len(order), v])
            if v < best:
                best, keep, stop = v, {k: t.clone() for k, t in net.state_dict().items()}, epoch + 1
            if epoch + 1 - stop >= 6:
                break
        net.load_state_dict(keep)
        print("products" if products else "no products", "epochs", stop, [[round(a, 3) for a in c] for c in curve], round(time.time() - start, 1), "s")
        return net.eval(), dict(epochs=stop, seconds=round(time.time() - start, 1), curve=curve, params=sum(p.numel() for p in net.parameters()))

    net, info = train(True)
    plain, info2 = train(False)
    with torch.no_grad():
        results = [dict(name="DLRM", **judge(net(*sets[2]), ys[2])), dict(name="same tables, no products", **judge(plain(*sets[2]), ys[2]))]
        rate = float(ys[0].mean())
        results.append(dict(name="same chance for all", **judge(torch.full_like(ys[2], np.log(rate / (1 - rate))), ys[2])))
        # A simple rule: logistic regression on the two means.
        line = nn.Linear(2, 1)
    opt = torch.optim.LBFGS(line.parameters(), max_iter=100)
    pick = lambda k: sets[k][4][:, [0, 2]]

    def step():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(line(pick(0))[:, 0], ys[0])
        loss.backward()
        return loss

    opt.step(step)
    with torch.no_grad():
        results.insert(2, dict(name="only the two means", **judge(line(pick(2))[:, 0], ys[2])))
        for r in results:
            print({k: v if isinstance(v, str) else round(v, 4) for k, v in r.items()})
        off = [judge(net(*sets[2], off=o), ys[2]) for o in [*range(5), *PAIRS]]
        for o, r in zip([*INPUTS, *[f"{INPUTS[i]}×{INPUTS[j]}" for i, j in PAIRS]], off):
            print("off", o, {k: round(v, 4) for k, v in r.items()})
        # Films and people for the page
        films = np.sort(np.argsort(-fn, kind="stable")[:FILMS])
        have = np.isin(film, films)
        count = np.bincount(who[have & (part == 2)], minlength=people)
        share = ps / np.maximum(pn, 1)
        able = np.where((count >= 4) & (pn >= 60))[0]
        able = able[np.argsort(share[able])]
        chosen = able[np.linspace(0, len(able) - 1, PEOPLE).astype(int)]
        np.random.default_rng(1).shuffle(chosen)
        given = np.zeros((PEOPLE, FILMS), np.float32)
        kept = np.zeros((PEOPLE, FILMS), np.float32)
        for i, p in enumerate(chosen):
            for r in np.where(have & (who == p))[0]:
                j = int(np.searchsorted(films, film[r]))
                given[i, j], kept[i, j] = stars[r], part[r]
        w, f = np.repeat(chosen, FILMS), np.tile(films, PEOPLE)
        nums = dense(w, f)
        a = ready(w, f, nums)
        v = net.vectors(*a)
        logit, x, h1, h2 = net.top(v)
        p = torch.sigmoid(logit)
        for i in range(PEOPLE):
            q = np32(p).reshape(PEOPLE, FILMS)[i]
            best = np.argsort(-q)[:4]
            print("person", i + 1, "mean", round(float(share[chosen[i]]), 2), "ratings", int(pn[chosen[i]]), "test films", [(movies[films[j]]["title"], given[i, j], round(float(q[j]), 2)) for j in np.where(kept[i] == 2)[0][:5]], "| best", [movies[films[j]]["title"] for j in best])
    write_pack("dlrm", "model", dict(
        person=np32(net.person.weight[chosen]), film=np32(net.film.weight[films]), genre=np32(net.genre.weight), decade=np32(net.decade.weight),
        b1w=np32(net.b1.weight), b1b=np32(net.b1.bias), b2w=np32(net.b2.weight), b2b=np32(net.b2.bias), t1w=np32(net.t1.weight), t1b=np32(net.t1.bias), t2w=np32(net.t2.weight), t2b=np32(net.t2.bias), t3w=np32(net.t3.weight), t3b=np32(net.t3.bias),
        numbers=nums.astype(np.float32), mid=mid.astype(np.float32), spread=spread.astype(np.float32), given=given, kept=kept), dict(
        films=[dict(title=movies[j]["title"], genres=[genres.index(g) for g in movies[j]["genres"].split("|")], decade=int(decade[j]), ratings=int(fn[j])) for j in films], genres=genres, decades=decades, inputs=INPUTS, dense=DENSE, pairs=PAIRS,
        dim=DIM, wide=WIDE, mid=MID, sizes=[int(people), len(movies), len(genres), len(decades)], people=[dict(mean=float(share[c]), ratings=int(pn[c])) for c in chosen],
        counts=[len(y) for y in ys], liked=[float(y.mean()) for y in ys], results=results, off=off, info=info, info2=info2, pull=PULL, torch=torch.__version__))
    write_pack("dlrm", "check", dict(vectors=np32(v), top=np32(x), h1=np32(h1), h2=np32(h2), p=np32(p)), {})


if __name__ == "__main__":
    main()
