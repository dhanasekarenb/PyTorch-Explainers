"""Conformer: trains torchaudio's own class on spoken digits, then saves what happens inside.

    python tools/explainers/conformer.py train   # some minutes on a small GPU, writes ~/.cache/explainer-digits/
    python tools/explainers/conformer.py         # writes public/explainers-data/conformer/
"""
import resource, sys
from pathlib import Path

import numpy as np
import torch
from torchaudio.models import Conformer

sys.path.insert(0, str(Path(__file__).parent))
from wav2letter import CHARS, HOP8, MELS, best_text, digits, fit, heldout, level, load, mels, shown, split

DIM, HEADS, FFN, LAYERS, KERNEL = 96, 4, 256, 4, 15


class Net(torch.nn.Module):
    """torchaudio's class has neither an input nor an output layer, so there is one plain layer on each side."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.start = torch.nn.Linear(MELS, DIM)
        self.body = Conformer(input_dim=DIM, num_heads=HEADS, ffn_dim=FFN, num_layers=LAYERS, depthwise_conv_kernel_size=KERNEL, dropout=dropout)
        self.end = torch.nn.Linear(DIM, len(CHARS))

    def forward(self, f, n):
        return self.end(self.body(self.start(f), n)[0]).log_softmax(-1)


def run(model, x, n):
    f = mels(x)
    return model(f[:, :int(n.max())], n)


NEAR = (KERNEL - 1) // 2


def inside(net, x, way='all'):
    """Every part of every block for one sound. `way`: all, or with one part changed in all blocks."""
    f = mels(torch.from_numpy(x)[None])[0]
    h = net.start(f)
    T, d = len(h), DIM // HEADS
    out = {'mel': f, 'start': h, 'blocks': []}
    far = (torch.arange(T)[:, None] - torch.arange(T)[None]).abs() > NEAR
    for l in net.body.conformer_layers:
        b = {'in': h}
        ff1 = 0.5 * l.ffn1(h)
        h = h + ff1 * (way != 'nomlp')
        a = l.self_attn
        n = l.self_attn_layer_norm(h)
        q, k, v = (n @ a.in_proj_weight.T + a.in_proj_bias).chunk(3, -1)
        cut = lambda z: z.view(T, HEADS, d).transpose(0, 1)
        score = cut(q) @ cut(k).transpose(1, 2) / d ** 0.5
        if way == 'near':
            score = score.masked_fill(far, -torch.inf)
        share = score.softmax(-1)
        att = a.out_proj((share @ cut(v)).transpose(0, 1).reshape(T, DIM))
        h = h + att * (way != 'noatt')
        c = l.conv_module
        z = c.sequential[0](c.layer_norm(h).T[None])
        value, gate = z[0].chunk(2)
        g = value * gate.sigmoid()
        deep = c.sequential[2](g[None])[0]
        even = c.sequential[3](deep[None])[0]
        conv = c.sequential[5](torch.nn.functional.silu(even)[None])[0].T
        h = h + conv * (way != 'noconv')
        ff2 = 0.5 * l.ffn2(h)
        h = h + ff2 * (way != 'nomlp')
        b.update(ff1=ff1, att=att, conv=conv, ff2=ff2, q=q, k=k, share=share, value=value, gate=gate, deep=deep, even=even,
                 mean=h.mean(-1), std=(h.var(-1, unbiased=False) + l.final_layer_norm.eps).sqrt())
        h = b['out'] = l.final_layer_norm(h)
        out['blocks'].append(b)
    out['scores'] = net.end(h)
    return out


WAYS = ('noatt', 'near', 'noconv', 'nomlp')


@torch.no_grad()
def export():
    from common import quantize, write_pack
    from rnnt import livelies
    from wav2vec2 import q16
    net, report = load('conformer', Net())
    say = lambda x: run(net, torch.from_numpy(x)[None], torch.tensor([len(x) // HOP8 + 1]))[0]
    strings = shown(lambda x: say(x).argmax(-1).tolist(), digits(8000), 8000, 'conformer')
    alls = [inside(net, level(x)) for _, x in strings]
    dims = livelies(torch.cat([b['out'] for a in alls for b in a['blocks']]))
    chans = [livelies(torch.cat([a['blocks'][i]['deep'].T for a in alls])) for i in range(LAYERS)]
    clips = []
    for (meta, x), a in zip(strings, alls):
        s = level(x)
        real = say(s)
        gap = (real - a['scores'].log_softmax(-1)).abs().max()
        assert gap < 2e-3, gap
        T, ways, extra = len(real), {}, {}
        for way in WAYS:
            sc = inside(net, s, way)['scores']
            ways[way] = best_text(sc.argmax(-1).tolist())
            extra['scores.' + way] = sc.numpy()
        print(ways)
        B = a['blocks']
        print('share within 7 steps, block and head:', [[round(float((b['share'][h] * ((torch.arange(T)[:, None] - torch.arange(T)[None]).abs() <= NEAR)).sum(-1).mean()), 2) for h in range(HEADS)] for b in B])
        ten = lambda n: q16(torch.stack([b[n][:, dims].T for b in B]))
        chan = lambda n: q16(torch.stack([b[n][c] for b, c in zip(B, chans)]))
        write_pack('conformer', meta['id'], {
            'mel': q16(a['mel']), 'start': q16(a['start'][:, dims].T), **{n: ten(n) for n in ('ff1', 'att', 'conv', 'ff2', 'out')},
            'stats': torch.stack([torch.stack([b['mean'], b['std']]) for b in B]).numpy(),
            'q': q16(torch.stack([b['q'] for b in B])), 'k': q16(torch.stack([b['k'] for b in B])),
            **{n: chan(n) for n in ('value', 'gate', 'deep', 'even')},
            'fc4': B[-1]['out'].numpy(), 'scores': a['scores'].numpy(), 'ref.logp': real.numpy(),
            'ref.share': quantize(torch.stack([b['share'][:, ::25] for b in B]).numpy(), bits=16), **extra}, {})
        clips.append({**meta, 'steps': T, 'ways': ways})
    # The same change on many strings it never learned from: known voices and the new voice.
    d = digits(8000)
    _, takes, speaker = split(d)
    tests = {way: [heldout(lambda x: inside(net, x, way)['scores'].argmax(-1).tolist(), d, keys, 8000)['wer'] for keys in (takes, speaker)] for way in ('all', *WAYS)}
    print('wrong words', tests)
    ls = net.body.conformer_layers
    norm = [l.conv_module.sequential[3] for l in ls]
    pick = lambda f: torch.stack([f(i)[c] for i, c in enumerate(chans)]).numpy()
    count = lambda ms: sum(p.numel() for q in ms for p in q.parameters())
    parts = {'start': count([net.start]), 'ff': count([m for l in ls for m in (l.ffn1, l.ffn2)]), 'att': count([m for l in ls for m in (l.self_attn, l.self_attn_layer_norm)]),
             'conv': count([l.conv_module for l in ls]), 'norm': count([l.final_layer_norm for l in ls]), 'end': count([net.end])}
    assert sum(parts.values()) == sum(p.numel() for p in net.parameters())
    write_pack('conformer', 'model', {
        'g': torch.stack([l.final_layer_norm.weight[dims] for l in ls]).numpy(), 'b': torch.stack([l.final_layer_norm.bias[dims] for l in ls]).numpy(),
        'deep.w': pick(lambda i: ls[i].conv_module.sequential[2].weight[:, 0]), 'deep.b': pick(lambda i: ls[i].conv_module.sequential[2].bias),
        'bn.mean': pick(lambda i: norm[i].running_mean), 'bn.std': pick(lambda i: (norm[i].running_var + norm[i].eps).sqrt()),
        'bn.g': pick(lambda i: norm[i].weight), 'bn.b': pick(lambda i: norm[i].bias),
        'out.w': net.end.weight.numpy(), 'out.b': net.end.bias.numpy()}, {
        'rate': 8000, 'hop': HOP8, 'chars': CHARS, 'mels': MELS, 'hidden': DIM, 'heads': HEADS, 'ffn': FFN, 'layers': LAYERS, 'kernel': KERNEL,
        'dims': dims, 'chans': chans, 'clips': clips, 'parts': parts, 'tests': tests, 'tested': 300, 'params': sum(parts.values()), 'report': report, 'torch': torch.__version__.split('+')[0]})
    print('peak MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)


if __name__ == '__main__':
    if sys.argv[1:2] == ['train']:
        torch.manual_seed(0)
        fit('conformer', Net(0.1), run, lambda n: n // HOP8 + 1, 8000, int(sys.argv[2]) if len(sys.argv) > 2 else 5000, batch=32, lr=1e-3)
    else:
        export()
