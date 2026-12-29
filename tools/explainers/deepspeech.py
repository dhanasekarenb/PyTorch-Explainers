"""DeepSpeech: trains torchaudio's own class on spoken digits, then saves what happens inside.

    python tools/explainers/deepspeech.py train   # some minutes on a small GPU, writes ~/.cache/explainer-digits/
    python tools/explainers/deepspeech.py         # writes public/explainers-data/deepspeech/
"""
import resource, sys
from pathlib import Path

import numpy as np
import torch
from torchaudio.models import DeepSpeech

sys.path.insert(0, str(Path(__file__).parent))
from wav2letter import CHARS, HOP8, MELS, best_text, digits, fit, level, load, mels, shown

SIDE = 4       # frames before and after that the first layer sees
HIDDEN = 256   # the class has 2,048 by default


def around(f):
    """[batch, frames, 40] to [batch, frames, 9 x 40]: every frame with its neighbours, silence outside."""
    pad = torch.nn.functional.pad(f, (0, 0, SIDE, SIDE), value=float((np.log(1e-2) - 0.5) / 2.5))
    return pad.unfold(1, 2 * SIDE + 1, 1).transpose(2, 3).flatten(2)


def run(model, x, n):
    return model(around(mels(x))[:, None])


def build(dropout=0.0):
    return DeepSpeech(n_feature=MELS * (2 * SIDE + 1), n_hidden=HIDDEN, n_class=len(CHARS), dropout=dropout)


def inside(m, x, way='both'):
    """Every layer for one sound, step by step. `way`: both, forward, backward, or none (nothing is remembered)."""
    out = {'mel': mels(torch.from_numpy(x)[None])[0]}
    h = around(out['mel'][None])[0]
    clip = lambda v: v.clamp(0, 20)
    for i, layer in enumerate((m.fc1, m.fc2, m.fc3), 1):
        h = out[f'fc{i}'] = clip(layer.fc(h))
    r = m.bi_rnn
    T = len(h)
    for name, end, order in (('forward', '', range(T)), ('backward', '_reverse', range(T - 1, -1, -1))):
        w, u = getattr(r, 'weight_ih_l0' + end), getattr(r, 'weight_hh_l0' + end)
        b = getattr(r, 'bias_ih_l0' + end) + getattr(r, 'bias_hh_l0' + end)
        state, rows = torch.zeros(HIDDEN), torch.zeros(T, HIDDEN)
        for t in order:
            state = (w @ h[t] + (0 if way == 'none' else u @ state) + b).relu()
            rows[t] = state
        out[name] = rows if way in ('both', 'none', name) else torch.zeros_like(rows)
    out['sum'] = out['forward'] + out['backward']
    out['fc4'] = clip(m.fc4.fc(out['sum']))
    out['scores'] = m.out(out['fc4'])
    return out


@torch.no_grad()
def export():
    from common import quantize, write_pack
    from rnnt import livelies
    from wav2vec2 import q16
    m, report = load('deepspeech', build())
    say = lambda x: run(m, torch.from_numpy(x)[None], None)[0]
    strings = shown(lambda x: say(x).argmax(-1).tolist(), digits(8000), 8000, 'deepspeech')
    alls = [inside(m, level(x)) for _, x in strings]
    # Ten numbers that are busy in both directions.
    f, b = (torch.cat([a[n] for a in alls]).std(0) for n in ('forward', 'backward'))
    keep = sorted(torch.minimum(f / f.mean(), b / b.mean()).topk(10).indices.tolist())
    keeps = {n: livelies(torch.cat([a[n] for a in alls]), 10) for n in ('fc1', 'fc2', 'fc3', 'fc4')}
    clips = []
    for (meta, x), a in zip(strings, alls):
        s = level(x)
        real = say(s)
        assert torch.allclose(real, a['scores'].log_softmax(-1), atol=2e-3), (real - a['scores'].log_softmax(-1)).abs().max()
        T, ways, extra = len(real), {}, {}
        for way in ('forward', 'backward', 'none'):
            sc = inside(m, s, way)['scores']
            ways[way] = best_text(sc.argmax(-1).tolist())
            extra['scores.' + way] = sc.numpy()
        print(ways)
        write_pack('deepspeech', meta['id'], {
            'mel': q16(a['mel']), **{n: q16(a[n]) for n in ('fc1', 'fc2')}, **{n: a[n].numpy() for n in ('fc3', 'forward', 'backward', 'fc4')},
            'scores': a['scores'].numpy(), 'ref.logp': real.numpy(), **extra}, {})
        clips.append({**meta, 'steps': T, 'ways': ways})
    r = m.bi_rnn
    arrays = {}
    for n in ('fc1', 'fc2', 'fc3', 'fc4'):
        w = getattr(m, n).fc.weight
        arrays[n + '.w'], arrays[n + '.b'] = w.numpy() if n == 'fc4' else q16(w), getattr(m, n).fc.bias.numpy()
    for n, end in (('forward', ''), ('backward', '_reverse')):
        arrays[n + '.w'], arrays[n + '.u'] = q16(getattr(r, 'weight_ih_l0' + end)), q16(getattr(r, 'weight_hh_l0' + end))
        arrays[n + '.b'] = (getattr(r, 'bias_ih_l0' + end) + getattr(r, 'bias_hh_l0' + end)).numpy()
    arrays['out.w'], arrays['out.b'] = m.out.weight.numpy(), m.out.bias.numpy()
    parts = {n: sum(p.numel() for p in getattr(m, n).parameters()) for n in ('fc1', 'fc2', 'fc3', 'bi_rnn', 'fc4', 'out')}
    write_pack('deepspeech', 'model', arrays, {
        'rate': 8000, 'hop': HOP8, 'chars': CHARS, 'side': SIDE, 'mels': MELS, 'hidden': HIDDEN, 'keep': {**keeps, 'rnn': keep}, 'clips': clips,
        'silence': float((np.log(1e-2) - 0.5) / 2.5), 'parts': parts, 'params': sum(parts.values()), 'report': report, 'torch': torch.__version__.split('+')[0]})
    print('peak MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)


if __name__ == '__main__':
    if sys.argv[1:2] == ['train']:
        torch.manual_seed(0)
        # In half precision the gradients of the ReLU memory overflow after some hundred steps, so this one trains in full.
        fit('deepspeech', build(0.1), run, lambda n: n // HOP8 + 1, 8000, int(sys.argv[2]) if len(sys.argv) > 2 else 5000, batch=32, lr=5e-4, half=False)
    else:
        export()
