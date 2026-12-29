"""Wav2Letter: trains torchaudio's own class on spoken digits, then saves what happens inside.

Also holds the digit recordings and the training loop used by deepspeech.py and conformer.py.

    python tools/explainers/wav2letter.py train   # some minutes on a small GPU, writes ~/.cache/explainer-digits/
    python tools/explainers/wav2letter.py         # writes public/explainers-data/wav2letter/
"""
import io, json, math, resource, sys, time, wave, zipfile
from pathlib import Path

import numpy as np
import torch
from torchaudio.models import Wav2Letter

sys.path.insert(0, str(Path(__file__).parent))
from tacotron2 import SOUNDS

WORDS = 'zero one two three four five six seven eight nine'.split()
# Place 0 is the CTC blank, place 1 the space, then the letters that digit names use.
CHARS = ['-', ' ', *sorted(set(''.join(WORDS)))]
HELD_SPEAKER = 'theo'   # never heard in training
HELD_TAKES = range(5)   # takes 0 to 4 of the five other speakers: never heard in training
ROOM = Path.home() / '.cache/explainer-digits'


def digits(rate=16000):
    """{(digit, speaker, take): sound}. The recordings are 8 kHz; every one is made equally loud."""
    out = {}
    with zipfile.ZipFile(SOUNDS / 'digits.zip') as z:
        for name in z.namelist():
            if '/recordings/' not in name or not name.endswith('.wav'):
                continue
            digit, speaker, take = Path(name).stem.split('_')
            with wave.open(io.BytesIO(z.read(name))) as w:
                assert w.getframerate() == 8000 and w.getnchannels() == 1 and w.getsampwidth() == 2
                x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768
            if rate != 8000:
                import torchaudio
                x = torchaudio.functional.resample(torch.from_numpy(x.copy()), 8000, rate).numpy()
            out[int(digit), speaker, int(take)] = x / (np.sqrt((x ** 2).mean()) + 1e-6) * 0.1
    return out


def split(d):
    train = [k for k in d if k[1] != HELD_SPEAKER and k[2] not in HELD_TAKES]
    takes = [k for k in d if k[1] != HELD_SPEAKER and k[2] in HELD_TAKES]
    speaker = [k for k in d if k[1] == HELD_SPEAKER]
    return train, takes, speaker


def join(parts, rng, rate, gap=(0.04, 0.25), hiss=0.002):
    """Recordings one after the other, with short pauses of very soft noise. Returns sound and where each one starts and ends."""
    bits, spans, n = [], [], 0
    def pause():
        nonlocal n
        k = int(rng.uniform(*gap) * rate)
        bits.append(np.zeros(k, np.float32)); n += k
    pause()
    for x in parts:
        bits.append(x); spans.append((n, n + len(x))); n += len(x)
        pause()
    y = np.concatenate(bits)
    return y + rng.normal(0, hiss, len(y)).astype(np.float32), spans


def level(x):
    """What every model gets: average 0, spread 1."""
    return (x - x.mean()) / (x.std() + 1e-6)


def sample(d, keys, rng, rate):
    """A training string: one to five digits of one speaker, each a little faster or slower, with some noise."""
    who = keys[rng.integers(len(keys))][1]
    own = [k for k in keys if k[1] == who]
    picked = [own[i] for i in rng.integers(len(own), size=rng.integers(1, 6))]
    speed = rng.uniform(0.82, 1.22)
    parts = []
    for k in picked:
        x = d[k]
        s = speed * rng.uniform(0.95, 1.05)
        parts.append(np.interp(np.arange(0, len(x) - 1, s), np.arange(len(x)), x).astype(np.float32) * rng.uniform(0.6, 1.5))
    x, _ = join(parts, rng, rate, hiss=float(np.exp(rng.uniform(np.log(5e-4), np.log(0.03)))))
    return level(x), ' '.join(WORDS[k[0]] for k in picked)


def best_text(best):
    out, last = '', 0
    for c in best:
        if c != last and c:
            out += CHARS[c]
        last = c
    return ' '.join(out.split())


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def heldout(hear, d, keys, rate, count=300, length=3, seed=1):
    """Share of wrong words (word error rate) and of fully right strings on strings of `length` digits."""
    rng = np.random.default_rng(seed)
    wrong = right = total = 0
    for _ in range(count):
        who = keys[rng.integers(len(keys))][1]
        own = [k for k in keys if k[1] == who]
        picked = [own[i] for i in rng.integers(len(own), size=length)]
        x, _ = join([d[k] for k in picked], rng, rate)
        said, got = [WORDS[k[0]] for k in picked], best_text(hear(level(x))).split()
        e = edits(said, got)
        wrong += e; total += length; right += e == 0
    return {'wer': wrong / total, 'strings': right / count, 'count': count, 'length': length}


def fit(name, model, run, lengths, rate, steps, batch=24, lr=5e-4, seed=0, half=True):
    """Trains with CTC. `run(model, x)` gives log chances [batch, time, characters], `lengths(n)` the steps for n samples."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = digits(rate)
    train, takes, speaker = split(d)
    print(f'{name}: {sum(p.numel() for p in model.parameters()):,} weights, {len(train)} / {len(takes)} / {len(speaker)} recordings', flush=True)
    model.cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    start, curve, recent = time.time(), [], []
    for step in range(1, steps + 1):
        items = [sample(d, train, rng, rate) for _ in range(batch)]
        size = max(len(x) for x, _ in items)
        x = torch.zeros(batch, size)
        for i, (s, _) in enumerate(items):
            x[i, :len(s)] = torch.from_numpy(s)
        n = torch.tensor([lengths(len(s)) for s, _ in items])
        said = [[CHARS.index(c) for c in t] for _, t in items]
        with torch.autocast('cuda', torch.bfloat16, enabled=half):
            logp = run(model, x.cuda(), n.cuda())
        loss = torch.nn.functional.ctc_loss(logp.float().transpose(0, 1), torch.tensor(sum(said, [])), n, torch.tensor([len(s) for s in said]), blank=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); plan.step()
        recent.append(loss.item())
        if step % (steps // 20) == 0:
            curve.append([step, round(float(np.mean(recent)), 4)]); recent = []
            print(*curve[-1], f'{time.time() - start:.0f} s', f'{torch.cuda.max_memory_allocated() / 1e6:.0f} MB', flush=True)
        assert math.isfinite(loss.item())
    seconds = time.time() - start
    model.eval()
    def hear(s):
        with torch.no_grad():
            return run(model, torch.from_numpy(s)[None].cuda(), torch.tensor([lengths(len(s))]).cuda())[0].argmax(-1).tolist()
    report = {'steps': steps, 'batch': batch, 'seconds': round(seconds), 'curve': curve, 'train': len(train),
              'takes': heldout(hear, d, takes, rate), 'speaker': heldout(hear, d, speaker, rate),
              'held': {'speaker': HELD_SPEAKER, 'takes': len(takes), 'speakerTakes': len(speaker)}, 'gpu': torch.cuda.get_device_name()}
    print(json.dumps(report), flush=True)
    ROOM.mkdir(exist_ok=True)
    torch.save({'state': {k: v.cpu() for k, v in model.state_dict().items()}, 'report': report}, ROOM / f'{name}.pt')
    print('peak MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)


MELS, HOP8 = 40, 160   # for the models that start from pitches: 40 bands, a frame every 20 ms, at 8 kHz
_mel = {}


def mels(x):
    """[batch, samples at 8 kHz] to [batch, frames, 40]: loudness in 40 pitch bands, as a logarithm, on one fixed scale."""
    import torchaudio
    if x.device not in _mel:
        _mel[x.device] = torchaudio.transforms.MelSpectrogram(8000, n_fft=320, hop_length=HOP8, n_mels=MELS, power=2.0).to(x.device)
    with torch.autocast(x.device.type, enabled=False):
        return ((_mel[x.device](x.float()) + 1e-2).log().transpose(1, 2) - 0.5) / 2.5


def steps_of(n):
    n = (n + 90 - 250) // 160 + 1
    return (n + 46 - 48) // 2 + 1 + 1   # the wide layer adds one step


def build():
    return Wav2Letter(num_classes=len(CHARS), input_type='waveform', num_features=1)


def train(steps):
    torch.manual_seed(0)
    model = build()
    # The class has a ReLU after its last layer. A letter whose score is below 0 gets no
    # correction at all, so every letter starts a little above 0.
    torch.nn.init.constant_(model.acoustic_model[1][-2].bias, 1.0)
    fit('wav2letter', model, lambda m, x, n: m(x[:, None]).transpose(1, 2), steps_of, 16000, steps)


def load(name, model):
    kept = torch.load(ROOM / f'{name}.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(kept['state'])
    return model.eval(), kept['report']


def shown(hear, d, rate, folder, count=5):
    """The three strings every digit page plays: a known voice, a new voice, and one the model gets wrong.
    They are the first ones that fit, in the order of a fixed random draw. Writes the sounds."""
    from tacotron2 import write_wav
    _, takes, speaker = split(d)
    rng = np.random.default_rng(7)
    def draw(keys):
        who = keys[rng.integers(len(keys))][1]
        own = [k for k in keys if k[1] == who]
        while True:
            picked = [own[i] for i in rng.integers(len(own), size=count)]
            if len({k[0] for k in picked}) == count:
                break
        x, spans = join([d[k] for k in picked], rng, rate)
        return picked, (np.round(np.clip(x, -1, 0.9999) * 32768) / 32768).astype(np.float32), spans
    out = []
    for name, keys, right in (('known', takes, True), ('new', speaker, True), ('wrong', speaker, False)):
        for tries in range(1, 400):
            picked, x, spans = draw(keys)
            said, got = ' '.join(WORDS[k[0]] for k in picked), best_text(hear(level(x)))
            if (said == got) == right:
                break
        else:
            raise SystemExit(f'no string for {name}')
        x = write_wav(f'{folder}/{name}.wav', rate, x)[0]
        out.append(({'id': name, 'speaker': picked[0][1], 'takes': [f'{k[0]}_{k[1]}_{k[2]}' for k in picked], 'said': said, 'text': got, 'tries': tries,
                     'spans': [[round(a / rate, 4), round(b / rate, 4)] for a, b in spans], 'seconds': len(x) / rate, 'mean': float(x.mean()), 'std': float(x.std() + 1e-6)}, x))
        print(out[-1][0])
    return out


RADII = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8]


def export():
    from common import quantize, write_pack
    from rnnt import livelies
    from wav2vec2 import q16
    model, report = load('wav2letter', build())
    convs = [c for c in model.modules() if isinstance(c, torch.nn.Conv1d)]
    assert len(convs) == 12
    d = digits(16000)
    def run(x):
        """Every layer before its ReLU."""
        out, h = [], torch.from_numpy(x)[None, None]
        for c in convs:
            out.append(c(h)[0]); h = out[-1].relu()[None]
        return out
    with torch.no_grad():
        hear = lambda s: model(torch.from_numpy(s)[None, None])[0].argmax(0).tolist()
        strings = shown(hear, d, 16000, 'wav2letter')
        raws = [run(level(x)) for _, x in strings]
        # Ten channels a layer that change a lot in all three strings; the last layer is drawn whole.
        keep = [livelies(torch.cat([r[i].relu() for r in raws], 1).T, 10) for i in range(11)]
        clips = []
        for (meta, x), raw in zip(strings, raws):
            s = level(x)
            logp = model(torch.from_numpy(s)[None, None])[0]
            assert torch.allclose(logp, raw[-1].relu().log_softmax(0), atol=1e-4)
            T = logp.shape[1]
            assert T == steps_of(len(s))
            # Every step hears only a part of the sound around it; the rest is silent.
            near = []
            fast = model.cuda() if torch.cuda.is_available() else model
            for r in RADII:
                rows = []
                for a in range(0, T, 24):
                    b = torch.zeros(min(24, T - a), 1, len(s))
                    for j in range(len(b)):
                        mid = 320 * (a + j) + 80
                        lo, hi = max(0, int(mid - r * 16000)), min(len(s), int(mid + r * 16000))
                        b[j, 0, lo:hi] = torch.from_numpy(s[lo:hi])
                    y = fast(b.to(next(fast.parameters()).device)).cpu()
                    rows += [y[j, :, a + j].argmax().item() for j in range(len(b))]
                near.append(rows)
                print(r, best_text(rows), flush=True)
            model.cpu()
            clips.append({**meta, 'lengths': [r.shape[1] for r in raw], 'near': [best_text(n) for n in near]})
            # What the ten drawn channels alone add to the middle value of a layer, to check the page's sums.
            mids = []
            for i in range(1, 11):
                w = convs[i].weight[keep[i]][:, keep[i - 1]]
                y = torch.nn.functional.conv1d(raw[i - 1][keep[i - 1]].relu()[None], w, stride=convs[i].stride, padding=convs[i].padding)[0]
                mids.append(y[:, y.shape[1] // 2])
            write_pack('wav2letter', meta['id'], {
                'ref.drawn': torch.stack(mids).numpy(),
                **{f'raw{i}': q16(raw[i][keep[i]]) for i in range(11)},
                'last': raw[-1].T.numpy(), 'near': np.array(near, np.uint8), 'ref.logp': logp.T.numpy()}, {})
        arrays = {'w0': convs[0].weight[keep[0], 0].numpy()}
        for i in range(1, 11):
            arrays[f'w{i}'] = q16(convs[i].weight[keep[i]][:, keep[i - 1]])
        write_pack('wav2letter', 'model', arrays, {
            'rate': 16000, 'chars': CHARS, 'keep': keep, 'clips': clips, 'radii': RADII,
            'kernels': [c.kernel_size[0] for c in convs], 'strides': [c.stride[0] for c in convs], 'pads': [c.padding[0] for c in convs], 'widths': [c.out_channels for c in convs],
            'bias0': [convs[0].bias[k].item() for k in keep[0]],
            'layerParams': [sum(p.numel() for p in c.parameters()) for c in convs],
            'params': sum(p.numel() for p in model.parameters()), 'report': report, 'torch': torch.__version__.split('+')[0]})
    print('peak MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)


if __name__ == '__main__':
    if sys.argv[1:2] == ['train']:
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 5000)
    else:
        export()
