// The sums on the page against PyTorch. Run: node src/explainers/models/hubert/check.mjs
import { checkFront } from '../wav2vec2/check.mjs';
import { checker } from '../wav2vec2/checking.mjs';
import { distances, groupSound, keptIn, keptOverall, likeness, runsOf } from './data.ts';

const c = checker('hubert');
const model = c.load('model');
const alike = c.load('alike');
const m = model.meta;
const N = m.group.length;
for (const { id } of m.clips) checkFront(c, model, c.load(id), c.sound(id), id);
const pairs = Array.from({ length: 400 }, (_, i) => [(i * 37) % N, (i * 101 + 13) % N]);
c.same('likeness of 400 pairs', pairs.map(([a, b]) => likeness(model, a, b).sum), pairs.map(([a, b]) => alike.get(`alike${m.layer}`).data[a * N + b]), 5e-3);
c.ok('nearest centre gives the saved group for every moment', m.group.every((g, t) => { const d = distances(model, t); return d.indexOf(Math.min(...d)) === g; }));
const last = model.get('km.group');
c.ok('the last round is the result', m.group.every((g, i) => last.data[(last.shape[0] - 1) * N + i] === g));
c.ok('stretches cover the recording', runsOf(m.group, 0, N / 2).reduce((s, r) => s + r.to - r.from, 0) === N / 2);
c.ok('group sound has all its moments', groupSound(m, m.clips.map((k) => c.sound(k.id)), 0).length === m.group.filter((g) => g === 0).length * m.hop);
const k = keptOverall(m);
c.ok('silence runs', m.clips.every(({ id }) => m.hide.runs[id].every((r, i) => r.group.length === N / 2 && keptIn(m, id, i).kept <= 10)), `${k.kept.toFixed(2)} kept, ${k.blind.toFixed(2)} blind`);
c.done();
