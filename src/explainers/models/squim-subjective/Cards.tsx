import type { ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { num, pct } from '../../ui';
import { PlayButton } from '../tacotron2/sound';
import { Chart, Pick, Sum, type Line } from '../tacotron2/sound/kit';
import type { ModelMeta } from './data';
import { REFS, TESTS, type Shown } from './Page';

export type Part = 'sound' | 'filter' | 'listen' | 'project' | 'weigh' | 'five' | 'compare';
export interface Spot {
  /** 0: the sound to judge. 1: the reference. */
  side: 0 | 1;
  layer: number;
}
const W = 400;
export const CARD: Record<Part, { x: number; y: number }> = {
  sound: { x: 176, y: 60 },
  filter: { x: 560, y: 60 },
  listen: { x: 990, y: 60 },
  project: { x: 110, y: 60 },
  weigh: { x: 560, y: 60 },
  five: { x: 690, y: 60 },
  compare: { x: 420, y: 60 },
};

interface Props {
  part: Part;
  at: { x: number; y: number };
  model: Pack<ModelMeta>;
  shown: Shown;
  t: number;
  setFrame: (t: number) => void;
  spot: Spot;
  pick: (s: Partial<Spot>) => void;
  onClose: () => void;
}
export function PartCard(p: Props) {
  switch (p.part) {
    case 'sound':
      return <SoundCard {...p} />;
    case 'filter':
      return <FilterCard {...p} />;
    case 'listen':
      return <ListenCard {...p} />;
    case 'project':
      return <ProjectCard {...p} />;
    case 'weigh':
      return <WeighCard {...p} />;
    case 'five':
      return <FiveCard {...p} />;
    case 'compare':
      return <CompareCard {...p} />;
  }
}

const Say = ({ children }: { children: ReactNode }) => <p className="sqs-card-text">{children}</p>;
const Moment = ({ model, t, setFrame }: Props) => <Pick name="Moment" value={t} count={model.meta.frames} onChange={setFrame} show={(v) => `${((v * 320 + 200) / model.meta.rate).toFixed(2)} s`} />;
function Sides({ spot, pick }: Props) {
  return (
    <div className="sqs-tabs" role="group" aria-label="Which sound">
      {(['The sound to judge', 'The reference'] as const).map((n, i) => (
        <button key={n} type="button" aria-pressed={spot.side === i} onClick={() => pick({ side: i as 0 | 1 })}>
          {n}
        </button>
      ))}
    </div>
  );
}
function span(a: ArrayLike<number>) {
  let top = 1e-6;
  for (let i = 0; i < a.length; i++) top = Math.max(top, Math.abs(a[i]));
  return top;
}

function SoundCard(p: Props) {
  const { at, shown, t, onClose } = p;
  const i = t * 320 + 200;
  const cut = shown.sides.map((s) => s.sound.subarray(Math.max(0, i - 160), i + 160));
  const top = Math.max(...cut.map(span));
  return (
    <Card {...at} w={W} title={TESTS[shown.test].name} onClose={onClose}>
      <Say>{TESTS[shown.test].how} Then the sound was made as loud as before.</Say>
      <Chart series={[{ data: cut[0], color: 'var(--ink)' }]} w={W - 32} h={76} low={-top} high={top} label="The sound to judge, close up" />
      <PlayButton clip={shown.clips[0]} name="the sound to judge">
        The sound to judge
      </PlayButton>
      <Say>The reference is {REFS[shown.reference].how}.</Say>
      <Chart series={[{ data: cut[1], color: 'var(--ink)' }]} w={W - 32} h={76} low={-top} high={top} label="The reference, close up" />
      <PlayButton clip={shown.clips[1]} name="the reference">
        The reference
      </PlayButton>
      <Moment {...p} />
      <p className="nx-card-foot">Both pictures show a fiftieth of a second. If the reference were shorter than the sound, the model would repeat it.</p>
    </Card>
  );
}

function FilterCard(p: Props) {
  const { at, model, shown, t, spot, onClose } = p;
  const m = model.meta;
  const f = shown.sides[spot.side].first(t);
  const order = f.samples.map((v, k) => ({ v: v * f.w[k], k })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const lines: Line[] = [
    { value: num(order[0].v, 4), name: `sample ${order[0].k + 1}: ${num(f.samples[order[0].k], 4)} × ${num(f.w[order[0].k], 3)}` },
    { sign: '+', value: num(order[1].v, 4), name: `sample ${order[1].k + 1}: ${num(f.samples[order[1].k], 4)} × ${num(f.w[order[1].k], 3)}` },
    { sign: '+', value: num(f.raw - order[0].v - order[1].v, 4), name: 'the other 8 samples' },
    { sign: '=', value: num(f.raw, 4), name: 'after the filter', result: true },
    { value: num(f.even, 3), name: 'evened out over the whole sound' },
    { value: num(f.value, 3), name: 'GELU: nearly nothing below zero', result: true },
  ];
  const sweep = useSweep(lines.length, 800, spot.side);
  return (
    <Card {...at} w={W} title={`Layer 1, filter ${m.filter + 1} of 512`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Sides {...p} />
      <Say>The first filters are only 10 samples long and move on by 5.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Moment {...p} />
      <p className="sqs-card-note">
        The seven layers cover {m.convs.map((c) => c[0]).join(', ')} places and move on by {m.convs.map((c) => c[1]).join(', ')}. Multiplied, that is {m.convs.reduce((a, c) => a * c[1], 1)} samples from one moment to the next.
      </p>
      <p className="nx-card-foot">“Evened out” means: take away the average of this filter, divide by its spread, then apply two learned numbers. A sound that is twice as loud gives nearly the same result.</p>
    </Card>
  );
}

function ListenCard(p: Props) {
  const { at, model, shown, t, spot, pick, onClose } = p;
  const m = model.meta;
  const shares = shown.sides[spot.side].listen(spot.layer, t);
  const best = Array.from(shares, (v, i) => ({ v, i }))
    .sort((a, b) => b.v - a.v)
    .slice(0, 4);
  const where = (i: number) => (i === t ? 'this moment itself' : `${(Math.abs(i - t) * 0.02).toFixed(2)} s ${i < t ? 'earlier' : 'later'}`);
  return (
    <Card {...at} w={W} title={`Attention layer ${spot.layer + 1} of 12`} onClose={onClose}>
      <Sides {...p} />
      <Say>Every moment shares 100% of its attention over all moments. This is the average of the {m.heads} heads.</Say>
      <Chart series={[{ data: shares, color: 'var(--share)' }]} w={W - 32} h={64} low={0} high={Math.max(...shares) * 1.05} at={t} label="The share of every moment" />
      <Sum lines={best.map((b, i) => ({ sign: i ? '+' : '', value: pct(b.v), name: where(b.i) })).concat([{ sign: '+', value: pct(Math.max(0, 1 - best.reduce((s, b) => s + b.v, 0))), name: `the other ${m.frames - 4} moments` }])} />
      <Pick name="Layer" value={m.look.indexOf(spot.layer)} count={m.look.length} onChange={(v) => pick({ layer: m.look[v] })} show={(v) => `${m.look[v] + 1} of 12`} />
      <Moment {...p} />
      <p className="nx-card-foot">
        We saved the shares of layers {m.look.map((l) => l + 1).join(', ').replace(/, (\d+)$/, ' and $1')}. How such a network learns: <a href="#/wav2vec2">Wav2Vec2</a>.
      </p>
    </Card>
  );
}

function ProjectCard(p: Props) {
  const { at, model, shown, t, spot, onClose } = p;
  const m = model.meta;
  const both = shown.sides.map((s) => Float32Array.from({ length: m.frames }, (_, i) => s.project(i).value));
  const q = shown.sides[spot.side].project(t);
  const top = Math.max(...both.map(span));
  const lines: Line[] = [
    { value: num(q.parts[0].v, 3), name: `from channel ${q.parts[0].from + 1}` },
    { sign: '+', value: num(q.parts[1].v, 3), name: `from channel ${q.parts[1].from + 1}` },
    { sign: '+', value: num(q.rest, 3), name: 'from the other 766' },
    { sign: '+', value: num(q.bias, 3), name: 'bias' },
    { sign: '=', value: num(q.value, 3), name: `number ${m.out + 1} of 32`, result: true },
  ];
  const sweep = useSweep(lines.length, 800, spot.side);
  return (
    <Card {...at} w={W} title="768 numbers become 32" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Sides {...p} />
      <Say>Each of the 32 numbers is a weighted sum of all 768 channels. The weights are the same for both sounds.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Chart
        series={[
          { data: both[0], color: 'var(--ink)' },
          { data: both[1], color: 'var(--share)' },
        ]}
        w={W - 32}
        h={100}
        low={-top}
        high={top}
        at={t}
        label="This number over time, for both sounds"
      />
      <p className="sqs-card-note">Number {m.out + 1} over time. Purple: the reference. The other line: the sound to judge. Both lines are nearly flat: here, every moment gives almost the same answer.</p>
      <Moment {...p} />
    </Card>
  );
}

function WeighCard(p: Props) {
  const { at, model, shown, t, onClose } = p;
  const r = shown.result;
  const y = r.why(t);
  const sorted = [...r.shares].sort((a, b) => b - a);
  let sum = 0;
  let half = 0;
  while (sum < 0.5) sum += sorted[half++];
  const lines: Line[] = [
    { value: num(y.ref, 3), name: '32 numbers of the reference × weights' },
    { sign: '+', value: num(y.test, 3), name: '32 numbers of the sound × weights' },
    { sign: '+', value: num(y.bias, 3), name: 'bias' },
    { sign: '=', value: num(y.value, 3), name: 'points for this moment', result: true },
    { value: pct(r.shares[t]), name: 'its share, after softmax' },
  ];
  const sweep = useSweep(lines.length, 800, shown.test);
  return (
    <Card {...at} w={W} title="How much does this moment count?" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>Moment {t + 1} of the sound is put next to moment {t + 1} of the reference, whatever is said there. One small layer gives points. Softmax turns the points of all moments into shares of 100%.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Chart series={[{ data: r.shares, color: 'var(--share)' }]} w={W - 32} h={44} low={0} high={sorted[0] * 1.05} at={t} label="The share of every moment" />
      <p className="sqs-card-note">
        Half of all weight lies on {half} of {model.meta.frames} moments. If all counted the same, each would have {pct(1 / model.meta.frames)}.
      </p>
      <Moment {...p} />
    </Card>
  );
}

function FiveCard(p: Props) {
  const { at, shown, onClose } = p;
  const r = shown.result;
  const lines: Line[] = [
    ...r.steps.map((v, i) => ({ sign: i ? '+' : '', value: num(v * i, 3), name: `${i} × ${pct(v)}` })),
    { sign: '=', value: num(r.gap, 3), name: 'points below the reference', result: true },
    { value: num(r.score, 3), name: `5 − ${num(r.gap, 3)}: the score`, result: true },
  ];
  const sweep = useSweep(lines.length, 700, shown.test);
  return (
    <Card {...at} w={W} title="From five shares to a score" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>The weighted average of all moments has 64 numbers. A last layer makes five from them, and softmax turns these into shares. They stand for 0, 1, 2, 3 and 4 points of difference.</Say>
      <Sum lines={lines} at={sweep.at} />
      <p className="nx-card-foot">So the score always lies between 1 and 5. The model takes the reference for perfect, even when it is not.</p>
    </Card>
  );
}

function CompareCard(p: Props) {
  const { at, model, shown, onClose } = p;
  const m = model.meta;
  return (
    <Card {...at} w={W + 60} title="Eight sounds, three references" onClose={onClose}>
      <table className="sqs-compare">
        <thead>
          <tr>
            <th scope="col">sound to judge</th>
            {m.refs.map((r) => (
              <th key={r} scope="col" data-on={r === shown.reference || undefined}>
                {REFS[r].name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {m.tests.map((id) => (
            <tr key={id} data-on={id === shown.test || undefined}>
              <th scope="row">{TESTS[id].name}</th>
              {m.table[id].map((v, i) => (
                <td key={i} data-on={(id === shown.test && m.refs[i] === shown.reference) || undefined}>
                  {num(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="sqs-card-note">
        {shown.reference === 'noisy'
          ? 'Against the noisy reference, all eight sounds get higher scores than against the same person without hiss.'
          : 'Loud hiss gets a better score than a little hiss, with each of the three references. With the other person as the reference, we also tried four loudness levels. Loud hiss beat a little hiss every time.'}
      </p>
      <p className="nx-card-foot">These are guesses for one sentence. No listener rated these sounds, so we cannot say which score is right. But more hiss should not sound better.</p>
    </Card>
  );
}
