import { useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { num, pct } from '../../ui';
import { PlayButton, type Clip } from '../tacotron2/sound';
import { Chart, Pick, Sum, type Line } from '../tacotron2/sound/kit';
import { BANDS, LEVELS, UNITS, heard, loudnessOf, type ModelMeta, type Moment, type RunInfo } from './data';

export type Part = 'block' | 'stretch' | 'input' | 'g1' | 'g2' | 'f1' | 'f2' | 'score' | 'pick' | 'level' | 'wave';
export interface Spot {
  unit: number;
  /** The level a card is about. Null follows the winner. */
  level: number | null;
  row: number;
  band: number;
  /** Layer of the helper network. */
  layer: number;
}
const W = 400;
/** Each card sits beside what it explains. */
export const CARD: Record<Part, { x: number; y: number }> = {
  block: { x: 344, y: 120 },
  stretch: { x: 456, y: 90 },
  input: { x: 540, y: 90 },
  g1: { x: 662, y: 66 },
  g2: { x: 782, y: 66 },
  f1: { x: 846, y: 110 },
  f2: { x: 910, y: 110 },
  score: { x: 424, y: 60 },
  pick: { x: 500, y: 60 },
  level: { x: 640, y: 120 },
  wave: { x: 560, y: 70 },
};

interface Props {
  part: Part;
  at: { x: number; y: number };
  model: Pack<ModelMeta>;
  base: Pack<unknown>;
  x: Moment;
  /** The step. */
  t: number;
  setStep: (s: number) => void;
  q: number;
  frame: number;
  frames: number;
  spot: Spot;
  pick: (s: Partial<Spot>) => void;
  clip: Clip | null;
  info: RunInfo;
  other: RunInfo;
  onClose: () => void;
}
export function PartCard(p: Props) {
  switch (p.part) {
    case 'block':
      return <BlockCard {...p} />;
    case 'stretch':
      return <StretchCard {...p} />;
    case 'input':
      return <InputCard {...p} />;
    case 'g1':
    case 'g2':
      return <GruCard {...p} k={p.part === 'g1' ? 1 : 2} />;
    case 'f1':
    case 'f2':
      return <DenseCard {...p} k={p.part === 'f1' ? 1 : 2} />;
    case 'score':
      return <ScoreCard {...p} />;
    case 'pick':
      return <PickCard {...p} />;
    case 'level':
      return <LevelCard {...p} />;
    case 'wave':
      return <WaveCard {...p} />;
  }
}

const Say = ({ children }: { children: ReactNode }) => <p className="wv-card-text">{children}</p>;
const StepPick = ({ x, t, setStep }: Props) => <Pick name="Step" value={t} count={x.S} onChange={setStep} />;
const UnitPick = ({ spot, pick }: Props) => <Pick name="Drawn number" value={spot.unit} count={UNITS} onChange={(v) => pick({ unit: v })} />;

function BlockCard({ at, base, frame, frames, spot, pick, onClose }: Props) {
  const [chosen, setFrame] = useState<number | null>(null);
  const f = chosen ?? frame;
  const { data } = base.get('streams');
  const value = (layer: number) => data[(layer * 10 + spot.row) * frames + f];
  const i = spot.layer;
  const after = value(i);
  const lines: Line[] = i
    ? [
        { value: num(value(i - 1), 3), name: i === 1 ? 'from layer 1' : `after layer ${i}` },
        { sign: '+', value: num(after - value(i - 1), 3), name: `what layer ${i + 1} adds` },
        { sign: '=', value: num(after, 3), name: `after layer ${i + 1}`, result: true },
      ]
    : [{ value: num(after, 3), name: 'one of 128 numbers for this frame', result: true }];
  return (
    <Card {...at} w={W} title={i ? `Helper layer ${i + 1} adds a little` : 'Helper layer 1: five frames at a time'} onClose={onClose}>
      <Say>
        {i ? (
          <>
            Each of these ten layers looks at one frame and mixes its 128 numbers. The result is added to what was there, as in a <a href="/resnet/">ResNet shortcut</a>.
          </>
        ) : (
          'A filter covers a frame and two frames on each side. It mixes all 80 pitch bands into 128 new numbers.'
        )}
      </Say>
      <Sum lines={lines} />
      <Chart series={[{ data: data.subarray((i * 10 + spot.row) * frames, (i * 10 + spot.row + 1) * frames), color: 'var(--ink)' }]} w={W - 32} h={70} {...span(data.subarray((i * 10 + spot.row) * frames, (i * 10 + spot.row + 1) * frames))} at={f} label="This number over all frames" />
      <Pick name="Layer" value={i} count={11} onChange={(v) => pick({ layer: v })} />
      <Pick name="Drawn row" value={spot.row} count={10} onChange={(v) => pick({ row: v })} />
      <Pick name="Frame" value={f} count={frames} onChange={setFrame} />
      <p className="nx-card-foot">This runs once for the whole sentence. A last layer turns the result into the four parts below.</p>
    </Card>
  );
}
function span(a: ArrayLike<number>) {
  let low = Infinity;
  let high = -Infinity;
  for (let i = 0; i < a.length; i++) {
    low = Math.min(low, a[i]);
    high = Math.max(high, a[i]);
  }
  return high > low ? { low, high } : { low: low - 1, high: high + 1 };
}

function StretchCard(p: Props) {
  const { at, x, t, spot, pick, onClose } = p;
  const s = x.stretched(t, spot.band);
  const lines: Line[] = [
    ...s.parts.map((v, i) => ({ sign: i ? '+' : '', value: num(v.value * v.weight, 3), name: `${num(v.value, 3)} × ${pct(v.weight)}` })),
    { sign: '=', value: num(s.value, 3), name: 'loudness of this band now', result: true },
  ];
  const sweep = useSweep(lines.length, 800, `${spot.band}-${s.parts.length}`);
  const row = Float32Array.from({ length: x.S }, (_, i) => x.up[i * BANDS + spot.band]);
  const r = span(row);
  const room = Math.max(0.01, r.high - r.low) * 0.1;
  return (
    <Card {...at} w={W} title="One frame becomes 275 steps" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>The picture is stretched three times: 5 × 5 × 11 = 275. Each time the values are copied, and then neighbours are blended with learned weights. This is the last stretch.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Chart series={[{ data: row, color: 'var(--pos)' }]} w={W - 32} h={70} low={r.low - room} high={r.high + room} at={t} label={`This band over ${x.S} steps`} />
      <Pick name="Pitch" value={spot.band} count={BANDS} onChange={(v) => pick({ band: v })} show={(v) => `band ${v + 1}`} />
      <StepPick {...p} />
    </Card>
  );
}

function InputCard(p: Props) {
  const { at, x, t, q, spot, onClose } = p;
  const s = x.input(t, spot.unit);
  const lines: Line[] = [
    { value: num(s.parts[0], 3), name: `last sample ${num(x.before[t], 3)} × ${num(s.weight, 3)}` },
    { sign: '+', value: num(s.parts[1], 3), name: 'from the 80 bands of the picture' },
    { sign: '+', value: num(s.parts[2], 3), name: 'from 32 helpers (part 1)' },
    { sign: '+', value: num(s.parts[3], 3), name: 'bias' },
    { sign: '=', value: num(s.value, 3), name: 'one of 512 mixed numbers', result: true },
  ];
  const sweep = useSweep(lines.length, 800, spot.unit);
  return (
    <Card {...at} w={W} title="Three things go in" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>
        {t === 0 && q === 0
          ? 'This is the very first step. There is no last sample yet, so the model starts from 0.'
          : t === 0
            ? 'The last sample is the pick from the step just before this moment.'
            : `The last step picked level ${x.levels[t - 1]}. As a number from −1 to 1 that is ${num(x.before[t], 3)}.`}
      </Say>
      <Sum lines={lines} at={sweep.at} />
      <UnitPick {...p} />
      <StepPick {...p} />
    </Card>
  );
}

function GruCard(p: Props & { k: 1 | 2 }) {
  const { at, x, t, spot, k, onClose } = p;
  const s = x.gru(k, t, spot.unit);
  const [tab, setTab] = useState(0);
  const from = k === 1 ? 'from the mix' : 'from GRU 1, its shortcut and helpers';
  const sums: Line[][] = [
    [
      { value: num(s.keep.parts[0], 3), name: from },
      { sign: '+', value: num(s.keep.parts[1], 3), name: 'from its 512 old memories' },
      { sign: '+', value: num(s.keep.parts[2], 3), name: 'bias' },
      { sign: 'σ', value: pct(s.keep.value), name: 'of the old memory is kept', result: true },
    ],
    [
      { value: num(s.reset.parts[0], 3), name: from },
      { sign: '+', value: num(s.reset.parts[1], 3), name: 'from its 512 old memories' },
      { sign: '+', value: num(s.reset.parts[2], 3), name: 'bias' },
      { sign: 'σ', value: pct(s.reset.value), name: 'of the past may shape the new idea', result: true },
    ],
    [
      { value: num(s.idea.fresh, 3), name: from },
      { sign: '+', value: num(s.reset.value * s.idea.old, 3), name: `from the past: ${num(s.idea.old, 2)} × ${pct(s.reset.value)}` },
      { sign: 'tanh', value: num(s.idea.value, 3), name: 'new idea', result: true },
    ],
  ];
  const history = Float32Array.from({ length: x.S }, (_, i) => x.shown[k === 1 ? 'h1' : 'h2'][i * UNITS + spot.unit]);
  return (
    <Card {...at} w={W} title={k === 1 ? 'GRU 1: the first memory' : 'GRU 2: the second memory'} onClose={onClose}>
      <Say>One share decides everything: what is not kept of the old memory is filled with the new idea.</Say>
      <Sum
        lines={[
          { value: num(s.before * s.keep.value, 3), name: `old memory ${num(s.before, 3)} × ${pct(s.keep.value)}` },
          { sign: '+', value: num(s.idea.value * (1 - s.keep.value), 3), name: `new idea ${num(s.idea.value, 3)} × ${pct(1 - s.keep.value)}` },
          { sign: '=', value: num(s.after, 3), name: 'new memory', result: true },
          { sign: '+', value: num(s.shortcut, 3), name: 'shortcut: what came in' },
          { sign: '=', value: num(s.sum, 3), name: 'sent on' },
        ]}
      />
      <Chart series={[{ data: history, color: 'var(--ink)' }]} w={W - 32} h={54} low={-1} high={1} at={t} line={{ value: 0, name: '' }} label={`This memory over ${x.S} steps`} />
      <div className="wv-tabs" role="group" aria-label="Which sum to show">
        {['keep', 'use the past', 'new idea'].map((n, i) => (
          <button key={n} type="button" aria-pressed={tab === i} onClick={() => setTab(i)}>
            {n}
          </button>
        ))}
      </div>
      <Sum lines={sums[tab]} />
      <UnitPick {...p} />
      <StepPick {...p} />
      <p className="nx-card-foot">
        More about these gates: <a href="/gru/">GRU explainer</a>.
      </p>
    </Card>
  );
}

function DenseCard(p: Props & { k: 1 | 2 }) {
  const { at, x, t, spot, k, onClose } = p;
  const s = x.dense(k, t, spot.unit);
  const lines: Line[] = [
    { value: num(s.parts[0], 3), name: k === 1 ? 'from the 512 numbers of the memories' : 'from the 512 numbers of layer 1' },
    { sign: '+', value: num(s.parts[1], 3), name: `from 32 helpers (part ${k + 2})` },
    { sign: '+', value: num(s.parts[2], 3), name: 'bias' },
    { sign: '=', value: num(s.sum, 3), name: 'sum' },
    { sign: 'ReLU', value: num(s.value, 3), name: s.sum < 0 ? 'negative becomes 0' : 'positive stays', result: true },
  ];
  const sweep = useSweep(lines.length, 800, spot.unit);
  const history = Float32Array.from({ length: x.S }, (_, i) => x.shown[k === 1 ? 'f1' : 'f2'][i * UNITS + spot.unit]);
  return (
    <Card {...at} w={W} title={`Last layers: ${k} of 2`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>Two plain layers prepare the answer. Many of their numbers wake up only for some sounds, such as silence, and are 0 for all others.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Chart series={[{ data: history, color: 'var(--ink)' }]} w={W - 32} h={60} low={0} high={Math.max(1e-3, ...history)} at={t} label={`This number over ${x.S} steps`} />
      <UnitPick {...p} />
      <StepPick {...p} />
    </Card>
  );
}

function ScoreCard(p: Props) {
  const { at, x, t, spot, pick, onClose } = p;
  const level = spot.level ?? x.levels[t];
  const s = x.score(t, level);
  const drawn = s.parts.map((v, u) => ({ v, u })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const big = drawn.slice(0, 4);
  const lines: Line[] = [
    ...big.map(({ v, u }, i) => ({ sign: i ? '+' : '', value: num(v, 3), name: `from drawn number ${u + 1}` })),
    { sign: '+', value: num(s.value - s.bias - big.reduce((a, b) => a + b.v, 0), 3), name: 'from the other 508 numbers' },
    { sign: '+', value: num(s.bias, 3), name: 'bias' },
    { sign: '=', value: num(s.value, 3), name: `score of level ${level}`, result: true },
  ];
  const sweep = useSweep(lines.length, 750, level);
  const row = x.logits.subarray(t * LEVELS, t * LEVELS + LEVELS);
  return (
    <Card {...at} w={W} title={`A score for level ${level}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>Every level has its own 512 learned weights. Each weight is multiplied by one number of layer 2, and all are added.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Chart series={[{ data: row, color: 'var(--ink)' }]} w={W - 32} h={80} {...span(row)} at={level} label="Scores of all 256 levels" />
      <div className="wv-ends">
        <span>level 0</span>
        <span>silence: 127 and 128</span>
        <span>level 255</span>
      </div>
      <Pick name="Level" value={level} count={LEVELS} onChange={(v) => pick({ level: v })} show={(v) => `${v}${v === x.levels[t] ? ' (won)' : ''}`} />
      <StepPick {...p} />
    </Card>
  );
}

function PickCard(p: Props) {
  const { at, x, t, spot, pick, info, onClose } = p;
  const won = x.levels[t];
  const level = spot.level ?? won;
  const row = x.chances.subarray(t * LEVELS, t * LEVELS + LEVELS);
  const scores = x.logits.subarray(t * LEVELS, t * LEVELS + LEVELS);
  const top = Math.max(...scores);
  let all = 0;
  for (const v of scores) all += Math.exp(v - top);
  const order = Array.from(row, (v, l) => ({ v, l })).sort((a, b) => b.v - a.v);
  const place = order.findIndex((o) => o.l === won) + 1;
  // How many levels it takes to cover nine tenths of the chance.
  let sum = 0;
  let many = 0;
  while (sum < 0.9) sum += order[many++].v;
  return (
    <Card {...at} w={W + 20} title={info.run === 'dice' ? 'Chances, then dice' : 'Chances, but no dice'} onClose={onClose}>
      <Say>
        Softmax for level {level}: e<sup>{num(scores[level] - top, 2)}</sup> ÷ {num(all, 3)} = <b>{pct(row[level])}</b>. The best score counts as 0 here, and {num(all, 3)} is the sum over all levels.
      </Say>
      <ul className="wv-top" aria-label="The five most likely levels">
        {order.slice(0, 5).map((o) => (
          <li key={o.l} data-won={o.l === won || undefined}>
            <span>level {o.l}</span>
            <i>
              <b style={{ transform: `scaleX(${o.v})` }} />
            </i>
            <span>{pct(o.v)}</span>
          </li>
        ))}
      </ul>
      <p className="wv-card-note">
        {info.run === 'dice' ? (
          <>
            The draw gave level <b>{won}</b>, {place === 1 ? 'the most likely one' : `number ${place} in the order of chance`}.
          </>
        ) : (
          <>
            The best one always wins: level <b>{won}</b>.
          </>
        )}{' '}
        {many === 1 ? 'One level has' : `${many} levels share`} 90% of the chance. The choice is {num(x.bits(t), 1)} bits open. 0 bits means certain, and 8 bits means that all 256 levels are equally likely.
      </p>
      <Pick name="Level" value={level} count={LEVELS} onChange={(v) => pick({ level: v })} show={(v) => `${v}: ${pct(row[v])}`} />
      <StepPick {...p} />
    </Card>
  );
}

const CURVE = Float32Array.from({ length: LEVELS }, (_, l) => loudnessOf(l));
function LevelCard(p: Props) {
  const { at, x, t, onClose } = p;
  const won = x.levels[t];
  const level = heard(won);
  const v = (2 * level) / 255 - 1;
  const size = Math.abs(v);
  const out = loudnessOf(level);
  const gap = (l: number) => CURVE[l + 1] - CURVE[l];
  return (
    <Card {...at} w={W} title={`Level ${won} becomes a loudness`} onClose={onClose}>
      <Say>This rule is called mu-law. It comes from telephones, and it spends most of its 256 levels on quiet sounds.</Say>
      {level !== won && <p className="wv-card-note">The program cuts off fractions here, so level {won} is played as level {level}.</p>}
      <Sum
        lines={[
          { value: level, name: 'level, from 0 to 255' },
          { sign: '→', value: num(v, 3), name: 'moved to −1 to 1' },
          { sign: '→', value: num(256 ** size, 3), name: <>256 to the power of {num(size, 3)}</> },
          { sign: '→', value: num(out, 5), name: 'minus 1, divided by 255, with its sign', result: true },
        ]}
      />
      <Chart series={[{ data: CURVE, color: 'var(--ink)' }]} w={W - 32} h={90} low={-1} high={1} at={level} line={{ value: 0, name: 'silence' }} label="Loudness of all 256 levels: flat in the middle, steep at both ends" />
      <div className="wv-ends">
        <span>level 0</span>
        <span>level 255</span>
      </div>
      <p className="wv-card-note">
        Next to silence, one level is a step of {num(gap(128), 5)}. At the loud end it is {num(gap(254), 3)}, about {Math.round(gap(254) / gap(128))} times as much.
      </p>
      <StepPick {...p} />
    </Card>
  );
}

function WaveCard({ at, model, clip, info, other, onClose }: Props) {
  const { rate, timing } = model.meta;
  const [dice, sure] = info.run === 'dice' ? [info, other] : [other, info];
  const rows: Array<[string, string, string]> = [
    ['Average chance of the winner', pct(dice.chance), pct(sure.chance)],
    ['Steps with the same level as before', pct(dice.still), pct(sure.still)],
    ['Longest time on one level', `${((dice.longest / rate) * 1000).toFixed(1)} ms`, `${((sure.longest / rate) * 1000).toFixed(0)} ms`],
    ['Average loudness (RMS)', num(dice.loud, 3), num(sure.loud, 3)],
  ];
  return (
    <Card {...at} w={W + 60} title="With dice and without" onClose={onClose}>
      <Say>Both waves come from the same network and the same picture. Only the way to choose the next level is different.</Say>
      <table className="wv-compare">
        <thead>
          <tr>
            <td />
            <th scope="col">dice</th>
            <th scope="col">most likely</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([n, a, b]) => (
            <tr key={n}>
              <th scope="row">{n}</th>
              <td data-on={info.run === 'dice' || undefined}>{a}</td>
              <td data-on={info.run === 'sure' || undefined}>{b}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="wv-card-note">Without dice, the quiet parts can freeze: the most likely next level is the same one again. Real quiet is never perfectly still.</p>
      <PlayButton clip={clip} name="the sentence">
        Play this one
      </PlayButton>
      <p className="nx-card-foot">
        The purple line under the wave shows how open the choice is. This is slow work: {timing.seconds.toFixed(1)} s of computing for {(timing.samples / rate).toFixed(2)} s of sound on our computer.
      </p>
    </Card>
  );
}
