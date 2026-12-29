import { useMemo, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { num, pct } from '../../ui';
import { PlayButton, type Clip } from '../tacotron2/sound';
import { Chart, Pick, Sum, type Line } from '../tacotron2/sound/kit';
import { BLOCKS, DRAWN, TAPS, split, type Mix, type MixId, type ModelMeta } from './data';
import { Shape, hzName } from './Page';

export type Part = 'mix' | 'filter' | 'block' | 'skip' | 'mask' | 'join' | 'score';
export interface Spot {
  filter: number;
  voice: number;
  block: number;
}
const W = 400;
/** Each card sits beside what it explains. */
export const CARD: Record<Part, { x: number; y: number }> = {
  mix: { x: 264, y: 40 },
  filter: { x: 506, y: 60 },
  block: { x: 834, y: 60 },
  skip: { x: 900, y: 60 },
  mask: { x: 408, y: 60 },
  join: { x: 480, y: 10 },
  score: { x: 520, y: 170 },
};

interface Props {
  part: Part;
  at: { x: number; y: number };
  model: Pack<ModelMeta>;
  x: Mix;
  t: number;
  setFrame: (t: number) => void;
  spot: Spot;
  pick: (s: Partial<Spot>) => void;
  /** Mix, two outputs, two true voices. */
  waves: Float32Array[];
  clips: Clip[];
  names: [string, string];
  id: MixId;
  onClose: () => void;
}
export function PartCard(p: Props) {
  switch (p.part) {
    case 'mix':
      return <MixCard {...p} />;
    case 'filter':
      return <FilterCard {...p} />;
    case 'block':
      return <BlockCard {...p} />;
    case 'skip':
      return <SkipCard {...p} />;
    case 'mask':
      return <MaskCard {...p} />;
    case 'join':
      return <JoinCard {...p} />;
    case 'score':
      return <ScoreCard {...p} />;
  }
}

const Say = ({ children }: { children: ReactNode }) => <p className="ct-card-text">{children}</p>;
const Moment = ({ x, t, setFrame, model }: Props) => <Pick name="Moment" value={t} count={x.T} onChange={setFrame} show={(v) => `${((v * model.meta.stride) / model.meta.rate).toFixed(3)} s`} />;
const FilterPick = ({ spot, pick, model }: Props) => <Pick name="Filter" value={spot.filter} count={DRAWN} onChange={(v) => pick({ filter: v })} show={(v) => hzName(model.meta.hz[v])} />;
function VoicePick({ spot, pick, names }: Props) {
  return (
    <div className="ct-tabs" role="group" aria-label="Which voice">
      {names.map((n, v) => (
        <button key={n} type="button" aria-pressed={spot.voice === v} onClick={() => pick({ voice: v })}>
          {n}
        </button>
      ))}
    </div>
  );
}

function MixCard(p: Props) {
  const { at, model, waves, t, names, id, clips, onClose } = p;
  const i = Math.min(waves[0].length - 1, t * model.meta.stride);
  const lines: Line[] = [
    { value: num(waves[3][i], 4), name: names[0] },
    { sign: '+', value: num(waves[4][i], 4), name: names[1] },
    { sign: '=', value: num(waves[0][i], 4), name: 'the mix', result: true },
  ];
  return (
    <Card {...at} w={W} title="Two recordings, added" onClose={onClose}>
      <Say>
        {id === 'same' ? 'Both are the same person: two different parts of one recording.' : 'The two recordings come from two different people.'} We made each one {id === 'quiet' ? 'equally loud and then turned the lower voice down by 10 dB' : 'equally loud'}. This is sample {i.toLocaleString('en')}:
      </Say>
      <Sum lines={lines} />
      <Moment {...p} />
      <div className="ct-play">
        <PlayButton clip={clips[3]} name={names[0]}>
          {names[0]}
        </PlayButton>
        <PlayButton clip={clips[4]} name={names[1]}>
          {names[1]}
        </PlayButton>
      </div>
      <p className="nx-card-foot">The model never sees the two true voices. We use them only to check its answer.</p>
    </Card>
  );
}

function FilterCard(p: Props) {
  const { at, model, x, t, spot, onClose } = p;
  const f = x.filter(spot.filter, t);
  const parts = f.samples.map((s, k) => s * f.weights[k]);
  const sweep = useSweep(TAPS, 380, `${spot.filter}`);
  const upTo = parts.slice(0, sweep.at + 1).reduce((a, v) => a + v, 0);
  const top = Math.max(...f.samples.map(Math.abs), 1e-4);
  return (
    <Card {...at} w={W} title={`A filter for ${hzName(model.meta.hz[spot.filter])}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>The filter lies over 16 samples, 2 thousandths of a second. Each sample is multiplied by the weight under it, and all are added. Then it moves on by 8 samples.</Say>
      <p className="ct-card-label">the sound</p>
      <Chart series={[{ data: f.samples, color: 'var(--ink)' }]} w={W - 32} h={56} low={-top} high={top} at={sweep.at} line={{ value: 0, name: '' }} label="16 samples of the mix" />
      <p className="ct-card-label">the filter’s learned weights</p>
      <Shape data={f.weights} w={W - 32} h={56} />
      <Sum
        lines={[
          { value: num(parts[sweep.at], 4), name: `sample ${sweep.at + 1}: ${num(f.samples[sweep.at], 3)} × ${num(f.weights[sweep.at], 3)}` },
          { sign: '=', value: num(upTo, 4), name: `sum after ${sweep.at + 1} of 16` },
          { sign: '=', value: num(f.value, 4), name: 'the answer of this filter', result: true },
        ]}
      />
      <FilterPick {...p} />
      <Moment {...p} />
      <p className="nx-card-foot">Nobody chose these shapes. {model.meta.low} of the 512 answer most to pitches below 1,000 Hz, where much of the voice is.</p>
    </Card>
  );
}

function BlockCard(p: Props) {
  const { at, x, t, spot, pick, onClose } = p;
  const b = spot.block;
  const s = x.gap(b, t);
  const when = ['before', 'now', 'after'];
  const lines: Line[] = [
    ...s.parts.map((v, k) => ({ sign: k ? '+' : '', value: num(v.part, 3), name: `${k === 1 ? 'now' : `${s.g} ms ${when[k]}`}: ${num(v.x, 3)} × ${num(v.weight, 3)}` })),
    { sign: '+', value: num(s.bias, 3), name: 'bias' },
    { sign: '=', value: num(s.value, 3), name: 'one of 512 rows in this block', result: true },
  ];
  const sweep = useSweep(lines.length, 800, b);
  return (
    <Card {...at} w={W} title={`Block ${b + 1}: a gap of ${s.g}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>A filter with three weights and gaps between them. This is called dilation. One step is one thousandth of a second (ms).</Say>
      <Sum lines={lines} at={sweep.at} />
      <Pick name="Block" value={b} count={BLOCKS} onChange={(v) => pick({ block: v })} />
      <Moment {...p} />
      <p className="ct-card-note">
        Around this step, the block first widens 128 rows to 512 and then makes 128 again. The result is added to what came in, as in a <a href="#/resnet">ResNet shortcut</a>.
      </p>
      <p className="nx-card-foot">Eight blocks with gaps from 1 to 128 make one round. Three rounds reach 1,531 steps: 765 before and 765 after.</p>
    </Card>
  );
}

function SkipCard(p: Props) {
  const { at, x, t, model, onClose } = p;
  const v = x.adds(t);
  const total = v.reduce((a, n) => a + n, 0);
  const top = Math.max(...v.map(Math.abs));
  const h = 150;
  const wide = (W - 32) / BLOCKS;
  const best = v.map((n, i) => ({ n, i })).sort((a, b) => Math.abs(b.n) - Math.abs(a.n));
  return (
    <Card {...at} w={W} title="24 opinions, one sum" onClose={onClose}>
      <Say>Each bar is what one block adds to the same number. Blue pushes it up and red pulls it down.</Say>
      <svg className="ct-bars" width={W - 32} height={h} role="img" aria-label={`What each of the 24 blocks adds: ${v.map((n) => num(n, 1)).join(', ')}`}>
        {v.map((n, i) => {
          const tall = (Math.abs(n) / top) * (h / 2 - 2);
          return <rect key={i} x={i * wide + 1} y={n > 0 ? h / 2 - tall : h / 2} width={wide - 2} height={Math.max(0.5, tall)} style={{ fill: n > 0 ? 'var(--pos)' : 'var(--neg)' }} />;
        })}
        <path d={`M0 ${h / 2}H${W - 32}M${8 * wide} 0V${h}M${16 * wide} 0V${h}`} />
      </svg>
      <div className="ct-rounds">
        <span>round 1</span>
        <span>round 2</span>
        <span>round 3</span>
      </div>
      <Sum
        lines={[
          { value: num(best[0].n, 1), name: `block ${best[0].i + 1}, the strongest now` },
          { sign: '+', value: num(best[1].n, 1), name: `block ${best[1].i + 1}` },
          { sign: '+', value: num(total - best[0].n - best[1].n, 1), name: 'the other 22 blocks' },
          { sign: '=', value: num(total, 1), name: 'one of 128 sums', result: true },
        ]}
      />
      <Moment {...p} />
      <p className="nx-card-foot">Then negative sums are almost removed: they are multiplied by {num(model.meta.bend, 3)}. This is a PReLU, a ReLU with a learned slope.</p>
    </Card>
  );
}

function MaskCard(p: Props) {
  const { at, x, t, spot, model, onClose } = p;
  const both = [0, 1].map((v) => x.mask(v, spot.filter, t));
  const s = both[spot.voice];
  const big = s.parts.map((v, i) => ({ v, i })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v))[0];
  const lines: Line[] = [
    { value: num(big.v, 1), name: `from sum ${big.i + 1}, the strongest drawn one` },
    { sign: '+', value: num(s.score - s.bias - big.v, 1), name: 'from the other 127 sums' },
    { sign: '+', value: num(s.bias, 1), name: 'bias' },
    { sign: '=', value: num(s.score, 1), name: 'score' },
    { sign: 'ReLU', value: num(s.value, 1), name: s.value ? 'the mask: this filter is open' : 'the mask: this filter is shut', result: true },
    { sign: '×', value: num(s.feature, 3), name: 'the answer of the filter' },
    { sign: '=', value: num(s.masked, 1), name: 'goes to this voice', result: true },
  ];
  const sweep = useSweep(lines.length, 750, `${spot.voice}-${spot.filter}`);
  const total = both[0].value + both[1].value;
  return (
    <Card {...at} w={W + 20} title={`Mask ${spot.voice + 1}: open or shut?`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <VoicePick {...p} />
      <Sum lines={lines} at={sweep.at} />
      <p className="ct-card-note">{total ? `At this moment, ${pct(both[0].value / total)} of this filter’s opening goes to voice 1 and ${pct(both[1].value / total)} to voice 2.` : 'At this moment, the filter is shut for both voices.'}</p>
      <FilterPick {...p} />
      <Moment {...p} />
      <p className="nx-card-foot">
        The masks can be larger than 1, because this model never learned a loudness. {pct(model.meta.shut[model.meta.mixes.findIndex((i) => i.id === p.id)])} of all mask values here are 0.
      </p>
    </Card>
  );
}

function JoinCard(p: Props) {
  const { at, x, t, spot, model, waves, names, clips, onClose } = p;
  const m = model.meta;
  const i = Math.min(m.length - 1, t * m.stride + 4);
  const s = x.join(spot.voice, i);
  const from = Math.max(0, Math.min(m.length - 48, i - 24));
  const cut = (f: (k: number) => number) => Float32Array.from({ length: 48 }, (_, k) => f(from + k));
  const late = cut((k) => x.join(spot.voice, k).late);
  const early = cut((k) => x.join(spot.voice, k).early);
  const all = cut((k) => waves[1 + spot.voice][k]);
  const top = Math.max(1e-4, ...late.map(Math.abs), ...early.map(Math.abs), ...all.map(Math.abs));
  return (
    <Card {...at} w={W} title="Pieces become a wave" onClose={onClose}>
      <VoicePick {...p} />
      <Say>For every step, each open filter draws its own piece of 16 samples. The pieces start 8 samples apart, so two of them cover each sample.</Say>
      <Sum
        lines={[
          { value: num(s.late, 4), name: `the end of piece ${Math.floor(i / m.stride) + 1}` },
          { sign: '+', value: num(s.early, 4), name: `the start of piece ${Math.floor(i / m.stride) + 2}` },
          { sign: '=', value: num(s.all, 4), name: `sample ${i.toLocaleString('en')}`, result: true },
        ]}
      />
      <Chart
        series={[
          { data: late, color: 'var(--pos)' },
          { data: early, color: 'var(--neg)' },
          { data: all, color: 'var(--ink)' },
        ]}
        w={W - 32}
        h={90}
        low={-top}
        high={top}
        at={i - from}
        label="The two overlapping parts and their sum, over 48 samples"
      />
      <p className="ct-card-note">Blue: ends of pieces. Red: starts of pieces. Black or white: the sum.</p>
      <Moment {...p} />
      <PlayButton clip={clips[1 + spot.voice]} name={names[spot.voice]}>
        Play this voice
      </PlayButton>
      <p className="nx-card-foot">The model’s own waves are far too loud and upside down. Ears do not hear upside down, and the score ignores both. We turned them over and made them as loud as the true voice.</p>
    </Card>
  );
}

function ScoreCard(p: Props) {
  const { at, spot, waves, names, clips, onClose } = p;
  const v = spot.voice;
  const [before, after] = useMemo(() => [split(waves[0], waves[3 + v]), split(waves[1 + v], waves[3 + v])], [waves, v]);
  const lines = (s: ReturnType<typeof split>): Line[] => [
    { value: num(s.voice, 2), name: 'energy of the true voice' },
    { sign: '÷', value: num(s.wrong, 2), name: 'energy of everything else' },
    { sign: '=', value: num(s.times, 2), name: 'times as much voice as the rest' },
    { sign: '→', value: `${num(s.db, 1)} dB`, name: '10 × log₁₀ of that', result: true },
  ];
  return (
    <Card {...at} w={W + 20} title={`${names[v]}: ${num(before.db, 1)} → ${num(after.db, 1)} dB`} onClose={onClose}>
      <VoicePick {...p} />
      <p className="ct-card-label">in the mix</p>
      <Sum lines={lines(before)} />
      <p className="ct-card-label">in the output of the model</p>
      <Sum lines={lines(after)} />
      <p className="ct-card-note">
        0 dB means equal parts. 10 dB means ten times as much voice as the rest. {after.db - before.db > 5 ? `The model made this voice ${num(after.db - before.db, 1)} dB cleaner.` : `Only ${num(after.db - before.db, 1)} dB better: nearly nothing was separated.`}
      </p>
      <div className="ct-play">
        <PlayButton clip={clips[1 + v]} name="the output of the model">
          Model
        </PlayButton>
        <PlayButton clip={clips[3 + v]} name="the true voice">
          True voice
        </PlayButton>
        <PlayButton clip={clips[0]} name="the mix">
          Mix
        </PlayButton>
      </div>
    </Card>
  );
}
