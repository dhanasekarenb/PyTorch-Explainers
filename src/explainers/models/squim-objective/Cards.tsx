import { useMemo, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep } from '../../net';
import { num, pct } from '../../ui';
import type { Clip } from '../tacotron2/sound';
import { Chart, Pick, Sum, type Line } from '../tacotron2/sound/kit';
import { DRAWN, IN_BRANCH, STEPS, STRIDE, runId, type ModelMeta, type Noise, type Run } from './data';
import { Levels, NOISE, SCORES, levelName } from './Page';

export type Part = 'mix' | 'filter' | 'pieces' | 'step' | 'pool' | 'score' | 'truth';
export interface Spot {
  filter: number;
  step: number;
  score: number;
  channel: number;
}
const W = 400;
export const CARD: Record<Part, { x: number; y: number }> = {
  mix: { x: 206, y: 60 },
  filter: { x: 350, y: 60 },
  pieces: { x: 724, y: 60 },
  step: { x: 724, y: 60 },
  pool: { x: 290, y: 14 },
  score: { x: 430, y: 60 },
  truth: { x: 440, y: 20 },
};

interface Props {
  part: Part;
  at: { x: number; y: number };
  model: Pack<ModelMeta>;
  run: Run;
  noise: Noise;
  t: number;
  setFrame: (t: number) => void;
  spot: Spot;
  pick: (s: Partial<Spot>) => void;
  /** Clean voice, noise, and both together. */
  waves: Float32Array[];
  clips: Clip[];
  onClose: () => void;
}
export function PartCard(p: Props) {
  switch (p.part) {
    case 'mix':
      return <MixCard {...p} />;
    case 'filter':
      return <FilterCard {...p} />;
    case 'pieces':
      return <PiecesCard {...p} />;
    case 'step':
      return <StepCard {...p} />;
    case 'pool':
      return <PoolCard {...p} />;
    case 'score':
      return <ScoreCard {...p} />;
    case 'truth':
      return <TruthCard {...p} />;
  }
}

const Say = ({ children }: { children: ReactNode }) => <p className="sqo-card-text">{children}</p>;
const Moment = ({ run, model, t, setFrame }: Props) => <Pick name="Moment" value={t} count={run.T} onChange={setFrame} show={(v) => `${((v * STRIDE + 32) / model.meta.rate).toFixed(2)} s`} />;
function span(...lists: ArrayLike<number>[]) {
  let top = 1e-6;
  for (const a of lists) for (let i = 0; i < a.length; i++) top = Math.max(top, Math.abs(a[i]));
  return top;
}

function MixCard(p: Props) {
  const { at, run, t, noise, waves, onClose } = p;
  const i = t * STRIDE + 32;
  const [a, b] = run.info.gains;
  const from = Math.max(0, Math.min(waves[0].length - 200, i - 100));
  const cut = (k: number, g: number) => Float32Array.from({ length: 200 }, (_, j) => waves[k][from + j] * g);
  const [voice, extra, both] = [cut(0, a), cut(1, b), cut(2, 1)];
  const top = span(voice, extra, both);
  const l = run.info.level;
  return (
    <Card {...at} w={W} title="Voice plus noise" onClose={onClose}>
      <Say>
        {l === null
          ? 'Nothing is added now. Choose a number next to “Voice over noise” to add noise.'
          : `The voice has ${l === 0 ? 'as much energy as' : `${num(10 ** (Math.abs(l) / 10), 0)} times ${l > 0 ? 'more' : 'less'} energy than`} the noise. That is what ${num(l, 0)} dB means.`}
      </Say>
      <Sum
        lines={[
          { value: num(waves[0][i] * a, 4), name: `voice: ${num(waves[0][i], 4)} × ${num(a, 3)}` },
          { sign: '+', value: num(waves[1][i] * b, 4), name: `noise: ${num(waves[1][i], 4)} × ${num(b, 3)}` },
          { sign: '=', value: num(waves[2][i], 4), name: `sample ${i.toLocaleString('en')} of what the model hears`, result: true },
        ]}
      />
      <Chart
        series={[
          { data: voice, color: 'var(--control)' },
          { data: extra, color: 'var(--share)' },
          { data: both, color: 'var(--ink)' },
        ]}
        w={W - 32}
        h={110}
        low={-top}
        high={top}
        at={i - from}
        label="Voice, noise and both"
      />
      <p className="sqo-card-note">Grey: the voice. Purple: {NOISE.find((n) => n.value === noise)!.label.toLowerCase()}. The third line is both together. This is an eightieth of a second.</p>
      <Moment {...p} />
      <p className="nx-card-foot">Every mix is brought to the same loudness, because the model does that too. So the voice gets quieter when the noise grows.</p>
    </Card>
  );
}

function FilterCard(p: Props) {
  const { at, model, run, t, spot, pick, onClose } = p;
  const f = run.filter(spot.filter, t);
  const top = span(f.samples);
  const wide = span(f.weights);
  const order = f.samples.map((v, k) => ({ v: v * f.weights[k], k })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const lines: Line[] = [
    { value: num(order[0].v, 4), name: `sample ${order[0].k + 1}: ${num(f.samples[order[0].k], 3)} × ${num(f.weights[order[0].k], 3)}` },
    { sign: '+', value: num(order[1].v, 4), name: `sample ${order[1].k + 1}: ${num(f.samples[order[1].k], 3)} × ${num(f.weights[order[1].k], 3)}` },
    { sign: '+', value: num(f.raw - order[0].v - order[1].v, 4), name: 'the other 62 samples' },
    { sign: '=', value: num(f.raw, 4), name: 'how well they fit' },
    { value: num(f.value, 4), name: f.raw < 0 ? 'below zero becomes 0 (ReLU)' : 'above zero stays (ReLU)', result: true },
  ];
  const sweep = useSweep(lines.length, 800, spot.filter);
  return (
    <Card {...at} w={W} title={`Filter ${model.meta.pick.enc[spot.filter] + 1} of 256`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>The filter is a learned pattern, 64 samples long. Each sample is multiplied by the filter value at the same place, and everything is added.</Say>
      <Chart
        series={[
          { data: f.samples.map((v) => v / top), color: 'var(--ink)' },
          { data: f.weights.map((v) => v / wide), color: 'var(--share)' },
        ]}
        w={W - 32}
        h={84}
        low={-1}
        high={1}
        label="The sound and the filter"
      />
      <p className="sqo-card-note">Purple: the filter. The other line: the sound. Each is drawn as high as it fits.</p>
      <Sum lines={lines} at={sweep.at} />
      <Pick name="Filter" value={spot.filter} count={DRAWN} onChange={(v) => pick({ filter: v })} show={(v) => `${model.meta.pick.enc[v] + 1}`} />
      <Moment {...p} />
    </Card>
  );
}

function PiecesCard(p: Props) {
  const { at, model, run, t, onClose } = p;
  const m = model.meta;
  const { piece, place } = run.home(t);
  // The earlier piece starts 35 or 36 moments before this one.
  const second = place < 36 ? { piece: piece - 1, place: place + 35 } : { piece: piece + 1, place: place - 36 };
  const v = (q: { piece: number; place: number }) => run.get('piece')[q.place * m.pieces + q.piece];
  const w = W - 32;
  const show = 5;
  const first = Math.max(0, Math.min(m.pieces - show, piece - 2));
  const start = (k: number) => Math.floor(k / 2) * m.piece + (k % 2 ? 0 : -35);
  const x = (moment: number) => ((moment - start(first)) / (start(first + show - 1) + m.piece - start(first))) * w;
  return (
    <Card {...at} w={W} title="One long row becomes a table" onClose={onClose}>
      <Say>
        An LSTM that reads 1,699 moments in one go has to remember a lot. So the row is cut into {m.pieces} pieces of {m.piece} moments. Each piece becomes one column of a table.
      </Say>
      <svg className="sqo-cut" width={w} height={show * 20 + 8} role="img" aria-label="Pieces that overlap by half">
        {Array.from({ length: show }, (_, k) => (
          <g key={k} data-on={first + k === piece || first + k === second.piece || undefined}>
            <rect x={x(start(first + k)) + 0.5} y={k * 20 + 2} width={x(start(first + k) + m.piece) - x(start(first + k)) - 1} height={16} />
            <text x={x(start(first + k)) + 6} y={k * 20 + 14}>
              piece {first + k + 1}
            </text>
          </g>
        ))}
        <path d={`M${x(t + 0.5)} 0V${show * 20 + 4}`} />
      </svg>
      <Say>The line is moment {(t + 1).toLocaleString('en')}. It falls into two pieces, so its value stands in the table twice:</Say>
      <Sum
        lines={[
          { value: num(v({ piece, place }), 4), name: `piece ${piece + 1}, place ${place + 1}` },
          { value: num(v(second), 4), name: `piece ${second.piece + 1}, place ${second.place + 1}` },
        ]}
      />
      <Moment {...p} />
      <p className="nx-card-foot">After the four steps, the pieces are laid back over each other and added. The values are from channel {m.mainStep + 1}. The first and last pieces are filled up with zeros.</p>
    </Card>
  );
}

function StepCard(p: Props) {
  const { at, model, run, t, spot, pick, onClose } = p;
  const m = model.meta;
  const k = spot.step;
  const across = k % 2 === 1;
  const { piece, place } = run.home(t);
  const s = run.step(k, place, piece);
  const table = useMemo(() => Float32Array.from({ length: m.piece * m.pieces }, (_, i) => run.step(k, Math.floor(i / m.pieces), i % m.pieces).value), [run, k, m]);
  const line = across ? Array.from({ length: m.pieces }, (_, i) => run.step(k, place, i)) : Array.from({ length: m.piece }, (_, i) => run.step(k, i, piece));
  const values = line.map((v) => v.value);
  const top = span(values);
  const lines: Line[] = [
    { value: num(s.before, 3), name: 'came in' },
    { sign: '+', value: num(s.add, 3), name: 'what the LSTM adds' },
    { sign: '=', value: num(s.value, 3), name: `piece ${piece + 1}, place ${place + 1}`, result: true },
  ];
  const sweep = useSweep(lines.length, 900, k);
  const [w, h] = [150, 170];
  return (
    <Card {...at} w={W} title={across ? 'Reading across the pieces' : 'Reading along each piece'} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>
        {across
          ? `The LSTM reads one row: the same place in all ${m.pieces} pieces, forwards and backwards. From one piece to the next is a jump of about 0.07 seconds.`
          : `The LSTM reads one column: the ${m.piece} moments of one piece, forwards and backwards. That is 0.14 seconds of sound.`}
      </Say>
      <div className="sqo-table">
        <div className="sqo-pix" style={{ width: w, height: h }}>
          <Pixels data={table} rows={m.piece} cols={m.pieces} limit={strong(table)} />
          <i style={across ? { left: 0, width: w, top: (place / m.piece) * h - 2, height: h / m.piece + 4 } : { top: 0, height: h, left: (piece / m.pieces) * w - 1, width: w / m.pieces + 2 }} />
        </div>
        <div>
          <Sum lines={lines} at={sweep.at} />
          <Chart series={[{ data: values, color: 'var(--ink)' }]} w={W - 32 - w - 14} h={70} low={-top} high={top} at={across ? piece : place} label={across ? 'This row' : 'This column'} />
          <p className="sqo-card-note">The marked {across ? 'row' : 'column'} as a line.</p>
        </div>
      </div>
      <Pick name="Step" value={k} count={STEPS} onChange={(v) => pick({ step: v })} show={(v) => `${v + 1} of 4`} />
      <Moment {...p} />
      <p className="nx-card-foot">
        This is channel {m.mainStep + 1} of 256. It is the same channel in all four steps. How an LSTM remembers: <a href="#/lstm">LSTM</a>.
      </p>
    </Card>
  );
}
const strong = (a: Float32Array) => Float32Array.from(a, Math.abs).sort()[Math.floor((a.length - 1) * 0.98)] || 1e-6;

function PoolCard(p: Props) {
  const { at, model, run, t, spot, pick, onClose } = p;
  const m = model.meta;
  const b = spot.score;
  const q = useMemo(() => run.pool(b, spot.channel), [run, b, spot.channel]);
  const { low, high } = q.x.reduce((o, v) => ({ low: Math.min(o.low, v), high: Math.max(o.high, v) }), { low: 0, high: 0 });
  // Sort the moments by share, to see how many of them do the work.
  const half = useMemo(() => {
    const s = Float32Array.from(q.shares).sort().reverse();
    let sum = 0;
    let k = 0;
    while (sum < 0.5 && k < s.length) sum += s[k++];
    return k;
  }, [q]);
  return (
    <Card {...at} w={W + 20} title={`${SCORES[b].name}: one number for the whole sound`} onClose={onClose}>
      <Tabs {...p} />
      <Say>First, attention lets every moment look at all others. Then each channel must become one number. A plain average would treat silence and speech alike. Here, large values get larger shares.</Say>
      <Chart series={[{ data: q.x, color: 'var(--ink)' }]} w={W - 12} h={64} low={low} high={high} at={t} label="The channel over time" />
      <Chart series={[{ data: q.shares, color: 'var(--share)' }]} w={W - 12} h={54} low={0} high={Math.max(...q.shares)} at={t} label="The share of every moment" />
      <p className="sqo-card-note">
        Top: the channel over time. Purple: the share of every moment. Half of all weight lies on {half.toLocaleString('en')} of {run.T.toLocaleString('en')} moments.
      </p>
      <Sum
        lines={[
          { value: num(q.x[t], 3), name: `this moment, with a share of ${(q.shares[t] * 100).toFixed(3)}%` },
          { value: num(q.mean, 3), name: 'the plain average would be' },
          { value: num(q.value, 3), name: 'the average with shares', result: true },
        ]}
      />
      <Pick name="Channel" value={spot.channel} count={IN_BRANCH} onChange={(v) => pick({ channel: v })} show={(v) => `${m.pick[`b${b}`][v] + 1}`} />
      <Moment {...p} />
      <p className="nx-card-foot">
        A share is e to the power of {num(m.alpha[b], 2)} × value, divided by the sum over all moments. The number {num(m.alpha[b], 2)} is learned. More about attention: <a href="#/transformer">Transformer</a>.
      </p>
    </Card>
  );
}

function Tabs({ spot, pick }: Props) {
  return (
    <div className="sqo-tabs" role="group" aria-label="Which score">
      {SCORES.map((s, b) => (
        <button key={s.name} type="button" aria-pressed={spot.score === b} onClick={() => pick({ score: b })}>
          {s.name}
        </button>
      ))}
    </div>
  );
}

function ScoreCard(p: Props) {
  const { at, model, run, spot, onClose } = p;
  const b = spot.score;
  const s = run.score(b);
  const r = model.meta.ranges[b];
  const order = s.parts.map((v, k) => ({ v, k })).sort((x, y) => Math.abs(y.v) - Math.abs(x.v));
  const lines: Line[] = [
    { value: num(order[0].v, 3), name: `from number ${order[0].k + 1}` },
    { sign: '+', value: num(order[1].v, 3), name: `from number ${order[1].k + 1}` },
    { sign: '+', value: num(s.raw - s.bias - order[0].v - order[1].v, 3), name: 'from the other 254' },
    { sign: '+', value: num(s.bias, 3), name: 'bias' },
    { sign: '=', value: num(s.raw, 3), name: r ? 'the sum' : 'this is the score, in dB', result: true },
    ...(r
      ? [
          { value: pct(s.share), name: `σ(${num(s.raw, 2)}): the place in the range` },
          { value: num(s.value, 3), name: b ? `${num(r[0], 0)} + ${num(r[1] - r[0], 2)} × ${num(s.share, 3)}` : 'this is the score', result: true },
        ]
      : []),
  ];
  const sweep = useSweep(lines.length, 800, b);
  return (
    <Card {...at} w={W} title={`The last sum for ${SCORES[b].name}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Tabs {...p} />
      <Say>
        {b === 0
          ? 'STOI says how well the words can be understood. 0 is nothing, 1 is everything.'
          : b === 1
            ? 'PESQ was made to judge telephone lines. 1 is bad and about 4.6 is as good as the original.'
            : 'SI-SDR compares the energy of the wanted voice with the energy of everything else. It has no upper limit.'}
      </Say>
      <Sum lines={lines} at={sweep.at} />
      <p className="nx-card-foot">Each of the 256 numbers is multiplied by a learned weight. {r ? 'The curve σ keeps the answer inside the range of the score.' : 'Here nothing limits the answer.'}</p>
    </Card>
  );
}

function TruthCard(p: Props) {
  const { at, model, run, spot, noise, onClose } = p;
  const m = model.meta;
  const b = spot.score;
  const s = SCORES[b];
  const rows = m.levels.map((l) => ({ l, one: m.runs.find((r) => r.id === runId(noise, l))!, two: m.other.find((r) => r.id === runId(noise, l))! }));
  return (
    <Card {...at} w={W + 40} title={b === 2 ? 'The guess and the truth' : `${s.name} at every noise level`} onClose={onClose}>
      <Tabs {...p} />
      <Levels meta={m} noise={noise} score={b} level={run.info.level} w={W + 8} h={110} />
      <table className="sqo-compare">
        <thead>
          <tr>
            <th scope="col">voice over noise</th>
            {b === 2 && <th scope="col">true</th>}
            <th scope="col">guess</th>
            <th scope="col">guess, another recording</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ l, one, two }) => (
            <tr key={String(l)} data-on={l === run.info.level || undefined}>
              <th scope="row">{levelName(l)}</th>
              {b === 2 && <td>{one.true === null ? 'no limit' : num(one.true, 1)}</td>}
              <td>{num(one.scores[b], s.digits)}</td>
              <td>{num(two.scores[b], s.digits)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="sqo-card-note">
        {b < 2
          ? `These are guesses only. To calculate the real ${s.name}, one needs a program that we did not use here, so we cannot say how close they are.`
          : noise === 'voice'
            ? 'With a second person, the model does not know whose voice counts. When the added voice is louder, the guess is far off.'
            : `Without noise, the other recording gets only ${num(rows[0].two.scores[2], 1)} dB, less than with a little hiss. We did not find out why.`}
      </p>
      <p className="nx-card-foot">The noise is {NOISE.find((n) => n.value === noise)!.label.toLowerCase()}. Two recordings are too few to judge the model. They show how it behaves here.</p>
    </Card>
  );
}
