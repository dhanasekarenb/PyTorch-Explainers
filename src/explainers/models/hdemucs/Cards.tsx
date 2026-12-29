import { useMemo, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { num, pct } from '../../ui';
import { PlayButton, siSdr, type Clip } from '../tacotron2/sound';
import { Chart, Pick, Sum, type Line } from '../tacotron2/sound/kit';
import { DRAWN, isWave, type ModelMeta, type Run } from './data';
import { STEMS, nameOf } from './Page';

export type Part = 'spec' | 'layer' | 'join' | 'listen' | 'up' | 'add' | 'share' | 'total';
export interface Spot {
  /** The layers that the two layer cards are about, by the names in data.ts. */
  layer: string;
  up: string;
  stem: number;
  channel: number;
  head: number;
  bin: number;
}
const W = 400;
export const CARD: Record<'spec' | 'join' | 'listen' | 'add' | 'share' | 'total', { x: number; y: number }> = {
  spec: { x: 170, y: 90 },
  join: { x: 556, y: 110 },
  listen: { x: 556, y: 110 },
  add: { x: 484, y: 60 },
  share: { x: 480, y: 60 },
  total: { x: 480, y: 70 },
};

interface Props {
  part: Part;
  at: { x: number; y: number };
  model: Pack<ModelMeta>;
  run: Run;
  t: number;
  setFrame: (t: number) => void;
  spot: Spot;
  pick: (s: Partial<Spot>) => void;
  /** The song, four parts, and what the spectrogram branch gives to each part in the normal run. */
  waves: Float32Array[];
  clips: Clip[];
  parts: Array<{ spec: Float32Array; wave: Float32Array }> | null;
  onClose: () => void;
}
export function PartCard(p: Props) {
  switch (p.part) {
    case 'spec':
      return <SpecCard {...p} />;
    case 'layer':
      return <LayerCard {...p} />;
    case 'join':
      return <JoinCard {...p} />;
    case 'listen':
      return <ListenCard {...p} />;
    case 'up':
      return <UpCard {...p} />;
    case 'add':
      return <AddCard {...p} />;
    case 'share':
      return <ShareCard {...p} />;
    case 'total':
      return <TotalCard {...p} />;
  }
}

const Say = ({ children }: { children: ReactNode }) => <p className="hd-card-text">{children}</p>;
const Moment = ({ run, model, t, setFrame }: Props) => <Pick name="Moment" value={t} count={run.T} onChange={setFrame} show={(v) => `${(((v + 0.5) * model.meta.hop) / model.meta.rate).toFixed(2)} s`} />;
const whole = (n: number) => n.toLocaleString('en');
function span(a: ArrayLike<number>) {
  let top = 1e-6;
  for (let i = 0; i < a.length; i++) top = Math.max(top, Math.abs(a[i]));
  return { low: -top, high: top };
}

function SpecCard(p: Props) {
  const { at, model, t, spot, pick, onClose } = p;
  const m = model.meta;
  const { data, shape } = model.get('pairs');
  const [, bins, T] = shape;
  const re = data[spot.bin * T + t];
  const im = data[(bins + spot.bin) * T + t];
  const size = Float32Array.from({ length: T }, (_, i) => Math.hypot(data[spot.bin * T + i], data[(bins + spot.bin) * T + i]));
  const hz = (b: number) => (m.bins[b] * m.rate) / 4096;
  return (
    <Card {...at} w={W} title={`How strong is ${whole(Math.round(hz(spot.bin)))} Hz?`} onClose={onClose}>
      <Say>A window of 4,096 samples, 93 thousandths of a second, moves over the song in steps of {whole(m.hop)}. In every window, each pitch gets two numbers: how well a cosine and a sine of that pitch fit. This is the left ear.</Say>
      <Sum
        lines={[
          { value: num(re, 3), name: 'fit of the cosine' },
          { value: num(im, 3), name: 'fit of the sine' },
          { sign: '√', value: num(Math.hypot(re, im), 3), name: '√(cosine² + sine²): how strong it is', result: true },
        ]}
      />
      <Chart series={[{ data: size, color: 'var(--pos)' }]} w={W - 32} h={70} low={0} high={span(size).high} at={t} label="Strength of this pitch over time" />
      <Pick name="Pitch" value={spot.bin} count={bins} onChange={(v) => pick({ bin: v })} show={(v) => `${whole(Math.round(hz(v)))} Hz`} />
      <Moment {...p} />
      <p className="nx-card-foot">The model does not get the strength. It gets both numbers for both ears: 4 pictures of 2,048 rows. The picture on the board shows the strength.</p>
    </Card>
  );
}

const DOWN = ['f0', 'f1', 'f2', 'f3', 'f5', 'w0', 'w1', 'w2', 'w3'];
function LayerCard(p: Props) {
  const { at, model, run, t, spot, pick, onClose } = p;
  const m = model.meta;
  const n = spot.layer;
  const c = run.conv(n, t);
  const g = run.gate(n, t);
  const time = isWave(n) || n === 'f5';
  const order = c.parts.map((v, k) => ({ v, k })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const count = c.parts.length;
  const unit = time ? 'step' : 'pitch row';
  const lines: Line[] = [
    { value: num(order[0].v, 3), name: `from ${unit} ${order[0].k + 1} under the filter` },
    { sign: '+', value: num(order[1].v, 3), name: `from ${unit} ${order[1].k + 1}` },
    { sign: '+', value: num(c.value - c.bias - order[0].v - order[1].v, 3), name: `from the other ${count - 2} ${unit}s` },
    { sign: '+', value: num(c.bias, 3), name: 'bias' },
    { sign: '=', value: num(c.value, 3), name: 'after the filter', result: true },
  ];
  const sweep = useSweep(lines.length, 800, n);
  const shape = m.shapes[n];
  return (
    <Card {...at} w={W} title={nameOf(n)} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>
        {n === 'f5'
          ? 'After the meeting point there is one common layer. Its filter covers 4 steps of time and moves on by 2.'
          : time
            ? 'The filter covers 8 neighbouring steps of time and moves on by 4. So the next layer has a quarter of the steps.'
            : 'The filter covers 8 neighbouring pitch rows and moves on by 4. So the next layer has a quarter of the rows.'}{' '}
        This is channel {m.row[n][0] + 1} of {whole(shape[0])}.
      </Say>
      <Sum lines={lines} at={sweep.at} />
      <p className="hd-card-note">Then two small inner layers look along time. At the end, one number decides how much of another one may pass (GLU):</p>
      <Sum
        lines={[
          { value: num(g.value, 3), name: 'the value' },
          { sign: '×', value: pct(g.open), name: `gate: σ(${num(g.score, 2)})` },
          { sign: '=', value: num(g.out, 3), name: 'goes to the next layer', result: true },
        ]}
      />
      <Pick name="Layer" value={DOWN.indexOf(n)} count={DOWN.length} onChange={(v) => pick({ layer: DOWN[v] })} show={(v) => `${['f5'].includes(DOWN[v]) ? 'both' : isWave(DOWN[v]) ? 'wave' : 'spectrogram'} ${Number(DOWN[v][1]) + 1}`} />
      <Moment {...p} />
      {n === 'f0' && <p className="nx-card-foot">After this first layer, a learned number is added for each pitch row (here {num(m.emb, 3)}), so that the model knows high from low.</p>}
    </Card>
  );
}

function JoinCard(p: Props) {
  const { at, model, run, t, spot, pick, onClose } = p;
  const s = run.join(spot.channel, t);
  const line = (f: 'spec' | 'wave' | 'value') => Float32Array.from({ length: run.T }, (_, i) => run.join(spot.channel, i)[f]);
  const [a, b] = [line('spec'), line('wave')];
  const top = Math.max(span(a).high, span(b).high);
  const lines: Line[] = [
    { value: num(s.spec, 3), name: 'from the spectrogram branch' },
    { sign: '+', value: num(s.wave, 3), name: 'from the wave branch' },
    { sign: '=', value: num(s.value, 3), name: `channel ${model.meta.pick.f4[spot.channel] + 1} of 768`, result: true },
  ];
  const sweep = useSweep(lines.length, 900, spot.channel);
  return (
    <Card {...at} w={W} title="The branches meet" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>One last filter takes the 8 pitch rows that are left and makes a single one. On the wave side, one last filter brings the steps down to {run.T}. Now both have 768 channels and {run.T} steps, so they fit.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Chart
        series={[
          { data: a, color: 'var(--ink)' },
          { data: b, color: 'var(--share)' },
        ]}
        w={W - 32}
        h={90}
        low={-top}
        high={top}
        at={t}
        label="Both sides over time"
      />
      <p className="hd-card-note">Purple: the wave branch. The other line: the spectrogram branch.</p>
      <Pick name="Channel" value={spot.channel} count={DRAWN} onChange={(v) => pick({ channel: v })} show={(v) => `${model.meta.pick.f4[v] + 1}`} />
      <Moment {...p} />
    </Card>
  );
}

function ListenCard(p: Props) {
  const { at, model, run, t, spot, pick, onClose } = p;
  const m = model.meta;
  const shares = useMemo(() => run.listen(spot.head, t), [run, spot.head, t]);
  const best = Array.from(shares, (v, i) => ({ v, i }))
    .sort((a, b) => b.v - a.v)
    .slice(0, 4);
  const far = (i: number) => ((i - t) * m.hop) / m.rate;
  return (
    <Card {...at} w={W + 20} title="Where this moment listens" onClose={onClose}>
      <Say>
        Each moment shares 100% of its attention over all other moments, never on itself. There are {m.heads} heads, which can listen in different places.
      </Say>
      <Chart series={[{ data: shares, color: 'var(--share)' }]} w={W - 12} h={100} low={0} high={Math.max(...shares) * 1.08} at={t} label="The share of every moment" />
      <div className="hd-ends">
        <i>start</i>
        <i>the dot is this moment</i>
        <i>end</i>
      </div>
      <Sum lines={best.map((b, i) => ({ sign: i ? '+' : '', value: pct(b.v), name: `${Math.abs(far(b.i)).toFixed(2)} s ${far(b.i) < 0 ? 'earlier' : 'later'}` })).concat([{ sign: '+', value: pct(Math.max(0, 1 - best.reduce((s, b) => s + b.v, 0))), name: `all other ${run.T - 5} moments` }])} />
      <Pick name="Head" value={spot.head} count={m.heads} onChange={(v) => pick({ head: v })} />
      <Moment {...p} />
      <p className="nx-card-foot">
        Just before this, an <a href="/lstm/">LSTM</a> reads the piece in both directions. This is the first of four places in the model with such a pair. More about attention: <a href="/transformer/">Transformer</a>.
      </p>
    </Card>
  );
}

const UP = ['F5', 'F4', 'F3', 'F2', 'F1', 'W3', 'W2', 'W1'];
function UpCard(p: Props) {
  const { at, model, run, t, spot, pick, onClose } = p;
  const m = model.meta;
  const n = spot.up;
  const s = run.meet(n, t);
  const g = run.gate(n, t);
  const lines: Line[] = [
    { value: num(s.below, 3), name: n === 'F5' ? 'the way up starts with zeros' : 'comes up from the layer before' },
    { sign: '+', value: num(s.saved, 3), name: 'was saved on the way down' },
    { sign: '=', value: num(s.value, 3), name: 'goes into this layer', result: true },
    { value: num(g.value, 3), name: 'after a filter over the neighbours' },
    { sign: '×', value: pct(g.open), name: `gate: σ(${num(g.score, 2)})` },
    { sign: '=', value: num(g.out, 3), name: 'ready to be made larger', result: true },
  ];
  const sweep = useSweep(lines.length, 800, n);
  const shape = m.shapes[n];
  return (
    <Card {...at} w={W} title={nameOf(n)} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>The layer adds the saved values, mixes them, and then draws each number out over several {isWave(n) || n === 'F5' ? 'steps of time' : 'pitch rows'}. It gives {shape.map(whole).join(' × ')} numbers.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Pick name="Layer" value={UP.indexOf(n)} count={UP.length} onChange={(v) => pick({ up: UP[v] })} show={(v) => `${UP[v] === 'F5' ? 'both' : isWave(UP[v]) ? 'wave' : 'spectrogram'} ${6 - Number(UP[v][1])}`} />
      <Moment {...p} />
      <p className="nx-card-foot">
        A network with this shape and these shortcuts is called a U-Net. The numbers are from channel {m.row[n][0] + 1}, the one that moves the most among the saved ones.
      </p>
    </Card>
  );
}

function StemTabs({ spot, pick }: Props) {
  return (
    <div className="hd-tabs" role="group" aria-label="Which part">
      {STEMS.map((n, s) => (
        <button key={n} type="button" aria-pressed={spot.stem === s} onClick={() => pick({ stem: s })}>
          {n}
        </button>
      ))}
    </div>
  );
}

function AddCard(p: Props) {
  const { at, model, run, t, spot, waves, clips, parts, onClose } = p;
  const s = spot.stem;
  const share = run.info.share[s];
  const i = Math.round((t + 0.5) * (model.meta.hop / 2));
  const from = Math.max(0, Math.min(waves[0].length - 220, i - 110));
  const cut = (w: Float32Array) => w.subarray(from, from + 220);
  const all = cut(waves[1 + s]);
  const top = parts ? Math.max(span(cut(parts[s].spec)).high, span(cut(parts[s].wave)).high, span(all).high) : span(all).high;
  return (
    <Card {...at} w={W + 20} title={`${STEMS[s]}: two answers, added`} onClose={onClose}>
      <StemTabs {...p} />
      {parts ? (
        <>
          <Sum
            lines={[
              { value: num(parts[s].spec[i], 4), name: 'from the spectrogram branch' },
              { sign: '+', value: num(parts[s].wave[i], 4), name: 'from the wave branch' },
              { sign: '=', value: num(waves[1 + s][i], 4), name: `sample ${whole(i)} of the ${STEMS[s].toLowerCase()}`, result: true },
            ]}
          />
          <Chart
            series={[
              { data: cut(parts[s].spec), color: 'var(--control)' },
              { data: cut(parts[s].wave), color: 'var(--share)' },
              { data: all, color: 'var(--ink)' },
            ]}
            w={W - 12}
            h={110}
            low={-top}
            high={top}
            at={i - from}
            label="The two answers and their sum, over a hundredth of a second"
          />
          <p className="hd-card-note">Grey: spectrogram branch. Purple: wave branch. The third line is the sum. This is a hundredth of a second.</p>
        </>
      ) : (
        <Say>In this run, one branch heard silence. The separate waves are saved only for the normal run.</Say>
      )}
      <Say>
        Of this part’s energy, <b>{pct(1 - share)}</b> comes from the spectrogram branch and <b>{pct(share)}</b> from the wave branch.
      </Say>
      <Moment {...p} />
      <div className="hd-play">
        <PlayButton clip={clips[1 + s]} name={STEMS[s].toLowerCase()}>
          {STEMS[s]}
        </PlayButton>
        {parts && (
          <PlayButton clip={clips[5 + s]} name="only what the spectrogram branch gives">
            Spectrogram branch only
          </PlayButton>
        )}
      </div>
    </Card>
  );
}

function ShareCard(p: Props) {
  const { at, model, run, spot, clips, onClose } = p;
  const [normal, a, b] = (['normal', 'nowave', 'nospec'] as const).map((id) => model.meta.runs.find((r) => r.id === id)!);
  const s = spot.stem;
  const now = run.info;
  return (
    <Card {...at} w={W + 40} title={run.id === 'normal' ? 'The branches share the work' : run.id === 'nowave' ? 'The wave branch hears silence' : 'The spectrogram branch hears silence'} onClose={onClose}>
      <StemTabs {...p} />
      <table className="hd-compare">
        <thead>
          <tr>
            <td />
            <th scope="col">normal</th>
            <th scope="col">wave in silence</th>
            <th scope="col">spectrogram in silence</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Loudness (RMS)</th>
            {[normal, a, b].map((r) => (
              <td key={r.id} data-on={r === now || undefined}>
                {num(r.loud[s], 4)}
              </td>
            ))}
          </tr>
          <tr>
            <th scope="row">Like the normal answer</th>
            {[normal, a, b].map((r) => (
              <td key={r.id} data-on={r === now || undefined}>
                {r.like[s] === null ? 'the same' : `${num(r.like[s]!, 1)} dB`}
              </td>
            ))}
          </tr>
          <tr>
            <th scope="row">From the wave branch</th>
            {[normal, a, b].map((r) => (
              <td key={r.id} data-on={r === now || undefined}>
                {pct(r.share[s])}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
      <p className="hd-card-note">
        The second row compares with the normal answer of the model, not with the real instrument: we do not have the separate recordings. 0 dB means half the same, half different. 10 dB means ten times more of the same.
      </p>
      <PlayButton clip={clips[1 + s]} name={`${STEMS[s].toLowerCase()} from this run`}>
        Play the {STEMS[s].toLowerCase()} of this run
      </PlayButton>
      <p className="nx-card-foot">Silence is something the model never met in only one branch. So this shows what each branch carries here, not how good a model with one branch could be.</p>
    </Card>
  );
}

function TotalCard(p: Props) {
  const { at, model, run, t, waves, onClose } = p;
  const i = Math.round((t + 0.5) * (model.meta.hop / 2));
  const four = [1, 2, 3, 4].map((k) => waves[k][i]);
  const sum = four.reduce((a, v) => a + v, 0);
  const db = useMemo(() => siSdr(Float32Array.from(waves[0], (_, k) => waves[1][k] + waves[2][k] + waves[3][k] + waves[4][k]), waves[0]), [waves]);
  const lines: Line[] = [
    ...four.map((v, k) => ({ sign: k ? '+' : '', value: num(v, 4), name: STEMS[k].toLowerCase() })),
    { sign: '=', value: num(sum, 4), name: 'all four parts', result: true },
    { value: num(waves[0][i], 4), name: 'the song at this sample' },
  ];
  const sweep = useSweep(lines.length, 800, run.id);
  return (
    <Card {...at} w={W} title="Four parts against the song" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>Each part is a guess of its own. Nothing in the model makes the four add up to the song.</Say>
      <Sum lines={lines} at={sweep.at} />
      <p className="hd-card-note">
        Over the whole piece, the sum matches the song at <b>{num(db, 1)} dB</b>. {db > 20 ? `The difference holds about 1 part in ${whole(Math.round(10 ** (db / 10) / 100) * 100)} of the energy.` : 'In this run, large pieces of the song are missing.'}
      </p>
      <Moment {...p} />
    </Card>
  );
}
