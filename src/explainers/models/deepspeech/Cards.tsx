import { useState } from 'react';
import type { Pack } from '../../engine/pack';
import { topK } from '../../engine/math';
import { Card, useSweep } from '../../net';
import { Grid, num, pct } from '../../ui';
import { Pager, Picks, Terms } from '../wav2vec2/kit';
import { Reading } from '../wav2vec2/Cards';
import { readScores } from '../wav2vec2/ctc';
import { letterName, letterSign } from '../wav2letter/data';
import { at, denseSum, letterSum, rnnSum, type Dense, type Direction, type Meta } from './data';
import './ds.css';

type Base = { x: number; y: number; m: Meta; model: Pack<Meta>; clip: Pack<unknown>; t: number; onClose: () => void };
export const clock = (t: number) => `${(t * 0.02).toFixed(2)} s`;
const biggest = (parts: Float32Array, n: number) => topK(parts.map(Math.abs), n).map((o) => o.index);
const sumOf = (parts: Float32Array, some: number[]) => some.reduce((a, i) => a + parts[i], 0);
const all = (parts: Float32Array) => parts.reduce((a, v) => a + v, 0);

/** The first layer: nine frames at once. */
export function FirstCard({ x, y, m, model, clip, t, row, onRow, onClose }: Base & { row: number; onRow: (r: number) => void }) {
  const unit = m.keep.fc1[row];
  const s = denseSum(m, model, clip, 'fc1', unit, t);
  const frames = 2 * m.side + 1;
  return (
    <Card x={x} y={y} w={560} title={`Layer 1, number ${unit}, at ${clock(t)}`} onClose={onClose} foot="All 360 values are multiplied by their weights and added. This is the only layer that sees its neighbours. Layers 2 and 3 work on one step at a time.">
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${unit} of ${m.hidden}`} value={row} count={10} onChange={onRow} />
      </p>
      <p className="w2-cap">9 frames × 40 pitches, one row per frame, the chosen one in the middle</p>
      <Grid data={s.x} rows={frames} cols={m.mels} label="Nine frames of sound, low pitch on the left" />
      <p className="w2-cap" style={{ marginTop: 6 }}>
        × the weights of this number
      </p>
      <Grid data={s.weights} rows={frames} cols={m.mels} scale="weight" label="The weights, one row per frame" />
      <p className="w2-calc">
        360 products added = {num(all(s.parts))}, bias {num(s.bias)}, together {num(s.sum)}
        <br />
        cut to stay between 0 and 20 = <mark>{num(s.out)}</mark>
      </p>
    </Card>
  );
}

/** Layers 2, 3 and 5: all 256 numbers of the same step. */
export function DenseCard({ x, y, m, model, clip, t, name, row, onRow, onClose }: Base & { name: Exclude<Dense, 'fc1'>; row: number; onRow: (r: number) => void }) {
  const unit = m.keep[name][row];
  const s = denseSum(m, model, clip, name, unit, t);
  const top = biggest(s.parts, 4);
  return (
    <Card x={x} y={y} w={520} title={`Layer ${name === 'fc4' ? 5 : name === 'fc2' ? 2 : 3}, number ${unit}, at ${clock(t)}`} onClose={onClose} foot={name === 'fc4' ? 'This layer mixes what both directions found. After the cut nothing is below 0 or above 20.' : 'Each number looks at all 256 numbers of the same step. After the cut nothing is below 0 or above 20.'}>
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${unit} of ${m.hidden}`} value={row} count={10} onChange={onRow} />
      </p>
      <Terms
        label="The sum of this number"
        terms={[
          ...top.map((i) => ({ name: `Number ${i}`, how: `${num(s.x[i])} × ${num(s.weights[i])}`, value: s.parts[i] })),
          { name: `Other ${m.hidden - 4}`, value: all(s.parts) - sumOf(s.parts, top) },
          { name: 'Bias', value: s.bias },
          { name: '= sum', value: s.sum, strong: true },
          { name: 'Cut 0 to 20', value: s.out, strong: true },
        ]}
      />
    </Card>
  );
}

/** One step of reading, in one direction. */
export function RnnCard({ x, y, m, model, clip, t, way, row, onRow, onWay, onT, onClose }: Base & { way: Direction; row: number; onRow: (r: number) => void; onWay: (w: Direction) => void; onT: (t: number) => void }) {
  const T = clip.get(way).shape[0];
  const forward = way === 'forward';
  // Walk through the steps around the chosen one, in the reading direction.
  const start = Math.max(0, Math.min(T - 16, t - 8));
  const [home, setHome] = useState(start);
  const sweep = useSweep(16, 700, `${way}-${home}`);
  const [held, setHeld] = useState(true);
  const now = held ? t : forward ? home + sweep.at : home + 15 - sweep.at;
  const unit = m.keep.rnn[row];
  const s = rnnSum(model, clip, way, unit, now);
  return (
    <Card
      x={x}
      y={y}
      w={560}
      title={`Reading ${way}, at ${clock(now)}`}
      onClose={onClose}
      playing={!held && sweep.playing}
      onPlay={() => {
        if (held) {
          setHome(start);
          sweep.set(0);
          setHeld(false);
          if (!sweep.playing) sweep.toggle();
        } else sweep.toggle();
      }}
      foot={`The same weights are used at every step. ${forward ? 'Forward' : 'Backward'} reading starts at the ${forward ? 'beginning' : 'end'}, so its memory at this step holds only what came ${forward ? 'before' : 'after'}.`}
    >
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${unit}`} value={row} count={10} onChange={onRow} />
        <Pager plain name="Step" text={`Step at ${clock(now)}`} value={now} count={T} onChange={(v) => { setHeld(true); onT(v); }} />
        <button type="button" className="w2-open" onClick={() => onWay(forward ? 'backward' : 'forward')}>
          Read {forward ? 'backward' : 'forward'}
        </button>
      </p>
      <p className="w2-cap">
        Its memory: 256 numbers from {s.from < 0 || s.from >= T ? 'nowhere yet, all 0' : `the step ${forward ? 'before' : 'after'}, ${clock(s.from)}`}
      </p>
      <Grid data={s.memory} rows={8} cols={32} limit={8} label="The memory" />
      <div style={{ marginTop: 8 }}>
        <Terms
          label="The new value"
          terms={[
            { name: 'New sound', how: '256 numbers × weights', value: s.heard },
            { name: '+ memory', how: '256 numbers × weights', value: s.kept },
            { name: '+ bias', value: s.bias },
            { name: '= sum', value: s.sum, strong: true },
            { name: 'After ReLU', how: 'never below 0', value: s.out, strong: true },
          ]}
        />
      </div>
      <p className="w2-cap" style={{ marginTop: 6 }}>
        The new memory, passed on to {forward ? (now + 1 < T ? clock(now + 1) : 'nobody, this is the end') : now > 0 ? clock(now - 1) : 'nobody, this is the start'}
      </p>
      <Grid data={at(clip, way, now)} rows={8} cols={32} limit={8} label="The new memory" />
    </Card>
  );
}

/** Forward plus backward. */
export function SumCard({ x, y, m, clip, t, row, onRow, onClose }: Omit<Base, 'model'> & { row: number; onRow: (r: number) => void }) {
  const unit = m.keep.rnn[row];
  const f = at(clip, 'forward', t)[unit];
  const b = at(clip, 'backward', t)[unit];
  return (
    <Card x={x} y={y} w={352} title={`They meet at ${clock(t)}`} onClose={onClose} foot="Now this step knows what came before it and what comes after it. The two are simply added, number by number.">
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${unit} of ${m.hidden}`} value={row} count={10} onChange={onRow} />
      </p>
      <Terms
        label="Forward plus backward"
        terms={[
          { name: 'Forward', how: 'the past', value: f },
          { name: '+ backward', how: 'the future', value: b },
          { name: '= sum', value: f + b, strong: true },
        ]}
      />
    </Card>
  );
}

export function LetterCard({ x, y, m, model, clip, t, onT, onClose }: { x: number; y: number; m: Pick<Meta, 'chars' | 'hidden'>; model: Pack<unknown>; clip: Pack<unknown>; t: number; onT: (t: number) => void; onClose: () => void }) {
  const L = m.chars.length;
  const row = at(clip, 'scores', t);
  const { shares } = readScores(row, L);
  const top = topK(shares, 5);
  const [chosen, setChosen] = useState<number | null>(null);
  const letter = chosen ?? top[0].index;
  const s = letterSum(model, clip, letter, t);
  const most = biggest(s.parts, 3);
  const total = row.reduce((a, v) => a + Math.exp(v), 0);
  return (
    <Card x={x} y={y} w={572} title={`Which letter at ${clock(t)}?`} onClose={onClose} foot={`Each of the ${L} answers has its own ${m.hidden} weights. The blank means “nothing new”.`}>
      <p className="w2-pick">
        <Pager plain name="Step" value={t} count={clip.get('scores').shape[0]} onChange={onT} />
      </p>
      <div className="w2-two" style={{ gridTemplateColumns: 'minmax(0, 1.5fr) minmax(0, 1fr)' }}>
        <div>
          <h3>What each part adds to “{letterName(m.chars[letter])}”</h3>
          <Terms
            label={`The score for ${letterName(m.chars[letter])}`}
            terms={[
              ...most.map((i) => ({ name: `Number ${i}`, how: `${num(s.x[i])} × ${num(s.weights[i])}`, value: s.parts[i] })),
              { name: `Other ${m.hidden - 3}`, value: all(s.parts) - sumOf(s.parts, most) },
              { name: 'Bias', value: s.bias },
              { name: '= score', value: row[letter], strong: true },
            ]}
          />
        </div>
        <div>
          <h3>Best five answers</h3>
          <Picks label="Letters" value={letter} onPick={setChosen} items={top.map((o) => ({ id: o.index, name: letterSign(m.chars[o.index]), share: o.value }))} />
          <p className="w2-calc">
            e^{num(row[letter])} ÷ {total > 1e5 ? total.toExponential(2) : num(total, 1)}
            <br />= <mark>{pct(shares[letter])}</mark>
          </p>
        </div>
      </div>
    </Card>
  );
}

export interface WayInfo {
  id: string;
  name: string;
  why: string;
}
export const WAYS: WayInfo[] = [
  { id: 'both', name: 'Both directions', why: 'The normal model: every step knows what came before and what comes after.' },
  { id: 'forward', name: 'Only forward', why: 'The backward half is set to 0. A step only knows what came before it.' },
  { id: 'backward', name: 'Only backward', why: 'The forward half is set to 0. A step only knows what comes after it.' },
  { id: 'none', name: 'No memory at all', why: 'Both directions work, but forget everything at every step. Only the 9 frames of the first layer are left.' },
];
/** The same recording read by the model with a part changed. The first row is the normal model. */
export function WayCard({ x, y, title, foot, said, texts, ways, way, onWay, onClose }: { x: number; y: number; title: string; foot: string; said: string; texts: Record<string, string>; ways: WayInfo[]; way: string; onWay: (w: string) => void; onClose: () => void }) {
  return (
    <Card x={x} y={y} w={560} title={title} onClose={onClose} foot={foot}>
      <div className="ds-ways">
        {ways.map((w) => (
          <Row key={w.id} on={w.id === way} name={w.name} onClick={() => onWay(w.id)}>
            {texts[w.id] ? <Reading text={texts[w.id]} normal={said} /> : <span style={{ opacity: 0.6 }}>nothing</span>}
          </Row>
        ))}
      </div>
      <p style={{ marginTop: 10 }}>{ways.find((w) => w.id === way)?.why}</p>
      <p className="w2-cap" style={{ marginTop: 4 }}>
        Really said: {said}. Red is not a word that was said. The board shows the letters of the chosen row.
      </p>
    </Card>
  );
}
function Row({ on, name, onClick, children }: { on: boolean; name: string; onClick: () => void; children: React.ReactNode }) {
  return (
    <>
      <button type="button" className="w2-open" data-on={on || undefined} aria-pressed={on} onClick={onClick}>
        {name}
      </button>
      <span className="w2-text" style={{ fontSize: 15, whiteSpace: 'normal', alignSelf: 'center' }}>
        {children}
      </span>
    </>
  );
}
