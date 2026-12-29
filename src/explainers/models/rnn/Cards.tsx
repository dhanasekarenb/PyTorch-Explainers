import { useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { linear, softmax, topK } from '../../engine/math';
import { Card, Neuron, useSweep } from '../../net';
import { num, pct } from '../../ui';
import { moved, pushes, weights, type RnnMeta, type RnnStep, type Swaps } from './rnn';

export type PartId = 'letter' | 'old' | 'mem' | 'score' | 'new';
export const PART: Record<PartId, string> = {
  letter: 'Letter × weights',
  old: 'Last memory',
  mem: 'Last memory × weights',
  score: 'Add up',
  new: 'New memory',
};
export const show = (c: string) => (c === ' ' ? 'space' : c === '\n' ? 'end' : c);
const quoted = (c: string) => (c === ' ' ? 'the space' : `“${c}”`);

type Line = { sign?: string; value: string; name: string; result?: boolean };

/** A sum that appears one line at a time. */
function Sum({ lines, at }: { lines: Line[]; at: number }) {
  return (
    <table className="rnn-sum">
      <tbody>
        {lines.map((l, i) => (
          <tr key={i} data-off={i > at || undefined} data-result={l.result || undefined}>
            <td>{l.sign}</td>
            <td>{l.value}</td>
            <th scope="row">{l.name}</th>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Tanh({ x }: { x: number }) {
  const end = Math.max(6, Math.ceil(Math.abs(x)));
  const px = (v: number) => ((v + end) / (2 * end)) * 300;
  const py = (v: number) => 40 - v * 32;
  const d = Array.from({ length: 101 }, (_, i) => (i / 50 - 1) * end).map((v, i) => `${i ? 'L' : 'M'}${px(v)} ${py(Math.tanh(v))}`).join('');
  return (
    <svg className="rnn-curve" viewBox="0 0 308 92" aria-hidden="true">
      <path d="M0 40H300M150 8V72" className="rnn-axis" />
      <path d={d} style={{ stroke: 'var(--r-mem)' }} className="rnn-curve-line" />
      <path d={`M${px(x)} 72V${py(Math.tanh(x))}`} className="rnn-drop" />
      <circle cx={px(x)} cy={py(Math.tanh(x))} r="5" />
      <text x="0" y="88">−{end}</text>
      <text x="146" y="88">0</text>
      <text x="300" y="88" textAnchor="end">{end}</text>
    </svg>
  );
}

/** One value per letter, as a line over the text. */
function OverText({ values, top, low = 0, at, names, label, rule }: { values: number[]; top: number; low?: number; at: number; names: string[]; label: string; rule?: number }) {
  const x = (i: number) => (values.length < 2 ? 150 : 6 + (i / (values.length - 1)) * 294);
  const y = (n: number) => 76 - ((n - low) / (top - low)) * 68;
  return (
    <svg className="rnn-curve" viewBox="0 0 308 96" role="img" aria-label={`${label}: ${values.map((n) => num(n)).join(', ')}`}>
      <path d={`M0 ${y(0)}H306`} className="rnn-axis" />
      {rule !== undefined && <path d={`M0 ${y(rule)}H306`} className="rnn-drop" />}
      <polyline points={values.map((n, i) => `${x(i)},${y(n)}`).join(' ')} className="rnn-curve-line" style={{ stroke: 'var(--ink)' }} />
      <circle cx={x(at)} cy={y(values[at])} r="5" />
      {values.map((_, i) => (
        <text key={i} x={x(i)} y="93" textAnchor="middle" data-on={i === at || undefined}>
          {i === 0 ? '|' : names[i] === 'space' ? '␣' : names[i]}
        </text>
      ))}
    </svg>
  );
}

/** Many numbers times many weights: every product, one by one, with the running total. */
function Products({ a, w, cols, at, aName, total }: { a: Float32Array; w: Float32Array; cols: number; at: number; aName: string; total: string }) {
  const p = a.map((v, i) => v * w[i]);
  const rows = a.length / cols;
  const win = { row: Math.floor(at / cols), col: at % cols };
  let sum = 0;
  for (let i = 0; i <= at; i++) sum += p[i];
  const done = at === a.length - 1;
  const pic = (data: Float32Array, name: string, scale: 'signed' | 'weight', upTo?: number) => (
    <div>
      <Neuron x={0} y={0} size={92} data={data} rows={rows} cols={cols} scale={scale} upTo={upTo} window={win} label={name} />
      {name}
    </div>
  );
  return (
    <>
      <div className="rnn-times">
        {pic(a, aName, 'signed')}
        {pic(w, '× weights', 'weight')}
        {pic(p, '= products', 'signed', at + 1)}
      </div>
      <p className="rnn-line">
        {num(a[at])} × {num(w[at])} = {num(p[at])}
        <small>
          product {at + 1} of {a.length}
        </small>
      </p>
      <p className="rnn-line">
        {num(sum, 3)}
        <small>{done ? total : 'total so far'}</small>
      </p>
    </>
  );
}

export function PartCard({ id, x, pack, steps, step, k, names, onCell, onClose }: {
  id: PartId;
  x: number;
  pack: Pack<RnnMeta>;
  steps: RnnStep[];
  step: number;
  k: number;
  names: string[];
  onCell: (k: number) => void;
  onClose: () => void;
}) {
  const cur = steps[step];
  const w = weights(pack);
  const { embed: E, hidden: H } = pack.meta;
  const letter = step === 0 ? 'the start mark' : quoted(cur.char);
  let lines: Line[] = [];
  let extra: ReactNode = null;
  let text: ReactNode = null;
  if (id === 'score')
    lines = [
      { value: num(cur.fromLetter[k], 3), name: `from ${letter}` },
      { sign: '+', value: num(cur.fromMemory[k], 3), name: 'from the last memory' },
      { sign: '+', value: num(w.bias[k], 3), name: 'bias, the same for every letter' },
      { sign: '=', value: num(cur.score[k], 3), name: 'score', result: true },
    ];
  else if (id === 'new')
    lines = [
      { value: num(cur.score[k], 3), name: 'score' },
      { sign: 'tanh', value: num(cur.h[k], 3), name: 'squeezed to −1 to 1: new memory', result: true },
    ];
  else if (id === 'old') lines = [{ value: num(cur.hPrev[k], 3), name: step === 0 ? 'empty at the start' : `left after “${names[step - 1]}”`, result: true }];
  const count = id === 'letter' ? E : id === 'mem' ? H : lines.length + 2;
  const sweep = useSweep(count, id === 'letter' ? 420 : id === 'mem' ? 140 : 800, id);
  const life = <OverText values={steps.map((s) => s.h[k])} top={1} low={-1} at={id === 'old' ? Math.max(0, step - 1) : step} names={names} label={`Memory cell ${k + 1} over the text`} />;
  if (id === 'letter') {
    extra = <Products a={cur.x} w={w.wx.subarray(k * E, k * E + E)} cols={4} at={sweep.at} aName="letter" total={`what ${letter} adds to cell ${k + 1}`} />;
    text = 'The 16 letter numbers and the weights were both learned. Every letter uses the same weights.';
  } else if (id === 'mem') {
    extra = <Products a={cur.hPrev} w={w.wh.subarray(k * H, k * H + H)} cols={8} at={sweep.at} aName="last memory" total={`what the last memory adds to cell ${k + 1}`} />;
    text = 'Every old number is mixed into every new one. These are the only 64 × 64 memory weights, used again at every letter.';
  } else if (id === 'score') text = 'There is no gate here. The old memory cannot be kept safe: it is mixed with the letter each time.';
  else if (id === 'new') {
    extra = (
      <>
        <Tanh x={cur.score[k]} />
        {life}
      </>
    );
    text = 'Top: the tanh curve. Bottom: this one cell over your whole text.';
  } else {
    extra = life;
    text = step === 0 ? 'Nothing was read yet, so the memory is all 0.' : 'The line is this one cell over your whole text.';
  }
  return (
    <Card x={x} y={60} w={340} title={PART[id]} onClose={onClose} playing={sweep.playing} onPlay={id !== 'old' ? sweep.toggle : undefined} foot={text}>
      <label className="rnn-pick">
        <span>
          Memory cell <b>{k + 1}</b> of 64
        </span>
        <input type="range" min={1} max={64} value={k + 1} onChange={(ev) => onCell(Number(ev.target.value) - 1)} />
      </label>
      {lines.length > 0 && <Sum lines={lines} at={sweep.at} />}
      {extra}
    </Card>
  );
}

/** Change one earlier letter and see what is left of it now. */
export function FeltCard({ x, pack, steps, step, pick, effect, names, onPick, onClose }: {
  x: number;
  pack: Pack<RnnMeta>;
  steps: RnnStep[];
  step: number;
  pick: number;
  effect: Swaps | null;
  names: string[];
  onPick: (i: number) => void;
  onClose: () => void;
}) {
  const [other, setOther] = useState('x');
  const { chars } = pack.meta;
  const push = pushes(pack, steps, step);
  if (step === 0 || !effect)
    return (
      <Card x={x} y={60} w={400} title="What is still remembered" onClose={onClose}>
        <p className="rnn-said">{step === 0 ? 'Only the start mark was read. Pick a later letter first.' : 'Reading the text again with every other letter…'}</p>
      </Card>
    );
  const own = steps[pick].char;
  const swap = other === own ? chars[(chars.indexOf(own) % (chars.length - 1)) + 1] : other;
  const { headW, headB } = weights(pack);
  const now = softmax(steps[step].logits);
  const then = softmax(linear(effect.states[pick][chars.indexOf(swap)], 1, headW, headB, chars.length));
  const rows = topK(now.map((v, i) => Math.max(v, then[i])), 5);
  const arrives = push[pick];
  return (
    <Card x={x} y={40} w={400} title="What is still remembered" onClose={onClose}
      foot={`Averages use all ${chars.length - 1} other characters. The dashed line is 1: above it a push has grown, below it it has faded.`}>
      <label className="rnn-pick">
        <span>
          Earlier letter <b>{pick}</b> of {step}: <b>{names[pick]}</b>
        </span>
        <input type="range" min={1} max={step} value={pick} onChange={(ev) => onPick(Number(ev.target.value))} />
      </label>
      <label className="rnn-swap">
        Read the text again with {quoted(own)} changed to
        <select aria-label="Change it to" value={swap} onChange={(ev) => setOther(ev.target.value)}>
          {[...chars].map((c) => (c === '\n' || c === own ? null : (
            <option key={c} value={c}>
              {show(c)}
            </option>
          )))}
        </select>
      </label>
      <table className="rnn-soft">
        <thead>
          <tr>
            <th scope="col">Next letter</th>
            <th scope="col">Your text</th>
            <th scope="col">Changed text</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ index: i }) => (
            <tr key={i}>
              <th scope="row">{show(chars[i])}</th>
              <td>{pct(now[i])}</td>
              <td>{pct(then[i])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="rnn-said">
        This change moves <b>{pct(moved(now, then))}</b> of the chance to other letters. The average change here moves <b>{pct(effect.guess[pick])}</b>.
      </p>
      <p className="rnn-chart-title">
        A tiny push to the memory after {quoted(own)} arrives here <b>{arrives < 1e-4 ? 'under 0.0001' : num(arrives, arrives < 0.1 ? 4 : 2)} times</b> as big
      </p>
      <OverText values={[...push]} top={Math.max(1.05, ...push)} at={pick} names={names} label="Size of a push from each letter when it arrives" rule={1} />
    </Card>
  );
}

export function ProbCard({ x, logits, temp, chars, onClose }: { x: number; logits: Float32Array; temp: number; chars: string; onClose: () => void }) {
  const best = topK(logits, 6);
  const total = logits.reduce((s, v) => s + Math.exp(v / temp), 0);
  const sweep = useSweep(6, 800, 'probs');
  const big = (v: number) => (v >= 1e5 || v < 0.01 ? v.toExponential(1).replace('e+', 'e') : v.toFixed(2));
  const off = (i: number) => sweep.at < i || undefined;
  return (
    <Card x={x} y={96} w={390} title="From scores to chances" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}
      foot={`The 64 memory numbers times learned weights, plus a bias, give each of the ${chars.length} characters a score. Every e^ value is divided by ${big(total)}, the total for all of them.`}>
      <table className="rnn-soft">
        <thead>
          <tr>
            <th scope="col">Letter</th>
            <th scope="col">Score</th>
            <th scope="col" data-off={off(1)}>÷ {temp.toFixed(1)}</th>
            <th scope="col" data-off={off(2)}>e^</th>
            <th scope="col" data-off={off(3)}>Chance</th>
          </tr>
        </thead>
        <tbody>
          {best.map((b) => (
            <tr key={b.index}>
              <th scope="row">{chars[b.index] === '\n' ? 'line end' : show(chars[b.index])}</th>
              <td>{num(b.value)}</td>
              <td data-off={off(1)}>{num(b.value / temp)}</td>
              <td data-off={off(2)}>{big(Math.exp(b.value / temp))}</td>
              <td data-off={off(3)}>{pct(Math.exp(b.value / temp) / total)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}
