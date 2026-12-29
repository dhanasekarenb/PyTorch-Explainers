import type { ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { linear, sigmoid, topK } from '../../engine/math';
import type { LstmMeta, LstmStep } from '../../engine/lstm';
import { Card, useSweep } from '../../net';
import { num, pct } from '../../ui';

export type PartId = 'last' | 'old' | 'forget' | 'input' | 'idea' | 'new' | 'show' | 'out';
export const PART: Record<PartId, { name: string; color: string }> = {
  last: { name: 'Last output', color: 'var(--l-out)' },
  old: { name: 'Old memory', color: 'var(--l-mem)' },
  forget: { name: 'Forget gate', color: 'var(--l-forget)' },
  input: { name: 'Input gate', color: 'var(--l-input)' },
  idea: { name: 'New idea', color: 'var(--l-idea)' },
  new: { name: 'New memory', color: 'var(--l-mem)' },
  show: { name: 'Output gate', color: 'var(--l-show)' },
  out: { name: 'Output', color: 'var(--l-out)' },
};
const W = 340;

type Line = { sign?: string; value: string; name: string; result?: boolean };

/** A sum that appears one line at a time. */
function Sum({ lines, at }: { lines: Line[]; at: number }) {
  return (
    <table className="lstm-sum">
      <tbody>
        {lines.map((l, i) => (
          <tr key={i} data-off={i > at || undefined} data-now={i === at || undefined} data-result={l.result || undefined}>
            <td>{l.sign}</td>
            <td>{l.value}</td>
            <th scope="row">{l.name}</th>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Curve({ fn, x, low, color }: { fn: (x: number) => number; x: number; low: number; color: string }) {
  const px = (v: number) => ((Math.max(-6, Math.min(6, v)) + 6) / 12) * 300;
  const py = (v: number) => 72 - ((v - low) / (1 - low)) * 64;
  const d = Array.from({ length: 61 }, (_, i) => `${i ? 'L' : 'M'}${px(-6 + i / 5)} ${py(fn(-6 + i / 5))}`).join('');
  return (
    <svg className="lstm-curve" viewBox="0 0 308 92" aria-hidden="true">
      <path d={`M0 ${py(0)}H300M150 8V72`} className="lstm-axis" />
      <path d={d} style={{ stroke: color }} className="lstm-curve-line" />
      <path d={`M${px(x)} 72V${py(fn(x))}`} className="lstm-drop" />
      <circle cx={px(x)} cy={py(fn(x))} r="5" />
      <text x="0" y="88">−6</text>
      <text x="145" y="88">0</text>
      <text x="292" y="88">6</text>
    </svg>
  );
}

/** One memory cell over the whole text. */
function Life({ steps, step, k, names }: { steps: LstmStep[]; step: number; k: number; names: string[] }) {
  const v = steps.map((s) => s.c[k]);
  const top = Math.max(1, ...v.map(Math.abs));
  const x = (i: number) => (steps.length < 2 ? 150 : 6 + (i / (steps.length - 1)) * 294);
  const y = (n: number) => 42 - (n / top) * 34;
  return (
    <svg className="lstm-curve" viewBox="0 0 308 96" role="img" aria-label={`Memory cell ${k + 1} over the text: ${v.map((n) => num(n, 1)).join(', ')}`}>
      <path d={`M0 ${y(0)}H306`} className="lstm-axis" />
      <polyline points={v.map((n, i) => `${x(i)},${y(n)}`).join(' ')} className="lstm-curve-line" style={{ stroke: 'var(--ink)' }} />
      <circle cx={x(step)} cy={y(v[step])} r="5" />
      {names.map((n, i) => (
        <text key={i} x={x(i)} y="93" textAnchor="middle" data-on={i === step || undefined}>
          {i === 0 ? '|' : n === 'space' ? '␣' : n}
        </text>
      ))}
    </svg>
  );
}

export function PartCard({ id, x, pack, steps, step, k, held, names, onCell, onClose }: {
  id: PartId;
  x: number;
  pack: Pack<LstmMeta>;
  steps: LstmStep[];
  step: number;
  k: number;
  held: 0 | 1 | null;
  names: string[];
  onCell: (k: number) => void;
  onClose: () => void;
}) {
  const cur = steps[step];
  const letter = step === 0 ? 'the start mark' : `“${names[step]}”`;
  let lines: Line[] = [];
  let extra: ReactNode = null;
  let text: ReactNode = null;
  const slot = { input: 0, forget: 1, idea: 2, show: 3 }[id as string];
  if (slot !== undefined) {
    // This cell's row of PyTorch's two weight tables: one for the letter, one for the last output.
    const { embed: E, hidden: H, chars } = pack.meta;
    const row = slot * H + k;
    const g = (n: string) => pack.get(n).data;
    const c = chars.indexOf(cur.char);
    const one = (w: string, b: string, v: Float32Array, d: number) => linear(v, 1, g(w).subarray(row * d, row * d + d), g(b).subarray(row, row + 1), 1)[0];
    const a = one('lstm.weight_ih_l0', 'lstm.bias_ih_l0', g('embed.weight').slice(c * E, c * E + E), E);
    const b = one('lstm.weight_hh_l0', 'lstm.bias_hh_l0', cur.hPrev, H);
    const fn = id === 'idea' ? Math.tanh : sigmoid;
    const value = { input: cur.input, forget: cur.forget, idea: cur.candidate, show: cur.output }[id as 'input']![k];
    lines = [
      { value: num(a, 3), name: `from ${letter}` },
      { sign: '+', value: num(b, 3), name: 'from the last output' },
      { sign: '=', value: num(a + b, 3), name: 'score' },
      { sign: id === 'idea' ? 'tanh' : 'σ', value: num(fn(a + b), 3), name: id === 'idea' ? 'squeezed to −1 to 1' : 'squeezed to 0 to 1', result: true },
    ];
    extra = <Curve fn={fn} x={a + b} low={id === 'idea' ? -1 : 0} color={PART[id].color} />;
    text =
      id === 'forget' && held !== null
        ? `You are holding this gate at ${held}, so this result is ignored.`
        : id === 'forget'
          ? `So this cell keeps ${pct(value)} of its old memory.`
          : id === 'input'
            ? `So ${pct(value)} of the new idea is stored in this cell.`
            : id === 'show'
              ? `So ${pct(value)} of this cell is shown.`
              : 'This is what the letter would like to store in this cell.';
  } else if (id === 'new') {
    const f = cur.forget[k];
    lines = [
      { value: num(cur.cPrev[k], 3), name: 'old memory' },
      { sign: '×', value: num(f, 3), name: 'forget gate' },
      { sign: '=', value: num(cur.cPrev[k] * f, 3), name: 'what is kept' },
      { sign: '+', value: num(cur.input[k] * cur.candidate[k], 3), name: `${num(cur.input[k], 3)} × ${num(cur.candidate[k], 3)}, input gate × idea` },
      { sign: '=', value: num(cur.c[k], 3), name: 'new memory', result: true },
    ];
    extra = <Life steps={steps} step={step} k={k} names={names} />;
    text = 'The line is this one cell over your whole text.';
  } else if (id === 'out') {
    lines = [
      { value: num(cur.c[k], 3), name: 'new memory' },
      { sign: 'tanh', value: num(Math.tanh(cur.c[k]), 3), name: 'squeezed to −1 to 1' },
      { sign: '×', value: num(cur.output[k], 3), name: 'output gate' },
      { sign: '=', value: num(cur.h[k], 3), name: 'output', result: true },
    ];
    extra = <Curve fn={Math.tanh} x={cur.c[k]} low={-1} color={PART.out.color} />;
    text = 'The output makes the guess and goes on to the next letter.';
  } else if (id === 'old') {
    lines = [{ value: num(cur.cPrev[k], 3), name: step === 0 ? 'empty at the start' : `left by the step before, “${names[step - 1]}”`, result: true }];
    extra = <Life steps={steps} step={Math.max(0, step - 1)} k={k} names={names} />;
    text = step === 0 ? 'Nothing was read yet, so the memory is all 0.' : 'The line is this one cell over your whole text.';
  } else {
    lines = [{ value: num(cur.hPrev[k], 3), name: step === 0 ? 'nothing was shown yet' : `shown after “${names[step - 1]}”`, result: true }];
    text = 'All 64 of these numbers, and the letter, feed every gate.';
  }
  const sweep = useSweep(lines.length + 2, 800, `${id}`);
  return (
    <Card x={x} y={60} w={W} title={PART[id].name} onClose={onClose} playing={sweep.playing} onPlay={lines.length > 1 ? sweep.toggle : undefined} foot={text}>
      <label className="lstm-pick">
        <span>
          Memory cell <b>{k + 1}</b> of 64
        </span>
        <input type="range" min={1} max={64} value={k + 1} onChange={(ev) => onCell(Number(ev.target.value) - 1)} />
      </label>
      <Sum lines={lines} at={sweep.at} />
      {extra}
    </Card>
  );
}

export function ProbCard({ x, logits, temp, chars, onClose }: { x: number; logits: Float32Array; temp: number; chars: string; onClose: () => void }) {
  const best = topK(logits, 6);
  const total = logits.reduce((s, v) => s + Math.exp(v / temp), 0);
  const sweep = useSweep(6, 800, 'probs');
  const big = (v: number) => (v >= 1e5 || v < 0.01 ? v.toExponential(1).replace('e+', 'e') : v.toFixed(2));
  const name = (c: string) => (c === ' ' ? 'space' : c === '\n' ? 'line end' : c);
  return (
    <Card x={x} y={96} w={390} title="From scores to chances" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}
      foot={`The 64 outputs times learned weights give each of the ${chars.length} characters a score. Every e^ value is divided by ${big(total)}, the total for all of them.`}>
      <table className="lstm-soft">
        <thead>
          <tr>
            <th scope="col">Letter</th>
            <th scope="col">Score</th>
            <th scope="col" data-off={sweep.at < 1 || undefined}>÷ {temp.toFixed(1)}</th>
            <th scope="col" data-off={sweep.at < 2 || undefined}>e^</th>
            <th scope="col" data-off={sweep.at < 3 || undefined}>Chance</th>
          </tr>
        </thead>
        <tbody>
          {best.map((b) => (
            <tr key={b.index}>
              <th scope="row">{name(chars[b.index])}</th>
              <td>{num(b.value)}</td>
              <td data-off={sweep.at < 1 || undefined}>{num(b.value / temp)}</td>
              <td data-off={sweep.at < 2 || undefined}>{big(Math.exp(b.value / temp))}</td>
              <td data-off={sweep.at < 3 || undefined}>{pct(Math.exp(b.value / temp) / total)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}
