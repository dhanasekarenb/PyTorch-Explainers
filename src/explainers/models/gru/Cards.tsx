import type { ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { sigmoid, topK } from '../../engine/math';
import { Card, useSweep } from '../../net';
import { num, pct } from '../../ui';
import { sumFor, type GruMeta, type GruStep, type Hold } from './gru';

export type PartId = 'old' | 'mixed' | 'reset' | 'update' | 'idea' | 'new';
export const PART: Record<PartId, { name: string; color: string }> = {
  old: { name: 'Old memory', color: 'var(--g-mem)' },
  mixed: { name: 'Mixed memory', color: 'var(--g-mem)' },
  reset: { name: 'Reset gate', color: 'var(--g-reset)' },
  update: { name: 'Update gate', color: 'var(--g-update)' },
  idea: { name: 'New idea', color: 'var(--g-idea)' },
  new: { name: 'New memory', color: 'var(--g-mem)' },
};
const W = 340;

type Line = { sign?: string; value: string; name: string; result?: boolean };

/** A sum that appears one line at a time. */
function Sum({ lines, at }: { lines: Line[]; at: number }) {
  return (
    <table className="gru-sum">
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

/** The squeezing curve, with this cell's score on it. */
function Curve({ fn, x, low, color }: { fn: (x: number) => number; x: number; low: number; color: string }) {
  const px = (v: number) => ((Math.max(-6, Math.min(6, v)) + 6) / 12) * 300;
  const py = (v: number) => 72 - ((v - low) / (1 - low)) * 64;
  const d = Array.from({ length: 61 }, (_, i) => `${i ? 'L' : 'M'}${px(-6 + i / 5)} ${py(fn(-6 + i / 5))}`).join('');
  return (
    <svg className="gru-curve" viewBox="0 0 308 92" aria-hidden="true">
      <path d={`M0 ${py(0)}H300M150 8V72`} className="gru-axis" />
      <path d={d} style={{ stroke: color }} className="gru-curve-line" />
      <path d={`M${px(x)} 72V${py(fn(x))}`} className="gru-drop" />
      <circle cx={px(x)} cy={py(fn(x))} r="5" />
      <text x="0" y="88">−6</text>
      <text x="145" y="88">0</text>
      <text x="292" y="88">6</text>
    </svg>
  );
}

/** One memory cell over the whole text, always drawn from −1 to 1. */
function Life({ steps, step, k, names }: { steps: GruStep[]; step: number; k: number; names: string[] }) {
  const v = steps.map((s) => s.h[k]);
  const x = (i: number) => (steps.length < 2 ? 150 : 6 + (i / (steps.length - 1)) * 294);
  const y = (n: number) => 42 - n * 34;
  return (
    <svg className="gru-curve" viewBox="0 0 308 96" role="img" aria-label={`Memory cell ${k + 1} over the text: ${v.map((n) => num(n, 1)).join(', ')}`}>
      <path d={`M0 ${y(0)}H306`} className="gru-axis" />
      <polyline points={v.map((n, i) => `${x(i)},${y(n)}`).join(' ')} className="gru-curve-line" style={{ stroke: 'var(--ink)' }} />
      <circle cx={x(step)} cy={y(v[step])} r="5" />
      {names.map((n, i) => (
        <text key={i} x={x(i)} y="93" textAnchor="middle" data-on={i === step || undefined}>
          {i === 0 ? '|' : n === 'space' ? '␣' : n}
        </text>
      ))}
    </svg>
  );
}

/** The blend as a place on a line: the update gate decides how close to the old memory it lands. */
function Between({ old, idea, now }: { old: number; idea: number; now: number }) {
  const x = (v: number) => 12 + ((v + 1) / 2) * 284;
  const word = (v: number) => Math.max(34, Math.min(274, x(v)));
  return (
    <svg className="gru-curve" viewBox="0 0 308 88" role="img" aria-label={`Old memory ${num(old)}, new idea ${num(idea)}, new memory ${num(now)}`}>
      <path d={`M12 40H296M${x(0)} 34V46`} className="gru-axis" />
      <path d={`M${x(old)} 40H${x(now)}`} className="gru-span" style={{ stroke: 'var(--g-idea)' }} />
      <path d={`M${x(now)} 40H${x(idea)}`} className="gru-span" style={{ stroke: 'var(--g-mem)' }} />
      <path d={`M${x(old)} 22V48`} className="gru-tick" style={{ stroke: 'var(--g-mem)' }} />
      <path d={`M${x(idea)} 32V58`} className="gru-tick" style={{ stroke: 'var(--g-idea)' }} />
      <circle cx={x(now)} cy="40" r="6" />
      <text x={word(old)} y="15" textAnchor="middle" data-on="">old memory</text>
      <text x={word(idea)} y="71" textAnchor="middle" data-on="">new idea</text>
      <text x="4" y="86">−1</text>
      <text x={x(0) - 3} y="86">0</text>
      <text x="292" y="86">1</text>
    </svg>
  );
}

export function PartCard({ id, x, pack, steps, step, k, hold, names, onCell, onClose }: {
  id: PartId;
  x: number;
  pack: Pack<GruMeta>;
  steps: GruStep[];
  step: number;
  k: number;
  hold: Hold;
  names: string[];
  onCell: (k: number) => void;
  onClose: () => void;
}) {
  const cur = steps[step];
  const letter = step === 0 ? 'the start mark' : `“${names[step]}”`;
  let lines: Line[] = [];
  let extra: ReactNode = null;
  let text: ReactNode = null;
  if (id === 'reset' || id === 'update') {
    const s = sumFor(pack, cur, id === 'reset' ? 0 : 1, k);
    const score = s.letter + s.memory;
    const value = cur[id][k];
    lines = [
      { value: num(s.letter, 3), name: `from ${letter}` },
      { sign: '+', value: num(s.memory, 3), name: 'from the old memory' },
      { sign: '=', value: num(score, 3), name: 'score' },
      { sign: 'σ', value: num(sigmoid(score), 3), name: 'squeezed to 0 to 1', result: true },
    ];
    extra = <Curve fn={sigmoid} x={score} low={0} color={PART[id].color} />;
    text =
      hold[id] !== undefined
        ? `You are holding this gate at ${hold[id]}, so this result is ignored.`
        : id === 'reset'
          ? `So ${pct(value)} of this mixed memory number reaches the new idea.`
          : `So this cell keeps ${pct(value)} of its old memory and takes ${pct(1 - value)} from the new idea. In PyTorch, a high update gate keeps the old memory.`;
  } else if (id === 'mixed') {
    const s = sumFor(pack, cur, 2, k);
    const top = s.pulls.slice(0, 3);
    const rest = s.memory - s.bias - top.reduce((t, q) => t + q.part, 0);
    lines =
      step === 0
        ? [
            { value: num(0, 3), name: 'the old memory is empty' },
            { sign: '+', value: num(s.bias, 3), name: 'a learned fixed number' },
            { sign: '=', value: num(cur.mixed[k], 3), name: 'mixed memory', result: true },
          ]
        : [
            ...top.map((q, i) => ({ sign: i ? '+' : '', value: num(q.part, 3), name: `${num(q.memory)} × ${num(q.weight)}, cell ${q.cell + 1}` })),
            { sign: '+', value: num(rest, 3), name: 'the other 61 cells' },
            { sign: '+', value: num(s.bias, 3), name: 'a learned fixed number' },
            { sign: '=', value: num(cur.mixed[k], 3), name: 'mixed memory', result: true },
          ];
    text = 'Each number mixes all 64 old memory cells: memory × learned weight, added up. The three strongest are shown.';
    if (step === 0) text = 'Nothing was read yet, so only the learned fixed number is left.';
  } else if (id === 'idea') {
    const part = cur.reset[k] * cur.mixed[k];
    const score = part + cur.fromLetter[k];
    lines = [
      { value: num(cur.mixed[k], 3), name: 'mixed memory' },
      { sign: '×', value: num(cur.reset[k], 3), name: 'reset gate' },
      { sign: '=', value: num(part, 3), name: 'what gets through' },
      { sign: '+', value: num(cur.fromLetter[k], 3), name: `from ${letter}` },
      { sign: '=', value: num(score, 3), name: 'score' },
      { sign: 'tanh', value: num(cur.idea[k], 3), name: 'squeezed to −1 to 1', result: true },
    ];
    extra = <Curve fn={Math.tanh} x={score} low={-1} color={PART.idea.color} />;
    text = 'This is what the step would like to write into this cell.';
  } else if (id === 'new') {
    const z = cur.update[k];
    lines = [
      { value: num(cur.hPrev[k] * z, 3), name: `${num(cur.hPrev[k], 3)} × ${num(z, 3)}, old × gate` },
      { sign: '+', value: num(cur.idea[k] * (1 - z), 3), name: `${num(cur.idea[k], 3)} × ${num(1 - z, 3)}, idea × rest` },
      { sign: '=', value: num(cur.h[k], 3), name: 'new memory', result: true },
    ];
    extra = (
      <>
        <Between old={cur.hPrev[k]} idea={cur.idea[k]} now={cur.h[k]} />
        <Life steps={steps} step={step} k={k} names={names} />
      </>
    );
    text = 'Top: the new memory always lands between the old memory and the new idea. Bottom: this one cell over your whole text.';
  } else {
    lines = [{ value: num(cur.hPrev[k], 3), name: step === 0 ? 'empty at the start' : `left by the step before, “${names[step - 1]}”`, result: true }];
    extra = <Life steps={steps} step={Math.max(0, step - 1)} k={k} names={names} />;
    text = step === 0 ? 'Nothing was read yet, so the memory is all 0.' : 'The line is this one cell over your whole text.';
  }
  const sweep = useSweep(lines.length + 2, 800, id);
  return (
    <Card x={x} y={60} w={W} title={PART[id].name} onClose={onClose} playing={sweep.playing} onPlay={lines.length > 1 ? sweep.toggle : undefined} foot={text}>
      <label className="gru-pick">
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
  const big = (v: number) => (v >= 1e5 || v < 0.01 ? v.toExponential(1).replace('e+', 'e').replace('-', '−') : v.toFixed(2));
  const name = (c: string) => (c === ' ' ? 'space' : c === '\n' ? 'line end' : c);
  return (
    <Card x={x} y={96} w={390} title="From scores to chances" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}
      foot={`The 64 memory numbers times learned weights give each of the ${chars.length} characters a score. Every e^ value is divided by ${big(total)}, the total for all of them.`}>
      <table className="gru-soft">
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
