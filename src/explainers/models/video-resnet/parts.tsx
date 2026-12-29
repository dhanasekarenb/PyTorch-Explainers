import type { PointerEvent, ReactNode } from 'react';
import { At, Card, Label, Pixels, type Cell } from '../../net';
import { num, pct, type Scale } from '../../ui';
import { usePaint } from './video';

/** Card and board parts shared by the four video models that name an action. */

export const signed = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;

export function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="vd-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
export function Tile({ v, top, scale = 'signed', d = 2, times }: { v: number; top: number; scale?: Scale; d?: number; times?: boolean }) {
  const paint = usePaint();
  return (
    <span className="vd-tile" style={paint(v / top, scale)}>
      {times && '×'}
      {num(v, d)}
    </span>
  );
}
/** A map inside a card, with a marked window. Point at it to choose a cell. */
export function Pic({ data, rows, cols = rows, width, height, limit, scale, at, win = 1, onCell, label, children }: { data?: ArrayLike<number>; rows: number; cols?: number; width: number; height?: number; limit?: number; scale?: Scale; at?: Cell | null; win?: number; onCell?: (c: Cell) => void; label: string; children?: ReactNode }) {
  const pick = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, size: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor((v / size) * n)));
    onCell?.({ row: f(ev.clientY - b.top, b.height, rows), col: f(ev.clientX - b.left, b.width, cols) });
  };
  return (
    <div className="nx-neuron vd-pic" role="img" aria-label={label} style={{ width, height: height ?? (width * rows) / cols, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      {data && <Pixels data={data} rows={rows} cols={cols} limit={limit} scale={scale} />}
      {children}
      {at && <span className="nx-window" style={{ left: `${(at.col / cols) * 100}%`, top: `${(at.row / rows) * 100}%`, width: `${(win / cols) * 100}%`, height: `${(win / rows) * 100}%` }} />}
    </div>
  );
}

export interface Why {
  channels: number[];
  average: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
const large = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString('en') : num(v));
/** From averages to one class score and its share. */
export function WhyCard({ x, y, name, why, all, expSum, prob, foot, onClose, average = 'Average', kind = 'maps' }: { x: number; y: number; name: string; why: Why; all: number; expSum: number; prob: number; foot: ReactNode; onClose: () => void; average?: string; kind?: string }) {
  const shown = why.average.reduce((t, v, i) => t + v * why.weight[i], 0);
  return (
    <Card x={x} y={y} w={500} title={`Why “${name}”?`} onClose={onClose} foot={foot}>
      <table className="vd-table">
        <thead>
          <tr>
            <th scope="col">{kind === 'maps' ? 'Map' : 'Number'}</th>
            <th scope="col">{average}</th>
            <th scope="col">Weight</th>
            <th scope="col">Adds</th>
          </tr>
        </thead>
        <tbody>
          {why.channels.map((c, i) => (
            <tr key={c}>
              <td>{c}</td>
              <td>{num(why.average[i], 3)}</td>
              <td>× {num(why.weight[i], 3)}</td>
              <td>{num(why.average[i] * why.weight[i], 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={3}>These {why.channels.length}, the largest</td>
            <td>{num(shown, 3)}</td>
          </tr>
          <tr>
            <td colSpan={3}>
              The other {(all - why.channels.length).toLocaleString('en')} {kind}
            </td>
            <td>{num(why.rest, 3)}</td>
          </tr>
          <tr>
            <td colSpan={3}>Bias</td>
            <td>{num(why.bias, 3)}</td>
          </tr>
          <tr data-sum="">
            <td colSpan={3}>Score</td>
            <td>{num(why.score, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="vd-eq">
        softmax: e<sup>{num(why.score)}</sup> ÷ sum over all 400
        <br />= {large(Math.exp(why.score))} ÷ {large(expSum)} = <b>{pct(prob)}</b>
      </p>
    </Card>
  );
}

/** The answer column at the right end of a board. */
export function Answers({ x, w, ys, names, classes, probs, now, dim, active, onOpen, top }: { x: number; w: number; ys: number[]; names: Record<string, string>; classes: number[]; probs: number[]; now?: { name: string; prob: number } | null; dim?: boolean; active?: number | null; onOpen: (i: number) => void; top: number }) {
  return (
    <>
      <Label x={x + w / 2} y={top} w={w} name="answer" size="400 actions" strong={active !== undefined && active !== null} dim={dim} />
      {classes.map((c, j) => (
        <At key={c} x={x} y={ys[j] - 18} w={w} dim={dim}>
          <button type="button" data-nav="" tabIndex={-1} className="vd-out" data-on={active === j || undefined} onClick={() => onOpen(j)} aria-label={`${names[c]}, ${pct(probs[j])}`}>
            <span>{names[c]}</span>
            <span className="xp-num">{pct(probs[j])}</span>
            <i style={{ transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {now && (
        <At x={x} y={ys.at(-1)! + 30} w={w} className="vd-now" dim={dim}>
          Now it says {now.name}, {pct(now.prob)}
        </At>
      )}
    </>
  );
}
