import { useMemo, type CSSProperties, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import { Pixels, useSweep, type Cell } from '../../net';
import { colorOf, css, inkOn, num, useTheme, type Scale } from '../../ui';
import { WIN, patchOf, pieceOf } from './data';

const urls = new WeakMap<Float32Array, string>();
/** The photo as a picture address, so that drawings can hold it as often as they like. */
export function photoUrl(pixels: Float32Array) {
  let url = urls.get(pixels);
  if (!url) {
    const cv = document.createElement('canvas');
    cv.width = cv.height = 224;
    const g = cv.getContext('2d')!;
    const im = g.createImageData(224, 224);
    for (let i = 0; i < 224 * 224; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
    url = cv.toDataURL();
    urls.set(pixels, url);
  }
  return url;
}
export const Photo = ({ pixels, size }: { pixels: Float32Array; size: number }) => <img src={photoUrl(pixels)} width={size} height={size} alt="" />;

/** Lines around windows. `at` is where the first line lies, in patches. */
export function WindowLines({ side, at, thin }: { side: number; at: number; thin?: boolean }) {
  const p = 224 / side;
  const lines: number[] = [];
  for (let v = at; v <= side; v += WIN) lines.push(v * p);
  const d = lines.map((v) => `M${v} 0V224M0 ${v}H224`).join('');
  return (
    <>
      <path d={d} className="sw-lines-under" data-thin={thin || undefined} />
      <path d={d} className="sw-lines" data-thin={thin || undefined} />
    </>
  );
}

/** How the photo is cut into windows in one block, as a small sign. */
export function WindowSign({ side, shift, size }: { side: number; shift: number; size: number }) {
  const u = size / side;
  const d: string[] = [];
  for (let v = shift; v <= side; v += WIN) if (v > 0 && v < side) d.push(`M${v * u} 0V${size}M0 ${v * u}H${size}`);
  return (
    <svg className="sw-sign" width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
      <rect x={0.5} y={0.5} width={size - 1} height={size - 1} />
      <path d={d.join('')} />
    </svg>
  );
}

export interface PickerProps {
  side: number;
  size: number;
  label: string;
  at: Cell;
  onPick: (c: Cell) => void;
  onOver?: (c: Cell | null) => void;
  onEnter?: () => void;
  /** Part of the board's arrow key travel. */
  nav?: boolean;
  children: ReactNode;
}
/** A square picture on which a patch can be chosen: with the pointer, or with the arrow keys. */
export function Picker({ side, size, label, at, onPick, onOver, onEnter, nav, children }: PickerProps) {
  const cell = (ev: PointerEvent | React.MouseEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    return { row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) };
  };
  const key = (ev: KeyboardEvent) => {
    if (onEnter && (ev.key === 'Enter' || ev.key === ' ')) {
      ev.preventDefault();
      return onEnter();
    }
    const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[ev.key];
    if (!d) return;
    const next = { row: at.row + d[0], col: at.col + d[1] };
    // At an edge the key goes on to the board, which moves to the next part.
    if (next.row < 0 || next.col < 0 || next.row >= side || next.col >= side) return;
    ev.preventDefault();
    ev.stopPropagation();
    onPick(next);
  };
  return (
    <div
      className="sw-picker"
      role="application"
      aria-label={`${label}. Arrow keys choose a patch.`}
      data-nav={nav ? '' : undefined}
      tabIndex={nav ? -1 : 0}
      style={{ width: size, height: size }}
      onClick={(ev) => onPick(cell(ev))}
      onPointerMove={onOver && ((ev) => onOver(cell(ev)))}
      onPointerLeave={onOver && (() => onOver(null))}
      onKeyDown={key}
    >
      {children}
    </div>
  );
}

/** The photo with the windows of one block, the patch that looks, and how much it takes from every patch in its window. */
export function WindowPhoto({ pixels, size, side, shift, area, win, q, k, share, mask }: { pixels: Float32Array; size: number; side: number; shift: number; area?: { row: number; col: number; n: number }; win?: { row: number; col: number }; q?: number; k?: number; share?: Float32Array; mask?: Float32Array }) {
  const p = 224 / side;
  const box = (cell: number) => {
    const at = patchOf(side, shift, win!, cell);
    return { x: at.col * p, y: at.row * p, width: p, height: p };
  };
  const most = share ? Math.max(...share) : 1;
  const part = area && area.n * WIN < side ? { x: (area.col * WIN + shift) * p, y: (area.row * WIN + shift) * p, w: area.n * WIN * p } : null;
  return (
    <svg viewBox="0 0 224 224" width={size} height={size} aria-hidden="true" className="sw-photo">
      <image href={photoUrl(pixels)} width={224} height={224} />
      {part && <path className="sw-veil" fillRule="evenodd" d={`M0 0H224V224H0ZM${part.x} ${part.y}V${part.y + part.w}H${part.x + part.w}V${part.y}Z`} />}
      {win && share && <g>{Array.from(share, (v, i) => (mask && mask[i] ? <rect key={i} {...box(i)} className="sw-blocked" /> : <rect key={i} {...box(i)} fill="var(--sw-share)" opacity={0.9 * (v / most) ** 0.6} />))}</g>}
      <WindowLines side={side} at={shift} thin={side > 28} />
      {win && q !== undefined && <rect {...box(q)} className="sw-looker" />}
      {win && k !== undefined && k !== q && <rect {...box(k)} className="sw-looked" />}
    </svg>
  );
}

/** One patch cut out of the photo. */
export function Patch({ pixels, side, row, col, size, kind }: { pixels: Float32Array; side: number; row: number; col: number; size: number; kind?: 'q' | 'k' }) {
  const p = 224 / side;
  return (
    <svg className="sw-patch" data-kind={kind} viewBox={`${col * p} ${row * p} ${p} ${p}`} width={size} height={size} aria-hidden="true">
      <image href={photoUrl(pixels)} width={224} height={224} />
    </svg>
  );
}
/** One window cut out of the photo, put together as the block sees it: after the roll. */
export function WindowCut({ pixels, side, shift, win, size, q, k, mask }: { pixels: Float32Array; side: number; shift: number; win: { row: number; col: number }; size: number; q: number; k: number; mask?: boolean }) {
  const p = 224 / side;
  const w = WIN * p;
  const [x, y] = [win.col * w, win.row * w];
  const box = (c: number) => ({ x: x + (c % WIN) * p, y: y + Math.floor(c / WIN) * p, width: p, height: p });
  const mine = pieceOf(side, shift, win, q);
  return (
    <svg viewBox={`${x} ${y} ${w} ${w}`} width={size} height={size} aria-hidden="true" className="sw-photo">
      {[0, 224].flatMap((dx) => [0, 224].map((dy) => <image key={`${dx}-${dy}`} href={photoUrl(pixels)} x={dx - shift * p} y={dy - shift * p} width={224} height={224} />))}
      {mask && Array.from({ length: 49 }, (_, c) => pieceOf(side, shift, win, c) !== mine && <rect key={c} {...box(c)} className="sw-blocked" />)}
      <rect {...box(q)} className="sw-looker" vectorEffect="non-scaling-stroke" />
      {k !== q && <rect {...box(k)} className="sw-looked" vectorEffect="non-scaling-stroke" />}
    </svg>
  );
}

/** 49 numbers, one for each patch in the window. */
export function Seven({ data, size, scale = 'signed', limit, q, k, upTo, label, onOver, onPick }: { data: Float32Array; size: number; scale?: Scale; limit: number; q: number; k: number; upTo?: number; label: string; onOver?: (cell: number | null) => void; onPick?: (cell: number) => void }) {
  const at = (ev: PointerEvent | React.MouseEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(6, Math.max(0, Math.floor((v / s) * 7)));
    return f(ev.clientY - b.top, b.height) * 7 + f(ev.clientX - b.left, b.width);
  };
  const box = (c: number): CSSProperties => ({ left: `${((c % 7) / 7) * 100}%`, top: `${(Math.floor(c / 7) / 7) * 100}%` });
  return (
    <div className="nx-neuron sw-seven" role="img" aria-label={label} style={{ width: size, height: size }} onPointerMove={onOver && ((ev) => onOver(at(ev)))} onPointerLeave={onOver && (() => onOver(null))} onClick={onPick && ((ev) => onPick(at(ev)))} data-pick={onPick ? '' : undefined}>
      <Pixels data={data} rows={7} cols={7} scale={scale} limit={limit} upTo={upTo} />
      <i className="sw-box sw-box--q" style={box(q)} />
      {k !== q && <i className="sw-box sw-box--k" style={box(k)} />}
    </div>
  );
}

/** A map inside a card. Point at it to choose a cell. */
export function Pic({ data, side, size, limit, at, win = 1, onCell, label }: { data: Float32Array; side: number; size: number; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron sw-pic" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
export function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="sw-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}

export const plus = (v: number, d = 2) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
/** Value ÷ limit to a cell colour with readable text on it. */
export function usePaint() {
  const { dark } = useTheme();
  return (v: number, scale: Scale): CSSProperties => {
    const c = colorOf(v, scale, dark);
    return { background: css(c), color: inkOn(c) };
  };
}
/** Walks over a map in at most 14 × 14 stops, so that a full pass stays short. */
export function useWalk(side: number, ms: number, restartOn: unknown) {
  const n = Math.min(14, side);
  const step = side / n;
  const sweep = useSweep(n * n, ms, restartOn);
  const at = { row: Math.floor(sweep.at / n) * step, col: (sweep.at % n) * step };
  const choose = (from: number) => (c: Cell) => {
    const f = (v: number) => Math.min(n - 1, Math.floor((v / from) * n));
    sweep.set(f(c.row) * n + f(c.col));
  };
  return { ...sweep, cell: at, k: at.row * side + at.col, choose };
}

export interface SumRow {
  name: ReactNode;
  cells: Array<{ v: number; scale?: Scale; digits?: number; times?: boolean; limit?: number }>;
  adds: number;
}
/** A weighted sum as a table: the largest parts, everything else together, and the result. */
export function SumTable({ heads, rows, rest, bias, total, totalName = 'Sum', step, onRow, digits = 3 }: { heads: string[]; rows: SumRow[]; rest: { name: string; v: number }; bias?: number; total: number; totalName?: string; step?: number; onRow?: (i: number | null) => void; digits?: number }) {
  const paint = usePaint();
  const top = useMemo(() => Math.max(...rows.map((r) => Math.abs(r.adds)), Math.abs(rest.v), 1e-9), [rows, rest.v]);
  const bar = (v: number) => <span className="sw-bar" style={{ ...paint(v < 0 ? -0.85 : 0.85, 'signed'), width: `${(Math.abs(v) / top) * 44}%`, left: v < 0 ? undefined : '50%', right: v < 0 ? '50%' : undefined }} />;
  const span = heads.length - 1;
  const seen = (i: number): CSSProperties => ({ opacity: step === undefined || step >= i ? 1 : 0.28 });
  const last = rows.length;
  return (
    <table className="sw-table-sum" onPointerLeave={onRow && (() => onRow(null))}>
      <thead>
        <tr>
          {heads.map((h) => (
            <th key={h} scope="col">
              {h}
            </th>
          ))}
          <th aria-hidden="true" />
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i} style={seen(i)} data-now={step === i || undefined} onPointerEnter={onRow && (() => onRow(i))}>
            <td>{r.name}</td>
            {r.cells.map((c, j) => (
              <td key={j}>
                {c.scale ? (
                  <i style={paint(c.v / (c.limit ?? 1), c.scale)}>
                    {c.times && '×'}
                    {num(c.v, c.digits ?? 2)}
                  </i>
                ) : (
                  num(c.v, c.digits ?? 2)
                )}
              </td>
            ))}
            <td>{num(r.adds, digits)}</td>
            <td className="sw-bar-cell">{bar(r.adds)}</td>
          </tr>
        ))}
        <tr data-sum="" style={seen(last)}>
          <td colSpan={span}>{rest.name}</td>
          <td>{num(rest.v, digits)}</td>
          <td className="sw-bar-cell">{bar(rest.v)}</td>
        </tr>
        {bias !== undefined && (
          <tr style={seen(last + 1)}>
            <td colSpan={span}>Bias</td>
            <td>{num(bias, digits)}</td>
            <td />
          </tr>
        )}
        <tr data-sum="" style={seen(last + 1)}>
          <td colSpan={span}>
            <b>{totalName}</b>
          </td>
          <td>
            <b>{num(total, digits)}</b>
          </td>
          <td />
        </tr>
      </tbody>
    </table>
  );
}
