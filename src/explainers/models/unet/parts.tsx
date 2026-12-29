import { useEffect, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import { Pixels, useSweep, type Cell } from '../../net';
import { colorOf, css, inkOn, maxAbs, num, reducedMotion, useTheme, type Scale } from '../../ui';
import type { Part, Read } from './nn';
import './parts.css';

export const usePaint = () => {
  const { dark } = useTheme();
  return (v: number, s: Scale) => {
    const c = colorOf(v, s, dark);
    return { background: css(c), color: inkOn(c) };
  };
};
export const plus = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
export const whole = (v: number) => v.toLocaleString('en');

export function Mark({ row, col, rows, cols, h = 1, w = 1 }: Cell & { rows: number; cols: number; h?: number; w?: number }) {
  return <span className="un-mark" style={{ left: `${(col / cols) * 100}%`, top: `${(row / rows) * 100}%`, width: `${(w / cols) * 100}%`, height: `${(h / rows) * 100}%` }} />;
}

/** A map inside a card. Point at it, or use the arrow keys, to choose a cell. */
export function Pic({ data, rows, cols, size, scale, limit, at, onCell, label, children }: { data: Float32Array; rows: number; cols: number; size: number; scale?: Scale; limit?: number; at?: Cell; onCell?: (c: Cell) => void; label: string; children?: ReactNode }) {
  const pick = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor((v / s) * n)));
    onCell?.({ row: f(ev.clientY - b.top, b.height, rows), col: f(ev.clientX - b.left, b.width, cols) });
  };
  const key = (ev: KeyboardEvent) => {
    const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[ev.key];
    if (!d || !at) return;
    ev.preventDefault();
    onCell?.({ row: Math.min(rows - 1, Math.max(0, at.row + d[0])), col: Math.min(cols - 1, Math.max(0, at.col + d[1])) });
  };
  return (
    <div className="un-pic" role={onCell ? 'application' : 'img'} aria-label={onCell ? `${label}. Arrow keys choose a place.` : label} tabIndex={onCell && 0} style={{ width: size, height: (size * rows) / cols }} onPointerMove={onCell && pick} onPointerDown={onCell && pick} onKeyDown={onCell && key}>
      <Pixels data={data} rows={rows} cols={cols} scale={scale} limit={limit} />
      {children ?? (at && <Mark {...at} rows={rows} cols={cols} />)}
    </div>
  );
}
export function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="un-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}

/** Walks over a map in even steps while playing; pointing at a picture picks any cell and stops it. With reduced motion it
 *  stands still on the strongest cell of `map`. */
export function useWalk(rows: number, cols: number, restartOn: unknown, map: ArrayLike<number>) {
  const n = Math.min(12, rows, cols);
  const sweep = useSweep(n * n, 420, restartOn);
  const still = (): Cell | null => {
    if (!reducedMotion()) return null;
    let top = 0;
    for (let i = 1; i < map.length; i++) if (Math.abs(map[i]) > Math.abs(map[top])) top = i;
    return { row: Math.floor(top / cols), col: top % cols };
  };
  const [own, setOwn] = useState<Cell | null>(still);
  useEffect(() => setOwn(still()), [restartOn]); // eslint-disable-line react-hooks/exhaustive-deps
  const mid = (i: number, side: number) => Math.min(side - 1, Math.floor(((i + 0.5) * side) / n));
  // Start in the middle: the corners of most pictures are empty.
  const stop = (sweep.at + Math.floor(n / 2) * n + Math.floor(n / 3)) % (n * n);
  const walking = { row: mid(Math.floor(stop / n), rows), col: mid(stop % n, cols) };
  const raw = own ?? walking;
  return {
    at: { row: Math.min(raw.row, rows - 1), col: Math.min(raw.col, cols - 1) },
    set: (c: Cell) => {
      setOwn(c);
      if (sweep.playing) sweep.toggle();
    },
    playing: sweep.playing && !own,
    toggle: () => {
      if (own) {
        setOwn(null);
        if (!sweep.playing) sweep.toggle();
      } else sweep.toggle();
    },
  };
}

/** The values one sum reads from one map, each times its weight. */
export function Products({ cells, across, digits = 2 }: { cells: Read[]; across: number; digits?: number }) {
  const paint = usePaint();
  const v = Math.max(1e-6, maxAbs(cells.map((c) => c.value)));
  const w = Math.max(1e-6, maxAbs(cells.map((c) => c.weight)));
  return (
    <div className="un-cells" role="img" aria-label={cells.map((c) => `${num(c.value, digits)} times ${num(c.weight, digits)}`).join(', ')} style={{ gridTemplateColumns: `repeat(${across}, 58px)` }}>
      {cells.map((c, i) => (
        <span key={i} data-out={!c.inside || undefined}>
          <i style={c.inside ? paint(c.value / v, 'signed') : undefined}>{c.inside ? num(c.value, digits) : 'edge'}</i>
          <i style={paint(c.weight / w, 'weight')}>×{num(c.weight, digits)}</i>
        </span>
      ))}
    </div>
  );
}

/** What each input map adds: the strongest ones, and all others together. */
export function PartsTable({ parts, show = 4, chosen, onChoose, nameOf, mapOf, rows, cols, limit, head = 'What it adds', noun = 'maps', total }: { parts: Part[]; show?: number; chosen: number; onChoose: (map: number) => void; nameOf: (map: number) => ReactNode; mapOf?: (map: number) => Float32Array; rows: number; cols: number; limit?: number; head?: string; noun?: string; total: ReactNode }) {
  const best = [...parts].sort((a, b) => Math.abs(b.adds) - Math.abs(a.adds)).slice(0, show);
  const rest = parts.filter((p) => !best.includes(p));
  return (
    <table className="un-table">
      <thead>
        <tr>
          <th scope="col">Reads</th>
          <th scope="col">{head}</th>
        </tr>
      </thead>
      <tbody>
        {best.map((p) => (
          <tr key={p.map}>
            <td>
              <button type="button" aria-pressed={p.map === chosen} onClick={() => onChoose(p.map)}>
                {mapOf && (
                  <span className="un-mini">
                    <Pixels data={mapOf(p.map)} rows={rows} cols={cols} limit={limit} />
                  </span>
                )}
                {nameOf(p.map)}
              </button>
            </td>
            <td>{num(p.adds, 3)}</td>
          </tr>
        ))}
        {rest.length > 0 && (
          <tr>
            <td>
              The other {rest.length} {noun}
            </td>
            <td>{num(rest.reduce((t, p) => t + p.adds, 0), 3)}</td>
          </tr>
        )}
        {total}
      </tbody>
    </table>
  );
}
/** On a screen that shows only part of the board, brings the place this tour step talks about into view. */
export function useLook(x: number | null | undefined, width: number) {
  useEffect(() => {
    const stage = document.querySelector('.nx-stage');
    if (x == null || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: (x / width) * stage.scrollWidth, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [x, width]);
}
export const strongest = (parts: Part[]) => parts.reduce((a, b) => (Math.abs(b.adds) > Math.abs(a.adds) ? b : a)).map;
