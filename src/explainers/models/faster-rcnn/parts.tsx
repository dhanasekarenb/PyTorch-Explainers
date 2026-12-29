import { memo, useMemo, useRef, type CSSProperties, type PointerEvent, type ReactNode } from 'react';
import { At, Pixels, Wire, curve, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, maxAbs, num, reducedMotion, useTheme, type Scale } from '../../ui';
import type { Box } from './boxes';
import './faster.css';

/** Views that Faster, Mask and Keypoint R-CNN share. */

export const photoUrl = (model: string, id: string) => `/explainers-data/${model}/${id}.jpg`;
export const plus = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
export const signed = (v: number, d = 3) => (v < 0 ? `(${num(v, d)})` : num(v, d));
export const whole = (v: number) => Math.round(v).toLocaleString('en');

/** The tick boxes for the photos, at their real shape. */
export function PhotoChoice({ model, photos, value, onChange }: { model: string; photos: Array<{ id: string; size: [number, number] }>; value: string; onChange: (id: string) => void }) {
  return (
    <div className="fr-photos">
      <Choice
        label="Photo"
        hideLabel
        value={value}
        onChange={onChange}
        options={photos.map((p) => ({ value: p.id, title: p.id, label: <img src={photoUrl(model, p.id)} alt="" width={Math.round((40 * p.size[1]) / p.size[0])} height={40} /> }))}
      />
    </div>
  );
}

export function Slider({ label, value, min, max, step = 0.05, onChange }: { label: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void }) {
  return (
    <label className="fr-slider">
      <span>
        {label} <b>{value.toFixed(2)}</b>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(ev) => onChange(Number(ev.target.value))} />
    </label>
  );
}

export interface Drawn {
  box: Box;
  /** A share from 0 to 1 colours the line purple; without it the line is dark. */
  share?: number;
  strong?: boolean;
  dash?: boolean;
  faint?: boolean;
  color?: string;
}
/** The photo with boxes. `size` is the coordinate system of the boxes: height, then width. */
export function PhotoBoxes({ src, size, width, boxes, faded, label, onPoint, onPick, children }: { src: string; size: readonly number[]; width: number; boxes: Drawn[]; faded?: boolean; label: string; onPoint?: (x: number, y: number) => void; onPick?: () => void; children?: ReactNode }) {
  const { dark } = useTheme();
  const at = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    onPoint?.(((ev.clientX - b.left) / b.width) * size[1], ((ev.clientY - b.top) / b.height) * size[0]);
  };
  return (
    <div
      className="fr-photo"
      role="img"
      aria-label={label}
      data-faded={faded || undefined}
      style={{ width, height: (width * size[0]) / size[1], cursor: onPoint && 'crosshair' }}
      onPointerMove={onPoint && at}
      onPointerDown={onPoint && at}
      onClick={onPick}
    >
      <img src={src} alt="" draggable={false} />
      <svg viewBox={`0 0 ${size[1]} ${size[0]}`} preserveAspectRatio="none" aria-hidden="true">
        {boxes.map((b, i) => {
          const [x, y] = b.box;
          const r = { x, y, width: Math.max(0, b.box[2] - x), height: Math.max(0, b.box[3] - y), vectorEffect: 'non-scaling-stroke' as const, fill: 'none' };
          return (
            <g key={i}>
              {b.strong && <rect {...r} stroke="#fff" strokeWidth={5} />}
              <rect {...r} stroke={b.color ?? (b.strong ? '#111827' : b.share !== undefined ? css(colorOf(b.share, 'share', dark)) : 'var(--ink)')} strokeWidth={b.strong ? 2.5 : b.faint ? 0.8 : 1.3} strokeDasharray={b.dash ? '5 4' : undefined} opacity={b.faint ? 0.55 : 1} />
            </g>
          );
        })}
      </svg>
      {children}
    </div>
  );
}

/** A box on the photo that can be pointed at and opened. Place it inside PhotoBoxes. */
/** A name that starts far to the right would leave the photo, so it ends at the right side of its box. */
const endsRight = (box: Box, width: number) => box[0] > 0.55 * width;
export function BoxButton({ box, size, name, on, low, above, quiet, nav = true, onOver, onOpen, title }: { box: Box; size: readonly number[]; name: string; on?: boolean; low?: boolean; above?: boolean; quiet?: boolean; nav?: boolean; onOver?: (on: boolean) => void; onOpen: () => void; title?: string }) {
  const p = (v: number, of: number) => `${(v / of) * 100}%`;
  return (
    <button
      type="button"
      {...(nav ? { 'data-nav': '', tabIndex: -1 } : {})}
      className="fr-box"
      data-on={on || undefined}
      data-low={low || undefined}
      data-above={above || undefined}
      data-quiet={quiet || undefined}
      data-right={endsRight(box, size[1]) || undefined}
      aria-label={title ?? name}
      style={{ left: p(box[0], size[1]), top: p(box[1], size[0]), width: p(box[2] - box[0], size[1]), height: p(box[3] - box[1], size[0]) }}
      onClick={(ev) => {
        ev.stopPropagation();
        onOpen();
      }}
      onPointerEnter={onOver && (() => onOver(true))}
      onPointerLeave={onOver && (() => onOver(false))}
      onFocus={onOver && (() => onOver(true))}
      onBlur={onOver && (() => onOver(false))}
    >
      <span>{name}</span>
    </button>
  );
}

/** A map inside a card. Point at it to choose a cell. */
export function Pic({ data, rows, cols, width, limit, scale, at, onCell, label, children }: { data: ArrayLike<number>; rows: number; cols: number; width: number; limit?: number; scale?: Scale; at?: Cell | null; onCell?: (c: Cell) => void; label: string; children?: ReactNode }) {
  const pick = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    onCell?.({ row: Math.min(rows - 1, Math.max(0, Math.floor(((ev.clientY - b.top) / b.height) * rows))), col: Math.min(cols - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * cols))) });
  };
  return (
    <div className="nx-neuron" role="img" aria-label={label} style={{ width, height: (width * rows) / cols, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={rows} cols={cols} limit={limit} scale={scale} />
      {at && <span className="nx-window" style={{ left: `${(at.col / cols) * 100}%`, top: `${(at.row / rows) * 100}%`, width: `${100 / cols}%`, height: `${100 / rows}%` }} />}
      {children}
    </div>
  );
}
export function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="fr-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}

/** Many values times their weights: a bar for each product and the running total as a line. */
export function Products({ inputs, weights, from = 0, bias, unit, name, restart }: { inputs: ArrayLike<number>; weights: ArrayLike<number>; from?: number; bias: number; unit: string; name: string; restart: unknown }) {
  const { dark } = useTheme();
  const n = inputs.length;
  const steps = Math.min(n, 48);
  const sweep = useSweep(steps, 200, restart);
  const now = Math.round((sweep.at * (n - 1)) / (steps - 1));
  const { terms, totals } = useMemo(() => {
    let t = 0;
    const terms = Array.from(inputs, (v, i) => v * weights[from + i]);
    return { terms, totals: terms.map((v) => (t += v)) };
  }, [inputs, weights, from]);
  const [w, h] = [548, 118];
  const hi = Math.max(0, ...totals, ...terms);
  const lo = Math.min(0, ...totals, ...terms);
  const px = (i: number) => ((i + 0.5) / n) * w;
  const py = (v: number) => 8 + ((hi - v) / (hi - lo || 1)) * (h - 16);
  const bars = (up: boolean) => terms.map((v, i) => (v !== 0 && v > 0 === up ? `M${px(i).toFixed(1)} ${py(0).toFixed(1)}V${py(v).toFixed(1)}` : '')).join('');
  const run = (to: number) => totals.slice(0, to + 1).map((v, i) => `${i ? 'L' : 'M'}${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join('');
  const thick = Math.max(0.8, (w / n) * 0.7);
  const move = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    sweep.set(Math.min(steps - 1, Math.max(0, Math.round(((ev.clientX - b.left) / b.width) * (steps - 1)))));
  };
  const total = totals[n - 1];
  return (
    <>
      <svg className="fr-mix" width={w} height={h} viewBox={`0 0 ${w} ${h}`} onPointerMove={move} onPointerDown={move} role="img" aria-label={`${n} products and their running total, which ends at ${num(total, 3)}`}>
        <path d={`M0 ${py(0)}H${w}`} stroke="var(--control)" />
        <path d={bars(true)} stroke={css(colorOf(0.85, 'signed', dark))} strokeWidth={thick} />
        <path d={bars(false)} stroke={css(colorOf(-0.85, 'signed', dark))} strokeWidth={thick} />
        <path d={run(n - 1)} stroke="var(--control)" fill="none" opacity={0.6} />
        <path d={run(now)} stroke="var(--ink)" strokeWidth={2} fill="none" />
        <circle cx={px(now)} cy={py(totals[now])} r={4.5} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
      </svg>
      <p className="fr-eq">
        {unit} {now}: {num(inputs[now], 3)} × {signed(weights[from + now])} = {num(terms[now], 3)}, so far {num(totals[now], 3)}
        <br />
        all {whole(n)} products {num(total, 3)} {plus(bias)} bias = {name} <b>{num(total + bias, 3)}</b>
      </p>
    </>
  );
}

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
export function strongest(maps: ArrayLike<number>[]) {
  const some: number[] = [];
  const all = maps.reduce((t, m) => t + m.length, 0);
  const step = Math.max(1, Math.floor(all / 20000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.985)] || maxAbs(some);
}
/** One array of maps, split into its maps. */
export function split(a: { data: Float32Array; shape: number[] }) {
  const [n, rows, cols] = a.shape;
  return { rows, cols, maps: Array.from({ length: n }, (_, i) => a.data.subarray(i * rows * cols, (i + 1) * rows * cols)) };
}

/** A bracket with a name over a part of the board. */
export function Brace({ x1, x2, y = 34, name, dim }: { x1: number; x2: number; y?: number; name: string; dim?: boolean }) {
  return (
    <>
      <At x={x1} y={y - 26} w={x2 - x1} className="fr-brace-name" dim={dim}>
        {name}
      </At>
      <At x={x1} y={y} w={x2 - x1} h={5} className="fr-brace" dim={dim}>
        {null}
      </At>
    </>
  );
}

/** Bring a place on the board into view when the screen shows only part of it. */
export function useScrollTo() {
  const ref = useRef<HTMLSpanElement>(null);
  const go = (x: number, board: number) => {
    const stage = ref.current?.closest('.nx-stage');
    if (stage && stage.scrollWidth > stage.clientWidth + 1) stage.scrollTo({ left: (x * stage.scrollWidth) / board, behavior: reducedMotion() ? 'auto' : 'smooth' });
  };
  return { ref, go };
}
export const fixed: CSSProperties = { flex: 'none' };

/** `letters` is 0 for a box whose name is not shown. Puts a name at the bottom of its box when it would cover another name at the top. */
export function labelled<T extends { box: Box }>(items: T[], scale: number, letters: (t: T) => number, width = Infinity): Array<{ item: T; low: boolean }> {
  const taken: Array<[number, number, number]> = [];
  return items.map((item) => {
    const [left, top, right, bottom] = item.box.map((v) => v * scale);
    const n = letters(item);
    const w = n && n * 7 + 10;
    if (!w) return { item, low: false };
    const x = endsRight(item.box, width) ? right - w : left;
    const free = (y: number) => taken.every(([tx, ty, tw]) => Math.abs(ty - y) > 17 || tx > x + w || x > tx + tw);
    const low = !free(top) && free(bottom - 17);
    taken.push([x, low ? bottom - 17 : top, w]);
    return { item, low };
  });
}

/** Lines from every map to every map: a filter layer reads all of them. */
export const Fan = memo(function Fan({ x1, x2, from, to, row, off }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});
