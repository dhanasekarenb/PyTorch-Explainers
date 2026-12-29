import { memo, useMemo, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import { At, Card, Pixels, useSweep } from '../../net';
import { colorOf, css, inkOn, num, pct, reducedMotion, useTheme, type Scale } from '../../ui';
import { Marker } from '../tacotron2/sound';
import { ctcSteps, ctcText } from './ctc';
import './w2.css';

/** Shared parts of the speech reader pages. Time always runs to the right. */

/** The strongest value of each small stretch, so a long row still shows its peaks when it is drawn small. */
export function squeeze(a: ArrayLike<number>, cols: number): ArrayLike<number> {
  if (a.length <= cols) return a;
  const out = new Float32Array(cols);
  for (let c = 0; c < cols; c++) {
    const end = Math.floor(((c + 1) * a.length) / cols);
    for (let i = Math.floor((c * a.length) / cols); i < end; i++) if (Math.abs(a[i]) > Math.abs(out[c])) out[c] = a[i];
  }
  return out;
}
/** A value that nearly all others stay below: full colour there keeps the rest visible. */
export function usual(rows: Array<ArrayLike<number>>, share = 0.98): number {
  const all: number[] = [];
  for (const r of rows) for (let i = 0; i < r.length; i += Math.max(1, Math.floor(r.length / 400))) all.push(Math.abs(r[i]));
  all.sort((a, b) => a - b);
  return all[Math.floor((all.length - 1) * share)] || 1;
}

/** After a closed block opened, its button is gone. Put the keyboard on the picture that took its place. */
export const toMatrix = () => setTimeout(() => document.querySelector<HTMLElement>('.nx-stage .w2-matrix')?.focus({ preventScroll: true }));

/** Scrolls a board that is wider than the screen until a part of it shows. Nothing moves on a wide screen. */
export function bringIn(part: string, before: number) {
  const el = document.querySelector(`.nx-stage ${part}`);
  let box = el?.parentElement;
  while (box && !(box.scrollWidth > box.clientWidth + 1 && getComputedStyle(box).overflowX !== 'visible')) box = box.parentElement;
  if (!el || !box) return;
  box.scrollTo({ left: box.scrollLeft + el.getBoundingClientRect().left - box.getBoundingClientRect().left - before, behavior: reducedMotion() ? 'auto' : 'smooth' });
}

/** Ten channels of one layer. Each strip is the whole recording, from left to right. */
export const Strips = memo(function Strips({ x, y, w, h, pitch, rows, limit, names, scale, dim, only, active, onOpen, cols = 160 }: { x: number; y: number; w: number; h: number; pitch: number; rows: Array<ArrayLike<number>>; limit: number; names: (r: number) => string; scale?: Scale; dim?: boolean; only?: number | null; active?: number | null; onOpen?: (r: number) => void; cols?: number }) {
  const small = useMemo(() => rows.map((r) => squeeze(r, cols)), [rows, cols]);
  return small.map((d, r) => (
    <At key={r} x={x} y={y + r * pitch} dim={dim || (only != null && only !== r)}>
      {onOpen ? (
        <button type="button" className="nx-neuron" data-nav="" tabIndex={-1} data-active={active === r || undefined} style={{ width: w, height: h }} aria-label={`${names(r)}. Open the sum`} title={names(r)} onClick={() => onOpen(r)}>
          <Pixels data={d} rows={1} cols={d.length} limit={limit} scale={scale} />
        </button>
      ) : (
        <div className="nx-neuron" role="img" aria-label={names(r)} style={{ width: w, height: h }}>
          <Pixels data={d} rows={1} cols={d.length} limit={limit} scale={scale} />
        </div>
      )}
    </At>
  ));
});

/** The picked moment, and the marker of the sound, over a whole column. `at` is a share of the width. */
export function Now({ x, y, w, h, at, timeline, seconds, dim }: { x: number; y: number; w: number; h: number; at?: number | null; timeline?: string; seconds: number; dim?: boolean }) {
  return (
    <At x={x} y={y} w={w} h={h} className="w2-now" dim={dim}>
      {at != null && <i style={{ left: `${at * 100}%` }} />}
      {timeline && <Marker timeline={timeline} from={0} to={seconds} />}
    </At>
  );
}

const Arrow = ({ d }: { d: string }) => (
  <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
    <path d={d} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);
/** One back, one on. In a card set `plain`. */
export function Pager({ name, text, value, count, onChange, plain }: { name: string; text?: ReactNode; value: number; count: number; onChange: (v: number) => void; plain?: boolean }) {
  const nav = plain ? {} : { 'data-nav': '', tabIndex: -1 };
  return (
    <span className="w2-pager">
      <span>{text ?? `${name} ${value + 1} of ${count}`}</span>
      <button type="button" {...nav} aria-label={`${name}: one back`} disabled={value <= 0} onClick={() => onChange(value - 1)}>
        <Arrow d="M10 3L5 8l5 5" />
      </button>
      <button type="button" {...nav} aria-label={`${name}: next`} disabled={value >= count - 1} onClick={() => onChange(value + 1)}>
        <Arrow d="M6 3l5 5-5 5" />
      </button>
    </span>
  );
}

/** What the model picks at every step, one small cell per step. Arrow keys move, a click picks. */
export function StepRow({ x, y, w, h = 24, names, share, step, onStep, onEnter, label, dim, faint }: { x: number; y: number; w: number; h?: number; names: string[]; share?: ArrayLike<number>; step: number; onStep: (s: number) => void; onEnter?: () => void; label: string; dim?: boolean; faint?: (i: number) => boolean }) {
  const { dark } = useTheme();
  const n = names.length;
  const cw = w / n;
  const key = (ev: KeyboardEvent) => {
    if (onEnter && (ev.key === 'Enter' || ev.key === ' ')) {
      ev.preventDefault();
      return onEnter();
    }
    const d = { ArrowRight: 1, ArrowLeft: -1 }[ev.key];
    if (!d || step + d < 0 || step + d >= n) return;
    ev.preventDefault();
    ev.stopPropagation();
    onStep(step + d);
  };
  return (
    <At x={x} y={y} w={w} h={h} dim={dim}>
      <div
        className="w2-steps"
        role="application"
        data-nav=""
        tabIndex={-1}
        aria-label={`${label}. Step ${step + 1} of ${n}: ${names[step] === '·' ? 'blank' : names[step]}. Arrow keys move${onEnter ? ', Enter opens the sum' : ''}.`}
        style={{ height: h }}
        onKeyDown={key}
        onClick={(ev) => {
          const b = ev.currentTarget.getBoundingClientRect();
          onStep(Math.min(n - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * n))));
          onEnter?.();
        }}
      >
        {names.map((s, i) => {
          const c = share ? colorOf(faint?.(i) ? 0 : share[i], 'share', dark) : null;
          return (
            <span key={i} data-on={i === step || undefined} style={{ left: i * cw, width: cw, fontSize: Math.min(13, cw * 1.35), background: c ? css(c) : undefined, color: c ? inkOn(c) : undefined }}>
              {s}
            </span>
          );
        })}
      </div>
    </At>
  );
}

/** A square of shares over time: rows look, columns are looked at. */
export function TimeMatrix({ data, rows, cols = rows, size, height = size, row, col, limit, scale = 'share', label, nav, onPick, onEnter, onOver }: { data: ArrayLike<number>; rows: number; cols?: number; size: number; height?: number; row: number; col: number; limit?: number; scale?: Scale; label: string; nav?: boolean; onPick: (row: number, col: number) => void; onEnter?: () => void; onOver?: (row: number | null) => void }) {
  const at = (ev: PointerEvent | React.MouseEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const c = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor(v * n)));
    return [c((ev.clientY - b.top) / b.height, rows), c((ev.clientX - b.left) / b.width, cols)] as const;
  };
  const key = (ev: KeyboardEvent) => {
    if (onEnter && (ev.key === 'Enter' || ev.key === ' ')) {
      ev.preventDefault();
      return onEnter();
    }
    const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[ev.key];
    if (!d) return;
    const [r, c] = [row + d[0], col + d[1]];
    if (r < 0 || c < 0 || r >= rows || c >= cols) return nav ? undefined : ev.preventDefault();
    ev.preventDefault();
    ev.stopPropagation();
    onPick(r, c);
  };
  return (
    <div
      className="w2-matrix"
      role="application"
      data-nav={nav ? '' : undefined}
      tabIndex={nav ? -1 : 0}
      aria-label={label}
      style={{ width: size, height }}
      onKeyDown={key}
      onPointerMove={onOver && ((ev) => onOver(at(ev)[0]))}
      onPointerLeave={onOver && (() => onOver(null))}
      onClick={(ev) => {
        onPick(...at(ev));
        onEnter?.();
      }}
    >
      <Pixels data={data} rows={rows} cols={cols} scale={scale} limit={limit} />
      <i className="w2-row" style={{ top: `${(row / rows) * 100}%`, height: `${100 / rows}%` }} />
      <i className="w2-col" style={{ left: `${(col / cols) * 100}%`, width: `${100 / cols}%` }} />
    </div>
  );
}

/** A sum as a short list: what each part adds, as a bar to the left or right of zero. */
export function Terms({ terms, label }: { terms: Array<{ name: ReactNode; how?: ReactNode; value: number; strong?: boolean }>; label: string }) {
  const top = Math.max(1e-9, ...terms.map((t) => Math.abs(t.value)));
  const digits = top < 0.1 ? 4 : 2;
  return (
    <table className="w2-terms" aria-label={label}>
      <tbody>
        {terms.map((t, i) => (
          <tr key={i} data-strong={t.strong || undefined}>
            <th scope="row">{t.name}</th>
            <td className="w2-how">{t.how}</td>
            <td className="w2-bar" aria-hidden="true">
              <i data-neg={t.value < 0 || undefined} style={{ width: `${(Math.abs(t.value) / top) * 50}%` }} />
            </td>
            <td>{num(t.value, digits)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Shares of a few answers as buttons, best first. */
export function Picks({ items, value, onPick, label }: { items: Array<{ id: number; name: string; share: number }>; value: number; onPick: (id: number) => void; label: string }) {
  return (
    <div className="w2-picks" role="group" aria-label={label}>
      {items.map((it) => (
        <button key={it.id} type="button" aria-pressed={it.id === value} onClick={() => onPick(it.id)}>
          <b>{it.name}</b>
          <span aria-hidden="true">
            <i style={{ transform: `scaleX(${Math.max(0.01, it.share)})` }} />
          </span>
          <small>{pct(it.share)}</small>
        </button>
      ))}
    </div>
  );
}

const WHY = {
  new: 'A new letter. Write it down.',
  repeat: 'The same letter goes on. Do not write it again.',
  blank: 'Blank: nothing new here. Write nothing.',
};
/** The CTC rule, played step by step. `name` turns a label into what is shown. */
export function CtcCard({ x, y, w = 560, best, share, labels, space = '|', step, onStep, onClose, ms = 260, stepMs, start = 0, foot }: { x: number; y: number; w?: number; best: number[]; share: ArrayLike<number>; labels: readonly string[]; space?: string; step?: number; onStep?: (s: number) => void; onClose: () => void; ms?: number; stepMs: number; start?: number; foot?: ReactNode }) {
  const n = best.length;
  const sweep = useSweep(n - start, ms, best);
  const [held, setHeld] = useState<number | null>(null);
  const at = held ?? start + sweep.at;
  const steps = useMemo(() => ctcSteps(best), [best]);
  const s = steps[at];
  const shown = 15;
  const first = Math.max(0, Math.min(n - shown, at - 7));
  const name = (l: number) => (l === 0 ? '·' : labels[l] === space ? '␣' : labels[l]);
  const go = (v: number) => {
    setHeld(v);
    if (sweep.playing) sweep.toggle();
    onStep?.(v);
  };
  void step;
  return (
    <Card
      x={x}
      y={y}
      w={w}
      title="From steps to words"
      onClose={onClose}
      playing={sweep.playing && held === null}
      onPlay={() => {
        if (held !== null) {
          sweep.set(held - start);
          setHeld(null);
        }
        sweep.toggle();
      }}
      foot={foot ?? 'This rule is called CTC. The blank also keeps double letters apart: L, blank, L is written as LL. An L that only goes on is written once.'}
    >
      <div className="w2-ctc" style={{ gridTemplateColumns: `repeat(${shown}, 1fr)` }}>
        {Array.from({ length: Math.min(shown, n) }, (_, i) => {
          const t = first + i;
          return (
            <button key={i} type="button" data-on={t === at || undefined} data-why={t <= at ? steps[t].why : 'later'} aria-label={`Step ${t + 1}: ${steps[t].label ? name(steps[t].label) : 'blank'}`} onClick={() => go(t)}>
              {name(steps[t].label)}
            </button>
          );
        })}
      </div>
      <input className="w2-range" type="range" aria-label="Step" min={0} max={n - 1} value={at} onChange={(ev) => go(Number(ev.target.value))} />
      <p className="w2-why">
        <b>
          Step {at + 1}, {((at * stepMs) / 1000).toFixed(2)} s: {s.label ? `“${name(s.label)}”` : 'blank'} with {pct(share[at])}
        </b>
        <br />
        {WHY[s.why]}
      </p>
      <p className="w2-written" aria-label="Written so far">
        {ctcText(best, labels, 0, space, at + 1) || ' '}
        <i />
      </p>
    </Card>
  );
}
