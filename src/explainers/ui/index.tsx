import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import { loadPack, peekPack, type Pack } from '../engine/pack';
import type { Kind } from '../catalog';
import { colorOf, css, inkOn, maxAbs, num, pct, type Scale } from './color';
import { AUTHOR, REPO } from '../seo';
import { useTheme } from './theme';

export * from './color';
export { reducedMotion, useTheme } from './theme';

/** Loads exported data. While it is missing, render `gate`. */
export function usePack<M>(path: string): { pack: Pack<M> | null; gate: ReactNode } {
  const [state, set] = useState<{ path: string; pack?: Pack<M>; failed?: boolean }>(() => ({ path, pack: peekPack<M>(path) }));
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let on = true;
    set({ path, pack: peekPack<M>(path) });
    loadPack<M>(path).then(
      (pack) => on && set({ path, pack }),
      () => on && set({ path, failed: true }),
    );
    return () => {
      on = false;
    };
  }, [path, attempt]);
  if (state.path === path && state.pack) return { pack: state.pack, gate: null };
  return {
    pack: null,
    gate:
      state.path === path && state.failed ? (
        <div className="xp-message" role="alert">
          <p>The model's numbers did not load. Check your connection.</p>
          <button type="button" className="xp-btn" onClick={() => setAttempt((n) => n + 1)}>
            Try again
          </button>
        </div>
      ) : (
        <p className="xp-message" role="status">
          Loading the model's numbers…
        </p>
      ),
  };
}

/** The end of every page: who made it, and where to find more. */
export function Footer() {
  return (
    <footer className="xp-foot">
      <p>
        Made by {AUTHOR.name}. <a href={AUTHOR.url}>Explore my GitHub</a> for more projects, or read the{' '}
        <a href={REPO}>source code of this site</a>.
      </p>
    </footer>
  );
}

const KIND: Record<Kind, string> = { live: 'Live', recorded: 'Recorded', structure: 'Structure only' };

export function KindTag({ kind }: { kind: Kind }) {
  return <span className={`xp-kind xp-kind--${kind}`}>{KIND[kind]}</span>;
}

/** The top of an explainer: name, one plain sentence, and exactly what is real on the page. */
export function Intro({ title, kind, lead, source }: { title: string; kind: Kind; lead: ReactNode; source: ReactNode }) {
  return (
    <div className="xp-intro">
      <h1>{title}</h1>
      <p className="xp-lead">{lead}</p>
      <p className="xp-source">
        <KindTag kind={kind} /> {source}
      </p>
    </div>
  );
}

/** One idea: a heading, a short text, and the thing to play with. */
export function Section({ id, title, text, children }: { id: string; title: string; text: ReactNode; children: ReactNode }) {
  return (
    <section className="xp-section" id={id} aria-labelledby={`${id}-h`}>
      <div className="xp-section-text">
        <h2 id={`${id}-h`}>{title}</h2>
        {text}
      </div>
      <div className="xp-section-body">{children}</div>
    </section>
  );
}

/** Pick one of a few. Arrow keys move, as in any radio group. */
export function Choice<T extends string | number>({
  label,
  options,
  value,
  onChange,
  hideLabel,
}: {
  label: string;
  options: Array<{ value: T; label: ReactNode; title?: string }>;
  value: T;
  onChange: (v: T) => void;
  hideLabel?: boolean;
}) {
  const move = (ev: KeyboardEvent<HTMLDivElement>) => {
    const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[ev.key];
    if (!d) return;
    ev.preventDefault();
    const i = (options.findIndex((o) => o.value === value) + d + options.length) % options.length;
    onChange(options[i].value);
    (ev.currentTarget.querySelectorAll('[role=radio]')[i] as HTMLElement).focus();
  };
  return (
    <div className="xp-choice-row">
      {!hideLabel && <span className="xp-label">{label}</span>}
      <div className="xp-choice" role="radiogroup" aria-label={label} onKeyDown={move}>
        {options.map((o) => (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={o.value === value}
            aria-label={o.title}
            title={o.title}
            tabIndex={o.value === value ? 0 : -1}
            onClick={() => onChange(o.value)}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export interface GridProps {
  data: ArrayLike<number>;
  rows: number;
  cols: number;
  /** What this picture shows, for screen readers. */
  label: string;
  scale?: Scale;
  /** The value drawn at full strength. Default: the largest one in `data`. Pass one limit to compare grids fairly. */
  limit?: number;
  /** CSS width. Height follows the shape. */
  width?: number | string;
  /** Print the number in every cell. For small grids only. */
  numbers?: number;
  selected?: { row: number; col: number } | null;
  /** Pointer over a cell, or null when it leaves. */
  onHover?: (cell: { row: number; col: number } | null) => void;
  /** Click, or arrow keys while focused. Makes the grid focusable. */
  onSelect?: (cell: { row: number; col: number }) => void;
}

/** A matrix as coloured cells on a canvas. Use it for feature maps, attention, kernels and vectors. */
export function Grid({ data, rows, cols, label, scale = 'signed', limit, width = '100%', numbers, selected, onHover, onSelect }: GridProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { dark } = useTheme();
  const top = limit ?? maxAbs(data);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    cv.width = cols;
    cv.height = rows;
    const g = cv.getContext('2d')!;
    const im = g.createImageData(cols, rows);
    for (let i = 0; i < rows * cols; i++) {
      const [r, gg, b] = colorOf(data[i] / top, scale, dark);
      im.data.set([r, gg, b, 255], i * 4);
    }
    g.putImageData(im, 0, 0);
  }, [data, rows, cols, scale, top, dark]);
  const cell = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    return {
      row: Math.min(rows - 1, Math.max(0, Math.floor(((ev.clientY - b.top) / b.height) * rows))),
      col: Math.min(cols - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * cols))),
    };
  };
  const key = (ev: KeyboardEvent) => {
    const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[ev.key];
    if (!d || !onSelect) return;
    ev.preventDefault();
    const s = selected ?? { row: 0, col: 0 };
    onSelect({ row: Math.min(rows - 1, Math.max(0, s.row + d[0])), col: Math.min(cols - 1, Math.max(0, s.col + d[1])) });
  };
  return (
    <div
      className="xp-grid"
      style={{ width, aspectRatio: `${cols} / ${rows}` }}
      role={onSelect ? 'application' : 'img'}
      aria-label={onSelect ? `${label}. Arrow keys move the selected cell.` : label}
      tabIndex={onSelect ? 0 : undefined}
      onKeyDown={onSelect && key}
      onPointerMove={onHover && ((ev) => onHover(cell(ev)))}
      onPointerLeave={onHover && (() => onHover(null))}
      onPointerDown={onSelect && ((ev) => onSelect(cell(ev)))}
      data-pick={onSelect ? '' : undefined}
    >
      <canvas ref={ref} aria-hidden="true" />
      {numbers !== undefined && (
        <div className="xp-grid-numbers" aria-hidden="true" style={{ gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
          {Array.from({ length: rows * cols }, (_, i) => (
            <span key={i} style={{ color: inkOn(colorOf(data[i] / top, scale, dark)) }}>
              {num(data[i], numbers)}
            </span>
          ))}
        </div>
      )}
      {selected && (
        <span
          className="xp-grid-sel"
          style={{
            left: `${(selected.col / cols) * 100}%`,
            top: `${(selected.row / rows) * 100}%`,
            width: `${100 / cols}%`,
            height: `${100 / rows}%`,
          }}
        />
      )}
    </div>
  );
}

/** Colour key. Put one near the first grid of a section. */
export function Key({ scale = 'signed', low, high }: { scale?: Scale; low?: string; high?: string }) {
  const { dark } = useTheme();
  const signed = scale === 'signed' || scale === 'weight';
  const stops = signed ? [-1, -0.5, 0, 0.5, 1] : [0, 0.05, 0.25, 0.6, 1];
  return (
    <span className="xp-key">
      {low ?? (signed ? 'negative' : '0')}
      <span style={{ background: `linear-gradient(90deg, ${stops.map((s) => css(colorOf(s, scale, dark))).join(', ')})` }} />
      {high ?? (signed ? 'positive' : '1')}
    </span>
  );
}

/** Answers with their probability, best first or in a fixed order. Bars grow from 0 to 100%. */
export function Bars({ items, label }: { items: Array<{ name: string; value: number; strong?: boolean }>; label: string }) {
  return (
    <ul className="xp-bars" aria-label={label}>
      {items.map((it) => (
        <li key={it.name} data-strong={it.strong || undefined}>
          <span className="xp-bars-name">{it.name}</span>
          <span className="xp-bars-track" aria-hidden="true">
            <span style={{ transform: `scaleX(${Math.max(0.002, it.value)})` }} />
          </span>
          <span className="xp-bars-value">{pct(it.value)}</span>
        </li>
      ))}
    </ul>
  );
}

/** Back, next and play through a fixed number of steps. */
export function Player({ step, count, onStep, name, ms = 900 }: { step: number; count: number; onStep: (s: number) => void; name: string; ms?: number }) {
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    if (step >= count - 1) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => onStep(step + 1), ms);
    return () => clearTimeout(t);
  }, [playing, step, count, ms, onStep]);
  return (
    <div className="xp-player">
      <button type="button" className="xp-btn" disabled={step <= 0} onClick={() => onStep(step - 1)}>
        Back
      </button>
      <button
        type="button"
        className="xp-btn"
        onClick={() => {
          if (!playing && step >= count - 1) onStep(0);
          setPlaying(!playing);
        }}
      >
        {playing ? 'Pause' : 'Play'}
      </button>
      <button type="button" className="xp-btn" disabled={step >= count - 1} onClick={() => onStep(step + 1)}>
        Next
      </button>
      <span className="xp-count">
        {name} {step + 1} of {count}
      </span>
    </div>
  );
}
