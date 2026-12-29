import {
  createContext,
  memo,
  useContext,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
} from 'react';
import type { Kind } from '../catalog';
import { Footer, KindTag, colorOf, maxAbs, reducedMotion, useTheme, type Scale } from '../ui';
import './net.css';

/**
 * One whole network on one screen, in the manner of Polo Club's CNN Explainer and Transformer Explainer: data flows left to
 * right, everything is a real value, and clicking a part zooms into its maths while the rest fades. Written from scratch;
 * the design is credited on every page.
 */

/* ---------------------------------------------------------------- page */

export interface TourStep {
  title: string;
  text: ReactNode;
  /** Put the tour card on the left, when this step is about the right side of the board. */
  left?: boolean;
}

export function NetPage({
  title,
  tagline,
  kind,
  controls,
  children,
  tour,
  onTour,
  article,
}: {
  title: string;
  tagline: string;
  kind: Kind;
  /** Inputs and settings, in the strip above the network. */
  controls: ReactNode;
  /** The Stage. */
  children: ReactNode;
  tour: TourStep[];
  /** Called when a tour step opens, so the page can zoom to that part; null when the tour closes. */
  onTour?: (step: number | null) => void;
  /** Reading below the network. */
  article: ReactNode;
}) {
  // Fixed when the code is built, so the hooks below always run in the same order.
  if (import.meta.env.SSR) return <Reading title={title} tagline={tagline} tour={tour} article={article} />;
  const { dark, toggle } = useTheme();
  const [step, setStep] = useState<number | null>(0);
  const go = (s: number | null) => {
    setStep(s);
    onTour?.(s);
  };
  return (
    <div className="nx">
      <header className="nx-bar">
        <h1>{title}</h1>
        <p>{tagline}</p>
        <nav aria-label="Site">
          <a href="/">All explainers</a>
          <button type="button" onClick={toggle}>
            {dark ? 'Light theme' : 'Dark theme'}
          </button>
        </nav>
      </header>
      <div className="nx-controls">
        {controls}
        <span className="nx-controls-kind">
          <KindTag kind={kind} />
        </span>
      </div>
      {children}
      <article className="nx-article">
        {article}
        <Credit />
        <Footer />
      </article>
      {step === null ? (
        <button type="button" className="nx-tour-open" onClick={() => go(0)}>
          Start the tour
        </button>
      ) : (
        <section
          className="nx-tour"
          data-left={tour[step].left || undefined}
          aria-label="Guided tour"
          onKeyDown={(ev) => {
            if (ev.key === 'Escape') go(null);
          }}
        >
          <div className="nx-tour-head">
            <h2>{tour[step].title}</h2>
            <CloseButton label="Close the tour" onClick={() => go(null)} />
          </div>
          <div className="nx-tour-text" aria-live="polite">
            {tour[step].text}
          </div>
          <div className="nx-tour-foot">
            <button type="button" className="xp-btn" disabled={step === 0} onClick={() => go(step - 1)}>
              Back
            </button>
            <span>
              {step + 1} of {tour.length}
            </span>
            <button type="button" className="xp-btn" onClick={() => go(step === tour.length - 1 ? null : step + 1)}>
              {step === tour.length - 1 ? 'Done' : 'Next'}
            </button>
          </div>
        </section>
      )}
    </div>
  );
}

function Credit() {
  return (
    <p className="nx-credit">
      The design follows <a href="https://poloclub.github.io/cnn-explainer/">CNN Explainer</a> and{' '}
      <a href="https://poloclub.github.io/transformer-explainer/">Transformer Explainer</a> by the Polo Club of Data Science at Georgia Tech.
      This page has its own code and its own models.
    </p>
  );
}

/** The words of a page without the network: what the prerender step saves for search engines and for visitors without JavaScript. */
function Reading({ title, tagline, tour, article }: { title: string; tagline: string; tour: TourStep[]; article: ReactNode }) {
  return (
    <>
      <div className="xp-intro">
        <h1>{title}</h1>
        <p className="xp-lead">{tagline}</p>
      </div>
      <article className="xp-reading">
        {article}
        <h2>The tour, step by step</h2>
        {tour.map((s) => (
          <section key={s.title}>
            <h3>{s.title}</h3>
            <div>{s.text}</div>
          </section>
        ))}
        <Credit />
      </article>
    </>
  );
}

function CloseButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button type="button" className="nx-close" aria-label={label} onClick={onClick}>
      <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
        <path d="M3 3l10 10M13 3L3 13" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
      </svg>
    </button>
  );
}

/* ---------------------------------------------------------------- stage */

const StageScale = createContext(1);
export const useStageScale = () => useContext(StageScale);

/**
 * The drawing board: `width` × `height` design pixels, scaled to the window. Children are placed with x and y in design
 * pixels. On narrow screens it keeps a readable size and scrolls sideways. Arrow keys move between [data-nav] parts, so
 * the whole network is one Tab stop. `onBack` runs on Escape or a click on empty space.
 */
export function Stage({ width, height, label, onBack, children }: { width: number; height: number; label: string; onBack?: () => void; children: ReactNode }) {
  const outer = useRef<HTMLDivElement>(null);
  const board = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(1);
  useLayoutEffect(() => {
    const el = outer.current!;
    const fit = () => setScale(Math.max(0.62, Math.min(el.clientWidth / width, Math.max(0.62, (window.innerHeight - 108) / height), 1.6)));
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    window.addEventListener('resize', fit);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', fit);
    };
  }, [width, height]);

  // Escape goes back from anywhere on the page.
  const goBack = useRef(onBack);
  goBack.current = onBack;
  useEffect(() => {
    const onKey = (ev: globalThis.KeyboardEvent) => {
      if (ev.key === 'Escape' && !ev.defaultPrevented) goBack.current?.();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // Exactly one part is in the Tab order: the one used last, or the first.
  useEffect(() => {
    // A disabled button cannot take focus, so it is never the one, and arrow keys pass over it.
    board.current!.querySelectorAll<HTMLElement>('[data-nav][tabindex="0"]:disabled').forEach((p) => (p.tabIndex = -1));
    const parts = [...board.current!.querySelectorAll<HTMLElement>('[data-nav]:not(:disabled)')];
    if (!parts.length || parts.some((p) => p.tabIndex === 0)) return;
    parts[0].tabIndex = 0;
  });
  const onFocus = (ev: React.FocusEvent) => {
    const t = (ev.target as HTMLElement).closest<HTMLElement>('[data-nav]');
    if (!t) return;
    board.current!.querySelectorAll<HTMLElement>('[data-nav][tabindex="0"]').forEach((p) => (p.tabIndex = -1));
    t.tabIndex = 0;
  };
  const onKeyDown = (ev: KeyboardEvent) => {
    const dir = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[ev.key];
    const from = document.activeElement as HTMLElement;
    if (!dir || !from?.matches('[data-nav]')) return;
    ev.preventDefault();
    const c = (e: HTMLElement) => {
      const r = e.getBoundingClientRect();
      return [r.left + r.width / 2, r.top + r.height / 2];
    };
    const [x, y] = c(from);
    let best: HTMLElement | null = null;
    let score = Infinity;
    for (const p of board.current!.querySelectorAll<HTMLElement>('[data-nav]:not(:disabled)')) {
      if (p === from) continue;
      const [px, py] = c(p);
      const along = (px - x) * dir[0] + (py - y) * dir[1];
      const across = Math.abs((px - x) * dir[1]) + Math.abs((py - y) * dir[0]);
      if (along < 2) continue;
      const s = along + across * 3;
      if (s < score) [best, score] = [p, s];
    }
    best?.focus({ preventScroll: false });
  };
  return (
    <div className="nx-stage" ref={outer}>
      <div className="nx-stage-size" style={{ width: width * scale, height: height * scale }}>
        <div
          ref={board}
          className="nx-board"
          role="group"
          aria-label={`${label}. Use the arrow keys to move around and Enter to open a part.`}
          style={{ width, height, transform: `scale(${scale})` }}
          onFocus={onFocus}
          onKeyDown={onKeyDown}
          onClick={(ev) => {
            const t = ev.target as HTMLElement;
            // The wires are empty space; a chart inside a card or a button is not.
            if (t === ev.currentTarget || (t.tagName === 'svg' && !t.closest('.nx-card, button'))) onBack?.();
          }}
        >
          <StageScale.Provider value={scale}>{children}</StageScale.Provider>
        </div>
      </div>
    </div>
  );
}

/** Puts anything at a place on the board. Changing x or y glides there. `dim` fades it out of the way. */
export function At({ x, y, w, h, dim, hidden, className, children, style }: { x: number; y: number; w?: number; h?: number; dim?: boolean; hidden?: boolean; className?: string; children?: ReactNode; style?: CSSProperties }) {
  return (
    <div
      className={`nx-at ${className ?? ''}`}
      data-dim={dim || undefined}
      data-hidden={hidden || undefined}
      style={{ transform: `translate(${x}px, ${y}px)`, width: w, height: h, ...style }}
    >
      {children}
    </div>
  );
}

/** Name and shape over a column. */
export function Label({ x, y = 0, w = 120, name, size, strong, dim, onClick }: { x: number; y?: number; w?: number; name: ReactNode; size?: string; strong?: boolean; dim?: boolean; onClick?: () => void }) {
  const inner = (
    <>
      <b>{name}</b>
      {size && <small>{size}</small>}
    </>
  );
  return (
    <At x={x - w / 2} y={y} w={w} dim={dim} className={`nx-label ${strong ? 'nx-label--strong' : ''}`}>
      {onClick ? (
        <button type="button" data-nav="" tabIndex={-1} onClick={onClick}>
          {inner}
        </button>
      ) : (
        inner
      )}
    </At>
  );
}

/** A short handwritten-style remark, as in CNN Explainer. */
export function Note({ x, y, w = 150, align = 'left', children }: { x: number; y: number; w?: number; align?: 'left' | 'right' | 'center'; children: ReactNode }) {
  return (
    <At x={x} y={y} w={w} className="nx-note" style={{ textAlign: align }}>
      {children}
    </At>
  );
}

/* ---------------------------------------------------------------- pictures */

/** Paints values one pixel per cell. */
export const Pixels = memo(function Pixels({ data, rows, cols, scale = 'signed', limit, upTo }: { data: ArrayLike<number>; rows: number; cols: number; scale?: Scale; limit?: number; upTo?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { dark } = useTheme();
  useEffect(() => {
    const cv = ref.current!;
    cv.width = cols;
    cv.height = rows;
    const g = cv.getContext('2d')!;
    const im = g.createImageData(cols, rows);
    const top = limit ?? maxAbs(data);
    const end = Math.min(rows * cols, upTo ?? Infinity);
    for (let i = 0; i < end; i++) {
      const [r, gg, b] = colorOf(data[i] / top, scale, dark);
      const o = i * 4;
      im.data[o] = r;
      im.data[o + 1] = gg;
      im.data[o + 2] = b;
      im.data[o + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [data, rows, cols, scale, limit, upTo, dark]);
  return <canvas ref={ref} className="nx-pixels" aria-hidden="true" />;
});

export interface Cell {
  row: number;
  col: number;
}
export interface NeuronProps {
  x: number;
  y: number;
  size: number;
  /** Defaults to a square. */
  height?: number;
  data: ArrayLike<number>;
  rows: number;
  cols: number;
  scale?: Scale;
  limit?: number;
  label: string;
  dim?: boolean;
  hidden?: boolean;
  active?: boolean;
  /** Paint only the first cells: a result that is still being filled in. */
  upTo?: number;
  /** A marked window, in cells. */
  window?: Cell & { h?: number; w?: number };
  onOpen?: () => void;
  onOver?: (over: boolean) => void;
  /** The cell under the pointer. */
  onCell?: (c: Cell) => void;
}

/** One neuron: its map of values as a small picture on the board. With `onOpen` it is a button. */
export function Neuron({ x, y, size, height = size, data, rows, cols, scale, limit, label, dim, hidden, active, upTo, window: win, onOpen, onOver, onCell }: NeuronProps) {
  const body = (
    <>
      <Pixels data={data} rows={rows} cols={cols} scale={scale} limit={limit} upTo={upTo} />
      {win && (
        <span
          className="nx-window"
          style={{ left: `${(win.col / cols) * 100}%`, top: `${(win.row / rows) * 100}%`, width: `${((win.w ?? 1) / cols) * 100}%`, height: `${((win.h ?? 1) / rows) * 100}%` }}
        />
      )}
    </>
  );
  const move = onCell
    ? (ev: PointerEvent) => {
        const b = ev.currentTarget.getBoundingClientRect();
        onCell({
          row: Math.min(rows - 1, Math.max(0, Math.floor(((ev.clientY - b.top) / b.height) * rows))),
          col: Math.min(cols - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * cols))),
        });
      }
    : undefined;
  const common = {
    className: 'nx-neuron',
    'data-active': active || undefined,
    style: { width: size, height },
    onPointerMove: move,
    onPointerDown: move,
    onPointerEnter: onOver && (() => onOver(true)),
    onPointerLeave: onOver && (() => onOver(false)),
  };
  return (
    <At x={x} y={y} dim={dim} hidden={hidden}>
      {onOpen ? (
        <button type="button" data-nav="" tabIndex={-1} aria-label={label} title={label} onClick={onOpen} onFocus={onOver && (() => onOver(true))} onBlur={onOver && (() => onOver(false))} {...common}>
          {body}
        </button>
      ) : (
        <div role="img" aria-label={label} {...common}>
          {body}
        </div>
      )}
    </At>
  );
}

/* ---------------------------------------------------------------- lines */

/** The smooth sideways curve every connection uses. */
export const curve = (x1: number, y1: number, x2: number, y2: number) => {
  const m = (x1 + x2) / 2;
  return `M${x1} ${y1}C${m} ${y1} ${m} ${y2} ${x2} ${y2}`;
};
/** A band that can change thickness on its way: Transformer Explainer's flow of a token. */
export const ribbon = (x1: number, top1: number, h1: number, x2: number, top2: number, h2: number) => {
  const m = (x1 + x2) / 2;
  return `M${x1} ${top1}C${m} ${top1} ${m} ${top2} ${x2} ${top2}V${top2 + h2}C${m} ${top2 + h2} ${m} ${top1 + h1} ${x1} ${top1 + h1}Z`;
};

/** The layer under the parts for lines and bands. Children are SVG, in board pixels. */
export function Wires({ width, height, children, over }: { width: number; height: number; children: ReactNode; over?: boolean }) {
  return (
    <svg className={`nx-wires ${over ? 'nx-wires--over' : ''}`} width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      {children}
    </svg>
  );
}
/** `flow` makes dashes travel along the line. */
export function Wire({ d, state = 'idle', flow, color, width }: { d: string; state?: 'idle' | 'on' | 'off'; flow?: boolean; color?: string; width?: number }) {
  return <path d={d} className="nx-wire" data-state={state} data-flow={flow || undefined} style={{ stroke: color, strokeWidth: width }} />;
}

/* ---------------------------------------------------------------- zoom card */

export function Card({ x, y, w, title, onClose, playing, onPlay, children, foot }: { x: number; y: number; w: number; title: string; onClose?: () => void; playing?: boolean; onPlay?: () => void; children: ReactNode; foot?: ReactNode }) {
  // Where the board is wider than the screen, bring the opened card into view.
  const head = useRef<HTMLDivElement>(null);
  const scale = useStageScale();
  useEffect(() => {
    const stage = head.current?.closest('.nx-stage');
    if (stage && stage.scrollWidth > stage.clientWidth + 1) stage.scrollTo({ left: x * scale - 12, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [x, scale]);
  return (
    <At x={x} y={y} w={w} className="nx-card">
      <div className="nx-card-head" ref={head}>
        <h2>{title}</h2>
        {onPlay && (
          <button type="button" className="nx-card-play" onClick={onPlay}>
            {playing ? 'Pause' : 'Play'}
          </button>
        )}
        {onClose && <CloseButton label={`Close ${title}`} onClick={onClose} />}
      </div>
      {children}
      {foot && <p className="nx-card-foot">{foot}</p>}
    </At>
  );
}

/** Walks 0 … count-1 and starts again, while playing. With reduced motion it starts paused on the last step. */
export function useSweep(count: number, ms: number, restartOn: unknown): { at: number; set: (i: number) => void; playing: boolean; toggle: () => void } {
  const still = reducedMotion();
  const [at, setAt] = useState(still ? count - 1 : 0);
  const [playing, setPlaying] = useState(!still);
  useEffect(() => {
    setAt(still ? count - 1 : 0);
    setPlaying(!still);
  }, [restartOn, count, still]);
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setAt((i) => (i + 1) % count), ms);
    return () => clearInterval(t);
  }, [playing, count, ms]);
  return {
    at: Math.min(at, count - 1),
    set: (i) => {
      setPlaying(false);
      setAt(i);
    },
    playing,
    toggle: () => setPlaying(!playing),
  };
}
