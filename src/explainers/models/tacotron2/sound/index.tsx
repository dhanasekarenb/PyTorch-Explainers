import { memo, useEffect, useMemo, useRef, type CSSProperties, type MouseEvent, type ReactNode } from 'react';
import { useStageScale } from '../../../net';
import { colorOf, css, reducedMotion, useTheme, type Scale } from '../../../ui';
import { LIMIT, play, position, setVolume, stop, usePlaying, useVolume, type Clip } from './player';
import { peaks, type Picture } from './wav';
import './sound.css';

export * from './wav';
export * from './player';

/**
 * Shared sound parts for every explainer about sound. Pictures of sound run left to right and take a stretch of time in seconds
 * (`from`, `to`). Give them a `clip` and a marker moves over them while it plays, and a click plays from that place.
 */

const clock = (s: number) => `${s.toFixed(s < 10 ? 2 : 1)} s`;

/** The moving line over a picture, while its timeline plays. With reduced motion it takes four small steps a second. */
export function Marker({ timeline, from, to }: { timeline: string; from: number; to: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const playing = usePlaying();
  const on = playing?.timeline === timeline;
  useEffect(() => {
    if (!on) return;
    const still = reducedMotion();
    let id = 0;
    let last = -Infinity;
    const tick = (t: number) => {
      id = requestAnimationFrame(tick);
      if (still && t - last < 250) return;
      last = t;
      const p = position();
      const el = ref.current;
      if (!el || p === null) return;
      const share = (p - from) / (to - from);
      const seen = share >= 0 && share <= 1;
      el.style.left = seen ? `${share * 100}%` : '0';
      el.style.visibility = seen ? 'visible' : 'hidden';
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [on, playing, from, to]);
  return on ? <span ref={ref} className="snd-marker" aria-hidden="true" /> : null;
}

/** A click on a picture of sound plays from there. The keyboard uses the play button beside it. */
function seek(clip: Clip | undefined, from: number, to: number) {
  if (!clip) return undefined;
  return (ev: MouseEvent<HTMLElement>) => {
    const b = ev.currentTarget.getBoundingClientRect();
    play(clip, from + ((ev.clientX - b.left) / b.width) * (to - from), to);
  };
}

/** A marked stretch of time on a picture. */
export interface Mark {
  from: number;
  to: number;
  color?: string;
}
function Marks({ marks, from, to }: { marks?: Mark[]; from: number; to: number }) {
  return marks?.map((m, i) => (
    <span key={i} className="snd-window" style={{ left: `${((m.from - from) / (to - from)) * 100}%`, width: `${((m.to - m.from) / (to - from)) * 100}%`, borderColor: m.color }} aria-hidden="true" />
  ));
}

export interface WaveProps {
  data: ArrayLike<number>;
  rate: number;
  w: number;
  h: number;
  /** What the picture shows, for screen readers. */
  label: string;
  /** Seconds. Default: all of it. */
  from?: number;
  to?: number;
  /** The value that touches the edge. Give waves that are compared the same one. */
  top?: number;
  /** One colour for the whole wave, such as `var(--x)`. Default: blue above zero and red below. */
  color?: string;
  clip?: Clip;
  marks?: Mark[];
}
/** A sound wave. Zoomed in far enough, every sample is a dot. */
export const Wave = memo(function Wave({ data, rate, w, h, label, from = 0, to = data.length / rate, top, color, clip, marks }: WaveProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { dark } = useTheme();
  const scale = useStageScale();
  const limit = useMemo(() => {
    if (top) return top;
    let m = 0;
    for (let i = 0; i < data.length; i++) m = Math.max(m, Math.abs(data[i]));
    return m || 1;
  }, [data, top]);
  useEffect(() => {
    const cv = ref.current!;
    const k = Math.min(3, scale * (window.devicePixelRatio || 1));
    cv.width = Math.round(w * k);
    cv.height = Math.round(h * k);
    const g = cv.getContext('2d')!;
    g.scale(k, k);
    const own = color && getComputedStyle(cv).color;
    const up = own || css(colorOf(1, 'signed', dark));
    const down = own || css(colorOf(-1, 'signed', dark));
    const mid = h / 2;
    const y = (v: number) => mid - Math.max(-1, Math.min(1, v / limit)) * (mid - 1);
    g.fillStyle = dark ? '#4a5563' : '#c3cad3';
    g.fillRect(0, mid - 0.5, w, 1);
    const a = from * rate;
    const b = to * rate;
    const wide = w / (b - a);
    if (wide < 2) {
      const bins = Math.round(w);
      const p = peaks(data, a, b, bins);
      for (let x = 0; x < bins; x++) {
        const hi = Math.max(0, p.high[x]);
        const lo = Math.min(0, p.low[x]);
        g.fillStyle = up;
        g.fillRect(x, y(hi), 1, mid - y(hi));
        g.fillStyle = down;
        g.fillRect(x, mid, 1, y(lo) - mid);
      }
      return;
    }
    const x = (i: number) => (i + 0.5 - a) * wide;
    const first = Math.max(0, Math.floor(a));
    const last = Math.min(data.length, Math.ceil(b));
    g.strokeStyle = own || (dark ? '#aab4c2' : '#4a5361');
    g.lineWidth = 1.2;
    g.beginPath();
    for (let i = first; i < last; i++) g.lineTo(x(i), y(data[i]));
    g.stroke();
    if (wide < 4) return;
    for (let i = first; i < last; i++) {
      g.fillStyle = data[i] >= 0 ? up : down;
      g.beginPath();
      g.arc(x(i), y(data[i]), Math.min(4, wide * 0.32), 0, 7);
      g.fill();
    }
  }, [data, rate, w, h, from, to, limit, color, dark, scale]);
  return (
    <div className="snd-picture" role="img" aria-label={label} title={clip && 'Click to play from here'} data-seek={clip ? '' : undefined} style={{ width: w, height: h, color }} onClick={seek(clip, from, to)}>
      <canvas ref={ref} aria-hidden="true" />
      <Marks marks={marks} from={from} to={to} />
      {clip && <Marker timeline={clip.timeline ?? clip.id} from={from} to={to} />}
    </div>
  );
});

export interface SpectrogramProps {
  /** Values, lowest pitch first. With the default scale they run from 0 (silent) to 1 (loud): see `loudness`. */
  picture: Picture;
  w: number;
  h: number;
  label: string;
  /** The stretch of time that the columns cover, in seconds. */
  from?: number;
  to: number;
  scale?: Scale;
  limit?: number;
  /** Draw only the first columns: a picture that is still being made. */
  upTo?: number;
  clip?: Clip;
  marks?: Mark[];
}
/** A spectrogram: time runs to the right, pitch runs up, and a deeper blue is louder. */
export const Spectrogram = memo(function Spectrogram({ picture: { data, rows, cols }, w, h, label, from = 0, to, scale = 'signed', limit = 1, upTo = cols, clip, marks }: SpectrogramProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { dark } = useTheme();
  useEffect(() => {
    const cv = ref.current!;
    cv.width = cols;
    cv.height = rows;
    const g = cv.getContext('2d')!;
    const im = g.createImageData(cols, rows);
    const end = Math.min(cols, upTo);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < end; c++) {
        const [a, b, d] = colorOf(data[r * cols + c] / limit, scale, dark);
        const o = ((rows - 1 - r) * cols + c) * 4;
        im.data[o] = a;
        im.data[o + 1] = b;
        im.data[o + 2] = d;
        im.data[o + 3] = 255;
      }
    g.putImageData(im, 0, 0);
  }, [data, rows, cols, scale, limit, upTo, dark]);
  return (
    <div className="snd-picture snd-picture--cells" role="img" aria-label={label} title={clip && 'Click to play from here'} data-seek={clip ? '' : undefined} style={{ width: w, height: h }} onClick={seek(clip, from, to)}>
      <canvas ref={ref} aria-hidden="true" />
      <Marks marks={marks} from={from} to={to} />
      {clip && <Marker timeline={clip.timeline ?? clip.id} from={from} to={to} />}
    </div>
  );
});

/** Play and stop for one clip, or for a stretch of it. `name` says what is heard. Off the board, set `plain`. */
export function PlayButton({ clip, from, to, name, children, small, plain }: { clip: Clip | null; from?: number; to?: number; name: string; children?: ReactNode; small?: boolean; plain?: boolean }) {
  const playing = usePlaying();
  const part = from !== undefined || to !== undefined;
  const on = !!clip && playing?.id === clip.id && (!part || (Math.abs(playing.from - (from ?? 0)) < 1e-6 && Math.abs(playing.to - Math.min(clip.sound.seconds, to ?? Infinity)) < 1e-6));
  return (
    <button
      type="button"
      className="snd-play"
      data-nav={plain ? undefined : ''}
      tabIndex={plain ? undefined : -1}
      data-small={small || undefined}
      data-on={on || undefined}
      disabled={!clip}
      aria-label={`${on ? 'Stop' : 'Play'} ${name}`}
      title={`${on ? 'Stop' : 'Play'} ${name}`}
      onClick={() => (on ? stop() : clip && play(clip, from, to))}
    >
      <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
        <path d={on ? 'M3 3h10v10H3z' : 'M4 2.2v11.6L13.6 8z'} fill="currentColor" />
      </svg>
      {children}
    </button>
  );
}

/** How loud. The top of the slider is still at most half of full loudness. */
export function Volume() {
  const v = useVolume();
  return (
    <label className="snd-volume">
      Volume
      <input type="range" min={0} max={1} step={0.05} value={v} aria-valuetext={`${Math.round(v * 100)}%`} title={`At most ${LIMIT * 100}% of full loudness`} onChange={(ev) => setVolume(Number(ev.target.value))} />
    </label>
  );
}

/** Seconds under a picture. */
export function TimeAxis({ from = 0, to, w, ticks }: { from?: number; to: number; w: number; ticks?: number }) {
  const span = to - from;
  const want = span / (ticks ?? Math.max(2, Math.floor(w / 80)));
  const ten = 10 ** Math.floor(Math.log10(want));
  const step = [1, 2, 5, 10].map((m) => m * ten).find((s) => s >= want * 0.999)!;
  const first = Math.ceil(from / step - 1e-6);
  const count = Math.floor(to / step + 1e-6) - first + 1;
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return (
    <div className="snd-axis" style={{ width: w }} aria-hidden="true">
      {Array.from({ length: Math.max(0, count) }, (_, i) => {
        const t = (first + i) * step;
        return (
          <span key={i} style={{ left: ((t - from) / span) * w }}>
            {t.toFixed(digits)}
            {i === count - 1 && ' s'}
          </span>
        );
      })}
    </div>
  );
}

export interface Piece {
  text: string;
  /** Seconds. */
  from: number;
  to: number;
  /** For screen readers, when `text` is a sign such as ␣. */
  name?: string;
  /** 0 to 1: fills the piece from below, for a share such as how sure the model is. */
  share?: number;
  dim?: boolean;
}
/**
 * Letters or word pieces under the sound they belong to. A click plays that moment and calls `onPick`. A very short piece plays a
 * little around itself (`atLeast` seconds), or nothing could be heard. Pieces may leave gaps.
 */
export function Pieces({ pieces, clip, from = 0, to, w, h = 26, picked, onPick, atLeast = 0.12, label }: { pieces: Piece[]; clip: Clip | null; from?: number; to: number; w: number; h?: number; picked?: number | null; onPick?: (i: number) => void; atLeast?: number; label: string }) {
  const x = (t: number) => ((t - from) / (to - from)) * w;
  return (
    <div className="snd-pieces" role="group" aria-label={label} style={{ width: w, height: h }}>
      {pieces.map((p, i) => {
        if (p.to <= from || p.from >= to) return null;
        const left = x(Math.max(from, p.from));
        const width = Math.max(3, x(Math.min(to, p.to)) - left);
        const more = Math.max(0, atLeast - (p.to - p.from)) / 2;
        return (
          <button
            key={i}
            type="button"
            data-nav=""
            tabIndex={-1}
            data-on={picked === i || undefined}
            data-dim={p.dim || undefined}
            data-tight={width < p.text.length * 7 + 2 || undefined}
            aria-label={`${p.name ?? p.text}, ${clock(p.from)} to ${clock(p.to)}. Play this moment`}
            title={`${p.name ?? p.text}: ${clock(p.from)} to ${clock(p.to)}`}
            style={{ left, width, '--fill': p.share ?? 0 } as CSSProperties}
            onClick={() => {
              if (clip) play(clip, p.from - more, p.to + more);
              onPick?.(i);
            }}
          >
            <span>{p.text}</span>
          </button>
        );
      })}
      {clip && <Marker timeline={clip.timeline ?? clip.id} from={from} to={to} />}
    </div>
  );
}

/** Where a recording comes from, its licence and what was changed. */
export function Credit({ items }: { items: Array<{ title: ReactNode; href?: string; licence: string; licenceHref?: string; changes?: ReactNode }> }) {
  return (
    <ul className="snd-credit">
      {items.map((it, i) => (
        <li key={i}>
          {it.href ? <a href={it.href}>{it.title}</a> : it.title}. Licence: {it.licenceHref ? <a href={it.licenceHref}>{it.licence}</a> : it.licence}.{it.changes && <> {it.changes}</>}
        </li>
      ))}
    </ul>
  );
}
