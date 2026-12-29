import { memo, useCallback, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { Choice, colorOf, css, inkOn, useTheme, type Scale } from '../../ui';
import './video.css';

/** Parts shared by the video explainers: one frame chosen everywhere, a strip of frames, play and pause. */

export const usePaint = () => {
  const { dark } = useTheme();
  return useCallback(
    (v: number, s: Scale) => {
      const c = colorOf(v, s, dark);
      return { background: css(c), color: inkOn(c) };
    },
    [dark],
  );
};

export interface Film {
  at: number;
  set: (t: number) => void;
  playing: boolean;
  toggle: () => void;
}
/** The chosen frame of a clip. It starts still; `ms` is the time per frame while playing. */
export function useFilm(count: number, first: number, ms = 220): Film {
  const [at, setAt] = useState(first);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setAt((i) => (i + 1) % count), ms);
    return () => clearInterval(t);
  }, [playing, count, ms]);
  const set = useCallback((t: number) => {
    setPlaying(false);
    setAt(t);
  }, []);
  return { at: Math.min(at, count - 1), set, playing, toggle: () => setPlaying(!playing) };
}

/** One frame out of a clip stored as (frames, side, side, 3) bytes. */
export const Shot = memo(function Shot({ pixels, side, at }: { pixels: ArrayLike<number>; side: number; at: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(side, side);
    const start = at * side * side * 3;
    for (let i = 0; i < side * side; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[start + i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels, side, at]);
  return <canvas ref={ref} width={side} height={side} className="vd-shot" aria-hidden="true" />;
});

/** All frames in a row. Click one, or use the arrow keys. `order` shows them in another order; `seen` marks the ones a part has looked at. */
export function Strip({ pixels, side, count, film, size, gap = 4, order, seen, every = 1, label = 'Frames of the clip' }: { pixels: ArrayLike<number>; side: number; count: number; film: Film; size: number; gap?: number; order?: number[]; seen?: [number, number] | null; every?: number; label?: string }) {
  const shown = Array.from({ length: Math.ceil(count / every) }, (_, i) => i * every);
  const key = (ev: KeyboardEvent) => {
    const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[ev.key];
    const to = d ? film.at + d : ev.key === 'Home' ? 0 : ev.key === 'End' ? count - 1 : null;
    if (to === null) return;
    ev.preventDefault();
    ev.stopPropagation();
    film.set(Math.min(count - 1, Math.max(0, to)));
  };
  const each = size + gap;
  return (
    <div
      className="vd-strip"
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={1}
      aria-valuemax={count}
      aria-valuenow={film.at + 1}
      aria-valuetext={`Frame ${film.at + 1} of ${count}`}
      onKeyDown={key}
      onPointerDown={(ev) => {
        const b = ev.currentTarget.getBoundingClientRect();
        film.set(Math.min(count - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * count))));
      }}
      style={{ gridTemplateColumns: `repeat(${shown.length}, ${size}px)`, gap }}
    >
      {shown.map((t) => (
        <span key={t} data-now={(film.at >= t && film.at < t + every) || undefined} data-out={(seen && (t + every - 1 < seen[0] || t > seen[1])) || undefined} style={{ width: size, height: size }}>
          <Shot pixels={pixels} side={side} at={order ? order[t] : t} />
        </span>
      ))}
      {seen && <i className="vd-seen" style={{ left: (seen[0] / every) * each - gap / 2, width: ((seen[1] - seen[0] + 1) / every) * each }} />}
    </div>
  );
}

export function PlayButton({ film }: { film: Film }) {
  return (
    <button type="button" className="xp-btn vd-play" onClick={film.toggle}>
      {film.playing ? 'Pause' : 'Play'}
    </button>
  );
}

export interface ClipInfo {
  id: string;
  title: string;
  credit: string;
  url: string;
  start: number;
}
/** Small still pictures to choose a clip. */
export function ClipPicker({ clips, value, onChange, thumb }: { clips: ClipInfo[]; value: string; onChange: (id: string) => void; thumb: (id: string) => ReactNode }) {
  return (
    <div className="vd-clips">
      <Choice label="Clip" hideLabel value={value} onChange={onChange} options={clips.map((c) => ({ value: c.id, title: c.title, label: thumb(c.id) }))} />
    </div>
  );
}
export function Credits({ clips }: { clips: ClipInfo[] }) {
  return (
    <ul className="vd-credits">
      {clips.map((c) => (
        <li key={c.id}>
          {c.title}: {c.credit}. <a href={c.url}>Source</a>
        </li>
      ))}
    </ul>
  );
}

/** How many steps in time are left, and which one is shown. */
export function Steps({ count, at, w }: { count: number; at: number; w: number }) {
  return (
    <span className="vd-steps" style={{ width: w }} role="img" aria-label={`${count} steps in time, step ${at + 1} is shown`}>
      {Array.from({ length: count }, (_, i) => (
        <i key={i} data-now={i === at || undefined} />
      ))}
    </span>
  );
}
