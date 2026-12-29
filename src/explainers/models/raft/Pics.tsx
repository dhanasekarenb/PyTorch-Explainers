import { memo, useEffect, useRef, type ReactNode } from 'react';
import { Pixels, type Cell } from '../../net';
import { colorOf, css, inkOn, useTheme, type Scale } from '../../ui';
import { CELL, COLS, FH, FW, PLACES, ROWS, enlarge, motionColor, type Place, type Vec } from './data';

export const usePaint = () => {
  const { dark } = useTheme();
  return (v: number, s: Scale) => {
    const c = colorOf(v, s, dark);
    return { background: css(c), color: inkOn(c) };
  };
};

/** One frame of a pair, as it is given to the network. */
export const Frame = memo(function Frame({ pixels, w = FW, h = FH }: { pixels: ArrayLike<number>; w?: number; h?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels, w, h]);
  return <canvas ref={ref} width={w} height={h} className="rf-canvas" aria-hidden="true" />;
});

/** Motion as colours: one cell per place, or enlarged to every pixel the way the model does it. */
export const Motion = memo(function Motion({ field, top, full }: { field: Float32Array; top: number; full?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [w, h] = full ? [FW, FH] : [COLS, ROWS];
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const [x, y] = full ? enlarge(field, i % w, Math.floor(i / w)).motion : [field[i], field[PLACES + i]];
      const [r, gg, b] = motionColor(x, y, full ? top * CELL : top);
      im.data.set([r, gg, b, 255], i * 4);
    }
    g.putImageData(im, 0, 0);
  }, [field, top, full, w, h]);
  return <canvas ref={ref} width={w} height={h} className={`rf-canvas ${full ? '' : 'rf-canvas--cells'}`} aria-hidden="true" />;
});

/** Arrows from where a place is to where it goes, over a picture in frame pixels. */
export function Arrows({ field, every = 4 }: { field: Float32Array; every?: number }) {
  const lines = [];
  for (let r = every >> 1; r < ROWS; r += every)
    for (let c = every >> 1; c < COLS; c += every) {
      const i = r * COLS + c;
      lines.push(<Arrow key={i} from={[c * CELL + 3.5, r * CELL + 3.5]} by={[field[i] * CELL, field[PLACES + i] * CELL]} />);
    }
  return (
    <svg className="rf-over" viewBox={`0 0 ${FW} ${FH}`} aria-hidden="true">
      {lines}
    </svg>
  );
}
function Arrow({ from: [x, y], by: [dx, dy] }: { from: Vec; by: Vec }) {
  const len = Math.hypot(dx, dy);
  if (len < 1) return <circle cx={x} cy={y} r={1.6} />;
  const [ux, uy] = [dx / len, dy / len];
  const t = Math.min(6, len * 0.5);
  const [ex, ey] = [x + dx, y + dy];
  return <path d={`M${x} ${y}L${ex} ${ey}M${ex - t * (ux + uy * 0.55)} ${ey - t * (uy - ux * 0.55)}L${ex} ${ey}L${ex - t * (ux - uy * 0.55)} ${ey - t * (uy + ux * 0.55)}`} />;
}

/** A marked place in frame pixels, in per cent, so it fits any size. `soft` is a target and not a choice. */
export function Spot({ x, y, soft }: { x: number; y: number; soft?: boolean }) {
  return <span className="rf-spot" data-soft={soft || undefined} style={{ left: `${(x / FW) * 100}%`, top: `${(y / FH) * 100}%`, width: `${(CELL / FW) * 100}%`, height: `${(CELL / FH) * 100}%` }} />;
}
export const placeUnder = (ev: { clientX: number; clientY: number; currentTarget: Element }, rows = ROWS, cols = COLS): Place => {
  const b = ev.currentTarget.getBoundingClientRect();
  const f = (v: number, size: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor((v / size) * n)));
  return { row: f(ev.clientY - b.top, b.height, rows), col: f(ev.clientX - b.left, b.width, cols) };
};
const STEP: Record<string, [number, number]> = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] };
/** A picture inside a card in which a place can be chosen: click, or arrow keys. */
export function Pick({ width, label, at, onPick, children, rows = ROWS, cols = COLS, hover }: { width: number; label: string; at?: Place; onPick?: (p: Place) => void; children: ReactNode; rows?: number; cols?: number; hover?: boolean }) {
  return (
    <div
      className="rf-pic"
      style={{ width, aspectRatio: `${cols} / ${rows}`, cursor: onPick && 'crosshair' }}
      role={onPick ? 'application' : 'img'}
      aria-label={onPick ? `${label}. Arrow keys move the chosen place.` : label}
      tabIndex={onPick ? 0 : undefined}
      onPointerDown={onPick && ((ev) => onPick(placeUnder(ev, rows, cols)))}
      onPointerMove={onPick && ((ev) => (hover || ev.buttons) && onPick(placeUnder(ev, rows, cols)))}
      onKeyDown={
        onPick &&
        ((ev) => {
          const d = STEP[ev.key];
          if (!d || !at) return;
          ev.preventDefault();
          onPick({ row: Math.min(rows - 1, Math.max(0, at.row + d[0])), col: Math.min(cols - 1, Math.max(0, at.col + d[1])) });
        })
      }
    >
      {children}
    </div>
  );
}
/** A map with a marked window, in cells. The window may lie partly outside. */
export function Map({ data, rows, cols, limit, scale, window: win }: { data: ArrayLike<number>; rows: number; cols: number; limit?: number; scale?: Scale; window?: Cell & { w: number; h: number } }) {
  return (
    <>
      <Pixels data={data} rows={rows} cols={cols} limit={limit} scale={scale} />
      {win && <span className="nx-window" style={{ left: `${(win.col / cols) * 100}%`, top: `${(win.row / rows) * 100}%`, width: `${(win.w / cols) * 100}%`, height: `${(win.h / rows) * 100}%` }} />}
    </>
  );
}

/** Which colour is which direction. */
export function Wheel({ size = 64 }: { size?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const n = 96;
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(n, n);
    for (let i = 0; i < n * n; i++) {
      const [x, y] = [(i % n) - n / 2 + 0.5, Math.floor(i / n) - n / 2 + 0.5];
      const d = Math.hypot(x, y);
      im.data.set([...motionColor(x, y, n / 2), Math.max(0, Math.min(1, n / 2 - d)) * 255], i * 4);
    }
    g.putImageData(im, 0, 0);
  }, []);
  return <canvas ref={ref} width={96} height={96} style={{ width: size, height: size }} role="img" aria-label="Colour key: the colour is the direction of the motion, a stronger colour is a longer one" />;
}
