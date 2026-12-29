import { memo, useEffect, useMemo, useRef, type ReactNode } from 'react';
import { At, Label, Neuron, Wire, curve } from '../../../net';
import { Choice, colorOf, css, num, pct, reducedMotion, usePack, useTheme } from '../../../ui';
import type { PhotoInfo, Run } from './maths';
import './parts.css';

/** Pieces of the board that the phone networks share. Each page has its own layout. */

export function PhotoCanvas({ pixels, size }: { pixels: Float32Array; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const side = Math.sqrt(pixels.length / 3);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(side, side);
    for (let i = 0; i < side * side; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels, side]);
  return <canvas ref={ref} width={side} height={side} style={{ width: size }} aria-hidden="true" />;
}
function Thumb({ path }: { path: string }) {
  const { pack } = usePack<PhotoInfo>(path);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}
export function Photos({ folder, ids, value, onChange }: { folder: string; ids: string[]; value: string; onChange: (id: string) => void }) {
  return (
    <div className="m3-photos">
      <Choice label="Photo" hideLabel value={value} onChange={onChange} options={ids.map((id) => ({ value: id, title: id, label: <Thumb path={`${folder}/${id}`} /> }))} />
    </div>
  );
}

/** Lines from every part on the left to every part on the right. `row` lights the lines into one of them. */
export const Fan = memo(function Fan({ x1, x2, from, to, row, off, color }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean; color?: string }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} color={row === j ? color : undefined} />))}
    </>
  );
});
/** Straight lines: each map goes on alone. */
export function Rows({ x1, x2, ys, row, off, color, strong }: { x1: number; x2: number; ys: number[]; row: number | null; off: boolean; color?: string; strong?: boolean }) {
  return (
    <>
      {ys.map((y, r) => (
        <Wire key={r} d={`M${x1} ${y}H${x2}`} state={row === r ? 'on' : off ? 'off' : 'idle'} color={row === r ? color : undefined} width={row === r ? 2.5 : strong ? 2 : undefined} />
      ))}
    </>
  );
}

/** A large map drawn very small: neighbouring cells are averaged, because skipping cells would look like noise. */
export function shrink(map: Float32Array, side: number, to: number) {
  const k = side / to;
  if (k <= 1) return map;
  const out = new Float32Array(to * to);
  for (let i = 0; i < map.length; i++) out[Math.floor(Math.floor(i / side) / k) * to + Math.floor((i % side) / k)] += map[i] / (k * k);
  return out;
}
/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
export function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const step = Math.max(1, Math.floor(maps.reduce((t, m) => t + m.length, 0) / 12000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.985)] || 1;
}
export const useSmall = (map: Float32Array, side: number, to = 28) => useMemo(() => shrink(map, side, Math.min(side, to)), [map, side, to]);

export function Scale({ x, y, w, limit }: { x: number; y: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={y} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="m3-scale">
        <span>{num(-limit, 1)}</span>
        <span>{num(limit, 1)}</span>
      </div>
    </At>
  );
}

/** The photo as its three colours. */
export function Input({ x, y, gap, pixels, dim }: { x: number; y: number; gap: number; pixels: Float32Array; dim: boolean }) {
  const side = Math.sqrt(pixels.length / 3);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: side * side }, (_, i) => pixels[i * 3 + c] / 255)), [pixels, side]);
  return (
    <>
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={x} y={y + c * gap} size={40} data={planes[c]} rows={side} cols={side} scale="gray" limit={1} label={`${name} part of the photo`} dim={dim} />
          <Label x={x + 20} y={y + c * gap + 43} w={60} name={name} dim={dim} />
        </div>
      ))}
    </>
  );
}

/** A column of maps, each a button. */
export function Column({ x, ys, size, maps, side, limit, name, dim, active, onOver, onOpen, col }: { x: number; ys: (r: number) => number; size: number; maps: Float32Array[]; side: number; limit: number; name: (r: number) => string; dim: (r: number) => boolean; active: (r: number) => boolean; onOver: (r: number) => (on: boolean) => void; onOpen: (r: number) => void; col?: string }) {
  return (
    <div data-col={col}>
      {maps.map((map, r) => (
        <Neuron key={r} x={x} y={ys(r)} size={size} data={map} rows={side} cols={side} limit={limit} label={name(r)} dim={dim(r)} active={active(r)} onOver={onOver(r)} onOpen={() => onOpen(r)} />
      ))}
    </div>
  );
}
export function Heading({ x, y, w = 78, name, size, on, home }: { x: number; y: number; w?: number; name: ReactNode; size?: string; on: boolean; home: boolean }) {
  return <Label x={x} y={y} w={w} name={name} size={size} strong={!home && on} dim={!home && !on} />;
}

/** The ten best answers, with the shares of the untouched network or of a changed run. */
export function Answers({ x, w, bar, ys, photo, names, run, foot, dim, now, onOver, onOpen }: { x: number; w: number; bar: number; ys: (r: number) => number; photo: PhotoInfo; names: Record<string, string>; run: Run | null; foot: number; dim: boolean; now: number | null; onOver: (r: number) => (on: boolean) => void; onOpen: (r: number) => void }) {
  const probs = run?.probs ?? photo.probs;
  return (
    <>
      {photo.classes.map((c, j) => (
        <At key={c} x={x} y={ys(j)} w={w} dim={dim}>
          <button type="button" data-nav="" tabIndex={-1} className="m3-out" data-on={now === j || undefined} onClick={() => onOpen(j)} onPointerEnter={() => onOver(j)(true)} onPointerLeave={() => onOver(j)(false)} onFocus={() => onOver(j)(true)} onBlur={() => onOver(j)(false)} aria-label={`${names[c]}, ${pct(probs[j])}`}>
            <span>
              {names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: bar, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== photo.classes[0] && (
        <At x={x} y={foot} w={w} className="m3-now">
          Now it says {names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}
    </>
  );
}

/** On a screen that shows only part of the board, brings the newly opened block into view. Cards do this for themselves. */
export function useFollow(open: number, home: boolean, x: number, width: number) {
  const anchor = useRef<HTMLSpanElement>(null);
  const shown = useRef(open);
  useEffect(() => {
    const stage = anchor.current?.closest('.nx-stage');
    const same = shown.current === open;
    shown.current = open;
    if (same || !home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: ((x - 60) * stage.scrollWidth) / width, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  return anchor;
}
/** Opening a block with the keyboard moves the focus into it, because the closed block is gone. */
export function useFocusInto(open: number) {
  const next = useRef<string | null>(null);
  useEffect(() => {
    if (next.current) document.querySelector<HTMLElement>(next.current)?.focus({ preventScroll: true });
    next.current = null;
  }, [open]);
  return (selector: string) => (next.current = selector);
}
