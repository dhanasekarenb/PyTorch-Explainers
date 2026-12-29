import { memo, useEffect, useRef, type PointerEvent, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import type { Shot } from './model';

export const url = (id: string) => `${import.meta.env.BASE_URL}explainers-data/sam/${id}.jpg`;

/** Paints one colour per cell over the photo. */
function useCells(rows: number, cols: number, data: ArrayLike<number>, colour: (i: number) => number[]) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!;
    cv.width = cols;
    cv.height = rows;
    const g = cv.getContext('2d')!;
    const im = g.createImageData(cols, rows);
    for (let i = 0; i < data.length; i++) im.data.set(colour(i), i * 4);
    g.putImageData(im, 0, 0);
  }, [data, rows, cols]); // eslint-disable-line react-hooks/exhaustive-deps
  return ref;
}
/** A mask over the photo: what is outside gets dark. */
export const Mask = memo(function Mask({ mask, rows }: { mask: Uint8Array; rows: number }) {
  const ref = useCells(rows, 256, mask, (i) => {
    if (!mask[i]) return [8, 11, 16, 165];
    return mask[i - 1] && mask[i + 1] && mask[i - 256] && mask[i + 256] ? [60, 130, 255, 105] : [255, 216, 61, 255];
  });
  return <canvas ref={ref} className="sa-mask" aria-hidden="true" />;
});
/** Shares over the photo: a bigger share is lighter. */
export const Shares = memo(function Shares({ data, rows, cols }: { data: Float32Array; rows: number; cols: number }) {
  const top = Math.max(...data);
  const ref = useCells(rows, cols, data, (i) => [8, 11, 16, 235 * (1 - Math.sqrt(data[i] / top))]);
  return <canvas ref={ref} className="sa-mask" aria-hidden="true" />;
});

/** The photo at width `w`. With `onPoint` it reports the nearest recorded point. */
export function Photo({ pack, id, w, label, children, onPoint }: { pack: Pack<Shot>; id: string; w: number; label: string; children?: ReactNode; onPoint?: (i: number) => void }) {
  const s = pack.meta;
  const pick = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const at = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor(v * n)));
    onPoint?.(at((ev.clientY - b.top) / b.height, s.rows) * s.cols + at((ev.clientX - b.left) / b.width, s.cols));
  };
  return (
    <span className="sa-photo" role="img" aria-label={label} data-live={onPoint ? '' : undefined} style={{ width: w, height: (w * s.h) / s.w }} onPointerDown={onPoint && pick} onPointerMove={onPoint && ((ev) => void (ev.buttons && pick(ev)))}>
      <img src={url(id)} alt="" draggable={false} />
      {children}
    </span>
  );
}
export function Point({ pack, i, no }: { pack: Pack<Shot>; i: number; no?: boolean }) {
  const s = pack.meta;
  return (
    <span className="sa-point" data-no={no || undefined} style={{ left: `${(s.points[i][0] / s.w) * 100}%`, top: `${(s.points[i][1] / s.h) * 100}%` }}>
      {no ? '−' : '+'}
    </span>
  );
}
