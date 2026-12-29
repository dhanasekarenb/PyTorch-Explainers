import { memo, useEffect, useRef } from 'react';
import type { Pasted } from './data';

/** Colours every pixel whose mask value is above the limit, with a stronger line at the edge. */
export const MaskCanvas = memo(function MaskCanvas({ width, height, things, limit, dim }: { width: number; height: number; things: Array<{ pasted: Pasted; color: string; x: number; y: number; faint?: boolean }>; limit: number; dim?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!;
    cv.width = width;
    cv.height = height;
    const g = cv.getContext('2d')!;
    const im = g.createImageData(width, height);
    for (const { pasted: p, color, x, y, faint } of things) {
      const rgb = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
      const on = (i: number, j: number) => i >= 0 && j >= 0 && i < p.w && j < p.h && p.value[j * p.w + i] > limit;
      const line = Math.max(1, Math.round(width / 330));
      for (let j = 0; j < p.h; j++)
        for (let i = 0; i < p.w; i++) {
          if (!on(i, j)) continue;
          const edge = !on(i - line, j) || !on(i + line, j) || !on(i, j - line) || !on(i, j + line);
          const o = ((y + j) * width + x + i) * 4;
          im.data[o] = rgb[0];
          im.data[o + 1] = rgb[1];
          im.data[o + 2] = rgb[2];
          im.data[o + 3] = faint ? (edge ? 130 : 45) : edge ? 255 : 135;
        }
    }
    g.putImageData(im, 0, 0);
  }, [width, height, things, limit]);
  return <canvas ref={ref} className="mr-mask" data-dim={dim || undefined} aria-hidden="true" />;
});
