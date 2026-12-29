import { useEffect, useRef } from 'react';
import { WIN, patchOf, type At, type Step } from './data';
import { photoUrl } from '../swin/parts';

export type Kind = 'near' | Step;

/** The photo with everything one patch can hear in one step. With shares, stronger purple means it takes more from there. */
export function LookPhoto({ pixels, size, kind, side, stride = 1, at, g = 0, k, share, dots }: { pixels: Float32Array; size: number; kind: Kind; side: number; stride?: number; at: At; g?: number; k?: number; share?: Float32Array; dots?: At[] }) {
  const p = 224 / side;
  const box = (a: At, u = p) => ({ x: a.col * u, y: a.row * u, width: u, height: u });
  const cells = kind === 'near' ? [] : Array.from({ length: 49 }, (_, c) => patchOf(kind, side, g, c));
  // On a fine map, lines around every patch would hide the shares: one frame around the block, and thin lines around grid patches.
  const first = cells[0];
  const edge = kind === 'w' && side > 14 ? `M${first.col * p} ${first.row * p}h${p * WIN}v${p * WIN}h${-p * WIN}z` : null;
  const thin = kind === 'g' && side > 14;
  const most = share ? Math.max(...share) : 1;
  // The filter reads the map that comes in, which is finer when the block halves it.
  const u = p / stride;
  const near = { x: (at.col * stride - 1) * u, y: (at.row * stride - 1) * u, w: 3 * u };
  const hole = kind === 'near' ? `M${near.x} ${near.y}h${near.w}v${near.w}h${-near.w}z` : cells.map((c) => `M${c.col * p} ${c.row * p}h${p}v${p}h${-p}z`).join('');
  return (
    <svg viewBox="0 0 224 224" width={size} height={size} aria-hidden="true" className="sw-photo mx-photo">
      <image href={photoUrl(pixels)} width={224} height={224} />
      <path className="mx-veil" fillRule="evenodd" d={`M0 0H224V224H0Z${hole}`} />
      {share && cells.map((c, i) => <rect key={i} {...box(c)} fill="var(--sw-share)" opacity={0.88 * (share[i] / most) ** 0.6} />)}
      {!thin && <path className="mx-edge-under" d={edge ?? hole} />}
      <path className="mx-edge" data-thin={thin || undefined} d={edge ?? hole} />
      {dots?.map((d, i) => <circle key={i} className="mx-dot" cx={(d.col + 0.5) * p} cy={(d.row + 0.5) * p} r={4} />)}
      {k !== undefined && kind !== 'near' && <rect {...box(cells[k])} className="sw-looked" />}
      <rect {...box(at)} className="sw-looker" />
    </svg>
  );
}

/** The 49 patches of a group, cut out of the photo and put side by side: a close-up, or a coarse copy of the whole photo. */
export function Together({ pixels, step, side, g, size }: { pixels: Float32Array; step: Step; side: number; g: number; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const p = 224 / side;
  useEffect(() => {
    const c = ref.current!.getContext('2d')!;
    const im = c.createImageData(p * WIN, p * WIN);
    for (let i = 0; i < 49; i++) {
      const at = patchOf(step, side, g, i);
      for (let y = 0; y < p; y++)
        for (let x = 0; x < p; x++) {
          const from = ((at.row * p + y) * 224 + at.col * p + x) * 3;
          const to = ((Math.floor(i / WIN) * p + y) * p * WIN + (i % WIN) * p + x) * 4;
          for (let k = 0; k < 3; k++) im.data[to + k] = pixels[from + k];
          im.data[to + 3] = 255;
        }
    }
    c.putImageData(im, 0, 0);
  }, [pixels, step, side, g, p]);
  return <canvas ref={ref} width={p * WIN} height={p * WIN} style={{ width: size, height: size }} className="mx-together" />;
}

/** The dials of the drawn channels, as levels from closed to open. */
export function Dials({ dials, size, now }: { dials: number[]; size: [w: number, h: number]; now?: number }) {
  const [w, h] = size;
  const u = w / dials.length;
  return (
    <svg className="mx-dials" width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
      {dials.map((d, i) => (
        <g key={i} data-now={i === now || undefined}>
          <rect x={i * u + 1.5} y={0.5} width={u - 3} height={h - 1} className="mx-dial-back" />
          <rect x={i * u + 1.5} y={0.5 + (1 - d) * (h - 1)} width={u - 3} height={d * (h - 1)} className="mx-dial" />
        </g>
      ))}
    </svg>
  );
}
