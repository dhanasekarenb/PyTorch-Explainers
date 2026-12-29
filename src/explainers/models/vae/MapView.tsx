import { memo, useEffect, useMemo, useRef, type KeyboardEvent, type PointerEvent } from 'react';
import type { Pack } from '../../engine/pack';
import { useTheme } from '../../ui';
import { decode, type Meta, type Two, type Which } from './model';

/** One colour per kind of clothing, readable on both themes, always next to a name. */
export const COLORS = ['#e8590c', '#1c7ed6', '#c2255c', '#2f9e44', '#9c36b5', '#d9a800', '#7a6a5d', '#0b9aa8', '#5f6bdc', '#c92a2a'];
/** How far the map is drawn to each side. */
export const reachOf = (pack: Pack<Meta>, which: Which) => Math.max(3.2, Math.ceil(pack.meta.models.find((m) => m.name === which)!.reach * 1.03));

const Clothes = memo(function Clothes({ pack, which, size, count }: { pack: Pack<Meta>; which: Which; size: number; count: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const reach = reachOf(pack, which);
  useEffect(() => {
    const cv = ref.current!;
    cv.width = cv.height = count * 28;
    const g = cv.getContext('2d')!;
    for (let r = 0; r < count; r++)
      for (let c = 0; c < count; c++) {
        const made = decode(pack, which, [((c + 0.5) / count) * 2 * reach - reach, reach - ((r + 0.5) / count) * 2 * reach])[3].out.d;
        const im = g.createImageData(28, 28);
        for (let i = 0; i < 784; i++) {
          im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = made[i] * 255;
          im.data[i * 4 + 3] = 255;
        }
        g.putImageData(im, c * 28, r * 28);
      }
  }, [pack, which, reach, count]);
  return <canvas ref={ref} style={{ width: size, height: size }} aria-hidden="true" />;
});
const Dots = memo(function Dots({ pack, which, size }: { pack: Pack<Meta>; which: Which; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { dark } = useTheme();
  const reach = reachOf(pack, which);
  useEffect(() => {
    const cv = ref.current!;
    cv.width = cv.height = size * 2;
    const g = cv.getContext('2d')!;
    const at = pack.get(`${which}.dots`).data;
    const kind = pack.get('dots.label').data;
    g.globalAlpha = dark ? 0.85 : 0.7;
    for (let i = 0; i < kind.length; i++) {
      g.fillStyle = COLORS[kind[i]];
      g.beginPath();
      g.arc(((at[i * 2] + reach) / (2 * reach)) * size * 2, ((reach - at[i * 2 + 1]) / (2 * reach)) * size * 2, 5, 0, 7);
      g.fill();
    }
  }, [pack, which, reach, size, dark]);
  return <canvas ref={ref} style={{ width: size, height: size }} aria-hidden="true" />;
});

/** The two-number map. Dragging walks over it. */
export function MapView({ pack, which, size, show, z, mean, spread, onWalk }: { pack: Pack<Meta>; which: Which; size: number; show: 'dots' | 'clothes'; z: Two; mean: Two | null; spread: Two | null; onWalk: (z: Two) => void }) {
  const reach = reachOf(pack, which);
  const px = (v: number) => ((v + reach) / (2 * reach)) * size;
  const py = (v: number) => ((reach - v) / (2 * reach)) * size;
  const walk = (ev: PointerEvent) => {
    if (ev.type === 'pointermove' && !(ev.buttons & 1)) return;
    const b = ev.currentTarget.getBoundingClientRect();
    if (ev.type === 'pointerdown') ev.currentTarget.setPointerCapture(ev.pointerId);
    const f = (v: number, s: number) => Math.min(1, Math.max(0, v / s)) * 2 * reach - reach;
    onWalk([f(ev.clientX - b.left, b.width), -f(ev.clientY - b.top, b.height)]);
  };
  const key = (ev: KeyboardEvent) => {
    const d = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1] }[ev.key];
    if (!d) return;
    ev.preventDefault();
    ev.stopPropagation();
    const c = (v: number) => Math.min(reach, Math.max(-reach, v));
    onWalk([c(z[0] + d[0] * reach * 0.03), c(z[1] + d[1] * reach * 0.03)]);
  };
  const lines = useMemo(() => [-1, 0, 1].map((k) => k * (reach > 4 ? Math.round(reach / 2) : 2)), [reach]);
  return (
    <div className="va-map" style={{ width: size, height: size }} role="application" tabIndex={0} aria-label={`The map. You are at ${z[0].toFixed(2)}, ${z[1].toFixed(2)}. Arrow keys walk.`} onPointerDown={walk} onPointerMove={walk} onKeyDown={key}>
      {show === 'clothes' ? <Clothes pack={pack} which={which} size={size} count={15} /> : <Dots pack={pack} which={which} size={size} />}
      <svg viewBox={`0 0 ${size} ${size}`} aria-hidden="true" data-over={show === 'clothes' || undefined}>
        {lines.map((v) => (
          <g key={v}>
            {show === 'dots' && <path d={`M${px(v)} 0V${size}M0 ${py(v)}H${size}`} className="va-grid" data-zero={v === 0 || undefined} />}
            <text x={px(v)} y={size - 5}>{v}</text>
            {v !== 0 && <text x={13} y={py(v) + 4}>{v}</text>}
          </g>
        ))}
        {mean && spread && (
          <>
            <ellipse cx={px(mean[0])} cy={py(mean[1])} rx={Math.max(3, (spread[0] / reach) * size)} ry={Math.max(3, (spread[1] / reach) * size)} className="va-spread" />
            <path d={`M${px(mean[0]) - 5} ${py(mean[1])}h10M${px(mean[0])} ${py(mean[1]) - 5}v10`} className="va-mean" />
          </>
        )}
        <circle cx={px(z[0])} cy={py(z[1])} r={8} className="va-here" />
      </svg>
    </div>
  );
}
