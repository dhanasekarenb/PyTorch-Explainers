import { memo, useEffect, useRef, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import type { Meta } from './model';

/** A 224×224 photo, exactly the pixels that the network got. */
export const Shot = memo(function Shot({ pack, i, size, children }: { pack: Pack<Meta>; i: number; size: number; children?: ReactNode }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(224, 224);
    const px = pack.get('pixels').data;
    const start = i * 224 * 224 * 3;
    for (let k = 0; k < 224 * 224; k++) {
      for (let c = 0; c < 3; c++) im.data[k * 4 + c] = px[start + k * 3 + c];
      im.data[k * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pack, i]);
  return (
    <span className="cl-shot" style={{ width: size, height: size }}>
      <canvas ref={ref} width={224} height={224} role="img" aria-label={`Photo: ${pack.meta.photos[i]}`} />
      {children}
    </span>
  );
});

/** Arrows from one point at their true angles to the photo's arrow. Each pair of arrows lies in one flat plane, so that angle is exact. */
export function Fan({ angles, chosen, size, names }: { angles: number[]; chosen: number; size: number; names: string[] }) {
  const r = size - 34;
  const at = (deg: number, len = r) => [16 + len * Math.cos((deg * Math.PI) / 180), size - 16 - len * Math.sin((deg * Math.PI) / 180)];
  const arrow = (deg: number, key: string | number, kind: string) => {
    const [x, y] = at(deg);
    const a = at(deg - 2.6, r - 11);
    const b = at(deg + 2.6, r - 11);
    return <path key={key} data-kind={kind} d={`M16 ${size - 16}L${x} ${y}M${a[0]} ${a[1]}L${x} ${y}L${b[0]} ${b[1]}`} />;
  };
  const deg = angles[chosen];
  const [ax, ay] = at(0, 52);
  const [bx, by] = at(deg, 52);
  const [tx, ty] = at(deg / 2, 74);
  return (
    <svg className="cl-fan" width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label={`The arrow of “${names[chosen]}” is ${deg.toFixed(1)} degrees away from the photo's arrow.`}>
      {angles.map((a, i) => i !== chosen && arrow(a, i, 'other'))}
      {arrow(0, 'photo', 'photo')}
      {arrow(deg, 'text', 'text')}
      <path data-kind="arc" d={`M${ax} ${ay}A52 52 0 0 0 ${bx} ${by}`} />
      <text x={tx} y={ty} textAnchor="middle">
        {deg.toFixed(1)}°
      </text>
      <text x={size - 20} y={size - 30} textAnchor="end">
        photo
      </text>
    </svg>
  );
}
