import { BONES, type Joint } from './data';

/** Joints and bones on a photo. `size` is height, then width. A joint under the limit is an empty ring and has no bones. */
export function Skeleton({ size, joints, limit, color, picked, thin, onPick, names, unit }: { size: readonly number[]; joints: Joint[]; limit: number; color: string; picked?: number; thin?: boolean; onPick?: (j: number) => void; names?: string[]; /** Photo pixels per screen pixel. */ unit: number }) {
  const sure = (j: number) => joints[j].score > limit;
  const r = (thin ? 2.6 : 4.2) * unit;
  return (
    <g opacity={thin ? 0.75 : 1}>
      {BONES.filter(([a, b]) => sure(a) && sure(b)).map(([a, b]) => {
        const l = { x1: joints[a].x, y1: joints[a].y, x2: joints[b].x, y2: joints[b].y, strokeLinecap: 'round' as const };
        return (
          <g key={`${a}-${b}`}>
            <line {...l} stroke="#111827" strokeWidth={(thin ? 3 : 5.5) * unit} />
            <line {...l} stroke={color} strokeWidth={(thin ? 1.5 : 3) * unit} />
          </g>
        );
      })}
      {joints.map((q, j) => {
        const on = j === picked;
        const y = Math.min(size[0], q.y);
        return (
          <g key={j} className={onPick && 'kr-joint'} onClick={onPick && ((ev) => (ev.stopPropagation(), onPick(j)))}>
            {onPick && <circle cx={q.x} cy={y} r={11 * unit} fill="transparent" />}
            <circle cx={q.x} cy={y} r={on ? r * 1.6 : r} fill={on ? '#ffd83d' : sure(j) ? color : 'none'} stroke={sure(j) || on ? '#111827' : '#fff'} strokeWidth={1.6 * unit} strokeDasharray={sure(j) ? undefined : `${2 * unit} ${1.6 * unit}`} />
            {names && <title>{`${names[j]} ${q.score.toFixed(1)}`}</title>}
          </g>
        );
      })}
    </g>
  );
}
