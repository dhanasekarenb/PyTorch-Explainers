import { useMemo, type ReactNode } from 'react';
import { Card } from '../../net';
import { pct } from '../../ui';
import { Coloured, fit } from './Answer';
import { COLORS, labels, type Scores } from './seg';

export interface Run {
  key: string;
  name: ReactNode;
  scores: Scores;
  counts: number[];
  /** Part of the pixels that keep the name they had in the full model. */
  same?: number;
}
/** Real runs side by side, as small coloured photos. Click one to see it on the board. */
export function RunsCard({ x, y, w, title, runs, value, onPick, src, names, onClose, foot, children }: { x: number; y: number; w: number; title: string; runs: Run[]; value: string; onPick: (key: string) => void; src: string; names: string[]; onClose: () => void; foot: ReactNode; children?: ReactNode }) {
  const maps = useMemo(() => runs.map((r) => labels(r.scores).map), [runs]);
  return (
    <Card x={x} y={y} w={w} title={title} onClose={onClose} foot={foot}>
      {children}
      <div className="fn-sizes" style={{ gridTemplateColumns: 'repeat(3, 1fr)' }}>
        {runs.map((r, i) => {
          const { h, w: width } = r.scores;
          const s = fit(h, width, [150, 112]);
          const top = r.counts.map((n, k) => ({ share: n / (h * width), k })).filter((c) => c.share >= 0.005).sort((p, q) => q.share - p.share);
          return (
            <button key={r.key} type="button" aria-pressed={value === r.key} onClick={() => onPick(r.key)}>
              <b>{r.name}</b>
              <span>{r.same === undefined ? 'the full model' : `${pct(r.same)} of pixels unchanged`}</span>
              <span className="fn-frame" style={{ width: s.w, height: s.h }}>
                <Coloured src={src} map={maps[i]} h={h} w={width} />
              </span>
              {top.slice(0, 3).map(({ share, k }) => (
                <span key={k} className="fn-line">
                  <i className="fn-swatch" style={{ background: COLORS[k] }} /> {names[k]} <em>{pct(share)}</em>
                </span>
              ))}
            </button>
          );
        })}
      </div>
    </Card>
  );
}
