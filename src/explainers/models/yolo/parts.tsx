import type { ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { photoUrl } from '../ssd/parts';
import type { PhotoMeta, Shot } from './model';

/** The 416 × 416 frame that the network sees: the photo at the top left, grey around it. The drawing is in frame pixels. */
export function Frame({ shot, id, size, label, faded, children }: { shot: Pack<Shot>; id: string; size: number; label: string; faded?: boolean; children?: ReactNode }) {
  const [w, h] = shot.meta.used;
  return (
    <div className="yo-frame" role="img" aria-label={label} style={{ width: size, height: size }}>
      <img src={photoUrl(id)} alt="" draggable={false} data-faded={faded || undefined} style={{ width: `${(w / 416) * 100}%`, height: `${(h / 416) * 100}%` }} />
      <svg viewBox="0 0 416 416" aria-hidden="true">
        {children}
      </svg>
    </div>
  );
}
/** The lines of one grid. */
export function Lines({ cells }: { cells: number }) {
  const s = 416 / cells;
  const d = Array.from({ length: cells - 1 }, (_, i) => `M${(i + 1) * s} 0V416M0 ${(i + 1) * s}H416`).join('');
  return <path d={d} className="yo-lines" />;
}
export const asInfo = (p: PhotoMeta) => ({ ...p, net: [416, 416] as [number, number] });
