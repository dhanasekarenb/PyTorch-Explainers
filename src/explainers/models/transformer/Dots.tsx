import type { KeyboardEvent, PointerEvent } from 'react';
import { colorOf, css, useTheme, type Scale } from '../../ui';

export interface CellAt {
  /** Row: the token that looks. */
  q: number;
  /** Column: the token it looks at. */
  k: number;
}

/**
 * Transformer Explainer's circle matrix. Rows look, columns are looked at. `rows` and `cols` are filled with values; up to
 * `rowSlots` × `colSlots` places are kept for tokens that are not written yet.
 */
export function Dots({
  data,
  rows,
  cols,
  rowSlots = rows,
  colSlots = cols,
  rowPitch,
  colPitch,
  scale = 'share',
  limit = 1,
  masked,
  shown = rows,
  row,
  col,
  label,
  onOver,
  onPick,
  onEnter,
  pair,
  nav,
}: {
  data: ArrayLike<number>;
  rows: number;
  cols: number;
  rowSlots?: number;
  colSlots?: number;
  rowPitch: number;
  colPitch: number;
  scale?: Scale;
  limit?: number;
  /** Later columns are hidden from every row. */
  masked?: boolean;
  /** Only the first rows are filled in: a result that is still being worked out. */
  shown?: number;
  row?: number;
  col?: number;
  label: string;
  onOver?: (c: CellAt | null) => void;
  /** A circle was pressed. */
  onPick?: (c: CellAt) => void;
  /** Enter or Space. Defaults to nothing. */
  onEnter?: () => void;
  /** Where the arrow keys start from. */
  pair: CellAt;
  /** Part of the board's arrow-key movement. */
  nav?: boolean;
}) {
  const { dark } = useTheme();
  const r = Math.max(2, Math.min(rowPitch, colPitch, 20) / 2 - 1.2);
  // On the board the rest fades. In a card every circle stays readable and the chosen one gets a ring.
  const busy = nav && (row !== undefined || col !== undefined);
  const at = (ev: PointerEvent): CellAt => {
    const b = ev.currentTarget.getBoundingClientRect();
    return {
      q: Math.min(rows - 1, Math.max(0, Math.floor(((ev.clientY - b.top) / b.height) * rowSlots))),
      k: Math.min(cols - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * colSlots))),
    };
  };
  const key = (ev: KeyboardEvent) => {
    if (onEnter && (ev.key === 'Enter' || ev.key === ' ')) {
      ev.preventDefault();
      onEnter();
      return;
    }
    const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[ev.key];
    if (!d || !onPick) return;
    const next = { q: pair.q + d[0], k: pair.k + d[1] };
    // At an edge the key goes on to the board, which moves to the next part.
    if (next.q < 0 || next.k < 0 || next.q >= rows || next.k >= cols) {
      if (!nav) ev.preventDefault();
      return;
    }
    ev.preventDefault();
    ev.stopPropagation();
    onPick(next);
    onOver?.(next);
  };
  const w = colSlots * colPitch;
  const h = rowSlots * rowPitch;
  return (
    <div
      className="tf-dots"
      role="application"
      data-nav={nav ? '' : undefined}
      tabIndex={nav ? -1 : 0}
      aria-label={label}
      style={{ width: w, height: h }}
      onPointerMove={onOver && ((ev) => onOver(at(ev)))}
      onPointerLeave={onOver && (() => onOver(null))}
      onClick={(ev) => {
        onPick?.(at(ev as unknown as PointerEvent));
        if (nav) onEnter?.();
      }}
      onKeyDown={key}
      onFocus={onOver && ((ev) => ev.currentTarget.matches(':focus-visible') && onOver(pair))}
      onBlur={onOver && (() => onOver(null))}
    >
      <svg width={w} height={h} aria-hidden="true">
        {Array.from({ length: rowSlots * colSlots }, (_, i) => {
          const q = Math.floor(i / colSlots);
          const k = i % colSlots;
          const [x, y] = [(k + 0.5) * colPitch, (q + 0.5) * rowPitch];
          if (q >= rows || k >= cols) return <circle key={i} cx={x} cy={y} r={1.4} className="tf-dot-empty" />;
          const off = (busy && q !== row && k !== col) || undefined;
          if (masked && k > q)
            return (
              <g key={i} className="tf-dot-hidden" data-off={off} data-on={(q === row && k === col) || undefined}>
                <circle cx={x} cy={y} r={r} />
                <path d={`M${x - r * 0.62} ${y + r * 0.62}L${x + r * 0.62} ${y - r * 0.62}`} />
              </g>
            );
          return (
            <circle
              key={i}
              cx={x}
              cy={y}
              r={r}
              className="tf-dot"
              fill={q < shown ? css(colorOf(data[q * cols + k] / limit, scale, dark)) : 'var(--panel)'}
              data-off={off}
              data-on={(q === row && k === col) || undefined}
            />
          );
        })}
      </svg>
    </div>
  );
}
