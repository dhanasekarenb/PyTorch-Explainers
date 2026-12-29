import { useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { Grid } from '../../ui';
import { BOARD, paint, type Point, type Stroke } from './drawing';

const clamp = (v: number) => Math.min(BOARD, Math.max(0, v));

/** The drawing board. Mouse, pen or finger; or arrow keys, with Space to put the pen down and lift it. */
export function Board({ strokes, onStrokes, example }: { strokes: Stroke[]; onStrokes: (s: Stroke[]) => void; example: Float32Array | null }) {
  const drawing = useRef(false);
  const [pen, setPen] = useState<{ at: Point; down: boolean; show: boolean }>({ at: [16, 4], down: false, show: false });
  const at = (ev: PointerEvent): Point => {
    const b = ev.currentTarget.getBoundingClientRect();
    return [clamp(((ev.clientX - b.left) / b.width) * BOARD), clamp(((ev.clientY - b.top) / b.height) * BOARD)];
  };
  const extend = (p: Point) => onStrokes([...strokes.slice(0, -1), [...(strokes.at(-1) ?? []), p]]);

  const key = (ev: KeyboardEvent) => {
    const d = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[ev.key];
    if (ev.key === ' ') {
      ev.preventDefault();
      if (!pen.down) onStrokes([...strokes, [pen.at]]);
      setPen({ ...pen, down: !pen.down, show: true });
    } else if (d) {
      ev.preventDefault();
      const next: Point = [clamp(pen.at[0] + d[0] * 2), clamp(pen.at[1] + d[1] * 2)];
      if (pen.down) extend(next);
      setPen({ ...pen, at: next, show: true });
    }
  };

  return (
    <div
      className="vit-board"
      role="application"
      tabIndex={0}
      aria-label="Drawing board. Arrow keys move the pen. Space puts it down or lifts it."
      onKeyDown={key}
      onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && setPen((p) => ({ ...p, show: true }))}
      onBlur={() => setPen((p) => ({ ...p, down: false, show: false }))}
      onPointerDown={(ev) => {
        if (ev.button !== 0) return;
        ev.currentTarget.setPointerCapture(ev.pointerId);
        drawing.current = true;
        setPen((p) => ({ ...p, down: false, show: false }));
        onStrokes([...strokes, [at(ev)]]);
      }}
      onPointerMove={(ev) => drawing.current && extend(at(ev))}
      onPointerUp={() => (drawing.current = false)}
      onPointerCancel={() => (drawing.current = false)}
    >
      {example ? (
        <Grid data={example} rows={8} cols={8} scale="gray" limit={1} label="The example digit" />
      ) : (
        <Grid data={paint(strokes, 1.6)} rows={BOARD} cols={BOARD} scale="gray" limit={1} label="Your drawing" />
      )}
      {!example && !strokes.length && <span className="vit-board-hint">Draw a digit, 0 to 9</span>}
      {pen.show && (
        <span
          className="vit-pen"
          data-down={pen.down || undefined}
          style={{ left: `${(pen.at[0] / BOARD) * 100}%`, top: `${(pen.at[1] / BOARD) * 100}%` }}
        />
      )}
    </div>
  );
}
