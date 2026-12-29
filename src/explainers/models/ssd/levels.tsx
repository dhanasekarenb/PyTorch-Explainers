import type { ReactNode } from 'react';
import { At, Neuron, Pixels, type Cell } from '../../net';
import { num } from '../../ui';
import type { Box, Level } from './boxes';
import { Photo, Rect, strong, type PhotoInfo } from './parts';

/** The parts of a board that repeat for every map size. */
export const MOVE_NAMES = ['move sideways', 'move up or down', 'change width', 'change height'];

/** The photo with the cells of one map over it and the preset boxes of one cell. */
export function Presets({ info, level, w, h, cell, boxes, on }: { info: PhotoInfo; level: Level; w: number; h: number; cell: Cell; boxes: Box[]; on?: Box | null }) {
  const [cw, ch] = [info.w / level.cols, info.h / level.rows];
  const lines = [...Array.from({ length: level.cols - 1 }, (_, i) => `M${(i + 1) * cw} 0V${info.h}`), ...Array.from({ length: level.rows - 1 }, (_, i) => `M0 ${(i + 1) * ch}H${info.w}`)].join('');
  return (
    <Photo info={info} w={w} h={h} faded label={`${level.rows} by ${level.cols} cells over the photo, with the preset boxes of one cell`}>
      <path d={lines} className="sd-grid-lines" vectorEffect="non-scaling-stroke" />
      <rect x={cell.col * cw} y={cell.row * ch} width={cw} height={ch} className="sd-cell" />
      {boxes.map((b, i) => (
        <Rect key={i} box={b} kind="preset" />
      ))}
      {on && <Rect box={on} kind="now" />}
    </Photo>
  );
}

/** What the two filters of one map size say: the best object score of each cell, and the four moves of that box. */
export function Outputs({ x, y, w, h, level, cells, name, dim, mark, onScores, onMoves, moveScale = 'signed' }: { x: [number, number]; y: number; w: number; h: number; level: Level; cells: { score: Float32Array; move: Float32Array[] }; name: string; dim: { scores: boolean; moves: boolean }; mark?: Cell; onScores: () => void; onMoves: () => void; moveScale?: 'signed' | 'share' }) {
  const [a, b] = [(w - 2) / 2, (h - 2) / 2];
  const limit = strong(cells.move);
  return (
    <>
      <Neuron x={x[0]} y={y - h / 2} size={w} height={h} data={cells.score} rows={level.rows} cols={level.cols} scale="share" limit={1} label={`${name}: best object score of each cell`} dim={dim.scores} window={mark} onOpen={onScores} />
      <At x={x[1]} y={y - h / 2} w={w} h={h} dim={dim.moves}>
        <button type="button" data-nav="" tabIndex={-1} className="sd-four" aria-label={`${name}: the four numbers that move each box`} title={`${name}: the four numbers that move each box`} onClick={onMoves}>
          {cells.move.map((m, i) => (
            <span key={i} style={{ width: a, height: b }}>
              <Pixels data={m} rows={level.rows} cols={level.cols} limit={limit} scale={moveScale} />
            </span>
          ))}
        </button>
      </At>
    </>
  );
}
export function Fact({ children }: { children: ReactNode }) {
  return <p className="sd-fact">{children}</p>;
}
export const px = (v: number) => num(v, 0);
