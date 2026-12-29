import { useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, type Cell } from '../../net';
import { num, pct } from '../../ui';
import { anchorAt, place, scaled, type Box, type Candidate } from './boxes';
import type { PresetLevel, Ssd, SsdMeta, SsdPhoto } from './data';
import { Presets, px } from './levels';
import { CARD, CandidateCard, MapWithSum, Move, Nine, Scores, fitIn, rowsOf, whole, type CandidateTab, type Column } from './parts';
import type { Sum } from './sums';

export const toPhoto = (s: { info: Ssd['info'] }, b: Box) => scaled(b, s.info.w / s.info.net[1], s.info.h / s.info.net[0]);

export function ColumnCard({ x, column, full, row, onClose, title, foot }: { x: number; column: Column; full: [number, number]; row: number; onClose: () => void; title: string; foot: string }) {
  const sum = { ...column.sums[row], of: full } as Sum;
  return (
    <Card x={x} y={84} w={CARD} title={`${title}, map ${column.drawn[row]}`} onClose={onClose} foot={foot}>
      <MapWithSum data={column.maps[row]} rows={column.rows} cols={column.cols} sum={sum} name={`Map ${column.drawn[row]}`} size={190} />
    </Card>
  );
}

const MADE = [
  'This map is not a new layer. SSD takes a layer from the middle of VGG-16. Its values are much bigger than those of the other maps, so each cell is first brought to length 1 and then scaled by numbers the network learned.',
  'A 1×1 filter reads all 1,024 maps of the layer before at one cell. In VGG-16 this was a fully connected layer. SSD turned it into a filter, so that the map keeps its rows and columns.',
];
export function MapCard({ x, y, model, photo, level, row, out, onOut, onClose, change }: { x: number; y: number; model: Pack<SsdMeta>; photo: Pack<SsdPhoto>; level: number; row: number; out: number | null; onOut: (k: number | null) => void; onClose: () => void; change: string }) {
  const l = model.meta.levels[level];
  const sum = photo.meta.sums.used[level][row];
  const n = l.rows * l.cols * l.per;
  return (
    <Card x={x} y={y} w={CARD} title={`Map ${level + 1}: ${l.rows} × ${l.cols} cells`} onClose={onClose} foot={MADE[level] ?? `A 3×3 filter reads the map before${level < 4 ? ' and moves two cells at a time, so the new map has about half the rows and columns' : ' without a border, so two rows and two columns are lost'}. Each cell now sees a bigger part of the photo.`}>
      <MapWithSum data={rowsOf(photo.get(`map${level}`))[row]} rows={l.rows} cols={l.cols} sum={sum} name={`Map ${model.meta.used[level][row]} of ${whole(l.channels)}`} size={170} />
      <div className="sd-leave">
        <p>{out === level ? change : `This map size offers ${whole(n)} of the 8,732 boxes. What if it was not there?`}</p>
        <button type="button" className="xp-btn" onClick={() => onOut(out === level ? null : level)}>
          {out === level ? 'Put it back' : 'Leave it out'}
        </button>
      </div>
    </Card>
  );
}

/** Point at a cell: its preset boxes, and what the network says about each. */
export function PresetCard({ x, y, s, levels, names, level, cell, onCell, onOpen, onClose, foot }: { x: number; y: number; s: { info: Ssd['info']; best: Float32Array; bestLabel: Float32Array; preset: (a: number) => Box }; levels: PresetLevel[]; names: string[]; level: number; cell: Cell; onCell: (c: Cell) => void; onOpen: (c: Pick<Candidate, 'anchor' | 'label'>) => void; onClose: () => void; foot: string }) {
  const l = levels[level];
  const [over, setOver] = useState<number | null>(null);
  const f = fitIn(s.info, 300, 260);
  const slots = Array.from({ length: l.per }, (_, i) => anchorAt(l, cell.row, cell.col, i));
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    onCell({ row: Math.min(l.rows - 1, Math.max(0, Math.floor(((ev.clientY - b.top) / b.height) * l.rows))), col: Math.min(l.cols - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * l.cols))) });
  };
  return (
    <Card x={x} y={y} w={CARD} title={`Map ${level + 1}: ${l.per} preset boxes at every cell`} onClose={onClose} foot={foot}>
      <div className="sd-row">
        <div className="sd-shown">
          <div onPointerMove={pick} onPointerDown={pick} style={{ cursor: 'crosshair' }}>
            <Presets info={s.info} level={l} w={f.w} h={f.h} cell={cell} boxes={slots.map((a) => toPhoto(s, s.preset(a)))} on={over === null || !slots[over] ? null : toPhoto(s, s.preset(slots[over]))} />
          </div>
          <span>
            row {cell.row}, column {cell.col}. Point at the photo to choose another cell
          </span>
        </div>
        <ul className="sd-list">
          {slots.map((a, i) => {
            const b = s.preset(a);
            return (
              <li key={i} data-on={over === i || undefined} onPointerEnter={() => setOver(i)} onPointerLeave={() => setOver(null)}>
                <button type="button" className="sd-line" onClick={() => onOpen({ anchor: a, label: s.bestLabel[a] })} onFocus={() => setOver(i)} onBlur={() => setOver(null)}>
                  {px(b[2] - b[0])} × {px(b[3] - b[1])}: {names[s.bestLabel[a]]} {pct(s.best[a])}
                </button>
              </li>
            );
          })}
        </ul>
      </div>
      <p className="sd-fact">
        {l.rows} × {l.cols} cells × {l.per} boxes = <strong>{whole(l.rows * l.cols * l.per)} preset boxes</strong> on this map.
      </p>
    </Card>
  );
}

export function PartsLine({ parts, maps }: { parts: ArrayLike<number>; maps: number }) {
  const nine = Array.from(parts).slice(0, 9);
  return (
    <div className="sd-row sd-made">
      <Nine parts={nine} />
      <p className="sd-small">
        Where the score comes from: a 3×3 filter over {whole(maps)} maps. Each cell shows one subtotal. Together {num(nine.reduce((a, b) => a + b, 0), 3)}, plus the bias {num(parts[9], 3)}, makes <b>{num(nine.reduce((a, b) => a + b, 0) + parts[9], 3)}</b>.
      </p>
    </div>
  );
}

export function AnswerCard({ x, y, model, photo, s, c, tab, onTab, onClose }: { x: number; y: number; model: Pack<SsdMeta>; photo: Pack<SsdPhoto>; s: Ssd; c: Pick<Candidate, 'anchor' | 'label'>; tab: CandidateTab; onTab: (t: CandidateTab) => void; onClose: () => void }) {
  const m = model.meta;
  const p = place(m.levels, c.anchor);
  const i = photo.get('pick.anchor').data.indexOf(c.anchor);
  return (
    <CandidateCard
      x={x}
      y={y}
      title={`${m.names[c.label]}: map ${p.level + 1}, row ${p.row}, column ${p.col}, box ${p.slot + 1}`}
      tab={tab}
      tabs={[
        { value: 'score', label: 'Class score' },
        { value: 'move', label: 'Move the box' },
      ]}
      onTab={(t) => onTab(t as CandidateTab)}
      onClose={onClose}
      foot={
        tab === 'score'
          ? 'Every preset box gets 91 scores: background, 80 kinds of things, and 10 numbers that COCO never used. Softmax turns them into shares of 100%. For most boxes nearly all of it goes to background.'
          : `The network never says where a box is. It says how to change the preset box: two numbers move it, two stretch it. Torchvision divides them by ${m.coder.join(', ')} first.`
      }
    >
      {tab === 'score' ? (
        i < 0 ? (
          <p>
            Best object here: {m.names[s.bestLabel[c.anchor]]} with {pct(s.best[c.anchor])}. All 91 scores were saved only for boxes above 10%.
          </p>
        ) : (
          <>
            <Scores logits={photo.get('pick.logits').data.subarray(i * 91, i * 91 + 91)} names={m.names} label={c.label} how="softmax" />
            {c.label === s.bestLabel[c.anchor] && <PartsLine parts={photo.get('pick.parts').data.subarray(i * 10, i * 10 + 10)} maps={m.levels[p.level].channels} />}
          </>
        )
      ) : (
        <Move info={s.info} preset={s.preset(c.anchor)} move={Array.from(s.moves.subarray(c.anchor * 4, c.anchor * 4 + 4))} coder={m.coder} squash />
      )}
    </CandidateCard>
  );
}
