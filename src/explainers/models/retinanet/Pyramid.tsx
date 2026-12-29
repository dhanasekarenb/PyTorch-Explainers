import { memo, useMemo, useState } from 'react';
import { At, Card, Label, Neuron, Pixels, Wire, curve, useSweep, type Cell } from '../../net';
import { Choice, maxAbs, num } from '../../ui';
import { CARD, COL_S, ColumnFan, MapColumn, MapWithSum, Photo, colMid, fitIn, strong, whole } from '../ssd/parts';
import type { Sum } from '../ssd/sums';
import type { Grid, Pyramid, PyramidModel, PyramidPhoto } from './pyramid';
import './pyramid.css';

/** The left half of the board of RetinaNet and FCOS: photo, ResNet, the way down, and the five map sizes. */
export const COLS_X = [196, 250, 304, 358, 412];
export const COLS_END = COLS_X[4] + COL_S;
export const rowY = (k: number) => 132 + k * 126;
const SIDE_X = 506;
const SIDE_S = 34;
export const MAPS_X = 636;
const SIZES = [45, 37, 27, 18, 11];
export const OUT_X = [752, 862] as [number, number];
export const OUT = 92;
export const outH = (l: { rows: number; cols: number }) => Math.min(OUT, (OUT * l.rows) / l.cols);
const tall = (s: number, g: Grid) => (s * g.rows) / g.cols;

export type PyramidTab = 'add' | 'side';
/** What a view of the pyramid may ask the board to light. */
export type PyramidPart = 'photo' | 'col' | 'merged' | 'map';

const head = (x: number, y: number, up: boolean) => `M${x - 5} ${y + (up ? 7 : -7)}L${x} ${y}L${x + 5} ${y + (up ? 7 : -7)}`;

export const PyramidWires = memo(function PyramidWires({ s, calm, col, merged, map, cut, photoH }: { s: Pyramid; calm: boolean; col: { col: number; row: number } | null; merged: number | null; map: number | null; cut: boolean; photoH: number }) {
  const state = (on: boolean) => (on ? 'on' : calm ? 'idle' : 'off');
  const half = (k: number) => (tall(SIDE_S, s.merged[k][0]) * 3 + 4) / 2;
  const x = SIDE_X + SIDE_S / 2;
  const mapBottom = (k: number) => rowY(k) + tall(SIZES[k], s.maps[k][0]) + 4;
  return (
    <>
      {COLS_X.slice(1).map((to, k) => (
        <ColumnFan key={to} x1={COLS_X[k] + COL_S} x2={to} off={!calm} row={col && col.col === k + 1 ? col.row : null} />
      ))}
      {Array.from({ length: 10 }, (_, r) => (
        <Wire key={r} d={curve(166, 92 + photoH / 2, COLS_X[0], colMid(r))} state={state(!!col && col.col === 0 && col.row === r)} />
      ))}
      {[0, 1, 2].map((k) => (
        <g key={k}>
          <Wire d={curve(COLS_X[k + 2] + COL_S, colMid(k * 2 + 1), SIDE_X - 3, rowY(k))} state={state(merged === k)} width={2} />
          <Wire d={`M${SIDE_X + SIDE_S + 3} ${rowY(k)}H${MAPS_X - SIZES[k] - 4}`} state={state(map === k)} width={2} />
          {k < 2 && !cut && <Wire d={`M${x} ${rowY(k + 1) - half(k + 1) - 3}V${rowY(k) + half(k) + 4}${head(x, rowY(k) + half(k) + 4, true)}`} state={state(merged === k)} width={2.5} />}
        </g>
      ))}
      {[2, 3].map((k) => (
        <Wire key={k} d={`M${MAPS_X} ${mapBottom(k)}V${rowY(k + 1) - tall(SIZES[k + 1], s.maps[k + 1][0]) - 23}${head(MAPS_X, rowY(k + 1) - tall(SIZES[k + 1], s.maps[k + 1][0]) - 23, false)}`} state={state(map === k + 1)} width={2} />
      ))}
    </>
  );
});

export function PyramidBoard({ s, m, id, maps, cut, lit, col, merged, map, mark, onCol, onMerged, onMap }: { s: Pyramid; m: PyramidModel; id: string; maps: Grid[][]; cut: boolean; lit: (part: PyramidPart, k?: number, row?: number) => boolean; col: { col: number; row: number } | null; merged: { level: number; row: number } | null; map: { level: number; row: number } | null; mark?: { level: number } & Cell; onCol: (col: number, row: number) => void; onMerged: (level: number, row: number) => void; onMap: (level: number, row: number) => void }) {
  const p = fitIn(s.info, 150, 150);
  const joined = cut ? s.side : s.merged;
  const joinedLimits = useMemo(() => joined.map((g) => strong(g.map((v) => v.data))), [joined]);
  const mapLimits = useMemo(() => maps.map((g) => strong(g.map((v) => v.data))), [maps]);
  return (
    <>
      <Label x={91} y={40} w={150} name="Photo" size={`${s.info.w} × ${s.info.h}`} dim={!lit('photo')} />
      <At x={16} y={92} dim={!lit('photo')}>
        <Photo info={s.info} w={p.w} h={p.h} label={`The ${id} photo`} />
      </At>
      <At x={16} y={92 + p.h + 12} w={150} className="nx-note" dim={!lit('photo')}>
        Not squashed: the network reads it at {s.info.net[1]} × {s.info.net[0]} pixels
      </At>
      <Label x={(COLS_X[0] + COLS_END) / 2} y={4} w={250} name="ResNet-50 finds patterns" strong dim={!lit('col')} />
      {s.columns.map((c, k) => (
        <MapColumn key={k} x={COLS_X[k]} column={c} dim={(r) => !lit('col', k, r)} active={col?.col === k ? col.row : undefined} onOpen={(r) => onCol(k, r)} />
      ))}
      <Label x={SIDE_X + SIDE_S / 2} y={4} w={110} name="The way down" size={cut ? 'is cut' : 'adds from above'} strong dim={!lit('merged')} />
      <Label x={MAPS_X} y={4} w={130} name="Five map sizes" size="four maps of 256" strong dim={!lit('map')} />
      {joined.map((gs, k) =>
        gs.map((g, r) => {
          const h = tall(SIDE_S, g);
          return <Neuron key={`${k}${r}`} x={SIDE_X} y={rowY(k) + (r - 1) * (h + 2) - h / 2} size={SIDE_S} height={h} data={g.data} rows={g.rows} cols={g.cols} limit={joinedLimits[k]} label={`Pyramid level ${k + 1}, map ${m.merged[r]}`} dim={!lit('merged', k)} active={merged?.level === k && merged.row === r} window={mark?.level === k ? mark : undefined} onOpen={() => onMerged(k, r)} />;
        }),
      )}
      {maps.map((gs, k) => {
        const w = SIZES[k];
        const h = tall(w, gs[0]);
        return (
          <div key={k}>
            <At x={MAPS_X - 65} y={rowY(k) - h - 19} w={130} className="sd-size pyr-size" dim={!lit('map', k)}>
              <b>Map {k + 1}</b> {gs[0].rows} × {gs[0].cols}
            </At>
            {gs.map((g, r) => (
              <Neuron key={r} x={MAPS_X - (r % 2 ? -1 : w + 1)} y={rowY(k) - (r < 2 ? h + 1 : -1)} size={w} height={h} data={g.data} rows={g.rows} cols={g.cols} limit={mapLimits[k]} label={`Map size ${k + 1}, map ${m.maps[r]}`} dim={!lit('map', k)} active={map?.level === k && map.row === r} window={mark?.level === k ? mark : undefined} onOpen={() => onMap(k, r)} />
            ))}
          </div>
        );
      })}
    </>
  );
}

const STAGE = ['The photo goes through a 7×7 filter that moves two pixels at a time. The 49 products of each colour are added here.', 'The last step of this stage: a 1×1 filter reads all maps of the step before at one cell, and the shortcut adds the maps from before the block.'];
export function StageCard({ s, view, onClose }: { s: Pyramid; view: { col: number; row: number }; onClose: () => void }) {
  const c = s.columns[view.col];
  const sum = { ...c.sums[view.row], of: c.full } as Sum;
  return (
    <Card x={COLS_X[view.col] + COL_S + 24} y={84} w={CARD} title={`ResNet-50, ${c.name.toLowerCase()}, map ${c.drawn[view.row]}`} onClose={onClose} foot={`${STAGE[Math.min(1, view.col)]} This stage gives ${whole(c.full[0])} × ${whole(c.full[1])} cells. Big maps are drawn smaller here.`}>
      <MapWithSum data={c.maps[view.row]} rows={c.rows} cols={c.cols} sum={sum} name={`Map ${c.drawn[view.row]}`} size={190} />
    </Card>
  );
}

const MADE = ['A 3×3 filter smooths the added maps of the way down. The result is one of the maps the finding filters read.', 'A 3×3 filter reads map size 3 and moves two cells at a time, so the new map has half the rows and columns.', 'A 3×3 filter reads map size 4 after ReLU and again moves two cells at a time. Each cell now stands for a big part of the photo.'];
export function PyramidMapCard({ s, m, photo, maps, view, note, onClose }: { s: Pyramid; m: PyramidModel; photo: PyramidPhoto; maps: Grid[][]; view: { level: number; row: number }; note?: string; onClose: () => void }) {
  const g = maps[view.level][view.row];
  return (
    <Card x={MAPS_X + 60} y={Math.min(300, Math.max(40, rowY(view.level) - 150))} w={CARD} title={`Map size ${view.level + 1}: ${g.rows} × ${g.cols} cells`} onClose={onClose} foot={`${MADE[Math.max(0, view.level - 2)]} ${note ?? ''}`}>
      <MapWithSum data={(note ? s.maps[view.level][view.row] : g).data} rows={g.rows} cols={g.cols} sum={photo.sums.maps[view.level][view.row]} name={`Map ${m.maps[view.row]} of 256`} size={200} />
    </Card>
  );
}

function Shown({ g, limit, at, name, off, onCell }: { off?: boolean; g: Grid; limit: number; at: Cell; name: string; onCell: (c: Cell) => void }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor(v * n)));
    onCell({ row: f((ev.clientY - b.top) / b.height, g.rows), col: f((ev.clientX - b.left) / b.width, g.cols) });
  };
  const w = g.cols > g.rows ? 160 : 140;
  return (
    <div className="sd-shown" data-off={off || undefined}>
      <div className="nx-neuron pyr-pic" style={{ width: w, height: tall(w, g) }} onPointerMove={pick} onPointerDown={pick}>
        <Pixels data={g.data} rows={g.rows} cols={g.cols} limit={limit} />
        <span className="nx-window" style={{ left: `${(at.col / g.cols) * 100}%`, top: `${(at.row / g.rows) * 100}%`, width: `${100 / g.cols}%`, height: `${100 / g.rows}%` }} />
      </div>
      <b>{name}</b>
    </div>
  );
}
/** One step of the way down: the stage's own map plus the grown map from above. */
export function MergeCard({ s, m, photo, view, onTab, cut, change, onCut, onClose }: { s: Pyramid; m: PyramidModel; photo: PyramidPhoto; view: { level: number; row: number; tab: PyramidTab }; onTab: (t: PyramidTab) => void; cut?: boolean; change?: string; onCut?: (on: boolean) => void; onClose: () => void }) {
  const { level: k, row: r } = view;
  const own = s.side[k][r];
  const above = s.above[k]?.[r];
  const tab = above ? view.tab : 'side';
  const n = own.rows * own.cols;
  // The sweep shows about sixty cells spread over the map.
  const count = Math.min(60, n);
  const sweep = useSweep(count, 350, `${k}-${r}-${tab}`);
  const cell = Math.floor(((sweep.at + 0.5) / count) * n);
  return <MergeBody key={`${k}${r}`} {...{ s, m, photo, view, onTab, cut, change, onCut, onClose, k, r, own, above, tab, sweep, cell }} />;
}
function MergeBody({ s, m, photo, onTab, cut, change, onCut, onClose, k, r, own, above, tab, sweep, cell }: Omit<Parameters<typeof MergeCard>[0], 'view'> & { k: number; r: number; own: Grid; above?: Grid; tab: PyramidTab; sweep: ReturnType<typeof useSweep>; cell: number }) {
  const [picked, setPicked] = useState<Cell | null>(null);
  const at = picked && !sweep.playing ? picked : { row: Math.floor(cell / own.cols), col: cell % own.cols };
  const i = at.row * own.cols + at.col;
  const choose = (c: Cell) => {
    if (sweep.playing) sweep.toggle();
    setPicked(c);
  };
  const sum = (cut ? s.side : s.merged)[k][r];
  const limit = maxAbs([strong([own.data]), strong([sum.data])]);
  const stage = s.columns[k + 2];
  return (
    <Card
      x={SIDE_X + SIDE_S + 22}
      y={Math.min(180, Math.max(40, rowY(k) - 130))}
      w={CARD}
      title={`${cut ? 'Cut: p' : 'P'}yramid level ${k + 1}, map ${m.merged[r]} of 256`}
      onClose={onClose}
      playing={tab === 'add' ? sweep.playing : undefined}
      onPlay={tab === 'add' ? sweep.toggle : undefined}
      foot={
        tab === 'side'
          ? `${stage.name} of ResNet has ${whole(photo.sums.lateral[k][r].maps)} maps. A 1×1 filter turns them into 256, so that all levels can be added.${above ? '' : ' This is the top of the pyramid, so nothing comes from above.'}`
          : `The map from above knows better what things are. ${stage.name} knows better where they are. Added together, even the finest map knows both.`
      }
    >
      {above && (
        <div className="sd-tabs">
          <Choice
            label="What to look at"
            hideLabel
            value={tab}
            onChange={onTab}
            options={[
              { value: 'add', label: 'Add the two' },
              { value: 'side', label: `From ${stage.name.toLowerCase()}` },
            ]}
          />
        </div>
      )}
      {tab === 'side' ? (
        <MapWithSum data={own.data} rows={own.rows} cols={own.cols} sum={photo.sums.lateral[k][r]} name={`From ${stage.name.toLowerCase()}`} size={200} />
      ) : (
        <>
          <div className="pyr-add">
            <Shown g={own} limit={limit} at={at} name={`From ${stage.name.toLowerCase()}`} onCell={choose} />
            <span>+</span>
            <Shown g={above!} limit={limit} at={at} name={cut ? 'From above: cut' : 'From above, doubled'} off={cut} onCell={choose} />
            <span>=</span>
            <Shown g={sum} limit={limit} at={at} name="Added" onCell={choose} />
          </div>
          <p className="sd-eq">
            row {at.row}, column {at.col}: {num(own.data[i], 3)} + {cut ? '0' : above!.data[i] < 0 ? `(${num(above!.data[i], 3)})` : num(above!.data[i], 3)} = <b>{num(sum.data[i], 3)}</b>
          </p>
        </>
      )}
      {onCut && above && (
        <div className="sd-leave">
          <p>{cut ? change : 'What if nothing came down from above?'}</p>
          <button type="button" className="xp-btn" onClick={() => onCut(!cut)}>
            {cut ? 'Open the way again' : 'Cut the way down'}
          </button>
        </div>
      )}
    </Card>
  );
}
