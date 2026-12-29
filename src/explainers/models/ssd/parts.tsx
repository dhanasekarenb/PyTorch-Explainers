import { memo, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { At, Card, Label, Neuron, Pixels, Wire, curve, type Cell } from '../../net';
import { Choice, Player, colorOf, css, inkOn, maxAbs, num, pct, useTheme, type Scale } from '../../ui';
import { area, decode, overlap, sigmoid, softmax, type Box, type Candidate, type Finished, type Judged, type Limits } from './boxes';
import { solve, type Sum } from './sums';
import './ssd.css';

/** Parts shared by the four one-look detectors: photos with boxes, the way from candidates to answers, and the cards about them. */
export interface PhotoInfo {
  id: string;
  credit: string;
  /** Size of the photo, and the size the network sees. */
  w: number;
  h: number;
  net: [height: number, width: number];
}
export const CARD = 580;
export const whole = (v: number) => v.toLocaleString('en');
export const signed = (v: number, d = 2) => (v < 0 ? `(${num(v, d)})` : num(v, d));
const plus = (v: number, d = 2) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
export const photoUrl = (id: string) => `/explainers-data/ssd/${id}.jpg`;
/** The biggest size that fits. */
export const fitIn = (p: PhotoInfo, w: number, h: number) => {
  const k = Math.min(w / p.w, h / p.h);
  return { w: p.w * k, h: p.h * k };
};

/* ---------------------------------------------------------------- photo with boxes */

/** The photo, with an SVG over it in photo pixels. `w` and `h` may squash it, as SSD does. */
export function Photo({ info, w, h, faded, children, label, style, ...events }: { info: PhotoInfo; w: number; h: number; faded?: boolean; children?: ReactNode; label: string; style?: CSSProperties; onPointerMove?: (ev: React.PointerEvent<HTMLDivElement>) => void; onPointerDown?: (ev: React.PointerEvent<HTMLDivElement>) => void; onPointerLeave?: () => void }) {
  return (
    <div className="sd-photo" role="img" aria-label={label} data-faded={faded || undefined} style={{ width: w, height: h, ...style }} {...events}>
      <img src={photoUrl(info.id)} alt="" draggable={false} />
      <svg viewBox={`0 0 ${info.w} ${info.h}`} preserveAspectRatio="none" aria-hidden="true">
        {children}
      </svg>
    </div>
  );
}
export function Rect({ box, kind = 'keep', ...events }: { box: Box; kind?: 'keep' | 'out' | 'preset' | 'faint' | 'now' | 'pick'; onPointerEnter?: () => void; onPointerLeave?: () => void; onClick?: () => void }) {
  const at = { x: box[0], y: box[1], width: Math.max(0.5, box[2] - box[0]), height: Math.max(0.5, box[3] - box[1]) };
  return (
    <g className="sd-rect" data-kind={kind} data-live={events.onClick ? '' : undefined} {...events}>
      <rect {...at} className="sd-rect-edge" vectorEffect="non-scaling-stroke" />
      <rect {...at} vectorEffect="non-scaling-stroke" />
    </g>
  );
}
/** Many boxes at once, on a canvas. */
export const ManyBoxes = memo(function ManyBoxes({ boxes, info, w, h, strength }: { boxes: Box[]; info: PhotoInfo; w: number; h: number; strength: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!;
    const k = 2;
    cv.width = w * k;
    cv.height = h * k;
    const g = cv.getContext('2d')!;
    g.strokeStyle = `rgb(255 216 61 / ${strength})`;
    g.lineWidth = 1.6;
    const [sx, sy] = [(w * k) / info.w, (h * k) / info.h];
    for (const b of boxes) g.strokeRect(b[0] * sx, b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
  }, [boxes, info, w, h, strength]);
  return <canvas ref={ref} className="sd-many" style={{ width: w, height: h }} aria-hidden="true" />;
});

export function Photos({ photos, value, onChange }: { photos: PhotoInfo[]; value: string; onChange: (id: string) => void }) {
  return (
    <div className="sd-photos">
      <Choice label="Photo" hideLabel value={value} onChange={onChange} options={photos.map((p) => ({ value: p.id, title: p.id, label: <img src={photoUrl(p.id)} width={40} height={40} alt="" /> }))} />
    </div>
  );
}

/** Score limit and overlap limit. */
export function LimitControls({ limits, own, min, reset = "Use torchvision's", onChange }: { limits: Limits; own: Limits; min: number; reset?: string; onChange: (l: Limits) => void }) {
  const same = Math.abs(limits.score - own.score) < 1e-9 && limits.iou === own.iou;
  return (
    <div className="sd-limits">
      <label>
        Score above <output>{pct(limits.score)}</output>
        <input type="range" min={min} max={0.95} step={0.01} value={limits.score} onChange={(ev) => onChange({ ...limits, score: Number(ev.target.value) })} />
      </label>
      <label>
        Overlap up to <output>{pct(limits.iou)}</output>
        <input type="range" min={0.05} max={0.95} step={0.05} value={limits.iou} onChange={(ev) => onChange({ ...limits, iou: Number(ev.target.value) })} />
      </label>
      <button type="button" className="xp-btn" disabled={same} onClick={() => onChange(own)} title={`Score above ${pct(own.score)}, overlap up to ${pct(own.iou)}`}>
        {reset}
      </button>
    </div>
  );
}

/* ---------------------------------------------------------------- from candidates to answers */

export const RESULT_X = 1004;
export const TILE = 226;
export const FINAL_X = 1274;
export const FINAL = 312;
const TILE_Y = 92;
const TILE_H = 226;
export const SECOND_Y = 392;
const LISTED = 9;
export const same = (a: Candidate | null | undefined, b: Candidate | null | undefined) => !!a && !!b && a.anchor === b.anchor && a.label === b.label;
export const secondY = (info: PhotoInfo) => TILE_Y + fitIn(info, TILE, TILE_H).h + 78;

/** The right end of every board: all candidates, doubles out, and the photo with its answers. */
export function Results({ info, names, all, done, hover, onHover, onOpen, onDoubles, dim, lowest, picked }: { info: PhotoInfo; names: string[]; all: Candidate[]; done: Finished; hover: Candidate | null; onHover: (c: Candidate | null) => void; onOpen: (c: Candidate) => void; onDoubles: () => void; dim: (part: 'all' | 'doubles' | 'final') => boolean; lowest: number; picked?: Candidate | null }) {
  const t = fitIn(info, TILE, TILE_H);
  const f = fitIn(info, FINAL, 330);
  const boxes = useMemo(() => all.map((c) => c.box), [all]);
  const tx = RESULT_X + (TILE - t.w) / 2;
  const fx = FINAL_X + (FINAL - f.w) / 2;
  const y2 = secondY(info);
  const listY = TILE_Y + f.h + 12;
  const listed = Math.min(LISTED, Math.floor((640 - listY) / 25));
  const now = hover ?? picked ?? null;
  const events = (c: Candidate) => ({ onPointerEnter: () => onHover(c), onPointerLeave: () => onHover(null), onClick: () => onOpen(c) });
  return (
    <>
      <Label x={RESULT_X + TILE / 2} y={TILE_Y - 44} w={TILE} name="All candidates" size={`${whole(all.length)} above ${pct(lowest)}`} dim={dim('all')} />
      <At x={tx} y={TILE_Y} dim={dim('all')}>
        <div className="sd-stack">
          <Photo info={info} w={t.w} h={t.h} faded label={`${all.length} candidate boxes drawn on the photo`} />
          <ManyBoxes boxes={boxes} info={info} w={t.w} h={t.h} strength={all.length > 1500 ? 0.12 : all.length > 400 ? 0.25 : 0.5} />
          {now && (
            <svg className="sd-over" viewBox={`0 0 ${info.w} ${info.h}`} preserveAspectRatio="none" aria-hidden="true">
              <Rect box={now.box} kind="now" />
            </svg>
          )}
        </div>
      </At>
      <Label x={RESULT_X + TILE / 2} y={y2 - 44} w={TILE} name="Doubles out" size={`${whole(done.strong.length)} above your limit, ${whole(done.doubles.length)} are doubles`} dim={dim('doubles')} />
      <At x={tx} y={y2} dim={dim('doubles')}>
        <button type="button" className="sd-tile" data-nav="" tabIndex={-1} aria-label="See how doubles are removed" title="See how doubles are removed" onClick={onDoubles}>
          <Photo info={info} w={t.w} h={t.h} faded label="Kept boxes are yellow, doubles are red">
            {done.doubles.slice(0, 150).map((c, i) => (
              <Rect key={i} box={c.box} kind="out" />
            ))}
            {done.kept.slice(0, 100).map((c, i) => (
              <Rect key={i} box={c.box} kind="keep" />
            ))}
          </Photo>
        </button>
      </At>
      <Label x={FINAL_X + FINAL / 2} y={TILE_Y - 44} w={FINAL} name="Answer" size={done.kept.length ? `${whole(done.kept.length)} ${done.kept.length === 1 ? 'box' : 'boxes'} left` : 'nothing found above your limit'} strong dim={dim('final')} />
      <At x={fx} y={TILE_Y} dim={dim('final')}>
        <Photo info={info} w={f.w} h={f.h} label={`The photo with ${done.kept.length} answers`}>
          {[...done.kept.slice(0, 100)].reverse().map((c) => (
            <Rect key={`${c.anchor}-${c.label}`} box={c.box} kind={now ? (same(now, c) ? 'now' : 'faint') : 'keep'} {...events(c)} />
          ))}
        </Photo>
      </At>
      <At x={FINAL_X} y={listY} w={FINAL} dim={dim('final')}>
        <div className="sd-answers">
          {done.kept.slice(0, listed).map((c) => (
            <button key={`${c.anchor}-${c.label}`} type="button" data-nav="" tabIndex={-1} data-on={same(now, c) || undefined} {...events(c)} onFocus={() => onHover(c)} onBlur={() => onHover(null)}>
              <b>{names[c.label]}</b>
              <i>
                <i style={{ transform: `scaleX(${c.score})` }} />
              </i>
              <span className="xp-num">{pct(c.score)}</span>
              <small>map {c.level + 1}</small>
            </button>
          ))}
          {done.kept.length > listed && <p>and {whole(done.kept.length - listed)} weaker {done.kept.length - listed === 1 ? 'box' : 'boxes'}</p>}
        </div>
      </At>
    </>
  );
}
/** The lines between those three pictures. */
export function ResultWires({ info, on }: { info: PhotoInfo; on: boolean }) {
  const t = fitIn(info, TILE, TILE_H);
  const y2 = secondY(info);
  const x = RESULT_X + TILE / 2;
  const right = RESULT_X + (TILE + t.w) / 2;
  const f = fitIn(info, FINAL, 330);
  return (
    <>
      <Wire d={`M${x} ${TILE_Y + t.h}V${y2 - 46}`} state={on ? 'idle' : 'off'} width={2} />
      <Wire d={curve(right, y2 + t.h / 2, FINAL_X + (FINAL - f.w) / 2, TILE_Y + f.h / 2)} state={on ? 'idle' : 'off'} width={2} />
    </>
  );
}
export const tileMiddle = (info: PhotoInfo) => TILE_Y + fitIn(info, TILE, TILE_H).h / 2;
export const tileLeft = (info: PhotoInfo) => RESULT_X + (TILE - fitIn(info, TILE, TILE_H).w) / 2;

/* ---------------------------------------------------------------- maps on the board */

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
export function strong(maps: ArrayLike<number>[]) {
  const some: number[] = [];
  const all = maps.reduce((t, m) => t + m.length, 0);
  const step = Math.max(1, Math.floor(all / 20000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.985)] || 1;
}
export const COL_S = 40;
export const COL_TOP = 92;
export const COL_GAP = 56;
export const colMid = (r: number) => COL_TOP + r * COL_GAP + COL_S / 2;
export interface Column {
  name: string;
  size: string;
  /** Numbers of the maps that are drawn. */
  drawn: number[];
  maps: Float32Array[];
  rows: number;
  cols: number;
  sums: Sum[];
}
/** A layer of the backbone: ten maps, one above the other. */
export function MapColumn({ x, column, dim, active, onOpen }: { x: number; column: Column; dim: (row: number) => boolean; active?: number; onOpen: (row: number) => void }) {
  const limit = useMemo(() => strong(column.maps), [column]);
  const height = column.cols > column.rows ? (COL_S * column.rows) / column.cols : COL_S;
  return (
    <>
      <Label x={x + COL_S / 2} y={40} w={58} name={column.name} size={column.size} strong={active !== undefined} dim={dim(-1)} />
      {column.maps.map((m, r) => (
        <Neuron key={r} x={x} y={colMid(r) - height / 2} size={COL_S} height={height} data={m} rows={column.rows} cols={column.cols} limit={limit} label={`${column.name}, map ${column.drawn[r]}`} dim={dim(r)} active={active === r} onOpen={() => onOpen(r)} />
      ))}
    </>
  );
}
export const ColumnFan = memo(function ColumnFan({ x1, x2, off, row }: { x1: number; x2: number; off: boolean; row: number | null }) {
  const ten = Array.from({ length: 10 }, (_, i) => colMid(i));
  return (
    <g opacity={row === null ? 0.5 : 1}>
      {ten.flatMap((a, i) => ten.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off ? 'off' : 'idle'} />))}
    </g>
  );
});
export function rowsOf(a: { data: Float32Array; shape: number[] }) {
  const k = a.data.length / a.shape[0];
  return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
}

/* ---------------------------------------------------------------- card: a sum */

function Tint({ v, limit, scale = 'signed', children }: { v: number; limit: number; scale?: Scale; children: ReactNode }) {
  const { dark } = useTheme();
  const c = colorOf(v / limit, scale, dark);
  return (
    <span className="sd-tint" style={{ background: css(c), color: inkOn(c) }}>
      {children}
    </span>
  );
}
/** Nine subtotals, one for each place under the filter. */
export function Nine({ parts, digits = 2 }: { parts: ArrayLike<number>; digits?: number }) {
  const top = maxAbs(parts);
  return (
    <div className="sd-nine" role="img" aria-label="Nine subtotals, one for each place under the filter">
      {Array.from(parts, (v, i) => (
        <Tint key={i} v={v} limit={top}>
          {num(v, digits)}
        </Tint>
      ))}
    </div>
  );
}
const COLORS = ['red', 'green', 'blue'];
/** How one saved cell came about, down to the drawn value. */
export function SumBody({ sum, before = 'map' }: { sum: Sum; before?: string }) {
  const s = solve(sum);
  const d = Math.max(Math.abs(s.out), Math.abs(s.total)) < 1 ? 3 : 2;
  if (sum.raw !== undefined)
    return (
      <div className="sd-eq sd-eq--left">
        value from the backbone: {num(sum.raw, 3)}
        <br />
        length of all {sum.maps} values at this cell: {num(sum.length!, 2)}
        <br />
        scaled to length 1: {num(sum.raw, 3)} ÷ {num(sum.length!, 2)} = {num(s.normed, 4)}
        <br />
        times this map's learned scale: {num(s.normed, 4)} × {num(sum.scale!, 3)} = <b>{num(s.out, 3)}</b>
      </div>
    );
  const parts = sum.parts ?? sum.colors;
  const total = (
    <>
      {sum.bias ? <>bias {plus(sum.bias, 3)}, </> : null}sum {num(s.total, 3)}
    </>
  );
  return (
    <div className="sd-sum">
      {sum.parts ? (
        <div className="sd-shown">
          <Nine parts={sum.parts} digits={d} />
          <span>nine places, each over {whole(sum.maps)} maps</span>
        </div>
      ) : (
        <table className="sd-terms">
          <tbody>
            {sum.colors
              ? sum.colors.map((v, i) => (
                  <tr key={i}>
                    <td>{COLORS[i]}, 49 products</td>
                    <td>{num(v, 3)}</td>
                  </tr>
                ))
              : sum.top!.map(([m, v, w]) => (
                  <tr key={m}>
                    <td>
                      {before} {m}: {num(v, 3)} × {signed(w, 3)}
                    </td>
                    <td>{num(v * w, 3)}</td>
                  </tr>
                ))}
            {!!sum.top && sum.maps > sum.top.length && (
              <tr>
                <td>all {whole(sum.maps - sum.top.length)} others</td>
                <td>{num(sum.rest!, 3)}</td>
              </tr>
            )}
          </tbody>
        </table>
      )}
      <div className="sd-eq sd-eq--left">
        {parts && sum.parts ? 'the nine together, ' : ''}
        {total}
        {sum.line && (
          <>
            <br />
            batch norm: {num(s.total, 3)} × {num(sum.line[0], 3)} {plus(sum.line[1], 3)} = {num(s.normed, 3)}
          </>
        )}
        {sum.add !== null && sum.add !== undefined && (
          <>
            <br />
            shortcut: {num(s.normed, 3)} {plus(sum.add, 3)} = {num(s.joined, 3)}
          </>
        )}
        <br />
        {sum.act === 'relu' ? 'ReLU, below 0 becomes 0: ' : sum.act === 'relu6' ? 'ReLU6, kept from 0 to 6: ' : sum.act === 'hardswish' ? 'Hardswish, x × ReLU6(x + 3) ÷ 6: ' : 'no activation: '}
        <b>{num(s.out, 3)}</b>
      </div>
    </div>
  );
}
/** A map with the explained cell marked, beside its sum. */
export function MapWithSum({ data, rows, cols, limit, sum, name, before, size = 180 }: { data: Float32Array; rows: number; cols: number; limit?: number; sum: Sum; name: string; before?: string; size?: number }) {
  // A map may be drawn smaller than it is, so the mark is placed by share. The full size is not needed for that.
  const w = cols >= rows ? size : (size * cols) / rows;
  const h = rows >= cols ? size : (size * rows) / cols;
  const full = (sum as Sum & { of?: [number, number] }).of ?? [rows, cols];
  return (
    <div className="sd-row">
      <div className="sd-shown">
        <div className="nx-neuron" style={{ width: w, height: h }}>
          <Pixels data={data} rows={rows} cols={cols} limit={limit} />
          <span className="nx-window" style={{ left: `${(sum.cell[1] / full[1]) * 100}%`, top: `${(sum.cell[0] / full[0]) * 100}%`, width: `${100 / cols}%`, height: `${100 / rows}%` }} />
        </div>
        <b>{name}</b>
        <span>strongest cell: row {sum.cell[0]}, column {sum.cell[1]}</span>
      </div>
      <SumBody sum={sum} before={before} />
    </div>
  );
}

/* ---------------------------------------------------------------- card: one candidate */

export type CandidateTab = 'score' | 'move' | 'doubles';
/** Class scores from the network's raw numbers: softmax with "background", or one sigmoid per class. */
export function Scores({ logits, names, label, how }: { logits: ArrayLike<number>; names: string[]; label: number; how: 'softmax' | 'sigmoid' }) {
  const shares = useMemo(() => (how === 'softmax' ? softmax(logits) : Array.from(logits, sigmoid)), [logits, how]);
  const order = useMemo(() => shares.map((_, i) => i).filter((i) => names[i] !== 'N/A' && (how === 'softmax' || i > 0)).sort((a, b) => shares[b] - shares[a]), [shares, names, how]);
  const rows = order.slice(0, 5);
  if (!rows.includes(label)) rows[4] = label;
  if (how === 'softmax' && !rows.includes(0)) rows[rows[3] === label ? 4 : 3] = 0;
  const e = rows.map((i) => Math.exp(logits[i]));
  const rest = Array.from(logits).reduce((t, v) => t + Math.exp(v), 0) - e.reduce((a, b) => a + b, 0);
  const big = (v: number) => (v >= 1000 ? whole(Math.round(v)) : num(v, v < 0.1 ? 4 : 2));
  return (
    <table className="sd-scores">
      <thead>
        <tr>
          <th scope="col">class</th>
          <th scope="col">score</th>
          <th scope="col">{how === 'softmax' ? 'e to the score' : '1 ÷ (1 + e^−score)'}</th>
          <th scope="col">share</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((i, r) => (
          <tr key={i} data-on={i === label || undefined}>
            <td>{i === 0 ? 'background' : names[i]}</td>
            <td>{num(logits[i], 3)}</td>
            <td>{how === 'softmax' ? big(e[r]) : num(shares[i], 4)}</td>
            <td>
              <i style={{ transform: `scaleX(${shares[i]})` }} />
              {pct(shares[i])}
            </td>
          </tr>
        ))}
        {how === 'softmax' && (
          <tr>
            <td>{logits.length - rows.length} others</td>
            <td />
            <td>{big(rest)}</td>
            <td>
              <i style={{ transform: `scaleX(${1 - rows.reduce((t, i) => t + shares[i], 0)})` }} />
              {pct(Math.max(0, 1 - rows.reduce((t, i) => t + shares[i], 0)))}
            </td>
          </tr>
        )}
      </tbody>
    </table>
  );
}

const MOVE_STEPS = ['not moved yet', 'move sideways', 'move up or down', 'change the width', 'change the height'];
/** The preset box walks to its place in four steps, with torchvision's formula. */
export function Move({ info, preset, move, coder, squash }: { info: PhotoInfo; preset: Box; move: number[]; coder: number[]; squash: boolean }) {
  const [step, setStep] = useState(0);
  useEffect(() => setStep(0), [preset]);
  useEffect(() => {
    if (step >= 4 || document.documentElement.dataset.reducedMotion !== undefined) return;
    const t = setTimeout(() => setStep(step + 1), 1300);
    return () => clearTimeout(t);
  }, [step]);
  const d = decode(preset, move, coder);
  const part = decode(preset, move.map((v, i) => (i < step ? v : 0)), coder).box;
  const [sx, sy] = [info.w / info.net[1], info.h / info.net[0]];
  const px = (b: Box): Box => [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy];
  const f = fitIn(info, 200, 190);
  const [mx, my] = [preset[0] + d.w / 2, preset[1] + d.h / 2];
  const by = (v: number, c: number) => (c === 1 ? num(v, 3) : `${num(v, 3)} ÷ ${c}`);
  const lines = [
    <>x: {num(mx, 1)} + ({by(move[0], coder[0])}) × {num(d.w, 1)} = {num(d.cx, 1)}</>,
    <>y: {num(my, 1)} + ({by(move[1], coder[1])}) × {num(d.h, 1)} = {num(d.cy, 1)}</>,
    <>w: {num(d.w, 1)} × e^({by(move[2], coder[2])}) = {num(d.nw, 1)}</>,
    <>h: {num(d.h, 1)} × e^({by(move[3], coder[3])}) = {num(d.nh, 1)}</>,
  ];
  return (
    <div className="sd-row">
      <div className="sd-shown">
        <Photo info={info} w={f.w} h={f.h} label="The box on its way" faded>
          <Rect box={px(preset)} kind="preset" />
          <Rect box={px(part)} kind="now" />
        </Photo>
        <span>dashed: the preset box. yellow: {MOVE_STEPS[step]}</span>
      </div>
      <div className="sd-moves">
        {lines.map((l, i) => (
          <button key={i} type="button" className="sd-line" data-on={step === i + 1 || undefined} data-done={step > i || undefined} onClick={() => setStep(i + 1)}>
            {l}
          </button>
        ))}
        <button type="button" className="sd-line" onClick={() => setStep(0)}>
          Play again
        </button>
        <p className="sd-small">x and y are the middle of the box, w and h its width and height, in pixels of the {info.net[1]} × {info.net[0]} picture the network sees{squash ? ', which is squashed' : ''}. Then the box is cut at the edges and scaled back to the photo.</p>
      </div>
    </div>
  );
}

/** Removing doubles, one kept box at a time. */
export function Doubles({ info, names, done, limits, label, onLabel }: { info: PhotoInfo; names: string[]; done: Finished; limits: Limits; label: number; onLabel: (l: number) => void }) {
  const classes = useMemo(() => {
    const n = new Map<number, number>();
    for (const c of done.strong) n.set(c.label, (n.get(c.label) ?? 0) + 1);
    return [...n].sort((a, b) => b[1] - a[1]).slice(0, 5);
  }, [done]);
  const now = classes.some(([l]) => l === label) ? label : (classes[0]?.[0] ?? 0);
  const kept = done.kept.filter((c) => c.label === now);
  const doubles = done.doubles.filter((c) => c.label === now);
  const [step, setStep] = useState(0);
  useEffect(() => setStep(0), [now, done]);
  const [picked, setPicked] = useState<Judged | null>(null);
  const at = Math.min(step, Math.max(0, kept.length - 1));
  const best = kept[at];
  useEffect(() => setPicked(null), [at, now, done]);
  if (!best) return <p>No box is above your score limit. Lower it at the top of the page.</p>;
  const mine = doubles.filter((c) => same(c.by, best)).sort((a, b) => b.overlap! - a.overlap!);
  // Beside the doubles, the nearest box that is allowed to stay shows where the line is drawn.
  const near = kept.slice(at + 1).map((c) => ({ ...c, overlap: overlap(best.box, c.box).iou })).sort((a, b) => b.overlap - a.overlap)[0];
  const other = picked ?? mine[0] ?? near ?? null;
  const gone = new Set(kept.slice(0, at + 1));
  const f = fitIn(info, 262, 230);
  const o = other && overlap(best.box, other.box);
  const isDouble = !!o && o.iou > limits.iou;
  const shared: Box | null = other && o!.shared > 0 ? [Math.max(best.box[0], other.box[0]), Math.max(best.box[1], other.box[1]), Math.min(best.box[2], other.box[2]), Math.min(best.box[3], other.box[3])] : null;
  return (
    <>
      <div className="sd-tabs">
        <Choice label="Class" hideLabel value={now} onChange={onLabel} options={classes.map(([l, n]) => ({ value: l, label: `${names[l]} ${n}` }))} />
      </div>
      <div className="sd-row">
        <div className="sd-shown">
          <Photo info={info} w={f.w} h={f.h} faded label={`The best ${names[now]} box and its doubles`}>
            {shared && <rect x={shared[0]} y={shared[1]} width={shared[2] - shared[0]} height={shared[3] - shared[1]} className="sd-shared" />}
            {mine.map((c, i) => (
              <Rect key={i} box={c.box} kind="out" />
            ))}
            {other && <Rect box={other.box} kind={isDouble ? 'out' : 'keep'} />}
            <Rect box={best.box} kind="now" />
          </Photo>
          <span>yellow: the best box left. red: its doubles</span>
        </div>
        <div className="sd-judge">
          <p>
            <b>
              {names[now]} {pct(best.score)}
            </b>{' '}
            stays. {mine.length ? `${mine.length} weaker ${mine.length === 1 ? 'box overlaps' : 'boxes overlap'} it by more than ${pct(limits.iou)} and ${mine.length === 1 ? 'goes' : 'go'}.` : 'No weaker box overlaps it enough to go.'}
          </p>
          <div className="sd-overlaps">
            {[...mine.slice(0, 5), ...(near ? [near] : [])].map((c, i) => (
              <button key={i} type="button" className="sd-line" data-on={(!!other && c.anchor === other.anchor) || undefined} onClick={() => setPicked(c)} onPointerEnter={() => setPicked(c)}>
                {pct(c.score)}: overlap {pct(c.overlap!)}, {c.overlap! > limits.iou ? 'goes' : 'may stay'}
              </button>
            ))}
            {mine.length > 5 && <span className="sd-small">and {mine.length - 5} more doubles</span>}
          </div>
        </div>
      </div>
      {o && (
        <p className="sd-eq">
          shared {whole(Math.round(o.shared))} ÷ (box 1 {whole(Math.round(area(best.box)))} + box 2 {whole(Math.round(area(other!.box)))} − shared)
          <br />= {whole(Math.round(o.shared))} ÷ {whole(Math.round(o.together))} = <b>{num(o.iou, 3)}</b>
        </p>
      )}
      <Player step={at} count={kept.length} onStep={setStep} name="kept box" ms={1500} />
      <span hidden>{gone.size}</span>
    </>
  );
}

export function CandidateCard({ x, y, title, tab, tabs, onTab, onClose, foot, children }: { x: number; y: number; title: string; tab: string; tabs: Array<{ value: string; label: string }>; onTab: (t: string) => void; onClose: () => void; foot?: ReactNode; children: ReactNode }) {
  return (
    <Card x={x} y={y} w={CARD} title={title} onClose={onClose} foot={foot}>
      <div className="sd-tabs">
        <Choice label="What to look at" hideLabel value={tab} onChange={onTab} options={tabs} />
      </div>
      {children}
    </Card>
  );
}

/** A grid of cells that can be pointed at and opened. */
export function CellMap({ x, y, w, h, data, rows, cols, limit, scale = 'share', label, dim, mark, onOpen, onCell }: { x: number; y: number; w: number; h: number; data: ArrayLike<number>; rows: number; cols: number; limit: number; scale?: Scale; label: string; dim?: boolean; mark?: Cell; onOpen?: () => void; onCell?: (c: Cell) => void }) {
  return <Neuron x={x} y={y} size={w} height={h} data={data} rows={rows} cols={cols} limit={limit} scale={scale} label={label} dim={dim} window={mark} onOpen={onOpen} onCell={onCell} />;
}

export function PhotoIntro({ info, children }: { info: PhotoInfo; children: ReactNode }) {
  return (
    <div className="sd-intro">
      <div className="sd-photo-big">
        <img src={photoUrl(info.id)} alt={`The ${info.id} photo`} />
        <p className="xp-source">Photo: {info.credit}</p>
      </div>
      {children}
    </div>
  );
}
