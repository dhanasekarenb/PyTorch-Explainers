import { useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, num, pct, useTheme } from '../../ui';
import { around, decodeSteps, finish, overlap, points, roiAlign, type Box, type finish as Finish } from './boxes';
import { FINAL_WEIGHTS, type ModelMeta, type Net, type PhotoMeta, type Proposal } from './data';
import { CARD, type Row } from './layout';
import { PhotoBoxes, Pic, Products, Shown, plus, split, whole } from './parts';

export type Tab = 'anchor' | 'score' | 'move' | 'crop' | 'name' | 'box';
const TABS: Array<{ value: Tab; label: string }> = [
  { value: 'anchor', label: '1 Anchor' },
  { value: 'score', label: '2 Score' },
  { value: 'move', label: '3 Move' },
  { value: 'crop', label: '4 Crop' },
  { value: 'name', label: '5 Name' },
  { value: 'box', label: '6 Final box' },
];
type Done = ReturnType<typeof Finish>;
interface PathProps {
  x: number;
  y: number;
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  src: string;
  tab: Tab;
  p: Proposal;
  row: Row;
  limits: number[];
  onTab: (t: Tab) => void;
  onClose: () => void;
}
const SHAPES = ['wide', 'square', 'tall'];
export const shapeName = (m: ModelMeta, shape: number) => `${SHAPES[Math.floor(shape / 5)]}, size ${m.anchorSizes[shape % 5]}`;

/** One proposal from its anchor to its final box. */
export function PathCard(p: PathProps) {
  const View = { anchor: Anchor, score: Score, move: Move, crop: Crop, name: Name, box: Final }[p.tab];
  return <View {...p} key={p.tab} />;
}
function Shell({ p, title, foot, playing, onPlay, children }: { p: PathProps; title: string; foot: ReactNode; playing?: boolean; onPlay?: () => void; children: ReactNode }) {
  return (
    <Card x={p.x} y={p.y} w={CARD} title={`Proposal ${p.p.index + 1}: ${title}`} onClose={p.onClose} playing={playing} onPlay={onPlay} foot={foot}>
      <div className="fr-tabs">
        <Choice label="Step of this proposal" hideLabel value={p.tab} onChange={p.onTab} options={TABS} />
      </div>
      {children}
    </Card>
  );
}

function Anchor(p: PathProps) {
  const m = p.model.meta;
  const { p: a, net, photo } = p;
  const level = net.levels[a.level];
  const { resized } = photo.meta;
  const sweep = useSweep(15, 700, `${a.index}`);
  const [place, setPlace] = useState<Cell | null>(null);
  const [shape, setShape] = useState<number | null>(null);
  const at = place ?? a;
  const now = shape ?? (sweep.playing ? sweep.at : a.shape);
  const all = Array.from({ length: 15 }, (_, s) => level.at(at.row, at.col, s).anchor);
  const [size, ratio] = [m.anchorSizes[now % 5], m.anchorShapes[Math.floor(now / 5)]];
  const b = all[now];
  const count = net.levels.map((l) => l.rows * l.cols * 15);
  const width = 292;
  return (
    <Shell
      p={p}
      title="its anchor"
      playing={sweep.playing}
      onPlay={() => {
        setShape(null);
        sweep.toggle();
      }}
      foot={`Anchors are fixed before the photo is seen. Every place of every level has the same 15, so this photo gets ${count.map((c) => whole(c)).join(' + ')} = ${whole(count[0] + count[1] + count[2])} of them. The network only has to say which ones are near an object, and how to move them.`}
    >
      <div className="fr-row" data-top="">
        <PhotoBoxes
          src={p.src}
          size={resized}
          width={width}
          faded
          label="The 15 anchors at one place"
          onPoint={(x, y) => setPlace({ row: Math.min(level.rows - 1, Math.max(0, Math.round(y / level.stride[0]))), col: Math.min(level.cols - 1, Math.max(0, Math.round(x / level.stride[1]))) })}
          boxes={[...all.map((box) => ({ box, faint: true })), { box: b, strong: true }]}
        />
        <div>
          <table className="fr-sum" aria-label="The 15 shapes">
            <thead>
              <tr>
                <th scope="col">Size</th>
                {SHAPES.map((s) => (
                  <th key={s} scope="col">
                    {s}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {m.anchorSizes.map((s, i) => (
                <tr key={s}>
                  <td>{s}</td>
                  {SHAPES.map((name, r) => {
                    const k = r * 5 + i;
                    const c = m.baseAnchors[k];
                    return (
                      <td key={name}>
                        <button type="button" className="fr-pick" aria-pressed={k === now} onClick={() => (setShape(k), sweep.playing && sweep.toggle())}>
                          {c[2] - c[0]}×{c[3] - c[1]}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p className="fr-eq">
        width {size} ÷ √{ratio} ≈ {b[2] - b[0]}, height {size} × √{ratio} ≈ {b[3] - b[1]}
        <br />
        centre: column {at.col} × {level.stride[1]} = {at.col * level.stride[1]}, row {at.row} × {level.stride[0]} = {at.row * level.stride[0]}
        {now === a.shape && !place ? <> · this is the one</> : null}
      </p>
    </Shell>
  );
}

function Score(p: PathProps) {
  const { p: a, net, model } = p;
  const m = model.meta;
  const inputs = useMemo(() => net.levels[a.level].hidden(a.row, a.col), [net, a]);
  return (
    <Shell p={p} title="is there anything here?" foot={`A 3×3 filter layer first mixes the 256 maps of level ${a.level + 1}. Then each of the 15 anchors at this place has its own 256 weights. The score only says “some object”, not which one. ${pct(a.score)} put this region at place ${a.index + 1} of ${net.proposals.length}.`}>
      <Products inputs={inputs} weights={model.get('score.weight').data} from={a.shape * 256} bias={model.get('score.bias').data[a.shape]} unit="map" name="score" restart={`${a.index}`} />
      <p className="fr-eq">
        sigmoid: 1 ÷ (1 + e<sup>{num(-a.logit, 3)}</sup>) = <b>{pct(a.score)}</b>
      </p>
      <p className="fr-text">
        Anchor: {shapeName(m, a.shape)}, level {a.level + 1}, row {a.row}, column {a.col}. The four numbers that move the box are made in the same way, each with 256 weights of its own.
      </p>
    </Shell>
  );
}

/** The real decode formula, one line at a time, with the box moving along. */
function Decode({ from, move, weights, src, size, words, step }: { from: Box; move: ArrayLike<number>; weights?: readonly number[]; src: string; size: readonly number[]; words: [string, string]; step: number }) {
  const s = decodeSteps(from, move, weights);
  const part = (k: number, v: number, base: number) => (step >= k ? v : base);
  const [cx, cy, w, h] = [part(1, s.ncx, s.cx), part(2, s.ncy, s.cy), part(3, s.nw, s.w), part(4, s.nh, s.h)];
  const now: Box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
  const div = (k: number) => (weights ? `${num(move[k], 2)} ÷ ${weights[k]}` : num(move[k], 3));
  const lines: Array<[string, ReactNode, number]> = [
    ['centre x', <>{num(s.cx, 1)} + ({div(0)}) × {num(s.w, 1)}</>, s.ncx],
    ['centre y', <>{num(s.cy, 1)} + ({div(1)}) × {num(s.h, 1)}</>, s.ncy],
    ['width', <>{num(s.w, 1)} × e<sup>{div(2)}</sup></>, s.nw],
    ['height', <>{num(s.h, 1)} × e<sup>{div(3)}</sup></>, s.nh],
  ];
  return (
    <div className="fr-row" data-top="">
      <PhotoBoxes src={src} size={size} width={190} faded label={`${words[0]}, dashed, becomes the ${words[1]}`} boxes={[{ box: from, dash: true }, { box: now, strong: true }]} />
      <table className="fr-sum">
        <thead>
          <tr>
            <th scope="col" colSpan={2}>
              dashed: {words[0]}
            </th>
            <th scope="col">{words[1]}</th>
          </tr>
        </thead>
        <tbody>
          {lines.map(([name, sum, v], i) => (
            <tr key={name} data-now={step === i + 1 || undefined}>
              <td>{name}</td>
              <td>{sum}</td>
              <td>{num(v, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
const cut = (a: Box, b: Box) => a.some((v, i) => Math.abs(v - b[i]) > 0.05);
const corners = (b: Box) => b.map((v) => num(v, 1)).join(', ');

function Move(p: PathProps) {
  const { p: a, photo } = p;
  const sweep = useSweep(6, 900, `${a.index}`);
  return (
    <Shell p={p} title="four numbers move the anchor" playing={sweep.playing} onPlay={sweep.toggle} foot="The first two numbers shift the centre by a part of the anchor's own size. The last two stretch it, and e to the power keeps width and height above 0. The network never states a place outright: it only corrects an anchor.">
      <Decode from={a.anchor} move={a.move} src={p.src} size={photo.meta.resized} words={['anchor', 'proposal']} step={sweep.at} />
      <p className="fr-eq">
        corners {corners(a.wide)}
        {cut(a.wide, a.box) && (
          <>
            <br />
            cut at the edge of the photo: <b>{corners(a.box)}</b>
          </>
        )}
      </p>
    </Shell>
  );
}

function Crop(p: PathProps) {
  const { p: a, net, limits, model } = p;
  const { dark } = useTheme();
  const l = net.levels[0];
  const [map, setMap] = useState(0);
  const sweep = useSweep(49, 450, `${a.index}-${map}`);
  const at = { row: Math.floor(sweep.at / 7), col: sweep.at % 7 };
  const crop = useMemo(() => roiAlign(l.maps[map], l.rows, l.cols, a.box, net.cropScale), [l, map, a, net]);
  const four = points(a.box, net.cropScale, 7, at.row, at.col);
  const values = four.map((q) => around(q.y, q.x, l.rows, l.cols).reduce((t, c) => t + l.maps[map][c.row * l.cols + c.col] * c.share, 0));
  const one = around(four[0].y, four[0].x, l.rows, l.cols);
  const width = 252;
  const k = width / l.cols;
  const [x1, y1, x2, y2] = a.box.map((v) => v * net.cropScale);
  // Drawn at the centre of a cell: position 0 is the middle of cell 0.
  const px = (v: number) => (v + 0.5) * k;
  return (
    <Shell p={p} title="cut out as 7 × 7" playing={sweep.playing} onPlay={sweep.toggle} foot={`Regions have any size, but the next layers need a fixed one. RoIAlign lays 7 × 7 cells over the region and reads four points in each. A point rarely hits a cell of the map exactly, so it mixes the four cells around it. All 256 maps are cut like this. In this model every crop comes from level 1.`}>
      <div className="fr-row">
        <Shown name={`Level 1, map ${model.meta.pyramid[map]}`} note="outline: the region, dots: the four points">
          <Pic data={l.maps[map]} rows={l.rows} cols={l.cols} width={width} limit={limits[0]} label="The map with the region on it">
            <svg className="fr-over" viewBox={`0 0 ${width} ${l.rows * k}`} aria-hidden="true">
              <rect x={px(x1)} y={px(y1)} width={(x2 - x1) * k} height={(y2 - y1) * k} fill="none" stroke="#fff" strokeWidth={4} />
              <rect x={px(x1)} y={px(y1)} width={(x2 - x1) * k} height={(y2 - y1) * k} fill="none" stroke="#111827" strokeWidth={2} />
              {four.map((q, i) => (
                <circle key={i} cx={px(q.x)} cy={px(q.y)} r={i ? 3 : 4.5} fill={i ? '#111827' : '#ffd83d'} stroke={i ? '#fff' : '#111827'} />
              ))}
            </svg>
          </Pic>
        </Shown>
        <Shown name="The crop" note="one of 256, each 7 × 7">
          <div className="fr-numbers" style={{ gridTemplateColumns: 'repeat(7, 32px)' }} role="img" aria-label="The 49 numbers of the crop">
            {Array.from(crop, (v, i) => {
              const c = colorOf(v / limits[0], 'signed', dark);
              return (
                <span key={i} data-on={i === sweep.at || undefined} style={{ background: css(c), color: inkOn(c) }} onPointerEnter={() => sweep.set(i)} onPointerDown={() => sweep.set(i)}>
                  {num(v, 1)}
                </span>
              );
            })}
          </div>
        </Shown>
      </div>
      <p className="fr-eq">
        yellow point: {one.map((c) => `${num(l.maps[map][c.row * l.cols + c.col])}×${num(c.share)}`).join(' + ')} = {num(values[0], 3)}
        <br />
        average of four: ({values.map((v) => num(v, 3)).join(' + ')}) ÷ 4 = <b>{num(crop[sweep.at], 3)}</b>
      </p>
      <div className="fr-small">
        <Choice label="Map" value={map} onChange={setMap} options={model.meta.pyramid.map((c, i) => ({ value: i, label: c }))} />
      </div>
    </Shell>
  );
}

function Name(p: PathProps) {
  const { p: a, net, model, row } = p;
  const { names } = model.meta;
  const cls = net.cls(a.index);
  const share = net.shares[a.index];
  const top = useMemo(() => Array.from(share.keys()).sort((x, y) => share[y] - share[x]).slice(0, 5), [share]);
  const [label, setLabel] = useState(row.label);
  const shown = top.includes(label) ? top : [...top.slice(0, 4), label];
  const { inputs, weights } = useMemo(() => ({ inputs: net.features(a.index), weights: model.get('cls.weight').data }), [net, a, model]);
  const sum = cls.reduce((t, v) => t + Math.exp(v), 0);
  const big = (v: number) => (v >= 100 ? whole(v) : num(v, 2));
  return (
    <Shell p={p} title="which class is it?" foot="Two dense layers turn the 256 crops of 7 × 7 into 1,024 numbers. Each of the 91 outputs weighs them in its own way. One output is background: “nothing I know”. Of the other 90, ten are unused numbers of the COCO list.">
      <div className="fr-picks" data-across="">
        {shown.map((c) => (
          <button key={c} type="button" aria-pressed={c === label} onClick={() => setLabel(c)}>
            {name(names, c)}
            <b>{pct(share[c])}</b>
            <i style={{ transform: `scaleX(${Math.max(0.005, share[c])})` }} />
          </button>
        ))}
      </div>
      <Products key={label} inputs={inputs} weights={weights} from={label * 1024} bias={model.get('cls.bias').data[label]} unit="number" name="score" restart={`${a.index}-${label}`} />
      <p className="fr-eq">
        softmax: e<sup>{num(cls[label])}</sup> ÷ sum over all 91 = {big(Math.exp(cls[label]))} ÷ {big(sum)} = <b>{pct(share[label])}</b>
      </p>
    </Shell>
  );
}
export const name = (names: string[], label: number) => (label === 0 ? 'background' : names[label]);

function Final(p: PathProps) {
  const { p: a, net, photo, model, row } = p;
  const label = row.label || Array.from(net.shares[a.index].keys()).slice(1).reduce((x, y) => (net.shares[a.index][y] > net.shares[a.index][x] ? y : x));
  const s = net.finalBox(a.index, label);
  const { resized, size } = photo.meta;
  const inside = s.box.map((v, i) => Math.min(Math.max(v, 0), resized[1 - (i % 2)])) as Box;
  const sweep = useSweep(6, 900, `${a.index}`);
  return (
    <Shell p={p} title="moved once more" playing={sweep.playing} onPlay={sweep.toggle} foot={`Each class has its own four numbers, and the proposal is the start this time. The same formula is used, but the numbers are first divided by 10, 10, 5 and 5, as they were scaled up in training. Overlap of proposal and final box: ${pct(overlap(a.box, inside).iou)}.`}>
      <Decode from={a.box} move={net.finalMove(a.index, label)} weights={FINAL_WEIGHTS} src={p.src} size={resized} words={['proposal', `box for ${model.meta.names[label]}`]} step={sweep.at} />
      <p className="fr-eq">
        {cut(s.box, inside) ? 'corners, cut at the edge' : 'corners'}: {corners(inside)}
        <br />
        in the photo, × {num(size[1] / resized[1], 3)}: <b>{corners(net.toPhoto(inside))}</b>
      </p>
    </Shell>
  );
}

/** Removing doubles, box by box. */
export function DoublesCard({ x, y, src, size, names, done, net, limit, onClose }: { x: number; y: number; src: string; size: readonly number[]; names: string[]; done: Done; net: Pick<Net, 'toPhoto'>; limit: number; onClose: () => void }) {
  const { judged, strong } = done;
  const sweep = useSweep(Math.max(1, judged.length), 1300, done);
  if (!judged.length)
    return (
      <Card x={x} y={y} w={CARD} title="Remove doubles" onClose={onClose}>
        <p className="fr-text">No guess passes the score limit. Move the score limit down at the top of the page.</p>
      </Card>
    );
  const j = judged[sweep.at];
  const c = strong[j.index];
  const box = (i: number) => net.toPhoto(strong[i].box);
  const kept = judged.slice(0, sweep.at + 1).filter((v) => v.by === null);
  // Compare with the box that removed it, or with the kept box of the same class that comes closest.
  const other = j.by ?? kept.filter((k) => k.index !== j.index && strong[k.index].label === c.label).sort((a, b) => overlap(strong[b.index].box, c.box).iou - overlap(strong[a.index].box, c.box).iou)[0]?.index;
  const o = other === undefined ? null : overlap(box(other), box(j.index));
  const others = judged.filter((v) => v.by === null).length;
  return (
    <Card x={x} y={y} w={CARD} title="Remove doubles, step by step" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Many proposals find the same object. The guesses are taken from the surest to the least sure. One that overlaps a kept box of the same class by more than ${num(limit)} is a double. Boxes of other classes do not matter. Of ${judged.length} guesses, ${others} ${others === 1 ? 'stays' : 'stay'}. This is called non-maximum suppression.`}>
      <div className="fr-row" data-top="">
        <PhotoBoxes
          src={src}
          size={size}
          width={282}
          faded
          label="The box being judged and the kept ones"
          boxes={[...kept.filter((k) => k.index !== j.index).map((k) => ({ box: box(k.index), strong: k.index === other })), { box: box(j.index), dash: j.by !== null, strong: j.by === null, color: j.by !== null ? '#a50f15' : undefined }]}
        />
        <div style={{ flex: 1 }}>
          <p className="fr-text">
            Guess {sweep.at + 1} of {judged.length}
            <br />
            <b>
              {names[c.label]} {pct(c.score)}
            </b>
            , from proposal {c.proposal + 1}
          </p>
          {o ? (
            <p className="fr-eq" style={{ textAlign: 'left' }}>
              shared area {whole(o.shared)}
              <br />
              both together {whole(o.both)}
              <br />
              {whole(o.shared)} ÷ {whole(o.both)} = <b>{num(o.iou)}</b>
            </p>
          ) : (
            <p className="fr-eq" style={{ textAlign: 'left' }}>
              no kept {names[c.label]} yet
            </p>
          )}
          <p className="fr-verdict">
            {j.by === null ? (
              <>
                {o ? `Not more than ${num(limit)}. ` : ''}
                <b>It stays.</b>
              </>
            ) : (
              <>
                More than {num(limit)}. <b>A double, it goes.</b>
              </>
            )}
          </p>
        </div>
      </div>
      <input className="fr-step" type="range" min={0} max={judged.length - 1} value={sweep.at} aria-label="Guess" onChange={(ev) => sweep.set(Number(ev.target.value))} />
    </Card>
  );
}

/** The two large levels are one sum apart; the small one skips every other cell. */
export function LevelCard({ x, y, model, photo, net, level, row, limits, onRow, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; net: Net; level: number; row: number; limits: number[]; onRow: (r: number) => void; onClose: () => void }) {
  const l = net.levels[level];
  const side = useMemo(() => split(photo.get('side')), [photo]);
  const above = useMemo(() => split(photo.get('above')), [photo]);
  const added = useMemo(() => side.maps[row].map((v, i) => v + above.maps[row][i]), [side, above, row]);
  const cells = l.rows * l.cols;
  const sweep = useSweep(cells, 260, `${level}-${row}`);
  const at = { row: Math.floor(sweep.at / l.cols), col: sweep.at % l.cols };
  const top = useMemo(() => Math.max(...[side.maps[row], above.maps[row], added].map((a) => a.reduce((t, v) => Math.max(t, Math.abs(v)), 0))) * 0.7, [side, above, added, row]);
  const set = (c: Cell) => sweep.set(c.row * l.cols + c.col);
  const w = 102;
  const pic = (data: Float32Array, name: string, note: string, rows = l.rows, cols = l.cols, cell: Cell = at, limit = top, onCell: ((c: Cell) => void) | undefined = set) => (
    <Shown name={name} note={note}>
      <Pic data={data} rows={rows} cols={cols} width={(w * cols) / net.levels[0].cols} limit={limit} at={cell} onCell={onCell} label={name} />
    </Shown>
  );
  const big = net.levels[1];
  const channel = model.meta.pyramid[row];
  return (
    <Card
      x={x}
      y={y}
      w={CARD}
      title={`Level ${level + 1} of the pyramid, map ${channel}`}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={
        level === 0
          ? 'Each level joins two layers of the backbone: one that still knows details and the last one, which knows most about meaning. In this small model both layers have the same size. In larger ones the upper map is enlarged first, and the levels differ much more: see Mask R-CNN.'
          : level === 1
            ? 'The top of the backbone has 960 maps. A 1×1 filter layer makes 256 of them, so all levels can share the same next layers. A 3×3 filter layer then finishes the level.'
            : 'The smallest level is only used to find proposals. It is meant for very large objects, and costs almost nothing.'
      }
    >
      {level === 0 && (
        <>
          <div className="fr-row">
            {pic(side.maps[row], 'From the side', '160 maps mixed to 256')}
            <span className="fr-op">+</span>
            {pic(above.maps[row], 'From above', '960 maps mixed to 256')}
            <span className="fr-op">=</span>
            {pic(added, 'Sum', 'then a 3×3 filter')}
            <span className="fr-op">→</span>
            {pic(l.maps[row], 'Level 1', `${l.cols} × ${l.rows}`, l.rows, l.cols, at, limits[0])}
          </div>
          <p className="fr-eq">
            {num(side.maps[row][sweep.at], 3)} {plus(above.maps[row][sweep.at])} = <b>{num(added[sweep.at], 3)}</b>
          </p>
        </>
      )}
      {level === 1 && (
        <div className="fr-row" style={{ justifyContent: 'center', gap: 40 }}>
          {pic(above.maps[row], 'After the 1×1 filters', '960 maps mixed to 256')}
          <span className="fr-op">→</span>
          {pic(l.maps[row], 'Level 2', 'after a 3×3 filter', l.rows, l.cols, at, limits[1])}
        </div>
      )}
      {level === 2 && (
        <>
          <div className="fr-row" style={{ justifyContent: 'center', gap: 40 }}>
            {pic(big.maps[row], 'Level 2', `${big.cols} × ${big.rows}`, big.rows, big.cols, { row: at.row * 2, col: at.col * 2 }, limits[1], (c) => set({ row: Math.min(l.rows - 1, c.row >> 1), col: Math.min(l.cols - 1, c.col >> 1) }))}
            <span className="fr-op">→</span>
            {pic(l.maps[row], 'Level 3', `${l.cols} × ${l.rows}: every other cell`, l.rows, l.cols, at, limits[1])}
          </div>
          <p className="fr-eq">
            row {at.row * 2}, column {at.col * 2} of level 2 is copied: <b>{num(l.maps[row][sweep.at], 3)}</b>
          </p>
        </>
      )}
      <div className="fr-small" style={{ marginTop: 10 }}>
        <Choice label="Map" value={row} onChange={onRow} options={model.meta.pyramid.map((c, i) => ({ value: i, label: c }))} />
      </div>
    </Card>
  );
}

/** One map of the backbone, large. */
export function BackCard({ x, y, src, size, maps, row, channel, real, limit, note, onClose, children }: { x: number; y: number; src: string; size: readonly number[]; maps: { rows: number; cols: number; maps: Float32Array[] }; row: number; channel: number; real: readonly number[]; limit: number; note: string; onClose: () => void; children?: ReactNode }) {
  return (
    <Card x={x} y={y} w={CARD} title={`Backbone, map ${channel} of ${real[0]}`} onClose={onClose} foot={note}>
      <div className="fr-row">
        <Shown name="Photo" note={`${size[1]} × ${size[0]}`}>
          <PhotoBoxes src={src} size={size} width={262} boxes={[]} label="The photo" />
        </Shown>
        <Shown name={`Map ${channel}`} note={`${real[2]} × ${real[1]} in the network${maps.cols < real[2] ? `, averaged to ${maps.cols} × ${maps.rows} here` : ''}`}>
          <Pic data={maps.maps[row]} rows={maps.rows} cols={maps.cols} width={262} limit={limit} label="The map" />
        </Shown>
      </div>
      {children}
    </Card>
  );
}

/** The experiment: the same network, allowed fewer proposals. */
export function FewerCard({ x, y, photo, net, src, names, onClose }: { x: number; y: number; photo: Pack<PhotoMeta>; net: Net; src: string; names: string[]; onClose: () => void }) {
  const { fewer, size } = photo.meta;
  // 150 is the setting; a photo with fewer proposals has the same result for every limit above its number.
  const runs = fewer.filter((r, i) => r.proposals < net.proposals.length || fewer[i + 1]?.proposals < net.proposals.length || i === fewer.length - 1);
  const [at, setAt] = useState(runs.length - 1);
  const list = (r: (typeof runs)[number]) => r.labels.map((l, i) => ({ l, s: r.scores[i], box: r.boxes[i] })).filter((d) => d.s > 0.5);
  const full = list(runs[0]).map((d) => d.l);
  const first = runs.filter((r) => full.every((l) => list(r).some((d) => d.l === l))).at(-1)!;
  const words = (r: (typeof runs)[number]) =>
    list(r)
      .map((d) => `${names[d.l]} ${pct(d.s)}`)
      .join(', ') || 'nothing';
  const used = (r: (typeof runs)[number]) => Math.min(r.proposals, net.proposals.length);
  return (
    <Card x={x} y={y} w={CARD} title="Experiment: fewer proposals" onClose={onClose} foot={`PyTorch ran the network again and passed on only the best proposals. Answers above 50% are listed. The proposals come sorted by objectness, so an object is lost only when no good region for it is near the top. With many small objects in a photo, far more proposals are needed.`}>
      <div className="fr-row" data-top="">
        <table className="fr-runs">
          <thead>
            <tr>
              <th scope="col">Proposals</th>
              <th scope="col">Answers</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r, i) => (
              <tr key={r.proposals} data-on={i === at || undefined}>
                <td>
                  <button type="button" aria-pressed={i === at} onClick={() => setAt(i)}>
                    {used(r)}
                  </button>
                </td>
                <td>{words(r)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <PhotoBoxes src={src} size={size} width={232} faded label={`Answers with ${used(runs[at])} proposals`} boxes={[...net.proposals.slice(0, runs[at].proposals).map((p) => ({ box: net.toPhoto(p.box), share: p.score, faint: true })), ...list(runs[at]).map((d) => ({ box: d.box, strong: true }))]} />
      </div>
      <p className="fr-verdict">
        {used(first) === used(runs[0]) ? 'Here every cut loses something.' : <>The best <b>{used(first)}</b> {used(first) === 1 ? 'proposal is' : 'proposals are'} enough to find everything the full run finds in this photo.</>}
      </p>
    </Card>
  );
}
export { finish };
