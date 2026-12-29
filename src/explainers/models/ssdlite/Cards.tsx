import type { ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, useTheme } from '../../ui';
import { relu6, under } from '../mobilenet-v2/data';
import { place, type Candidate } from '../ssd/boxes';
import { CARD, CandidateCard, MapWithSum, Move, Scores, strong, whole, type CandidateTab } from '../ssd/parts';
import { middleOnly, twoSum, type HeadCost, type Lite, type LiteMeta, type LitePhoto } from './data';

const signed = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
const million = (v: number) => (v >= 1e8 ? whole(Math.round(v / 1e6)) : v >= 1e6 ? (v / 1e6).toFixed(1) : (v / 1e6).toFixed(2));

export function MapCard({ x, y, model, photo, s, level, row, onClose }: { x: number; y: number; model: Pack<LiteMeta>; photo: Pack<LitePhoto>; s: Lite; level: number; row: number; onClose: () => void }) {
  const l = model.meta.levels[level];
  return (
    <Card
      x={x}
      y={y}
      w={CARD}
      title={`Map ${level + 1}: ${l.rows} × ${l.cols} cells`}
      onClose={onClose}
      foot={
        level === 0
          ? 'This map is taken from inside a block of MobileNet V3, right where it is widest. The last step is a 1×1 filter, which reads all maps at one cell.'
          : level === 1
            ? 'This is the last layer of MobileNet V3. SSDlite uses it as its second map size.'
            : 'SSDlite adds this map behind the phone network. It is made in three small steps: 1×1 filters, one 3×3 filter per map, and 1×1 filters again. The last step is shown here.'
      }
    >
      <MapWithSum data={s.maps[level][row]} rows={l.rows} cols={l.cols} sum={photo.meta.sums.used[level][row]} name={`Map ${model.meta.used[level][row]} of ${whole(l.channels)}`} size={170} />
    </Card>
  );
}

function Pic({ data, side, size, limit, at, win, onCell }: { data: Float32Array; side: number; size: number; limit: number; at: Cell; win: number; onCell: (c: Cell) => void }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  const o = (win - 1) / 2;
  return (
    <div className="nx-neuron sl-pic" style={{ width: size, height: size }} onPointerMove={pick} onPointerDown={pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} />
      <span className="nx-window" style={{ left: `${((at.col - o) / side) * 100}%`, top: `${((at.row - o) / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />
    </div>
  );
}
/** Nine values, each over its weight. */
function NinePairs({ values, weights, limit }: { values: number[]; weights: ArrayLike<number>; limit: number }) {
  const { dark } = useTheme();
  const top = maxAbs(weights);
  return (
    <div className="sl-nine" role="img" aria-label="Nine values, each times its weight">
      {values.map((v, i) => {
        const a = colorOf(v / limit, 'signed', dark);
        const b = colorOf(weights[i] / top, 'weight', dark);
        return (
          <span key={i}>
            <i style={{ background: css(a), color: inkOn(a) }}>{num(v)}</i>
            <i style={{ background: css(b), color: inkOn(b) }}>×{num(weights[i])}</i>
          </span>
        );
      })}
    </div>
  );
}

export type StepTab = 'filter' | 'mix' | 'cost';
const STEP_TABS: Array<{ value: StepTab; label: string }> = [
  { value: 'filter', label: 'Step 1: filter each map' },
  { value: 'mix', label: 'Step 2: mix all maps' },
  { value: 'cost', label: 'What it costs' },
];
export interface StepProps {
  x: number;
  y: number;
  model: Pack<LiteMeta>;
  photo: Pack<LitePhoto>;
  s: Lite;
  level: number;
  row: number;
  tab: StepTab;
  onTab: (t: StepTab) => void;
  alone: boolean;
  onAlone: (on: boolean) => void;
  /** What the answer is with and without neighbours. */
  change: string;
  onClose: () => void;
}
function Shell({ p, title, foot, playing, onPlay, children }: { p: StepProps; title: string; foot: ReactNode; playing?: boolean; onPlay?: () => void; children: ReactNode }) {
  return (
    <Card x={p.x} y={p.y} w={CARD} title={title} onClose={p.onClose} playing={playing} onPlay={onPlay} foot={foot}>
      <div className="sd-tabs">
        <Choice label="Step" hideLabel value={p.tab} onChange={p.onTab} options={STEP_TABS} />
      </div>
      {children}
    </Card>
  );
}
export function StepCard(p: StepProps) {
  return p.tab === 'filter' ? <Filter {...p} /> : p.tab === 'mix' ? <Mix {...p} /> : <CostOfMap {...p} />;
}

function Filter(p: StepProps) {
  const { s, level: k, row } = p;
  const l = p.model.meta.levels[k];
  const side = l.rows;
  const sweep = useSweep(side * side, side > 6 ? 180 : 600, `${k}-${row}`);
  const at = { row: Math.floor(sweep.at / side), col: sweep.at % side };
  const map = s.maps[k][row];
  const weights = Float32Array.from(s.depth[k].weights[row], (w, i) => (p.alone && i !== 4 ? 0 : w));
  const [slope, shift] = s.depth[k].lines[row];
  const nine = under(map, side, 1, at.row, at.col);
  const sum = nine.reduce((t, v, i) => t + v * weights[i], 0);
  const limit = maxAbs(map);
  const z = sum * slope + shift;
  const channel = p.model.meta.used[k][row];
  const choose = (c: Cell) => sweep.set(c.row * side + c.col);
  return (
    <Shell p={p} title={`Map size ${k + 1}: one filter per map`} playing={sweep.playing} onPlay={sweep.toggle} foot={`This depthwise filter reads map ${channel} and nothing else. It looks at a cell and its eight neighbours, so it can find a shape. Map size ${k + 1} has ${whole(l.channels)} maps, and each has its own filter of 9 weights. These are the filters for the class scores. The box moves have their own.`}>
      <div className="sd-row sl-row">
        <div className="sd-shown">
          <Pic data={map} side={side} size={136} limit={limit} at={at} win={3} onCell={choose} />
          <b>Map {channel} in</b>
        </div>
        <NinePairs values={nine} weights={weights} limit={limit} />
        <div className="sd-shown">
          <Pic data={p.alone ? middleOnly(s, k, row) : s.filtered[k][row]} side={side} size={136} limit={strong(s.filtered[k])} at={at} win={1} onCell={choose} />
          <b>Map {channel} out</b>
        </div>
      </div>
      <p className="sd-eq">
        nine products: {num(sum, 3)}
        <br />
        batch norm: {num(sum, 3)} × {num(slope, 3)} {signed(shift)} = {num(z, 3)}, ReLU6: <b>{num(relu6(z), 3)}</b>
      </p>
      <div className="sd-leave">
        <p>{p.alone ? p.change : 'What if these filters could not look at the neighbours?'}</p>
        <button type="button" className="xp-btn" onClick={() => p.onAlone(!p.alone)}>
          {p.alone ? 'Give them back' : 'Keep only the middle'}
        </button>
      </div>
    </Shell>
  );
}

function Mix(p: StepProps) {
  const { model, photo, s } = p;
  const m = model.meta;
  const picks = photo.get('run.pick.anchor').data;
  // The strongest saved box of this map size, or of all sizes where this one has no strong box.
  const here = Array.from(picks).findIndex((a) => place(m.levels, a).level === p.level);
  const i = Math.max(0, here);
  const t = photo.meta.two[i];
  const a = picks[i];
  const at = place(m.levels, a);
  const total = twoSum(t);
  return (
    <Shell p={p} title={`Map size ${at.level + 1}: a score from all maps`} foot={`Now a 1×1 filter reads all ${whole(t.maps)} filtered maps, but only at one cell. The two steps together do the job of one normal 3×3 filter: look around, and mix all maps.`}>
      <p className="sd-fact sl-first">
        The score for <strong>{m.names[s.bestLabel[a]]}</strong> at row {at.row}, column {at.col}, box {at.slot + 1}
        {p.alone && ', from the run with neighbours'}
        {here < 0 && `. Map size ${p.level + 1} has no box above 10% in this photo, so this is one from map ${at.level + 1}`}
      </p>
      <table className="sd-terms sl-mix">
        <tbody>
          {t.top.map(([c, v, w]) => (
            <tr key={c}>
              <td>filtered map {c}</td>
              <td>
                {num(v, 3)} × {w < 0 ? `(${num(w, 3)})` : num(w, 3)}
              </td>
              <td>{num(v * w, 3)}</td>
            </tr>
          ))}
          <tr>
            <td>all {whole(t.maps - t.top.length)} others</td>
            <td />
            <td>{num(t.rest, 3)}</td>
          </tr>
          <tr>
            <td>bias</td>
            <td />
            <td>{num(t.bias, 3)}</td>
          </tr>
          <tr data-sum="">
            <td>class score</td>
            <td />
            <td>{num(total, 3)}</td>
          </tr>
        </tbody>
      </table>
    </Shell>
  );
}

function Bar({ v, top, real }: { v: number; top: number; real?: boolean }) {
  return <i className="sl-bar" data-real={real || undefined} style={{ transform: `scaleX(${Math.max(0.004, v / top)})` }} />;
}
function CostOfMap(p: StepProps) {
  const c = p.model.meta.cost.heads[p.level];
  const l = p.model.meta.levels[p.level];
  const size = `${whole(l.channels)} maps of ${l.rows} × ${l.cols}`;
  const rows: Array<[string, string, HeadCost['lite'], boolean]> = [
    ['Two steps, as here', size, c.lite, true],
    ['Normal 3×3 filters instead', size, c.normal, false],
    [`Map ${p.level + 1} of SSD`, `${whole(c.ssdMap[0])} maps of ${c.ssdMap[1]} × ${c.ssdMap[2]}`, c.ssd, false],
  ];
  const top = Math.max(...rows.map((r) => r[2].mults));
  const n = c.out[0] + c.out[1];
  return (
    <Shell
      p={p}
      title={`Map size ${p.level + 1}: what finding costs`}
      foot={`One normal filter needs 9 weights for each of the ${whole(l.channels)} maps it reads. Here ${whole(n)} filters are needed, 91 class scores and 4 moves for each of ${l.per} boxes. Two steps need the 9 only once per map, for scores and moves each, and then 1 weight per map and filter.`}
    >
      <table className="sl-cost">
        <thead>
          <tr>
            <th scope="col">Class scores and box moves</th>
            <th scope="col">Weights</th>
            <th scope="col">Multiplications</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, note, v, real]) => (
            <tr key={name} data-real={real || undefined}>
              <th scope="row">
                {name}
                <small>{note}</small>
              </th>
              <td>{whole(v.weights)}</td>
              <td>
                {million(v.mults)} million
                <Bar v={v.mults} top={top} real={real} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="sd-fact">
        On this map two steps are <strong>{(c.normal.mults / c.lite.mults).toFixed(1)} times cheaper</strong> than normal filters.
      </p>
    </Shell>
  );
}

/** The bill of the whole network beside SSD's. */
export function BillCard({ x, y, model, onClose }: { x: number; y: number; model: Pack<LiteMeta>; onClose: () => void }) {
  const { cost, published } = model.meta;
  const { lite, ssd } = cost.whole;
  const normal = cost.heads.reduce((t, h) => t + h.normal.mults, 0);
  const rows: Array<[string, string, number, number]> = [
    ['Finding patterns', 'MobileNet V3 and four small maps, against VGG-16 and four maps', lite.backbone.mults, ssd.backbone.mults],
    ['Finding things', 'class scores and box moves on six maps', lite.head.mults, ssd.head.mults],
  ];
  const top = ssd.backbone.mults;
  return (
    <Card x={x} y={y} w={CARD} title="The bill beside SSD" onClose={onClose} foot="Counted by PyTorch while both networks ran. The sums agree with the numbers torchvision publishes. SSD reads 300 × 300 pixels and SSDlite 320 × 320.">
      <table className="sl-cost sl-bill">
        <thead>
          <tr>
            <th scope="col">Multiplications for one photo</th>
            <th scope="col">SSDlite</th>
            <th scope="col">SSD</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, note, a, b]) => (
            <tr key={name}>
              <th scope="row">
                {name}
                <small>{note}</small>
              </th>
              <td>
                {million(a)} million
                <Bar v={a} top={top} real />
              </td>
              <td>
                {million(b)} million
                <Bar v={b} top={top} />
              </td>
            </tr>
          ))}
          <tr data-real="">
            <th scope="row">Together</th>
            <td>{million(lite.backbone.mults + lite.head.mults)} million</td>
            <td>{million(ssd.backbone.mults + ssd.head.mults)} million</td>
          </tr>
          <tr>
            <th scope="row">Weights</th>
            <td>{(published.lite.params / 1e6).toFixed(1)} million</td>
            <td>{(published.ssd.params / 1e6).toFixed(1)} million</td>
          </tr>
          <tr>
            <th scope="row">
              Quality<small>box mAP on COCO, up to 100</small>
            </th>
            <td>{published.lite.map}</td>
            <td>{published.ssd.map}</td>
          </tr>
        </tbody>
      </table>
      <p className="sd-fact">
        With normal filters, finding things on the same six maps would take {million(normal)} million multiplications. The two steps take {million(lite.head.mults)} million.
      </p>
    </Card>
  );
}

export function AnswerCard({ x, y, model, photo, s, alone, c, tab, onTab, onClose }: { x: number; y: number; model: Pack<LiteMeta>; photo: Pack<LitePhoto>; s: Lite; alone: boolean; c: Pick<Candidate, 'anchor' | 'label'>; tab: CandidateTab; onTab: (t: CandidateTab) => void; onClose: () => void }) {
  const m = model.meta;
  const p = place(m.levels, c.anchor);
  const run = alone ? 'alone' : 'run';
  const i = photo.get(`${run}.pick.anchor`).data.indexOf(c.anchor);
  const move = alone ? s.aloneMove(c) : s.moves.subarray(c.anchor * 4, c.anchor * 4 + 4);
  const known = (alone ? s.alone : s.all).find((o) => o.anchor === c.anchor && o.label === c.label);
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
      foot={tab === 'score' ? 'This part is the same as in SSD: 91 scores for each preset box, with softmax and a class for “background”. Only the way the scores are made is cheaper. Click a filtered map on the board to see it.' : 'Also the same as in SSD: two numbers move the preset box and two stretch it.'}
    >
      {tab === 'score' ? (
        i < 0 ? (
          <p>
            {m.names[c.label]} gets {known ? pct(known.score) : 'under 1%'} here. All 91 scores were saved only for boxes above 10%.
          </p>
        ) : (
          <Scores logits={photo.get(`${run}.pick.logits`).data.subarray(i * 91, i * 91 + 91)} names={m.names} label={c.label} how="softmax" />
        )
      ) : move ? (
        <Move info={s.info} preset={s.preset(c.anchor)} move={Array.from(move)} coder={m.coder} squash />
      ) : (
        <p>No class reaches 1% for this box, so its moves were not saved.</p>
      )}
    </CandidateCard>
  );
}
