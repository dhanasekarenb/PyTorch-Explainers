import { useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { Choice, maxAbs, num, type Scale } from '../../ui';
import { CELL, COLS, DEPTH, FH, FIRST, FW, MAPS, PLACES, REACH, ROWS, SIDE, apart, between, centre, direction, enlarge, levelSize, longest, lookAt, lookup, missed, trueField, truth, under, type ModelMeta, type Net, type PairMeta, type Place, type Vec } from './data';
import { Arrows, Frame, Map, Motion, Pick, Spot, usePaint } from './Pics';

const signed = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
const vec = ([x, y]: Vec, d = 1) => `(${num(x, d)}, ${num(y, d)})`;
const big = ([x, y]: Vec): Vec => [x * CELL, y * CELL];

export interface Shared {
  model: Pack<ModelMeta>;
  pair: Pack<PairMeta>;
  net: Net;
  place: Place;
  step: number;
  onClose: () => void;
  x: number;
  y: number;
}
function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="rf-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
function Tile({ v, top, scale = 'signed', d = 2 }: { v: number; top: number; scale?: Scale; d?: number }) {
  const paint = usePaint();
  return (
    <span className="rf-tile" style={paint(v / top, scale)}>
      {num(v, d)}
    </span>
  );
}
const spotOf = (p: Place) => ({ x: p.col * CELL, y: p.row * CELL });

/** Choose a place, and see the guess for it next to the truth. */
export function PlaceCard({ x, y, pair, net, place, step, onClose, onPlace }: Shared & { onPlace: (p: Place) => void }) {
  const guess = big(net.guessAt(step, place));
  const c = centre(place);
  const real = truth(pair.meta, ...c);
  const s = spotOf(place);
  return (
    <Card x={x} y={y} w={640} title="One place in both frames" onClose={onClose} foot="A place is a square of 8 by 8 pixels. We made frame 2 from frame 1 ourselves, so the true motion is known exactly. The network never sees it.">
      <div className="rf-row">
        <Shown name="Frame 1" note="click or use the arrow keys">
          <Pick width={296} label="Frame 1" at={place} onPick={onPlace}>
            <Frame pixels={pair.get('one').data} />
            <Spot {...s} />
          </Pick>
        </Shown>
        <Shown name="Frame 2" note={<>solid: the guess, dashed: the truth</>}>
          <Pick width={296} label="Frame 2, with the guess and the truth">
            <Frame pixels={pair.get('two').data} />
            <Spot x={s.x + real[0]} y={s.y + real[1]} soft />
            <Spot x={s.x + guess[0]} y={s.y + guess[1]} />
          </Pick>
        </Shown>
      </div>
      <table className="rf-table">
        <tbody>
          <tr>
            <th scope="row">Guess after {step} {step === 1 ? 'update' : 'updates'}</th>
            <td>{vec(guess)} pixels</td>
            <td>{direction(guess)}</td>
          </tr>
          <tr>
            <th scope="row">True motion</th>
            <td>{vec(real)} pixels</td>
            <td>{direction(real)}</td>
          </tr>
          <tr data-sum="">
            <th scope="row">Distance between them</th>
            <td>{num(apart(guess, real), 2)} pixels</td>
            <td />
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

/** The first convolution, live: three colours, bias, instance norm, ReLU. */
export function FilterCard({ x, y, model, net, frame, row, onClose }: Shared & { frame: number; row: number }) {
  const [color, setColor] = useState(0);
  const paint = usePaint();
  const m = model.meta;
  const n = 12;
  const sweep = useSweep(n * 8, 240, `${frame}-${row}`);
  const at = { row: Math.floor(sweep.at / n) * 12 + 4, col: (sweep.at % n) * 12 + 4 };
  const f = net.first[frame][row];
  const kernel = model.get('conv.weight').data.subarray(row * 147, row * 147 + 147);
  const bias = model.get('conv.bias').data[row];
  const sums = [0, 1, 2].map((c) => under(net.input[frame], c, at.row, at.col).reduce((t, v, i) => t + v * kernel[c * 49 + i], 0));
  const pixels = under(net.input[frame], color, at.row, at.col);
  const top = maxAbs(kernel);
  const k = at.row * FIRST.w + at.col;
  const plane = net.input[frame].subarray(color * FW * FH, (color + 1) * FW * FH);
  const choose = (p: Place) => sweep.set(Math.floor(p.row / 12) * n + Math.floor(p.col / 12));
  return (
    <Card x={x} y={y} w={760} title={`First convolution, filter ${m.first[row]}, frame ${frame + 1}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="Top number: pixel, from −1 to 1. Bottom number: weight. Instance norm then uses the average and the spread of this one map, so a darker or brighter frame gives nearly the same map. Both frames go through the same filters.">
      <div className="rf-tabs">
        <Choice label="Colour" value={color} onChange={setColor} options={['Red', 'Green', 'Blue'].map((label, value) => ({ value, label }))} />
      </div>
      <div className="rf-row">
        <Shown name="Frame" note={`(${FH}, ${FW})`}>
          <Pick width={186} rows={FIRST.h} cols={FIRST.w} label="Frame" at={at} onPick={choose}>
            <Map data={plane} rows={FH} cols={FW} limit={1} window={{ row: at.row * 2 - 3, col: at.col * 2 - 3, w: 7, h: 7 }} />
          </Pick>
        </Shown>
        <div className="rf-kernel" role="img" aria-label="49 pixels, each times its weight">
          {pixels.map((v, i) => (
            <span key={i}>
              <i style={paint(v, 'signed')}>{num(v)}</i>
              <i style={paint(kernel[color * 49 + i] / top, 'weight')}>×{num(kernel[color * 49 + i])}</i>
            </span>
          ))}
        </div>
        <Shown name="Result" note={`(${FIRST.h}, ${FIRST.w})`}>
          <Pick width={186} rows={FIRST.h} cols={FIRST.w} label="Result" at={at} onPick={choose}>
            <Map data={f.out} rows={FIRST.h} cols={FIRST.w} window={{ ...at, w: 1, h: 1 }} />
          </Pick>
        </Shown>
      </div>
      <p className="rf-eq">
        red {num(sums[0], 3)}, green {signed(sums[1])}, blue {signed(sums[2])}, bias {signed(bias)} = {num(f.raw[k], 3)}
        <br />
        max(0, ({num(f.raw[k], 3)} {signed(-f.mean)}) ÷ {num(f.spread, 3)}) = <b>{num(f.out[k], 3)}</b>
      </p>
    </Card>
  );
}

const BLOCKS = [
  { name: 'stage 1', size: '96 × 144', mid: 8, out: 32 },
  { name: 'stage 2', size: '48 × 72', mid: 16, out: 64 },
  { name: 'stage 3', size: '24 × 36', mid: 24, out: 96 },
];
/** A block of the encoder: input + change. */
export function BlockCard({ x, y, model, pair, net, stage, frame, row, onClose }: Shared & { stage: number; frame: number; row: number }) {
  const i = frame * MAPS + row;
  const [r, c, input, change, out] = pair.get(`sum${stage}`).data.subarray(i * 5, i * 5 + 5);
  const { rows, cols, maps } = net.stages[stage];
  const b = BLOCKS[stage];
  return (
    <Card x={x} y={y} w={560} title={`Encoder ${b.name}, map ${model.meta.stage[stage][row]}, frame ${frame + 1}`} onClose={onClose} foot={<>Each stage has two such blocks. This is the second one, at the strongest cell of the map. The shortcut works as in <a href="#/resnet">ResNet</a>. Stages 2 and 3 halve the width and height.</>}>
      <div className="rf-row">
        <Shown name="Result" note={b.size}>
          <Pick width={234} rows={rows} cols={cols} label="Result of the block">
            <Map data={maps[frame][row]} rows={rows} cols={cols} window={{ row: r - 0.5, col: c - 0.5, w: 2, h: 2 }} />
          </Pick>
        </Shown>
        <div className="rf-list">
          <p>
            1×1 filters: {b.out} → {b.mid} maps
          </p>
          <p>3×3 filters look at the neighbours</p>
          <p>
            1×1 filters: {b.mid} → {b.out} maps
          </p>
          <p>Then add the input again:</p>
        </div>
      </div>
      <p className="rf-eq">
        max(0, input {num(input, 3)}, change {signed(change)}) = <b>{num(out, 3)}</b>
      </p>
    </Card>
  );
}

/** 128 numbers as coloured bars. */
function Code({ values, top, at, onAt, name }: { values: Float32Array; top: number; at: number; onAt: (i: number) => void; name: string }) {
  return (
    <div className="rf-code">
      <span>{name}</span>
      <div onPointerMove={(ev) => onAt(placeUnderBar(ev))} onPointerDown={(ev) => onAt(placeUnderBar(ev))}>
        <Map data={values} rows={1} cols={DEPTH} limit={top} window={{ row: 0, col: at, w: 1, h: 1 }} />
      </div>
    </div>
  );
}
const placeUnderBar = (ev: React.PointerEvent) => {
  const b = ev.currentTarget.getBoundingClientRect();
  return Math.min(DEPTH - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * DEPTH)));
};
/** One match score: a dot product of two descriptions. */
export function MatchCard({ x, y, pair, net, place, step, scores, onClose }: Shared & { scores: Float32Array[] }) {
  const all = scores[0];
  const best = all.indexOf(Math.max(...all));
  const g = net.guessAt(step, place);
  const near = { row: Math.min(ROWS - 1, Math.max(0, Math.round(place.row + g[1]))), col: Math.min(COLS - 1, Math.max(0, Math.round(place.col + g[0]))) };
  const [picked, setPicked] = useState<Place | null>(null);
  const to = picked ?? near;
  const [hand, setHand] = useState<number | null>(null);
  const a = useMemo(() => net.describe(0, place), [net, place]);
  const b = net.describe(1, to);
  const part = a.map((v, i) => v * b[i]);
  const order = [...part.keys()].sort((i, j) => Math.abs(part[j]) - Math.abs(part[i])).slice(0, 5);
  const at = hand ?? order[0];
  const sum = part.reduce((t, v) => t + v, 0);
  const rest = sum - order.reduce((t, i) => t + part[i], 0);
  const top = Math.max(maxAbs(a), maxAbs(b));
  return (
    <Card x={x} y={y} w={700} title="One match score" onClose={onClose} foot={`Two places that look alike have similar numbers, so their products add up to a large score. This is done for all ${PLACES} × ${PLACES} = ${(PLACES * PLACES).toLocaleString('en')} pairs of places. Your browser calculates these scores.`}>
      <div className="rf-row">
        <Shown name="Frame 1" note={`place: row ${place.row}, column ${place.col}`}>
          <Pick width={216} label="Frame 1">
            <Frame pixels={pair.get('one').data} />
            <Spot {...spotOf(place)} />
          </Pick>
        </Shown>
        <Shown name="Frame 2" note={`compare with row ${to.row}, column ${to.col}`}>
          <Pick width={216} label="Frame 2. Choose a place to compare with" at={to} onPick={setPicked}>
            <Frame pixels={pair.get('two').data} />
            <Spot {...spotOf(to)} />
          </Pick>
        </Shown>
        <Shown name="All scores" note={`best: ${num(all[best])} at row ${Math.floor(best / COLS)}, column ${best % COLS}`}>
          <Pick width={216} label="Scores with every place in frame 2" at={to} onPick={setPicked}>
            <Map data={all} rows={ROWS} cols={COLS} window={{ ...to, w: 1, h: 1 }} />
          </Pick>
        </Shown>
      </div>
      <Code name="Frame 1" values={a} top={top} at={at} onAt={setHand} />
      <Code name="Frame 2" values={b} top={top} at={at} onAt={setHand} />
      <Code name="Product" values={part} top={maxAbs(part)} at={at} onAt={setHand} />
      <div className="rf-row rf-row--top">
        <table className="rf-table">
          <thead>
            <tr>
              <th scope="col">Number</th>
              <th scope="col">Frame 1</th>
              <th scope="col">Frame 2</th>
              <th scope="col">Product</th>
            </tr>
          </thead>
          <tbody>
            {order.map((i) => (
              <tr key={i} data-now={i === at || undefined} onPointerEnter={() => setHand(i)}>
                <td>{i}</td>
                <td>{num(a[i], 3)}</td>
                <td>× {num(b[i], 3)}</td>
                <td>{num(part[i], 3)}</td>
              </tr>
            ))}
            <tr>
              <td colSpan={3}>The other {DEPTH - 5} products</td>
              <td>{num(rest, 3)}</td>
            </tr>
            <tr data-sum="">
              <td colSpan={3}>Sum</td>
              <td>{num(sum, 3)}</td>
            </tr>
          </tbody>
        </table>
        <p className="rf-eq rf-eq--side">
          Number {at}: {num(a[at], 3)} × {num(b[at], 3)} = {num(part[at], 3)}
          <br />
          {num(sum, 3)} ÷ √{DEPTH}
          <br />= <b>{num(sum / Math.sqrt(DEPTH), 3)}</b>
        </p>
      </div>
    </Card>
  );
}

export type LookTab = 'look' | 'halve';
/** Reading 49 scores around the guess, and how the coarser maps are made. */
export function LookCard({ x, y, net, place, step, scores, level, tab, onLevel, onTab, onClose }: Shared & { scores: Float32Array[]; level: number; tab: LookTab; onLevel: (l: number) => void; onTab: (t: LookTab) => void }) {
  const paint = usePaint();
  const small = tab === 'halve' ? Math.max(1, level) : level;
  const { rows, cols } = levelSize(small);
  const map = scores[small];
  const before = net.guessAt(step - 1, place);
  const read = lookup(scores, place, before, small);
  const top = maxAbs(scores[0]);
  const count = tab === 'look' ? SIDE * SIDE : rows * cols;
  const sweep = useSweep(count, tab === 'look' ? 420 : 260, `${tab}-${small}-${place.row}-${place.col}-${step}`);
  const i = sweep.at;
  const [dx, dy] = [(i % SIDE) - REACH, Math.floor(i / SIDE) - REACH];
  const [lx, ly] = lookAt(place, before, small, dx, dy);
  const one = between(map, rows, cols, lx, ly);
  const [mx, my] = lookAt(place, before, small, 0, 0);
  const big_ = levelSize(small - 1);
  const [hr, hc] = [Math.floor(i / cols), i % cols];
  const four = tab === 'halve' ? [0, 1, big_.cols, big_.cols + 1].map((o) => scores[small - 1][hr * 2 * big_.cols + hc * 2 + o]) : [];
  const choices = (tab === 'halve' ? [1, 2, 3] : [0, 1, 2, 3]).map((value) => ({ value, label: `${levelSize(value).rows} × ${levelSize(value).cols}` }));
  return (
    <Card
      x={x}
      y={y}
      w={622}
      title={tab === 'look' ? `Looking around the guess, update ${step}` : 'The same scores, smaller'}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={
        tab === 'look'
          ? `The network does not search the whole map. It reads 7 by 7 points around its current guess, in all four sizes: 4 × 49 = 196 numbers. Here one step in this window is ${CELL * 2 ** small} pixels of the frame. Points between cells mix the four cells around them. Outside the map counts as 0.`
          : `Every 2 by 2 scores are averaged to one. The place in frame 1 stays exact, only frame 2 gets coarser. So the same 7 by 7 window covers twice the distance. ${small === 3 ? 'At ' : 'In '}the smallest size it reaches ${REACH * CELL * 8} pixels to each side.`
      }
    >
      <div className="rf-tabs">
        <Choice label="What to show" hideLabel value={tab} onChange={onTab} options={[{ value: 'look', label: 'Look around' }, { value: 'halve', label: 'Make it smaller' }]} />
        <Choice label="Size" value={small} onChange={onLevel} options={choices} />
      </div>
      {tab === 'look' ? (
        <>
          <div className="rf-row">
            <Shown name={`Scores, ${rows} × ${cols}`} note="window around the guess">
              <Pick width={270} rows={rows} cols={cols} label="Scores with the window">
                <Map data={map} rows={rows} cols={cols} limit={top} window={{ row: my - REACH, col: mx - REACH, w: SIDE, h: SIDE }} />
                <span className="rf-dot" style={{ left: `${((lx + 0.5) / cols) * 100}%`, top: `${((ly + 0.5) / rows) * 100}%` }} />
              </Pick>
            </Shown>
            <Shown name="What it reads" note="7 × 7 numbers">
              <div className="rf-seven" role="img" aria-label="49 numbers read around the guess">
                {[...read].map((v, k) => (
                  <i key={k} data-now={k === i || undefined} style={paint(v / top, 'signed')} onPointerEnter={() => sweep.set(k)}>
                    {num(v, 1)}
                  </i>
                ))}
              </div>
            </Shown>
          </div>
          <p className="rf-eq">
            {dx || dy ? `Point ${dx} across, ${dy} down from the guess` : 'The guess itself'}: column {num(lx)}, row {num(ly)}
            <br />
            {one.parts.map((p, k) => (
              <span key={k}>
                {k > 0 && ' + '}
                {num(p.share)} × {num(p.value)}
              </span>
            ))}{' '}
            = <b>{num(one.value)}</b>
          </p>
        </>
      ) : (
        <>
          <div className="rf-row">
            <Shown name={`${big_.rows} × ${big_.cols}`}>
              <Pick width={286} rows={big_.rows} cols={big_.cols} label="Larger map">
                <Map data={scores[small - 1]} rows={big_.rows} cols={big_.cols} limit={top} window={{ row: hr * 2, col: hc * 2, w: 2, h: 2 }} />
              </Pick>
            </Shown>
            <Shown name={`${rows} × ${cols}`}>
              <Pick width={286} rows={rows} cols={cols} label="Smaller map" at={{ row: hr, col: hc }} onPick={(p) => sweep.set(p.row * cols + p.col)}>
                <Map data={map} rows={rows} cols={cols} limit={top} window={{ row: hr, col: hc, w: 1, h: 1 }} />
              </Pick>
            </Shown>
          </div>
          <p className="rf-eq">
            ({num(four[0], 3)} {four.slice(1).map((v) => signed(v)).join(' ')}) ÷ 4 = <b>{num(map[hr * cols + hc], 3)}</b>
          </p>
        </>
      )}
    </Card>
  );
}

/** What the context encoder gives: the memory at the start, and hints that stay the same. */
export function ContextCard({ x, y, model, net, place, onClose }: Shared) {
  const k = place.row * COLS + place.col;
  const line = (raw: Float32Array, name: string, channel: number, out: number) => (
    <tr key={`${name}${channel}`}>
      <td>
        {name} {channel}
      </td>
      <td>{num(raw[k], 3)}</td>
      <td>{name === 'memory' ? 'tanh' : 'max(0, …)'}</td>
      <td>
        <Tile v={out} top={1} d={3} />
      </td>
    </tr>
  );
  return (
    <Card x={x} y={y} w={520} title="A second look at frame 1" onClose={onClose} foot="A second encoder with its own weights sees only frame 1. Its 160 maps are split. 96 become the memory before the first update. 64 are context: they stay the same and tell every update what the picture is like here, for example where an edge is.">
      <table className="rf-table">
        <thead>
          <tr>
            <th scope="col">Map</th>
            <th scope="col">Encoder says</th>
            <th scope="col">Then</th>
            <th scope="col">Result here</th>
          </tr>
        </thead>
        <tbody>
          {net.raw.memory.map((r, i) => line(r, 'memory', model.meta.memory[i], Math.tanh(r[k])))}
          {net.raw.context.map((r, i) => line(r, 'context', model.meta.context[i], Math.max(0, r[k])))}
        </tbody>
      </table>
    </Card>
  );
}

/** One update at one place: gate, new content, memory, change, guess. */
export function UpdateCard({ x, y, model, net, place, step, row, onClose, onRow }: Shared & { row: number; onRow: (r: number) => void }) {
  const k = place.row * COLS + place.col;
  const at = (maps: Float32Array[], i: number) => maps[i][k];
  const [old, z, r, q, now] = [net.memory(step - 1), net.gate(step), net.reset(step), net.fresh(step), net.memory(step)];
  const before = big(net.guessAt(step - 1, place));
  const after = big(net.guessAt(step, place));
  const add: Vec = [after[0] - before[0], after[1] - before[1]];
  return (
    <Card x={x} y={y} w={640} title={`Update ${step} at one place`} onClose={onClose} foot={<>All numbers are for the chosen place. The gates work as in a <a href="#/gru">GRU</a>, but each one is a 3×3 convolution, so a place also hears its neighbours. Two more 3×3 convolutions turn all 96 memory maps into the change. Every update uses the same weights.</>}>
      <ol className="rf-in">
        <li>
          <b>196</b> match scores around the guess
        </li>
        <li>
          <b>2</b> numbers: the guess so far
        </li>
        <li>
          <b>64</b> context numbers from frame 1
        </li>
        <li>
          <b>96</b> memory numbers
        </li>
      </ol>
      <table className="rf-table">
        <thead>
          <tr>
            <th scope="col">Memory map</th>
            <th scope="col">Before</th>
            <th scope="col">Reset r</th>
            <th scope="col">New q</th>
            <th scope="col">Gate z</th>
            <th scope="col">After</th>
          </tr>
        </thead>
        <tbody>
          {model.meta.memory.map((c, i) => (
            <tr key={c} data-now={i === row || undefined} onPointerEnter={() => onRow(i)}>
              <td>{c}</td>
              <td>
                <Tile v={at(old, i)} top={1} />
              </td>
              <td>
                <Tile v={at(r, i)} top={1} scale="share" />
              </td>
              <td>
                <Tile v={at(q, i)} top={1} />
              </td>
              <td>
                <Tile v={at(z, i)} top={1} scale="share" />
              </td>
              <td>
                <Tile v={at(now, i)} top={1} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="rf-eq">
        (1 − {num(at(z, row), 3)}) × {num(at(old, row), 3)} + {num(at(z, row), 3)} × {num(at(q, row), 3)} = <b>{num(at(now, row), 3)}</b>
      </p>
      <table className="rf-table rf-table--gap">
        <thead>
          <tr>
            <th scope="col">Motion in pixels</th>
            <th scope="col">Across</th>
            <th scope="col">Down</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Guess before</th>
            <td>{num(before[0])}</td>
            <td>{num(before[1])}</td>
          </tr>
          <tr>
            <th scope="row">Change</th>
            <td>{signed(add[0], 2)}</td>
            <td>{signed(add[1], 2)}</td>
          </tr>
          <tr data-sum="">
            <th scope="row">Guess after</th>
            <td>{num(after[0])}</td>
            <td>{num(after[1])}</td>
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

/** From one guess per place to one per pixel, and the distance to the truth. */
export function EnlargeCard({ x, y, pair, net, place, step, onClose }: Shared) {
  const flow = net.guess(step);
  const field = useMemo(() => trueField(pair.meta), [pair]);
  const top = longest(field);
  const [pixel, setPixel] = useState<Vec | null>(null);
  const [px, py] = pixel ?? [place.col * CELL + 5, place.row * CELL + 2];
  const e = enlarge(flow, px, py);
  const real = truth(pair.meta, px, py);
  const miss = apart(e.motion, real);
  const pick = (p: Place) => setPixel([p.col, p.row]);
  const at = { row: py, col: px };
  const pin = <span className="rf-dot" style={{ left: `${((px + 0.5) / FW) * 100}%`, top: `${((py + 0.5) / FH) * 100}%` }} />;
  return (
    <Card x={x} y={y} w={680} title="From places to pixels" onClose={onClose} foot="The guess has one motion for each square of 8 by 8 pixels. A pixel in between mixes the four guesses around it. Then the numbers are multiplied by 8, because one step in the small map is 8 pixels. The large RAFT learns how to mix. The small one, shown here, always mixes by distance, so edges of moving things look soft.">
      <div className="rf-row">
        <Shown name="Guess" note={`${ROWS} × ${COLS} places`}>
          <Pick width={208} rows={FH} cols={FW} label="Guess, one colour per place" at={at} onPick={pick}>
            <Motion field={flow} top={top} />
            {pin}
          </Pick>
        </Shown>
        <Shown name="Enlarged" note={`${FH} × ${FW} pixels`}>
          <Pick width={208} rows={FH} cols={FW} label="Enlarged motion" at={at} onPick={pick}>
            <Motion field={flow} top={top} full />
            {pin}
          </Pick>
        </Shown>
        <Shown name="Frame 1" note={`pixel ${px} across, ${py} down`}>
          <Pick width={208} rows={FH} cols={FW} label="Frame 1" at={at} onPick={pick}>
            <Frame pixels={pair.get('one').data} />
            {pin}
          </Pick>
        </Shown>
      </div>
      <table className="rf-table rf-table--gap">
        <thead>
          <tr>
            <th scope="col">Guess of the place at</th>
            <th scope="col">Share</th>
            <th scope="col">Across</th>
            <th scope="col">Down</th>
          </tr>
        </thead>
        <tbody>
          {e.u.parts.map((p, i) => (
            <tr key={i}>
              <td>
                row {Math.min(p.row, ROWS - 1)}, column {Math.min(p.col, COLS - 1)}
              </td>
              <td>
                <Tile v={p.share} top={1} scale="share" />
              </td>
              <td>{num(p.value, 3)}</td>
              <td>{num(e.v.parts[i].value, 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={2}>Mixed, then times 8</td>
            <td>
              {num(e.u.value, 3)} → {num(e.motion[0])}
            </td>
            <td>
              {num(e.v.value, 3)} → {num(e.motion[1])}
            </td>
          </tr>
          <tr>
            <td colSpan={2}>True motion</td>
            <td>{num(real[0])}</td>
            <td>{num(real[1])}</td>
          </tr>
        </tbody>
      </table>
      <p className="rf-eq">
        error: √(({num(e.motion[0])} {signed(-real[0], 2)})² + ({num(e.motion[1])} {signed(-real[1], 2)})²) = <b>{num(miss)} pixels</b>
      </p>
    </Card>
  );
}

export type TryTab = 'steps' | 'far';
/** The average error after each update, as bars. Pointing at one chooses it. */
export function ErrorBars({ values, at, onAt, w, h, usual }: { values: number[]; at: number; onAt?: (i: number) => void; w: number; h: number; usual: number }) {
  const top = Math.max(...values);
  const each = w / values.length;
  return (
    <svg className="rf-bars" width={w} height={h + 18} role="img" aria-label={`Average error after each update: ${values.map((v, i) => `${i}: ${num(v, 1)}`).join(', ')} pixels`}>
      {values.map((v, i) => (
        <g key={i} data-now={i === at || undefined} onPointerEnter={onAt && (() => onAt(i))} onPointerDown={onAt && (() => onAt(i))}>
          <rect x={i * each} y={0} width={each} height={h + 18} fill="transparent" />
          <rect className="rf-bar" x={i * each + 1.5} y={h - Math.max(1.5, (v / top) * (h - 14))} width={each - 3} height={Math.max(1.5, (v / top) * (h - 14))} />
          {(values.length < 16 || i % 4 === 0) && (
            <text x={(i + 0.5) * each} y={h + 13} data-strong={i === usual || undefined}>
              {i}
            </text>
          )}
          {(i === at || i === 0) && (i === at || at > 2) && (
            <text x={Math.max(12, (i + 0.5) * each)} y={h - Math.max(1.5, (v / top) * (h - 14)) - 4} className="rf-bar-value">
              {num(v, 1)}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}
/** Real runs: other numbers of updates, and motion that gets larger and larger. */
export function TryCard({ x, y, model, pair, net, id, tab, onTab, onClose }: Shared & { id: string; tab: TryTab; onTab: (t: TryTab) => void }) {
  const m = model.meta;
  const [steps, setSteps] = useState(2);
  const runs = m.far[id];
  const [pick, setPick] = useState(() => { const i = runs.findIndex((r) => r.errors[m.usual] >= 1); return i < 0 ? runs.length - 1 : i; });
  const field = useMemo(() => trueField(pair.meta), [pair]);
  const top = longest(field);
  const errors = pair.meta.errors.map((e) => e[0]);
  const guess = net.guess(steps);
  const miss = useMemo(() => missed(guess, field), [guess, field]);
  const run = runs[pick];
  const which = m.pairs.findIndex((p) => p.id === id);
  const order = Object.keys(m.far).indexOf(id) * runs.length + pick;
  const size = 2 * PLACES;
  const flow = useMemo(() => model.get('far.flow').data.slice(order * size, (order + 1) * size), [model, order, size]);
  const off = run.errors[m.usual];
  return (
    <Card
      x={x}
      y={y}
      w={660}
      title={tab === 'steps' ? 'Fewer or more updates' : 'Motion that is too big'}
      onClose={onClose}
      foot={
        tab === 'steps'
          ? `${m.usual} updates is the usual number in torchvision. The bars count only pixels that can still be seen in frame 2: ${Math.round(pair.meta.seen * 100)}% of this frame. After ${m.usual} updates the average error over all pixels is ${num(pair.meta.errors[m.usual][1], 1)}.`
          : `A second set of made pairs: the whole photo moves left by the chosen distance, and new parts of the photo come in from the right. Each number is a real run with ${m.steps} updates. Only pixels that stay in the frame are counted.`
      }
    >
      <div className="rf-tabs">
        <Choice label="Experiment" hideLabel value={tab} onChange={onTab} options={[{ value: 'steps', label: 'Number of updates' }, { value: 'far', label: 'Bigger motion' }]} />
      </div>
      {tab === 'steps' ? (
        <>
          <label className="rf-slider">
            <span>
              Updates: <b>{steps}</b>
            </span>
            <input type="range" min={0} max={m.steps} value={steps} onChange={(ev) => setSteps(Number(ev.target.value))} />
          </label>
          <ErrorBars values={errors} at={steps} onAt={setSteps} w={628} h={104} usual={m.usual} />
          <div className="rf-row">
            <Shown name="Guess" note={`after ${steps} ${steps === 1 ? 'update' : 'updates'}`}>
              <Pick width={200} label="Motion after this many updates">
                <Motion field={guess} top={top} full />
              </Pick>
            </Shown>
            <Shown name="True motion" note="known, because we made it">
              <Pick width={200} label="True motion">
                <Motion field={field} top={top} />
              </Pick>
            </Shown>
            <Shown name="Error" note={`strongest colour: ${num(Math.max(...missed(net.guess(0), field)), 0)} pixels`}>
              <Pick width={200} label="Error at every place">
                <Map data={miss} rows={ROWS} cols={COLS} scale="share" limit={Math.max(...missed(net.guess(0), field))} />
              </Pick>
            </Shown>
          </div>
          <p className="rf-verdict">
            After {steps} {steps === 1 ? 'update' : 'updates'} the motion is off by <b>{num(errors[steps], 2)}</b> pixels on average. After {m.usual} it is {num(errors[m.usual], 2)}, after {m.steps} it is {num(errors[m.steps], 2)}.
          </p>
        </>
      ) : (
        <>
          <div className="rf-tabs">
            <Choice label="Move by" value={pick} onChange={setPick} options={runs.map((r, value) => ({ value, label: r.size }))} />
          </div>
          <ErrorBars values={run.errors} at={m.usual} w={628} h={92} usual={m.usual} />
          <div className="rf-row">
            <Shown name="The move, to scale" note={`${run.size} of ${FW} pixels`}>
              <Pick width={200} label={`The frame moved left by ${run.size} pixels`}>
                <div className="rf-shift">
                  <div style={{ transform: `translateX(${(-run.size / FW) * 100}%)` }}>
                    <Frame pixels={model.get('far.one').data.subarray(which * FW * FH * 3, (which + 1) * FW * FH * 3)} />
                  </div>
                </div>
              </Pick>
            </Shown>
            <Shown name={`Found after ${m.usual} updates`} note="one even colour would be right">
              <Pick width={200} label="Motion found">
                <Motion field={flow} top={(run.size / CELL) * 1.25} full />
                <Arrows field={flow} every={8} />
              </Pick>
            </Shown>
            <Shown name="All sizes" note={`error after ${m.usual} updates, in pixels`}>
              <table className="rf-sizes">
                <tbody>
                  {runs.map((r, i) => (
                    <tr key={r.size} data-now={i === pick || undefined}>
                      <th scope="row">{r.size}</th>
                      <td>{num(r.errors[m.usual], 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Shown>
          </div>
          <p className="rf-verdict">
            {off < 1 ? (
              <>
                The photo moved {run.size} pixels and the network follows it: the average error is only <b>{num(off, 2)}</b> pixels.
              </>
            ) : (
              <>
                The photo moved {run.size} pixels and the network loses some of it: the average error is <b>{num(off, 2)}</b> pixels{run.errors[m.steps] < off * 0.7 ? `, and ${num(run.errors[m.steps], 2)} after ${m.steps} updates` : `, and still ${num(run.errors[m.steps], 2)} after ${m.steps} updates`}.
              </>
            )}
          </p>
        </>
      )}
    </Card>
  );
}
