import { useEffect, useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, reducedMotion, useTheme, type Scale } from '../../ui';
import { PHOTO, ROLES, ROLE_NAMES, STEM, lineOf, opsOf, reach, roleOf, stepName, swapOf, together, weightsOf, windowOf, type BuiltModule, type Cut, type ModelMeta, type Net, type One, type PhotoMeta, type Role, type Step, type Wide } from './data';

interface Window extends Cell {
  h?: number;
  w?: number;
}
/** A map or a filter inside a card. Point at it to choose a cell. */
function Pic({ data, rows, cols = rows, size, scale, limit, at, onCell, label }: { data: ArrayLike<number>; rows: number; cols?: number; size: number; scale?: Scale; limit?: number; at?: Window; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor((v / s) * n)));
    onCell?.({ row: f(ev.clientY - b.top, b.height, rows), col: f(ev.clientX - b.left, b.width, cols) });
  };
  // A window may start outside the map. Only the part on the map is marked.
  const cut = (from: number, len: number, n: number) => {
    const a = Math.max(0, from);
    return [`${(a / n) * 100}%`, `${((Math.min(n, from + len) - a) / n) * 100}%`];
  };
  const [top, height] = at ? cut(at.row, at.h ?? 1, rows) : [];
  const [left, width] = at ? cut(at.col, at.w ?? 1, cols) : [];
  return (
    <div className="nx-neuron" role="img" aria-label={label} style={{ width: size, height: (size * rows) / cols, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={rows} cols={cols} scale={scale} limit={limit} />
      {at && <span className="nx-window" style={{ left, top, width, height }} />}
    </div>
  );
}
function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="i3-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
/** The colour and name of a branch. */
export function Chip({ role }: { role: Role }) {
  return (
    <span className="i3-chip">
      <i style={{ background: `var(--i3-${role})` }} />
      {ROLE_NAMES[role]}
    </span>
  );
}
const usePaint = () => {
  const { dark } = useTheme();
  return (v: number, s: Scale) => {
    const c = colorOf(v, s, dark);
    return { background: css(c), color: inkOn(c) };
  };
};
const whole = (v: number) => Math.round(v).toLocaleString('en');
const big = (v: number) => (v >= 1000 ? whole(v) : num(v));
const add = (a: number[]) => a.reduce((t, v) => t + v, 0);
const signed = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
const square = (side: number) => `(${side}, ${side})`;

/** Stops of a sweep over a square map. Large maps are crossed in bigger steps, so one pass stays short. */
function useStops(side: number, ms: number, restartOn: unknown) {
  const step = Math.ceil(side / 14);
  const n = Math.ceil(side / step);
  const sweep = useSweep(n * n, ms, restartOn);
  const [picked, setPicked] = useState<Cell | null>(null);
  useEffect(() => setPicked(null), [restartOn]);
  // Start in the middle, not in a corner where there is little to see. With reduced motion a sweep rests on its last stop.
  const turn = (n >> 1) * (n + 1) + (reducedMotion() ? 1 : 0);
  const stop = (sweep.at + turn) % (n * n);
  const at = picked ?? { row: Math.floor(stop / n) * step, col: (stop % n) * step };
  const choose = (c: Cell) => {
    sweep.set((Math.floor(c.row / step) * n + Math.floor(c.col / step) - turn + n * n) % (n * n));
    setPicked(c);
  };
  const toggle = () => {
    setPicked(null);
    sweep.toggle();
  };
  return { at, choose, toggle, playing: sweep.playing };
}

/** Batch norm and ReLU as one line, for a sum. */
function Rescale({ of }: { of: { z: number; slope: number; shift: number } }) {
  return (
    <>
      max(0, {num(of.z, 3)} × {num(of.slope, 3)} {signed(of.shift)}) = <b>{num(Math.max(0, of.z * of.slope + of.shift), 3)}</b>
    </>
  );
}
function Nine({ values, limit, scale, label }: { values: ArrayLike<number>; limit: number; scale: Scale; label: string }) {
  const paint = usePaint();
  return (
    <div className="i3-small" role="img" aria-label={`${label}: ${Array.from(values, (v) => num(v)).join(', ')}`}>
      {Array.from(values, (v, i) => (
        <i key={i} style={paint(v / limit, scale)}>
          {num(v)}
        </i>
      ))}
    </div>
  );
}
const COLORS = ['Red', 'Green', 'Blue'];
/** The first layer: all 27 products of one filter, sliding, then batch norm and ReLU. */
export function FirstCard({ x, y, net, model, row, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; row: number; onClose: () => void }) {
  const map = model.meta.stem['1a'][row];
  const { at, choose, playing, toggle } = useStops(149, 420, map);
  const kernels = net.kernels[row];
  const windows = net.input.map((p) => Array.from({ length: 9 }, (_, i) => p[(at.row * 2 + Math.floor(i / 3)) * PHOTO + at.col * 2 + (i % 3)]));
  const products = windows.map((w, c) => w.map((v, i) => v * kernels[c][i]));
  const sums = products.map(add);
  const wTop = Math.max(...kernels.map(maxAbs));
  const pTop = Math.max(...products.map(maxAbs));
  return (
    <Card x={x} y={y} w={700} title={`First layer, filter ${map}: 3×3 on three colours`} onClose={onClose} playing={playing} onPlay={toggle} foot="The model first turns every pixel into a number from −1 to 1. The filter moves two pixels at a time, so a photo 299 pixels wide becomes a map 149 cells wide. The last line is batch norm, which rescales the sum, and ReLU, which turns values below 0 into 0. They follow every filter in this network.">
      <div className="i3-row">
        <div className="i3-first">
          <span />
          <span>9 pixels</span>
          <span />
          <span>9 weights</span>
          <span />
          <span>9 products</span>
          <span>Sum</span>
          {COLORS.map((name, c) => (
            <div key={name}>
              <b>{name}</b>
              <Nine values={windows[c]} limit={1} scale="signed" label={`${name} pixels`} />
              <span>×</span>
              <Nine values={kernels[c]} limit={wTop} scale="weight" label={`${name} weights`} />
              <span>=</span>
              <Nine values={products[c]} limit={pTop} scale="signed" label={`${name} products`} />
              <span className="xp-num">{num(sums[c])}</span>
            </div>
          ))}
        </div>
        <Shown name="Result" note="(149, 149)">
          <Pic data={net.stem['1a'][row]} rows={149} size={168} at={at} onCell={choose} label="Result" />
        </Shown>
      </div>
      <p className="i3-eq">
        {num(sums[0], 3)} {signed(sums[1])} {signed(sums[2])} = {num(net.raw[row][at.row * 149 + at.col], 3)}
        <br />
        <Rescale of={{ z: net.raw[row][at.row * 149 + at.col], ...lineOf(model, '1a', map) }} />
      </p>
    </Card>
  );
}

/** A 1×1 sum: one spot, all maps. */
function OneSum({ sum, inputs, from, at, set }: { sum: One; inputs: number; from: (map: number) => ReactNode; at: number; set: (i: number) => void }) {
  const paint = usePaint();
  const v = maxAbs(sum.values);
  const w = maxAbs(sum.weights);
  return (
    <table className="i3-table">
      <thead>
        <tr>
          <th scope="col">Input map</th>
          <th scope="col">Made by</th>
          <th scope="col">Value</th>
          <th scope="col">Weight</th>
          <th scope="col">Adds</th>
        </tr>
      </thead>
      <tbody>
        {sum.maps.map((m, i) => (
          <tr key={m} data-now={at === i || undefined} style={{ opacity: i <= at ? 1 : 0.3 }} onPointerEnter={() => set(i)}>
            <td>{m}</td>
            <td>{from(m)}</td>
            <td>
              <span className="i3-tile" style={paint(sum.values[i] / v, 'signed')}>
                {num(sum.values[i], 3)}
              </span>
            </td>
            <td>
              <span className="i3-tile" style={paint(sum.weights[i] / w, 'weight')}>
                × {num(sum.weights[i], 3)}
              </span>
            </td>
            <td>{num(sum.values[i] * sum.weights[i], 3)}</td>
          </tr>
        ))}
        <tr style={{ opacity: at >= 5 ? 1 : 0.3 }}>
          <td colSpan={4}>The other {whole(inputs - 5)} maps</td>
          <td>{num(sum.rest, 3)}</td>
        </tr>
        <tr data-sum="" style={{ opacity: at >= 6 ? 1 : 0.3 }}>
          <td colSpan={4}>Sum</td>
          <td>{num(sum.z, 3)}</td>
        </tr>
      </tbody>
    </table>
  );
}
/** The products of one input map under a filter of any shape. */
function WideSum({ sum, h, w, at, set }: { sum: Wide; h: number; w: number; at: number; set: (i: number) => void }) {
  const paint = usePaint();
  const v = maxAbs(sum.window);
  const k = maxAbs(sum.weight);
  return (
    <div className="i3-cells" role="img" aria-label={`${h * w} values, each times its weight`} style={{ gridTemplateColumns: `repeat(${w}, ${w === 5 ? 46 : 58}px)`, fontSize: w === 5 ? 10.5 : undefined, lineHeight: h > 3 ? '16px' : undefined }}>
      {sum.window.map((value, i) => (
        <span key={i} data-now={at === i || undefined} style={{ opacity: i <= at ? 1 : 0.3 }} onPointerEnter={() => set(i)}>
          <i style={paint(value / v, 'signed')}>{num(value)}</i>
          <i style={paint(sum.weight[i] / k, 'weight')}>×{num(sum.weight[i], w === 5 ? 2 : 3)}</i>
        </span>
      ))}
    </div>
  );
}
function WideLines({ sum, inputs }: { sum: Wide; inputs: number }) {
  return (
    <p className="i3-eq">
      {sum.window.length} products {num(add(sum.window.map((v, i) => v * sum.weight[i])), 3)}, the other {inputs - 1} maps {signed(sum.rest)}, sum {num(sum.z, 3)}
      <br />
      <Rescale of={sum} />
    </p>
  );
}

/** The other layers before the first module. */
export function StemCard({ x, y, net, model, col, row, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; col: '2a' | '2b' | '3b' | '4a'; row: number; onClose: () => void }) {
  const i = STEM.findIndex((l) => l.col === col);
  const { side } = STEM[i];
  const inputs = STEM[i - 1].maps;
  const one = col === '3b' ? net.sums['3b'][row] : null;
  const wide = col === '3b' ? null : net.sums[col][row];
  const sweep = useSweep(one ? 10 : 13, 440, `${col}-${row}`);
  const result = (
    <Shown name="Result" note={square(side)}>
      <Pic data={net.stem[col][row]} rows={side} size={140} at={one ?? wide!} label="Result, with the cell that is explained" />
    </Shown>
  );
  return (
    <Card x={x} y={y} w={568} title={`${STEM[i].name} filter, map ${model.meta.stem[col][row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={one ? `A 1×1 filter does not look at neighbours. At one spot it weighs all ${inputs} maps and adds them up. This is the strongest cell of the map.` : `The filter weighs a spot and its eight neighbours in all ${inputs} maps. The nine cells are from input map ${wide!.map}. This is the strongest cell of the result.`}>
      <div className="i3-row i3-row--mid">
        {one ? <OneSum sum={one} inputs={inputs} from={() => 'pool'} at={sweep.at} set={sweep.set} /> : <WideSum sum={wide!} h={3} w={3} at={sweep.at} set={sweep.set} />}
        {result}
      </div>
      {wide ? (
        <WideLines sum={wide} inputs={inputs} />
      ) : (
        <p className="i3-eq">
          <Rescale of={one!} />
        </p>
      )}
    </Card>
  );
}

/** Pooling of any map: the largest of nine cells, or their average. */
function Pool({ map, side, out, kind, stops, name }: { map: Float32Array; side: number; out: Float32Array; kind: 'avg' | 'max'; stops: ReturnType<typeof useStops>; name: string }) {
  const paint = usePaint();
  const small = Math.sqrt(out.length);
  const { at, choose } = stops;
  const from = kind === 'avg' ? { row: at.row - 1, col: at.col - 1 } : { row: at.row * 2, col: at.col * 2 };
  const top = maxAbs(map);
  const cells = windowOf(map, side, kind, at.row, at.col);
  const inside = (i: number) => {
    const [r, c] = [from.row + Math.floor(i / 3), from.col + (i % 3)];
    return r >= 0 && c >= 0 && r < side && c < side;
  };
  const max = Math.max(...cells);
  return (
    <div className="i3-row">
      <Shown name={name} note={square(side)}>
        <Pic data={map} rows={side} size={172} limit={top} at={{ ...from, h: 3, w: 3 }} onCell={(c) => choose(kind === 'avg' ? c : { row: Math.min(small - 1, c.row >> 1), col: Math.min(small - 1, c.col >> 1) })} label={name} />
      </Shown>
      <div>
        <div className="i3-pool">
          {cells.map((v, i) => (
            <span key={i} data-max={(kind === 'max' && v === max && max > 0) || undefined} data-out={!inside(i) || undefined} style={inside(i) ? paint(v / top, 'signed') : undefined}>
              {num(v)}
            </span>
          ))}
        </div>
        <p className="i3-eq">
          {kind === 'avg' ? `${num(add(cells))} ÷ 9 = ` : 'max = '}
          <b>{num(out[at.row * small + at.col])}</b>
        </p>
      </div>
      <Shown name="Pooled" note={square(small)}>
        <Pic data={out} rows={small} size={172} limit={top} at={at} onCell={choose} label="Pooled map" />
      </Shown>
    </div>
  );
}
export function PoolCard({ x, y, net, model, col, row, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; col: 'p1' | 'p2'; row: number; onClose: () => void }) {
  const before = col === 'p1' ? '2b' : '4a';
  const side = col === 'p1' ? 147 : 71;
  const small = (side - 1) / 2;
  const stops = useStops(small, 420, `${col}-${row}`);
  const map = model.meta.stem[before][row];
  return (
    <Card x={x} y={y} w={560} title={`Max pooling, map ${map}`} onClose={onClose} playing={stops.playing} onPlay={stops.toggle} foot={`Of every 3 by 3 window only the largest number is kept. The window moves two cells at a time, so the map goes from ${side} to ${small} cells wide. The number of maps stays the same.`}>
      <Pool map={net.stem[before][row]} side={side} out={net.stem[col][row]} kind="max" stops={stops} name={`Map ${map}`} />
    </Card>
  );
}

/** A number opens that step of the branch. */
export type Tab = number | 'swap' | 'join' | 'off';
export const MODULE_CARD = 600;
interface Part {
  net: Net;
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  index: number;
  row: number;
}
export function ModuleCard({ x, y, tab, onTab, cut, onCut, onClose, ...p }: Part & { x: number; y: number; tab: Tab; onTab: (t: Tab) => void; cut: Cut; onCut: (c: Cut) => void; onClose: () => void }) {
  const m = p.net.modules[p.index];
  const { links, role } = m.rows[p.row];
  const swap = swapOf(m.branches.find((b) => b.role === role)!);
  const link = typeof tab === 'number' ? links[tab] : null;
  const what = link ? (link.src ? 'pool' : 'sum') : (tab as 'swap' | 'join' | 'off');
  const key = `${p.photo.meta.classes[0]}-${p.index}-${p.row}-${tab}`;
  const side = what === 'join' || m.kind === 'B' || m.kind === 'D' ? m.sideOut : m.side;
  const stops = useStops(side, 340, key);
  const count = what === 'swap' && swap ? swap.big.h * swap.big.w : link?.wide ? link.wide.window.length + 4 : 10;
  const sweep = useSweep(count, what === 'swap' ? 520 : 440, key);
  const player = what === 'pool' || what === 'join' ? stops : sweep;
  const still = what === 'off' || (what === 'swap' && swap?.aside);
  return (
    <Card x={x} y={y} w={MODULE_CARD} title={what === 'off' || what === 'join' ? `Module ${m.name}` : `Module ${m.name}, ${role === 0 ? '1×1' : ROLE_NAMES[role].toLowerCase()} branch`} onClose={onClose} playing={player.playing} onPlay={still ? undefined : player.toggle}>
      <div className="i3-tabs">
        <Choice<Tab>
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            ...links.map((l, i) => ({ value: i as Tab, label: l.step.pool ? 'Pool' : stepName(l.step), title: links.length > 1 ? `Step ${i + 1}, ${stepName(l.step)}` : undefined })),
            ...(swap ? [{ value: 'swap' as Tab, label: 'Swap' }] : []),
            { value: 'join' as Tab, label: 'Join' },
            { value: 'off' as Tab, label: 'Switch off' },
          ]}
        />
      </div>
      {link?.src && (
        <>
          <Pool map={link.src} side={m.side} out={link.data} kind={link.step.pool!} stops={stops} name={`Input map ${link.channel}`} />
          <p className="nx-card-foot">
            {link.step.pool === 'avg'
              ? `Each cell becomes the average of itself and its eight neighbours. Outside the map counts as 0. The map keeps its size. All ${whole(m.in)} input maps are smoothed like this, and a 1×1 filter then mixes them.`
              : `The largest of nine cells is kept, and the window moves two cells at a time. No filter follows. All ${whole(m.in)} input maps go straight into the pile, only smaller.`}
          </p>
        </>
      )}
      {link?.one && <OneStep {...p} step={tab as number} sum={link.one} sweep={sweep} />}
      {link?.wide && <WideStep {...p} step={tab as number} sum={link.wide} sweep={sweep} />}
      {what === 'swap' && swap && (swap.aside ? <Aside {...p} /> : <SwapStep {...p} sweep={sweep} />)}
      {what === 'join' && <Join {...p} stops={stops} />}
      {what === 'off' && <Off {...p} cut={cut} onCut={onCut} />}
    </Card>
  );
}
type Sweep = ReturnType<typeof useSweep>;
type StepPart = Part & { step: number; sweep: Sweep };
/** Where an input map of a module came from. */
const source = (net: Net, index: number, map: number) => (index > 0 ? <Chip role={roleOf(net.modules[index - 1], map)} /> : 'pool');

function OneStep({ net, index, row, step, sum, sweep }: StepPart & { sum: One }) {
  const m = net.modules[index];
  const { links, role } = m.rows[row];
  const { data, channel, step: s } = links[step];
  return (
    <>
      <div className="i3-row">
        <OneSum sum={sum} inputs={s.in} from={(map) => source(net, index, map)} at={sweep.at} set={sweep.set} />
        <Shown name={`Map ${channel}`} note={square(s.side)}>
          <Pic data={data} rows={s.side} size={120} at={sum} label={`Map ${channel}, with the cell that is explained`} />
        </Shown>
      </div>
      <p className="i3-eq">
        <Rescale of={sum} />
      </p>
      <p className="nx-card-foot">
        A 1×1 filter looks at one spot only and weighs all {whole(s.in)} {role === 3 ? 'pooled maps' : 'maps that come in'}.{' '}
        {step < links.length - 1 && `It makes ${s.out} maps out of ${whole(s.in)}, so the larger filters after it have less to read. `}
        {index > 0 && `“Made by” is the branch of module ${net.modules[index - 1].name} the input came from.`}
      </p>
    </>
  );
}

/** Cells of the module's input that one cell depends on. */
function Sees({ h, w }: { h: number; w: number }) {
  const n = 13;
  const on = (v: number, len: number) => Math.abs(v - 6) <= (len - 1) / 2;
  return (
    <svg className="i3-sees" width={78} height={78} viewBox={`0 0 ${n} ${n}`} role="img" aria-label={`Sees ${h} by ${w} cells`}>
      {Array.from({ length: n * n }, (_, i) => (
        <rect key={i} x={(i % n) + 0.06} y={Math.floor(i / n) + 0.06} width={0.88} height={0.88} data-on={(on(Math.floor(i / n), h) && on(i % n, w)) || undefined} />
      ))}
    </svg>
  );
}
function WideStep({ net, index, row, step, sum, sweep }: StepPart & { sum: Wide }) {
  const m = net.modules[index];
  const { links } = m.rows[row];
  const { data, channel, step: s } = links[step];
  const before = step > 0 ? links[step - 1] : null;
  const { h, w, stride } = s;
  const from = stride === 1 ? { row: sum.row - (h - 1) / 2, col: sum.col - (w - 1) / 2 } : { row: sum.row * 2, col: sum.col * 2 };
  const size = w === 5 ? 118 : 140;
  const seen = reach(links, step);
  const cells = <WideSum sum={sum} h={h} w={w} at={sweep.at} set={sweep.set} />;
  const below = w === 7;
  return (
    <>
      <div className="i3-row">
        {before ? (
          <Shown name={`Map ${sum.map}`} note={`from the ${stepName(before.step)}`}>
            <Pic data={before.data} rows={m.side} size={size} at={{ ...from, h, w }} label={`Map ${sum.map}, with the cells under the filter`} />
          </Shown>
        ) : (
          <div className="i3-shown">
            <b>Input map {sum.map}</b>
            <span>made by {source(net, index, sum.map)}</span>
          </div>
        )}
        {!below && cells}
        {below && (
          <Shown name={`Sees ${seen.h}×${seen.w}`} note="cells of the module's input">
            <Sees {...seen} />
          </Shown>
        )}
        <Shown name={`Map ${channel}`} note={square(s.side)}>
          <Pic data={data} rows={s.side} size={size} at={sum} label={`Map ${channel}, with the cell that is explained`} />
        </Shown>
        {!below && w === 1 && (
          <Shown name={`Sees ${seen.h}×${seen.w}`} note="input cells">
            <Sees {...seen} />
          </Shown>
        )}
      </div>
      {below && <div className="i3-below">{cells}</div>}
      <WideLines sum={sum} inputs={s.in} />
      <p className="nx-card-foot">
        {h === 1 && `This filter is 1 cell high and ${w} wide, so it looks left and right only. `}
        {w === 1 && `This filter is ${h} cells high and 1 wide, so it looks up and down only. `}
        {h > 1 && w > 1 && `The filter weighs ${h} by ${w} cells in all ${whole(s.in)} maps. `}
        {stride === 2 && `It moves two cells at a time, so the map shrinks from ${m.side} to ${m.sideOut} cells wide. `}
        One cell of the result now depends on {seen.h} by {seen.w} cells of what came into the module. This is {step === links.length - 1 ? 'the strongest cell of the map' : 'the cell that the next step reads'}.
      </p>
    </>
  );
}

/** Weights and multiplications of the large filter and of the small ones that replace it. */
function Cost({ large, small, color }: { large: Step; small: Step[]; color: string }) {
  const [a, b] = [weightsOf(large), add(small.map(weightsOf))];
  const line = (name: string, w: number, ops: number, fill: string) => (
    <>
      <span>{name}</span>
      <i style={{ width: (200 * w) / a, background: fill }} />
      <b>{whole(w)}</b>
      <b>{num(ops / 1e6, 1)} million</b>
    </>
  );
  return (
    <div className="i3-cost">
      <span />
      <span />
      <span>Weights</span>
      <span>Multiplications</span>
      {line(stepName(large), a, opsOf(large), 'var(--control)')}
      {line(small.map(stepName).join(' and '), b, add(small.map(opsOf)), color)}
      <p>
        The small ones need <strong>{a / b >= 1.5 ? `${num(a / b, 1)} times` : `${Math.round((1 - b / a) * 100)}%`} fewer</strong> weights and multiplications.
      </p>
    </div>
  );
}
/** Two filters in a row, next to the one large filter they stand in for. */
function SwapStep({ net, index, row, sweep }: Part & { sweep: Sweep }) {
  const m = net.modules[index];
  const { links, role } = m.rows[row];
  const swap = swapOf(m.branches.find((b) => b.role === role)!)!;
  const { big: large, at } = swap;
  const [a, b] = [links[at - 1], links[at]];
  const [ka, kb] = [a.wide!.weight, b.wide!.weight];
  const pattern = useMemo(() => together(ka, a.step, kb, b.step), [ka, kb, a, b]);
  const cell = { row: Math.floor(sweep.at / large.w), col: sweep.at % large.w };
  // Every pair of small weights whose steps add up to this cell.
  const pairs = Array.from(ka, (_, i) => {
    const [r, c] = [cell.row - Math.floor(i / a.step.w), cell.col - (i % a.step.w)];
    return r >= 0 && c >= 0 && r < b.step.h && c < b.step.w ? { i, j: r * b.step.w + c } : null;
  }).filter((v) => v !== null);
  const line = a.step.h !== a.step.w;
  const px = 150 / large.w;
  const small = (k: typeof a, picked: number) => (
    <Pic data={k.wide!.weight} rows={k.step.h} cols={k.step.w} size={px * k.step.w} scale="weight" at={line ? { row: Math.floor(picked / k.step.w), col: picked % k.step.w } : undefined} label={`${stepName(k.step)} weights`} />
  );
  return (
    <>
      <div className="i3-row i3-swap">
        <Shown name={stepName(a.step)} note={`${a.step.h * a.step.w} weights`}>
          {small(a, pairs[0].i)}
        </Shown>
        <span>then</span>
        <Shown name={stepName(b.step)} note={`${b.step.h * b.step.w} weights`}>
          {small(b, pairs[0].j)}
        </Shown>
        <span>act like</span>
        <Shown name={`one ${stepName(large)}`} note={`${large.h * large.w} weights`}>
          <Pic data={pattern} rows={large.h} cols={large.w} size={150} scale="weight" at={cell} onCell={(c) => sweep.set(c.row * large.w + c.col)} label={`The ${stepName(large)} pattern both make together`} />
        </Shown>
      </div>
      <p className="i3-eq">
        {line ? `${num(ka[pairs[0].i], 4)} × ${num(kb[pairs[0].j], 4)}` : pairs.length === 1 ? '1 product of two weights' : `${pairs.length} products of two weights, added up`} = <b>{num(pattern[sweep.at], 6)}</b>
      </p>
      <Cost large={large} small={swap.small} color={`var(--i3-${role})`} />
      <p className="nx-card-foot">
        {line
          ? `Every cell of the ${stepName(large)} pattern is one weight of the row times one of the column. So the pair cannot make every pattern a real ${stepName(large)} filter could. `
          : `Both ways see 5 by 5 cells. With the same number of maps everywhere, 9 + 9 weights replace 25, which is 28% less. The short branch of this module still has a real 5×5. `}
        The picture is one path through one map in between, without the batch norm and ReLU there.{links.length === 5 && ' This branch does it twice: these are its last two filters.'}
      </p>
    </>
  );
}
/** The last modules: a 1×3 and a 3×1 that both read the same maps. */
function Aside({ net, index, row }: Part) {
  const m = net.modules[index];
  const { role } = m.rows[row];
  const swap = swapOf(m.branches.find((b) => b.role === role)!)!;
  const two = [0, 1].map((v) => m.rows.find((r) => r.role === role && r.variant === v)!.links[swap.at]);
  const half = swap.small[0].out;
  return (
    <>
      <div className="i3-row i3-row--mid i3-aside">
        {two.map((l) => (
          <div key={stepName(l.step)}>
            <Shown name={stepName(l.step)} note={`makes ${l.step.out} maps`}>
              <Pic data={l.wide!.weight} rows={l.step.h} cols={l.step.w} size={36 * l.step.w} scale="weight" label={`${stepName(l.step)} weights`} />
            </Shown>
            <span>→</span>
            <Shown name={`Map ${l.channel}`} note={square(m.side)}>
              <Pic data={l.data} rows={m.side} size={110} label={`Map ${l.channel}`} />
            </Shown>
          </div>
        ))}
      </div>
      <Cost large={swap.big} small={swap.small} color={`var(--i3-${role})`} />
      <p className="nx-card-foot">
        Here the row and the column do not follow each other. Both read the same {swap.big.in} maps, and their results are joined: {half} + {half} = {2 * half} maps. So half of the new maps look left and right, and the other half up and down. None of them sees the corners of a 3×3 window. The paper does this where maps are only 8 cells wide.
      </p>
    </>
  );
}

const wayOf = (m: BuiltModule) => m.branches.map((b) => b.out);
/** Joining: at one spot, the maps of all branches stand next to each other. */
function Join({ net, index, stops }: Part & { stops: ReturnType<typeof useStops> }) {
  const paint = usePaint();
  const m = net.modules[index];
  const side = m.sideOut;
  const last = m.rows.map((r) => r.links[r.links.length - 1].data);
  const limit = Math.max(...last.map(maxAbs));
  const { at, choose } = stops;
  let start = 0;
  return (
    <>
      <div className="i3-join">
        {m.branches.map(({ role }) => (
          <section key={role}>
            <h3>
              <Chip role={role} />
            </h3>
            <div>
              {m.rows.map(
                (r, i) =>
                  r.role === role && (
                    <div key={i}>
                      <Pic data={last[i]} rows={side} size={48} limit={limit} at={at} onCell={choose} label={`Map ${r.pile}`} />
                      <span className="i3-tile" style={paint(last[i][at.row * side + at.col] / limit, 'signed')}>
                        {num(last[i][at.row * side + at.col])}
                      </span>
                    </div>
                  ),
              )}
            </div>
          </section>
        ))}
      </div>
      <div className="i3-stack" role="img" aria-label={`${m.total} maps: ${m.branches.map((b) => `${ROLE_NAMES[b.role]} ${b.out}`).join(', ')}`}>
        {m.branches.map((b) => {
          const first = start;
          start += b.out;
          return (
            <div key={b.role} style={{ flexGrow: b.out }}>
              <i style={{ background: `var(--i3-${b.role})` }} />
              <b>{b.out}</b>
              <span>
                {first} to {start - 1}
              </span>
            </div>
          );
        })}
      </div>
      <p className="i3-eq">
        {wayOf(m).join(' + ')} = <b>{whole(m.total)} maps</b>
      </p>
      <p className="nx-card-foot">
        Joining changes no number. The maps of all branches are put behind each other in one pile, {index < 10 ? 'and every filter of the next module can read all of them' : 'and the last step averages all of them'}. Ten of the {whole(m.total)} maps are drawn. The bar shows all of them, with their numbers in the pile.
      </p>
    </>
  );
}

function Off({ photo, model, index, cut, onCut }: Part & { cut: Cut; onCut: (c: Cut) => void }) {
  const paint = usePaint();
  const { off, classes, probs } = photo.meta;
  const { names, modules } = model.meta;
  const best = names[classes[0]];
  const run = cut && off[cut.module][cut.role];
  const what = cut && `the ${ROLE_NAMES[cut.role].toLowerCase()} branch of ${modules[cut.module].name}`;
  const runs = off.flat().filter((r) => r !== null);
  const kept = runs.filter((r) => r.best[0] === classes[0]).length;
  return (
    <>
      <div className="i3-off">
        <Choice label={`Off in ${modules[index].name}`} value={cut && cut.module === index ? String(cut.role) : 'none'} onChange={(v) => onCut(v === 'none' ? null : { module: index, role: +v as Role })} options={[{ value: 'none', label: 'None' }, ...modules[index].branches.map(({ role }) => ({ value: String(role), label: ROLE_NAMES[role] }))]} />
      </div>
      <p className="i3-verdict" role="status">
        {!run ? (
          <>
            With all branches on, Inception V3 says <b>{best}</b>, {pct(probs[0])}.
          </>
        ) : run.best[0] === classes[0] ? (
          <>
            Without {what} it still says <b>{best}</b>: {pct(probs[0])} became {pct(run.best[1])}.
          </>
        ) : (
          <>
            Without {what} it says <b>{names[run.best[0]]}</b>, {pct(run.best[1])}. {best} went from {pct(probs[0])} to {pct(run.probs[0])}.
          </>
        )}
      </p>
      <table className="i3-runs">
        <thead>
          <tr>
            <td />
            {modules.map((m) => (
              <th key={m.name} scope="col">
                {m.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ROLES.map((role) => (
            <tr key={role}>
              <th scope="row">
                <Chip role={role} />
              </th>
              {modules.map((m, i) => {
                const r = off[i][role];
                if (!r) return <td key={m.name} aria-label={`${m.name} has no such branch`} />;
                const changed = r.best[0] !== classes[0];
                const on = cut?.module === i && cut.role === role;
                const says = `${m.name} without ${ROLE_NAMES[role].toLowerCase()} branch: ${changed ? `now ${names[r.best[0]]}, ` : ''}${best} ${pct(r.probs[0])}`;
                return (
                  <td key={m.name}>
                    <button type="button" data-nav="" tabIndex={-1} aria-pressed={on} aria-label={says} title={says} style={paint(r.probs[0], 'share')} onClick={() => onCut(on ? null : { module: i, role })}>
                      {Math.round(r.probs[0] * 100)}
                      {changed && <span aria-hidden="true">×</span>}
                    </button>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        Every cell is one real run in PyTorch with all maps of one branch set to 0. The number is the share left for {best}, in percent. A cross means another answer won. For this photo the answer stays the same in {kept} of {runs.length} runs. Modules 6a and 7a have no 1×1 branch. The maps on the board still show the full network.
      </p>
    </>
  );
}

/** Average each map, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, net, index, cut, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; net: Net; index: number; cut: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const last = net.modules[10];
  return (
    <Card x={x} y={y} w={520} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Each of the last ${whole(last.total)} maps is averaged to one number, and every class has its own weight for it. “Made by” is the branch of module ${last.name}.${cut ? ' This is the sum with all branches on. The bars on the right are for the run without a branch.' : ''}`}>
      <table className="i3-table i3-why">
        <thead>
          <tr>
            <th scope="col">Map</th>
            <th scope="col">Made by</th>
            <th scope="col">Average</th>
            <th scope="col">Weight</th>
            <th scope="col">Adds</th>
          </tr>
        </thead>
        <tbody>
          {w.channels.map((c, i) => (
            <tr key={c}>
              <td>
                <span className="i3-mini">
                  <Pixels data={maps.subarray(i * 64, i * 64 + 64)} rows={8} cols={8} />
                </span>{' '}
                {c}
              </td>
              <td>
                <Chip role={roleOf(last, c)} />
              </td>
              <td>{num(w.average[i], 3)}</td>
              <td>× {num(w.weight[i], 3)}</td>
              <td>{num(w.average[i] * w.weight[i], 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={4}>These ten, the largest</td>
            <td>{num(add(w.average.map((v, i) => v * w.weight[i])), 3)}</td>
          </tr>
          <tr>
            <td colSpan={4}>The other {whole(last.total - 10)} maps</td>
            <td>{num(w.rest, 3)}</td>
          </tr>
          <tr>
            <td colSpan={4}>Bias</td>
            <td>{num(w.bias, 3)}</td>
          </tr>
          <tr data-sum="">
            <td colSpan={4}>Score</td>
            <td>{num(w.score, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="i3-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000
        <br />= {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}
