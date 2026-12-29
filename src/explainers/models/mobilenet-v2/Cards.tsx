import { useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, useTheme, type Scale } from '../../ui';
import { CONV, mixSum, relu6, under, withNormal, type Block, type Cut, type Line, type Mix, type Mode, type ModelMeta, type Net, type PhotoMeta } from './data';
import { CARD } from './layout';

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, limit, scale, at, win = 1, onCell, label }: { data: Float32Array; side: number; size: number; limit?: number; scale?: Scale; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} scale={scale} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
function Shown({ name, note, children }: { name: string; note?: string; children: ReactNode }) {
  return (
    <div className="mb-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
const whole = (v: number) => v.toLocaleString('en');
const big = (v: number) => (v >= 1000 ? whole(Math.round(v)) : num(v));
const million = (v: number) => (v >= 1e8 ? whole(Math.round(v / 1e6)) : (v / 1e6).toFixed(1));
const plus = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
const signed = (v: number, d = 3) => (v < 0 ? `(${num(v, d)})` : num(v, d));

/** Batch norm as a line, then ReLU6 or nothing. The sum gets enough digits for the reader to redo it. */
function After({ sum, line, activation }: { sum: number; line: Line; activation: boolean }) {
  const [slope, shift] = line;
  const z = sum * slope + shift;
  const digits = Math.min(5, Math.max(3, 2 + Math.ceil(Math.log10(Math.abs(slope) + 1e-9))));
  return (
    <>
      batch norm: {num(sum, digits)} × {num(slope, 3)} {plus(shift)} = {activation ? num(z) : <b>{num(z)}</b>}
      {activation && (
        <>
          <br />
          ReLU6: min(6, max(0, {num(z)})) = <b>{num(relu6(z))}</b>
        </>
      )}
    </>
  );
}

/** Nine values, each over its weight. */
function Nine({ values, weights, limit, wTop, size = 50 }: { values: number[]; weights: ArrayLike<number>; limit: number; wTop: number; size?: number }) {
  const { dark } = useTheme();
  return (
    <div className="mb-nine" role="img" aria-label="Nine values, each times its weight" style={{ gridTemplateColumns: `repeat(3, ${size}px)` }}>
      {values.map((v, i) => {
        const a = colorOf(v / limit, 'signed', dark);
        const b = colorOf(weights[i] / wTop, 'weight', dark);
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

const sweepPlace = (at: number, n: number, step: number) => ({ row: Math.floor(at / n) * step, col: (at % n) * step });

/** The first layer: a normal filter, which reads all three colours at once. */
export function ConvCard({ x, y, net, row, filter, onClose }: { x: number; y: number; net: Net; row: number; filter: number; onClose: () => void }) {
  const n = 14;
  const sweep = useSweep(n * n, 260, row);
  const at = sweepPlace(sweep.at, n, 8);
  const w = net.convWeight[row];
  const nine = net.planes.map((p) => under(p, 224, CONV.stride, at.row, at.col));
  const parts = nine.map((v, c) => v.reduce((t, a, i) => t + a * w[c * 9 + i], 0));
  const choose = (c: Cell, side: number) => sweep.set(Math.min(n - 1, Math.floor((c.row / side) * n)) * n + Math.min(n - 1, Math.floor((c.col / side) * n)));
  const top = maxAbs(w);
  return (
    <Card x={x} y={y} w={CARD} title={`First layer, filter ${filter}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="This is a normal filter: for one number it reads all maps that come in, here the three colours. In each cell the top number is the value and the bottom number is the weight. Remember this when you see the filters in the blocks.">
      <div className="mb-colors">
        {['Red', 'Green', 'Blue'].map((name, c) => (
          <div key={name}>
            <Pic data={net.planes[c]} side={224} size={72} limit={2.7} at={{ row: at.row * 2 - 1, col: at.col * 2 - 1 }} win={3} onCell={(v) => choose(v, 224)} label={`${name} part of the photo`} />
            <Nine values={nine[c]} weights={w.subarray(c * 9, c * 9 + 9)} limit={2.7} wTop={top} />
            <span className="mb-eq">
              {name.toLowerCase()}
              <br />
              {num(parts[c], 3)}
            </span>
          </div>
        ))}
        <Shown name="Result" note="(112, 112)">
          <Pic data={net.conv[row]} side={112} size={176} at={at} onCell={(v) => choose(v, 112)} label="Result of the filter" />
        </Shown>
      </div>
      <p className="mb-eq">
        {num(parts[0], 3)} {plus(parts[1])} {plus(parts[2])} = <b>{num(net.conv[row][at.row * 112 + at.col], 3)}</b>
      </p>
    </Card>
  );
}

/** Batch norm, then the two cuts of ReLU6. */
export function ReluCard({ x, y, net, row, onClose }: { x: number; y: number; net: Net; row: number; onClose: () => void }) {
  const { dark } = useTheme();
  const n = 14;
  const sweep = useSweep(n * n, 260, row);
  const at = sweepPlace(sweep.at, n, 8);
  const k = at.row * 112 + at.col;
  const v = net.conv[row][k];
  const [slope, shift] = net.convLine[row];
  const z = v * slope + shift;
  const map = net.relu[row];
  const share = useMemo(() => [map.filter((a) => a === 0).length / map.length, map.filter((a) => a >= 6 - 1e-6).length / map.length], [map]);
  const px = (a: number) => 14 + ((Math.max(-6, Math.min(12, a)) + 6) / 18) * 172;
  const py = (a: number) => 104 - (a / 6) * 78;
  const choose = (c: Cell) => sweep.set(Math.floor(c.row / 8) * n + Math.floor(c.col / 8));
  return (
    <Card x={x} y={y} w={CARD} title="Batch norm, then ReLU6" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Batch norm multiplies and shifts each map to bring it to a steady range. ReLU6 then cuts twice: below 0 becomes 0, above 6 becomes 6. In this map ${pct(share[0])} of the cells are 0 and ${share[1] === 0 ? 'none' : pct(share[1])} are 6.`}>
      <div className="mb-row">
        <Shown name="Before">
          <Pic data={net.conv[row]} side={112} size={160} at={at} onCell={choose} label="Before" />
        </Shown>
        <svg width={200} height={128} viewBox="0 0 200 128" role="img" aria-label="ReLU6: flat at 0, a straight line from 0 to 6, then flat at 6">
          <path d={`M14 ${py(0)}H186M${px(0)} 14V${py(0)}`} stroke="var(--line)" fill="none" />
          <path d={`M14 ${py(0)}H${px(0)}L${px(6)} ${py(6)}H186`} stroke="var(--ink)" strokeWidth={2.5} fill="none" />
          <path d={`M${px(z)} ${py(0)}V${py(relu6(z))}`} stroke="var(--ink)" strokeDasharray="3 3" fill="none" />
          <circle cx={px(z)} cy={py(relu6(z))} r={6} fill={css(colorOf(relu6(z) / 6, 'signed', dark))} stroke="var(--ink)" strokeWidth={2} />
          <g fontSize={12} fill="var(--soft)" textAnchor="middle">
            <text x={px(0)} y={122}>0</text>
            <text x={px(6)} y={122}>6</text>
            <text x={px(9.4)} y={py(6) - 9}>cut at 6</text>
            <text x={px(-3.2)} y={py(0) - 9}>cut at 0</text>
          </g>
        </svg>
        <Shown name="After">
          <Pic data={map} side={112} size={160} limit={6} at={at} onCell={choose} label="After" />
        </Shown>
      </div>
      <p className="mb-eq">
        <After sum={v} line={[slope, shift]} activation />
      </p>
    </Card>
  );
}

/** A 1×1 sum over all maps: a bar for each product and the running total as a line. */
function useMix({ mix, activation, map, side, limit, resultName, unit }: { mix: Mix; activation: boolean; map: Float32Array; side: number; limit: number; resultName: string; unit: string }) {
  const { dark } = useTheme();
  const n = mix.inputs.length;
  const steps = Math.min(n, 48);
  const sweep = useSweep(steps, 260, mix);
  const now = steps === 1 ? 0 : Math.round((sweep.at * (n - 1)) / (steps - 1));
  const { terms, totals } = useMemo(() => {
    let t = 0;
    const terms = Array.from(mix.inputs, (v, i) => v * mix.weights[i]);
    return { terms, totals: terms.map((v) => (t += v)) };
  }, [mix]);
  const [w, h] = [376, 146];
  const hi = Math.max(0, ...totals, ...terms);
  const lo = Math.min(0, ...totals, ...terms);
  const px = (i: number) => ((i + 0.5) / n) * w;
  const py = (v: number) => 8 + ((hi - v) / (hi - lo || 1)) * (h - 16);
  const bars = (up: boolean) => terms.map((v, i) => (v > 0 === up && v !== 0 ? `M${px(i).toFixed(1)} ${py(0).toFixed(1)}V${py(v).toFixed(1)}` : '')).join('');
  const run = (to: number) => totals.slice(0, to + 1).map((v, i) => `${i ? 'L' : 'M'}${px(i).toFixed(1)} ${py(v).toFixed(1)}`).join('');
  const thick = Math.max(0.8, (w / n) * 0.7);
  const move = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    sweep.set(Math.min(steps - 1, Math.max(0, Math.round(((ev.clientX - b.left) / b.width) * (steps - 1)))));
  };
  return {
    sweep,
    body: (
      <>
        <div className="mb-row">
          <svg className="mb-mix" width={w} height={h} viewBox={`0 0 ${w} ${h}`} onPointerMove={move} onPointerDown={move} role="img" aria-label={`${n} products and their running total, which ends at ${num(totals[n - 1], 3)}`}>
            <path d={`M0 ${py(0)}H${w}`} stroke="var(--control)" />
            <path d={bars(true)} stroke={css(colorOf(0.85, 'signed', dark))} strokeWidth={thick} />
            <path d={bars(false)} stroke={css(colorOf(-0.85, 'signed', dark))} strokeWidth={thick} />
            <path d={run(n - 1)} stroke="var(--control)" fill="none" opacity={0.6} />
            <path d={run(now)} stroke="var(--ink)" strokeWidth={2} fill="none" />
            <path d={`M${px(now)} 0V${h}`} stroke="var(--ink)" strokeWidth={0.75} strokeDasharray="3 3" />
            <circle cx={px(now)} cy={py(totals[now])} r={4.5} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
          </svg>
          <Shown name={resultName} note={`(${side}, ${side})`}>
            <Pic data={map} side={side} size={128} limit={limit} at={{ row: mix.row, col: mix.col }} label={`${resultName}, with the explained cell`} />
          </Shown>
        </div>
        <p className="mb-eq">
          {unit} {now}: {num(mix.inputs[now], 3)} × {signed(mix.weights[now])} = {num(terms[now], 3)}, so far {num(totals[now], 3)}
          <br />
          all {whole(n)} products: {num(totals[n - 1], 3)}
          <br />
          <After sum={mixSum(mix)} line={mix.line} activation={activation} />
        </p>
      </>
    ),
  };
}

export type Tab = 'widen' | 'filter' | 'narrow' | 'add' | 'cost' | 'break';
type NetBlock = Net['blocks'][number];
interface BlockProps {
  x: number;
  y: number;
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  block: number;
  tab: Tab;
  /** Row in the wide layers, 0 to 9, and in the thin ones, 0 to 4. */
  row: number;
  wideChannel: number;
  thinChannel: number;
  limits: { wide: number; thin: number };
  cut: Cut;
  onTab: (t: Tab) => void;
  onCut: (c: Cut) => void;
  onClose: () => void;
}
export const tabsOf = (b: Block): Tab[] => [...(b.widens ? ['widen' as const] : []), 'filter', 'narrow', ...(b.shortcut ? ['add' as const] : []), 'cost', 'break'];
const TAB_NAMES: Record<Tab, string> = { widen: 'Widen', filter: 'Filter', narrow: 'Narrow', add: 'Shortcut', cost: 'What it costs', break: 'Break it' };

export function BlockCard(p: BlockProps) {
  const b = p.net.blocks[p.block];
  const View = { widen: Widen, filter: Filter, narrow: Narrow, add: Add, cost: Cost, break: Break }[p.tab];
  return <View {...p} b={b} key={p.tab} />;
}
function Shell({ p, playing, onPlay, title, foot, children }: { p: BlockProps & { b: NetBlock }; playing?: boolean; onPlay?: () => void; title: string; foot: ReactNode; children: ReactNode }) {
  return (
    <Card x={p.x} y={p.y} w={CARD} title={`Block ${p.block + 1}: ${title}`} onClose={p.onClose} playing={playing} onPlay={onPlay} foot={foot}>
      <div className="mb-tabs">
        <Choice label="Step of the block" hideLabel value={p.tab} onChange={p.onTab} options={tabsOf(p.b).map((value) => ({ value, label: TAB_NAMES[value] }))} />
      </div>
      {children}
    </Card>
  );
}
type StepProps = BlockProps & { b: NetBlock };

function Widen(p: StepProps) {
  const { b, row } = p;
  const v = useMix({ mix: b.widen![row], activation: true, map: b.wideMaps[row], side: b.sideIn, limit: p.limits.wide, resultName: `Wide map ${p.wideChannel}`, unit: 'thin map' });
  return (
    <Shell p={p} title={`${b.in} maps become ${b.wide}`} playing={v.sweep.playing} onPlay={v.sweep.toggle} foot={`A 1×1 filter looks at one spot only, but in all ${b.in} thin maps. Each bar is one map's value times its weight, and the line is the running total. There are ${b.wide} such filters, so the layer becomes ${b.wide / b.in} times wider.`}>
      {v.body}
    </Shell>
  );
}

function Narrow(p: StepProps) {
  const { b } = p;
  const row = p.row % 5;
  const mix = b.narrow[row];
  const z = mixSum(mix) * mix.line[0] + mix.line[1];
  const v = useMix({ mix, activation: false, map: b.change[row], side: b.side, limit: p.limits.thin, resultName: `Thin map ${p.thinChannel}`, unit: 'wide map' });
  return (
    <Shell
      p={p}
      title={`${b.wide} maps become ${b.out}`}
      playing={v.sweep.playing}
      onPlay={v.sweep.toggle}
      foot={
        <>
          Again a 1×1 filter, now over all {b.wide} wide maps. This time <strong>no ReLU6 follows</strong>.{' '}
          {z < 0 ? `ReLU6 would turn this ${num(z)} into 0 and the value would be lost.` : z > 6 ? `ReLU6 would cut this ${num(z)} down to 6.` : 'ReLU6 would turn every red cell of this map into 0.'} With only {b.out} maps, there is little room to lose
          anything.
        </>
      }
    >
      {v.body}
    </Shell>
  );
}

/** Which maps one filter reads: lines from all of them, or from one. */
function Reads({ all }: { all: boolean }) {
  const ys = [10, 22, 34, 46, 58];
  return (
    <svg width={92} height={68} viewBox="0 0 92 68" aria-hidden="true">
      {ys.map((y, i) => (all || i === 2) && <path key={y} d={`M20 ${y}L72 34`} stroke="var(--ink)" strokeWidth={all ? 1 : 2} />)}
      {ys.map((y, i) => (
        <rect key={y} x={8} y={y - 4.5} width={12} height={9} fill={all || i === 2 ? 'var(--ink)' : 'var(--sunk)'} stroke="var(--control)" />
      ))}
      <rect x={72} y={28} width={12} height={12} fill="var(--mark)" stroke="var(--ink)" />
    </svg>
  );
}

function Filter(p: StepProps) {
  const { b, row } = p;
  const n = Math.min(14, b.side);
  const step = b.side / n;
  const sweep = useSweep(n * n, 260, `${p.block}-${row}`);
  const at = sweepPlace(sweep.at, n, step);
  const map = b.wideMaps[row];
  const w = b.depth.weight[row];
  const nine = under(map, b.sideIn, b.stride, at.row, at.col);
  const choose = (c: Cell, side: number) => sweep.set(Math.min(n - 1, Math.floor((c.row / side) * n)) * n + Math.min(n - 1, Math.floor((c.col / side) * n)));
  return (
    <Shell
      p={p}
      title="one filter per map"
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={`This is a depthwise filter: map ${p.wideChannel} in, map ${p.wideChannel} out, and no other map is read.${b.stride === 2 ? ' The window moves 2 cells at a time, so the maps become half as wide and high.' : ''}${b.widens ? '' : ' This first block does not widen: it filters the maps of the first layer directly.'}`}
    >
      <div className="mb-row">
        <Shown name={`Map ${p.wideChannel} in`} note={`(${b.sideIn}, ${b.sideIn})`}>
          <Pic data={map} side={b.sideIn} size={140} limit={p.limits.wide} at={{ row: at.row * b.stride - 1, col: at.col * b.stride - 1 }} win={3} onCell={(c) => choose(c, b.sideIn)} label="The one map that is read" />
        </Shown>
        <Nine values={nine} weights={w} limit={p.limits.wide} wTop={maxAbs(w)} size={54} />
        <Shown name={`Map ${p.wideChannel} out`} note={`(${b.side}, ${b.side})`}>
          <Pic data={b.filtered[row]} side={b.side} size={140} limit={p.limits.wide} at={at} onCell={(c) => choose(c, b.side)} label="The one map that is made" />
        </Shown>
      </div>
      <p className="mb-eq">
        <After sum={b.depth.raw[row][at.row * b.side + at.col]} line={b.depth.line[row]} activation />
      </p>
      <div className="mb-reads">
        <div>
          <Reads all={false} />
          <p>
            <b>Depthwise filter</b>
            <br />
            reads 1 map
            <br />9 weights
          </p>
        </div>
        <div>
          <Reads all />
          <p>
            <b>Normal filter</b>
            <br />
            reads all {b.wide} maps
            <br />
            {whole(b.wide * 9)} weights
          </p>
        </div>
      </div>
    </Shell>
  );
}

function Add(p: StepProps) {
  const { b } = p;
  const row = p.row % 5;
  const n = Math.min(14, b.side);
  const step = b.side / n;
  const sweep = useSweep(n * n, 260, `${p.block}-${row}`);
  const at = sweepPlace(sweep.at, n, step);
  const k = at.row * b.side + at.col;
  const [from, change, out] = [b.input[row], b.change[row], b.outMaps[row]];
  const pic = (name: string, note: string, data: Float32Array) => (
    <Shown name={name} note={note}>
      <Pic data={data} side={b.side} size={146} limit={p.limits.thin} at={at} onCell={(c) => sweep.set(Math.floor(c.row / step) * n + Math.floor(c.col / step))} label={name} />
    </Shown>
  );
  return (
    <Shell p={p} title="the shortcut" playing={sweep.playing} onPlay={sweep.toggle} foot={`The shortcut joins the two thin ends and jumps over the wide middle. It only fits where nothing changes shape: ${b.in} maps of ${b.side} × ${b.side} come in, and the same leave. Nothing follows the sum, not even ReLU6.`}>
      <div className="mb-row">
        {pic('Thin input', `map ${p.thinChannel}, untouched`, from)}
        <span className="mb-op">+</span>
        {pic('Change', 'widen, filter, narrow', change)}
        <span className="mb-op">=</span>
        {pic('Thin output', 'into the next block', out)}
      </div>
      <p className="mb-eq">
        {num(from[k])} {plus(change[k], 2)} = <b>{num(out[k])}</b>
      </p>
    </Shell>
  );
}

function Cost(p: StepProps) {
  const { b, model } = p;
  const { block, plain } = b.cost;
  const rows = [
    { name: 'This block', note: b.widens ? 'widen, depthwise filter, narrow' : 'depthwise filter, narrow', weights: block.weights, mults: block.mults, real: true },
    { name: 'With a normal filter', note: `each 3×3 filter reads all ${b.wide} maps`, weights: withNormal(b, 'weights'), mults: withNormal(b, 'mults') },
    { name: 'No wide middle', note: `one normal 3×3 from ${b.in} to ${b.out} maps`, weights: plain.weights, mults: plain.mults },
  ];
  const top = Math.max(...rows.map((r) => r.mults));
  const { real, normal } = model.meta.whole;
  const less = rows[1].mults / block.mults;
  return (
    <Shell
      p={p}
      title="what it costs"
      foot={`PyTorch ran these layers and every weight and multiplication was counted. Batch norm is left out. ${plain.weights < block.weights ? `The last row is honest too: a single small filter needs even less, but it only filters ${b.in} maps. The block filters ${b.wide}.` : `The last row is one normal filter without a wide middle. Here even that needs more.`}`}
    >
      <table className="mb-cost">
        <thead>
          <tr>
            <th scope="col">To do the job</th>
            <th scope="col">Weights</th>
            <th scope="col">Multiplications</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name} data-real={r.real}>
              <th scope="row">
                {r.name}
                <small>{r.note}</small>
              </th>
              <td>{whole(r.weights)}</td>
              <td>
                {million(r.mults)} million
                <i style={{ transform: `scaleX(${r.mults / top})` }} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mb-verdict">
        Filtering each map alone makes this block <b>{less.toFixed(less < 10 ? 1 : 0)} times</b> cheaper to run. Over the whole network it is {million(real.mults)} instead of {million(normal.mults)} million multiplications, and {(real.weights / 1e6).toFixed(1)} instead of{' '}
        {(normal.weights / 1e6).toFixed(1)} million weights.
      </p>
    </Shell>
  );
}

export const CUT_NAMES: Record<Mode, string> = { shortcut: 'without its shortcut', change: 'without its change', relu: 'with a ReLU6 after its narrow layer' };
function Break(p: StepProps) {
  const { b, block, cut, photo, model } = p;
  const { off, classes, probs } = photo.meta;
  const { names, blocks, groups } = model.meta;
  const best = names[classes[0]];
  const run = cut && off[cut.mode][cut.block];
  const mode: Mode = cut?.mode ?? (b.shortcut ? 'shortcut' : 'relu');
  const runs = off[mode];
  const real = runs.filter((r) => r !== null);
  const kept = real.filter((r) => r.best[0] === classes[0]).length;
  const pitch = 28;
  const x = (i: number) => i * pitch + groups.findIndex((g) => g.includes(i)) * 8;
  const top = Math.max(probs[0], ...real.map((r) => r.probs[0]));
  // The scale ends at a round share, so a photo the network is unsure about can still be read.
  const end = [0.1, 0.25, 0.5, 1].find((v) => v >= top) ?? 1;
  const bar = { shortcut: 'the shortcut taken out', change: 'the change taken out', relu: 'a ReLU6 added after the narrow layer' }[mode];
  return (
    <Shell
      p={p}
      title="break it"
      foot={
        mode === 'relu'
          ? `ReLU6 is added to one trained block at a time; the network was not trained again. In a block with a shortcut it only cuts the change. In a block without one it cuts everything that goes on. For this photo the answer stays the same in ${real.filter((r, i) => blocks[i].shortcut && r.best[0] === classes[0]).length} of 10 runs with a shortcut and ${real.filter((r, i) => !blocks[i].shortcut && r.best[0] === classes[0]).length} of 7 without.`
          : `Each bar is one real run of the trained network with ${bar} in that one block. For this photo the answer stays the same in ${kept} of ${real.length} runs. Blocks marked with a dash have no shortcut. The maps on the board still show the untouched network.`
      }
    >
      <div className="mb-off">
        <Choice
          label="Break one part"
          hideLabel
          value={cut?.mode ?? 'none'}
          onChange={(v) => p.onCut(v === 'none' ? null : { block, mode: v as Mode })}
          options={[
            { value: 'none', label: 'Nothing' },
            ...(b.shortcut
              ? [
                  { value: 'shortcut', label: 'No shortcut' },
                  { value: 'change', label: 'No change' },
                ]
              : []),
            { value: 'relu', label: 'ReLU6 after narrowing' },
          ]}
        />
      </div>
      <p className="mb-verdict" role="status">
        {!run ? (
          <>
            The untouched network says <b>{best}</b>, {pct(probs[0])}.
          </>
        ) : run.best[0] === classes[0] ? (
          <>
            Block {block + 1} runs {CUT_NAMES[cut.mode]}, and the answer is still <b>{best}</b>: {pct(probs[0])} became {pct(run.best[1])}.
          </>
        ) : (
          <>
            Block {block + 1} runs {CUT_NAMES[cut.mode]}, and now the answer is <b>{names[run.best[0]]}</b>, {pct(run.best[1])}. The share for {best} went from {pct(probs[0])} to {pct(run.probs[0])}.
          </>
        )}
      </p>
      <svg width={548} height={150} viewBox="0 0 548 150" role="img" aria-label={`Share of ${best} for each block with ${bar}. The answer stays the same in ${kept} of ${real.length} runs.`}>
        <text x={0} y={11} fontSize={12} fill="var(--soft)">
          Share left for {best}. The dashed line is the untouched network.
        </text>
        {runs.map((r, i) => (
          <g key={i} transform={`translate(${x(i)} 20)`}>
            {r ? (
              <>
                <rect width={22} height={86} fill="var(--sunk)" />
                <rect width={22} y={86 - (r.probs[0] / end) * 86} height={(r.probs[0] / end) * 86} fill="var(--share)" />
                {r.best[0] !== classes[0] && <path d="M7 92l8 8m0 -8l-8 8" stroke="var(--ink)" strokeWidth={1.8} />}
              </>
            ) : (
              <path d="M7 84H15" stroke="var(--control)" strokeWidth={2} />
            )}
            {i === block && <rect x={-3} y={-3} width={28} height={125} fill="none" stroke="var(--ink)" strokeWidth={2} />}
            <text x={11} y={116} fontSize={12} textAnchor="middle" fill="var(--soft)">
              {i + 1}
            </text>
          </g>
        ))}
        <path d={`M0 ${106 - (probs[0] / end) * 86}H${x(16) + 22}`} stroke="var(--ink)" strokeDasharray="4 4" />
      </svg>
      <p className="mb-small">Full height is {end * 100}%. A cross means another answer won.</p>
    </Shell>
  );
}

/** The last 1×1 layer: 320 maps become 1,280. */
export function LastCard({ x, y, net, row, channel, limit, onClose }: { x: number; y: number; net: Net; row: number; channel: number; limit: number; onClose: () => void }) {
  const v = useMix({ mix: net.last.mix[row], activation: true, map: net.last.maps[row], side: 7, limit, resultName: `Map ${channel}`, unit: 'thin map' });
  return (
    <Card x={x} y={y} w={CARD} title="The last layer: 320 maps become 1,280" onClose={onClose} playing={v.sweep.playing} onPlay={v.sweep.toggle} foot={`One more 1×1 layer widens the maps a last time, so the answer can use many different signs. Each map is then averaged to one number. The average of this one is ${num(net.last.average[row], 3)}.`}>
      {v.body}
    </Card>
  );
}

/** Average each map, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, index, cut, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; cut: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const [now, setNow] = useState<number | null>(null);
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const shown = w.average.reduce((t, v, i) => t + v * w.weight[i], 0);
  return (
    <Card x={x} y={y} w={470} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Each of the last 1,280 maps is averaged to one number, and every class has its own weight for it.${cut ? ' This is the sum of the untouched network. The bars on the right are for the broken one.' : ''}`}>
      <table className="mb-why" onPointerLeave={() => setNow(null)}>
        <thead>
          <tr>
            <th scope="col">Map</th>
            <th scope="col">Average</th>
            <th scope="col">Weight</th>
            <th scope="col">Adds</th>
          </tr>
        </thead>
        <tbody>
          {w.channels.map((c, i) => (
            <tr key={c} data-now={now === i || undefined} onPointerEnter={() => setNow(i)}>
              <td>
                <span className="mb-mini">
                  <Pixels data={maps.subarray(i * 49, i * 49 + 49)} rows={7} cols={7} />
                </span>{' '}
                {c}
              </td>
              <td>{num(w.average[i], 3)}</td>
              <td>× {num(w.weight[i], 3)}</td>
              <td>{num(w.average[i] * w.weight[i], 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={3}>These ten, the largest</td>
            <td>{num(shown, 3)}</td>
          </tr>
          <tr>
            <td colSpan={3}>The other 1,270 maps</td>
            <td>{num(w.rest, 3)}</td>
          </tr>
          <tr>
            <td colSpan={3}>Bias</td>
            <td>{num(w.bias, 3)}</td>
          </tr>
          <tr data-sum="">
            <td colSpan={3}>Score</td>
            <td>{num(w.score, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="mb-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000
        <br />= {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}
