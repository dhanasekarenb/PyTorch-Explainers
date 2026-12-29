import { useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, num, pct, useTheme, type Scale } from '../../ui';
import {
  coarse,
  coarseScale,
  finish,
  mixSum,
  nearest,
  reach,
  runOf,
  sizeOf,
  toDecimal,
  under,
  type Bits,
  type Block,
  type Layer,
  type Mix,
  type ModelMeta,
  type Net,
  type NetBlock,
  type Part,
  type Per,
  type PhotoMeta,
  type Run,
  type Steps,
} from './data';
import { CARD } from './layout';

/** The decimals a map of whole numbers stands for. */
const cache = new WeakMap<Float32Array, Float32Array>();
export function decimals(map: Float32Array, s: Steps): Float32Array {
  let d = cache.get(map);
  if (!d) cache.set(map, (d = map.map((q) => toDecimal(q, s))));
  return d;
}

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
    <div className="qt-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
const whole = (v: number) => (v < 0 ? '−' : '') + Math.abs(v).toLocaleString('en');
const plusWhole = (v: number) => `${v < 0 ? '−' : '+'} ${whole(Math.abs(v))}`;
const signedWhole = (v: number) => (v < 0 ? `(${whole(v)})` : whole(v));
const big = (v: number) => (v >= 1000 ? whole(Math.round(v)) : num(v));
/** Enough digits to redo a sum with a small factor. */
const fine = (v: number) => v.toPrecision(5);
const mb = (bytes: number, digits = 1) => `${(bytes / 2 ** 20).toFixed(digits)} MB`;

/** Walks over a map in steps, line by line. It starts in the middle, where there is something to see. */
function useWalk(side: number, restartOn: unknown) {
  const n = Math.min(14, side);
  const step = side / n;
  const middle = (n >> 1) * n + (n >> 1);
  const sweep = useSweep(n * n, 420, restartOn);
  const i = (sweep.at + middle) % (n * n);
  return {
    at: { row: Math.floor(i / n) * step, col: (i % n) * step },
    /** Goes to the step nearest to a cell of a map that is `of` cells wide. */
    choose: (c: Cell, of = side) => sweep.set((Math.floor((c.row / of) * n) * n + Math.floor((c.col / of) * n) + n * n - middle) % (n * n)),
    playing: sweep.playing,
    toggle: sweep.toggle,
  };
}

/** From the 32-bit sum back to a whole number from 0 to 255, and what is lost on the way. */
function After({ total, layer }: { total: number; layer: Layer }) {
  const { factor, zero } = layer.end;
  const exact = total * factor;
  const q = finish(total, layer.end);
  const free = nearest(exact) + zero;
  const real = total * layer.from.scale * layer.scale;
  const kept = toDecimal(q, layer.to);
  const wanted = zero === 0 ? Math.max(0, real) : real;
  return (
    <>
      back to 8 bits: {whole(total)} × {fine(factor)} = {num(exact)}
      <br />
      rounded, {plusWhole(zero)} zero point{free === q ? '' : `, cut to ${q < free ? 255 : 0}`} = <b>{q}</b>
      <br />
      <i>
        stands for {num(kept, 3)}; in decimals {zero === 0 && real < 0 ? 'ReLU gives 0' : num(wanted, 3)}, left over {num(wanted - kept, 3)}
      </i>
    </>
  );
}

/** Nine whole numbers, each over its weight. */
function Nine({ values, weights, limit, size = 50 }: { values: number[]; weights: ArrayLike<number>; limit: number; size?: number }) {
  const { dark } = useTheme();
  return (
    <div className="qt-nine" role="img" aria-label="Nine whole numbers, each times its weight" style={{ gridTemplateColumns: `repeat(3, ${size}px)` }}>
      {values.map((v, i) => {
        const a = colorOf(v / limit, 'signed', dark);
        const b = colorOf(weights[i] / 127, 'weight', dark);
        return (
          <span key={i}>
            <i style={{ background: css(a), color: inkOn(a) }}>{whole(v)}</i>
            <i style={{ background: css(b), color: inkOn(b) }}>×{whole(weights[i])}</i>
          </span>
        );
      })}
    </div>
  );
}

/** One decimal between the steps, the nearest whole number, and the way back. */
export function RoundCard({ x, y, model, net, color, onClose }: { x: number; y: number; model: Pack<ModelMeta>; net: Net; color: number; onClose: () => void }) {
  const s = model.meta.grids.input;
  const walk = useWalk(224, color);
  const k = walk.at.row * 224 + walk.at.col;
  const v = net.real[color][k];
  const q = net.input[color][k];
  const back = toDecimal(q, s);
  const exact = v / s.scale + s.zero;
  const name = ['red', 'green', 'blue'][color];
  const px = (w: number) => 100 + (w - q) * 40;
  const near = [-2, -1, 0, 1, 2].map((d) => q + d).filter((w) => w >= 0 && w <= 255);
  return (
    <Card
      x={x}
      y={y}
      w={CARD}
      title={`From decimals to whole numbers, ${name}`}
      onClose={onClose}
      playing={walk.playing}
      onPlay={walk.toggle}
      foot={`One byte holds a whole number from 0 to 255. Two settings say what it means: the scale is the size of one step, and the zero point is the whole number that stands for 0. This layer covers ${num(toDecimal(0, s))} to ${num(toDecimal(255, s))}. Anything outside would be cut to 0 or 255. The error is never more than half a step, ${num(s.scale / 2, 4)}, unless something is cut.`}
    >
      <div className="qt-row">
        <Shown name="Decimals" note="what a normal network gets">
          <Pic data={net.real[color]} side={224} size={150} limit={2.7} at={walk.at} win={8} onCell={(c) => walk.choose(c)} label={`The ${name} part of the photo as decimals`} />
        </Shown>
        <svg className="qt-line" width={204} height={150} viewBox="-2 0 204 150" role="img" aria-label={`${num(v, 4)} lies nearest to the whole number ${q}`}>
          <text x={100} y={14} textAnchor="middle" data-on="">
            {num(v, 4)}
          </text>
          <path d={`M100 20C100 34 ${px(exact)} 30 ${px(exact)} 46`} stroke="var(--control)" fill="none" />
          <path d="M0 72H200" stroke="var(--ink)" strokeWidth={1.5} />
          {near.map((w) => (
            <g key={w}>
              <path d={`M${px(w)} 65V79`} stroke="var(--ink)" strokeWidth={w === q ? 3 : 1.5} />
              <text x={px(w)} y={96} textAnchor="middle" data-on={w === q || undefined}>
                {w}
              </text>
            </g>
          ))}
          <path d={`M${px(exact)} 50V72`} stroke="var(--ink)" strokeDasharray="3 3" />
          <circle cx={px(exact)} cy={52} r={6} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
          <path d={`M100 102V116`} stroke="var(--control)" />
          <text x={100} y={132} textAnchor="middle" data-on="">
            {num(back, 4)}
          </text>
          <text x={100} y={147} textAnchor="middle">
            after the way back
          </text>
        </svg>
        <Shown name="Whole numbers" note="0 is black, 255 is white">
          <Pic data={net.input[color]} side={224} size={150} limit={255} scale="gray" at={walk.at} win={8} onCell={(c) => walk.choose(c)} label={`The ${name} part of the photo as whole numbers`} />
        </Shown>
      </div>
      <p className="qt-eq">
        {num(v, 4)} ÷ {num(s.scale, 5)} + {s.zero} = {num(exact)}, rounded <b>{q}</b>
        <br />
        and back: ({q} − {s.zero}) × {num(s.scale, 5)} = {num(back, 4)}, left over {num(v - back, 4)}
      </p>
    </Card>
  );
}

/** The first layer: a normal filter over all three colours, in whole numbers. */
export function FirstCard({ x, y, net, row, filter, limit, onClose }: { x: number; y: number; net: Net; row: number; filter: number; limit: number; onClose: () => void }) {
  const walk = useWalk(112, row);
  const { at } = walk;
  const l = net.first;
  const w = l.weight[row];
  const nine = net.input.map((p) => under(p, 224, 2, at.row, at.col, l.from.zero).map((q) => q - l.from.zero));
  const parts = nine.map((v, c) => v.reduce((t, a, i) => t + a * w[c * 9 + i], 0));
  return (
    <Card x={x} y={y} w={CARD} title={`First layer, filter ${filter}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot={`In each cell the top number is the stored value minus its zero point, ${l.from.zero}. The bottom number is the weight, a whole number from −128 to 127. No decimal takes part until the sum is done. ReLU needs no step of its own: with zero point 0, everything below 0 is cut anyway.`}>
      <div className="qt-colors">
        {['Red', 'Green', 'Blue'].map((name, c) => (
          <div key={name}>
            <Pic data={net.input[c]} side={224} size={72} limit={255} scale="gray" at={{ row: at.row * 2 - 1, col: at.col * 2 - 1 }} win={3} onCell={(v) => walk.choose(v, 224)} label={`${name} part of the photo`} />
            <Nine values={nine[c]} weights={w.subarray(c * 9, c * 9 + 9)} limit={141} />
            <span className="qt-eq">
              {name.toLowerCase()}
              <br />
              {whole(parts[c])}
            </span>
          </div>
        ))}
        <Shown name="Result" note="(112, 112)">
          <Pic data={decimals(net.conv[row], l.to)} side={112} size={176} limit={limit} at={at} onCell={(v) => walk.choose(v)} label="Result of the filter" />
        </Shown>
      </div>
      <p className="qt-eq">
        {whole(parts[0])} {plusWhole(parts[1])} {plusWhole(parts[2])} {plusWhole(l.bias[row])} bias = {whole(net.sums[row][at.row * 112 + at.col])}, kept in 32 bits
        <br />
        <After total={net.sums[row][at.row * 112 + at.col]} layer={l} />
      </p>
    </Card>
  );
}

/** A 1×1 sum over all maps: a bar for each whole-number product and the running total as a line. */
function useMix({ mix, layer, map, side, limit, resultName, unit }: { mix: Mix; layer: Layer; map: Float32Array; side: number; limit: number; resultName: string; unit: string }) {
  const { dark } = useTheme();
  const n = mix.inputs.length;
  const steps = Math.min(n, 48);
  const sweep = useSweep(steps, 320, mix);
  const now = steps === 1 ? 0 : Math.round((sweep.at * (n - 1)) / (steps - 1));
  const { terms, totals } = useMemo(() => {
    let t = 0;
    const terms = Array.from(mix.inputs, (v, i) => (v - mix.zeroIn) * mix.weights[i]);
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
  const value = mix.zeroIn === 0 ? whole(mix.inputs[now]) : `(${mix.inputs[now]} − ${mix.zeroIn})`;
  return {
    sweep,
    body: (
      <>
        <div className="qt-row">
          <svg className="qt-mix" width={w} height={h} viewBox={`0 0 ${w} ${h}`} onPointerMove={move} onPointerDown={move} role="img" aria-label={`${n} products and their running total, which ends at ${whole(totals[n - 1])}`}>
            <path d={`M0 ${py(0)}H${w}`} stroke="var(--control)" />
            <path d={bars(true)} stroke={css(colorOf(0.85, 'signed', dark))} strokeWidth={thick} />
            <path d={bars(false)} stroke={css(colorOf(-0.85, 'signed', dark))} strokeWidth={thick} />
            <path d={run(n - 1)} stroke="var(--control)" fill="none" opacity={0.6} />
            <path d={run(now)} stroke="var(--ink)" strokeWidth={2} fill="none" />
            <path d={`M${px(now)} 0V${h}`} stroke="var(--ink)" strokeWidth={0.75} strokeDasharray="3 3" />
            <circle cx={px(now)} cy={py(totals[now])} r={4.5} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
          </svg>
          <Shown name={resultName} note={`(${side}, ${side})`}>
            <Pic data={decimals(map, layer.to)} side={side} size={128} limit={limit} at={{ row: mix.row, col: mix.col }} label={`${resultName}, with the explained cell`} />
          </Shown>
        </div>
        <p className="qt-eq">
          {unit} {now}: {value} × {signedWhole(mix.weights[now])} = {whole(terms[now])}, so far {whole(totals[now])}
          <br />
          all {whole(n)} products: {whole(totals[n - 1])} {plusWhole(mix.bias)} bias = {whole(mixSum(mix))}
          <br />
          <After total={mixSum(mix)} layer={layer} />
        </p>
      </>
    ),
  };
}

export type Tab = Part | 'add' | 'weights';
interface BlockProps {
  x: number;
  y: number;
  model: Pack<ModelMeta>;
  net: Net;
  block: number;
  tab: Tab;
  /** Row in the wide layers, 0 to 9, and in the thin ones, 0 to 4. */
  row: number;
  wideChannel: number;
  thinChannel: number;
  limits: { wide: number; thin: number };
  bits: Bits;
  per: Per;
  onTab: (t: Tab) => void;
  onBits: (b: Bits) => void;
  onPer: (p: Per) => void;
  onClose: () => void;
}
type StepProps = BlockProps & { b: NetBlock };
export const tabsOf = (b: Block): Tab[] => [...(b.widens ? ['widen' as const] : []), 'filter', 'narrow', ...(b.shortcut ? ['add' as const] : []), 'weights'];
const TAB_NAMES: Record<Tab, string> = { widen: 'Widen', filter: 'Filter', narrow: 'Narrow', add: 'Shortcut', weights: 'Weights' };
export function BlockCard(p: BlockProps) {
  const View = { widen: Widen, filter: Filter, narrow: Narrow, add: Add, weights: Weights }[p.tab];
  return <View {...p} b={p.net.blocks[p.block]} key={p.tab} />;
}
function Shell({ p, playing, onPlay, title, foot, children }: { p: StepProps; playing?: boolean; onPlay?: () => void; title: string; foot: ReactNode; children: ReactNode }) {
  return (
    <Card x={p.x} y={p.y} w={CARD} title={`Block ${p.block + 1}: ${title}`} onClose={p.onClose} playing={playing} onPlay={onPlay} foot={foot}>
      <div className="qt-tabs">
        <Choice label="Step of the block" hideLabel value={p.tab} onChange={p.onTab} options={tabsOf(p.b).map((value) => ({ value, label: TAB_NAMES[value] }))} />
      </div>
      {children}
    </Card>
  );
}

function Widen(p: StepProps) {
  const { b, row } = p;
  const v = useMix({ mix: b.widenMix![row], layer: b.layers.widen!, map: b.wideMaps[row], side: b.sideIn, limit: p.limits.wide, resultName: `Wide map ${p.wideChannel}`, unit: 'thin map' });
  return (
    <Shell p={p} title={`${b.in} maps become ${b.wide}`} playing={v.sweep.playing} onPlay={v.sweep.toggle} foot={`Every product of two 8-bit numbers is a whole number, and so is the sum. The thin maps have zero point ${b.grids.in.zero}, so it is taken away first. The result only holds positive values, so its zero point is ${b.grids.wide.zero} and all 256 steps are free for them.`}>
      {v.body}
    </Shell>
  );
}

function Narrow(p: StepProps) {
  const { b } = p;
  const row = p.row % 5;
  const v = useMix({ mix: b.narrowMix[row], layer: b.layers.narrow, map: b.change[row], side: b.side, limit: p.limits.thin, resultName: `Thin map ${p.thinChannel}`, unit: 'wide map' });
  return (
    <Shell p={p} title={`${b.wide} maps become ${b.out}`} playing={v.sweep.playing} onPlay={v.sweep.toggle} foot={`A sum of ${b.wide} products can grow far beyond 255, so it is collected in 32 bits. No ReLU follows, and the result has negative values. That is why its zero point is ${b.grids.change.zero}: whole numbers below it stand for negative values.`}>
      {v.body}
    </Shell>
  );
}

/** One real whole-number sum with nine products. */
function Filter(p: StepProps) {
  const { b, row } = p;
  const walk = useWalk(b.side, `${p.block}-${row}`);
  const { at } = walk;
  const l = b.layers.filter;
  const nine = under(b.wideMaps[row], b.sideIn, b.stride, at.row, at.col, l.from.zero).map((q) => q - l.from.zero);
  const total = b.sums[row][at.row * b.side + at.col];
  return (
    <Shell
      p={p}
      title="a sum in whole numbers"
      playing={walk.playing}
      onPlay={walk.toggle}
      foot={`8 bits times 8 bits, added in 32 bits, then brought back to 8 bits. The factor ${fine(l.end.factor)} is the scale of the input times the scale of the weights, divided by the scale of the result. “Left over” is what this one step loses against decimals.`}
    >
      <div className="qt-row">
        <Shown name={`Map ${p.wideChannel} in`} note={`one step is ${num(l.from.scale, 4)}`}>
          <Pic data={decimals(b.wideMaps[row], l.from)} side={b.sideIn} size={140} limit={p.limits.wide} at={{ row: at.row * b.stride - 1, col: at.col * b.stride - 1 }} win={3} onCell={(c) => walk.choose(c, b.sideIn)} label="The map that is read" />
        </Shown>
        <Nine values={nine} weights={l.weight[row]} limit={255} size={54} />
        <Shown name={`Map ${p.wideChannel} out`} note={`one step is ${num(l.to.scale, 4)}`}>
          <Pic data={decimals(b.filtered[row], l.to)} side={b.side} size={140} limit={p.limits.wide} at={at} onCell={(c) => walk.choose(c)} label="The map that is made" />
        </Shown>
      </div>
      <p className="qt-eq">
        nine products {whole(total - l.bias[row])} {plusWhole(l.bias[row])} bias = {whole(total)}, kept in 32 bits
        <br />
        <After total={total} layer={l} />
      </p>
    </Shell>
  );
}

function Add(p: StepProps) {
  const { b } = p;
  const row = p.row % 5;
  const walk = useWalk(b.side, `${p.block}-${row}`);
  const k = walk.at.row * b.side + walk.at.col;
  const { in: si, change: sc, out: so } = b.grids;
  const [qi, qc, qo] = [b.input[row][k], b.change[row][k], b.outMaps[row][k]];
  const [vi, vc] = [toDecimal(qi, si), toDecimal(qc, sc)];
  const pic = (name: string, data: Float32Array, s: Steps) => (
    <Shown name={name} note={`step ${num(s.scale, 4)}, zero ${s.zero}`}>
      <Pic data={decimals(data, s)} side={b.side} size={146} limit={p.limits.thin} at={walk.at} onCell={(c) => walk.choose(c)} label={name} />
    </Shown>
  );
  return (
    <Shell p={p} title="adding different steps" playing={walk.playing} onPlay={walk.toggle} foot="The two sides have steps of different sizes, so their whole numbers cannot simply be added, just as you cannot add 3 metres and 5 feet to get 8. Both are first brought to one common step, that of the result.">
      <div className="qt-row">
        {pic('Thin input', b.input[row], si)}
        <span className="qt-op">+</span>
        {pic('Change', b.change[row], sc)}
        <span className="qt-op">=</span>
        {pic('Thin output', b.outMaps[row], so)}
      </div>
      <p className="qt-eq">
        input: ({qi} − {si.zero}) × {num(si.scale, 4)} = {num(vi, 3)}
        <br />
        change: ({qc} − {sc.zero}) × {num(sc.scale, 4)} = {num(vc, 3)}
        <br />
        {num(vi + vc, 3)} ÷ {num(so.scale, 4)} + {so.zero} = {num((vi + vc) / so.scale + so.zero)}, stored as <b>{qo}</b>
      </p>
    </Shell>
  );
}

const PER = [
  { value: 'layer' as const, label: 'One scale per layer' },
  { value: 'filter' as const, label: 'One per filter' },
];
/** All weights of one layer, as the few whole numbers that are left. */
function Weights(p: StepProps) {
  const { b, bits, per } = p;
  const { dark } = useTheme();
  const [part, setPart] = useState<Part>('filter');
  const l = b.layers[part] ?? b.layers.filter;
  const row = part === 'narrow' ? p.row % 5 : p.row;
  const top = per === 'layer' ? l.top : l.tops[row];
  const n = bits === 8 ? 128 : reach(bits);
  const counts = useMemo(() => {
    if (bits !== 8 && per === 'filter') return Array.from(l.histOf(bits));
    const c = new Array<number>(2 * n + 1).fill(0);
    l.hist.forEach((v, i) => (c[coarse(i - 128, bits, l.top) + n] += v));
    return c;
  }, [l, bits, per, n]);
  const [w, h] = [548, 104];
  const high = Math.max(...counts);
  const slot = w / counts.length;
  const nine = Array.from(l.weight[row].slice(0, 9));
  const small = nine.map((v) => coarse(v, bits, top));
  const step = coarseScale(l.scale, bits, top);
  const gone = counts[n] / l.count;
  const limit = Math.max(...nine.map(Math.abs)) * l.scale || 1;
  const grid = (name: string, note: string, values: number[], digits: number, max: number) => (
    <div className="qt-shown">
      <div className="qt-grid3" style={{ width: 162 }}>
        {values.map((v, i) => {
          const c = colorOf(v / max, 'weight', dark);
          return (
            <i key={i} style={{ background: css(c), color: inkOn(c) }}>
              {num(v, digits)}
            </i>
          );
        })}
      </div>
      <b>{name}</b>
      <span>{note}</span>
    </div>
  );
  const channel = part === 'narrow' ? p.thinChannel : p.wideChannel;
  return (
    <Shell
      p={p}
      title="weights as steps"
      foot={
        bits === 8
          ? `Each bar counts the weights that share one whole number. With 8 bits there are up to 256 of them. The trained weights lie close together, so few steps near the ends are used. Choose fewer bits to see the steps get coarse.`
          : per === 'layer'
            ? `With ${bits} bits only ${2 * n + 1} different weights are left. The largest weight of the whole layer sets the step, so a filter with small weights keeps few of them. ${pct(gone)} of this layer's weights are now 0.`
            : `With ${bits} bits only ${2 * n + 1} different weights are left. Now each filter sets its own step, so small filters keep more detail. ${pct(gone)} of this layer's weights are now 0.`
      }
    >
      <div className="qt-sub">
        <Choice label="Layer" hideLabel value={l === b.layers[part] ? part : 'filter'} onChange={setPart} options={(['widen', 'filter', 'narrow'] as const).filter((v) => b.layers[v]).map((value) => ({ value, label: TAB_NAMES[value] }))} />
        <Choice label="Bits" value={bits} onChange={p.onBits} options={([8, 6, 4, 3, 2] as const).map((value) => ({ value, label: value }))} />
      </div>
      <svg width={w} height={h + 18} viewBox={`0 0 ${w} ${h + 18}`} role="img" aria-label={`Histogram of ${whole(l.count)} weights over ${counts.length} whole numbers`}>
        <path d={counts.map((c, i) => (c ? `M${((i + 0.5) * slot).toFixed(1)} ${h}V${(h - Math.max(1, (c / high) * (h - 8))).toFixed(1)}` : '')).join('')} stroke={css(colorOf(0.8, 'weight', dark))} strokeWidth={Math.max(1.2, Math.min(46, slot * 0.8))} />
        <path d={`M0 ${h}H${w}`} stroke="var(--control)" />
        <g fontSize={12} fill="var(--soft)" textAnchor="middle">
          {counts.length <= 15 ? (
            counts.map((_, i) => (
              <text key={i} x={(i + 0.5) * slot} y={h + 14}>
                {whole(i - n)}
              </text>
            ))
          ) : (
            <>
              <text x={0} y={h + 14} textAnchor="start">
                {whole(-n)}
              </text>
              <text x={w / 2} y={h + 14}>
                0
              </text>
              <text x={w} y={h + 14} textAnchor="end">
                {bits === 8 ? 127 : n}
              </text>
            </>
          )}
        </g>
      </svg>
      {bits !== 8 && (
        <div className="qt-sub" style={{ margin: '6px 0 0' }}>
          <Choice label="Scale" hideLabel value={per} onChange={p.onPer} options={PER} />
          <span className="qt-small">one step is {num(step, 4)}{per === 'filter' ? ' in the filter below' : ''}</span>
        </div>
      )}
      <div className="qt-grids">
        {bits === 8 ? (
          <>
            {grid('Whole numbers', part === 'filter' ? `filter ${channel}` : `filter ${channel}, first nine`, nine, 0, Math.max(...nine.map(Math.abs)) || 1)}
            <p className="qt-eq" style={{ marginTop: 26 }}>
              × {num(l.scale, 5)}
              <br />=
            </p>
            {grid('The weights they stand for', '', nine.map((v) => v * l.scale), 3, limit)}
          </>
        ) : (
          <>
            {grid('With 8 bits', part === 'filter' ? `filter ${channel}` : `filter ${channel}, first nine`, nine.map((v) => v * l.scale), 3, limit)}
            {grid(`Whole numbers, ${bits} bits`, `from ${whole(-n)} to ${n}`, small, 0, n)}
            {grid('What they stand for', `largest change ${num(Math.max(...nine.map((v, i) => Math.abs(v * l.scale - small[i] * step))), 3)}`, small.map((v) => v * step), 3, limit)}
          </>
        )}
      </div>
    </Shell>
  );
}

/** What fewer bits do to the answer and the size. Every row and column is a real run. */
export function BitsCard({ x, y, model, photo, bits, per, onPick, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; bits: Bits; per: Per; onPick: (b: Bits, p: Per) => void; onClose: () => void }) {
  const { names, counts, files } = model.meta;
  const { classes, probs } = photo.meta;
  const best = classes[0];
  const now = runOf(photo.meta, bits, per);
  const own: Run = { probs, best: [best, probs[0]] };
  const cell = (b: Bits, p: Per) => {
    const r = runOf(photo.meta, b, p) ?? own;
    return (
      <td key={p}>
        <button type="button" aria-pressed={bits === b && (b === 8 || per === p)} data-lost={r.best[0] !== best || undefined} onClick={() => onPick(b, p)}>
          <span>{names[r.best[0]]}</span>
          <span>{pct(r.best[1])}</span>
          <i style={{ transform: `scaleX(${Math.max(0.004, r.best[1])})` }} />
        </button>
      </td>
    );
  };
  return (
    <Card
      x={x}
      y={y}
      w={CARD}
      title="Fewer bits for every weight"
      onClose={onClose}
      foot={
        <>
          PyTorch ran the network again for every cell, with the weights of all {counts.layers} layers rounded further. The maps keep 8 bits, and nothing was trained again. The first row is the published 8-bit network. Sizes are counted from {whole(counts.weights)} weights and{' '}
          {whole(counts.biases)} biases; the real 8-bit file is {mb(files.eight, 2)}, a little more.
        </>
      }
    >
      <table className="qt-bits">
        <thead>
          <tr>
            <th scope="col">Bits</th>
            <th scope="col">Size</th>
            <th scope="col">One scale per layer</th>
            <th scope="col">One scale per filter</th>
          </tr>
        </thead>
        <tbody>
          {([8, 6, 4, 3, 2] as const).map((b) => (
            <tr key={b}>
              <td>
                <b>{b}</b>
              </td>
              <td>{mb(sizeOf(counts, b))}</td>
              {b === 8 ? (
                <>
                  {cell(8, 'layer')}
                  <td className="qt-small">as published</td>
                </>
              ) : (
                (['layer', 'filter'] as const).map((p) => cell(b, p))
              )}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="qt-verdict" role="status">
        {!now ? (
          <>
            With 8 bits the answer is <b>{names[best]}</b>, {pct(probs[0])}. Choose a cell to see what is left of it. A wavy line marks another answer.
          </>
        ) : now.best[0] === best ? (
          <>
            With {bits} bits and one scale per {per}, the answer is still <b>{names[best]}</b>: {pct(probs[0])} became {pct(now.best[1])}.
          </>
        ) : (
          <>
            With {bits} bits and one scale per {per}, the answer is <b>{names[now.best[0]]}</b>, {pct(now.best[1])}. The share for {names[best]} went from {pct(probs[0])} to {pct(now.probs[0])}.
          </>
        )}
      </p>
    </Card>
  );
}

/** Two fair pairs. Each pair has the same weights to start from. */
export function FairCard({ x, y, model, photo, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; onClose: () => void }) {
  const { names, files } = model.meta;
  const { classes, probs, twin, fair } = photo.meta;
  const table = (heads: [string, string], ids: number[], a: number[], b: number[]) => (
    <table>
      <thead>
        <tr>
          <th scope="col">Share</th>
          <th scope="col">{heads[0]}</th>
          <th scope="col">{heads[1]}</th>
        </tr>
      </thead>
      <tbody>
        {ids.slice(0, 4).map((c, i) => (
          <tr key={c}>
            <th scope="row">{names[c]}</th>
            <td>{pct(a[i])}</td>
            <td>{pct(b[i])}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
  const flipped = fair.after.best[0] !== fair.before.best[0];
  return (
    <Card
      x={x}
      y={y}
      w={CARD}
      title="Decimals against 8 bits, two fair pairs"
      onClose={onClose}
      foot={
        <>
          Compare inside a box, not across. The two networks have the same design but were trained in different ways, and the right one is used to giving low shares. The <a href="#/mobilenet-v2">MobileNet V2</a> page uses the decimal file on the right.
        </>
      }
    >
      <div className="qt-fair">
        <section>
          <h3>The network on this page</h3>
          <p>Its 8-bit weights, once with whole-number sums, and once turned back into decimals with nothing rounded on the way.</p>
          {table(['decimal sums', '8-bit sums'], classes, twin.probs, probs)}
        </section>
        <section>
          <h3>torchvision's decimal file</h3>
          <p>Rounded to 8 bits by us with PyTorch, from {mb(files.decimal)} to {mb(files.ours)}. The scales were chosen from just these five photos.</p>
          {table(['before', 'after'], fair.classes, fair.before.probs, fair.after.probs)}
        </section>
      </div>
      <p className="qt-verdict">
        {flipped ? (
          <>
            On the right, rounding changed the best guess from {names[fair.before.best[0]]} to <b>{names[fair.after.best[0]]}</b>, {pct(fair.after.best[1])}. The network was not sure before either.
          </>
        ) : (
          <>
            Both best guesses stay the same. The file on the right shrinks to {pct(files.ours / files.decimal)} of its size, because 8 bits take a quarter of the room of 32.
          </>
        )}
      </p>
    </Card>
  );
}

/** The last 1×1 layer: 320 maps become 1,280. */
export function LastCard({ x, y, net, row, channel, limit, onClose }: { x: number; y: number; net: Net; row: number; channel: number; limit: number; onClose: () => void }) {
  const v = useMix({ mix: net.last.mix[row], layer: net.last.layer, map: net.last.maps[row], side: 7, limit, resultName: `Map ${channel}`, unit: 'thin map' });
  return (
    <Card x={x} y={y} w={CARD} title="The last layer: 320 maps become 1,280" onClose={onClose} playing={v.sweep.playing} onPlay={v.sweep.toggle} foot={`One more layer widens the maps a last time. Each map is then averaged, and even the average is rounded to a whole number. For this map it is ${net.last.average[row]}, which stands for ${num(toDecimal(net.last.average[row], net.last.layer.to), 3)}.`}>
      {v.body}
    </Card>
  );
}

/** The score of a class is one more whole-number sum. Only softmax needs decimals. */
export function ClassCard({ x, y, model, photo, index, changed, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; changed: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const { average, score } = model.meta.grids;
  const [now, setNow] = useState<number | null>(null);
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const shown = w.average.reduce((t, v, i) => t + (v - average.zero) * w.weight[i], 0);
  const total = shown + w.rest + w.bias;
  const factor = (average.scale * model.meta.head.scale) / score.scale;
  const real = toDecimal(w.score, score);
  return (
    <Card x={x} y={y} w={490} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`The score has only 256 possible values too, so two answers can tie exactly. Softmax at the end works with decimals.${changed ? ' This is the sum of the 8-bit network. The bars on the right are for fewer bits.' : ''}`}>
      <table className="qt-why" onPointerLeave={() => setNow(null)}>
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
                <span className="qt-mini">
                  <Pixels data={maps.subarray(i * 49, i * 49 + 49)} rows={7} cols={7} />
                </span>{' '}
                {c}
              </td>
              <td>{w.average[i]}</td>
              <td>× {whole(w.weight[i])}</td>
              <td>{whole((w.average[i] - average.zero) * w.weight[i])}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={3}>These eight, the largest</td>
            <td>{whole(shown)}</td>
          </tr>
          <tr>
            <td colSpan={3}>The other 1,272 maps</td>
            <td>{whole(w.rest)}</td>
          </tr>
          <tr>
            <td colSpan={3}>Bias</td>
            <td>{whole(w.bias)}</td>
          </tr>
          <tr data-sum="">
            <td colSpan={3}>Sum, in 32 bits</td>
            <td>{whole(total)}</td>
          </tr>
        </tbody>
      </table>
      <p className="qt-eq">
        {whole(total)} × {fine(factor)} = {num(total * factor)}, rounded, + {score.zero} = <b>{w.score}</b>
        <br />
        score: ({w.score} − {score.zero}) × {num(score.scale, 4)} = {num(real)}
        <br />
        softmax: e<sup>{num(real)}</sup> ÷ all 1,000 = {big(Math.exp(real))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}
