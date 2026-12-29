import { useMemo, useState, type ReactNode } from 'react';
import { gelu } from '../../engine/math';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, useTheme, type Scale } from '../../ui';
import { mixSum, patchOf, runOf, under, type Cut, type Mix, type Mode, type ModelMeta, type Net, type NetBlock, type PhotoMeta } from './data';
import { CARD } from './layout';

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, limit, scale, at, win = 1, onCell, label }: { data: ArrayLike<number>; side: number; size: number; limit?: number; scale?: Scale; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron cx-clip" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} scale={scale} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
function Shown({ name, note, children }: { name: string; note?: string; children: ReactNode }) {
  return (
    <div className="cx-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
const whole = (v: number) => v.toLocaleString('en');
const big = (v: number) => (v >= 1000 ? whole(Math.round(v)) : num(v));
const plus = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
const signed = (v: number, d = 3) => (v < 0 ? `(${num(v, d)})` : num(v, d));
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
const add = (v: ArrayLike<number>) => Array.from(v).reduce((t, a) => t + a, 0);

/** Layer norm for one value: take the mean away, divide by the spread, then this map's own slope and shift. */
function NormSum({ v, mean, sd, slope, shift }: { v: number; mean: number; sd: number; slope: number; shift: number }) {
  return (
    <>
      ({num(v, 4)} − {signed(mean, 4)}) ÷ {num(sd, 4)} × {num(slope, 3)} {plus(shift)} = <b>{num(((v - mean) / sd) * slope + shift, 2)}</b>
    </>
  );
}

function Numbers({ values, limit, scale, digits = 2 }: { values: ArrayLike<number>; limit: number; scale: Scale; digits?: number }) {
  const { dark } = useTheme();
  return (
    <div className="cx-numbers" style={{ gridTemplateColumns: `repeat(4, ${digits === 3 ? 40 : 34}px)` }}>
      {Array.from(values, (v, i) => {
        const c = colorOf(v / limit, scale, dark);
        return (
          <i key={i} style={{ background: css(c), color: inkOn(c) }}>
            {num(v, digits)}
          </i>
        );
      })}
    </div>
  );
}

/** The first layer: 4×4 patches side by side, then layer norm. */
export function PatchCard({ x, y, net, row, filter, onClose }: { x: number; y: number; net: Net; row: number; filter: number; onClose: () => void }) {
  const sweep = useWalk(56, row);
  const { at, choose } = sweep;
  const k = at.row * 56 + at.col;
  const { patch } = net;
  const w = patch.weight[row];
  const parts = net.planes.map((p) => patchOf(p, at.row, at.col));
  const sums = parts.map((v, c) => v.reduce((t, a, i) => t + a * w[c * 16 + i], 0));
  const top = maxAbs(w);
  return (
    <Card x={x} y={y} w={CARD} title={`Patch layer, filter ${filter}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="The photo is cut into 56 × 56 patches of 4 by 4 pixels, side by side with no overlap, much like the patches of a Vision Transformer. Each filter turns one patch into one number. Layer norm then brings the 96 numbers of a patch to a steady range.">
      <div className="cx-colors">
        {['Red', 'Green', 'Blue'].map((name, c) => (
          <div key={name}>
            <Pic data={net.planes[c]} side={224} size={60} limit={2.7} at={{ row: at.row * 4, col: at.col * 4 }} win={4} onCell={(v) => choose(v, 224)} label={`${name} part of the photo`} />
            <Numbers values={parts[c]} limit={2.7} scale="signed" />
            <span>×</span>
            <Numbers values={w.subarray(c * 16, c * 16 + 16)} limit={top} scale="weight" digits={3} />
            <span className="cx-eq">
              {name.toLowerCase()}
              <br />
              {num(sums[c], 3)}
            </span>
          </div>
        ))}
        <Shown name="Result" note="(56, 56)">
          <Pic data={patch.maps[row]} side={56} size={96} at={at} onCell={(v) => choose(v, 56)} label="Result of the patch layer" />
        </Shown>
      </div>
      <p className="cx-eq">
        {num(sums[0], 3)} {plus(sums[1])} {plus(sums[2])} {plus(patch.bias[row])} bias = {num(patch.raw[row][k], 3)}
        <br />
        layer norm: <NormSum v={patch.raw[row][k]} mean={patch.mean[k]} sd={patch.sd[k]} slope={patch.line[row][0]} shift={patch.line[row][1]} />
      </p>
    </Card>
  );
}

/** A sum over all maps: a bar for each product and the running total as a line. */
function useMix({ mix, map, side, limit, resultName, unit, children }: { mix: Mix; map: Float32Array; side: number; limit: number; resultName: string; unit: (i: number) => string; children?: ReactNode }) {
  const { dark } = useTheme();
  const n = mix.inputs.length;
  const steps = Math.min(n, 48);
  const sweep = useSweep(steps, 320, mix);
  const now = Math.round((sweep.at * (n - 1)) / (steps - 1));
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
        <div className="cx-row">
          <svg className="cx-mix" width={w} height={h} viewBox={`0 0 ${w} ${h}`} onPointerMove={move} onPointerDown={move} role="img" aria-label={`${n} products and their running total, which ends at ${num(totals[n - 1], 3)}`}>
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
        <p className="cx-eq">
          {unit(now)}: {num(mix.inputs[now], 3)} × {signed(mix.weights[now])} = {num(terms[now], 3)}, so far {num(totals[now], 3)}
          <br />
          all {whole(n)} products: {num(totals[n - 1], 3)} {plus(mix.bias)} bias = <b>{num(mixSum(mix), 3)}</b>
          {children}
        </p>
      </>
    ),
  };
}

const CORNERS = ['top left', 'top right', 'bottom left', 'bottom right'];
/** The layer between two stages: layer norm, then a 2×2 filter that jumps 2 cells. */
export function ShrinkCard({ x, y, net, index, row, channel, limit, onClose }: { x: number; y: number; net: Net; index: number; row: number; channel: number; limit: number; onClose: () => void }) {
  const s = net.shrinks[index];
  const mix = useMemo(() => s.mix(row), [s, row]);
  const v = useMix({ mix, map: s.maps[row], side: s.side, limit, resultName: `Map ${channel}`, unit: (i) => `map ${i >> 2}, ${CORNERS[i & 3]}` });
  return (
    <Card
      x={x}
      y={y}
      w={CARD}
      title={`Shrinking layer ${index + 1}`}
      onClose={onClose}
      playing={v.sweep.playing}
      onPlay={v.sweep.toggle}
      foot={`Each filter reads 2 × 2 cells of all ${s.from} maps, after a layer norm, and then jumps 2 cells. So the maps go from ${s.side * 2} × ${s.side * 2} to ${s.side} × ${s.side}, and there are ${s.to} of them instead of ${s.from}. Nothing jumps over this layer: a shortcut only fits where the shape stays the same.`}
    >
      {v.body}
    </Card>
  );
}

export type Tab = 'filter' | 'norm' | 'widen' | 'gelu' | 'narrow' | 'add' | 'compare' | 'break';
interface BlockProps {
  x: number;
  y: number;
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  block: number;
  tab: Tab;
  row: number;
  limits: { thin: number; filter: number; norm: number; wide: number; gelu: number; narrow: number };
  cut: Cut;
  onTab: (t: Tab) => void;
  onCut: (c: Cut) => void;
  onClose: () => void;
}
type StepProps = BlockProps & { b: NetBlock };
const TABS: Array<{ value: Tab; label: string }> = [
  { value: 'filter', label: 'Filter' },
  { value: 'norm', label: 'Norm' },
  { value: 'widen', label: 'Widen' },
  { value: 'gelu', label: 'GELU' },
  { value: 'narrow', label: 'Narrow' },
  { value: 'add', label: 'Add' },
  { value: 'compare', label: 'Compare' },
  { value: 'break', label: 'Break it' },
];
export function BlockCard(p: BlockProps) {
  const View = { filter: Filter, norm: Norm, widen: Widen, gelu: Bend, narrow: Narrow, add: Add, compare: Compare, break: Break }[p.tab];
  return <View {...p} b={p.net.blocks[p.block]} key={p.tab} />;
}
function Shell({ p, playing, onPlay, title, foot, children }: { p: StepProps; playing?: boolean; onPlay?: () => void; title: string; foot: ReactNode; children: ReactNode }) {
  return (
    <Card x={p.x} y={p.y} w={CARD} title={`Block ${p.block + 1}: ${title}`} onClose={p.onClose} playing={playing} onPlay={onPlay} foot={foot}>
      <div className="cx-tabs">
        <Choice label="Step of the block" hideLabel value={p.tab} onChange={p.onTab} options={TABS} />
      </div>
      {children}
    </Card>
  );
}

/** The 7×7 depthwise filter. The 49 products are too many to print, so one is spelled out: the largest, or the one pointed at. */
function Filter(p: StepProps) {
  const { b, row } = p;
  const sweep = useWalk(b.side, `${p.block}-${row}`);
  const { at, choose } = sweep;
  const [point, setPoint] = useState<number | null>(null);
  const map = b.input[row];
  const w = b.filter.weight[row];
  const values = under(map, b.side, at.row, at.col);
  const terms = values.map((v, i) => v * w[i]);
  const largest = terms.reduce((m, v, i) => (Math.abs(v) > Math.abs(terms[m]) ? i : m), 0);
  const i = point ?? largest;
  const cell = { row: Math.floor(i / 7), col: i % 7 };
  const onCell = (c: Cell) => setPoint(c.row * 7 + c.col);
  const name = b.channels[row];
  return (
    <Shell
      p={p}
      title="a large filter for each map"
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={`This filter is depthwise: map ${name} in, map ${name} out, and no other map is read. It is ConvNeXt's answer to attention, because it is the only step in the block that mixes places. A filter that reads all ${b.maps} maps would need ${whole(49 * b.maps)} weights instead of 49.`}
    >
      <div className="cx-row">
        <Shown name={`Map ${name} in`} note={`(${b.side}, ${b.side})`}>
          <Pic data={map} side={b.side} size={104} limit={p.limits.thin} at={{ row: at.row - 3, col: at.col - 3 }} win={7} onCell={(c) => choose(c)} label="The one map that is read" />
        </Shown>
        <Shown name="Under the window" note="7 × 7 values">
          <div onPointerLeave={() => setPoint(null)}>
            <Pic data={values} side={7} size={134} limit={p.limits.thin} at={cell} onCell={onCell} label="The 49 values under the window" />
          </div>
        </Shown>
        <span className="cx-op">×</span>
        <Shown name="Filter" note="7 × 7 weights">
          <div onPointerLeave={() => setPoint(null)}>
            <Pic data={w} side={7} size={134} scale="weight" at={cell} onCell={onCell} label="The 49 weights of the filter" />
          </div>
        </Shown>
        <Shown name={`Map ${name} out`} note={`(${b.side}, ${b.side})`}>
          <Pic data={b.filtered[row]} side={b.side} size={104} limit={p.limits.filter} at={at} onCell={(c) => choose(c)} label="The one map that is made" />
        </Shown>
      </div>
      <p className="cx-eq">
        {point === null ? 'largest product' : 'this product'}: {num(values[i], 3)} × {signed(w[i])} = {num(terms[i], 3)}
        <br />
        all 49 products: {num(add(terms), 3)} {plus(b.filter.bias[row])} bias = <b>{num(b.filtered[row][at.row * b.side + at.col], 3)}</b>
      </p>
    </Shell>
  );
}

/** Layer norm at one place: all maps of that place are brought to a steady range together. */
function Norm(p: StepProps) {
  const { b, row } = p;
  const { dark } = useTheme();
  const spot = b.spot();
  const n = b.maps;
  const own = b.channels[row];
  // Walks over the maps and ends at the chosen one, so that is what a reader without motion sees.
  const sweep = useSweep(48, 700, `${p.block}-${row}`);
  const [point, setPoint] = useState<number | null>(null);
  const i = point ?? (own + (sweep.at + 1) * (n / 48)) % n;
  const [w, h] = [376, 146];
  const v = spot.filtered;
  // A few maps are far outside the rest, so the picture is cut there and only the numbers tell the full value.
  const reach = 4.2 * spot.sd;
  const px = (k: number) => ((k + 0.5) / n) * w;
  const py = (a: number) => h / 2 - (Math.max(-reach, Math.min(reach, a - spot.mean)) / reach) * (h / 2 - 6);
  const bars = (up: boolean) => Array.from(v, (a, k) => (a > spot.mean === up ? `M${px(k).toFixed(1)} ${py(spot.mean).toFixed(1)}V${py(a).toFixed(1)}` : '')).join('');
  const thick = Math.max(0.8, (w / n) * 0.7);
  return (
    <Shell
      p={p}
      title="layer norm"
      playing={sweep.playing}
      onPlay={() => {
        setPoint(null);
        sweep.toggle();
      }}
      foot={`Each bar is one of the ${n} maps at the marked place, drawn from their mean. The grey band is one spread up and down. Each map then gets its own learned slope and shift. Transformers do the same with the numbers of a token. ResNet uses batch norm instead, which looks at one map over many photos.`}
    >
      <div className="cx-row">
        <svg
          className="cx-mix"
          width={w}
          height={h}
          viewBox={`0 0 ${w} ${h}`}
          role="img"
          aria-label={`${n} values with mean ${num(spot.mean, 3)} and spread ${num(spot.sd, 3)}`}
          onPointerMove={(ev) => {
            const r = ev.currentTarget.getBoundingClientRect();
            setPoint(Math.min(n - 1, Math.max(0, Math.floor(((ev.clientX - r.left) / r.width) * n))));
          }}
          onPointerLeave={() => setPoint(null)}
        >
          <rect x={0} y={py(spot.mean + spot.sd)} width={w} height={py(spot.mean - spot.sd) - py(spot.mean + spot.sd)} fill="var(--control)" opacity={0.18} />
          <path d={bars(true)} stroke={css(colorOf(0.85, 'signed', dark))} strokeWidth={thick} />
          <path d={bars(false)} stroke={css(colorOf(-0.85, 'signed', dark))} strokeWidth={thick} />
          <path d={`M0 ${py(spot.mean)}H${w}`} stroke="var(--control)" />
          <path d={`M${px(i)} 0V${h}`} stroke="var(--ink)" strokeWidth={0.75} strokeDasharray="3 3" />
          <circle cx={px(i)} cy={py(v[i])} r={4.5} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
        </svg>
        <Shown name={`Map ${own}`} note="after layer norm">
          <Pic data={b.norm[row]} side={b.side} size={128} limit={p.limits.norm} at={{ row: spot.row, col: spot.col }} label={`Map ${own} after layer norm, with the explained place`} />
        </Shown>
      </div>
      <p className="cx-eq">
        mean of all {n} maps here {num(spot.mean, 4)}, spread {num(spot.sd, 4)}
        <br />
        map {i}: <NormSum v={v[i]} mean={spot.mean} sd={spot.sd} slope={spot.lines[i * 2]} shift={spot.lines[i * 2 + 1]} />
      </p>
    </Shell>
  );
}

function Widen(p: StepProps) {
  const { b, row } = p;
  const mix = useMemo(() => b.widenMix(row), [b, row]);
  const v = useMix({ mix, map: b.wideMaps[row], side: b.side, limit: p.limits.wide, resultName: `Wide map ${b.wides[row]}`, unit: (i) => `map ${i}` });
  return (
    <Shell p={p} title={`${b.maps} maps become ${whole(b.wide)}`} playing={v.sweep.playing} onPlay={v.sweep.toggle} foot={`This step looks at one place only, but in all ${b.maps} maps. Each bar is one map's value times its weight, and the line is the running total. There are ${whole(b.wide)} such sums, so the layer becomes 4 times wider, as in a Transformer block.`}>
      {v.body}
    </Shell>
  );
}

function Bend(p: StepProps) {
  const { b, row } = p;
  const { dark } = useTheme();
  const sweep = useWalk(b.side, `${p.block}-${row}`);
  const { at, choose } = sweep;
  const z = b.wideMaps[row][at.row * b.side + at.col];
  const out = gelu(z);
  const below = useMemo(() => b.wideMaps[row].filter((a) => a < 0).length / b.wideMaps[row].length, [b, row]);
  const px = (a: number) => 100 + (Math.max(-4, Math.min(4, a)) / 4) * 90;
  const py = (a: number) => 100 - (Math.min(4, a) / 4) * 84;
  const line = Array.from({ length: 81 }, (_, i) => -4 + i / 10).map((a, i) => `${i ? 'L' : 'M'}${px(a).toFixed(1)} ${py(gelu(a)).toFixed(1)}`).join('');
  return (
    <Shell
      p={p}
      title="a soft bend"
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={`GELU is a softer ReLU, taken from Transformers. Large values pass, clearly negative ones become almost 0, and the turn is round. The dashed line is ReLU. In this map ${pct(below)} of the cells are below 0. It is the only bend in the whole block; a ResNet block has three.`}
    >
      <div className="cx-row">
        <Shown name="Before" note={`wide map ${b.wides[row]}`}>
          <Pic data={b.wideMaps[row]} side={b.side} size={150} limit={p.limits.wide} at={at} onCell={(c) => choose(c)} label="Before GELU" />
        </Shown>
        <svg width={200} height={128} viewBox="0 0 200 128" role="img" aria-label="GELU: close to 0 on the left, a round turn, then close to a straight line">
          <path d={`M10 ${py(0)}H190M${px(0)} 10V${py(0)}`} stroke="var(--line)" fill="none" />
          <path d={`M10 ${py(0)}H${px(0)}L${px(4)} ${py(4)}`} stroke="var(--control)" strokeDasharray="4 4" fill="none" />
          <path d={line} stroke="var(--ink)" strokeWidth={2.5} fill="none" />
          <circle cx={px(z)} cy={py(out)} r={6} fill={css(colorOf(out / 4, 'signed', dark))} stroke="var(--ink)" strokeWidth={2} />
          <g fontSize={12} fill="var(--soft)" textAnchor="middle">
            <text x={px(-4) + 6} y={122}>−4</text>
            <text x={px(0)} y={122}>0</text>
            <text x={px(4) - 4} y={122}>4</text>
          </g>
        </svg>
        <Shown name="After" note={`wide map ${b.wides[row]}`}>
          <Pic data={b.active[row]} side={b.side} size={150} limit={p.limits.gelu} at={at} onCell={(c) => choose(c)} label="After GELU" />
        </Shown>
      </div>
      <p className="cx-eq">
        value × share of a bell curve below it
        <br />
        {num(z, 3)} × {num(z === 0 ? 0.5 : out / z, 3)} = <b>{num(out, 3)}</b>
      </p>
    </Shell>
  );
}

function Narrow(p: StepProps) {
  const { b, row } = p;
  const mix = useMemo(() => b.narrowMix(row), [b, row]);
  const v = useMix({ mix, map: b.narrow[row], side: b.side, limit: p.limits.narrow, resultName: `Map ${b.channels[row]}`, unit: (i) => `wide map ${i}` });
  return (
    <Shell p={p} title={`${whole(b.wide)} maps become ${b.maps}`} playing={v.sweep.playing} onPlay={v.sweep.toggle} foot={`The same kind of sum again, now over all ${whole(b.wide)} wide maps. It brings the block back to ${b.maps} maps, so the result can be added to what came in. Widening and narrowing mix maps and never look at a neighbour.`}>
      {v.body}
    </Shell>
  );
}

function Add(p: StepProps) {
  const { b, row } = p;
  const sweep = useWalk(b.side, `${p.block}-${row}`);
  const { at, choose } = sweep;
  const k = at.row * b.side + at.col;
  const s = b.scales[row];
  const pic = (name: string, note: string, data: Float32Array, limit: number) => (
    <Shown name={name} note={note}>
      <Pic data={data} side={b.side} size={100} limit={limit} at={at} onCell={(c) => choose(c)} label={name} />
    </Shown>
  );
  return (
    <Shell
      p={p}
      title="scale, then add"
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={`Every map has one learned number that says how strongly this block may change it. Training starts all of them at 0.000001, so at first a block does almost nothing. In this block they ended between ${num(b.scale[0])} and ${num(b.scale[1])}. The shortcut then adds the input, untouched.`}
    >
      <div className="cx-row">
        {pic('Narrow result', `map ${b.channels[row]}`, b.narrow[row], p.limits.narrow)}
        <span className="cx-op cx-op--scale">
          × {num(s, 3)}
          <br />=
        </span>
        {pic('Change', 'scaled', b.change[row], p.limits.thin)}
        <span className="cx-op">+</span>
        {pic('Input', 'by the shortcut', b.input[row], p.limits.thin)}
        <span className="cx-op">=</span>
        {pic('Sum', 'into the next layer', b.out[row], p.limits.thin)}
      </div>
      <p className="cx-eq">
        {num(b.narrow[row][k], 3)} × {signed(s)} = {num(b.change[row][k], 3)}
        <br />
        {num(b.change[row][k], 3)} {plus(b.input[row][k])} = <b>{num(b.out[row][k], 3)}</b>
      </p>
    </Shell>
  );
}

type Role = 'places' | 'maps' | 'both';
const ROLE: Record<Role, string> = { places: 'mixes places', maps: 'mixes maps', both: 'mixes places and maps' };
const FLOWS: Array<{ id: 'resnet' | 'convnext' | 'vit'; name: string; note: string; steps: Array<[name: string, size?: string, role?: Role]> }> = [
  {
    id: 'resnet',
    name: 'ResNet-50',
    note: 'its block 2',
    steps: [['1×1 filters', '256 to 64', 'maps'], ['batch norm, ReLU'], ['3×3 filters', '64 to 64', 'both'], ['batch norm, ReLU'], ['1×1 filters', '64 to 256', 'maps'], ['batch norm'], ['+ shortcut'], ['ReLU']],
  },
  {
    id: 'convnext',
    name: 'ConvNeXt-Tiny',
    note: 'its block 2',
    steps: [['7×7 depthwise', '96 to 96', 'places'], ['layer norm'], ['widen', '96 to 384', 'maps'], ['GELU'], ['narrow', '384 to 96', 'maps'], ['scale'], ['+ shortcut']],
  },
  {
    id: 'vit',
    name: 'Transformer',
    note: 'a block of ViT-B/16',
    steps: [['layer norm'], ['self-attention', '768', 'places'], ['+ shortcut'], ['layer norm'], ['widen', '768 to 3,072', 'maps'], ['GELU'], ['narrow', '3,072 to 768', 'maps'], ['+ shortcut']],
  },
];
function Compare(p: StepProps) {
  const { compare } = p.model.meta;
  return (
    <Shell
      p={p}
      title="next to its relatives"
      foot={
        <>
          ConvNeXt splits the work like a Transformer: one step mixes places, the next ones mix maps. The step that mixes places is still a filter with fixed weights, while attention works out its weights anew for every picture. See the <a href="#/resnet">ResNet</a> and{' '}
          <a href="#/vit">Vision Transformer</a> pages.
        </>
      }
    >
      <div className="cx-flows">
        {FLOWS.map((f) => (
          <section key={f.id} data-own={f.id === 'convnext' || undefined}>
            <h3>{f.name}</h3>
            <p>{f.note}</p>
            <ol>
              {f.steps.map(([name, size, role], i) => (
                <li key={i} data-role={role}>
                  <b>{name}</b>
                  {size && <span>{size}</span>}
                  {role && <small>{ROLE[role]}</small>}
                </li>
              ))}
            </ol>
            <p>{whole(compare[f.id])} weights</p>
          </section>
        ))}
      </div>
    </Shell>
  );
}

export const cutName = (c: NonNullable<Cut>) =>
  c.block === 'all'
    ? `All 18 blocks use only the middle ${c.mode === 'k3' ? '3×3' : '5×5'} of their filters`
    : `Block ${c.block + 1} runs ${{ k3: 'with only the middle 3×3 of its filters', change: 'without its change', shortcut: 'without its shortcut' }[c.mode]}`;

function Break(p: StepProps) {
  const { b, block, cut, photo, model } = p;
  const { off, classes, probs } = photo.meta;
  const { names, blocks } = model.meta;
  const best = names[classes[0]];
  const run = runOf(photo.meta, cut);
  const mode: Mode = cut && cut.mode !== 'k5' ? cut.mode : 'k3';
  const runs = off[mode];
  const kept = runs.filter((r) => r.best[0] === classes[0]).length;
  const x = (i: number) => i * 29 + blocks[i].stage * 9;
  const top = Math.max(probs[0], ...runs.map((r) => r.probs[0]));
  // The scale ends at a round share, so a photo the network is unsure about can still be read.
  const end = [0.1, 0.25, 0.5, 1].find((v) => v >= top) ?? 1;
  const what = { k3: 'only the middle 3×3 of its filters', shortcut: 'the shortcut taken out', change: 'the change taken out' }[mode];
  const value = !cut ? 'none' : cut.block === 'all' ? `all-${cut.mode}` : cut.mode;
  return (
    <Shell
      p={p}
      title="break it"
      foot={`Each bar is one real run of the trained network, with ${what} in that one block. The answer stays the same in ${kept} of 18 runs. The network was not trained again, so this shows what it relies on, not how good a network with small filters could be. The maps on the board still show the untouched network.`}
    >
      <div className="cx-off">
        <Choice
          label="Change one part"
          hideLabel
          value={value}
          onChange={(v) => p.onCut(v === 'none' ? null : v === 'all-k3' || v === 'all-k5' ? { block: 'all', mode: v === 'all-k3' ? 'k3' : 'k5' } : { block, mode: v as Mode })}
          options={[
            { value: 'none', label: 'Nothing' },
            { value: 'k3', label: '3×3 filter' },
            { value: 'change', label: 'No change' },
            { value: 'shortcut', label: 'No shortcut' },
            { value: 'all-k5', label: '5×5 in all blocks' },
            { value: 'all-k3', label: '3×3 in all blocks' },
          ]}
        />
      </div>
      <p className="cx-verdict" role="status">
        {!run || !cut ? (
          <>
            The untouched network says <b>{best}</b>, {pct(probs[0])}. In this block {pct(b.middle)} of the filters' weight sits in their middle 3×3.
          </>
        ) : run.best[0] === classes[0] ? (
          <>
            {cutName(cut)}, and the answer is still <b>{best}</b>: {pct(probs[0])} became {pct(run.best[1])}.
          </>
        ) : (
          <>
            {cutName(cut)}, and now the answer is <b>{names[run.best[0]]}</b>, {pct(run.best[1])}. The share for {best} went from {pct(probs[0])} to {pct(run.probs[0])}.
          </>
        )}
      </p>
      <svg width={548} height={146} viewBox="0 0 548 146" role="img" aria-label={`Share of ${best} for each block with ${what}. The answer stays the same in ${kept} of 18 runs.`}>
        <text x={0} y={11} fontSize={12} fill="var(--soft)">
          Share left for {best}. The dashed line is the untouched network.
        </text>
        {runs.map((r, i) => (
          <g key={i} transform={`translate(${x(i) + 3} 20)`}>
            <rect width={22} height={86} fill="var(--sunk)" />
            <rect width={22} y={86 - (r.probs[0] / end) * 86} height={(r.probs[0] / end) * 86} fill="var(--share)" />
            {r.best[0] !== classes[0] && <path d="M7 92l8 8m0 -8l-8 8" stroke="var(--ink)" strokeWidth={1.8} />}
            {i === block && <rect x={-2.5} y={-3} width={27} height={124} fill="none" stroke="var(--ink)" strokeWidth={2} />}
            <text x={11} y={115} fontSize={12} textAnchor="middle" fill="var(--soft)">
              {i + 1}
            </text>
          </g>
        ))}
        <path d={`M0 ${106 - (probs[0] / end) * 86}H${x(17) + 25}`} stroke="var(--ink)" strokeDasharray="4 4" />
      </svg>
      <p className="cx-small">Full height is {end * 100}%. A cross means another answer won.</p>
    </Shell>
  );
}

/** Average each map, layer norm, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, index, cut, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; cut: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs, end } = photo.meta;
  const [now, setNow] = useState(0);
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const shown = w.normed.reduce((t, v, i) => t + v * w.weight[i], 0);
  return (
    <Card x={x} y={y} w={520} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Each of the last 768 maps is averaged to one number. A last layer norm brings the 768 numbers to a steady range, and every class has its own weight for each.${cut ? ' This is the sum of the untouched network. The bars on the right are for the changed one.' : ''}`}>
      <table className="cx-why">
        <thead>
          <tr>
            <th scope="col">Map</th>
            <th scope="col">Average</th>
            <th scope="col">After norm</th>
            <th scope="col">Weight</th>
            <th scope="col">Adds</th>
          </tr>
        </thead>
        <tbody>
          {w.channels.map((c, i) => (
            <tr key={c} data-now={now === i || undefined} onPointerEnter={() => setNow(i)}>
              <td>
                <span className="cx-mini">
                  <Pixels data={maps.subarray(i * 49, i * 49 + 49)} rows={7} cols={7} />
                </span>{' '}
                {c}
              </td>
              <td>{num(w.average[i], 3)}</td>
              <td>{num(w.normed[i], 3)}</td>
              <td>× {num(w.weight[i], 3)}</td>
              <td>{num(w.normed[i] * w.weight[i], 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={4}>These eight, the largest</td>
            <td>{num(shown, 3)}</td>
          </tr>
          <tr>
            <td colSpan={4}>The other 760 maps</td>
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
      <p className="cx-eq">
        map {w.channels[now]}: <NormSum v={w.average[now]} mean={end[0]} sd={end[1]} slope={w.slope[now]} shift={w.shift[now]} />
        <br />
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000 = {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}
