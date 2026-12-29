import { useMemo, type ReactNode } from 'react';
import { CONV1 } from '../../engine/conv';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, useTheme, type Scale } from '../../ui';
import { BRANCHES, LANE, POOL_BRANCH, branchOf, firstLine, lanes, poolSide, saving, windowOf, type Cut, type ModelMeta, type Net, type One, type PhotoMeta, type Pooling, type Three } from './data';

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, limit, at, win = 1, onCell, label }: { data: Float32Array; side: number; size: number; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron gn-pic" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="gn-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
/** The colour and name of a branch. */
export function Chip({ branch }: { branch: number }) {
  return (
    <span className="gn-chip">
      <i style={{ background: `var(--gn-${branch})` }} />
      {BRANCHES[branch]}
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
const big = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString('en') : num(v));
const times = (v: number) => `${(v / 1e6).toFixed(1)} million`;
const signed = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;

/** Batch norm and ReLU as one line, for a sum. */
function Rescale({ of }: { of: { z: number; slope: number; shift: number; value: number } }) {
  return (
    <>
      max(0, {num(of.z, 3)} × {num(of.slope, 3)} {signed(of.shift)}) = <b>{num(of.value, 3)}</b>
    </>
  );
}

const COLORS = ['Red', 'Green', 'Blue'];
export const CONV_CARD = 716;
/** One colour of the photo times one 7×7 kernel, sliding; then the three colours together, batch norm and ReLU. */
export function ConvCard({ x, y, net, model, row, color, parts, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; row: number; color: number; parts: Float32Array[]; onClose: () => void }) {
  const paint = usePaint();
  const filter = model.meta.filters[row];
  // The kernel visits every 7th place, so a full pass stays short. Pointing at a picture picks any of them.
  const n = 16;
  const sweep = useSweep(n * n, 160, `${filter}-${color}`);
  const at = { row: Math.floor(sweep.at / n) * 7, col: (sweep.at % n) * 7 };
  const { size: K, stride, pad } = CONV1;
  const kernel = net.weight.subarray((filter * 3 + color) * 49, (filter * 3 + color) * 49 + 49);
  const top = maxAbs(kernel);
  const plane = net.input.subarray(color * 224 * 224, (color + 1) * 224 * 224) as Float32Array;
  const pixels = Array.from({ length: 49 }, (_, i) => {
    const r = at.row * stride - pad + Math.floor(i / K);
    const c = at.col * stride - pad + (i % K);
    return r < 0 || c < 0 || r > 223 || c > 223 ? 0 : plane[r * 224 + c];
  });
  const choose = (c: Cell, side: number) => sweep.set(Math.min(n - 1, Math.floor((c.row / side) * n)) * n + Math.min(n - 1, Math.floor((c.col / side) * n)));
  const k = at.row * 112 + at.col;
  return (
    <Card x={x} y={y} w={CONV_CARD} title={`Convolution, filter ${filter}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="In each cell the top number is the pixel and the bottom number is the kernel weight. The model first rescales every pixel to a number from −1 to 1. Outside the photo counts as 0.">
      <div className="gn-row">
        <Shown name={`Photo, ${COLORS[color].toLowerCase()}`} note="(224, 224)">
          <Pic data={plane} side={224} size={156} limit={1} at={{ row: at.row * stride - pad, col: at.col * stride - pad }} win={7} onCell={(c) => choose(c, 224)} label="Input" />
        </Shown>
        <div className="gn-kernel" role="img" aria-label="49 pixels, each times its weight">
          {pixels.map((v, i) => (
            <span key={i}>
              <i style={paint(v, 'signed')}>{num(v)}</i>
              <i style={paint(kernel[i] / top, 'weight')}>×{num(kernel[i])}</i>
            </span>
          ))}
        </div>
        <Shown name="Result" note="(112, 112)">
          <Pic data={parts[color]} side={112} size={156} limit={Math.max(...parts.map(maxAbs))} at={at} onCell={(c) => choose(c, 112)} label="Output" />
        </Shown>
      </div>
      <p className="gn-eq">
        49 products added up = <b>{num(parts[color][k], 3)}</b>
        <br />
        red {num(parts[0][k], 3)}, green {signed(parts[1][k])}, blue {signed(parts[2][k])} = <b>{num(net.conv1[row][k], 3)}</b>
      </p>
    </Card>
  );
}

export function ReluCard({ x, y, net, model, row, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; row: number; onClose: () => void }) {
  const n = 14;
  const sweep = useSweep(n * n, 220, row);
  const at = { row: Math.floor(sweep.at / n) * 8 + 4, col: (sweep.at % n) * 8 + 4 };
  const k = at.row * 112 + at.col;
  const { slope, mean, shift } = firstLine(model, model.meta.filters[row]);
  const v = net.conv1[row][k];
  const choose = (c: Cell) => sweep.set(Math.floor(c.row / 8) * n + Math.floor(c.col / 8));
  return (
    <Card x={x} y={y} w={560} title="Rescale, then ReLU" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="Batch norm shifts and stretches each map to a steady range. ReLU keeps what is above 0 and turns the rest into 0. Every convolution in this model is followed by both. The other cards show them as one line.">
      <div className="gn-row">
        <Shown name="Before">
          <Pic data={net.conv1[row]} side={112} size={176} at={at} onCell={choose} label="Before" />
        </Shown>
        <p className="gn-eq">
          ({num(v)} {signed(-mean, 2)})
          <br />× {num(slope)} {signed(shift, 2)}
          <br />= {num((v - mean) * slope + shift)}
          <br />
          max(0, {num((v - mean) * slope + shift)})
          <br />= <b>{num(net.relu1[row][k])}</b>
        </p>
        <Shown name="After">
          <Pic data={net.relu1[row]} side={112} size={176} at={at} onCell={choose} label="After" />
        </Shown>
      </div>
    </Card>
  );
}

/** Max pooling, for any window: the pools between modules and the one inside the fourth branch. */
function Pool({ map, side, out, kind, sweep, n, inName, outName }: { map: Float32Array; side: number; out: Float32Array; kind: Pooling; sweep: ReturnType<typeof useSweep>; n: number; inName: string; outName: string }) {
  const paint = usePaint();
  const small = poolSide(side, kind);
  const step = small / n;
  const at = { row: Math.floor(sweep.at / n) * step, col: (sweep.at % n) * step };
  const top = maxAbs(map);
  const cells = windowOf(map, side, kind, at.row, at.col);
  const max = Math.max(...cells.map((v) => v ?? 0));
  const choose = (c: Cell, s: number) => sweep.set(Math.min(n - 1, Math.floor((c.row / s) * n)) * n + Math.min(n - 1, Math.floor((c.col / s) * n)));
  return (
    <div className="gn-row">
      <Shown name={inName} note={`(${side}, ${side})`}>
        <Pic data={map} side={side} size={172} limit={top} at={{ row: at.row * kind.stride - kind.pad, col: at.col * kind.stride - kind.pad }} win={kind.size} onCell={(c) => choose(c, side)} label={inName} />
      </Shown>
      <div>
        <div className="gn-cells" style={{ gridTemplateColumns: `repeat(${kind.size}, 44px)` }}>
          {cells.map((v, i) => (
            <span key={i} data-max={(v === max && max > 0) || undefined} data-out={v === null || undefined} style={v === null ? undefined : paint(v / top, 'signed')}>
              {v !== null && num(v)}
            </span>
          ))}
        </div>
        <p className="gn-eq">
          max = <b>{num(out[at.row * small + at.col])}</b>
        </p>
      </div>
      <Shown name={outName} note={`(${small}, ${small})`}>
        <Pic data={out} side={small} size={172} limit={top} at={at} onCell={(c) => choose(c, small)} label={outName} />
      </Shown>
    </div>
  );
}
export function PoolCard({ x, y, title, map, side, out, kind, onClose }: { x: number; y: number; title: string; map: Float32Array; side: number; out: Float32Array; kind: Pooling; onClose: () => void }) {
  const small = poolSide(side, kind);
  const n = Math.min(14, small);
  const sweep = useSweep(n * n, 260, title);
  return (
    <Card x={x} y={y} w={560} title={title} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Of every ${kind.size} by ${kind.size} window only the largest number is kept. The window moves 2 cells at a time, so the map goes from ${side} to ${small} cells wide. The number of maps stays the same.`}>
      <Pool {...{ map, side, out, kind, sweep, n }} inName="Input" outName="Output" />
    </Card>
  );
}

/** A 1×1 sum: one spot, all maps. */
function OneSum({ sum, inputs, from, at, set }: { sum: One; inputs: number; from: (map: number) => ReactNode; at: number; set: (i: number) => void }) {
  const paint = usePaint();
  const v = maxAbs(sum.values);
  const w = maxAbs(sum.weights);
  return (
    <table className="gn-table">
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
              <span className="gn-tile" style={paint(sum.values[i] / v, 'signed')}>
                {num(sum.values[i], 3)}
              </span>
            </td>
            <td>
              <span className="gn-tile" style={paint(sum.weights[i] / w, 'weight')}>
                × {num(sum.weights[i], 3)}
              </span>
            </td>
            <td>{num(sum.values[i] * sum.weights[i], 3)}</td>
          </tr>
        ))}
        <tr style={{ opacity: at >= 5 ? 1 : 0.3 }}>
          <td colSpan={4}>The other {inputs - 5} maps</td>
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
/** A 3×3 sum: nine products of one input map, and the rest. */
function ThreeSum({ sum, at, set }: { sum: Three; at: number; set: (i: number) => void }) {
  const paint = usePaint();
  const v = maxAbs(sum.window);
  const w = maxAbs(sum.weight);
  return (
    <div className="gn-nine" role="img" aria-label="Nine values, each times its weight">
      {sum.window.map((value, i) => (
        <span key={i} data-now={at === i || undefined} style={{ opacity: i <= at ? 1 : 0.3 }} onPointerEnter={() => set(i)}>
          <i style={paint(value / v, 'signed')}>{num(value)}</i>
          <i style={paint(sum.weight[i] / w, 'weight')}>×{num(sum.weight[i], 3)}</i>
        </span>
      ))}
    </div>
  );
}
function ThreeLines({ sum, inputs }: { sum: Three; inputs: number }) {
  const nine = sum.window.reduce((t, v, i) => t + v * sum.weight[i], 0);
  return (
    <p className="gn-eq">
      nine products {num(nine, 3)}, the other {inputs - 1} maps {signed(sum.rest)}, sum {num(sum.z, 3)}
      <br />
      <Rescale of={sum} />
    </p>
  );
}

/** The second and third layer, before the first module. */
export function SecondCard({ x, y, net, model, row, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; row: number; onClose: () => void }) {
  const sum = net.conv2One[row];
  const sweep = useSweep(10, 520, `second-${row}`);
  return (
    <Card x={x} y={y} w={568} title={`1×1 convolution, map ${model.meta.second[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="A 1×1 filter does not look at neighbours. At one spot it weighs all 64 maps and adds them up. This is the strongest cell of the map.">
      <div className="gn-row">
        <OneSum sum={sum} inputs={64} from={() => 'pool 1'} at={sweep.at} set={sweep.set} />
        <Shown name="Result" note="(56, 56)">
          <Pic data={net.conv2[row]} side={56} size={124} at={sum} label="Result, with the cell that is explained" />
        </Shown>
      </div>
      <p className="gn-eq">
        <Rescale of={sum} />
      </p>
    </Card>
  );
}
export function ThirdCard({ x, y, net, model, row, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; row: number; onClose: () => void }) {
  const sum = net.conv3Three[row];
  const sweep = useSweep(13, 420, `third-${row}`);
  return (
    <Card x={x} y={y} w={568} title={`3×3 convolution, map ${model.meta.third[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`A 3×3 filter weighs a spot and its eight neighbours in all 64 maps. The nine cells are from input map ${sum.map}. This is the strongest cell of the result.`}>
      <div className="gn-row gn-row--mid">
        <ThreeSum sum={sum} at={sweep.at} set={sweep.set} />
        <Shown name="Result" note="(56, 56)">
          <Pic data={net.conv3[row]} side={56} size={140} at={sum} label="Result, with the cell that is explained" />
        </Shown>
      </div>
      <ThreeLines sum={sum} inputs={64} />
    </Card>
  );
}

export type Tab = 'first' | 'last' | 'join' | 'off';
export const MODULE_CARD = 568;
interface Part {
  net: Net;
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  index: number;
  row: number;
}
export function ModuleCard({ x, y, tab, onTab, cut, onCut, onClose, ...p }: Part & { x: number; y: number; tab: Tab; onTab: (t: Tab) => void; cut: Cut; onCut: (c: Cut) => void; onClose: () => void }) {
  const b = p.net.modules[p.index];
  const j = LANE[p.row];
  const step = tab === 'last' ? (j === 1 || j === 2 ? 'three' : 'one') : tab === 'first' ? (j === 3 ? 'pool' : 'one') : tab;
  const n = Math.min(14, b.side);
  const sweep = useSweep({ one: 10, three: 13, pool: n * n, join: n * n, off: 1 }[step], { one: 520, three: 420, pool: 260, join: 260, off: 1000 }[step], `${p.index}-${p.row}-${tab}`);
  return (
    <Card
      x={x}
      y={y}
      w={MODULE_CARD}
      title={tab === 'off' || tab === 'join' ? `Module ${b.name}` : `Module ${b.name}, ${BRANCHES[j]} branch`}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={tab === 'off' ? undefined : sweep.toggle}
    >
      <div className="gn-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            ...(j === 0 ? [] : [{ value: 'first' as Tab, label: j === 3 ? '1. Pool' : '1. 1×1' }]),
            { value: 'last' as Tab, label: ['1×1 filter', '2. 3×3', '2. 3×3', '2. 1×1'][j] },
            { value: 'join' as Tab, label: 'Join' },
            { value: 'off' as Tab, label: 'Switch off' },
          ]}
        />
      </div>
      {step === 'one' && <OneStep {...p} sweep={sweep} first={tab === 'first'} />}
      {step === 'three' && <ThreeStep {...p} sweep={sweep} />}
      {step === 'pool' && (
        <>
          <Pool map={b.src[p.row]!} side={b.side} out={b.middle[p.row]!} kind={POOL_BRANCH} sweep={sweep} n={n} inName={`Input map ${b.one[p.row].maps[0]}`} outName="Pooled" />
          <p className="nx-card-foot">
            Here the 3 by 3 window moves one cell at a time, so the map keeps its size. All {b.in} input maps are pooled like this. A 1×1 filter then turns them into {b.out[3]} new maps.
          </p>
        </>
      )}
      {tab === 'join' && <Join {...p} sweep={sweep} n={n} />}
      {tab === 'off' && <Off {...p} cut={cut} onCut={onCut} />}
    </Card>
  );
}
type Sweep = ReturnType<typeof useSweep>;

function OneStep({ net, model, index, row, sweep, first }: Part & { sweep: Sweep; first: boolean }) {
  const b = net.modules[index];
  const j = LANE[row];
  const sum = b.one[row];
  const before = index > 0 ? net.modules[index - 1] : null;
  const name = first ? `Middle map ${b.three[row]!.map}` : `Map ${model.meta.channels[index][j][row - lanes(j)[0]]}`;
  return (
    <>
      <div className="gn-row">
        <OneSum sum={sum} inputs={b.in} from={(m) => (before ? <Chip branch={branchOf(before.out, m)} /> : 'pool 2')} at={sweep.at} set={sweep.set} />
        <Shown name={name} note={`(${b.side}, ${b.side})`}>
          <Pic data={first ? b.middle[row]! : b.maps[row]} side={b.side} size={112} at={sum} label={`${name}, with the cell that is explained`} />
        </Shown>
      </div>
      <p className="gn-eq">
        <Rescale of={sum} />
      </p>
      {first ? (
        <Saving net={net} index={index} branch={j as 1 | 2} />
      ) : (
        <p className="nx-card-foot">
          A 1×1 filter looks at one spot only and weighs all {b.in} {j === 3 ? 'pooled maps' : 'maps that come in'}. This is the strongest cell of the map. {before && <>“Made by” is the branch of module {before.name} the input came from.</>}
        </p>
      )}
    </>
  );
}

/** What the 1×1 in front of a 3×3 saves. */
function Saving({ net, index, branch }: { net: Net; index: number; branch: 1 | 2 }) {
  const b = net.modules[index];
  const s = saving(b, branch);
  const small = s.reduce + s.filter;
  return (
    <div className="gn-saving">
      <h3>Why a 1×1 first? Count the multiplications</h3>
      <span>
        3×3 on all {b.in} maps
      </span>
      <i style={{ width: 236, background: 'var(--control)' }} />
      <b>{times(s.straight)}</b>
      <span>
        1×1 to {b.mid[branch - 1]}, then 3×3
      </span>
      <i style={{ width: (236 * small) / s.straight, background: `var(--gn-${branch})` }} />
      <b>{times(small)}</b>
      <p>
        The 1×1 turns {b.in} maps into {b.mid[branch - 1]}, so the 3×3 has less to read. That is {num(s.straight / small, 1)} times less work, and both ways end with {b.out[branch]} maps.
      </p>
    </div>
  );
}

function ThreeStep({ net, model, index, row, sweep }: Part & { sweep: Sweep }) {
  const b = net.modules[index];
  const j = LANE[row];
  const sum = b.three[row]!;
  const mids = b.mid[j - 1];
  return (
    <>
      <div className="gn-row">
        <Shown name={`Middle map ${sum.map}`} note={`(${b.side}, ${b.side})`}>
          <Pic data={b.middle[row]!} side={b.side} size={130} at={{ row: sum.row - 1, col: sum.col - 1 }} win={3} label="Middle map, with the nine cells" />
        </Shown>
        <ThreeSum sum={sum} at={sweep.at} set={sweep.set} />
        <Shown name={`Map ${model.meta.channels[index][j][row - lanes(j)[0]]}`} note={`(${b.side}, ${b.side})`}>
          <Pic data={b.maps[row]} side={b.side} size={130} at={sum} label="New map, with the cell that is explained" />
        </Shown>
      </div>
      <ThreeLines sum={sum} inputs={mids} />
      {j === 2 ? (
        <p className="nx-card-foot">
          <b>Not really 5×5.</b> In the paper this branch has 5×5 filters, 25 weights per map. This model has 3×3 filters here, 9 weights per map. PyTorch's own code calls it a known bug and keeps it, because the published weights need it.
        </p>
      ) : (
        <p className="nx-card-foot">The filter weighs a spot and its eight neighbours, in all {mids} middle maps. This is the strongest cell of the map, and one of the middle maps that add most to it.</p>
      )}
    </>
  );
}

/** Joining: at one spot, the maps of all branches stand next to each other. */
function Join({ net, model, index, sweep, n }: Part & { sweep: Sweep; n: number }) {
  const paint = usePaint();
  const b = net.modules[index];
  const step = b.side / n;
  const at = { row: Math.floor(sweep.at / n) * step, col: (sweep.at % n) * step };
  const limit = useMemo(() => Math.max(...b.maps.map(maxAbs)), [b]);
  const pick = (c: Cell) => sweep.set(Math.floor(c.row / step) * n + Math.floor(c.col / step));
  let start = 0;
  return (
    <>
      <div className="gn-join">
        {BRANCHES.map((name, j) => (
          <section key={name}>
            <h3>
              <Chip branch={j} />
            </h3>
            <div className="gn-join-maps">
              {lanes(j).map((r, i) => (
                <div key={r}>
                  <Pic data={b.maps[r]} side={b.side} size={48} limit={limit} at={at} onCell={pick} label={`Map ${model.meta.channels[index][j][i]}`} />
                  <span className="gn-tile" style={paint(b.maps[r][at.row * b.side + at.col] / limit, 'signed')}>
                    {num(b.maps[r][at.row * b.side + at.col])}
                  </span>
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
      <div className="gn-stack" role="img" aria-label={`${b.total} maps: ${BRANCHES.map((name, j) => `${name} ${b.out[j]}`).join(', ')}`}>
        {b.out.map((c, j) => {
          const first = start;
          start += c;
          return (
            <div key={j} style={{ flexGrow: c }}>
              <i style={{ background: `var(--gn-${j})` }} />
              <b>{c}</b>
              <span>
                {first} to {start - 1}
              </span>
            </div>
          );
        })}
      </div>
      <p className="gn-eq">
        {b.out.join(' + ')} = <b>{b.total.toLocaleString('en')} maps</b>
      </p>
      <p className="nx-card-foot">
        Joining changes no number. The maps of the four branches are put behind each other in one pile, {index < 8 ? 'and every filter of the next module can read all of them' : 'and the last step averages all of them'}. ResNet adds values together instead. Ten of the {b.total.toLocaleString('en')} maps are drawn. The bar shows all of them, with their
        numbers in the pile.
      </p>
    </>
  );
}

function Off({ photo, model, index, cut, onCut }: Part & { cut: Cut; onCut: (c: Cut) => void }) {
  const paint = usePaint();
  const { off, classes, probs } = photo.meta;
  const { names, modules } = model.meta;
  const best = names[classes[0]];
  const run = cut && off[cut.module][cut.branch];
  const what = cut && `the ${BRANCHES[cut.branch]} branch of ${modules[cut.module].name}`;
  const kept = off.flat().filter((r) => r.best[0] === classes[0]).length;
  return (
    <>
      <div className="gn-off">
        <Choice label={`Off in ${modules[index].name}`} value={cut && cut.module === index ? String(cut.branch) : 'none'} onChange={(v) => onCut(v === 'none' ? null : { module: index, branch: +v })} options={[{ value: 'none', label: 'None' }, ...BRANCHES.map((label, j) => ({ value: String(j), label }))]} />
      </div>
      <p className="gn-verdict" role="status">
        {!run ? (
          <>
            With all branches on, GoogLeNet says <b>{best}</b>, {pct(probs[0])}.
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
      <table className="gn-runs">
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
          {BRANCHES.map((name, j) => (
            <tr key={name}>
              <th scope="row">
                <Chip branch={j} />
              </th>
              {modules.map((m, i) => {
                const r = off[i][j];
                const changed = r.best[0] !== classes[0];
                const on = cut?.module === i && cut.branch === j;
                const says = `${m.name} without ${name}: ${changed ? `now ${names[r.best[0]]}, ` : ''}${best} ${pct(r.probs[0])}`;
                return (
                  <td key={m.name}>
                    <button type="button" data-nav="" tabIndex={-1} aria-pressed={on} aria-label={says} title={says} style={paint(r.probs[0], 'share')} onClick={() => onCut(on ? null : { module: i, branch: j })}>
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
        Every cell is one real run in PyTorch with all maps of one branch set to 0. The number is the share left for {best}, in percent. A cross means another answer won. For this photo the answer stays the same in {kept} of 36 runs. The maps on the board still show the full network.
      </p>
    </>
  );
}

/** Average each map, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, index, cut, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; cut: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const last = model.meta.modules[8].out;
  const all = last.reduce((t, v) => t + v, 0);
  const shown = w.average.reduce((t, v, i) => t + v * w.weight[i], 0);
  return (
    <Card x={x} y={y} w={520} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Each of the last ${all.toLocaleString('en')} maps is averaged to one number, and every class has its own weight for it. “Made by” is the branch of module 5b.${cut ? ' This is the sum with all branches on. The bars on the right are for the run without a branch.' : ''}`}>
      <table className="gn-table gn-why">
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
                <span className="gn-mini">
                  <Pixels data={maps.subarray(i * 49, i * 49 + 49)} rows={7} cols={7} />
                </span>{' '}
                {c}
              </td>
              <td>
                <Chip branch={branchOf(last, c)} />
              </td>
              <td>{num(w.average[i], 3)}</td>
              <td>× {num(w.weight[i], 3)}</td>
              <td>{num(w.average[i] * w.weight[i], 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={4}>These ten, the largest</td>
            <td>{num(shown, 3)}</td>
          </tr>
          <tr>
            <td colSpan={4}>The other {(all - 10).toLocaleString('en')} maps</td>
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
      <p className="gn-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000
        <br />= {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}
