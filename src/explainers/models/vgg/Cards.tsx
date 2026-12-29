import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, reducedMotion, useTheme, type Scale } from '../../ui';
import { CONVS, FULLS, SIDE, mixOf, opsOf, stackOf, totals, windowOf, type ModelMeta, type Net, type PhotoMeta } from './data';

/** Which of one convolution's strongest maps are removed. `level` is a place in `remove`; level 0 is the whole network. */
export interface Cut {
  layer: number;
  level: number;
}
/** Told which cell a card is at, so the photo can show what that cell sees. */
export type Look = (layer: number, pooled: boolean, cell: Cell) => void;

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, scale, limit, at, win = 1, onCell, label }: { data: Float32Array; side: number; size: number; scale?: Scale; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  // A window may start outside the map. Only the part on the map is marked.
  const from = (v: number) => Math.max(0, v);
  const len = (v: number) => Math.min(side, v + win) - from(v);
  const share = (v: number) => `${(v / side) * 100}%`;
  return (
    <div className="nx-neuron" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} scale={scale} limit={limit} />
      {at && <span className="nx-window" style={{ left: share(from(at.col)), top: share(from(at.row)), width: share(len(at.col)), height: share(len(at.row)) }} />}
    </div>
  );
}
const usePaint = () => {
  const { dark } = useTheme();
  return (v: number, s: Scale) => {
    const c = colorOf(v, s, dark);
    return { background: css(c), color: inkOn(c) };
  };
};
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
/** Shows on the photo what the card's cell sees. */
function useLook(look: Look, layer: number, pooled: boolean, { row, col }: Cell) {
  useEffect(() => look(layer, pooled, { row, col }), [look, layer, pooled, row, col]);
}
/** The next number of a sum, with its sign as the operator. */
const plus = (v: number) => (num(v).startsWith('−') ? `− ${num(-v)}` : `+ ${num(v)}`);
const COLORS = ['Red', 'Green', 'Blue'];

function Nine({ values, limit, scale, label }: { values: ArrayLike<number>; limit: number; scale: Scale; label: string }) {
  const paint = usePaint();
  return (
    <div className="vg-nine" role="img" aria-label={`${label}: ${Array.from(values, (v) => num(v)).join(', ')}`}>
      {Array.from(values, (v, i) => (
        <i key={i} style={paint(v / limit, scale)}>
          {num(v)}
        </i>
      ))}
    </div>
  );
}

/** One filter of the first layer. It is so small that every one of its 27 products fits on the card. */
export function FirstCard({ x, y, net, row, channel, look, onClose }: { x: number; y: number; net: Net; row: number; channel: number; look: Look; onClose: () => void }) {
  const { at, choose, playing, toggle } = useStops(SIDE, 420, row);
  useLook(look, 0, false, at);
  const kernels = net.kernels[row];
  const wTop = Math.max(...kernels.map(maxAbs));
  const out = net.conv[0][row];
  const windows = net.input.map((p) => windowOf(p, SIDE, at.row, at.col));
  const products = windows.map((w, c) => w.map((v, i) => v * kernels[c][i]));
  const sums = products.map((p) => p.reduce((t, v) => t + v, 0));
  const pTop = Math.max(1, ...products.map(maxAbs));
  return (
    <Card x={x} y={y} w={690} title={`conv1, channel ${channel}: a 3×3 filter on three colours`} onClose={onClose} playing={playing} onPlay={toggle} foot="The filter is 3 by 3, the smallest size that still has a middle, a left, a right, an up and a down. It moves one pixel at a time. Point at the result to choose a place.">
      <div className="vg-row">
        <div className="vg-first">
          <span />
          <span className="vg-cap">9 pixels</span>
          <span />
          <span className="vg-cap">9 weights</span>
          <span />
          <span className="vg-cap">9 products</span>
          <span className="vg-cap">Sum</span>
          {COLORS.map((name, c) => (
            <div key={name} className="vg-first-row">
              <b>{name}</b>
              <Nine values={windows[c]} limit={2.7} scale="signed" label={`${name} pixels`} />
              <span>×</span>
              <Nine values={kernels[c]} limit={wTop} scale="weight" label={`${name} weights`} />
              <span>=</span>
              <Nine values={products[c]} limit={pTop} scale="signed" label={`${name} products`} />
              <span className="xp-num">{num(sums[c])}</span>
            </div>
          ))}
        </div>
        <div className="vg-col">
          <span className="vg-cap">
            <b>Result</b> (224, 224)
          </span>
          <Pic data={out} side={SIDE} size={168} at={at} onCell={choose} label="Output" />
        </div>
      </div>
      <p className="vg-eq">
        {num(sums[0])} {plus(sums[1])} {plus(sums[2])} {plus(net.bias[0][row])} (bias) = <b>{num(out[at.row * SIDE + at.col])}</b>
      </p>
    </Card>
  );
}

/** A later filter reads every map of the layer before. The four that add most are shown, the others as one map. */
export function MixCard({ x, y, w, net, photo, layer, row, channel, look, onClose }: { x: number; y: number; w: number; net: Net; photo: Pack<PhotoMeta>; layer: number; row: number; channel: number; look: Look; onClose: () => void }) {
  const l = CONVS[layer];
  const paint = usePaint();
  const mix = useMemo(() => mixOf(net, photo, layer, row), [net, photo, layer, row]);
  const [pick, setPick] = useState(0);
  const { at, choose, playing, toggle } = useStops(l.side, 420, `${photo.meta.classes[0]}-${layer}-${row}`);
  useLook(look, layer, false, at);
  const k = at.row * l.side + at.col;
  const out = net.conv[layer][row];
  const limit = Math.max(...mix.parts.map(maxAbs), maxAbs(mix.rest), maxAbs(out));
  const inTop = Math.max(...mix.maps.map(maxAbs));
  const wTop = Math.max(...mix.kernels.map(maxAbs));
  const values = windowOf(mix.maps[pick], l.side, at.row, at.col);
  const start = { row: at.row - 1, col: at.col - 1 };
  const four = mix.parts.map((p) => p[k]);
  return (
    <Card x={x} y={y} w={w} title={`${l.name}, channel ${channel}: one filter reads all ${l.from} maps`} onClose={onClose} playing={playing} onPlay={toggle} foot="Choose a row to see its 9 products. These four input maps add most for this photo. The box on the photo shows how far back this one cell can see.">
      <div className="vg-mix">
        <div>
          <div className="vg-mix-row vg-cap">
            <span>Input map</span>
            <span />
            <span>Weights</span>
            <span />
            <span>Adds</span>
            <span>Here</span>
          </div>
          {mix.from.map((f, i) => (
            <button key={f} type="button" className="vg-mix-row" aria-pressed={pick === i} aria-label={`Input map ${f}, adds ${num(four[i])}`} onClick={() => setPick(i)}>
              <span className="vg-mix-map">
                <Pic data={mix.maps[i]} side={l.side} size={46} limit={inTop} at={start} win={3} label={`Input map ${f}`} />
                <small>{f}</small>
              </span>
              <span>∗</span>
              <Pic data={mix.kernels[i]} side={3} size={30} scale="weight" limit={wTop} label="Weights" />
              <span>=</span>
              <Pic data={mix.parts[i]} side={l.side} size={46} limit={limit} at={at} label="What this map adds" />
              <span className="xp-num">{num(four[i])}</span>
            </button>
          ))}
          <div className="vg-mix-row">
            <span className="vg-mix-rest">The other {l.from - four.length} maps together</span>
            <Pic data={mix.rest} side={l.side} size={46} limit={limit} at={at} label="What all other maps add" />
            <span className="xp-num">{num(mix.rest[k])}</span>
          </div>
        </div>
        <div className="vg-col">
          <span className="vg-cap">
            <b>Map {mix.from[pick]}, 3×3 window</b>
            <br />
            value, then × weight
          </span>
          <div className="vg-kernel">
            {values.map((v, i) => (
              <span key={i}>
                <i style={paint(v / inTop, 'signed')}>{num(v)}</i>
                <i style={paint(mix.kernels[pick][i] / wTop, 'weight')}>×{num(mix.kernels[pick][i])}</i>
              </span>
            ))}
          </div>
          <span className="vg-cap">
            9 products add up to <span className="xp-num">{num(four[pick])}</span>
          </span>
          <Pic data={out} side={l.side} size={132} limit={limit} at={at} onCell={choose} label="Output" />
          <span className="vg-cap">
            <b>Result</b> ({l.side}, {l.side})
          </span>
        </div>
      </div>
      <p className="vg-eq">
        {num(four.reduce((t, v) => t + v, 0))} {plus(mix.rest[k])} {plus(net.bias[layer][row])} (bias) = <b>{num(out[k])}</b>
      </p>
    </Card>
  );
}

export function ReluCard({ x, y, net, layer, row, look, onClose }: { x: number; y: number; net: Net; layer: number; row: number; look: Look; onClose: () => void }) {
  const { side } = CONVS[layer];
  const { at, choose, playing, toggle } = useStops(side, 420, `${layer}-${row}`);
  useLook(look, layer, false, at);
  const [a, b] = [net.conv[layer][row], net.relu[layer][row]];
  const k = at.row * side + at.col;
  const top = maxAbs(a);
  const off = b.filter((v) => v === 0).length / b.length;
  return (
    <Card x={x} y={y} w={540} title="ReLU: drop what is below 0" onClose={onClose} playing={playing} onPlay={toggle} foot={`In this map ${off === 1 ? 'every value' : `${pct(off)} of the values`} became 0. ReLU follows every convolution, so more small layers also means more of these bends. Without them, a stack of convolutions would act like one single filter.`}>
      <div className="vg-row">
        <div className="vg-col">
          <span className="vg-cap">
            <b>Before</b> ({side}, {side})
          </span>
          <Pic data={a} side={side} size={170} limit={top} at={at} onCell={choose} label="Before" />
        </div>
        <div className="vg-eq" style={{ margin: 0 }}>
          max(0, {num(a[k])})
          <br />= <b>{num(b[k])}</b>
        </div>
        <div className="vg-col">
          <span className="vg-cap">
            <b>After</b> ({side}, {side})
          </span>
          <Pic data={b} side={side} size={170} limit={top} at={at} onCell={choose} label="After" />
        </div>
      </div>
    </Card>
  );
}

export function PoolCard({ x, y, net, layer, row, look, onClose }: { x: number; y: number; net: Net; layer: number; row: number; look: Look; onClose: () => void }) {
  const paint = usePaint();
  const { side } = CONVS[layer];
  const n = CONVS[layer].pooled!;
  const { at, choose, playing, toggle } = useStops(n, 420, `${layer}-${row}`);
  useLook(look, layer, true, at);
  const [a, b] = [net.relu[layer][row], net.pool[layer]![row]];
  const top = maxAbs(a);
  const cells = [0, 1, 2, 3].map((i) => a[(at.row * 2 + (i >> 1)) * side + at.col * 2 + (i % 2)]);
  const max = Math.max(...cells);
  return (
    <Card x={x} y={y} w={560} title="Max pooling: half the width, half the height" onClose={onClose} playing={playing} onPlay={toggle} foot="Of every 2 by 2 square only the largest number is kept. After it, one step on the map is twice as many pixels on the photo, so every later layer sees further.">
      <div className="vg-row">
        <div className="vg-col">
          <span className="vg-cap">
            <b>Input</b> ({side}, {side})
          </span>
          <Pic data={a} side={side} size={180} limit={top} at={{ row: at.row * 2, col: at.col * 2 }} win={2} onCell={(c) => choose({ row: c.row >> 1, col: c.col >> 1 })} label="Input" />
        </div>
        <div className="vg-col">
          <div className="vg-four">
            {cells.map((v, i) => (
              <span key={i} data-max={(v === max && max > 0) || undefined} style={paint(v / top, 'signed')}>
                {num(v)}
              </span>
            ))}
          </div>
          <span className="vg-eq" style={{ margin: 0 }}>
            max = <b>{num(b[at.row * n + at.col])}</b>
          </span>
        </div>
        <div className="vg-col">
          <span className="vg-cap">
            <b>Output</b> ({n}, {n})
          </span>
          <Pic data={b} side={n} size={180} limit={top} at={at} onCell={choose} label="Output" />
        </div>
      </div>
    </Card>
  );
}

/** One fully connected neuron: every input times its own weight, all added up. */
export function UnitCard({ x, y, w, model, photo, layer, row, onClose }: { x: number; y: number; w: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; layer: number; row: number; onClose: () => void }) {
  const u = photo.meta.neurons[layer][row];
  const l = FULLS[layer];
  const sum = totals(u);
  const sweep = useSweep(sum.length, 700, `${photo.meta.classes[0]}-${layer}-${row}`);
  const adds = [...u.value.map((v, i) => v * u.weight[i]), u.rest, u.bias];
  const top = maxAbs(adds);
  const { dark } = useTheme();
  const place = (n: number) => (layer === 0 ? `map ${Math.floor(n / 49)} (${Math.floor((n % 49) / 7)}, ${n % 7})` : `${FULLS[layer - 1].name} neuron ${n}`);
  const names = [...u.from.map(place), `the other ${(l.from - u.from.length).toLocaleString('en')} inputs`, 'bias'];
  const title = layer === 2 ? `Score for “${model.meta.names[u.index]}”` : `${l.name}, neuron ${u.index}`;
  return (
    <Card
      x={x}
      y={y}
      w={w}
      title={title}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={
        layer === 0
          ? 'The 512 maps of 7 by 7 become one list of 25,088 numbers, and this neuron has its own weight for each. With 4,096 such neurons, this layer alone needs 102.8 million weights. The brackets give row and column.'
          : layer === 1
            ? 'This neuron has its own weight for each of the 4,096 neurons before it.'
            : 'The last layer has one neuron per answer. It has no ReLU, so a score may be negative.'
      }
    >
      <table className="vg-why">
        <thead>
          <tr>
            <th scope="col">Input</th>
            <th scope="col">Value</th>
            <th scope="col">Weight</th>
            <th scope="col">Adds</th>
            <th scope="col">
              <span className="vg-hide">Size</span>
            </th>
            <th scope="col">Sum so far</th>
          </tr>
        </thead>
        <tbody>
          {adds.map((v, i) => (
            <tr key={i} data-on={i === sweep.at || undefined} data-wait={i > sweep.at || undefined}>
              <td>{names[i]}</td>
              <td>{i < u.value.length && num(u.value[i])}</td>
              <td>{i < u.value.length && `× ${num(u.weight[i], 3)}`}</td>
              <td>{num(v)}</td>
              <td className="vg-side">
                <i style={{ width: `${(Math.abs(v) / top) * 50}%`, [v < 0 ? 'right' : 'left']: '50%', background: css(colorOf(v < 0 ? -0.8 : 0.8, 'signed', dark)) }} />
              </td>
              <td>{i <= sweep.at && num(sum[i])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vg-eq">
        {layer === 2 ? (
          <>
            score = <b>{num(u.score)}</b>
          </>
        ) : (
          <>
            ReLU: max(0, {num(u.score)}) = <b>{num(Math.max(0, u.score))}</b>
          </>
        )}
      </p>
    </Card>
  );
}

/** Scores to shares: raise e to each score, then divide by the total of all 1,000. */
export function SoftmaxCard({ x, y, w, model, photo, index, onClose }: { x: number; y: number; w: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; onClose: () => void }) {
  const { neurons, probs, expSum } = photo.meta;
  const units = neurons[2];
  const { dark } = useTheme();
  const powers = units.map((u) => Math.exp(u.score));
  const rest = expSum - powers.reduce((t, v) => t + v, 0);
  // Powers of e get long, so all of them are shown in the same unit.
  const [unit, word] = expSum > 1e10 ? [1e9, 'billions'] : expSum > 1e7 ? [1e6, 'millions'] : expSum > 1e4 ? [1e3, 'thousands'] : [1, ''];
  const big = (v: number) => (v / unit > 0 && v / unit < 0.001 ? '< 0.001' : num(v / unit, 3));
  const bar = (v: number) => <i style={{ left: 0, width: `${Math.max(0.6, v * 100)}%`, background: css(colorOf(0.8, 'share', dark)) }} />;
  return (
    <Card x={x} y={y} w={w} title="Softmax: from scores to shares" onClose={onClose} foot="Raising e to a score makes every number positive and pulls the best ones far ahead. Dividing by the total makes all 1,000 shares add up to 100%.">
      <table className="vg-why">
        <thead>
          <tr>
            <th scope="col">Answer</th>
            <th scope="col">Score</th>
            <th scope="col">
              e<sup>score</sup>
              {word && `, ${word}`}
            </th>
            <th scope="col">
              <span className="vg-hide">Size</span>
            </th>
            <th scope="col">Share</th>
          </tr>
        </thead>
        <tbody>
          {units.map((u, i) => (
            <tr key={u.index} data-on={i === index || undefined}>
              <td>{model.meta.names[u.index]}</td>
              <td>{num(u.score)}</td>
              <td>{big(powers[i])}</td>
              <td className="vg-side">{bar(probs[i])}</td>
              <td>{pct(probs[i])}</td>
            </tr>
          ))}
          <tr>
            <td>the other 990</td>
            <td />
            <td>{big(rest)}</td>
            <td className="vg-side">{bar(rest / expSum)}</td>
            <td>{pct(rest / expSum)}</td>
          </tr>
          <tr data-sum="">
            <td>all 1,000</td>
            <td />
            <td>{big(expSum)}</td>
            <td />
            <td>100%</td>
          </tr>
        </tbody>
      </table>
      <p className="vg-eq">
        {big(powers[index])} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}

const MAPS = 512;
/** Two or three small filters in a row reach as far as one big one, with fewer weights. */
export function StackCard({ x, y, w, onClose }: { x: number; y: number; w: number; onClose: () => void }) {
  const [layers, setLayers] = useState(2);
  const { reach, small, big } = stackOf(layers, MAPS);
  const step = useSweep(layers + 1, 1100, layers);
  const C = 15;
  const G = 46;
  const mid = 56;
  /** Grids from the input to the last layer, each as wide as what the marked cell needs from it. */
  const sizes = Array.from({ length: layers + 1 }, (_, i) => reach - 2 * i);
  const xs = sizes.map((_, i) => sizes.slice(0, i).reduce((t, s) => t + s * C + G, 0));
  const grid = (s: number, gx: number, on: boolean, key: string) => (
    <g key={key} className="vg-grid" data-on={on || undefined}>
      {Array.from({ length: s * s }, (_, i) => (
        <rect key={i} x={gx + (i % s) * C + 0.5} y={mid - (s * C) / 2 + Math.floor(i / s) * C + 0.5} width={C - 1} height={C - 1} />
      ))}
    </g>
  );
  // From the edges of what one cell needs to the cell itself.
  const cone = (x1: number, s1: number, x2: number, s2: number, on: boolean, key: string) => (
    <g key={key} className="vg-cone" data-on={on || undefined}>
      <path d={`M${x1 + s1 * C} ${mid - (s1 * C) / 2}L${x2} ${mid - (s2 * C) / 2}M${x1 + s1 * C} ${mid + (s1 * C) / 2}L${x2} ${mid + (s2 * C) / 2}`} />
    </g>
  );
  return (
    <Card x={x} y={y} w={w} title="Small filters, stacked, see just as far" onClose={onClose} playing={step.playing} onPlay={step.toggle} foot={`Counted for layers with 512 maps in and 512 maps out, without biases. ${layers === 2 ? 'conv7 and conv8 are exactly such a pair.' : 'VGG11 has only pairs. The last block of VGG16 has three such layers.'}`}>
      <Choice label="3×3 layers in a row" value={layers} onChange={setLayers} options={[2, 3].map((n) => ({ value: n, label: n === 2 ? 'Two' : 'Three' }))} />
      <div className="vg-stack">
        <div>
          <b>{layers === 2 ? 'Two' : 'Three'} 3×3 layers</b>
          <svg width={xs[layers] + C} height={mid * 2 + 4} role="img" aria-label={`One cell after ${layers} layers of 3 by 3 depends on ${reach} by ${reach} cells of the input`}>
            {/* From the last cell back to the input, one layer per step. */}
            {sizes.map((s, i) => i < layers && cone(xs[i], s, xs[i + 1], sizes[i + 1], step.at >= layers - i, `c${i}`))}
            {sizes.map((s, i) => grid(s, xs[i], step.at >= layers - i, `g${i}`))}
          </svg>
          <small>
            One cell at the end uses {reach}×{reach} cells of the input.
          </small>
        </div>
        <div>
          <b>
            One {reach}×{reach} layer
          </b>
          <svg width={reach * C + G + C} height={mid * 2 + 4} role="img" aria-label={`One ${reach} by ${reach} filter`}>
            {cone(0, reach, reach * C + G, 1, true, 'c')}
            {grid(reach, 0, true, 'a')}
            {grid(1, reach * C + G, true, 'b')}
          </svg>
          <small>The same cells, in one step.</small>
        </div>
      </div>
      <table className="vg-why">
        <thead>
          <tr>
            <th scope="col">Sum</th>
            <th scope="col">Weights</th>
            <th scope="col">
              <span className="vg-hide">Size</span>
            </th>
            <th scope="col">ReLUs</th>
          </tr>
        </thead>
        <tbody>
          {(
            [
              [`${layers} × (3 × 3 × 512 × 512)`, small, layers],
              [`${reach} × ${reach} × 512 × 512`, big, 1],
            ] as const
          ).map(([sum, v, bends]) => (
            <tr key={sum}>
              <td>{sum}</td>
              <td>{v.toLocaleString('en')}</td>
              <td className="vg-side">
                <i style={{ left: 0, width: `${(v / big) * 100}%`, background: 'var(--vg-weight)' }} />
              </td>
              <td>{bends}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vg-verdict">
        {Math.round((1 - small / big) * 100)}% fewer weights for the same view, and {layers} bends instead of 1.
      </p>
    </Card>
  );
}

export const count = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} billion` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} million` : n >= 1e3 ? `${Math.round(n / 1e3)} thousand` : `${n}`);

/** Weights against work: the layers with the most weights do the least multiplying. */
export function WeightsCard({ x, y, w, model, onClose }: { x: number; y: number; w: number; model: Pack<ModelMeta>; onClose: () => void }) {
  const { layers, total } = model.meta;
  const ops = layers.map((l, i) => opsOf(i, l.weights));
  const sum = (a: number[]) => a.reduce((t, v) => t + v, 0);
  const all = { weights: sum(layers.map((l) => l.weights)), ops: sum(ops) };
  const bar = (v: number, color: string) => <i style={{ left: 0, width: `${Math.max(0.6, v * 100)}%`, background: color }} />;
  const convs = { weights: sum(layers.slice(0, 8).map((l) => l.weights)) / all.weights, ops: sum(ops.slice(0, 8)) / all.ops };
  return (
    <Card x={x} y={y} w={w} title={`Where the ${Math.round(total / 1e6)} million weights sit`} onClose={onClose} foot="A convolution uses its few weights again at every place of the map. A fully connected layer uses each weight once. Biases are left out of this table.">
      <table className="vg-why">
        <thead>
          <tr>
            <th scope="col">Layer</th>
            <th scope="col">Weights</th>
            <th scope="col">
              <span className="vg-hide">Share of weights</span>
            </th>
            <th scope="col">Multiplications</th>
            <th scope="col">
              <span className="vg-hide">Share of multiplications</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {layers.map((l, i) => (
            <tr key={i} data-on={i === 8 || undefined}>
              <td>{(CONVS[i] ?? FULLS[i - 8]).name}</td>
              <td>{count(l.weights)}</td>
              <td className="vg-side">{bar(l.weights / all.weights, 'var(--vg-weight)')}</td>
              <td>{count(ops[i])}</td>
              <td className="vg-side">{bar(ops[i] / all.ops, 'var(--soft)')}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vg-verdict">
        The 8 convolutions hold {pct(convs.weights)} of the weights and do {pct(convs.ops)} of the multiplying.
      </p>
    </Card>
  );
}

/** The experiment: set the strongest maps of one convolution to 0 and run the real network again. */
export function RemoveCard({ x, y, w, model, cut, onCut, verdict, onClose }: { x: number; y: number; w: number; model: Pack<ModelMeta>; cut: Cut; onCut: (c: Cut) => void; verdict: string; onClose: () => void }) {
  const { remove, stay, photos } = model.meta;
  const paint = usePaint();
  return (
    <Card x={x} y={y} w={w} title="Take away a layer's strongest maps" onClose={onClose} foot="Strongest means the largest average after ReLU, for each photo. PyTorch set those maps to 0 and ran the rest of the network again. Only the answers on the right change here. Later maps on the board still show the full network. Five photos are a demonstration, not a test score.">
      <p className="vg-ask">On how many of the {photos.length} photos does the first answer stay the same? Choose a box to try it.</p>
      <table className="vg-try">
        <thead>
          <tr>
            <th scope="col">Removed</th>
            {CONVS.map((l) => (
              <th key={l.name} scope="col">
                {l.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {remove.map(
            (share, level) =>
              level > 0 && (
                <tr key={share}>
                  <th scope="row">{Math.round(share * 100)}%</th>
                  {CONVS.map((l, layer) => {
                    const n = stay[layer][level];
                    const on = cut.level === level && cut.layer === layer;
                    return (
                      <td key={l.name}>
                        <button type="button" style={paint(n / photos.length, 'share')} aria-pressed={on} aria-label={`Remove ${Math.round(share * 100)}% of the maps of ${l.name}. ${n} of ${photos.length} photos keep their answer.`} onClick={() => onCut({ layer, level: on ? 0 : level })}>
                          {n}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ),
          )}
        </tbody>
      </table>
      <p className="vg-verdict" role="status">
        {verdict}
      </p>
    </Card>
  );
}
