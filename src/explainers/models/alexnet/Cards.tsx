import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, reducedMotion, useTheme, type Scale } from '../../ui';
import { CONVS, FULLS, mixOf, totals, windowOf, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, scale, limit, at, win, onCell, label }: { data: Float32Array; side: number; size: number; scale?: Scale; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  // A window may start outside the map. Only the part on the map is marked.
  const from = (v: number) => Math.max(0, v);
  const len = (v: number) => Math.min(side, v + (win ?? 1)) - from(v);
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
/** Stops of a sweep over a square map: every `step`th cell, so one pass stays short. */
function useStops(side: number, ms: number, restartOn: unknown) {
  const step = side > 40 ? 5 : side > 20 ? 3 : 1;
  const n = Math.ceil(side / step);
  const sweep = useSweep(n * n, ms, restartOn);
  // With reduced motion a sweep rests on its last stop. Count from the middle then, so the resting window is not in a corner.
  const turn = reducedMotion() ? Math.floor((n * n) / 2) + 1 : 0;
  const stop = (sweep.at + turn) % (n * n);
  const at = { row: Math.floor(stop / n) * step, col: (stop % n) * step };
  const choose = (c: Cell, of: number) => {
    const f = (v: number) => Math.min(n - 1, Math.floor(((v + 0.5) / of) * n));
    sweep.set((f(c.row) * n + f(c.col) - turn + n * n) % (n * n));
  };
  return { ...sweep, at, choose };
}
/** The next number of a sum, with its sign as the operator. */
const plus = (v: number) => (num(v).startsWith('−') ? `− ${num(-v)}` : `+ ${num(v)}`);
const COLORS = ['red', 'green', 'blue'];

/** One colour of the photo times one 11 by 11 kernel, sliding 4 pixels at a time. */
export function FirstCard({ x, y, w, net, row, channel, color, onClose }: { x: number; y: number; w: number; net: Net; row: number; channel: number; color: number; onClose: () => void }) {
  const l = CONVS[0];
  const { at, choose, playing, toggle } = useStops(l.side, 170, `${row}-${color}`);
  const [over, setOver] = useState<number | null>(null);
  const plane = net.input[color];
  const kernel = net.kernels[row * 3 + color];
  const part = net.parts[row][color];
  const pixels = Float32Array.from(windowOf(plane, 224, l, at.row, at.col));
  const products = pixels.map((v, i) => v * kernel[i]);
  const strongest = products.reduce((b, v, i) => (Math.abs(v) > Math.abs(products[b]) ? i : b), 0);
  const cell = over ?? strongest;
  const mark = { row: Math.floor(cell / 11), col: cell % 11 };
  const pic = 150;
  const grid = 143;
  const hover = (c: Cell) => setOver(c.row * 11 + c.col);
  return (
    <Card x={x} y={y} w={w} title={`conv1, channel ${channel}: an 11×11 filter, moving 4 pixels at a time`} onClose={onClose} playing={playing} onPlay={toggle} foot="Point at the photo to move the window, or at a square of the window to see its product. Outside the photo counts as 0.">
      <div className="ax-row">
        <div className="ax-col">
          <span className="ax-cap">
            <b>Photo, {COLORS[color]}</b> (224, 224)
          </span>
          <Pic data={plane} side={224} size={pic} at={{ row: at.row * 4 - 2, col: at.col * 4 - 2 }} win={11} onCell={(c) => choose(c, 224)} label="Input" />
        </div>
        <div className="ax-row ax-row--tight" onPointerLeave={() => setOver(null)}>
          <div className="ax-col">
            <span className="ax-cap">
              <b>Window</b>
            </span>
            <Pic data={pixels} side={11} size={grid} limit={2.7} at={mark} onCell={hover} label="The 121 pixels in the window" />
          </div>
          <b className="ax-op">×</b>
          <div className="ax-col">
            <span className="ax-cap">
              <b>Filter</b>
            </span>
            <Pic data={kernel} side={11} size={grid} scale="weight" at={mark} onCell={hover} label="The 121 weights of the filter" />
          </div>
          <b className="ax-op">=</b>
          <div className="ax-col">
            <span className="ax-cap">
              <b>Products</b>
            </span>
            <Pic data={products} side={11} size={grid} limit={2.7 * maxAbs(kernel)} at={mark} onCell={hover} label="The 121 products" />
          </div>
        </div>
        <div className="ax-col">
          <span className="ax-cap">
            <b>Result</b> (55, 55)
          </span>
          <Pic data={part} side={55} size={pic} at={at} onCell={(c) => choose(c, 55)} label="Output" />
        </div>
      </div>
      <p className="ax-eq">
        marked square: {num(pixels[cell])} × {num(kernel[cell], 3)} = {num(products[cell], 3)}
        <br />
        121 products added up = <b>{num(part[at.row * 55 + at.col], 3)}</b>
      </p>
    </Card>
  );
}

/** A later filter reads every map of the layer before. The five that add most are shown, the others as one map. */
export function MixCard({ x, y, w, net, photo, layer, row, channel, onClose }: { x: number; y: number; w: number; net: Net; photo: Pack<PhotoMeta>; layer: number; row: number; channel: number; onClose: () => void }) {
  const l = CONVS[layer];
  const paint = usePaint();
  const mix = useMemo(() => mixOf(photo, layer, row), [photo, layer, row]);
  const [pick, setPick] = useState(0);
  const { at, choose, playing, toggle } = useStops(l.side, 300, `${photo.meta.classes[0]}-${layer}-${row}`);
  const k = at.row * l.side + at.col;
  const out = net.conv[layer][row];
  const limit = Math.max(...mix.parts.map(maxAbs), maxAbs(mix.rest), maxAbs(out));
  const inTop = Math.max(...mix.maps.map(maxAbs));
  const wTop = Math.max(...mix.kernels.map(maxAbs));
  const values = windowOf(mix.maps[pick], mix.side, l, at.row, at.col);
  const start = { row: at.row - l.pad, col: at.col - l.pad };
  const five = mix.parts.map((p) => p[k]);
  return (
    <Card x={x} y={y} w={w} title={`${l.name}, channel ${channel}: one filter reads all ${l.from} maps`} onClose={onClose} playing={playing} onPlay={toggle} foot={`Choose a row to see its ${l.size * l.size} products on the right. These five input maps add most for this photo.`}>
      <div className="ax-mix">
        <div>
          <div className="ax-mix-row ax-cap">
            <span>Input map</span>
            <span />
            <span>Weights</span>
            <span />
            <span>Adds</span>
            <span>Here</span>
          </div>
          {mix.from.map((f, i) => (
            <button key={f} type="button" className="ax-mix-row" aria-pressed={pick === i} aria-label={`Input map ${f}, adds ${num(five[i])}`} onClick={() => setPick(i)}>
              <span className="ax-mix-map">
                <Pic data={mix.maps[i]} side={mix.side} size={44} limit={inTop} at={start} win={l.size} label={`Input map ${f}`} />
                <small>{f}</small>
              </span>
              <span>∗</span>
              <Pic data={mix.kernels[i]} side={l.size} size={30} scale="weight" limit={wTop} label="Weights" />
              <span>=</span>
              <Pic data={mix.parts[i]} side={l.side} size={44} limit={limit} at={at} label="What this map adds" />
              <span className="xp-num">{num(five[i])}</span>
            </button>
          ))}
          <div className="ax-mix-row">
            <span className="ax-mix-rest">The other {l.from - five.length} maps together</span>
            <Pic data={mix.rest} side={l.side} size={44} limit={limit} at={at} label="What all other maps add" />
            <span className="xp-num">{num(mix.rest[k])}</span>
          </div>
        </div>
        <div className="ax-col">
          <span className="ax-cap">
            <b>
              Map {mix.from[pick]}, {l.size}×{l.size} window
            </b>
            <br />
            value, then × weight
          </span>
          <div className="ax-kernel" style={{ gridTemplateColumns: `repeat(${l.size}, ${l.size === 5 ? 42 : 56}px)` }}>
            {values.map((v, i) => (
              <span key={i}>
                <i style={paint(v / inTop, 'signed')}>{num(v, l.size === 5 ? 1 : 2)}</i>
                <i style={paint(mix.kernels[pick][i] / wTop, 'weight')}>×{num(mix.kernels[pick][i])}</i>
              </span>
            ))}
          </div>
          <span className="ax-cap">
            {l.size * l.size} products add up to <span className="xp-num">{num(five[pick])}</span>
          </span>
          <Pic data={out} side={l.side} size={130} limit={limit} at={at} onCell={(c) => choose(c, l.side)} label="Output" />
          <span className="ax-cap">
            <b>Result</b> ({l.side}, {l.side})
          </span>
        </div>
      </div>
      <p className="ax-eq">
        {num(five.reduce((t, v) => t + v, 0))} {plus(mix.rest[k])} {plus(net.bias[layer][row])} (bias) = <b>{num(out[k])}</b>
      </p>
    </Card>
  );
}

export function ReluCard({ x, y, net, layer, row, onClose }: { x: number; y: number; net: Net; layer: number; row: number; onClose: () => void }) {
  const { side } = CONVS[layer];
  const { at, choose, playing, toggle } = useStops(side, 260, `${layer}-${row}`);
  const [a, b] = [net.conv[layer][row], net.relu[layer][row]];
  const k = at.row * side + at.col;
  const top = maxAbs(a);
  const off = b.filter((v) => v === 0).length / b.length;
  return (
    <Card x={x} y={y} w={560} title="ReLU: drop what is below 0" onClose={onClose} playing={playing} onPlay={toggle} foot={`In this map ${pct(off)} of the values became 0. Point at a picture to choose a value.`}>
      <div className="ax-row">
        <div className="ax-col">
          <span className="ax-cap">
            <b>Before</b> ({side}, {side})
          </span>
          <Pic data={a} side={side} size={180} limit={top} at={at} onCell={(c) => choose(c, side)} label="Before" />
        </div>
        <div className="ax-eq" style={{ margin: 0 }}>
          max(0, {num(a[k])})
          <br />= <b>{num(b[k])}</b>
        </div>
        <div className="ax-col">
          <span className="ax-cap">
            <b>After</b> ({side}, {side})
          </span>
          <Pic data={b} side={side} size={180} limit={top} at={at} onCell={(c) => choose(c, side)} label="After" />
        </div>
      </div>
    </Card>
  );
}

export function PoolCard({ x, y, net, layer, row, onClose }: { x: number; y: number; net: Net; layer: number; row: number; onClose: () => void }) {
  const paint = usePaint();
  const { side } = CONVS[layer];
  const n = CONVS[layer].pooled!;
  const { at, choose, playing, toggle } = useStops(n, 320, `${layer}-${row}`);
  const [a, b] = [net.relu[layer][row], net.pool[layer]![row]];
  const top = maxAbs(a);
  const cells = windowOf(a, side, { size: 3, stride: 2, pad: 0 }, at.row, at.col);
  const max = Math.max(...cells);
  return (
    <Card x={x} y={y} w={580} title="Max pooling" onClose={onClose} playing={playing} onPlay={toggle} foot="Of every 3 by 3 window only the largest number is kept. The window moves 2 cells at a time, so neighbouring windows share a line of cells. The 2012 paper found that this overlap helped a little.">
      <div className="ax-row">
        <div className="ax-col">
          <span className="ax-cap">
            <b>Input</b> ({side}, {side})
          </span>
          <Pic data={a} side={side} size={180} at={{ row: at.row * 2, col: at.col * 2 }} win={3} onCell={(c) => choose({ row: Math.min(n - 1, c.row >> 1), col: Math.min(n - 1, c.col >> 1) }, n)} label="Input" />
        </div>
        <div className="ax-col">
          <div className="ax-three">
            {cells.map((v, i) => (
              <span key={i} data-max={(v === max && max > 0) || undefined} style={paint(v / top, 'signed')}>
                {num(v)}
              </span>
            ))}
          </div>
          <span className="ax-eq" style={{ margin: 0 }}>
            max = <b>{num(b[at.row * n + at.col])}</b>
          </span>
        </div>
        <div className="ax-col">
          <span className="ax-cap">
            <b>Output</b> ({n}, {n})
          </span>
          <Pic data={b} side={n} size={180} limit={top} at={at} onCell={(c) => choose(c, n)} label="Output" />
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
  const place = (n: number) => (layer === 0 ? `map ${Math.floor(n / 36)} (${Math.floor((n % 36) / 6)}, ${n % 6})` : `${FULLS[layer - 1].name} neuron ${n}`);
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
          ? 'The 256 maps of 6 by 6 are laid out as one long list. This neuron has its own weight for each of the 9,216 places. The brackets give row and column.'
          : layer === 1
            ? 'This neuron has its own weight for each of the 4,096 neurons before it.'
            : 'The last layer has one neuron per answer. It has no ReLU, so a score may be negative.'
      }
    >
      <table className="ax-why">
        <thead>
          <tr>
            <th scope="col">Input</th>
            <th scope="col">Value</th>
            <th scope="col">Weight</th>
            <th scope="col">Adds</th>
            <th scope="col">
              <span className="ax-hide">Size</span>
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
              <td className="ax-side">
                <i style={{ width: `${(Math.abs(v) / top) * 50}%`, [v < 0 ? 'right' : 'left']: '50%', background: css(colorOf(v < 0 ? -0.8 : 0.8, 'signed', dark)) }} />
              </td>
              <td>{i <= sweep.at && num(sum[i])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="ax-eq">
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
      <table className="ax-why">
        <thead>
          <tr>
            <th scope="col">Answer</th>
            <th scope="col">Score</th>
            <th scope="col">
              e<sup>score</sup>
              {word && `, ${word}`}
            </th>
            <th scope="col">
              <span className="ax-hide">Size</span>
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
              <td className="ax-side">{bar(probs[i])}</td>
              <td>{pct(probs[i])}</td>
            </tr>
          ))}
          <tr>
            <td>the other 990</td>
            <td />
            <td>{big(rest)}</td>
            <td className="ax-side">{bar(rest / expSum)}</td>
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
      <p className="ax-eq">
        {big(powers[index])} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}

const share = (v: number) => `${Math.round(v * 100)}%`;
export const count = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} million` : n >= 1e3 ? `${Math.round(n / 1e3)} thousand` : `${n}`);

/** The experiment: keep only the largest weights of one group of layers and run the real network again. */
export function WeightsCard({ x, y, w, model, cut, onCut, verdict, onClose }: { x: number; y: number; w: number; model: Pack<ModelMeta>; cut: Cut; onCut: (c: Cut) => void; verdict: string; onClose: () => void }) {
  const { layers, keep, kept, stay, photos } = model.meta;
  const all = { conv: layers.slice(0, 5), full: layers.slice(5) };
  const sum = (g: Cut['group']) => all[g].reduce((t, l) => t + l.weights, 0);
  return (
    <Card x={x} y={y} w={w} title="Where the 61 million weights sit" onClose={onClose} foot="The smallest weights of each chosen layer were set to 0 in PyTorch, with no training afterwards, and the network ran again. Only the answers on the right change here. The maps and strips still show the full network. Five photos are a demonstration, not a test score.">
      <div className="ax-cut">
        <Choice
          label="Cut weights in"
          value={cut.group}
          onChange={(group) => onCut({ ...cut, group })}
          options={[
            { value: 'full', label: '3 fully connected layers' },
            { value: 'conv', label: '5 convolutions' },
          ]}
        />
        <Choice label="Keep the largest" value={cut.level} onChange={(level) => onCut({ ...cut, level })} options={keep.map((k, i) => ({ value: i, label: share(k) }))} />
      </div>
      <table className="ax-why ax-why--plain">
        <thead>
          <tr>
            <th scope="col">At {share(keep[cut.level])}</th>
            <th scope="col">Has</th>
            <th scope="col">Removed</th>
            <th scope="col">Same answer</th>
          </tr>
        </thead>
        <tbody>
          {(['full', 'conv'] as const).map((g) => (
            <tr key={g} data-on={g === cut.group || undefined}>
              <td>{g === 'full' ? 'Fully connected layers' : 'Convolutions'}</td>
              <td>{count(sum(g))}</td>
              <td>{count(sum(g) - kept[g][cut.level])}</td>
              <td>
                {stay[g][cut.level]} of {photos.length} photos
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="ax-verdict" role="status">
        {verdict}
      </p>
    </Card>
  );
}
