import { useMemo, useState, type ReactNode } from 'react';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, reducedMotion, useTheme, type Scale } from '../../ui';
import { mapOf, mixOf, sourceOf, windowOf, type LayerSize, type ModelMeta, type Net, type Pick } from './data';
import { FIRES, relu, type Cut, type Half, type Run, type Weights } from './engine';

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, scale, limit, at, win, upTo, onCell, label }: { data: Float32Array; side: number; size: number; scale?: Scale; limit?: number; at?: Cell; win?: number; upTo?: number; onCell?: (c: Cell) => void; label: string }) {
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
      <Pixels data={data} rows={side} cols={side} scale={scale} limit={limit} upTo={upTo} />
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
  const step = side > 80 ? 9 : side > 40 ? 5 : side > 20 ? 3 : 1;
  const n = Math.ceil(side / step);
  const sweep = useSweep(n * n, ms, restartOn);
  // Start in the middle, where the subject is. With reduced motion a sweep rests on its last stop, so that one is in the middle.
  const turn = Math.floor((n * n) / 2) + (reducedMotion() ? 1 : 0);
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
/** Values deep in this network run into the hundreds. One digit is enough there. */
const digits = (top: number) => (top >= 100 ? 1 : 2);
const COLORS = ['red', 'green', 'blue'];

function Nine({ values, limit, scale, places }: { values: ArrayLike<number>; limit: number; scale: Scale; places: number }) {
  const paint = usePaint();
  return (
    <div className="sq-three">
      {Array.from(values, (v, i) => (
        <span key={i} style={paint(v / limit, scale)}>
          {num(v, places)}
        </span>
      ))}
    </div>
  );
}

/** One colour of the photo times one 3 by 3 kernel, sliding 2 pixels at a time. */
export function FirstCard({ x, y, net, parts, row, channel, color, onClose }: { x: number; y: number; net: Net; parts: Float32Array[]; row: number; channel: number; color: number; onClose: () => void }) {
  const { at, choose, playing, toggle } = useStops(111, 170, `${row}-${color}`);
  const plane = net.input[color];
  const kernel = net.kernels[row][color];
  const part = parts[color];
  const values = windowOf(plane, 224, 2, 0, at.row, at.col);
  const products = values.map((v, i) => v * kernel[i]);
  return (
    <Card x={x} y={y} w={850} title={`conv1, channel ${channel}: a 3×3 filter, moving 2 pixels at a time`} onClose={onClose} playing={playing} onPlay={toggle} foot="Point at the photo or at the result to move the window. Click a colour on the left to change it.">
      <div className="sq-row">
        <div className="sq-col">
          <span className="sq-cap">
            <b>Photo, {COLORS[color]}</b> (224, 224)
          </span>
          <Pic data={plane} side={224} size={160} at={{ row: at.row * 2, col: at.col * 2 }} win={3} onCell={(c) => choose(c, 224)} label="Input" />
        </div>
        <div className="sq-col">
          <span className="sq-cap">
            <b>Window</b>
          </span>
          <Nine values={values} limit={2.7} scale="signed" places={2} />
        </div>
        <b className="sq-op">×</b>
        <div className="sq-col">
          <span className="sq-cap">
            <b>Filter</b>
          </span>
          <Nine values={kernel} limit={maxAbs(kernel)} scale="weight" places={2} />
        </div>
        <b className="sq-op">=</b>
        <div className="sq-col">
          <span className="sq-cap">
            <b>Products</b>
          </span>
          <Nine values={products} limit={2.7 * maxAbs(kernel)} scale="signed" places={2} />
        </div>
        <div className="sq-col">
          <span className="sq-cap">
            <b>Result</b> (111, 111)
          </span>
          <Pic data={part} side={111} size={160} at={at} onCell={(c) => choose(c, 111)} label="Output" />
        </div>
      </div>
      <p className="sq-eq">
        9 products added up = <b>{num(part[at.row * 111 + at.col], 3)}</b>
      </p>
    </Card>
  );
}

export function ReluCard({ x, y, net, row, onClose }: { x: number; y: number; net: Net; row: number; onClose: () => void }) {
  const { at, choose, playing, toggle } = useStops(111, 260, row);
  const [a, b] = [net.conv1[row], net.relu1[row]];
  const k = at.row * 111 + at.col;
  const top = maxAbs(a);
  const off = b.reduce((t, v) => t + (v === 0 ? 1 : 0), 0) / b.length;
  return (
    <Card x={x} y={y} w={560} title="ReLU: drop what is below 0" onClose={onClose} playing={playing} onPlay={toggle} foot={`In this map ${pct(off)} of the values became 0. Every layer of SqueezeNet is followed by this step.`}>
      <div className="sq-row">
        <div className="sq-col">
          <span className="sq-cap">
            <b>Before</b> (111, 111)
          </span>
          <Pic data={a} side={111} size={180} limit={top} at={at} onCell={(c) => choose(c, 111)} label="Before" />
        </div>
        <div className="sq-eq sq-eq--in">
          max(0, {num(a[k])})
          <br />= <b>{num(b[k])}</b>
        </div>
        <div className="sq-col">
          <span className="sq-cap">
            <b>After</b> (111, 111)
          </span>
          <Pic data={b} side={111} size={180} limit={top} at={at} onCell={(c) => choose(c, 111)} label="After" />
        </div>
      </div>
    </Card>
  );
}

export function PoolCard({ x, y, before, after, side, pooled, name, onClose }: { x: number; y: number; before: Float32Array; after: Float32Array; side: number; pooled: number; name: string; onClose: () => void }) {
  const paint = usePaint();
  const { at, choose, playing, toggle } = useStops(pooled, 320, name);
  const top = maxAbs(before);
  const cells = windowOf(before, side, 2, 0, at.row, at.col);
  const max = Math.max(...cells);
  const d = digits(top);
  return (
    <Card x={x} y={y} w={590} title={`Max pooling after ${name}`} onClose={onClose} playing={playing} onPlay={toggle} foot="Of every 3 by 3 window only the largest number is kept. The window moves 2 cells at a time, so each side of the map becomes about half as long. Pooling has no weights.">
      <div className="sq-row">
        <div className="sq-col">
          <span className="sq-cap">
            <b>Input</b> ({side}, {side})
          </span>
          <Pic data={before} side={side} size={180} at={{ row: at.row * 2, col: at.col * 2 }} win={3} onCell={(c) => choose({ row: Math.min(pooled - 1, c.row >> 1), col: Math.min(pooled - 1, c.col >> 1) }, pooled)} label="Input" />
        </div>
        <div className="sq-col">
          <div className="sq-three">
            {cells.map((v, i) => (
              <span key={i} data-max={(v === max && max > 0) || undefined} style={paint(v / top, 'signed')}>
                {num(v, d)}
              </span>
            ))}
          </div>
          <span className="sq-eq sq-eq--in">
            max = <b>{num(after[at.row * pooled + at.col], d)}</b>
          </span>
        </div>
        <div className="sq-col">
          <span className="sq-cap">
            <b>Output</b> ({pooled}, {pooled})
          </span>
          <Pic data={after} side={pooled} size={180} limit={top} at={at} onCell={(c) => choose(c, pooled)} label="Output" />
        </div>
      </div>
    </Card>
  );
}

/** Where a map sits in the joined stack. */
function JoinBar({ half, channel, off }: { half: number; channel: number; off?: Half | null }) {
  return (
    <div className="sq-join">
      <div>
        <span data-off={off === 'one' || undefined}>
          1×1 half: maps 0 to {half - 1}
          {off === 'one' && ', off'}
        </span>
        <span data-off={off === 'three' || undefined}>
          3×3 half: maps {half} to {2 * half - 1}
          {off === 'three' && ', off'}
        </span>
        <i style={{ left: `${((channel + 0.5) / (2 * half)) * 100}%` }} />
      </div>
      <small>
        This is map {channel} of the {2 * half} that leave the module.
      </small>
    </div>
  );
}

/** A filter reads every map that comes in. The five that add most are shown one by one, all others as one map. */
export function MixCard({ x, y, w, run, weights, pick, pictureKey, title, foot, cut, onClose }: { x: number; y: number; w: number; run: Run; weights: Weights; pick: Pick; pictureKey: string; title: string; foot: ReactNode; cut: Cut | null; onClose: () => void }) {
  const { kind, fire, channel } = pick;
  const paint = usePaint();
  const src = useMemo(() => sourceOf(run, weights, { kind, fire, channel }), [run, weights, kind, fire, channel]);
  const mix = useMemo(() => mixOf(src), [src]);
  const [row, setRow] = useState(0);
  const { side, maps, size, bias, out } = src;
  const { at, choose, playing, toggle } = useStops(side, 300, `${pictureKey}-${kind}-${fire}-${channel}`);
  const k = at.row * side + at.col;
  const limit = useMemo(() => Math.max(...mix.parts.map(maxAbs), maxAbs(mix.rest), maxAbs(out)), [mix, out]);
  const inTop = useMemo(() => Math.max(...mix.maps.map(maxAbs)), [mix]);
  const wTop = useMemo(() => maxAbs(src.w), [src]);
  const start = size === 3 ? { row: at.row - 1, col: at.col - 1 } : at;
  const five = mix.parts.map((p) => p[k]);
  const d = digits(limit);
  // Everything one 1×1 filter sees at this place: a single value from each map, one behind the other.
  const deep = size === 1 ? Float32Array.from({ length: maps }, (_, m) => src.input[m * side * side + k]) : null;
  const products = deep?.map((v, m) => v * src.w[m]);
  const strip = { cols: 16, rows: maps / 16 };
  const strips = deep && products && ([['values at this place', deep, inTop, 'signed'], ['weights', src.w, wTop, 'weight'], ['products', products, maxAbs(products), 'signed']] as const);
  return (
    <Card x={x} y={y} w={w} title={title} onClose={onClose} playing={playing} onPlay={toggle} foot={foot}>
      <div className="sq-mix">
        <div>
          <div className="sq-mix-row sq-cap" data-size={size}>
            <span>Input map</span>
            <span />
            <span>{size === 1 ? 'Weight' : 'Weights'}</span>
            <span />
            <span>Adds</span>
            <span>Here</span>
          </div>
          {mix.from.map((f, i) => {
            const cells = (
              <>
                <span className="sq-mix-map">
                  <Pic data={mix.maps[i]} side={side} size={44} limit={inTop} at={start} win={size} label={`Input map ${f}`} />
                  <small>{f}</small>
                </span>
                <span>{size === 1 ? '×' : '∗'}</span>
                {size === 1 ? (
                  <span className="sq-one" style={paint(mix.kernels[i][0] / wTop, 'weight')}>
                    {num(mix.kernels[i][0])}
                  </span>
                ) : (
                  <Pic data={mix.kernels[i]} side={3} size={30} scale="weight" limit={wTop} label="Weights" />
                )}
                <span>=</span>
                <Pic data={mix.parts[i]} side={side} size={44} limit={limit} at={at} label="What this map adds" />
                <span className="xp-num">{num(five[i], d)}</span>
              </>
            );
            return size === 1 ? (
              <div key={f} className="sq-mix-row" data-size={1}>
                {cells}
              </div>
            ) : (
              <button key={f} type="button" className="sq-mix-row" data-size={3} aria-pressed={row === i} aria-label={`Input map ${f}, adds ${num(five[i], d)}`} onClick={() => setRow(i)}>
                {cells}
              </button>
            );
          })}
          <div className="sq-mix-row" data-size={size}>
            <span className="sq-mix-rest">The other {maps - five.length} maps together</span>
            <Pic data={mix.rest} side={side} size={44} limit={limit} at={at} label="What all other maps add" />
            <span className="xp-num">{num(mix.rest[k], d)}</span>
          </div>
        </div>
        <div className="sq-col sq-col--right">
          {strips ? (
            strips.map(([name, data, top, scale], i) => (
              <div key={name} className="sq-strip">
                <span className="sq-cap">
                  {i > 0 && (i === 1 ? '× ' : '= ')}
                  <b>
                    {maps} {name}
                  </b>
                </span>
                <div style={{ height: Math.min(60, strip.rows * 13) }}>
                  <Pixels data={data} rows={strip.rows} cols={strip.cols} limit={top} scale={scale} />
                </div>
              </div>
            ))
          ) : (
            <>
              <span className="sq-cap">
                <b>Map {mix.from[row]}, 3×3 window</b>
                <br />
                value, then × weight
              </span>
              <div className="sq-kernel">
                {windowOf(mix.maps[row], side, 1, 1, at.row, at.col).map((v, i) => (
                  <span key={i}>
                    <i style={paint(v / inTop, 'signed')}>{num(v, digits(inTop))}</i>
                    <i style={paint(mix.kernels[row][i] / wTop, 'weight')}>×{num(mix.kernels[row][i])}</i>
                  </span>
                ))}
              </div>
              <span className="sq-cap">
                9 products add up to <span className="xp-num">{num(five[row], d)}</span>
              </span>
            </>
          )}
          <Pic data={out} side={side} size={106} limit={limit} at={at} onCell={(c) => choose(c, side)} label="Output" />
          <span className="sq-cap">
            <b>Result</b> ({side}, {side})
          </span>
        </div>
      </div>
      <p className="sq-eq">
        {num(five.reduce((t, v) => t + v, 0))} {plus(mix.rest[k])} {plus(bias)} (bias) = <b>{num(out[k])}</b>
      </p>
      {kind === 'expand' && <JoinBar half={FIRES[fire].half} channel={channel} off={cut?.fire === fire ? cut.half : null} />}
    </Card>
  );
}

/** ReLU, then the two halves are put one behind the other. */
export function JoinCard({ x, y, run, fire, channel, cut, onClose }: { x: number; y: number; run: Run; fire: number; channel: number; cut: Cut | null; onClose: () => void }) {
  const { side, half, name } = FIRES[fire];
  const [a, b] = [mapOf(run.fires[fire].expand, side, channel), mapOf(run.fires[fire].out, side, channel)];
  const { at, choose, playing, toggle } = useStops(side, 260, `${fire}-${channel}`);
  const k = at.row * side + at.col;
  const top = maxAbs(a);
  const d = digits(top);
  const off = cut?.fire === fire && (cut.half === 'one') === channel < half;
  return (
    <Card x={x} y={y} w={580} title={`${name}: ReLU, then join the two halves`} onClose={onClose} playing={playing} onPlay={toggle} foot={`Joining needs no sums. The ${half} maps of the 1×1 half and the ${half} maps of the 3×3 half are put into one stack of ${2 * half}, and the next layer reads them all.`}>
      <div className="sq-row">
        <div className="sq-col">
          <span className="sq-cap">
            <b>{channel < half ? '1×1' : '3×3'} result</b> ({side}, {side})
          </span>
          <Pic data={a} side={side} size={180} limit={top} at={at} onCell={(c) => choose(c, side)} label="Before" />
        </div>
        <div className="sq-eq sq-eq--in">
          {off ? (
            'switched off'
          ) : (
            <>
              max(0, {num(a[k], d)})
              <br />
            </>
          )}
          {off && <br />}= <b>{num(b[k], d)}</b>
        </div>
        <div className="sq-col">
          <span className="sq-cap">
            <b>Leaves the module</b> ({side}, {side})
          </span>
          <Pic data={b} side={side} size={180} limit={top} at={at} onCell={(c) => choose(c, side)} label="After" />
        </div>
      </div>
      <JoinBar half={half} channel={channel} off={cut?.fire === fire ? cut.half : null} />
    </Card>
  );
}

/** One map per answer, averaged to one score. */
export function AverageCard({ x, y, run, index, name, onClose }: { x: number; y: number; run: Run; index: number; name: string; onClose: () => void }) {
  const raw = mapOf(run.conv10, 13, index);
  const cut = useMemo(() => relu(raw), [raw]);
  const { at, set, playing, toggle } = useSweep(13, 420, index);
  const top = maxAbs(raw);
  const upTo = (at + 1) * 13;
  const sum = cut.subarray(0, upTo).reduce((t, v) => t + v, 0);
  const done = at === 12;
  return (
    <Card x={x} y={y} w={590} title={`Score for “${name}”: the average of its map`} onClose={onClose} playing={playing} onPlay={toggle} foot="conv10 makes one map for each of the 1,000 answers. Blue cells are places that look like this answer. Because of ReLU no score can be below 0.">
      <div className="sq-row">
        <div className="sq-col">
          <span className="sq-cap">
            <b>conv10 map {index}</b> (13, 13)
          </span>
          <Pic data={raw} side={13} size={180} limit={top} label="The map of this answer" />
        </div>
        <div className="sq-col">
          <span className="sq-cap">
            <b>After ReLU</b>, row {at + 1} of 13
          </span>
          <Pic data={cut} side={13} size={180} limit={top} upTo={upTo} onCell={(c) => set(c.row)} label="The rows added so far" />
        </div>
        <div className="sq-eq sq-eq--in sq-sum">
          sum so far
          <br />
          {sum.toLocaleString('en', { minimumFractionDigits: 1, maximumFractionDigits: 1 })}
          <br />
          {done ? (
            <>
              ÷ 169 cells
              <br />= <b>{num(run.scores[index])}</b>
            </>
          ) : (
            <span className="xp-muted">
              then ÷ 169
              <br />
              &nbsp;
            </span>
          )}
        </div>
      </div>
    </Card>
  );
}

/** Scores to shares: raise e to each score, then divide by the total of all 1,000. */
export function SoftmaxCard({ x, y, w, names, run, classes, probs, index, onClose }: { x: number; y: number; w: number; names: string[]; run: Run; classes: number[]; probs: Float32Array; index: number; onClose: () => void }) {
  const { dark } = useTheme();
  const expSum = useMemo(() => run.scores.reduce((t, v) => t + Math.exp(v), 0), [run]);
  const powers = classes.map((c) => Math.exp(run.scores[c]));
  const rest = Math.max(0, expSum - powers.reduce((t, v) => t + v, 0));
  // Powers of e get long, so all of them are shown in the same unit.
  const [unit, word] = expSum > 1e12 ? [1e12, 'trillions'] : expSum > 1e10 ? [1e9, 'billions'] : expSum > 1e7 ? [1e6, 'millions'] : expSum > 1e4 ? [1e3, 'thousands'] : [1, ''];
  const big = (v: number) => (v / unit < 0.001 ? '< 0.001' : (v / unit).toLocaleString('en', { minimumFractionDigits: 3, maximumFractionDigits: 3 }));
  const bar = (v: number) => <i style={{ left: 0, width: `${Math.max(0.6, v * 100)}%`, background: css(colorOf(0.8, 'share', dark)) }} />;
  return (
    <Card x={x} y={y} w={w} title="Softmax: from scores to shares" onClose={onClose} foot="Raising e to a score makes every number positive and pulls the best ones far ahead. Dividing by the total makes all 1,000 shares add up to 100%.">
      <table className="sq-why">
        <thead>
          <tr>
            <th scope="col">Answer</th>
            <th scope="col">Score</th>
            <th scope="col">
              e<sup>score</sup>
              {word && `, ${word}`}
            </th>
            <th scope="col">
              <span className="sq-hide">Size</span>
            </th>
            <th scope="col">Share</th>
          </tr>
        </thead>
        <tbody>
          {classes.map((c, i) => (
            <tr key={c} data-on={i === index || undefined}>
              <td>{names[c]}</td>
              <td>{num(run.scores[c])}</td>
              <td>{big(powers[i])}</td>
              <td className="sq-side">{bar(probs[c])}</td>
              <td>{pct(probs[c])}</td>
            </tr>
          ))}
          <tr>
            <td>the other 990</td>
            <td />
            <td>{big(rest)}</td>
            <td className="sq-side">{bar(rest / expSum)}</td>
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
      <p className="sq-eq">
        {big(powers[index])} ÷ {big(expSum)} = <b>{pct(probs[classes[index]])}</b>
      </p>
    </Card>
  );
}

export const count = (n: number) => (n >= 999500 ? `${(n / 1e6).toFixed(1)} million` : n >= 9950 ? `${Math.round(n / 1e3)} thousand` : n.toLocaleString('en'));

/** The experiment: what one fire module costs beside a plain layer, and what happens without one of its halves. */
export function WeightsCard({ x, y, w, meta, layer, fire, onFire, cut, onCut, verdict, waiting, onClose }: { x: number; y: number; w: number; meta: ModelMeta; layer: Required<LayerSize>; fire: number; onFire: (i: number) => void; cut: Cut | null; onCut: (c: Cut | null) => void; verdict: string; waiting: boolean; onClose: () => void }) {
  const l = FIRES[fire];
  const rows: Array<[string, string, number]> = [
    ['Squeeze', `${l.from} maps to ${l.squeeze}, 1×1`, layer.squeeze],
    ['Expand, 1×1 half', `${l.squeeze} maps to ${l.half}`, layer.one],
    ['Expand, 3×3 half', `${l.squeeze} maps to ${l.half}`, layer.three],
  ];
  return (
    <Card x={x} y={y} w={w} title="What a fire module saves" onClose={onClose} foot="With a half switched off, its maps are 0 and your browser runs the rest of the network again, without any new training. A network trained without that half would probably do better.">
      <div className="sq-cut">
        <Choice label="Module" value={fire} onChange={onFire} options={FIRES.map((f, i) => ({ value: i, label: f.name.slice(5), title: f.name }))} />
      </div>
      <table className="sq-why sq-why--plain">
        <thead>
          <tr>
            <th scope="col">{l.name}</th>
            <th scope="col">Does</th>
            <th scope="col">Weights</th>
            <th scope="col">
              <span className="sq-hide">Size</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, does, n]) => (
            <tr key={name}>
              <td>{name}</td>
              <td>{does}</td>
              <td>{n.toLocaleString('en')}</td>
              <td className="sq-side sq-side--w">
                <i style={{ width: `${(n / layer.plain) * 100}%` }} />
              </td>
            </tr>
          ))}
          <tr data-sum="" data-on="">
            <td>Whole module</td>
            <td>
              {l.from} maps to {2 * l.half}
            </td>
            <td>{layer.weights.toLocaleString('en')}</td>
            <td className="sq-side sq-side--w">
              <i style={{ width: `${(layer.weights / layer.plain) * 100}%` }} />
            </td>
          </tr>
          <tr>
            <td>One plain 3×3 layer</td>
            <td>
              {l.from} maps to {2 * l.half}
            </td>
            <td>{layer.plain.toLocaleString('en')}</td>
            <td className="sq-side sq-side--w">
              <i style={{ width: '100%' }} />
            </td>
          </tr>
        </tbody>
      </table>
      <p className="sq-times">
        The module has <strong>{(layer.plain / layer.weights).toFixed(1)} times fewer</strong> weights than the plain layer.
      </p>
      <div className="sq-cut">
        <Choice
          label="Switch off"
          value={cut?.fire === fire ? cut.half : 'none'}
          onChange={(h) => onCut(h === 'none' ? null : { fire, half: h as Half })}
          options={[
            { value: 'none', label: 'Nothing' },
            { value: 'one', label: '1×1 half' },
            { value: 'three', label: '3×3 half' },
          ]}
        />
      </div>
      <p className="sq-verdict" role="status">
        {waiting ? 'Running the network again…' : verdict}
      </p>
      <p className="sq-cap sq-stay">
        On the five sample photos, the first answer stayed the same for {meta.stay.one[fire]} of 5 without the 1×1 half, and for {meta.stay.three[fire]} of 5 without the 3×3 half. Five photos are a demonstration, not a test score.
      </p>
    </Card>
  );
}
