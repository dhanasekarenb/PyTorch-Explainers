import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep, type Cell } from '../../net';
import { Bars, Choice, maxAbs, num, pct } from '../../ui';
import { FRAMES, HALF, SIDE, SPACE, orderOf, pieces, runOf, slice, under, whole, type ClipMeta, type Mode, type ModelMeta, type Net, type SpaceSum, type TimeSum } from './data';
import { Pic, Shown, Tile, signed } from './parts';
import { Shot, usePaint, type Film } from './video';

export interface Shared {
  x: number;
  y: number;
  model: Pack<ModelMeta>;
  clip: Pack<ClipMeta>;
  net: Net;
  film: Film;
  onClose: () => void;
}
const NEAR = ['frame before', 'this frame', 'frame after'];
const COLORS = ['Red', 'Green', 'Blue'];

/** The first half of the first layer: 7×7 filters inside one frame. */
export function StemSpaceCard({ x, y, model, net, film, row, onClose }: Shared & { row: number }) {
  const [color, setColor] = useState(0);
  const paint = usePaint();
  const f = model.meta.stemMid[row];
  const n = 14;
  const sweep = useSweep(n * n, 240, row);
  const at = { row: Math.floor(sweep.at / n) * 4 + 1, col: (sweep.at % n) * 4 + 1 };
  const t = film.at;
  const planes = [0, 1, 2].map((c) => net.input(t).subarray(c * SIDE * SIDE, (c + 1) * SIDE * SIDE) as Float32Array);
  const kernels = [0, 1, 2].map((c) => model.get('stem.space').data.subarray((f * 3 + c) * 49, (f * 3 + c + 1) * 49));
  const windows = planes.map((p) => under(p, at.row, at.col));
  const sums = windows.map((w, c) => w.reduce((s, v, i) => s + v * kernels[c][i], 0));
  const z = sums[0] + sums[1] + sums[2];
  const [slope, shift] = model.get('stem.line0').data.subarray(f * 2, f * 2 + 2);
  const map = net.space(t).subarray(f * HALF * HALF, (f + 1) * HALF * HALF) as Float32Array;
  const top = maxAbs(kernels[color]);
  const limit = maxAbs(planes[color]);
  const choose = (c: Cell) => sweep.set(Math.floor(c.row / 4) * n + Math.floor(c.col / 4));
  return (
    <Card x={x} y={y} w={760} title={`Look at space, filter ${f}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="The filter is 7 wide, 7 high and only 1 frame deep. It sees shapes in one frame and knows nothing about the others. Top number: pixel after rescaling. Bottom number: weight. Outside the frame counts as 0.">
      <div className="vd-tabs">
        <Choice label="Colour" value={color} onChange={setColor} options={COLORS.map((label, value) => ({ value, label }))} />
      </div>
      <div className="vd-row">
        <Shown name={`Frame ${t + 1}`} note={`(${SIDE}, ${SIDE})`}>
          <Pic data={planes[color]} rows={SIDE} width={180} limit={limit} at={{ row: at.row * 2 - 3, col: at.col * 2 - 3 }} win={7} onCell={(c) => choose({ row: c.row >> 1, col: c.col >> 1 })} label="Frame" />
        </Shown>
        <div className="vd-kernel" role="img" aria-label="49 pixels, each times its weight">
          {windows[color].map((v, i) => (
            <span key={i}>
              <i style={paint(v / limit, 'signed')}>{num(v)}</i>
              <i style={paint(kernels[color][i] / top, 'weight')}>×{num(kernels[color][i])}</i>
            </span>
          ))}
        </div>
        <Shown name="Result" note={`(${HALF}, ${HALF})`}>
          <Pic data={map} rows={HALF} width={180} at={at} onCell={choose} label="Result" />
        </Shown>
      </div>
      <p className="vd-eq">
        red {num(sums[0], 3)}, green {signed(sums[1])}, blue {signed(sums[2])} = {num(z, 3)}
        <br />
        max(0, {num(z, 3)} × {num(slope, 3)} {signed(shift)}) = <b>{num(Math.max(0, z * slope + shift), 3)}</b>
      </p>
    </Card>
  );
}

/** Rows of a time sum: one input map, three moments. */
function TimeTable({ sum, inputs, stride, steps }: { sum: TimeSum; inputs: number; stride: number; steps: number }) {
  const v = Math.max(...sum.parts.map((p) => maxAbs(p.values)));
  const w = Math.max(...sum.parts.map((p) => maxAbs(p.weights)));
  const first = sum.t * stride - 1;
  return (
    <table className="vd-table vr-time">
      <thead>
        <tr>
          <th scope="col">Space map</th>
          {[0, 1, 2].map((j) => (
            <th scope="col" key={j}>
              {first + j < 0 || first + j >= steps ? 'outside' : `step ${first + j + 1}`}
            </th>
          ))}
          <th scope="col">Adds</th>
        </tr>
      </thead>
      <tbody>
        {sum.parts.map((p) => (
          <tr key={p.map}>
            <td>{p.map}</td>
            {p.values.map((q, j) => (
              <td key={j}>
                <Tile v={q} top={v} />
                <Tile v={p.weights[j]} top={w} scale="weight" times />
              </td>
            ))}
            <td>{num(p.values.reduce((s, q, j) => s + q * p.weights[j], 0), 3)}</td>
          </tr>
        ))}
        <tr>
          <td colSpan={4}>The other {inputs - 4} maps</td>
          <td>{num(sum.rest, 3)}</td>
        </tr>
        <tr data-sum="">
          <td colSpan={4}>Sum</td>
          <td>{num(sum.z, 3)}</td>
        </tr>
      </tbody>
    </table>
  );
}

/** The second half of the first layer: the same spot in three frames. */
export function StemTimeCard({ x, y, model, clip, net, film, row, onClose }: Shared & { row: number }) {
  const map = model.meta.stem[row];
  const t = film.at;
  const out = useMemo(() => net.time(map, t), [net, map, t]);
  const [picked, setPicked] = useState<Cell | null>(null);
  const best = out.indexOf(Math.max(...out));
  const at = picked ?? { row: Math.floor(best / HALF), col: best % HALF };
  const sum = net.timeAt(map, t, at.row, at.col);
  const lead = sum.parts[0].map;
  const maps = [t - 1, t, t + 1].map((k) => (k < 0 || k >= FRAMES ? null : (net.space(k).subarray(lead * HALF * HALF, (lead + 1) * HALF * HALF) as Float32Array)));
  const limit = Math.max(...maps.map((a) => (a ? maxAbs(a) : 0))) || 1;
  const pixels = clip.get('pixels').data;
  return (
    <Card x={x} y={y} w={680} title={`Look at time, filter ${map}`} onClose={onClose} foot={`The filter is 1 cell wide, 1 cell high and 3 frames deep. It stays on one spot and compares three moments, over all ${SPACE} space maps. Before the first and after the last frame there is nothing, so those values are 0. Point at a picture to choose a spot.`}>
      <div className="vd-row">
        {maps.map((a, j) => (
          <Shown key={j} name={a ? `Frame ${t + j}` : 'no frame'} note={NEAR[j]}>
            <div className="vr-pair">
              <Pic rows={HALF} width={64} at={a && at} onCell={setPicked} label={`Frame ${t + j}`}>
                {a && <Shot pixels={pixels} side={SIDE} at={t - 1 + j} />}
              </Pic>
              <Pic data={a ?? undefined} rows={HALF} width={64} limit={limit} at={a && at} onCell={setPicked} label={`Space map ${lead}`} />
            </div>
          </Shown>
        ))}
        <Shown name="Result" note={`time map ${map}`}>
          <Pic data={out} rows={HALF} width={132} at={at} onCell={setPicked} label="Result" />
        </Shown>
      </div>
      <TimeTable sum={sum} inputs={SPACE} stride={1} steps={FRAMES} />
      <p className="vd-eq">
        max(0, {num(sum.z, 3)} × {num(sum.slope, 3)} {signed(sum.shift)}) = <b>{num(sum.value, 3)}</b>
      </p>
    </Card>
  );
}

export type Tab = 'space0' | 'time0' | 'space1' | 'time1' | 'add' | 'weights';
const TABS: Array<{ value: Tab; label: string }> = [
  { value: 'space0', label: '1. Space' },
  { value: 'time0', label: '2. Time' },
  { value: 'space1', label: '3. Space' },
  { value: 'time1', label: '4. Time' },
  { value: 'add', label: '5. Add' },
  { value: 'weights', label: 'Count weights' },
];
export const BLOCK_CARD = 640;
export function BlockCard({ x, y, model, net, index, row, tab, onTab, onClose }: Shared & { index: number; row: number; tab: Tab; onTab: (t: Tab) => void }) {
  const b = model.meta.blocks[index];
  return (
    <Card x={x} y={y} w={BLOCK_CARD} title={`Block ${b.name}`} onClose={onClose}>
      <div className="vd-tabs">
        <Choice label="Step" hideLabel value={tab} onChange={onTab} options={TABS} />
      </div>
      {tab === 'weights' ? <Weights model={model} index={index} /> : tab === 'add' ? <Add model={model} net={net} index={index} row={row} /> : <HalfCard model={model} net={net} index={index} row={row} half={tab.endsWith('1') ? 1 : 0} time={tab.startsWith('time')} />}
    </Card>
  );
}
type Inside = Pick<Shared, 'model' | 'net'> & { index: number; row: number };

function HalfCard({ model, net, index, row, half, time }: Inside & { half: 0 | 1; time: boolean }) {
  const b = model.meta.blocks[index];
  const data = net.blocks[index];
  const h = data.halves[half];
  const mid = half ? b.mid2 : b.mid;
  const stride = half ? 1 : b.stride;
  const steps = half ? b.steps : b.inSteps;
  const s: TimeSum | SpaceSum = time ? h.timeSum[row] : h.spaceSum[row];
  const shrink = b.side / data.drawn;
  const at = { row: s.row / shrink - 0.5, col: s.col / shrink - 0.5 };
  const channel = half ? model.meta.stage[b.stage - 1][row] : model.meta.first[index][row];
  if (time) {
    const ts = s as TimeSum;
    const first = ts.t * stride - 1;
    const limit = maxAbs(h.space[row]);
    return (
      <>
        <div className="vd-row">
          {[0, 1, 2].map((j) => {
            const k = first + j;
            const inside = k >= 0 && k < steps;
            return (
              <Shown key={j} name={inside ? `Step ${k + 1}` : 'outside'} note={`space map ${ts.parts[0].map}`}>
                <Pic data={inside ? slice(h.space[row], data.drawn, k) : undefined} rows={data.drawn} width={118} limit={limit} at={inside ? at : null} win={2} label={`Step ${k + 1}`} />
              </Shown>
            );
          })}
          <Shown name="Result" note={`map ${channel}, step ${ts.t + 1} of ${b.steps}`}>
            <Pic data={slice(h.time[row], data.drawn, ts.t)} rows={data.drawn} width={150} limit={maxAbs(h.time[row])} at={at} win={2} label="Result" />
          </Shown>
        </div>
        <TimeTable sum={ts} inputs={mid} stride={stride} steps={steps} />
        <p className="vd-eq">
          {half ? '' : 'max(0, '}
          {num(ts.z, 3)} × {num(ts.slope, 3)} {signed(ts.shift)}
          {half ? '' : ')'} = <b>{num(ts.value, 3)}</b>
        </p>
        <p className="nx-card-foot">
          The strongest spot of the map, in {stride === 2 ? 'every second step in time, so half as many steps are left' : 'three neighbouring steps'}. {half ? 'ReLU comes only after the shortcut is added.' : ''} One step now stands for {FRAMES / b.steps === 1 ? 'one frame' : `${FRAMES / b.steps} frames`} of the clip.
        </p>
      </>
    );
  }
  const sp = s as SpaceSum;
  const v = maxAbs(sp.values);
  const w = maxAbs(sp.weights);
  const nine = sp.values.reduce((t, q, i) => t + q * sp.weights[i], 0);
  const inputs = half ? b.out : b.in;
  return (
    <>
      <div className="vd-row vd-row--even">
        <Nine values={sp.values} weights={sp.weights} v={v} w={w} />
        <Shown name="Result" note={`space map ${h.timeSum[row].parts[0].map}, step ${sp.t + 1} of ${steps}`}>
          <Pic data={slice(h.space[row], data.drawn, sp.t)} rows={data.drawn} width={180} limit={maxAbs(h.space[row])} at={at} win={2} label="Result" />
        </Shown>
      </div>
      <p className="vd-eq">
        nine products {num(nine, 3)}, the other {inputs - 1} maps {signed(sp.rest)}, sum {num(sp.z, 3)}
        <br />
        max(0, {num(sp.z, 3)} × {num(sp.slope, 3)} {signed(sp.shift)}) = <b>{num(sp.value, 3)}</b>
      </p>
      <p className="nx-card-foot">
        A 3×3 filter inside one step in time. The nine numbers are from input map {sp.map}, the one that adds most. This turns {inputs} maps into {mid}. The result is one of the numbers in the time card that follows.
        {b.side < 56 && !half && b.stride === 2 ? ' It moves 2 cells at a time, so the maps get half as wide.' : ''}
      </p>
    </>
  );
}
function Nine({ values, weights, v, w }: { values: number[]; weights: number[]; v: number; w: number }) {
  const paint = usePaint();
  return (
    <div className="vd-nine" role="img" aria-label="Nine values, each times its weight">
      {values.map((q, i) => (
        <span key={i}>
          <i style={paint(q / v, 'signed')}>{num(q)}</i>
          <i style={paint(weights[i] / w, 'weight')}>×{num(weights[i], 3)}</i>
        </span>
      ))}
    </div>
  );
}

function Add({ model, net, index, row }: Inside) {
  const b = model.meta.blocks[index];
  const data = net.blocks[index];
  const a = data.add[row];
  const s = data.halves[1].timeSum[row];
  const shrink = b.side / data.drawn;
  const at = { row: s.row / shrink - 0.5, col: s.col / shrink - 0.5 };
  const change = data.halves[1].time[row];
  const before = !b.projection && index > 0 && model.meta.blocks[index - 1].stage === b.stage ? net.blocks[index - 1].out[row] : null;
  const pic = (map: Float32Array, name: string, note: string) => (
    <Shown name={name} note={note}>
      <Pic data={slice(map, data.drawn, s.t)} rows={data.drawn} width={160} limit={maxAbs(map)} at={at} win={2} label={name} />
    </Shown>
  );
  return (
    <>
      <div className="vd-row vd-row--even">
        {before && pic(before, 'Input', num(a.skip, 3))}
        {before && <span className="vr-op">+</span>}
        {pic(change, 'Change', num(a.change, 3))}
        <span className="vr-op">=</span>
        {pic(data.out[row], 'Result', num(a.out, 3))}
      </div>
      <p className="vd-eq">
        max(0, {num(a.skip, 3)} {signed(a.change)}) = <b>{num(a.out, 3)}</b>
      </p>
      <p className="nx-card-foot">
        {b.projection
          ? `This block changes the size, so the input ${num(a.skip, 3)} first goes through a 1×1×1 filter that takes every second cell and every second step in time.`
          : 'The input skips the four steps and is added at the end.'}{' '}
        The block only has to learn a change, as in <a href="#/resnet">ResNet</a>.
      </p>
    </>
  );
}

/** A small block of cells, drawn at an angle. */
function Cube({ w, h, d, size, color }: { w: number; h: number; d: number; size: number; color: string }) {
  const [dx, dy] = [size * 0.62, size * 0.42];
  const faces = [];
  for (let k = d - 1; k >= 0; k--)
    for (let r = h - 1; r >= 0; r--)
      for (let c = 0; c < w; c++) {
        const [x, y] = [c * size + k * dx, r * size + (d - 1 - k) * dy + dy];
        faces.push(
          <g key={`${k}${r}${c}`}>
            <path d={`M${x} ${y}h${size}v${size}h${-size}z`} opacity={0.75} />
            <path d={`M${x} ${y}l${dx} ${-dy}h${size}l${-dx} ${dy}z`} opacity={0.45} />
            <path d={`M${x + size} ${y}l${dx} ${-dy}v${size}l${-dx} ${dy}z`} opacity={0.95} />
          </g>,
        );
      }
  const [W, H] = [w * size + d * dx + 2, h * size + d * dy + 2];
  return (
    <svg className="vr-cube" width={W} height={H} viewBox={`-1 -1 ${W} ${H}`} style={{ fill: color }} aria-hidden="true">
      {faces}
    </svg>
  );
}
const count = (v: number) => v.toLocaleString('en');
function Weights({ model, index }: { model: Pack<ModelMeta>; index: number }) {
  const b = model.meta.blocks[index];
  const p = pieces(b);
  const full = whole(b);
  const [s1, t1, s2, t2] = p;
  return (
    <>
      <div className="vd-row vd-row--even vr-cubes">
        <Shown name="One filter for both" note="3 × 3 × 3 = 27 weights per input map">
          <Cube w={3} h={3} d={3} size={24} color="var(--soft)" />
        </Shown>
        <span className="vr-op">or</span>
        <Shown name="Space" note="3 × 3 × 1 = 9 weights">
          <Cube w={3} h={3} d={1} size={24} color="var(--vr-space)" />
        </Shown>
        <span className="vr-op">then</span>
        <Shown name="Time" note="1 × 1 × 3 = 3 weights">
          <Cube w={1} h={1} d={3} size={24} color="var(--vr-time)" />
        </Shown>
      </div>
      <table className="vd-table vr-count">
        <thead>
          <tr>
            <th scope="col">Weights in block {b.name}</th>
            <th scope="col">Space</th>
            <th scope="col">Time</th>
            <th scope="col">Together</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              {b.in} → {b.mid} → {b.out} maps
            </td>
            <td>{count(s1)}</td>
            <td>{count(t1)}</td>
            <td>{count(s1 + t1)}</td>
          </tr>
          <tr>
            <td>
              {b.out} → {b.mid2} → {b.out} maps
            </td>
            <td>{count(s2)}</td>
            <td>{count(t2)}</td>
            <td>{count(s2 + t2)}</td>
          </tr>
          <tr data-sum="">
            <td colSpan={3}>Split in two</td>
            <td>{count(b.split)}</td>
          </tr>
          <tr>
            <td colSpan={3}>With whole 3×3×3 filters</td>
            <td>{count(full)}</td>
          </tr>
        </tbody>
      </table>
      <p className="nx-card-foot">
        The split is not made to save weights. The number of maps in the middle ({b.mid}) is chosen so that both ways have about the same number{b.projection ? '. In this block the second half uses the same middle number, so it ends up a little smaller' : ''}. What is won is one more ReLU in every step, so the block can learn more
        complicated things, and two small filters that are easier to train than one large one.
      </p>
    </>
  );
}

const MODES: Array<{ value: Mode; label: string }> = [
  { value: 'normal', label: 'As filmed' },
  { value: 'freeze', label: 'Freeze' },
  { value: 'reverse', label: 'Backwards' },
  { value: 'shuffle', label: 'Shuffled' },
];
export function ModeChoice({ mode, onMode }: { mode: Mode; onMode: (m: Mode) => void }) {
  return <Choice label="Frames" hideLabel value={mode} onChange={onMode} options={MODES} />;
}
/** The experiment: the same frames in another order, or one frame repeated. All real runs. */
export function OrderCard({ x, y, model, clip, film, mode, mix, onMode, onMix, onClose }: Shared & { mode: Mode; mix: number; onMode: (m: Mode) => void; onMix: (i: number) => void }) {
  const { names } = model.meta;
  const meta = clip.meta;
  const run = runOf(meta, mode, film.at, mix);
  const best = meta.classes[0];
  const kept = meta.freeze.filter((r) => r.best[0][0] === best).length;
  const mixed = meta.shuffle.filter((r) => r.best[0][0] === best).length;
  const pixels = clip.get('pixels').data;
  const order = orderOf(meta, mode, film.at, mix);
  const name = names[best];
  return (
    <Card x={x} y={y} w={640} title="Does the order of the frames matter?" onClose={onClose} foot="Every answer is a real run of the whole network in PyTorch. The maps on the board always show the clip as it was filmed.">
      <div className="vd-tabs">
        <ModeChoice mode={mode} onMode={onMode} />
        {mode === 'shuffle' && <Choice label="Mix" value={mix} onChange={onMix} options={meta.shuffle.map((_, value) => ({ value, label: value + 1 }))} />}
      </div>
      <div className="vr-order" role="img" aria-label={`The network gets frames ${order.map((o) => o + 1).join(', ')}`}>
        {order.map((o, i) => (
          <span key={i}>
            <Shot pixels={pixels} side={SIDE} at={o} />
            {o + 1}
          </span>
        ))}
      </div>
      <Bars label="Best five answers" items={run.best.map(([c, value]) => ({ name: names[c], value, strong: c === best }))} />
      <p className="vd-verdict">
        {mode === 'normal' && (
          <>
            As filmed, the best answer is <b>{name}</b> with {pct(meta.probs[0])}. Now choose another order.
          </>
        )}
        {mode === 'freeze' && (
          <>
            Frame {film.at + 1} repeated {FRAMES} times: <b>{names[run.best[0][0]]}</b>, {pct(run.best[0][1])}. Nothing moves any more. The answer stays {name} for {kept} of the {FRAMES} frames. Choose another frame in the strip below.
          </>
        )}
        {mode === 'reverse' && (
          <>
            Backwards it says <b>{names[run.best[0][0]]}</b>, {pct(run.best[0][1])}. As filmed, {name} had {pct(meta.probs[0])}.
          </>
        )}
        {mode === 'shuffle' && (
          <>
            In this mix it says <b>{names[run.best[0][0]]}</b>, {pct(run.best[0][1])}. The answer stays {name} in {mixed} of {meta.shuffle.length} mixes.
          </>
        )}
      </p>
      {mode === 'freeze' && (
        <div className="vr-freeze">
          {meta.freeze.map((r, t) => (
            <button key={t} type="button" data-now={t === film.at || undefined} onClick={() => film.set(t)} aria-label={`Frame ${t + 1} repeated: ${names[r.best[0][0]]}, ${pct(r.best[0][1])}`} title={`${names[r.best[0][0]]}, ${pct(r.best[0][1])}`}>
              <i style={{ height: `${Math.max(3, r.probs[0] * 100)}%` }} />
            </button>
          ))}
          <p>Share of “{name}” when one frame is repeated, for each of the {FRAMES} frames</p>
        </div>
      )}
    </Card>
  );
}
