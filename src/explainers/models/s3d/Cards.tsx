import type { ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Bars, Choice, maxAbs, num, pct } from '../../ui';
import { Pic, Shown, Tile, signed } from '../video-resnet/parts';
import { Shot, usePaint } from '../video-resnet/video';
import { CELLS, FRAMES, LANE, PATHS, RUNS, SIDE, at, filmOf, weigh, type ClipMeta, type ModelMeta, type Module, type Net, type Peak, type StemKey, type Step, type Sum } from './data';

const count = (v: number) => v.toLocaleString('en');
/** Where a sum's cell lies in a map that may be drawn smaller. */
const spot = (s: { row: number; col: number }, side: number, drawn: number) => (side > drawn ? { at: { row: (s.row * drawn) / side - 0.5, col: (s.col * drawn) / side - 0.5 }, win: 2 } : { at: { row: s.row, col: s.col }, win: 1 });
const COLORS = ['red', 'green', 'blue'];

function Result({ sum }: { sum: Sum }) {
  return (
    <>
      max(0, {num(sum.z, 3)} × {num(sum.slope, 3)} {signed(sum.shift)}) = <b>{num(sum.value, 3)}</b>
    </>
  );
}
/** Four input maps at one spot: one number each for 1×1, several moments for a time filter. */
function Table({ sum, inputs, first, steps }: { sum: Sum; inputs: number; first: number; steps: number }) {
  const v = Math.max(...sum.parts.map((p) => maxAbs(p.values)));
  const w = Math.max(...sum.parts.map((p) => maxAbs(p.weights)));
  const n = sum.parts[0].values.length;
  return (
    <table className="vd-table s3-table">
      <thead>
        <tr>
          <th scope="col">Input map</th>
          {Array.from({ length: n }, (_, j) => (
            <th scope="col" key={j}>
              {n === 1 ? 'value, weight' : first + j < 0 || first + j >= steps ? 'outside' : `step ${first + j + 1}`}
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
                <span className="s3-pair" data-tall={n > 3 || undefined}>
                  <Tile v={q} top={v} />
                  <Tile v={p.weights[j]} top={w} scale="weight" times />
                </span>
              </td>
            ))}
            <td>{num(p.values.reduce((s, q, j) => s + q * p.weights[j], 0), 3)}</td>
          </tr>
        ))}
        <tr>
          <td colSpan={n + 1}>The other {inputs - sum.parts.length} maps</td>
          <td>{num(sum.rest, 3)}</td>
        </tr>
        <tr data-sum="">
          <td colSpan={n + 1}>Sum</td>
          <td>{num(sum.z, 3)}</td>
        </tr>
      </tbody>
    </table>
  );
}
function Kernel({ sum }: { sum: Sum }) {
  const paint = usePaint();
  const { values, weights } = sum.parts[0];
  const [v, w] = [maxAbs(values), maxAbs(weights)];
  return (
    <div className={values.length === 9 ? 'vd-nine' : 'vd-kernel'} role="img" aria-label={`${values.length} values, each times its weight`}>
      {values.map((q, i) => (
        <span key={i}>
          <i style={paint(q / v, 'signed')}>{num(q)}</i>
          <i style={paint(weights[i] / w, 'weight')}>×{num(weights[i], values.length === 9 ? 3 : 2)}</i>
        </span>
      ))}
    </div>
  );
}
interface Drawn {
  map: number;
  data: Float32Array;
}
/** The sum behind one cell, for any of the three kinds of filter. */
function Body({ kind, sum, out, before, side, drawn, steps, inSteps, inputs, foot }: { kind: Exclude<Step, 'pool'>; sum: Sum; out: Drawn; before?: Drawn; side: number; drawn: number; steps: number; inSteps: number; inputs: number; foot: ReactNode }) {
  const where = spot(sum, side, drawn);
  const film = filmOf(sum.t, steps);
  const n = sum.parts[0].values.length;
  const stride = inSteps / steps;
  const pic = (d: Drawn, name: string, note: string, width: number) => (
    <Shown name={name} note={note}>
      <Pic data={at(d.data, drawn, film)} rows={drawn} width={width} limit={maxAbs(d.data)} at={where.at} win={where.win} label={name} />
    </Shown>
  );
  const result = pic(out, 'Result', `map ${out.map}, step ${sum.t + 1} of ${steps}`, 150);
  const shown = sum.parts[0].values.reduce((s, q, i) => s + q * sum.parts[0].weights[i], 0);
  return (
    <>
      {kind === 'space' ? (
        <div className="vd-row vd-row--even">
          {before && pic(before, 'Input', `map ${before.map}`, 150)}
          <Kernel sum={sum} />
          {result}
        </div>
      ) : (
        <div className={kind === 'one' ? 'vd-row s3-side' : undefined}>
          {kind === 'one' ? (
            result
          ) : (
            <div className="vd-row vd-row--even">
              {before && pic(before, 'Input', `map ${before.map}, the middle step`, 150)}
              {result}
            </div>
          )}
          <Table sum={sum} inputs={inputs} first={sum.t * stride - (n >> 1)} steps={inSteps} />
        </div>
      )}
      <p className="vd-eq">
        {kind === 'space' && (
          <>
            {n} products of map {sum.parts[0].map}: {num(shown, 3)}, the other {inputs - 1} maps {signed(sum.rest)} = {num(sum.z, 3)}
            <br />
          </>
        )}
        <Result sum={sum} />
      </p>
      <p className="nx-card-foot">{foot}</p>
    </>
  );
}

const STEM: Record<StemKey, { title: string; inputs: number; side: number; drawn: number; steps: number; inSteps: number; before?: StemKey; foot: string }> = {
  space1: { title: 'First look at space', inputs: 3, side: 112, drawn: 28, steps: 64, inSteps: 64, foot: 'The 7×7 filter stays inside one frame. It moves 2 pixels at a time. Pixels are rescaled first, and outside the frame counts as 0.' },
  time1: { title: 'First look at time', inputs: 64, side: 112, drawn: 28, steps: 32, inSteps: 64, before: 'space1', foot: 'The filter stays on one spot and looks at 7 frames. It moves 2 frames at a time, so 64 steps become 32. All cards show the strongest spot of a map, away from the edges.' },
  one: { title: 'Mix the maps', inputs: 64, side: 56, drawn: 28, steps: 32, inSteps: 32, foot: 'A 1×1 filter looks at one spot at one moment, but at all maps.' },
  space2: { title: 'Second look at space', inputs: 64, side: 56, drawn: 28, steps: 32, inSteps: 32, before: 'one', foot: 'A 3×3 filter inside one step in time.' },
  time2: { title: 'Second look at time', inputs: 192, side: 56, drawn: 28, steps: 32, inSteps: 32, before: 'space2', foot: 'The same spot in three steps in time, over all 192 maps.' },
};
export const STEM_CARD = 640;
export function StemCard({ x, y, net, clip, id, row, onClose }: { x: number; y: number; net: Net; clip: Pack<ClipMeta>; id: StemKey; row: number; onClose: () => void }) {
  const s = STEM[id];
  const c = net.stem[id];
  const sum = c.sums[row];
  const before = s.before && { map: net.stem[s.before].maps[row], data: net.stem[s.before].data[row] };
  if (id === 'space1') {
    const film = filmOf(sum.t, 64);
    const [p] = sum.parts;
    const shown = p.values.reduce((t, q, i) => t + q * p.weights[i], 0);
    return (
      <Card x={x} y={y} w={760} title={`${s.title}, filter ${c.maps[row]}`} onClose={onClose} foot={s.foot}>
        <div className="vd-row">
          <Shown name={`Frame ${sum.t + 1}`} note={`${COLORS[p.map]} counts most here`}>
            <Pic rows={224} width={180} at={{ row: sum.row * 2 - 3, col: sum.col * 2 - 3 }} win={7} label="Frame">
              <Shot pixels={clip.get('pixels').data} side={SIDE} at={film} />
            </Pic>
          </Shown>
          <Kernel sum={sum} />
          <Shown name="Result" note="(112, 112)">
            <Pic data={at(c.data[row], 28, film)} rows={28} width={180} limit={maxAbs(c.data[row])} {...spot(sum, 112, 28)} label="Result" />
          </Shown>
        </div>
        <p className="vd-eq">
          49 products in {COLORS[p.map]}: {num(shown, 3)}, the other two colours {signed(sum.rest)} = {num(sum.z, 3)}
          <br />
          <Result sum={sum} />
        </p>
      </Card>
    );
  }
  return (
    <Card x={x} y={y} w={id === 'time1' ? 700 : STEM_CARD} title={`${s.title}, filter ${c.maps[row]}`} onClose={onClose}>
      <Body kind={CELLS[id] === 1 ? 'one' : id === 'space2' ? 'space' : 'time'} sum={sum} out={{ map: c.maps[row], data: c.data[row] }} before={before} side={s.side} drawn={s.drawn} steps={s.steps} inSteps={s.inSteps} inputs={s.inputs} foot={s.foot} />
    </Card>
  );
}

/** One layer of values per step in time. The largest one goes on. */
function Peaks({ peak, shape }: { peak: Peak; shape: [number, number] }) {
  const paint = usePaint();
  const [layers, side] = shape;
  const inside = peak.values.map((v) => (v < 0 ? 0 : v));
  const top = maxAbs(inside) || 1;
  const best = inside.indexOf(Math.max(...inside));
  return (
    <div className="vd-row vd-row--even">
      {Array.from({ length: layers }, (_, k) => (
        <Shown key={k} name={layers === 1 ? 'One step in time' : ['Step before', 'This step', 'Step after'][layers === 2 ? k + 1 : k]}>
          <div className="s3-peaks" style={{ gridTemplateColumns: `repeat(${side}, 50px)` }}>
            {inside.slice(k * side * side, (k + 1) * side * side).map((v, i) => (
              <i key={i} data-best={k * side * side + i === best || undefined} style={paint(v / top, 'signed')}>
                {peak.values[k * side * side + i] < 0 ? '·' : num(v)}
              </i>
            ))}
          </div>
        </Shown>
      ))}
    </div>
  );
}
export const POOLS = [
  { name: 'after the first pair', shape: [1, 3] as [number, number], text: 'It keeps the largest of 3 × 3 cells and moves 2 cells at a time. The maps get half as wide. Time stays as it is.' },
  { name: 'after the second pair', shape: [1, 3] as [number, number], text: 'It keeps the largest of 3 × 3 cells and moves 2 cells at a time. The maps get half as wide. Time stays as it is.' },
  { name: 'after module 3c', shape: [3, 3] as [number, number], text: 'Now the largest of 3 steps × 3 × 3 cells goes on. Width, height and time are all halved: 32 steps become 16.' },
  { name: 'after module 4f', shape: [2, 2] as [number, number], text: 'The largest of 2 steps × 2 × 2 cells goes on. 16 steps become 8, and the maps are 7 cells wide.' },
];
export function PoolCard({ x, y, net, index, onClose }: { x: number; y: number; net: Net; index: number; onClose: () => void }) {
  const p = net.pools[index];
  const { name, shape, text } = POOLS[index];
  return (
    <Card x={x} y={y} w={560} title={`Max pooling ${name}`} onClose={onClose} foot={`${text} These are values of map ${p.map}. A dot lies outside the map.`}>
      <Peaks peak={p} shape={shape} />
      <p className="vd-eq">
        the largest = <b>{num(p.value, 3)}</b>
      </p>
    </Card>
  );
}

export type Tab = Step | 'count';
export const MODULE_CARD = 620;
const STEP_NAMES: Record<Step, string> = { one: '1×1', space: 'Space', time: 'Time', pool: 'Pool' };
export const PATH_NAMES = ['only 1×1', 'space and time', 'space and time, small', 'pool'];
export function ModuleCard({ x, y, model, net, index, row, tab, onTab, onClose }: { x: number; y: number; model: Pack<ModelMeta>; net: Net; index: number; row: number; tab: Tab; onTab: (t: Tab) => void; onClose: () => void }) {
  const m = model.meta.modules[index];
  const lane = LANE[row];
  const path = PATHS[lane];
  const cell = net.modules[index][row];
  const now = tab === 'count' ? 'count' : path.includes(tab) ? tab : path[0];
  const options = [...path.map((value, i) => ({ value: value as Tab, label: `${i + 1}. ${STEP_NAMES[value]}` })), { value: 'count' as Tab, label: 'Count weights' }];
  const prev = now !== 'count' && path.indexOf(now) > 0 ? cell[path[path.indexOf(now) - 1]] : undefined;
  const inputs = now === 'space' ? m.one[lane] : now === 'time' ? m.wide[lane - 1] : m.in;
  const feet = {
    one: lane === 0 ? 'This path only mixes the maps, at one spot and one moment. Its result goes straight to the end of the module.' : lane === 3 ? 'After the pooling, a 1×1 filter makes fewer maps.' : `The 1×1 filter first makes fewer maps: ${m.in} become ${m.one[lane]}. That keeps the next step small. The result is one of the numbers in the next card.`,
    space: 'A 3×3 filter inside one step in time. It knows nothing about the other steps.',
    time: 'The filter stays on one spot and compares three steps in time. It sees no neighbours in space.',
  };
  return (
    <Card x={x} y={y} w={MODULE_CARD} title={now === 'count' ? `Module ${m.name}, all four paths` : `Module ${m.name}, path ${lane + 1}: ${PATH_NAMES[lane]}`} onClose={onClose}>
      <div className="vd-tabs">
        <Choice label="Step" hideLabel value={now} onChange={onTab} options={options} />
      </div>
      {now === 'count' ? (
        <Count m={m} model={model} />
      ) : now === 'pool' ? (
        <>
          <Peaks peak={cell.pool!.peak!} shape={[3, 3]} />
          <p className="vd-eq">
            the largest of 27 = <b>{num(cell.pool!.peak!.value, 3)}</b>
          </p>
          <p className="nx-card-foot">Values of input map {cell.pool!.map}. The largest one in space and time goes on. The step moves 1 cell at a time, so the size stays the same. A dot lies outside the map.</p>
        </>
      ) : (
        <Body key={now} kind={now} sum={cell[now]!.sum!} out={cell[now]!} before={prev} side={m.side} drawn={m.side} steps={m.steps} inSteps={m.steps} inputs={inputs} foot={feet[now]} />
      )}
    </Card>
  );
}
function Count({ m, model }: { m: Module; model: Pack<ModelMeta> }) {
  const rows = weigh(m);
  const sum = (k: 'split' | 'whole' | 'out') => rows.reduce((t, r) => t + r[k], 0);
  const { split, whole } = model.meta;
  return (
    <>
      <table className="vd-table">
        <thead>
          <tr>
            <th scope="col">Path</th>
            <th scope="col">Maps</th>
            <th scope="col">Weights, split</th>
            <th scope="col">With 3×3×3 filters</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, j) => (
            <tr key={j}>
              <td>
                {j + 1}: {j === 0 ? `${m.in} → ${m.one[0]}` : j === 3 ? `pool, ${m.in} → ${m.one[3]}` : `${m.in} → ${m.one[j]} → ${m.wide[j - 1]} → ${m.wide[j - 1]}`}
              </td>
              <td>{r.out}</td>
              <td>{count(r.split)}</td>
              <td>{count(r.whole)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td>Together</td>
            <td>{count(sum('out'))}</td>
            <td>{count(sum('split'))}</td>
            <td>{count(sum('whole'))}</td>
          </tr>
        </tbody>
      </table>
      <p className="vd-verdict">
        The results of the four paths are put in one pile: {rows.map((r) => r.out).join(' + ')} = <b>{count(sum('out'))} maps</b>. The next part gets all of them.
      </p>
      <p className="nx-card-foot">
        A 3×3×3 filter has 27 weights for every input map. The split needs 9 for space and then 3 for time. Over the whole network, the filters that look at space and time need {(split / 1e6).toFixed(1)} million weights instead of {(whole / 1e6).toFixed(1)} million.
      </p>
    </>
  );
}

/** One score per class and moment. Their mean is the answer. */
export function MomentCard({ x, y, model, clip, film, onClose }: { x: number; y: number; model: Pack<ModelMeta>; clip: Pack<ClipMeta>; film: { at: number; set: (t: number) => void }; onClose: () => void }) {
  const { classes, why, probs, expSum } = clip.meta;
  const scores = clip.get('moments').data;
  const top = maxAbs(scores);
  const now = Math.min(6, film.at >> 1);
  const best = Array.from({ length: 7 }, (_, k) => classes.reduce((a, _c, j) => (scores[j * 7 + k] > scores[a * 7 + k] ? j : a), 0));
  return (
    <Card x={x} y={y} w={780} title="A score for every moment" onClose={onClose} foot={`The 8 last steps are averaged in pairs, which gives 7 moments. Each one gets scores for all 400 actions, and the answer uses their mean. The outlined number is the largest of its column. Every moment stands for 16 frames of the clip, but its maps have also seen the frames around it.`}>
      <table className="vd-table s3-moments">
        <thead>
          <tr>
            <th scope="col">Action</th>
            {best.map((_, k) => (
              <th scope="col" key={k} data-now={k === now || undefined}>
                <button type="button" onClick={() => film.set(k * 2 + 1)} aria-label={`Moment ${k + 1}`}>
                  <Shot pixels={clip.get('pixels').data} side={SIDE} at={k * 2 + 1} />
                  {k + 1}
                </button>
              </th>
            ))}
            <th scope="col">Mean</th>
          </tr>
        </thead>
        <tbody>
          {classes.map((c, j) => (
            <tr key={c}>
              <td>{model.meta.names[c]}</td>
              {best.map((b, k) => (
                <td key={k} data-best={b === j || undefined}>
                  <Tile v={scores[j * 7 + k]} top={top} />
                </td>
              ))}
              <td>{num(why[j].score, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vd-eq">
        softmax for {model.meta.names[classes[0]]}: e<sup>{num(why[0].score)}</sup> ÷ sum over all 400 = {Math.round(Math.exp(why[0].score)).toLocaleString('en')} ÷ {Math.round(expSum).toLocaleString('en')} = <b>{pct(probs[0])}</b>
      </p>
    </Card>
  );
}

export function RunChoice({ run, onRun }: { run: string; onRun: (r: string) => void }) {
  return <Choice label="Frames" hideLabel value={run} onChange={onRun} options={RUNS.map((r) => ({ value: r.id, label: r.label }))} />;
}
/** The experiment: the same network with fewer frames. All real runs. */
export function LengthCard({ x, y, model, clip, run, onRun, onClose }: { x: number; y: number; model: Pack<ModelMeta>; clip: Pack<ClipMeta>; run: string; onRun: (r: string) => void; onClose: () => void }) {
  const { names, runs: used } = model.meta;
  const { runs, classes } = clip.meta;
  const now = runs.find((r) => r.id === run)!;
  const text = RUNS.find((r) => r.id === run)!.text;
  const inUse = new Set(used[run]);
  return (
    <Card x={x} y={y} w={620} title="How many frames does it need?" onClose={onClose} foot="S3D has no fixed clip length: all filters slide over time, and the scores are averaged at the end. Every row is a real run of the whole network in PyTorch. With every second or fourth frame, the motion looks 2 or 4 times as fast.">
      <div className="vd-tabs">
        <RunChoice run={run} onRun={onRun} />
      </div>
      <div className="s3-ticks" role="img" aria-label={`The network gets ${text}`}>
        {Array.from({ length: FRAMES }, (_, i) => (
          <i key={i} data-on={inUse.has(i) || undefined} />
        ))}
      </div>
      <p className="s3-used">The network gets {text}.</p>
      <Bars label="Best five answers" items={now.best.map(([c, value]) => ({ name: names[c], value, strong: c === classes[0] }))} />
      <table className="vd-table s3-runs">
        <thead>
          <tr>
            <th scope="col">It gets</th>
            <th scope="col">Best answer</th>
            <th scope="col">Share</th>
            <th scope="col">{names[classes[0]]}</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} data-now={r.id === run || undefined}>
              <td>{RUNS.find((q) => q.id === r.id)!.label}</td>
              <td>{names[r.best[0][0]]}</td>
              <td>{pct(r.best[0][1])}</td>
              <td>{pct(r.probs[0])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}
