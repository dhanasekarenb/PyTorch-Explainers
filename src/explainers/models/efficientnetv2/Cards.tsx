import { useMemo, useState, type CSSProperties } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, maxAbs, num } from '../../ui';
import { AddBar, After, Cells, Curve, HowDial, Pic, Runs, Shown, Verdict, plus, sized, whole } from '../mobilenet-v3/shared/cards';
import { BLOCKS, EVERY, SMALL, SPOTS, runsOf, stepsOf, sumOf, wholes, type Change, type FusedBlock, type Kind, type Mode, type ModelMeta, type Net, type PhotoMeta, type SplitBlock } from './data';

interface Place {
  x: number;
  y: number;
  onClose: () => void;
}
const half = (i: number, side: number) => Math.floor(((i + 0.5) / SPOTS) * side);
/** One of the 6 × 6 spots that can be explained, as a cell of a picture with `side` cells. */
export const spotIn = (k: number, side: number): Cell => ({ row: half(Math.floor(k / SPOTS), side), col: half(k % SPOTS, side) });
const nearest = (c: Cell, side: number) => Math.floor((c.row / side) * SPOTS) * SPOTS + Math.floor((c.col / side) * SPOTS);
function useSpot(values: Float32Array) {
  const strongest = useMemo(() => values.reduce((m, v, i) => (v > values[m] ? i : m), 0), [values]);
  const [picked, setPicked] = useState<{ of: Float32Array; k: number } | null>(null);
  return [picked?.of === values ? picked.k : strongest, (k: number) => setPicked({ of: values, k })] as const;
}

/* ---------------------------------------------------------------- first layer */

const COLORS = ['Red', 'Green', 'Blue'];
export function FirstCard({ first, pixels, row, channel, ...place }: Place & { first: Net['first']; pixels: Float32Array; row: number; channel: number }) {
  const [k, setK] = useSpot(first.values[row]);
  const side = Math.sqrt(pixels.length / 3);
  const planes = useMemo(() => COLORS.map((_, c) => Float32Array.from({ length: side * side }, (_, i) => pixels[i * 3 + c] / 255)), [pixels, side]);
  const w = first.line.weight(row);
  const subs = COLORS.map((_, c) => first.win[k].subarray(c * 9, c * 9 + 9).reduce((t, v, i) => t + v * w[c * 9 + i], 0));
  const sum = first.sums[row][k];
  const [slope, shift] = [first.line.slope[row], first.line.shift[row]];
  return (
    <Card {...place} w={690} title={`First layer, filter ${channel}`} foot="The photo has 384 × 384 pixels, almost three times as many as 224 × 224. In each cell the top number is the pixel and the bottom number is the weight. The filter moves 2 pixels at a time. Point at a picture to choose one of 36 spots.">
      <div className="m3-conv">
        <div className="m3-colors">
          {planes.map((p, c) => (
            <div key={c}>
              <Shown name={COLORS[c]}>
                <Pic data={p} side={side} size={80} scale="gray" limit={1} at={spotIn(k, side)} win={2} onCell={(q) => setK(nearest(q, side))} label={`${COLORS[c]} part of the photo`} />
              </Shown>
              <Cells values={first.win[k].subarray(c * 9, c * 9 + 9)} weights={w.subarray(c * 9, c * 9 + 9)} top={2.7} wTop={maxAbs(w)} size={46} />
              <code>= {num(subs[c])}</code>
            </div>
          ))}
        </div>
        <div className="m3-side">
          <Shown name="New map" note={sized(192)}>
            <Pic data={first.pics[row]} side={SMALL} size={120} at={spotIn(k, SMALL)} onCell={(q) => setK(nearest(q, SMALL))} label="The map this filter makes" />
          </Shown>
          <p className="m3-eq">
            {num(subs[0])} {plus(subs[1])} {plus(subs[2])} = {num(sum, 3)}
          </p>
          <After sum={sum} slope={slope} shift={shift} curve="silu" />
          <Curve kind="silu" z={sum * slope + shift} />
        </div>
      </div>
    </Card>
  );
}

/* ---------------------------------------------------------------- the fused 3×3 */

export function FusedCard({ b, row, channel, channels, ...place }: Place & { b: FusedBlock; row: number; channel: number; channels: number[] }) {
  const [k, setK] = useSpot(b.made[row]);
  const n = channels.length;
  const adds = channels.map((_, j) => b.adds(row, k, j));
  const others = b.others[row][k];
  const sum = b.sums[row][k];
  const sweep = useSweep(n + 3, 900, `${b.index}-${row}`);
  const now = Math.min(sweep.at, n - 1);
  const w = b.line.weight(row);
  const seen = (i: number): CSSProperties => ({ opacity: sweep.at >= i ? 1 : 0.28 });
  const top = maxAbs([...adds, others]);
  const values = channels.map((_, j) => b.at(k, j));
  const vTop = Math.max(...values.map(maxAbs));
  const [slope, shift] = [b.line.slope[row], b.line.shift[row]];
  return (
    <Card
      {...place}
      w={740}
      title={`Block ${b.index + 1}: one normal 3×3 filter, new map ${channel}`}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={
        <>
          A normal filter reads 3 × 3 cells of <b>every</b> map that comes in: {b.in} × 9 = {whole(b.in * 9)} numbers for one new value. {b.widen ? `The block makes ${b.wide} maps this way, so widening and filtering are one step.` : `This block does not widen, so this one step is the whole block.`} It takes {whole(9 * b.in * b.wide)} weights. There are no dials in a fused block.
          {b.stride === 2 && ' This filter moves 2 cells at a time, so the map gets half as wide.'}
        </>
      }
    >
      <div className="e2-fused">
        <table className="m3-sum">
          <thead>
            <tr>
              <th scope="col">Map</th>
              <th scope="col">Adds</th>
              <th aria-hidden="true" />
            </tr>
          </thead>
          <tbody>
            {channels.map((c, j) => (
              <tr key={c} style={seen(j)} data-now={now === j || undefined} onPointerEnter={() => sweep.set(j)}>
                <td>
                  <span className="m3-mini">
                    <Pixels data={b.inPics[j]} rows={SMALL} cols={SMALL} />
                  </span>
                  {c}
                </td>
                <td>{num(adds[j], 3)}</td>
                <td className="m3-bar-cell">
                  <AddBar v={adds[j]} top={top} />
                </td>
              </tr>
            ))}
            <tr style={seen(n)} data-sum="">
              <td>Other {b.in - n} maps</td>
              <td>{num(others, 3)}</td>
              <td className="m3-bar-cell">
                <AddBar v={others} top={top} />
              </td>
            </tr>
            <tr style={seen(n + 1)} data-sum="">
              <td>Sum</td>
              <td>{num(sum, 3)}</td>
              <td />
            </tr>
          </tbody>
        </table>
        <div className="m3-side">
          <Shown name={`Map ${channels[now]} comes in`} note={sized(b.from)}>
            <Pic data={b.inPics[now]} side={SMALL} size={110} at={spotIn(k, SMALL)} onCell={(c) => setK(nearest(c, SMALL))} label={`Map ${channels[now]} that comes in`} />
          </Shown>
          <div className="e2-cells">
            <Cells values={values[now]} weights={w.subarray(now * 9, now * 9 + 9)} top={vTop} wTop={maxAbs(w)} size={56} />
          </div>
          <p className="m3-eq">
            9 products = {num(adds[now], 3)}
          </p>
        </div>
        <div className="m3-side">
          <Shown name="New map" note={`${sized(b.side)}, point to choose a spot`}>
            <Pic data={b.widePics[row]} side={SMALL} size={110} at={spotIn(k, SMALL)} onCell={(c) => setK(nearest(c, SMALL))} label="The new map" />
          </Shown>
          <div style={seen(n + 2)}>
            <After sum={sum} slope={slope} shift={shift} curve="silu" />
            <Curve kind="silu" z={sum * slope + shift} h={92} />
          </div>
        </div>
      </div>
    </Card>
  );
}

/* ---------------------------------------------------------------- dials */

export function DialCard({ b, row, channel, ...place }: Place & { b: SplitBlock; row: number; channel: number }) {
  const sweep = useSweep(5, 1500, `${b.index}-${row}`);
  return (
    <Card {...place} w={715} title={`Block ${b.index + 1}: the dial of map ${channel}`} playing={sweep.playing} onPlay={sweep.toggle} foot={`Each of the ${whole(b.wide)} maps gets a dial this way, as in EfficientNet V1. The dials read averages of whole maps, so they run once per picture. They are part of the split blocks only.`}>
      <HowDial b={b} d={b.dials!} row={row} at={sweep.at} set={sweep.set} />
    </Card>
  );
}

/* ---------------------------------------------------------------- two kinds of block */

export type Tab = 'kinds' | 'clock' | 'mix' | 'out';
interface Experiment {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  index: number;
  change: Change;
  onChange: (c: Change) => void;
}
export const changeText = (c: NonNullable<Change>) => (c.mode === 'skip' ? (c.block === EVERY ? 'All blocks with a shortcut are left out' : `Block ${c.block + 1} is left out`) : c.block === EVERY ? 'All dials stand at 1' : `The dials of block ${c.block + 1} stand at 1`);
const TITLES: Record<Tab, string> = { kinds: 'The same job, built in two ways', clock: 'Which kind trains faster?', mix: 'Why not one kind everywhere?', out: 'Take parts out' };
export function KindCard({ tab, onTab, x, y, onClose, ...e }: Place & Experiment & { tab: Tab; onTab: (t: Tab) => void }) {
  return (
    <Card x={x} y={y} w={690} title={TITLES[tab]} onClose={onClose}>
      <div className="m3-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'kinds', label: 'Two kinds' },
            { value: 'clock', label: 'Training time' },
            { value: 'mix', label: 'The mix' },
            { value: 'out', label: 'Take parts out' },
          ]}
        />
      </div>
      {tab === 'kinds' && <Kinds model={e.model} index={e.index} />}
      {tab === 'clock' && <Clock model={e.model} index={e.index} />}
      {tab === 'mix' && <Mix model={e.model} />}
      {tab === 'out' && <TakeOut {...e} />}
    </Card>
  );
}
const NAMES: Record<Kind, string> = { fused: 'Fused', split: 'Split' };
const short = (v: number) => (v >= 1e5 ? `${(v / 1e6).toFixed(2)} M` : whole(v));

function Kinds({ model, index }: { model: Pack<ModelMeta>; index: number }) {
  const b = model.meta.blocks[index];
  const kinds: Kind[] = ['fused', 'split'];
  const steps = kinds.map((k) => stepsOf(b, k));
  const top = Math.max(...steps.flat().map((s) => s.mults));
  const ms = model.meta.steps[index];
  const [f, s] = steps.map(sumOf);
  return (
    <>
      <div className="e2-kinds">
        {kinds.map((kind, j) => {
          const real = b.fused === (kind === 'fused');
          return (
            <section key={kind} data-real={real || undefined}>
              <h3>
                {NAMES[kind]} <span>{real ? `block ${index + 1} is this kind` : 'the other kind, for comparison'}</span>
              </h3>
              <table className="e2-table">
                <thead>
                  <tr>
                    <th scope="col">Step</th>
                    <th scope="col">Weights</th>
                    <th scope="col">Multiplications</th>
                  </tr>
                </thead>
                <tbody>
                  {steps[j].map((q) => (
                    <tr key={q.name}>
                      <th scope="row">
                        {q.name}
                        <small>{q.note}</small>
                      </th>
                      <td>{short(q.weights)}</td>
                      <td>
                        {short(q.mults)}
                        <i className="e2-bar" style={{ width: `${(q.mults / top) * 100}%` }} />
                      </td>
                    </tr>
                  ))}
                </tbody>
                <tfoot>
                  <tr>
                    <th scope="row">Together</th>
                    <td>{short(sumOf(steps[j]).weights)}</td>
                    <td>{short(sumOf(steps[j]).mults)}</td>
                  </tr>
                  <tr>
                    <th scope="row">One training step</th>
                    <td colSpan={2}>{num(ms[j], 1)} milliseconds</td>
                  </tr>
                </tfoot>
              </table>
            </section>
          );
        })}
      </div>
      <p className="nx-card-foot">
        Both turn {b.in} maps into {b.out}. Fused needs {num(f.mults / s.mults, 1)} times the multiplications and {num(f.weights / s.weights, 1)} times the weights of split. {ms[0] < ms[1] ? 'Still, fused trains faster here.' : 'Here fused also trains slower.'} The time is for forward and backward with 8 pictures on one graphics card.
      </p>
    </>
  );
}

function Clock({ model, index }: { model: Pack<ModelMeta>; index: number }) {
  const m = model.meta;
  const rows = runsOf(m);
  const top = Math.max(...m.steps.flat());
  const pitch = 658 / rows.length;
  const label = (ks: number[]) => (ks.length > 1 ? `${ks[0] + 1}-${ks.at(-1)! + 1}` : `${ks[0] + 1}`);
  const late = rows.filter((r) => !r.fused && m.steps[r.ks[0]][0] < m.steps[r.ks[0]][1]).map((r) => r.ks[0] + 1);
  const change = rows.findIndex((r) => !r.fused) * pitch;
  return (
    <>
      <svg className="m3-runs" viewBox="0 0 658 256" width={658} height={256} role="img" aria-label={`Milliseconds for one training step: ${rows.map((r) => `blocks ${label(r.ks)}: fused ${num(m.steps[r.ks[0]][0], 1)}, split ${num(m.steps[r.ks[0]][1], 1)}`).join('; ')}`}>
        <text x={0} y={11}>Milliseconds for one training step of one block</text>
        <rect className="e2-fill" x={420} y={2} width={11} height={11} />
        <text x={436} y={12}>built fused</text>
        <rect className="e2-pale" x={520} y={2} width={11} height={11} />
        <text x={536} y={12}>built split</text>
        {rows.map((r, i) => {
          const pair = m.steps[r.ks[0]];
          const x = i * pitch;
          return (
            <g key={i}>
              {r.ks.includes(index) && <rect className="e2-here" x={x + 1} y={24} width={pitch - 2} height={209} rx={5} />}
              {pair.map((v, j) => {
                const h = (v / top) * 150;
                return (
                  <g key={j}>
                    <rect className={j ? 'e2-pale' : 'e2-fill'} x={x + pitch / 2 - 22 + j * 23} y={208 - h} width={21} height={h} />
                    <text x={x + pitch / 2 - 11.5 + j * 23} y={203 - h} textAnchor="middle" fontWeight={v === Math.min(...pair) ? 800 : 400}>
                      {num(v, v < 10 ? 1 : 0)}
                    </text>
                  </g>
                );
              })}
              <text x={x + pitch / 2} y={225} textAnchor="middle">
                {label(r.ks)}
              </text>
            </g>
          );
        })}
        <path className="e2-switch" d={`M${change} 22V250`} />
        <text x={change - 8} y={250} textAnchor="end">the network uses fused</text>
        <text x={change + 8} y={250}>the network uses split</text>
      </svg>
      <p className="nx-card-foot">
        Every shape of block in the network was built as both kinds and trained for a moment with 8 pictures. In the early blocks the fused kind is faster, although it multiplies far more. A graphics card is good at one big normal filter and less good at many small ones that each touch one map. Later there are many maps, and then the fused kind has too much
        to do. Blocks {late.join(' and ')}, which make the maps smaller, are exceptions here: fused is faster there too. These are the fastest of many runs on one laptop card ({m.card.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '')}). Other hardware gives other times.
      </p>
    </>
  );
}

function Mix({ model }: { model: Pack<ModelMeta> }) {
  const w = wholes(model.meta);
  const rows = [
    ['The real mix', '10 fused, 30 split', w.mixed],
    ['All 40 split', 'as in V1', w.split],
    ['All 40 fused', 'no cheap filters', w.fused],
  ] as const;
  const kinds: Array<[string, (v: (typeof rows)[number][2]) => number, (v: number) => string]> = [
    ['Weights', (v) => v.weights, (v) => `${num(v / 1e6, 1)} million`],
    ['Multiplications', (v) => v.mults, (v) => `${num(v / 1e9, 1)} billion`],
    ['Training step', (v) => v.ms, (v) => `${whole(v)} ms`],
  ];
  return (
    <>
      <table className="e2-table e2-mix">
        <thead>
          <tr>
            <th scope="col">Blocks</th>
            {kinds.map(([name]) => (
              <th key={name} scope="col">
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, note, v], i) => (
            <tr key={name} data-now={i === 0 || undefined}>
              <th scope="row">
                {name}
                <small>{note}</small>
              </th>
              {kinds.map(([kind, of, show]) => (
                <td key={kind}>
                  {show(of(v))}
                  <i className="e2-bar" style={{ width: `${(of(v) / Math.max(...rows.map((r) => of(r[2])))) * 100}%` }} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        These are sums over the 40 blocks. The times of the single blocks were measured one by one and added up. The mix needs {num(w.mixed.mults / w.split.mults, 1)} times the multiplications of the all-split network, but its blocks train in {whole((1 - w.mixed.ms / w.split.ms) * 100)}% less time. It has almost as few weights, because early blocks have few maps. Fusing the late blocks
        too would make the network {num(w.fused.weights / w.mixed.weights, 1)} times as large and slower. An automatic search that measured training speed found the real mix. The other two networks were only counted and timed, not trained, so this says nothing about how often they would be right.
      </p>
    </>
  );
}

const LABELS = [...Array.from({ length: BLOCKS }, (_, i) => String(i + 1)), 'all'];
function TakeOut({ model, photo, index, change, onChange }: Experiment) {
  const { off, classes, probs } = photo.meta;
  const { names, kept } = model.meta;
  const mode: Mode = change?.mode ?? 'skip';
  const pick = (v: string) => onChange(v === 'none' ? null : { mode: v as Mode, block: change?.block === EVERY || !off[v as Mode][index] ? EVERY : index });
  return (
    <>
      <div className="e2-hold">
        <Choice
          label="Run"
          value={change?.mode ?? 'none'}
          onChange={pick}
          options={[
            { value: 'none', label: 'The real network' },
            { value: 'skip', label: 'Leave out' },
            { value: 'open', label: 'Dials at 1' },
          ]}
        />
        {change && off[change.mode][index] && (
          <Choice
            label="Where"
            value={change.block === EVERY ? 'all' : 'one'}
            onChange={(v) => onChange({ ...change, block: v === 'all' ? EVERY : index })}
            options={[
              { value: 'one', label: `Block ${index + 1}` },
              { value: 'all', label: 'All' },
            ]}
          />
        )}
      </div>
      <Verdict run={change && off[change.mode][change.block]} classes={classes} probs={probs} names={names} lead={change ? `${changeText(change)}.` : 'Choose what to change.'} />
      <div className="e2-runs">
        <Runs runs={off[mode]} labels={LABELS} best={classes[0]} before={probs[0]} name={names[classes[0]]} now={change?.block ?? null} gapAt={[EVERY]} />
      </div>
      <p className="nx-card-foot">
        Each bar is one real run. A cross means another answer won, a dash means it cannot be done in that block. Over all five photos, {mode === 'skip' ? 'leaving out one block' : 'one block with its dials at 1'} kept the answer in {kept[mode][0]} of {kept[mode][1]} runs, and in {kept[mode][2]} of 5 when it was done in every block.{' '}
        {mode === 'skip'
          ? 'Only blocks with a shortcut can be left out: their input goes on unchanged. In training, such blocks were left out at random now and then, so the network learned to cope. Block 1 was never left out in training, and it cannot be missed.'
          : 'The later layers expect maps that were turned down. The network was not trained again after the change.'}{' '}
        The maps on the board still show the untouched network.
      </p>
    </>
  );
}
