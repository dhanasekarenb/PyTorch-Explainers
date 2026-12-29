import type { ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels } from '../../net';
import { Bars, Choice, maxAbs, num, pct } from '../../ui';
import { Pic, Shown, Tile, signed } from '../video-resnet/parts';
import { Shot, usePaint, type Film } from '../video-resnet/video';
import { FRAMES, NUMBERS, PLACES, SEATS, SIDE, STEP, STEPS, WIN, cuts, drawnSide, place, reach, shareOf, slice, token, windowOf, type ClipMeta, type Mode, type ModelMeta, type Net } from './data';

export interface Shared {
  x: number;
  y: number;
  model: Pack<ModelMeta>;
  clip: Pack<ClipMeta>;
  net: Net;
  film: Film;
  onClose: () => void;
}
const count = (v: number) => Math.round(v).toLocaleString('en');
const COLORS = ['Red', 'Green', 'Blue'];
const where = ([t, r, c]: readonly number[]) => `step ${t + 1}, row ${r + 1}, column ${c + 1}`;
const TOKEN = `the middle of the picture in step ${STEP + 1}`;

/** One step of the clip with the window of the marked token. Purple shows the shares. */
export function InWindow({ pixels, step, side, origin, shares, peak, at, now }: { pixels: ArrayLike<number>; step: number; side: number; origin: readonly number[]; shares: Float32Array; peak: number; at: readonly number[]; now?: boolean }) {
  const layer = step - origin[0];
  const inside = layer >= 0 && layer < WIN[0];
  const p = (v: number) => `${(v / side) * 100}%`;
  return (
    <div className="s4-step" data-now={now || undefined} data-out={!inside || undefined}>
      <Shot pixels={pixels} side={SIDE} at={step * 2} />
      {inside && (
        <span className="s4-window" style={{ top: p(origin[1]), left: p(origin[2]), width: p(WIN[2]), height: p(WIN[1]) }}>
          <Pixels data={shares.subarray(layer * 49, (layer + 1) * 49) as Float32Array} rows={7} cols={7} scale="share" limit={peak} />
        </span>
      )}
      {step === at[0] && <i className="s4-mark" style={{ top: p(at[1] + 0.5), left: p(at[2] + 0.5) }} />}
    </div>
  );
}
/** The frame cut into windows, and the time line cut the same way. */
export function Grid({ pixels, side, shift, frame, at, origin }: { pixels: ArrayLike<number>; side: number; shift: number[]; frame: number; at: readonly number[]; origin: readonly number[] }) {
  const p = (v: number) => `${(v / side) * 100}%`;
  return (
    <div className="s4-grid" role="img" aria-label={`Picture cut into windows of 7 by 7 tokens${shift[1] ? ', moved by 3' : ''}`}>
      <Shot pixels={pixels} side={SIDE} at={frame} />
      {cuts(side, 1, shift[1]).map((c) => (
        <span key={c}>
          <i style={{ top: 0, bottom: 0, left: p(c) }} />
          <i style={{ left: 0, right: 0, top: p(c) }} />
        </span>
      ))}
      <b style={{ top: p(Math.max(0, origin[1])), left: p(Math.max(0, origin[2])), width: p(Math.min(side, origin[2] + 7) - Math.max(0, origin[2])), height: p(Math.min(side, origin[1] + 7) - Math.max(0, origin[1])) }} />
      <i className="s4-mark" style={{ top: p(at[1] + 0.5), left: p(at[2] + 0.5) }} />
    </div>
  );
}
export function TimeLine({ shift, at, origin }: { shift: number[]; at: readonly number[]; origin: readonly number[] }) {
  const edges = new Set(cuts(STEPS, 0, shift[0]));
  return (
    <div className="s4-time" role="img" aria-label={`16 steps in time, cut after ${[...edges].join(' and ')}`}>
      {Array.from({ length: STEPS }, (_, t) => (
        <i key={t} data-cut={edges.has(t) || undefined} data-in={(t >= origin[0] && t < origin[0] + 8) || undefined} data-now={t === at[0] || undefined} />
      ))}
    </div>
  );
}

export function PatchCard({ x, y, clip, net, model, onClose }: Shared) {
  const p = clip.meta.patch;
  const sums = clip.get('patch.sums').data;
  const values = clip.get('patch.values').data;
  const weights = clip.get('patch.weights').data;
  const paint = usePaint();
  const [v, w] = [maxAbs(values), maxAbs(weights)];
  const map = net.patch[model.meta.patch.indexOf(p.map)];
  return (
    <Card x={x} y={y} w={690} title="From pixels to tokens" onClose={onClose} foot={`Every token starts as 96 numbers, one from each of 96 filters. This is number ${p.map} of ${TOKEN}. A filter covers 2 frames of 4 × 4 pixels, and the pieces do not overlap. The tiles show the frame and colour that add most.`}>
      <div className="vd-row">
        <Shown name={`Frame ${STEP * 2 + 1 + p.part}`} note={COLORS[p.color].toLowerCase()}>
          <Pic rows={FRAMES * 7} width={180} at={{ row: 112, col: 112 }} win={4} label="Frame">
            <Shot pixels={clip.get('pixels').data} side={SIDE} at={STEP * 2 + p.part} />
          </Pic>
        </Shown>
        <div className="vd-nine s4-four" role="img" aria-label="16 pixels, each times its weight">
          {Array.from(values, (q, i) => (
            <span key={i}>
              <i style={paint(q / v, 'signed')}>{num(q)}</i>
              <i style={paint(weights[i] / w, 'weight')}>×{num(weights[i])}</i>
            </span>
          ))}
        </div>
        <Shown name={`Number ${p.map}`} note="for all tokens of this step">
          <Pic data={slice(map, 28, STEP)} rows={28} width={180} limit={maxAbs(map)} at={{ row: 14, col: 14 }} win={1} label="Result" />
        </Shown>
      </div>
      <table className="vd-table s4-sums">
        <thead>
          <tr>
            <th scope="col">16 products each</th>
            <th scope="col">frame {STEP * 2 + 1}</th>
            <th scope="col">frame {STEP * 2 + 2}</th>
          </tr>
        </thead>
        <tbody>
          {COLORS.map((c, i) => (
            <tr key={c}>
              <td>{c}</td>
              {[0, 1].map((j) => (
                <td key={j}>{i === p.color && j === p.part ? <b>{num(sums[i * 2 + j], 3)}</b> : num(sums[i * 2 + j], 3)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vd-eq">
        all six {num(sums.reduce((t, q) => t + q, 0), 3)}, bias {signed(p.bias)} = {num(p.sum, 3)}
        <br />
        layer norm: {num(p.sum, 3)} × {num(p.slope, 3)} {signed(p.shift)} = <b>{num(p.value, 3)}</b>
      </p>
    </Card>
  );
}

export type Tab = 'look' | 'match' | 'mix' | 'mlp' | 'cost';
export const BLOCK_CARD = 620;
const TABS: Array<{ value: Tab; label: string }> = [
  { value: 'look', label: 'The window' },
  { value: 'match', label: '1. Match' },
  { value: 'mix', label: '2. Mix' },
  { value: 'mlp', label: '3. MLP' },
  { value: 'cost', label: 'Count' },
];
type BlockProps = Shared & { index: number; tab: Tab; who: number; onTab: (t: Tab) => void; onWho: (w: number) => void };
export function BlockCard(p: BlockProps) {
  const e = p.clip.meta.examples[p.index];
  const b = p.model.meta.blocks[p.index];
  return (
    <Card x={p.x} y={p.y} w={BLOCK_CARD} title={`Block ${p.index + 1}${p.index % 2 ? ', windows moved' : ''}`} onClose={p.onClose}>
      <div className="vd-tabs">
        <Choice label="Part" hideLabel value={p.tab} onChange={p.onTab} options={TABS} />
      </div>
      {p.tab === 'look' && <LookTab {...p} />}
      {p.tab === 'match' && (
        <>
          <table className="vd-table">
            <thead>
              <tr>
                <th scope="col">Number</th>
                <th scope="col">Query</th>
                <th scope="col">Key</th>
                <th scope="col">Product</th>
              </tr>
            </thead>
            <tbody>
              {e.match.chans.map((c, i) => (
                <tr key={c}>
                  <td>{c}</td>
                  <td>
                    <Tile v={e.match.q[i]} top={maxAbs(e.match.q)} />
                  </td>
                  <td>
                    <Tile v={e.match.k[i]} top={maxAbs(e.match.k)} times />
                  </td>
                  <td>{num(e.match.q[i] * e.match.k[i], 3)}</td>
                </tr>
              ))}
              <tr>
                <td colSpan={3}>The other {NUMBERS - 4} numbers</td>
                <td>{num(e.match.rest, 3)}</td>
              </tr>
              <tr data-sum="">
                <td colSpan={3}>Sum</td>
                <td>{num(e.match.sum, 3)}</td>
              </tr>
            </tbody>
          </table>
          <p className="vd-eq">
            {num(e.match.sum, 3)} ÷ √{NUMBERS}, position {signed(e.match.pos)} = {num(e.match.score, 3)}
            <br />
            softmax: e<sup>{num(e.match.score)}</sup> ÷ sum over the window = {num(Math.exp(e.match.score))} ÷ {num(e.match.expSum)} = <b>{pct(e.match.share)}</b>
          </p>
          <p className="nx-card-foot">
            The query of {TOKEN} meets the key it likes most: {where(e.key)}. This is head {e.head + 1} of {b.heads}. The model also learned a number for each distance inside a window, in steps, rows and columns. It adds that number.
          </p>
        </>
      )}
      {p.tab === 'mix' && (
        <>
          <table className="vd-table">
            <thead>
              <tr>
                <th scope="col">Key</th>
                <th scope="col">Share</th>
                <th scope="col">Value, number {e.mix.chan}</th>
                <th scope="col">Adds</th>
              </tr>
            </thead>
            <tbody>
              {e.mix.keys.map((k, i) => (
                <tr key={where(k)}>
                  <td>{where(k)}</td>
                  <td>
                    <Tile v={e.mix.shares[i]} top={Math.max(...e.mix.shares)} scale="share" d={3} />
                  </td>
                  <td>
                    <Tile v={e.mix.values[i]} top={maxAbs(e.mix.values)} times />
                  </td>
                  <td>{num(e.mix.shares[i] * e.mix.values[i], 3)}</td>
                </tr>
              ))}
              <tr>
                <td colSpan={3}>The other {SEATS - 4} places of the window</td>
                <td>{num(e.mix.rest, 3)}</td>
              </tr>
              <tr data-sum="">
                <td colSpan={3}>Mix</td>
                <td>{num(e.mix.value, 3)}</td>
              </tr>
            </tbody>
          </table>
          <p className="nx-card-foot">Each place of the window hands over its value, as much as its share says. Then a last layer mixes the {b.heads} heads, and the input of the block is added. Tokens outside the window add nothing.</p>
        </>
      )}
      {p.tab === 'mlp' && <MlpTab {...p} />}
      {p.tab === 'cost' && <CostTab {...p} />}
    </Card>
  );
}

function LookTab({ model, clip, net, film, index, who, onWho }: BlockProps) {
  const b = model.meta.blocks[index];
  const step = film.at >> 1;
  const at = token(who, step, b.side);
  const origin = windowOf(at, b.shift);
  const shares = net.look(index, who, step);
  const peak = Math.max(...shares);
  const best = shares.indexOf(peak);
  const pixels = clip.get('pixels').data;
  const bounds = [0, 1, 2].map((i) => [Math.max(0, origin[i]), Math.min(i ? b.side : STEPS, origin[i] + WIN[i])]);
  const seats = bounds.reduce((t, [a, z]) => t * (z - a), 1);
  return (
    <>
      <div className="vd-row vd-row--top">
        <div className="s4-ask">
          <div className="s4-places" role="group" aria-label="Choose the token that asks">
            <Grid pixels={pixels} side={b.side} shift={b.shift} frame={film.at} at={at} origin={origin} />
            <div>
              {Array.from({ length: PLACES * PLACES }, (_, i) => (
                <button key={i} type="button" aria-pressed={who === i} aria-label={`Place in row ${Math.floor(i / PLACES) + 1}, column ${(i % PLACES) + 1}`} onClick={() => onWho(i)} />
              ))}
            </div>
          </div>
          <TimeLine shift={b.shift} at={at} origin={origin} />
        </div>
        <div className="s4-steps">
          {Array.from({ length: STEPS }, (_, t) => (
            <InWindow key={t} pixels={pixels} step={t} side={b.side} origin={origin} shares={shares} peak={peak} at={at} now={t === step} />
          ))}
        </div>
      </div>
      <div className="s4-layers">
        {Array.from({ length: WIN[0] }, (_, l) => (
          <span key={l} data-empty={origin[0] + l < 0 || origin[0] + l >= STEPS || undefined}>
            <i>
              <Pixels data={shares.subarray(l * 49, (l + 1) * 49) as Float32Array} rows={7} cols={7} scale="share" limit={peak} />
            </i>
            {origin[0] + l >= 0 && origin[0] + l < STEPS ? `step ${origin[0] + l + 1}` : 'no step'}
          </span>
        ))}
      </div>
      <p className="vd-verdict">
        This token sees only its own window: steps {bounds[0][0] + 1} to {bounds[0][1]}, rows {bounds[1][0] + 1} to {bounds[1][1]}, columns {bounds[2][0] + 1} to {bounds[2][1]}. It looks most at step {origin[0] + Math.floor(best / 49) + 1}, with {pct(peak)}.
      </p>
      <p className="nx-card-foot">
        Click a third of the picture to move the token, or a frame below to move it in time. The bottom row shows the window up close. Darker purple means a larger share, the mean of {b.heads} heads.
        {seats < SEATS ? ` At the edge the window is cut: ${count(seats)} places are left of ${SEATS}.` : ''}
        {index === 11 ? ' The picture now fits into one window, so only time still moves.' : ''}
      </p>
    </>
  );
}

function MlpTab({ clip, net, index, model, film }: BlockProps) {
  const e = clip.meta.examples[index].mlp;
  const b = model.meta.blocks[index];
  const map = net.out[index][model.meta.stage[b.stage].indexOf(e.chan)];
  const s = drawnSide(b.side);
  const c = place(1, s);
  return (
    <>
      <div className="vd-row">
        <table className="vd-table">
          <thead>
            <tr>
              <th scope="col">Inner number</th>
              <th scope="col">Value</th>
              <th scope="col">Weight</th>
              <th scope="col">Adds</th>
            </tr>
          </thead>
          <tbody>
            {e.hidden.map((h, i) => (
              <tr key={h}>
                <td>{h}</td>
                <td>
                  <Tile v={e.values[i]} top={maxAbs(e.values)} />
                </td>
                <td>
                  <Tile v={e.weights[i]} top={maxAbs(e.weights)} scale="weight" times />
                </td>
                <td>{num(e.values[i] * e.weights[i], 3)}</td>
              </tr>
            ))}
            <tr>
              <td colSpan={3}>The other {count(4 * b.dim - 4)}, and bias {num(e.bias, 3)}</td>
              <td>{num(e.rest + e.bias, 3)}</td>
            </tr>
            <tr data-sum="">
              <td colSpan={3}>Change</td>
              <td>{num(e.sum, 3)}</td>
            </tr>
          </tbody>
        </table>
        <Shown name={`Number ${e.chan}`} note={`after the block, step ${(film.at >> 1) + 1}`}>
          <Pic data={slice(map, s, film.at >> 1)} rows={s} width={140} limit={maxAbs(map)} at={film.at >> 1 === STEP ? { row: c, col: c } : null} label="Result" />
        </Shown>
      </div>
      <p className="vd-eq">
        before {num(e.before, 3)}, change {signed(e.sum)} = <b>{num(e.value, 3)}</b>
      </p>
      <p className="nx-card-foot">
        Now each token works alone. Its {b.dim} numbers become {count(4 * b.dim)}, go through GELU and come back to {b.dim}. The marked place is {TOKEN}.
      </p>
    </>
  );
}

function CostTab({ model, index }: BlockProps) {
  const tokens = (side: number) => STEPS * side * side;
  const b = model.meta.blocks[index];
  const n = tokens(b.side);
  const all = (f: (t: number) => number) => model.meta.blocks.reduce((t, q) => t + f(tokens(q.side)), 0);
  const rows: Array<[ReactNode, number, number]> = [
    ['With windows', SEATS, n * SEATS],
    ['Without windows', n, n * n],
  ];
  return (
    <>
      <table className="vd-table">
        <thead>
          <tr>
            <th scope="col">Block {index + 1}, each head</th>
            <th scope="col">Tokens</th>
            <th scope="col">Keys for each</th>
            <th scope="col">Comparisons</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, k, v], i) => (
            <tr key={i}>
              <td>{name}</td>
              <td>{count(n)}</td>
              <td>× {count(k)}</td>
              <td>{count(v)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vd-verdict">
        Here windows save a factor of <b>{count(n / SEATS)}</b>. Over all 12 blocks, one head makes {count(all((t) => t * SEATS) / 1e6)} million comparisons instead of {count(all((t) => t * t) / 1e6)} million.
      </p>
      <p className="nx-card-foot">Counted from the sizes. A window has 8 × 7 × 7 = {SEATS} places. “Without” means that every token meets every other one. We only counted this and did not run it.</p>
    </>
  );
}

const CORNERS = ['Top left', 'Bottom left', 'Top right', 'Bottom right'];
export function MergeCard({ x, y, model, clip, index, onClose }: Shared & { index: number }) {
  const g = clip.meta.merged[index];
  const after = model.meta.blocks.find((b) => b.stage === index + 1)!;
  const list = after.dim / 2;
  return (
    <Card x={x} y={y} w={520} title="Merge 2 × 2 tokens" onClose={onClose} foot={`Four neighbours become one token. Their lists of ${list} are joined to ${4 * list} numbers, normed, and weighed to make ${after.dim}. The picture shrinks from ${after.side * 2} × ${after.side * 2} to ${after.side} × ${after.side} places. Time keeps its 16 steps. The table shows ${TOKEN}.`}>
      <table className="vd-table">
        <thead>
          <tr>
            <th scope="col">Neighbour</th>
            <th scope="col">Largest part: value</th>
            <th scope="col">Weight</th>
            <th scope="col">All {list} add</th>
          </tr>
        </thead>
        <tbody>
          {CORNERS.map((c, i) => (
            <tr key={c}>
              <td>{c}</td>
              <td>
                <Tile v={g.values[i]} top={maxAbs(g.values)} />
              </td>
              <td>
                <Tile v={g.weights[i]} top={maxAbs(g.weights)} scale="weight" times />
              </td>
              <td>{num(g.sums[i], 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={3}>Number {g.chan} of the new token</td>
            <td>{num(g.value, 3)}</td>
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

const MODES: Array<{ value: Mode; label: string }> = [
  { value: 'on', label: 'Windows shift' },
  { value: 'space', label: 'Not in space' },
  { value: 'time', label: 'Not in time' },
  { value: 'none', label: 'No shift' },
];
/** The experiment: the same weights, but the windows stay where they are. */
export function ShiftCard({ x, y, model, clip, film, who, mode, onMode, onClose }: Shared & { who: number; mode: Mode; onMode: (m: Mode) => void }) {
  const { blocks, names } = model.meta;
  const { runs, classes } = clip.meta;
  const step = film.at >> 1;
  const rows: Mode[] = mode === 'on' ? ['on', 'none'] : ['on', mode];
  const label = (m: Mode) => MODES.find((q) => q.value === m)!.label;
  return (
    <Card x={x} y={y} w={760} title="What the shift is for" onClose={onClose} foot={`Purple marks the tokens that the marked token can have changed, in step ${step + 1}. The percentages count all 16 steps. We follow the windows by rule. For the middle token we checked it in PyTorch, with all shifts and with none: we made its pixels grey and looked which tokens changed. The answers are real runs with the same weights. The model learned with shifts, so this is not a model trained without them.`}>
      <div className="vd-tabs">
        <Choice label="Windows" hideLabel value={mode} onChange={onMode} options={MODES} />
      </div>
      <div className="s4-reach">
        <span />
        {blocks.map((_, i) => (
          <small key={i}>{i + 1}</small>
        ))}
        {rows.map((m) => (
          <div key={m}>
            <b>{label(m)}</b>
            {reach(blocks, who, step, m).map((map, i) => (
              <span key={i}>
                <i>
                  <Pixels data={slice(map, blocks[i].side, step)} rows={blocks[i].side} cols={blocks[i].side} scale="share" limit={1} />
                </i>
                {pct(shareOf(map))}
              </span>
            ))}
          </div>
        ))}
      </div>
      <Bars label="Best answers" items={runs[mode].best.slice(0, 3).map(([c, value]) => ({ name: names[c], value, strong: c === classes[0] }))} />
      <table className="vd-table s4-runs">
        <thead>
          <tr>
            <th scope="col">Share of {names[classes[0]]}</th>
            {MODES.map((m) => (
              <th scope="col" key={m.value}>
                {m.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>This clip</td>
            {MODES.map((m) => (
              <td key={m.value}>{m.value === mode ? <b>{pct(runs[m.value].probs[0])}</b> : pct(runs[m.value].probs[0])}</td>
            ))}
          </tr>
        </tbody>
      </table>
    </Card>
  );
}
