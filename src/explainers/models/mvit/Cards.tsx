import type { ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Bars, Choice, maxAbs, num, pct } from '../../ui';
import { Pic, Shown, Tile, signed } from '../video-resnet/parts';
import { Shot, usePaint, type Film } from '../video-resnet/video';
import { KEY, NUMBERS, PLACES, SIDE, STEPS, cost, covered, drawnSide, place, runOf, slice, type ClipMeta, type Cover, type ModelMeta, type Net, type Who } from './data';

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
const WHEN = ['frame before', 'first frame', 'second frame'];
/** A key as step and place. The class token is key 0. */
const where = (key: number, side: number) => (key === 0 ? 'class token' : `step ${Math.floor((key - 1) / (side * side)) + 1}, row ${Math.floor(((key - 1) % (side * side)) / side) + 1}, column ${((key - 1) % side) + 1}`);

/** One frame with shares over its 7 × 7 places. */
export function Seen({ pixels, step, shares, peak, width, now, label }: { pixels: ArrayLike<number>; step: number; shares: Float32Array; peak: number; width: number; now?: boolean; label?: string }) {
  return (
    <div className="mv-seen" data-now={now || undefined} style={{ width, height: width }} role="img" aria-label={label ?? `Shares in step ${step + 1}`}>
      <Shot pixels={pixels} side={SIDE} at={step * 2} />
      <div>
        {Array.from(slice(shares, KEY, step), (v, i) => (
          <i key={i} style={{ opacity: Math.min(1, v / peak) * 0.92 }} />
        ))}
      </div>
    </div>
  );
}

export function PatchCard({ x, y, model, clip, net, onClose }: Shared) {
  const { patch: p, place: pl } = clip.meta;
  const sums = clip.get('patch.sums').data;
  const values = clip.get('patch.values').data;
  const weights = clip.get('patch.weights').data;
  const paint = usePaint();
  const [v, w] = [maxAbs(values), maxAbs(weights)];
  const map = net.patch[model.meta.patch.indexOf(p.map)];
  return (
    <Card x={x} y={y} w={780} title="From pixels to tokens" onClose={onClose} foot={`Every token starts as ${NUMBERS} numbers, one from each of ${NUMBERS} filters. This is number ${p.map} of the token in the middle of the picture. A filter covers 7×7 pixels in 3 frames. It moves 4 pixels and 2 frames at a time, so there are 8 steps of 56 × 56 tokens. The grid shows the frame and colour that add most.`}>
      <div className="vd-row">
        <Shown name={`Frame ${p.frame + 1}`} note={COLORS[p.color].toLowerCase()}>
          <Pic rows={224} width={180} at={{ row: p.row * 4 - 3, col: p.col * 4 - 3 }} win={7} label="Frame">
            <Shot pixels={clip.get('pixels').data} side={SIDE} at={p.frame} />
          </Pic>
        </Shown>
        <div className="vd-kernel" role="img" aria-label="49 pixels, each times its weight">
          {Array.from(values, (q, i) => (
            <span key={i}>
              <i style={paint(q / v, 'signed')}>{num(q)}</i>
              <i style={paint(weights[i] / w, 'weight')}>×{num(weights[i])}</i>
            </span>
          ))}
        </div>
        <Shown name={`Number ${p.map}`} note="for all tokens of this step">
          <Pic data={slice(map, 28, pl[0])} rows={28} width={180} limit={maxAbs(map)} at={{ row: p.row / 2 - 0.5, col: p.col / 2 - 0.5 }} win={2} label="Result" />
        </Shown>
      </div>
      <table className="vd-table mv-sums">
        <thead>
          <tr>
            <th scope="col">49 products each</th>
            {WHEN.map((n, j) => (
              <th scope="col" key={n}>
                {n} ({pl[0] * 2 + j})
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {COLORS.map((c, i) => (
            <tr key={c}>
              <td>{c}</td>
              {WHEN.map((n, j) => (
                <td key={n}>{i === p.color && j === p.part ? <b>{num(sums[i * 3 + j], 3)}</b> : num(sums[i * 3 + j], 3)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vd-eq">
        all nine {num(sums.reduce((t, q) => t + q, 0), 3)}, bias {signed(p.bias)} = <b>{num(p.value, 3)}</b>
      </p>
    </Card>
  );
}

export type Tab = 'look' | 'pool' | 'match' | 'mix' | 'mlp' | 'cost';
export const BLOCK_CARD = 660;
const TABS: Array<{ value: Tab; label: string }> = [
  { value: 'look', label: 'Who looks where' },
  { value: 'pool', label: '1. Pool' },
  { value: 'match', label: '2. Match' },
  { value: 'mix', label: '3. Mix' },
  { value: 'mlp', label: '4. MLP' },
  { value: 'cost', label: 'Count' },
];
type BlockProps = Shared & { index: number; tab: Tab; who: Who; head: number | null; onTab: (t: Tab) => void; onWho: (w: Who) => void; onHead: (h: number | null) => void };
export function BlockCard(p: BlockProps) {
  const e = p.clip.meta.examples[p.index];
  const token = 'the middle of the picture in step 5';
  return (
    <Card x={p.x} y={p.y} w={BLOCK_CARD} title={`Block ${p.index + 1}`} onClose={p.onClose}>
      <div className="vd-tabs">
        <Choice label="Part" hideLabel value={p.tab} onChange={p.onTab} options={TABS} />
      </div>
      {p.tab === 'look' && <LookTab {...p} />}
      {p.tab === 'pool' && <PoolTab {...p} />}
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
            {num(e.match.sum, 3)} ÷ √{NUMBERS} {signed(e.match.pos[0])} (height) {signed(e.match.pos[1])} (width) {signed(e.match.pos[2])} (time) = {num(e.match.score, 3)}
            <br />
            softmax: e<sup>{num(e.match.score)}</sup> ÷ sum over {count(STEPS * e.keySide ** 2 + 1)} keys = {num(Math.exp(e.match.score))} ÷ {num(e.match.expSum)} = <b>{pct(e.match.share)}</b>
          </p>
          <p className="nx-card-foot">
            The query of {token} meets the place it likes most: {where(e.key, e.keySide)} of {e.keySide} × {e.keySide}. {p.model.meta.blocks[p.index].heads > 1 ? `This is head ${e.head + 1} of ${p.model.meta.blocks[p.index].heads}. ` : ''}The model also learned what a distance in height, width and time is worth, and adds it.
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
                <tr key={k}>
                  <td>{where(k, e.keySide)}</td>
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
                <td colSpan={3}>The other {count(STEPS * e.keySide ** 2 + 1 - 4)} keys</td>
                <td>{num(e.mix.rest, 3)}</td>
              </tr>
              <tr data-sum="">
                <td colSpan={3}>Mix</td>
                <td>{num(e.mix.sum, 3)}</td>
              </tr>
            </tbody>
          </table>
          <p className="vd-eq">
            mix {num(e.mix.sum, 3)}, the query itself {signed(e.mix.own)} = <b>{num(e.mix.value, 3)}</b>
          </p>
          <p className="nx-card-foot">Every place hands over its value, as much as its share says. MViT adds the query once more, because pooling has blurred the picture. Then a last layer mixes the heads, and the input of the block is added.</p>
        </>
      )}
      {p.tab === 'mlp' && <MlpTab {...p} />}
      {p.tab === 'cost' && <CostTab {...p} />}
    </Card>
  );
}

function LookTab({ model, clip, net, film, index, who, head, onWho, onHead }: BlockProps) {
  const b = model.meta.blocks[index];
  const step = film.at >> 1;
  const shares = net.look(index, who, step, head);
  const peak = Math.max(...shares);
  const best = shares.indexOf(peak);
  const pixels = clip.get('pixels').data;
  return (
    <>
      <div className="vd-row vd-row--top">
        <div className="mv-ask">
          <div className="mv-places" role="group" aria-label="Choose who looks">
            <Shot pixels={pixels} side={SIDE} at={film.at} />
            <div>
              {Array.from({ length: PLACES * PLACES }, (_, i) => (
                <button key={i} type="button" aria-pressed={who === i} aria-label={`Place in row ${Math.floor(i / PLACES) + 1}, column ${(i % PLACES) + 1}`} onClick={() => onWho(i)} />
              ))}
            </div>
          </div>
          <button type="button" className="xp-btn" aria-pressed={who === 'class'} onClick={() => onWho('class')}>
            Class token
          </button>
        </div>
        <div className="mv-steps">
          {Array.from({ length: STEPS }, (_, t) => (
            <span key={t}>
              <Seen pixels={pixels} step={t} shares={shares} peak={peak} width={98} now={t === step} />
              step {t + 1}
            </span>
          ))}
        </div>
      </div>
      {who === 'class' && b.heads > 1 && (
        <div className="vd-tabs mv-heads">
          <Choice label="Head" value={head ?? -1} onChange={(h) => onHead(h < 0 ? null : h)} options={[{ value: -1, label: 'Mean' }, ...Array.from({ length: b.heads }, (_, value) => ({ value, label: value + 1 }))]} />
        </div>
      )}
      <p className="vd-verdict">
        {who === 'class' ? 'The class token collects the answer.' : `This place asks in step ${step + 1}.`} It looks most at step {Math.floor(best / 49) + 1}, with {pct(peak)} for the darkest place.
      </p>
      <p className="nx-card-foot">
        Click a place in the left picture to let it ask. Darker purple means a larger share.{who !== 'class' && b.heads > 1 ? ` The shares are the mean of ${b.heads} heads.` : ''}
        {b.keySide === 14 ? ' This block has 14 × 14 keys in each step. Here four neighbours are added up.' : ''}
      </p>
    </>
  );
}

function PoolTab({ clip, net, index, model }: BlockProps) {
  const e = clip.meta.examples[index];
  const b = model.meta.blocks[index];
  const a = clip.get(`b${index}.pool27`).data;
  const paint = usePaint();
  const [v, w] = [maxAbs(a.subarray(0, 27)), maxAbs(a.subarray(27))];
  const picture = (maps: Float32Array[], side: number, name: string) => (
    <Shown name={name} note={`${side} × ${side} places`}>
      <Pic data={slice(maps[0], drawnSide(side), clip.meta.place[0])} rows={drawnSide(side)} width={96} limit={maxAbs(maps[0])} label={name} />
    </Shown>
  );
  const d = net.blocks[index];
  return (
    <>
      <div className="vd-row vd-row--even">
        {picture(d.q, b.side, 'Queries')}
        {picture(d.k, b.keySide, 'Keys')}
        {picture(d.v, b.keySide, 'Values')}
      </div>
      <div className="vd-row vd-row--even mv-cube">
        {['step before', 'this step', 'step after'].map((name, t) => (
          <Shown key={name} name={name}>
            <div className="vd-nine mv-nine">
              {Array.from({ length: 9 }, (_, i) => (
                <span key={i}>
                  <i style={paint(a[t * 9 + i] / v, 'signed')}>{num(a[t * 9 + i])}</i>
                  <i style={paint(a[27 + t * 9 + i] / w, 'weight')}>×{num(a[27 + t * 9 + i])}</i>
                </span>
              ))}
            </div>
          </Shown>
        ))}
      </div>
      <p className="vd-eq">
        27 products = {num(e.pool.sum, 3)}
        <br />
        layer norm: {num(e.pool.sum, 3)} × {num(e.pool.slope, 3)} {signed(e.pool.shift)} = <b>{num(e.pool.value, 3)}</b>
      </p>
      <p className="nx-card-foot">
        This is number {e.pool.chan} of one key. A small filter gathers 27 neighbours in space and time into one.{' '}
        {b.strideK > 1 ? `It moves ${b.strideK} places at a time, so ${b.from} × ${b.from} places become ${b.keySide} × ${b.keySide}.` : 'Here it moves one place at a time.'} Queries {b.strideQ > 1 ? `are pooled too, to ${b.side} × ${b.side}. That makes the next block smaller.` : 'keep their size in this block.'} Time always keeps its 8 steps.
      </p>
    </>
  );
}

function MlpTab({ clip, net, index, model, film }: BlockProps) {
  const e = clip.meta.examples[index].mlp;
  const b = model.meta.blocks[index];
  const maps = net.blocks[index].out;
  const map = maps[model.meta.stage[b.stage].indexOf(e.chan)];
  const s = drawnSide(b.side);
  const [t, r, c] = clip.meta.place;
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
          <Pic data={slice(map, s, film.at >> 1)} rows={s} width={150} limit={maxAbs(map)} at={film.at >> 1 === t ? { row: place(r, s), col: place(c, s) } : null} label="Result" />
        </Shown>
      </div>
      <p className="vd-eq">
        before {num(e.before, 3)}, change {signed(e.sum)} = <b>{num(e.value, 3)}</b>
      </p>
      <p className="nx-card-foot">
        Now each token works alone. Its {b.dim} numbers become {count(4 * b.dim)}, go through GELU and come back to {b.dim}. The marked place is the middle of the picture in step 5. {b.inDim !== b.dim ? `This block also makes the lists longer: from ${b.inDim} to ${b.dim} numbers.` : ''}
      </p>
    </>
  );
}

function CostTab({ model, index }: BlockProps) {
  const b = model.meta.blocks[index];
  const c = cost(b);
  const all = model.meta.blocks.map(cost);
  const sum = (k: 'pooled' | 'full') => all.reduce((t, q) => t + q[k], 0);
  const rows: Array<[ReactNode, number, number, number]> = [
    ['With pooling', c.queries, c.keys, c.pooled],
    ['Without pooling', c.before, c.before, c.full],
  ];
  return (
    <>
      <table className="vd-table">
        <thead>
          <tr>
            <th scope="col">Block {index + 1}, each head</th>
            <th scope="col">Queries</th>
            <th scope="col">Keys</th>
            <th scope="col">Comparisons</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, q, k, v], i) => (
            <tr key={i}>
              <td>{name}</td>
              <td>{count(q)}</td>
              <td>× {count(k)}</td>
              <td>{count(v)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vd-verdict">
        Here pooling saves a factor of <b>{count(c.full / c.pooled)}</b>. Over all 16 blocks, one head makes {count(sum('pooled') / 1e6)} million comparisons instead of {count(sum('full') / 1e6)} million.
      </p>
      <p className="nx-card-foot">Counted from the sizes, with the class token. “Without” means the same tokens go into the block, but every token meets every other one. We only counted this and did not run it.</p>
    </>
  );
}

const COVERS: Array<{ value: Cover; label: string }> = [
  { value: 'none', label: 'Whole clip' },
  { value: 'most', label: 'Cover most seen' },
  { value: 'least', label: 'Cover least seen' },
];
export function CoverChoice({ cover, onCover }: { cover: Cover; onCover: (c: Cover) => void }) {
  return <Choice label="Clip parts" hideLabel value={cover} onChange={onCover} options={COVERS} />;
}
const AMOUNTS = ['10%', '25%', '50%'];
/** The experiment: hide what the class token looks at most, or least. All real runs. */
export function CoverCard({ x, y, model, clip, net, cover, amount, onCover, onAmount, onClose }: Shared & { cover: Cover; amount: number; onCover: (c: Cover) => void; onAmount: (a: number) => void }) {
  const { names } = model.meta;
  const meta = clip.meta;
  const run = runOf(meta, cover, amount);
  const hidden = covered(net.order, cover, model.meta.cover[amount]);
  const best = meta.classes[0];
  const cell = (r: { probs: number[]; best: Array<[number, number]> }) => (
    <>
      {pct(r.probs[0])}
      {r.best[0][0] !== best && <small> {names[r.best[0][0]]}</small>}
    </>
  );
  return (
    <Card x={x} y={y} w={640} title="Cover what it looks at" onClose={onClose} foot="A covered place is 32 × 32 pixels in two frames, set to plain grey. We ranked the 392 places by the shares of the class token in the last block. Every answer is a real run of the whole network in PyTorch.">
      <div className="vd-tabs">
        <CoverChoice cover={cover} onCover={onCover} />
        {cover !== 'none' && <Choice label="How much" value={amount} onChange={onAmount} options={AMOUNTS.map((label, value) => ({ value, label }))} />}
      </div>
      <div className="mv-covered">
        {Array.from({ length: STEPS }, (_, t) => (
          <div key={t} className="mv-seen" role="img" aria-label={`Step ${t + 1}`}>
            <Shot pixels={clip.get('pixels').data} side={SIDE} at={t * 2} />
            <div>
              {Array.from({ length: KEY * KEY }, (_, i) => (
                <i key={i} data-hidden={hidden.has(t * 49 + i) || undefined} />
              ))}
            </div>
          </div>
        ))}
      </div>
      <Bars label="Best five answers" items={run.best.map(([c, value]) => ({ name: names[c], value, strong: c === best }))} />
      <table className="vd-table mv-runs">
        <thead>
          <tr>
            <th scope="col">Share of {names[best]}</th>
            {AMOUNTS.map((a) => (
              <th scope="col" key={a}>
                {a} covered
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {(['most', 'least'] as const).map((k) => (
            <tr key={k} data-now={k === cover || undefined}>
              <td>{k === 'most' ? 'Most seen places' : 'Least seen places'}</td>
              {meta[k].map((r, i) => (
                <td key={i}>{cell(r)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="vd-verdict">With the whole clip it is {pct(meta.probs[0])}.</p>
    </Card>
  );
}
