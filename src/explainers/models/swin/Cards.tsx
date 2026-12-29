import { useEffect, useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { gelu } from '../../engine/math';
import { Card, useSweep, type Cell } from '../../net';
import { Choice, Grid, Player, maxAbs, num, pct, reducedMotion, type Scale } from '../../ui';
import { CELLS, DIM, EVERY, MODES, VALUES, WIN, look, mean, pairs, patchOf, reach, sum, type Block, type Changed, type Look, type Mode, type ModelMeta, type Net, type PhotoMeta, type Place, type Size } from './data';
import { Patch, Pic, Picker, Seven, Shown, SumTable, WindowCut, WindowLines, photoUrl, plus, usePaint, useWalk } from './parts';

interface Base {
  x: number;
  y: number;
  onClose: () => void;
}
const sized = (side: number) => `(${side}, ${side})`;
const whole = (v: number) => v.toLocaleString('en');

/* ---------------------------------------------------------------- patch embedding */

const COLORS = ['Red', 'Green', 'Blue'];
export function EmbedCard({ x, y, net, row, channel, onClose }: Base & { net: Net; row: number; channel: number }) {
  const paint = usePaint();
  const walk = useWalk(56, 420, row);
  const { w, bias, slope, shift, raw, mean: means, sd, C } = net.embed;
  const mine = w.subarray(channel * 48, channel * 48 + 48);
  const wTop = maxAbs(mine);
  const { row: r, col: c } = walk.cell;
  const cells = net.planes.map((p) => Array.from({ length: 16 }, (_, i) => p[(r * 4 + (i >> 2)) * 224 + c * 4 + (i & 3)]));
  const subs = cells.map((a, k) => a.reduce((t, v, i) => t + v * mine[k * 16 + i], 0));
  const value = raw[walk.k * C + channel];
  const [m, s] = [means[walk.k], sd[walk.k]];
  return (
    <Card x={x} y={y} w={690} title={`Patch embedding, channel ${channel}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot="In each cell the top number is the pixel and the bottom number is the weight. The photo is cut into 56 × 56 patches of 4 × 4 pixels, which do not overlap. Each patch becomes 96 numbers this way.">
      <div className="sw-conv">
        <div className="sw-colors">
          {net.planes.map((p, k) => (
            <div key={k}>
              <Shown name={COLORS[k]}>
                <Pic data={p} side={224} size={80} at={{ row: r * 4, col: c * 4 }} win={4} onCell={walk.choose(224)} label={`${COLORS[k]} part of the photo`} />
              </Shown>
              <div className="sw-cells" style={{ gridTemplateColumns: 'repeat(4, 42px)' }} role="img" aria-label="16 pixels, each times its weight">
                {cells[k].map((v, i) => (
                  <span key={i}>
                    <i style={paint(v / 2.7, 'signed')}>{num(v)}</i>
                    <i style={paint(mine[k * 16 + i] / wTop, 'weight')}>×{num(mine[k * 16 + i])}</i>
                  </span>
                ))}
              </div>
              <code>= {num(subs[k])}</code>
            </div>
          ))}
        </div>
        <div className="sw-side">
          <Shown name="New map" note="(56, 56)">
            <Pic data={net.maps[row]} side={56} size={132} at={walk.cell} onCell={walk.choose(56)} label="The map this channel makes" />
          </Shown>
          <p className="sw-eq">
            {num(subs[0])} {plus(subs[1])} {plus(subs[2])}
            <br />
            {plus(bias[channel], 3)} (bias) = {num(value, 3)}
            <br />
            <span>layer norm: minus the average of the patch’s 96 numbers, divided by their spread, then two learned numbers</span>
            <br />({num(value, 3)} {plus(-m, 3)}) ÷ {num(s, 3)} = {num((value - m) / s, 3)}
            <br />× {num(slope[channel], 3)} {plus(shift[channel], 3)} = <b>{num(net.maps[row][walk.k], 3)}</b>
          </p>
        </div>
      </div>
    </Card>
  );
}

/* ---------------------------------------------------------------- attention in one window */

export type AttentionTab = 'one' | 'position' | 'all' | 'out';
export interface AttentionProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  block: Block;
  head: number;
  place: Place;
  now: Look;
  k: number;
  onK: (cell: number) => void;
  onQ: (cell: number) => void;
}
export const ATTENTION_CARD = 850;
const Strip = ({ name, data, limit, kind }: { name: string; data: Float32Array; limit: number; kind: 'q' | 'k' | 'v' | 'out' }) => (
  <div className="sw-strip" data-kind={kind}>
    <span>{name}</span>
    <Grid data={data} rows={data.length / 16} cols={16} limit={limit} label={`${name}, ${data.length} numbers`} />
  </div>
);

export function AttentionCard({ x, y, onClose, tab, onTab, ...p }: Base & AttentionProps & { tab: AttentionTab; onTab: (t: AttentionTab) => void }) {
  const sweep = useSweep(p.now.masked ? 6 * 7 + 16 : 5 * 7 + 16, 130, `${p.block.index}-${p.head}-${tab}`);
  return (
    <Card x={x} y={y} w={ATTENTION_CARD} title={`Block ${p.block.index + 1}, head ${p.block.kept[p.head] + 1}: attention in one window`} onClose={onClose} playing={sweep.playing} onPlay={tab === 'one' ? sweep.toggle : undefined}>
      <div className="sw-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'one', label: 'One patch, step by step' },
            { value: 'position', label: 'The learned position numbers' },
            { value: 'all', label: 'All 49 patches' },
            { value: 'out', label: 'From shares to a result' },
          ]}
        />
      </div>
      {tab === 'one' && <Steps {...p} sweep={sweep} />}
      {tab === 'position' && <Position {...p} />}
      {tab === 'all' && <Every {...p} />}
      {tab === 'out' && <Mixed {...p} />}
    </Card>
  );
}

function Steps({ photo, block, place, now, k, onK, onQ, sweep }: AttentionProps & { sweep: ReturnType<typeof useSweep> }) {
  const { cell: q, win } = place;
  const dotTop = maxAbs(now.dot);
  const top = maxAbs([...now.scaled, ...now.bias]);
  const blocked = now.mask[k] !== 0;
  const maps: Array<{ name: string; sub: string; data: Float32Array; limit: number; scale: Scale; value: string }> = [
    { name: 'Dot product', sub: 'do query and key match?', data: now.dot, limit: dotTop, scale: 'signed', value: num(now.dot[k]) },
    { name: `÷ √${DIM}`, sub: 'keeps numbers small', data: now.scaled, limit: top, scale: 'signed', value: num(now.scaled[k]) },
    { name: '+ position', sub: 'learned, for each step', data: now.bias, limit: top, scale: 'signed', value: num(now.bias[k]) },
    ...(now.masked ? [{ name: '+ mask', sub: 'blocks other parts', data: now.mask, limit: 100, scale: 'signed' as const, value: num(now.mask[k], 0) }] : []),
    { name: 'Softmax', sub: 'shares, 100% together', data: now.share, limit: Math.max(...now.share), scale: 'share', value: pct(now.share[k]) },
  ];
  const pixels = photo.get('pixels').data;
  const pick = (c: number) => (sweep.set(200), onK(c));
  const size = now.masked ? 140 : 168;
  return (
    <>
      <div className="sw-steps">
        {maps.map((m, i) => (
          <figure key={m.name}>
            <figcaption>
              <b>{m.name}</b>
              <span>{m.sub}</span>
            </figcaption>
            <Seven data={m.data} size={size} limit={m.limit} scale={m.scale} q={q} k={k} upTo={sweep.playing ? Math.max(0, sweep.at + 1 - i * 7) * 7 : undefined} onPick={pick} label={`${m.name} for the 49 patches`} />
            <span className="sw-value">{m.value}</span>
          </figure>
        ))}
      </div>
      <div className="sw-pair">
        <Shown name="The window" note="click a patch to let it look">
          <Picker side={WIN} size={128} at={{ row: Math.floor(q / WIN), col: q % WIN }} onPick={(c) => onQ(c.row * WIN + c.col)} label="The window">
            <WindowCut pixels={pixels} side={block.side} shift={block.shift} win={win} size={128} q={q} k={k} mask={now.masked} />
          </Picker>
        </Shown>
        <div>
          <Strip name="Query" kind="q" data={now.query as Float32Array} limit={maxAbs(now.query)} />
          <Strip name="Key" kind="k" data={now.key(k) as Float32Array} limit={maxAbs(now.key(k))} />
          <p className="sw-small">
            The <mark>yellow</mark> patch looks and sends its query. The patch with the white frame answers with its key. Click a square above to ask another patch.
          </p>
        </div>
        <p className="sw-calc">
          multiply {DIM} pairs, add = {num(now.dot[k])}
          <br />
          {num(now.dot[k])} ÷ {num(Math.sqrt(DIM))} = {num(now.scaled[k])}
          <br />
          {num(now.scaled[k])} {plus(now.bias[k])} {blocked && '− 100 '}= {num(now.score[k])}
          <br />e to that power = {small(Math.exp(now.score[k]))}
          <br />÷ {small(now.total)} (all 49) = <mark>{pct(now.share[k])}</mark>
        </p>
      </div>
      <p className="nx-card-foot">
        {now.masked
          ? 'This window was put together from parts of the photo that do not touch. The mask adds −100 for patches of another part, so their share is as good as 0.'
          : 'Before this step the numbers of every patch are rescaled (layer norm). Then learned weights turn them into a query, a key and a value.'}
      </p>
    </>
  );
}
const small = (v: number): ReactNode => {
  if (v < 1e4 && (v === 0 || v >= 0.001)) return v.toFixed(3);
  const [a, b] = v.toExponential(1).split('e');
  return (
    <>
      {a} × 10<sup>{b.replace('+', '').replace('-', '−')}</sup>
    </>
  );
};

/** The table turned so that right means right and down means down: the number for a patch dy below and dx to the right. */
const turned = (table: ArrayLike<number>) => Float32Array.from({ length: 169 }, (_, i) => table[168 - i]);
function Position({ model, block, head, place, now, k, onK }: AttentionProps) {
  const [qr, qc] = [Math.floor(place.cell / WIN), place.cell % WIN];
  const tables = [0, 1, 2].map((h) => turned(model.get(`b${block.index}.bias`).data.subarray(h * 169, h * 169 + 169)));
  const limit = Math.max(...tables.map(maxAbs));
  const [dy, dx] = [Math.floor(k / WIN) - qr, (k % WIN) - qc];
  const names = ['looks nearest', 'looks furthest', 'most uneven'];
  const step = [dy && `${Math.abs(dy)} ${dy < 0 ? 'up' : 'down'}`, dx && `${Math.abs(dx)} ${dx < 0 ? 'left' : 'right'}`].filter(Boolean).join(' and ') || 'the patch itself';
  const ring = { left: `${(qc * -1 + 6) * (100 / 13)}%`, top: `${(6 - qr) * (100 / 13)}%`, width: `${700 / 13}%`, height: `${700 / 13}%` };
  return (
    <>
      <div className="sw-position">
        <Shown name="13 × 13 learned numbers" note="the looking patch is in the middle">
          <div className="sw-table13" style={{ width: 286, height: 286 }}>
            <Grid data={tables[head]} rows={13} cols={13} limit={limit} label="Position numbers of this head, one for each step" selected={{ row: dy + 6, col: dx + 6 }} />
            <span className="sw-ring" style={ring} />
            <i className="sw-box sw-box--q" style={{ left: `${600 / 13}%`, top: `${600 / 13}%`, width: `${100 / 13}%`, height: `${100 / 13}%` }} />
          </div>
        </Shown>
        <span className="sw-op">→</span>
        <Shown name="The 49 this patch needs" note="click one">
          <Seven data={now.bias} size={154} limit={limit} q={place.cell} k={k} onPick={onK} label="Position numbers for the window" />
        </Shown>
        <div className="sw-others">
          <p className="sw-calc">
            {step}: <mark>{num(now.bias[k], 3)}</mark>
          </p>
          {[0, 1, 2].map((h) => (
            <div key={h} data-now={h === head || undefined}>
              <Grid data={tables[h]} rows={13} cols={13} limit={limit} width={62} label={`Head ${block.kept[h] + 1}`} />
              <span>
                <b>Head {block.kept[h] + 1}</b>
                {names[h]}
              </span>
            </div>
          ))}
        </div>
      </div>
      <p className="nx-card-foot">
        Queries and keys do not say where a patch is. These numbers do. There is one for every step up, down, left and right that fits in a window, and it is added to the match. The same table is used in every window. Blue pulls attention to a place, red pushes it away. The black frame is the part that fits the place of the yellow patch.
      </p>
    </>
  );
}

function Every({ model, photo, block, head, place, k, onK, onQ }: AttentionProps) {
  const { cell: q, win, saved } = place;
  const all = useMemo(() => {
    const out = new Float32Array(CELLS * CELLS);
    for (let i = 0; i < CELLS; i++) out.set(look(model, photo, block, head, saved, win, i).share, i * CELLS);
    return out;
  }, [model, photo, block, head, saved, win.row, win.col]); // eslint-disable-line react-hooks/exhaustive-deps
  const own = Array.from({ length: CELLS }, (_, i) => all[i * CELLS + i]);
  return (
    <>
      <div className="sw-every">
        <Grid data={all} rows={CELLS} cols={CELLS} scale="share" limit={Math.min(1, maxAbs(all))} width={392} label="Shares of all 49 patches, one row each" selected={{ row: q, col: k }} onSelect={(c) => (c.row !== q && onQ(c.row), onK(c.col))} />
        <div>
          <p>
            Each row is one patch that looks, and each column is one patch it can look at. That makes 49 × 49 = {whole(CELLS * CELLS)} shares. A row adds up to 100%.
          </p>
          <p className="sw-calc">
            patch {q + 1} takes <mark>{pct(all[q * CELLS + k])}</mark> from {k === q ? 'itself' : `patch ${k + 1}`}
          </p>
          <WindowCut pixels={photo.get('pixels').data} side={block.side} shift={block.shift} win={win} size={168} q={q} k={k} mask={block.shift > 0 && block.side === 14} />
          <p className="sw-small">The slanted lines, 7 squares apart, come from the window: the patch one row up or down is 7 places away. On average a patch takes {pct(mean(own))} from itself here.</p>
        </div>
      </div>
      <p className="nx-card-foot">Click a square to choose both patches.</p>
    </>
  );
}

function Mixed({ block, now, place, photo, head }: AttentionProps) {
  const [d, setD] = useState(0);
  const order = useMemo(() => Array.from(now.share, (v, i) => ({ v, i })).sort((a, b) => b.v - a.v).slice(0, 8), [now]);
  const sweep = useSweep(10, 520, `${block.index}-${head}-${place.cell}-${d}`);
  const value = (i: number) => now.value(i)[d];
  const parts = order.map(({ v, i }) => ({ i, share: v, value: value(i), adds: v * value(i) }));
  const rest = now.out[d] - sum(parts.map((p) => p.adds));
  const vTop = maxAbs(parts.map((p) => p.value));
  return (
    <>
      <div className="sw-mixed">
        <SumTable
          heads={['Patch', 'Share', 'Its value', 'Adds']}
          step={sweep.at}
          rows={parts.map((p) => {
            const at = patchOf(block.side, block.shift, place.win, p.i);
            return {
              name: (
                <>
                  <Patch pixels={photo.get('pixels').data} side={block.side} row={at.row} col={at.col} size={22} />
                  {p.i === place.cell ? 'itself' : `patch ${p.i + 1}`}
                </>
              ),
              cells: [
                { v: p.share * 100, digits: 1, scale: 'share' as const, limit: Math.max(...now.share) * 100 },
                { v: p.value, scale: 'signed' as const, times: true, limit: vTop },
              ],
              adds: p.adds,
            };
          })}
          rest={{ name: 'The other 41 patches together', v: rest }}
          total={now.out[d]}
          totalName="Result"
        />
        <div>
          <p>Every patch also has a value. The looking patch collects the values of its window, each times its share. Shares are in percent.</p>
          <p className="sw-label">Number {d + 1} of the result</p>
          <div className="sw-outs" role="radiogroup" aria-label="Number of the result">
            {Array.from({ length: VALUES }, (_, i) => (
              <button key={i} type="button" role="radio" aria-checked={i === d} aria-label={`Number ${i + 1}: ${num(now.out[i])}`} onClick={() => setD(i)}>
                <Grid data={now.out.slice(i, i + 1)} rows={1} cols={1} limit={maxAbs(now.out)} width={26} label="" />
              </button>
            ))}
          </div>
          <p className="sw-small">
            A value has {DIM} numbers. This page keeps the first {VALUES}. All {block.heads} heads do this side by side, each in its own way. Their results are joined and mixed by one more layer.
          </p>
        </div>
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- the shift */

export type ShiftTab = 'shift' | 'reach';
const SHIFT = [
  { name: 'Windows stay still', text: 'In the first block of a pair, the windows start at the corner. The two yellow patches are neighbours, but a border runs between them. They cannot hear each other.' },
  { name: 'Move the windows by 3', text: 'In the second block, all windows move 3 patches down and 3 to the right. Now both patches are in the same window. But at the edges, small leftover windows appear.' },
  { name: 'Roll the photo', text: 'To avoid small windows, the photo is rolled: what falls off at the top and left comes back at the bottom and right. Now there are only full windows, as many as before.' },
  { name: 'Mask what does not belong', text: 'Windows at the bottom and right now hold parts that do not touch in the photo. The dashed lines show the seams. A mask stops attention across them.' },
];
export function ShiftCard({ x, y, tab, onTab, model, photo, side, at, onAt, onClose }: Base & { tab: ShiftTab; onTab: (t: ShiftTab) => void; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; side: number; at: Cell; onAt: (c: Cell) => void }) {
  const sweep = useSweep(4, 3200, `${tab}-${side}`);
  return (
    <Card x={x} y={y} w={720} title="The shift: how neighbours meet" onClose={onClose} playing={sweep.playing} onPlay={tab === 'shift' ? sweep.toggle : undefined}>
      <div className="sw-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'shift', label: 'Step by step' },
            { value: 'reach', label: 'How far news travels' },
          ]}
        />
      </div>
      {tab === 'shift' ? <Rolling pixels={photo.get('pixels').data} side={side} sweep={sweep} /> : <Reach model={model} photo={photo} at={at} onAt={onAt} />}
    </Card>
  );
}
function Rolling({ pixels, side, sweep }: { pixels: Float32Array; side: number; sweep: ReturnType<typeof useSweep> }) {
  const p = 224 / side;
  const s = sweep.at;
  const lines = s === 0 ? 0 : 3 * p;
  const roll = s >= 2 ? -3 * p : 0;
  const seam = (side - 3) * p;
  const n = side / WIN;
  // Two neighbours with a window border between them.
  const row = WIN * Math.max(1, Math.floor(n / 2));
  const move = (d: number) => ({ transform: `translate(${d}px, ${d}px)`, transition: reducedMotion() ? 'none' : 'transform 1100ms cubic-bezier(0.65, 0, 0.35, 1)' });
  return (
    <div className="sw-rolling">
      <svg viewBox="0 0 224 224" width={350} height={350} className="sw-photo" role="img" aria-label={SHIFT[s].name}>
        <g style={move(roll)}>
          {[0, 224].flatMap((dx) => [0, 224].map((dy) => <image key={`${dx}-${dy}`} href={photoUrl(pixels)} x={dx} y={dy} width={224} height={224} />))}
          {[row - 1, row].map((r) => (
            <rect key={r} x={(row - 2) * p} y={r * p} width={p} height={p} className="sw-looker" />
          ))}
        </g>
        <g style={move(lines + roll)}>
          {/* Lines go on past the edges, so that nothing is missing while they move. */}
          <path className="sw-lines-under" d={Array.from({ length: n + 3 }, (_, i) => (i - 1) * WIN * p).map((v) => `M${v} -40V270M-40 ${v}H270`).join('')} />
          <path className="sw-lines" d={Array.from({ length: n + 3 }, (_, i) => (i - 1) * WIN * p).map((v) => `M${v} -40V270M-40 ${v}H270`).join('')} />
        </g>
        <g className="sw-seams" data-on={s === 3 || undefined}>
          <path d={`M0 ${seam}H224M${seam} 0V224`} className="sw-seam-under" />
          <path d={`M0 ${seam}H224M${seam} 0V224`} />
        </g>
      </svg>
      <div>
        <ol className="sw-list">
          {SHIFT.map((t, i) => (
            <li key={t.name}>
              <button type="button" aria-pressed={i === s} onClick={() => sweep.set(i)}>
                {i + 1}. {t.name}
              </button>
              {i === s && <p>{t.text}</p>}
            </li>
          ))}
        </ol>
        <p className="sw-small">
          Shown for the {side} × {side} patches of this stage, with {n ** 2} windows.
        </p>
      </div>
    </div>
  );
}
function Reach({ model, photo, at, onAt }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; at: Cell; onAt: (c: Cell) => void }) {
  const [n, setN] = useState(3);
  const { blocks } = model.meta;
  const sets = useMemo(() => [true, false].map((on) => reach(blocks, n + 1, at, on)), [blocks, n, at]);
  const pixels = photo.get('pixels').data;
  const side = blocks[n].side;
  const cell = { row: Math.min(55, Math.floor(at.row)), col: Math.min(55, Math.floor(at.col)) };
  const own = { row: Math.floor((cell.row * side) / 56), col: Math.floor((cell.col * side) / 56) };
  const p = 224 / side;
  return (
    <>
      <div className="sw-reach">
        {sets.map((set, i) => (
          <Shown key={i} name={i ? 'Windows that never move' : 'With the shift'} note={`${pct(sum(set) / 3136)} of the photo`}>
            <Picker side={14} size={286} at={{ row: Math.floor(cell.row / 4), col: Math.floor(cell.col / 4) }} onPick={(c) => onAt({ row: c.row * 4 + 2, col: c.col * 4 + 2 })} label={i ? 'Reach without the shift' : 'Reach with the shift'}>
              <svg viewBox="0 0 224 224" width={286} height={286} className="sw-photo" aria-hidden="true">
                <image href={photoUrl(pixels)} width={224} height={224} />
                <path className="sw-veil" d={Array.from(set, (v, k) => (v ? '' : `M${(k % 56) * 4} ${Math.floor(k / 56) * 4}h4v4h-4z`)).join('')} />
                <WindowLines side={side} at={i ? 0 : blocks[n].shift} thin={side > 28} />
                <rect x={own.col * p} y={own.row * p} width={p} height={p} className="sw-looker" />
              </svg>
            </Picker>
          </Shown>
        ))}
      </div>
      <Player step={n} count={12} onStep={setN} name="Block" />
      <p className="nx-card-foot">
        The bright part is every place whose pixels can have reached the yellow patch by the end of this block. Click the photo to move the patch. This follows from the windows alone, the learned numbers play no role. Without the shift, news stays inside one window, and only patch merging makes the windows cover more of the photo. In the last stage one window covers everything.
      </p>
    </>
  );
}

/* ---------------------------------------------------------------- MLP, shortcuts and merging */

function Spots({ maps, side, at, row, onRow, channels }: { maps: Float32Array[]; side: number; at: number; row: number; onRow: (r: number) => void; channels: number[] }) {
  return (
    <div className="sw-side">
      <Shown name={`Channel ${channels[row]}`} note={`${sized(side)}, the frame marks the spot`}>
        <Pic data={maps[row]} side={side} size={150} at={{ row: Math.floor(at / side), col: at % side }} label="The map with the chosen spot" />
      </Shown>
      <div className="sw-rows" role="radiogroup" aria-label="Channel">
        {maps.map((m, r) => (
          <button key={r} type="button" role="radio" aria-checked={r === row} aria-label={`Channel ${channels[r]}`} onClick={() => onRow(r)}>
            <Pic data={m} side={side} size={27} label="" />
          </button>
        ))}
      </div>
    </div>
  );
}
export function MlpCard({ x, y, block, row, onRow, channels, onClose }: Base & { block: Block; row: number; onRow: (r: number) => void; channels: number[] }) {
  const s = block.spots[row];
  const sweep = useSweep(13, 520, `${block.index}-${row}`);
  const [over, setOver] = useState<number | null>(null);
  const [vTop, wTop] = [maxAbs(s.pre), maxAbs(s.weight)];
  const now = over ?? Math.min(9, sweep.at);
  return (
    <Card x={x} y={y} w={700} title={`Block ${block.index + 1}: MLP, channel ${channels[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Here every patch works alone. Its ${block.channels} numbers become ${whole(block.wide)}, GELU nearly stops the negative ones, and a second layer makes ${block.channels} again. The spot is where the MLP changes this channel most. You see the ten hidden numbers that matter most there.`}>
      <div className="sw-one">
        <SumTable
          heads={['Hidden number', 'Before GELU', 'After', 'Weight', 'Adds']}
          step={sweep.at}
          onRow={setOver}
          rows={s.hidden.map((h, i) => ({
            name: h,
            cells: [
              { v: s.pre[i], scale: 'signed', limit: vTop },
              { v: gelu(s.pre[i]), scale: 'signed', limit: vTop },
              { v: s.weight[i], scale: 'weight', limit: wTop, digits: 3, times: true },
            ],
            adds: gelu(s.pre[i]) * s.weight[i],
          }))}
          rest={{ name: `The other ${whole(block.wide - 10)} hidden numbers`, v: s.rest }}
          bias={s.bias}
          total={s.sum}
          totalName="Change from the MLP"
        />
        <div>
          <Spots maps={block.out} side={block.side} at={s.at} row={row} onRow={onRow} channels={channels} />
          <Gelu z={s.pre[now]} />
        </div>
      </div>
    </Card>
  );
}
function Gelu({ z }: { z: number }) {
  const r = Math.max(4, Math.ceil(Math.abs(z)));
  const [w, h] = [168, 92];
  const X = (v: number) => 8 + ((v + r) / (2 * r)) * (w - 16);
  const Y = (v: number) => h - 18 - ((v + r * 0.1) / (r * 1.1)) * (h - 28);
  const d = Array.from({ length: 61 }, (_, i) => -r + (i / 60) * 2 * r).map((v, i) => `${i ? 'L' : 'M'}${X(v).toFixed(1)} ${Y(gelu(v)).toFixed(1)}`).join('');
  return (
    <svg className="sw-curve" viewBox={`0 0 ${w} ${h}`} width={w} height={h} role="img" aria-label={`GELU curve: ${num(z)} becomes ${num(gelu(z))}`}>
      <path d={`M8 ${Y(0)}H${w - 8}M${X(0)} 8V${h - 16}`} stroke="var(--line)" />
      <path d={d} fill="none" stroke="var(--ink)" strokeWidth={2} />
      <circle cx={X(z)} cy={Y(gelu(z))} r={5} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
      <text x={8} y={h - 4}>{num(-r, 0)}</text>
      <text x={w - 8} y={h - 4} textAnchor="end">{r}</text>
      <text x={8} y={16}>GELU</text>
    </svg>
  );
}

export type SumTab = 'add' | 'heads';
export function SumCard({ x, y, block, row, channel, tab, onTab, onClose }: Base & { block: Block; row: number; channel: number; tab: SumTab; onTab: (t: SumTab) => void }) {
  const { parts } = block;
  const walk = useWalk(parts.side, 320, `${block.index}-${row}`);
  const four = [parts.from[row], parts.attn[row], parts.mlp[row], parts.total[row]];
  const names = ['What came in', 'Attention', 'MLP', 'What goes on'];
  const [big, change] = [Math.max(maxAbs(four[0]), maxAbs(four[3])), Math.max(maxAbs(four[1]), maxAbs(four[2]))];
  const [a, b, c, d] = four.map((m) => m[walk.k]);
  return (
    <Card x={x} y={y} w={720} title={`Block ${block.index + 1}: two shortcuts, channel ${channel}`} onClose={onClose} playing={walk.playing} onPlay={tab === 'add' ? walk.toggle : undefined}>
      <div className="sw-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'add', label: 'The sum' },
            { value: 'heads', label: `What each of the ${block.heads} heads adds` },
          ]}
        />
      </div>
      {tab === 'add' ? (
        <>
          <div className="sw-row">
            {four.map((m, i) => (
              <div key={i} className="sw-row sw-term">
                {i > 0 && <span className="sw-op">{i === 3 ? '=' : '+'}</span>}
                <Shown name={names[i]} note={i === 1 || i === 2 ? 'a change' : sized(parts.side)}>
                  <Pic data={m} side={parts.side} size={136} limit={i === 1 || i === 2 ? change : big} at={walk.cell} onCell={walk.choose(parts.side)} label={names[i]} />
                </Shown>
              </div>
            ))}
          </div>
          <p className="sw-eq">
            {num(a, 3)} {plus(b, 3)} {plus(c, 3)} = <b>{num(d, 3)}</b>
          </p>
          <p className="nx-card-foot">
            Attention and the MLP each make a change, and each change is added to what came in. So a block only has to learn what should be different. The two changes share one colour scale, and the two ends share another.
            {block.side > 14 && ` This map has ${block.side} × ${block.side} patches. The page keeps the exact parts for the 14 × 14 patches of the four recorded windows.`}
          </p>
        </>
      ) : (
        <Heads block={block} row={row} />
      )}
    </Card>
  );
}
function Heads({ block, row }: { block: Block; row: number }) {
  const s = block.spots[row];
  const top = maxAbs(s.each);
  const w = 660 / s.each.length;
  const Y = (v: number) => 92 - (v / top) * 76;
  return (
    <>
      <svg className="sw-chart" viewBox="0 0 680 206" width={680} height={206} role="img" aria-label={`What each head adds: ${s.each.map((v, i) => `head ${i + 1} ${num(v)}`).join(', ')}`}>
        <path d="M10 92H670" stroke="var(--control)" />
        {s.each.map((v, i) => (
          <g key={i}>
            <rect x={12 + i * w} width={Math.min(48, w - 4)} y={Math.min(92, Y(v))} height={Math.max(1, Math.abs(Y(v) - 92))} fill={v < 0 ? 'var(--neg)' : 'var(--pos)'} />
            <text x={12 + i * w + Math.min(48, w - 4) / 2} y={186} textAnchor="middle" fontWeight={block.kept.includes(i) ? 800 : 400} fill={block.kept.includes(i) ? 'var(--ink)' : undefined}>
              {i + 1}
            </text>
          </g>
        ))}
        <text x={10} y={204}>Heads. The bold ones are recorded, so you can open them on the board</text>
      </svg>
      <p className="sw-eq">
        {block.heads} heads together {num(sum(s.each), 3)} {plus(s.projBias, 3)} (bias) = <b>{num(s.attn, 3)}</b>
      </p>
      <p className="nx-card-foot">
        The results of all heads are put side by side. One layer then makes every channel from them. The bars show what each head adds to this channel at one spot, row {Math.floor(s.headsAt / block.side) + 1}, column {(s.headsAt % block.side) + 1}, where attention changes it most.
      </p>
    </>
  );
}

const CORNER = ['top left', 'bottom left', 'top right', 'bottom right'];
export function MergeCard({ x, y, net, photo, stage, row, onRow, meta, onClose }: Base & { net: Net; photo: Pack<PhotoMeta>; stage: number; row: number; onRow: (r: number) => void; meta: ModelMeta }) {
  const g = photo.meta.merges[stage][row];
  const sweep = useSweep(12, 520, `${stage}-${row}`);
  const [from, to] = [meta.sizes[0].channels[stage], meta.sizes[0].channels[stage + 1]];
  const [big, side] = [56 >> stage, 28 >> stage];
  const [vTop, wTop] = [maxAbs(g.value), maxAbs(g.weight)];
  return (
    <Card x={x} y={y} w={700} title={`Patch merging: ${big} × ${big} becomes ${side} × ${side}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Four neighbours are joined into one long list of 4 × ${from} = ${whole(4 * from)} numbers and rescaled (layer norm). One layer without bias makes ${to} numbers from it. So the map is half as wide, but each patch holds twice as many numbers. A window of 7 × 7 patches now covers four times the area of the photo.`}>
      <div className="sw-one">
        <SumTable
          heads={['Neighbour', 'Channel', 'Value', 'Weight', 'Adds']}
          step={sweep.at}
          rows={g.channel.map((c, i) => ({
            name: (
              <>
                <svg className="sw-corner" width={16} height={16} viewBox="0 0 16 16" aria-hidden="true">
                  {[0, 1, 2, 3].map((k) => (
                    <rect key={k} x={(k >> 1) * 8 + 0.5} y={(k & 1) * 8 + 0.5} width={7} height={7} data-on={k === g.from[i] || undefined} />
                  ))}
                </svg>
                {CORNER[g.from[i]]}
              </>
            ),
            cells: [
              { v: c, digits: 0 },
              { v: g.value[i], scale: 'signed', limit: vTop },
              { v: g.weight[i], scale: 'weight', limit: wTop, digits: 3, times: true },
            ],
            adds: g.value[i] * g.weight[i],
          }))}
          rest={{ name: `The other ${whole(4 * from - 10)} numbers together`, v: g.rest }}
          total={g.sum}
          totalName="New value"
        />
        <Spots maps={net.merged[stage]} side={side} at={g.at} row={row} onRow={onRow} channels={meta.channels[stage + 1]} />
      </div>
    </Card>
  );
}

/* ---------------------------------------------------------------- the answer */

export function AverageCard({ x, y, net, row, channel, onClose }: Base & { net: Net; row: number; channel: number }) {
  const map = net.last[row];
  return (
    <Card x={x} y={y} w={430} title={`Average of channel ${channel}`} onClose={onClose} foot="After the last block, the numbers of every patch are rescaled once more (layer norm). Then all 49 patches are averaged. This happens for 768 channels, so the photo is now 768 numbers.">
      <Grid data={map} rows={7} cols={7} numbers={1} width={300} label="The last map, 7 by 7" />
      <p className="sw-eq">
        {num(sum(map), 2)} ÷ 49 = <b>{num(net.averages[row], 3)}</b>
      </p>
    </Card>
  );
}
const big = (v: number) => (v >= 1e4 ? small(v) : v.toFixed(1));
export function ClassCard({ x, y, model, photo, net, index, changed, onClose }: Base & { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; net: Net; index: number; changed: boolean }) {
  const { why, classes, expSum, probs } = photo.meta;
  const w = why[index];
  const wTop = maxAbs(w.weight);
  const aTop = maxAbs(w.average);
  return (
    <Card x={x} y={y} w={520} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Every class has its own weight for each of the 768 averages. These are the ten channels that add most to this class, so they differ from the ten on the board.${changed ? ' This is the sum of the normal run. The bars on the right belong to the changed run.' : ''}`}>
      <SumTable
        heads={['Channel', 'Average', 'Weight', 'Adds']}
        rows={w.channels.map((c, i) => ({
          name: (
            <>
              <span className="sw-mini">
                <Pic data={net.why[index][i]} side={7} size={24} label="" />
              </span>
              {c}
            </>
          ),
          cells: [
            { v: w.average[i], scale: 'signed', limit: aTop, digits: 3 },
            { v: w.weight[i], scale: 'weight', limit: wTop, digits: 3, times: true },
          ],
          adds: w.average[i] * w.weight[i],
        }))}
        rest={{ name: 'The other 758 channels', v: w.rest }}
        bias={w.bias}
        total={w.score}
        totalName="Score"
      />
      <p className="sw-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000 = {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- the cost */

/** All pairs of patches as a square, with the ones that are compared filled in: one small square per window. */
export function PairSquare({ side, size }: { side: number; size: number }) {
  const n = (side / WIN) ** 2;
  const u = size / n;
  return (
    <svg className="sw-pairs" width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
      <rect x={0.5} y={0.5} width={size - 1} height={size - 1} />
      <path d={Array.from({ length: n }, (_, i) => `M${i * u} ${i * u}h${u}v${u}h-${u}z`).join('')} />
    </svg>
  );
}
export function CostCard({ x, y, stage, onStage, size, onClose }: Base & { stage: number; onStage: (s: number) => void; size: Size }) {
  const side = 56 >> stage;
  const n = side * side;
  const p = pairs(side);
  return (
    <Card x={x} y={y} w={680} title={`Stage ${stage + 1}: what windows save`} onClose={onClose} foot="Counted for one head in one block. With windows, twice as many patches cost twice as much. Without windows, twice as many patches cost four times as much. This is why a plain Vision Transformer uses large patches, and why Swin can start with small ones.">
      <div className="sw-cost">
        <Shown name="Every patch with every patch" note={`dark: what Swin compares, ${(side / WIN) ** 2} window${side > 7 ? 's' : ''}`}>
          <PairSquare side={side} size={236} />
        </Shown>
        <div>
          <p className="sw-calc">
            {side} × {side} = {whole(n)} patches
            <br />
            all pairs: {whole(n)} × {whole(n)} = {whole(p.all)}
            <br />
            in windows: {whole(n)} × 49 = <mark>{whole(p.windows)}</mark>
            <br />
            {p.all === p.windows ? 'one window holds everything, so both are equal' : `${p.all / p.windows} times fewer`}
          </p>
          <table className="sw-plain">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Patches</th>
                <th>All pairs</th>
                <th>In windows</th>
              </tr>
            </thead>
            <tbody>
              {size.blocks.map((_, s) => {
                const q = pairs(56 >> s);
                return (
                  <tr key={s} data-now={s === stage || undefined}>
                    <th>
                      <button type="button" onClick={() => onStage(s)}>
                        {s + 1}
                      </button>
                    </th>
                    <td>{whole((56 >> s) ** 2)}</td>
                    <td>{whole(q.all)}</td>
                    <td>{whole(q.windows)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </Card>
  );
}

/* ---------------------------------------------------------------- experiment */

export const MODE_NAMES: Record<Mode, string> = { shift: 'Windows never move', bias: 'No position numbers', both: 'Both' };
export function WhatIfCard({ x, y, model, photo, id, block, changed, onChange, onClose }: Base & { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; id: string; block: number; changed: NonNullable<Changed>; onChange: (c: Changed) => void }) {
  const { names, photos, kept } = model.meta;
  const { off, classes, probs } = photo.meta;
  const { mode } = changed;
  const runs = off[mode];
  const run = runs[changed.block];
  const same = run.best[0] === classes[0];
  const [w, h] = [330, 150];
  const X = (i: number) => 34 + i * 23.3;
  const Y = (v: number) => 122 - v * 108;
  // A block that opens while the card is open becomes the chosen one.
  useEffect(() => {
    if (changed.block !== EVERY && changed.block !== block) onChange({ mode, block });
  }, [block]); // eslint-disable-line react-hooks/exhaustive-deps
  const nothing = mode === 'shift' && changed.block !== EVERY && model.meta.blocks[changed.block].shift === 0;
  return (
    <Card x={x} y={y} w={700} title="What if we take a part away?" onClose={onClose}>
      <div className="sw-hold">
        <Choice label="Take away" hideLabel value={mode} onChange={(v) => onChange({ mode: v, block: changed.block })} options={MODES.map((v) => ({ value: v, label: MODE_NAMES[v] }))} />
        <Choice
          label="Where"
          value={changed.block === EVERY ? 'all' : 'one'}
          onChange={(v) => onChange({ mode, block: v === 'all' ? EVERY : block })}
          options={[
            { value: 'all', label: 'All blocks' },
            { value: 'one', label: `Block ${block + 1} only` },
          ]}
        />
      </div>
      <p className="sw-verdict" role="status">
        {nothing ? (
          <>The windows of block {changed.block + 1} do not move anyway, so nothing changes.</>
        ) : same ? (
          <>
            The answer is still <b>{names[classes[0]]}</b>. Its share goes from {pct(probs[0])} to <b>{pct(run.probs[0])}</b>.
          </>
        ) : (
          <>
            Now the answer is <b>{names[run.best[0]]}</b> with {pct(run.best[1])}. The share of {names[classes[0]]} goes from {pct(probs[0])} to <b>{pct(run.probs[0])}</b>.
          </>
        )}
      </p>
      <div className="sw-runs">
        <svg className="sw-chart" viewBox={`0 0 ${w} ${h}`} width={w} height={h} role="img" aria-label={`Share of the usual answer in 13 runs: ${runs.map((r) => pct(r.probs[0])).join(', ')}`}>
          <path d={`M22 ${Y(probs[0])}H${w}`} stroke="var(--control)" strokeDasharray="4 3" />
          <text x={0} y={Y(1) + 4}>100%</text>
          <text x={12} y={Y(0) + 4}>0</text>
          {runs.map((r, i) => (
            <g key={i}>
              <path d={`M${X(i)} ${Y(0)}V${Y(r.probs[0])}`} stroke={r.best[0] === classes[0] ? 'var(--share)' : 'var(--neg)'} strokeWidth={i === changed.block ? 14 : 8} />
              <text x={X(i)} y={h - 12} textAnchor="middle" fontWeight={i === changed.block ? 800 : 400}>
                {i === EVERY ? 'all' : i + 1}
              </text>
            </g>
          ))}
        </svg>
        <table className="sw-plain">
          <thead>
            <tr>
              <th>Photo</th>
              <th>Usual answer</th>
              <th>Changed in all blocks</th>
            </tr>
          </thead>
          <tbody>
            {photos.map((p) => (
              <tr key={p.id} data-now={p.id === id || undefined}>
                <th>{p.id}</th>
                <td>{names[p.best]}</td>
                <td data-off={p.off[mode][0] !== p.best || undefined}>
                  {names[p.off[mode][0]]}, {pct(p.off[mode][1])}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="nx-card-foot">
        Purple bars: share of the usual answer when one block is changed, or all. The dashed line is the normal run. Red means another answer won. {kept[mode][1]} of 5 photos keep their answer when all blocks are changed.{' '}
        {mode === 'shift'
          ? 'This surprised us too: the answers hold, and most get surer. Five photos prove little. In the paper, a Swin-T trained without the shift got 80.2% right, and with it 81.3%.'
          : 'The network leans hard on its position numbers. One block can do without them, all twelve cannot.'}{' '}
        PyTorch really ran every case.
      </p>
    </Card>
  );
}

