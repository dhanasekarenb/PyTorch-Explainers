import { useEffect, useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { gelu } from '../../engine/math';
import { Card, useSweep } from '../../net';
import { Choice, Grid, Player, maxAbs, num, pct, type Scale } from '../../ui';
import { Patch, Pic, Picker, Seven, Shown, SumTable, photoUrl, plus, usePaint, useWalk } from '../swin/parts';
import { DIM, EVERY, MODES, VALUES, WIN, dialOf, patchOf, reach, silu, sum, type At, type Changed, type Layer, type Look, type Mode, type ModelMeta, type Net, type PhotoMeta, type Place, type Step } from './data';
import { Dials, LookPhoto } from './parts';

interface Base {
  x: number;
  y: number;
  onClose: () => void;
}
const whole = (v: number) => v.toLocaleString('en');
const sideOf = (m: Float32Array) => Math.round(Math.sqrt(m.length));
export const STEP_NAMES: Record<Step, string> = { w: 'block', g: 'grid' };
const small = (v: number): ReactNode => {
  if (v < 1e4 && (v === 0 || v >= 0.001)) return v.toFixed(3);
  const [a, b] = v.toExponential(1).split('e');
  return (
    <>
      {a} × 10<sup>{b.replace('+', '').replace('-', '−')}</sup>
    </>
  );
};
function Rows({ maps, row, onRow, names }: { maps: Float32Array[]; row: number; onRow: (r: number) => void; names: number[] }) {
  return (
    <div className="sw-rows" role="radiogroup" aria-label="Channel">
      {maps.map((m, r) => (
        <button key={r} type="button" role="radio" aria-checked={r === row} aria-label={`Channel ${names[r]}`} onClick={() => onRow(r)}>
          <Pic data={m} side={sideOf(m)} size={27} label="" />
        </button>
      ))}
    </div>
  );
}

/* ---------------------------------------------------------------- the first filters */

const COLORS = ['Red', 'Green', 'Blue'];
/** Nine inputs, each times its weight. */
function Nine({ values, weights, limits, label }: { values: number[]; weights: ArrayLike<number>; limits: [number, number]; label: string }) {
  const paint = usePaint();
  return (
    <div className="sw-cells" style={{ gridTemplateColumns: 'repeat(3, 50px)' }} role="img" aria-label={label}>
      {values.map((v, i) => (
        <span key={i}>
          <i style={paint(v / limits[0], 'signed')}>{num(v)}</i>
          <i style={paint(weights[i] / limits[1], 'weight')}>×{num(weights[i])}</i>
        </span>
      ))}
    </div>
  );
}
export function StemCard({ x, y, model, net, row, onClose }: Base & { model: Pack<ModelMeta>; net: Net; row: number }) {
  const walk = useWalk(112, 420, row);
  const { row: r, col: c } = walk.cell;
  const w = model.get('first').data.subarray(row * 27, row * 27 + 27);
  const wTop = maxAbs(w);
  const cells = net.planes.map((p) => Array.from({ length: 9 }, (_, i) => {
    const [py, px] = [r * 2 + Math.floor(i / 3) - 1, c * 2 + (i % 3) - 1];
    return py < 0 || px < 0 || py > 223 || px > 223 ? 0 : p[py * 224 + px];
  }));
  const subs = cells.map((a, k) => sum(a.map((v, i) => v * w[k * 9 + i])));
  const raw = net.raw[row][walk.k];
  const [a, b] = [net.slope[row], net.shift[row]];
  return (
    <Card x={x} y={y} w={640} title={`First filters, channel ${model.meta.first[row]}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot="In each cell the top number is the pixel and the bottom number is the weight. The filter moves 2 pixels at a time, so the map is half as wide. A second layer of 3 × 3 filters follows before block 1. It is not drawn.">
      <div className="mx-conv">
        <div className="sw-colors">
          {net.planes.map((p, k) => (
            <div key={k}>
              <Shown name={COLORS[k]}>
                <Pic data={p} side={224} size={80} at={{ row: Math.max(0, r * 2 - 1), col: Math.max(0, c * 2 - 1) }} win={3} onCell={walk.choose(224)} label={`${COLORS[k]} part of the photo`} />
              </Shown>
              <Nine values={cells[k]} weights={w.subarray(k * 9, k * 9 + 9)} limits={[2.7, wTop]} label="9 pixels, each times its weight" />
              <code>= {num(subs[k])}</code>
            </div>
          ))}
        </div>
        <div className="sw-side">
          <Shown name="New map" note="(112, 112)">
            <Pic data={net.first[row]} side={112} size={132} at={walk.cell} onCell={walk.choose(112)} label="The map this filter makes" />
          </Shown>
          <p className="sw-eq">
            {num(subs[0])} {plus(subs[1])} {plus(subs[2])} = {num(raw, 3)}
            <br />
            <span>batch norm: times one learned number, plus another</span>
            <br />
            {num(raw, 3)} × {num(a, 3)} {plus(b, 3)} = {num(raw * a + b, 3)}
            <br />
            GELU({num(raw * a + b, 3)}) = <b>{num(net.first[row][walk.k], 3)}</b>
          </p>
        </div>
      </div>
    </Card>
  );
}

/* ---------------------------------------------------------------- look 1: the convolution with its dials */

export type ConvTab = 'near' | 'dials' | 'back';
export function ConvCard({ x, y, model, layer: l, row, onRow, tab, onTab, onClose }: Base & { model: Pack<ModelMeta>; layer: Layer; row: number; onRow: (r: number) => void; tab: ConvTab; onTab: (t: ConvTab) => void }) {
  const sweep = useSweep(13, 520, `${l.index}-${row}-${tab}`);
  const inner = model.meta.inner[l.index];
  const channels = model.meta.channels[l.stage];
  return (
    <Card x={x} y={y} w={700} title={`Block ${l.index + 1}, look 1: convolution with dials`} onClose={onClose} playing={sweep.playing} onPlay={tab === 'near' ? undefined : sweep.toggle}>
      <div className="sw-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'near', label: '1. A 3 × 3 look' },
            { value: 'dials', label: '2. The dials' },
            { value: 'back', label: '3. Back, plus the shortcut' },
          ]}
        />
      </div>
      {tab === 'near' && <Near {...{ l, row, onRow, inner }} />}
      {tab === 'dials' && <Dialling {...{ model, l, row, onRow, inner }} step={sweep.at} />}
      {tab === 'back' && <Back {...{ l, row, onRow, channels }} step={sweep.at} />}
    </Card>
  );
}
interface Part {
  l: Layer;
  row: number;
  onRow: (r: number) => void;
}
function Near({ l, row, onRow, inner }: Part & { inner: number[] }) {
  const f = l.filter[row];
  const total = sum(f.cells.map((v, i) => v * f.weights[i]));
  const small14 = sideOf(l.dw[row]);
  const at = { row: Math.floor((Math.floor(f.at / l.side) * small14) / l.side), col: Math.floor(((f.at % l.side) * small14) / l.side) };
  return (
    <>
      <div className="mx-near">
        <div className="sw-side">
          <Nine values={f.cells} weights={f.weights} limits={[maxAbs(f.cells), maxAbs(f.weights)]} label="9 numbers, each times its weight" />
          <p className="sw-small">Top: what comes in. Bottom: the weight.</p>
        </div>
        <p className="sw-calc">
          9 products together = {num(total, 3)}
          <br />
          batch norm: × {num(f.slope, 3)} {plus(f.shift, 3)} = {num(total * f.slope + f.shift, 3)}
          <br />
          GELU: <mark>{num(gelu(total * f.slope + f.shift), 3)}</mark>
        </p>
        <div className="sw-side">
          <Shown name={`Inner channel ${inner[row]}`} note="the frame marks the spot">
            <Pic data={l.dw[row]} side={small14} size={150} at={at} label="The map of this inner channel" />
          </Shown>
          <Rows maps={l.dw} row={row} onRow={onRow} names={inner} />
        </div>
      </div>
      <p className="nx-card-foot">
        First a 1 × 1 layer turns {l.in} channels into {whole(l.wide)}. Then every one of these inner channels gets a 3 × 3 filter of its own{l.stride === 2 && ', which moves 2 patches at a time and so halves the map'}. A patch hears only its direct neighbours here. The spot is where this channel answers most.
        {l.side > 14 && ` The map has ${l.side} × ${l.side} patches and is drawn as 14 × 14 averages.`}
      </p>
    </>
  );
}
function Dialling({ model, l, row, onRow, inner, step }: Part & { model: Pack<ModelMeta>; inner: number[]; step: number }) {
  const d = useMemo(() => dialOf(model, l, row), [model, l, row]);
  const best = useMemo(() => d.adds.map((v, i) => ({ v, i })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 8), [d]);
  const rest = sum(d.adds) - sum(best.map((b) => b.v));
  const [vTop, wTop] = [maxAbs(best.map((b) => l.squeezed[b.i])), maxAbs(best.map((b) => d.w[b.i]))];
  const map = l.dw[row];
  const s = sideOf(map);
  const top = maxAbs(map);
  return (
    <>
      <div className="sw-one">
        <SumTable
          heads={['Of the short list', 'Number', 'SiLU', 'Weight', 'Adds']}
          step={step}
          rows={best.map(({ v, i }) => ({
            name: `number ${i + 1}`,
            cells: [
              { v: l.squeezed[i], scale: 'signed' as Scale, limit: vTop },
              { v: silu(l.squeezed[i]), scale: 'signed' as Scale, limit: vTop },
              { v: d.w[i], scale: 'weight' as Scale, limit: wTop, digits: 3, times: true },
            ],
            adds: v,
          }))}
          rest={{ name: `The other ${l.squeeze - 8} numbers`, v: rest }}
          bias={d.bias}
          total={d.score}
        />
        <div className="sw-side">
          <Dials dials={l.dials} size={[150, 74]} now={row} />
          <Rows maps={l.dw} row={row} onRow={onRow} names={inner} />
          <p className="sw-calc">
            sigmoid({num(d.score)}) =
            <br />
            dial <mark>{pct(d.dial)}</mark>
          </p>
        </div>
      </div>
      <div className="mx-turn">
        <Shown name={`Inner channel ${inner[row]}`} note={`average ${num(l.average[row], 3)}`}>
          <Pic data={map} side={s} size={84} limit={top} label="Before the dial" />
        </Shown>
        <span className="sw-op">× {pct(d.dial)} =</span>
        <Shown name="After the dial" note="same colours, only weaker">
          <Pic data={map.map((v) => v * d.dial)} side={s} size={84} limit={top} label="After the dial" />
        </Shown>
        <p>
          The network averages each of the {whole(l.wide)} inner channels over the whole photo and squeezes these averages into a short list of {l.squeeze} numbers. From that list it sets one dial per channel, between closed and open.
        </p>
      </div>
    </>
  );
}
function Back({ l, row, onRow, channels, step }: Part & { channels: number[]; step: number }) {
  const s = l.narrow[row];
  const change = s.value - s.short;
  const [vTop, wTop] = [maxAbs(s.input), maxAbs(s.weight)];
  const map = l.conv[row];
  const n = sideOf(map);
  return (
    <>
      <div className="sw-one">
        <SumTable
          heads={['Inner channel', 'After its dial', 'Weight', 'Adds']}
          step={step}
          rows={s.channel.map((c, i) => ({
            name: c,
            cells: [
              { v: s.input[i], scale: 'signed' as Scale, limit: vTop },
              { v: s.weight[i], scale: 'weight' as Scale, limit: wTop, digits: 3, times: true },
            ],
            adds: s.input[i] * s.weight[i],
          }))}
          rest={{ name: `The other ${whole(l.wide - 10)} channels`, v: s.rest }}
          bias={s.bias}
          total={change}
          totalName="Change from the convolution"
        />
        <div className="sw-side">
          <Shown name={`Channel ${channels[row]}`} note="the frame marks the spot">
            <Pic data={map} side={n} size={150} at={{ row: Math.floor((Math.floor(s.at / l.side) * n) / l.side), col: Math.floor(((s.at % l.side) * n) / l.side) }} label="The map after the convolution" />
          </Shown>
          <Rows maps={l.conv} row={row} onRow={onRow} names={channels} />
        </div>
      </div>
      <p className="sw-eq">
        {num(change, 3)} {plus(s.short, 3)} (shortcut) = <b>{num(s.value, 3)}</b>
      </p>
      <p className="nx-card-foot">
        A 1 × 1 layer brings {whole(l.wide)} channels back to {l.channels}. {l.stride === 2 ? 'The shortcut is made to fit: it averages 3 × 3 neighbours, 2 apart, and a 1 × 1 layer changes the number of channels where needed.' : 'What came into the block is added unchanged.'} The spot is where the convolution changes this channel most.
      </p>
    </>
  );
}

/* ---------------------------------------------------------------- looks 2 and 3: attention */

export type LookTab = 'one' | 'position' | 'out' | 'mlp';
export interface LookProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  layer: Layer;
  head: number;
  place: Place;
  now: Look;
  k: number;
  onK: (cell: number) => void;
}
export const LOOK_CARD = 800;
export function LookCard({ x, y, onClose, tab, onTab, row, onRow, ...p }: Base & LookProps & { tab: LookTab; onTab: (t: LookTab) => void; row: number; onRow: (r: number) => void }) {
  const { step } = p.now;
  const sweep = useSweep(tab === 'one' ? 4 * 7 + 16 : 13, tab === 'one' ? 140 : 520, `${p.layer.index}-${step}-${p.head}-${tab}-${row}`);
  return (
    <Card x={x} y={y} w={LOOK_CARD} title={`Block ${p.layer.index + 1}, look ${step === 'w' ? '2: inside a 7 × 7 block' : '3: across a 7 × 7 grid'}`} onClose={onClose} playing={sweep.playing} onPlay={tab === 'position' ? undefined : sweep.toggle}>
      <div className="sw-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'one', label: 'Who takes how much' },
            { value: 'position', label: 'Position numbers' },
            { value: 'out', label: 'From shares to a result' },
            { value: 'mlp', label: 'MLP' },
          ]}
        />
      </div>
      {tab === 'one' && <Shares {...p} sweep={sweep} />}
      {tab === 'position' && <Position {...p} />}
      {tab === 'out' && <Mixed {...p} at={sweep.at} />}
      {tab === 'mlp' && <Mlp l={p.layer} step={step} row={row} onRow={onRow} channels={p.model.meta.channels[p.layer.stage]} at={sweep.at} />}
    </Card>
  );
}
const Strip = ({ name, data, kind }: { name: string; data: Float32Array; kind: 'q' | 'k' }) => (
  <div className="sw-strip" data-kind={kind}>
    <span>{name}</span>
    <Grid data={data} rows={data.length / 16} cols={16} limit={maxAbs(data)} label={`${name}, ${data.length} numbers`} />
  </div>
);
function Shares({ photo, layer: l, place, now, k, onK, sweep }: LookProps & { sweep: ReturnType<typeof useSweep> }) {
  const top = maxAbs([...now.scaled, ...now.bias]);
  const pixels = photo.get('pixels').data;
  const maps: Array<{ name: string; sub: string; data: Float32Array; limit: number; scale: Scale; value: string }> = [
    { name: 'Dot product', sub: 'do query and key match?', data: now.dot, limit: maxAbs(now.dot), scale: 'signed', value: num(now.dot[k]) },
    { name: `÷ √${l.heads * DIM}`, sub: 'keeps numbers small', data: now.scaled, limit: top, scale: 'signed', value: num(now.scaled[k]) },
    { name: '+ position', sub: 'learned, for each step', data: now.bias, limit: top, scale: 'signed', value: num(now.bias[k]) },
    { name: 'Softmax', sub: 'shares, 100% together', data: now.share, limit: Math.max(...now.share), scale: 'share', value: pct(now.share[k]) },
  ];
  return (
    <>
      <div className="sw-steps">
        {maps.map((m, i) => (
          <figure key={m.name}>
            <figcaption>
              <b>{m.name}</b>
              <span>{m.sub}</span>
            </figcaption>
            <Seven data={m.data} size={160} limit={m.limit} scale={m.scale} q={now.q} k={k} upTo={sweep.playing ? Math.max(0, sweep.at + 1 - i * 7) * 7 : undefined} onPick={(c) => (sweep.set(200), onK(c))} label={`${m.name} for the 49 patches`} />
            <span className="sw-value">{m.value}</span>
          </figure>
        ))}
      </div>
      <div className="mx-pair">
        <Shown name="On the photo" note={now.step === 'w' ? '49 neighbours' : l.side > 7 ? `every ${l.side / 7}${l.side / 7 === 2 ? 'nd' : 'th'} patch` : 'all patches'}>
          <LookPhoto pixels={pixels} size={128} kind={now.step} side={l.side} at={place} g={now.g} k={k} share={now.share} />
        </Shown>
        <div>
          <Strip name="Query" kind="q" data={now.query as Float32Array} />
          <Strip name="Key" kind="k" data={now.key(k) as Float32Array} />
          <p className="sw-small">
            The <mark>yellow</mark> patch sends its query. The patch with the white frame answers with its key. Click a square above to ask another one.
          </p>
        </div>
        <p className="sw-calc">
          multiply {DIM} pairs, add = {num(now.dot[k])}
          <br />
          {num(now.dot[k])} ÷ {num(now.root)} = {num(now.scaled[k])}
          <br />
          {num(now.scaled[k])} {plus(now.bias[k])} = {num(now.score[k])}
          <br />e to that power = {small(Math.exp(now.score[k]))}
          <br />÷ {small(now.total)} (all 49) = <mark>{pct(now.share[k])}</mark>
        </p>
      </div>
      <p className="nx-card-foot">
        The sum is the same in the block step and in the grid step. Only the choice of the 49 patches differs, and the weights: each step has learned its own. A query has {DIM} numbers, but torchvision's MaxViT divides by the root of all {l.heads * DIM} numbers of a patch.
      </p>
    </>
  );
}
/** The table turned so that right means right and down means down. */
const turned = (table: ArrayLike<number>) => Float32Array.from({ length: 169 }, (_, i) => table[168 - i]);
function Position({ model, layer: l, head, now, k, onK }: LookProps) {
  const all = (['w', 'g'] as const).map((t) => [0, 1].map((h) => turned(model.get(`l${l.index}.${t}.bias`).data.subarray(h * 169, h * 169 + 169))));
  const limit = Math.max(...all.flat().map(maxAbs));
  const [qr, qc] = [Math.floor(now.q / WIN), now.q % WIN];
  const [dy, dx] = [Math.floor(k / WIN) - qr, (k % WIN) - qc];
  const unit = now.step === 'g' ? l.side / WIN : 1;
  const step = [dy && `${Math.abs(dy) * unit} ${dy < 0 ? 'up' : 'down'}`, dx && `${Math.abs(dx) * unit} ${dx < 0 ? 'left' : 'right'}`].filter(Boolean).join(' and ') || 'the patch itself';
  const u = 100 / 13;
  return (
    <>
      <div className="sw-position">
        <Shown name="13 × 13 learned numbers" note="the looking patch is in the middle">
          <div className="sw-table13" style={{ width: 286, height: 286 }}>
            <Grid data={all[now.step === 'w' ? 0 : 1][head]} rows={13} cols={13} limit={limit} label="Position numbers of this head" selected={{ row: dy + 6, col: dx + 6 }} />
            <span className="sw-ring" style={{ left: `${(6 - qc) * u}%`, top: `${(6 - qr) * u}%`, width: `${7 * u}%`, height: `${7 * u}%` }} />
            <i className="sw-box sw-box--q" style={{ left: `${6 * u}%`, top: `${6 * u}%`, width: `${u}%`, height: `${u}%` }} />
          </div>
        </Shown>
        <span className="sw-op">→</span>
        <div className="sw-side">
          <Shown name="The 49 this patch needs" note="click one">
            <Seven data={now.bias} size={154} limit={limit} q={now.q} k={k} onPick={onK} label="Position numbers for the 49 patches" />
          </Shown>
          <p className="sw-calc mx-center">
            {step}:<br />
            <mark>{num(now.bias[k], 3)}</mark>
          </p>
        </div>
        <div className="mx-tables">
          {(['w', 'g'] as const).map((t, i) => (
            <div key={t}>
              <b>{t === 'w' ? 'Block step' : 'Grid step'}</b>
              {[0, 1].map((h) => (
                <span key={h} data-now={(t === now.step && h === head) || undefined}>
                  <Grid data={all[i][h]} rows={13} cols={13} limit={limit} width={82} label={`${STEP_NAMES[t]} step, head ${l.kept[t][h] + 1}`} />
                  head {l.kept[t][h] + 1}, {h ? 'far' : 'near'}
                </span>
              ))}
            </div>
          ))}
        </div>
      </div>
      <p className="nx-card-foot">
        There is one learned number for every step up, down, left and right. Blue pulls attention to a place, red pushes it away. In the block step, one step is one patch. In the grid step, one step is {l.side / WIN === 1 ? 'also one patch here' : `${l.side / WIN} patches here`}, so the same kind of table reaches across the photo.
      </p>
    </>
  );
}
function Mixed({ layer: l, now, photo, at: stepAt }: LookProps & { at: number }) {
  const [d, setD] = useState(0);
  const order = useMemo(() => Array.from(now.share, (v, i) => ({ v, i })).sort((a, b) => b.v - a.v).slice(0, 8), [now]);
  const parts = order.map(({ v, i }) => ({ i, share: v, value: now.value(i)[d], adds: v * now.value(i)[d] }));
  const vTop = maxAbs(parts.map((p) => p.value));
  return (
    <div className="sw-mixed">
      <SumTable
        heads={['Patch', 'Share', 'Its value', 'Adds']}
        step={stepAt}
        rows={parts.map((p) => {
          const at = patchOf(now.step, l.side, now.g, p.i);
          return {
            name: (
              <>
                <Patch pixels={photo.get('pixels').data} side={l.side} row={at.row} col={at.col} size={22} />
                {p.i === now.q ? 'itself' : `row ${at.row + 1}, column ${at.col + 1}`}
              </>
            ),
            cells: [
              { v: p.share * 100, digits: 1, scale: 'share' as const, limit: Math.max(...now.share) * 100 },
              { v: p.value, scale: 'signed' as const, times: true, limit: vTop },
            ],
            adds: p.adds,
          };
        })}
        rest={{ name: 'The other 41 patches together', v: now.out[d] - sum(parts.map((p) => p.adds)) }}
        total={now.out[d]}
        totalName="Result"
      />
      <div>
        <p>The yellow patch collects the values of its 49 patches, each times its share. Shares are in percent.</p>
        <p className="sw-label">Number {d + 1} of the result</p>
        <div className="sw-outs" role="radiogroup" aria-label="Number of the result">
          {Array.from({ length: VALUES }, (_, i) => (
            <button key={i} type="button" role="radio" aria-checked={i === d} aria-label={`Number ${i + 1}: ${num(now.out[i])}`} onClick={() => setD(i)}>
              <Grid data={now.out.slice(i, i + 1)} rows={1} cols={1} limit={maxAbs(now.out)} width={26} label="" />
            </button>
          ))}
        </div>
        <p className="sw-small">
          A value has {DIM} numbers. This page keeps the first {VALUES}. All {l.heads} heads do this side by side. One more layer mixes their results, and the shortcut adds what came in.
        </p>
      </div>
    </div>
  );
}
function Mlp({ l, step, row, onRow, channels, at }: Part & { step: Step; channels: number[]; at: number }) {
  const s = l.hidden[step][row];
  const [vTop, wTop] = [maxAbs(s.pre), maxAbs(s.weight)];
  const map = (step === 'w' ? l.mid : l.out)[row];
  const n = sideOf(map);
  return (
    <>
      <div className="sw-one">
        <SumTable
          heads={['Hidden number', 'Before GELU', 'After', 'Weight', 'Adds']}
          step={at}
          rows={s.hidden.map((h, i) => ({
            name: h,
            cells: [
              { v: s.pre[i], scale: 'signed' as Scale, limit: vTop },
              { v: gelu(s.pre[i]), scale: 'signed' as Scale, limit: vTop },
              { v: s.weight[i], scale: 'weight' as Scale, limit: wTop, digits: 3, times: true },
            ],
            adds: gelu(s.pre[i]) * s.weight[i],
          }))}
          rest={{ name: `The other ${whole(l.mlpWide - 10)} hidden numbers`, v: s.rest }}
          bias={s.bias}
          total={s.value}
          totalName="Change from the MLP"
        />
        <div className="sw-side">
          <Shown name={`Channel ${channels[row]}`} note="the frame marks the spot">
            <Pic data={map} side={n} size={150} at={{ row: Math.floor((Math.floor(s.at / l.side) * n) / l.side), col: Math.floor(((s.at % l.side) * n) / l.side) }} label="The map after this step" />
          </Shown>
          <Rows maps={step === 'w' ? l.mid : l.out} row={row} onRow={onRow} names={channels} />
        </div>
      </div>
      <p className="nx-card-foot">
        After each attention step, every patch works alone for a moment. Its {l.channels} numbers become {whole(l.mlpWide)}, GELU nearly stops the negative ones, and a second layer makes {l.channels} again. The spot is where this MLP changes the channel most. You see the ten hidden numbers that matter most there.
      </p>
    </>
  );
}

/* ---------------------------------------------------------------- what each look adds */

export function WayCard({ x, y, photo, layer: l, row, channel, place, onAt, onClose }: Base & { photo: Pack<PhotoMeta>; layer: Layer; row: number; channel: number; place: Place; onAt: (c: At) => void }) {
  const way = l.way(row, place)!;
  const [conv, a, , mid, c, , end] = way;
  const bars: Array<{ name: string; from: number; to: number; kind: 'sum' | 'add' }> = [
    { name: 'after look 1', from: 0, to: conv, kind: 'sum' },
    { name: 'block attention', from: conv, to: conv + a, kind: 'add' },
    { name: 'its MLP', from: conv + a, to: mid, kind: 'add' },
    { name: 'after look 2', from: 0, to: mid, kind: 'sum' },
    { name: 'grid attention', from: mid, to: mid + c, kind: 'add' },
    { name: 'its MLP', from: mid + c, to: end, kind: 'add' },
    { name: 'result', from: 0, to: end, kind: 'sum' },
  ];
  const ends = [0, ...bars.map((q) => q.to)];
  const [low, high] = [Math.min(...ends), Math.max(...ends)];
  const Y = (v: number) => 176 - ((v - low) / (high - low || 1)) * 164;
  const maps = [l.conv[row], l.mid[row], l.out[row]];
  const limit = Math.max(...maps.map(maxAbs));
  return (
    <Card x={x} y={y} w={660} title={`Block ${l.index + 1}: what each look adds, channel ${channel}`} onClose={onClose}>
      <div className="mx-way">
        <Shown name="The patch" note={l.whole ? 'click another one' : 'four patches are recorded'}>
          <Picker side={l.side} size={130} at={place} onPick={onAt} label="Patch">
            <LookPhoto pixels={photo.get('pixels').data} size={130} kind="near" side={l.side} at={place} dots={l.whole ? undefined : l.spots} />
          </Picker>
        </Shown>
        {maps.map((m, i) => (
          <Shown key={i} name={['After look 1', 'After look 2', 'Result'][i]} note={`(${l.side}, ${l.side})`}>
            <Pic data={m} side={sideOf(m)} size={130} limit={limit} at={{ row: Math.floor((place.row * sideOf(m)) / l.side), col: Math.floor((place.col * sideOf(m)) / l.side) }} label={['After the convolution', 'After the block step', 'After the grid step'][i]} />
          </Shown>
        ))}
      </div>
      <svg className="sw-chart" viewBox="0 0 620 236" width={620} height={236} role="img" aria-label={bars.map((q) => `${q.name}: ${num(q.kind === 'sum' ? q.to : q.to - q.from, 3)}`).join(', ')}>
        <path d={`M0 ${Y(0)}H620`} stroke="var(--control)" />
        {bars.map((q, i) => {
          const v = q.kind === 'sum' ? q.to : q.to - q.from;
          return (
            <g key={i}>
              {i < 6 && <path d={`M${i * 89 + 70} ${Y(q.to)}h37`} stroke="var(--soft)" strokeDasharray="3 3" />}
              <rect x={i * 89 + 18} width={52} y={Math.min(Y(q.from), Y(q.to))} height={Math.max(1.5, Math.abs(Y(q.from) - Y(q.to)))} fill={v < 0 ? 'var(--neg)' : 'var(--pos)'} opacity={q.kind === 'sum' ? 1 : 0.62} />
              <text x={i * 89 + 44} y={206} textAnchor="middle" className="mx-bar-value">
                {q.kind === 'sum' ? num(v, 3) : plus(v, 3)}
              </text>
              <text x={i * 89 + 44} y={226} textAnchor="middle">
                {q.name}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="nx-card-foot">Every step only makes a change, and the change is added to what came in. Full bars are values, pale bars are changes. Rounding can move the last digit.</p>
    </Card>
  );
}

/* ---------------------------------------------------------------- how far news travels */

const HEARD = ['The convolution', 'The block step', 'The grid step'];
export function reachLayers(l: Layer, at: At) {
  return [1, 2, 3].map((n) => reach(l, at, n));
}
/** The photo with only the part left bright that can have reached the patch. */
export function ReachPhoto({ pixels, size, layer: l, at, heard }: { pixels: Float32Array; size: number; layer: Layer; at: At; heard: { set: Uint8Array; side: number } }) {
  const u = 224 / heard.side;
  const p = 224 / l.side;
  return (
    <svg viewBox="0 0 224 224" width={size} height={size} className="sw-photo" aria-hidden="true">
      <image href={photoUrl(pixels)} width={224} height={224} />
      <path className="mx-veil" d={Array.from(heard.set, (v, k) => (v ? '' : `M${(k % heard.side) * u} ${Math.floor(k / heard.side) * u}h${u}v${u}h${-u}z`)).join('')} />
      <rect x={at.col * p} y={at.row * p} width={p} height={p} className="sw-looker" />
    </svg>
  );
}
export function ReachCard({ x, y, photo, layer: l, place, onAt, onClose }: Base & { photo: Pack<PhotoMeta>; layer: Layer; place: Place; onAt: (c: At) => void }) {
  const [n, setN] = useState(2);
  const [own, setOwn] = useState<At | null>(null);
  const at = own ?? { row: place.row, col: place.col };
  const heard = useMemo(() => reachLayers(l, at), [l, at.row, at.col]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => setOwn(null), [l]);
  const N = l.side ** 2;
  const TEXT = [
    'Each patch hears its direct neighbours only.',
    'Now it also hears everything its 7 × 7 block has heard. A border stops the news here.',
    l.side === 7 ? 'The map has only 49 patches here, so the block step has already heard them all.' : 'The 49 patches of the grid lie in different blocks, and each brings along what its own block has heard.',
  ];
  return (
    <Card x={x} y={y} w={680} title={`Block ${l.index + 1}: how far news travels in one block`} onClose={onClose}>
      <div className="mx-reach">
        <Picker side={l.side} size={320} at={at} onPick={(c) => (setOwn(c), l.whole && onAt(c))} label="Patch">
          <ReachPhoto pixels={photo.get('pixels').data} size={320} layer={l} at={at} heard={heard[n]} />
        </Picker>
        <div>
          <ol className="sw-list">
            {HEARD.map((t, i) => (
              <li key={t}>
                <button type="button" aria-pressed={i === n} onClick={() => setN(i)}>
                  {i + 1}. {t}
                  <span className="xp-num">{pct(heard[i].part)}</span>
                </button>
                {i === n && <p>{TEXT[i]}</p>}
              </li>
            ))}
          </ol>
          <p className="sw-calc">
            all pairs: {whole(N)} × {whole(N)} = {whole(N * N)}
            <br />
            block and grid: 2 × {whole(N)} × 49 = <mark>{whole(2 * N * 49)}</mark>
          </p>
        </div>
      </div>
      <Player step={n} count={3} onStep={setN} name="Look" />
      <p className="nx-card-foot">
        Bright is every place that can have reached the yellow patch by the end of this look. Click the photo to move the patch. This follows from who may look at whom, the learned numbers play no role. The dials are left out. They read an average of the whole photo, but no details. Pairs are counted for one head.
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- the answer */

export function AverageCard({ x, y, net, row, channel, onClose }: Base & { net: Net; row: number; channel: number }) {
  const map = net.layers.at(-1)!.out[row];
  return (
    <Card x={x} y={y} w={430} title={`Average of channel ${channel}`} onClose={onClose} foot="The last block leaves 49 patches. They are averaged, for each of the 512 channels, so the photo is now 512 numbers.">
      <Grid data={map} rows={7} cols={7} numbers={1} width={300} label="The last map, 7 by 7" />
      <p className="sw-eq">
        {num(sum(map), 1)} ÷ 49 = <b>{num(net.averages[row], 2)}</b>
      </p>
    </Card>
  );
}
const big = (v: number) => (v >= 1e4 ? small(v) : v.toFixed(1));
export function ClassCard({ x, y, model, photo, index, changed, onClose }: Base & { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; changed: boolean }) {
  const { why, classes, expSum, probs } = photo.meta;
  const w = why[index];
  return (
    <Card x={x} y={y} w={520} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`First the 512 averages are rescaled (layer norm), and one more layer with tanh makes 512 new numbers between −1 and 1. Every class has its own weight for each of them. These are the ten that add most to this class.${changed ? ' This is the sum of the normal run. The bars on the right belong to the changed run.' : ''}`}>
      <SumTable
        heads={['Number', 'After tanh', 'Weight', 'Adds']}
        rows={w.hidden.map((h, i) => ({
          name: h,
          cells: [
            { v: w.value[i], scale: 'signed' as Scale, digits: 3 },
            { v: w.weight[i], scale: 'weight' as Scale, limit: maxAbs(w.weight), digits: 3, times: true },
          ],
          adds: w.value[i] * w.weight[i],
        }))}
        rest={{ name: 'The other 502 numbers', v: w.rest }}
        total={w.score}
        totalName="Score"
      />
      <p className="sw-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000 = {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- experiment */

export const MODE_NAMES: Record<Mode, string> = { block: 'No block step', grid: 'No grid step', both: 'Neither' };
export function WhatIfCard({ x, y, model, photo, id, block, changed, onChange, onClose }: Base & { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; id: string; block: number; changed: NonNullable<Changed>; onChange: (c: Changed) => void }) {
  const { names, photos, kept } = model.meta;
  const { off, classes, probs } = photo.meta;
  const { mode } = changed;
  const runs = off[mode];
  const run = runs[changed.block];
  const [w, h] = [330, 150];
  const X = (i: number) => 36 + i * 25.2;
  const Y = (v: number) => 122 - v * 108;
  // A block that opens while the card is open becomes the chosen one.
  useEffect(() => {
    if (changed.block !== EVERY && changed.block !== block) onChange({ mode, block });
  }, [block]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Card x={x} y={y} w={700} title="What if a look is left out?" onClose={onClose}>
      <div className="sw-hold">
        <Choice label="Leave out" hideLabel value={mode} onChange={(v) => onChange({ mode: v, block: changed.block })} options={MODES.map((v) => ({ value: v, label: MODE_NAMES[v] }))} />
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
        {run.best[0] === classes[0] ? (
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
        <svg className="sw-chart" viewBox={`0 0 ${w} ${h}`} width={w} height={h} role="img" aria-label={`Share of the usual answer in 12 runs: ${runs.map((r) => pct(r.probs[0])).join(', ')}`}>
          <path d={`M22 ${Y(probs[0])}H${w}`} stroke="var(--control)" strokeDasharray="4 3" />
          <text x={0} y={Y(1) + 4}>100%</text>
          <text x={12} y={Y(0) + 4}>0</text>
          {runs.map((r, i) => (
            <g key={i}>
              <path d={`M${X(i)} ${Y(0)}V${Math.min(Y(0) - 1, Y(r.probs[0]))}`} stroke={r.best[0] === classes[0] ? 'var(--share)' : 'var(--neg)'} strokeWidth={i === changed.block ? 15 : 8} />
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
              <th>Left out in all blocks</th>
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
        Purple bars: share of the usual answer when the step is left out of one block, or of all. The dashed line is the normal run. Red means another answer won. Left out of all blocks, {kept[mode][1]} of 5 photos keep their answer. Left out of one block, {kept[mode][0]} of 55 runs do. A step that is left out hands its input on unchanged, with its attention and its MLP. The network was trained with every step in place. PyTorch really ran every case.
      </p>
    </Card>
  );
}
