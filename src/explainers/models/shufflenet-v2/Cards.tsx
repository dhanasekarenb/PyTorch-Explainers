import { useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, reducedMotion, useTheme, type Scale } from '../../ui';
import { HALF, ROWS, cellAt, reach, relu, rowBefore, shuffled, total, type Cut, type How, type Mix, type ModelMeta, type Net, type PhotoMeta } from './data';

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, scale, limit, at, win = 1, onCell, label }: { data: Float32Array; side: number; size: number; scale?: Scale; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} scale={scale} limit={limit} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
function Shown({ name, note, children }: { name: string; note?: string; children: ReactNode }) {
  return (
    <div className="sh-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
const usePaint = () => {
  const { dark } = useTheme();
  return (v: number, scale: Scale) => {
    const c = colorOf(v, scale, dark);
    return { background: css(c), color: inkOn(c) };
  };
};
/** A share of an answer that nearly vanished. Saved shares are rounded, so 0 means very small. */
export const share = (v: number) => (v < 0.001 ? 'under 0.1%' : pct(v));
const capital = (s: string) => s[0].toUpperCase() + s.slice(1);
const big = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString('en') : num(v));
const signed = (v: number, d: number) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
const add = (a: ArrayLike<number>) => Array.from(a).reduce((t, v) => t + v, 0);
/** Batch norm as a line, then ReLU. */
function Rescale({ s, plain, children }: { s: { z: number; slope: number; shift: number }; plain?: boolean; children: ReactNode }) {
  const inside = `${num(s.z, 3)} × ${num(s.slope, 3)} ${signed(s.shift, 3)}`;
  return (
    <p className="sh-eq">
      {plain ? inside : `max(0, ${inside})`}
      <br />= {children}
    </p>
  );
}

/** Nine cells, each times its weight. */
function Nine({ values, weights, now, mark, limit }: { values: ArrayLike<number>; weights: ArrayLike<number>; now?: number; mark?: number; limit: number }) {
  const paint = usePaint();
  const top = maxAbs(weights);
  return (
    <div className="sh-nine" role="img" aria-label="Nine values, each times its weight">
      {Array.from(values, (v, i) => (
        <span key={i} data-now={now === i || undefined} data-from={mark === i || undefined}>
          <i style={paint(v / limit, 'signed')}>{num(v)}</i>
          <i style={paint(weights[i] / top, 'weight')}>×{num(weights[i], 3)}</i>
        </span>
      ))}
    </div>
  );
}

/** One colour of the photo times one 3×3 kernel, sliding. Then the three colours are added and rescaled. */
export function ConvCard({ x, y, net, row, filter, color, onClose }: { x: number; y: number; net: Net; row: number; filter: number; color: number; onClose: () => void }) {
  const n = 16;
  const sweep = useSweep(n * n, 200, `${row}-${color}`);
  const at = { row: Math.floor(sweep.at / n) * 7 + 3, col: (sweep.at % n) * 7 + 3 };
  const k = at.row * 112 + at.col;
  const plane = net.planes[color];
  const cells = Array.from({ length: 9 }, (_, i) => cellAt(plane, 224, at.row * 2 - 1 + Math.floor(i / 3), at.col * 2 - 1 + (i % 3)));
  const each = net.parts[row].map((p) => p[k]);
  const choose = (c: Cell, side: number) => sweep.set(Math.min(n - 1, Math.floor((c.row / side) * n)) * n + Math.min(n - 1, Math.floor((c.col / side) * n)));
  return (
    <Card x={x} y={y} w={652} title="Convolution" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="Point at a picture to move the window. In each cell the top number is the pixel and the bottom number is the kernel weight. Rescaling is batch norm, and max(0, …) is ReLU.">
      <div className="sh-row">
        <Shown name={`Photo, ${['red', 'green', 'blue'][color]}`} note="(224, 224)">
          <Pic data={plane} side={224} size={172} at={{ row: at.row * 2 - 1, col: at.col * 2 - 1 }} win={3} onCell={(c) => choose(c, 224)} label="Input" />
        </Shown>
        <div>
          <Nine values={cells} weights={net.kernel(filter, color)} limit={2.7} />
          <p className="sh-eq">
            nine products = <b>{num(each[color], 3)}</b>
          </p>
        </div>
        <Shown name="Result" note="(112, 112)">
          <Pic data={net.parts[row][color]} side={112} size={172} at={at} onCell={(c) => choose(c, 112)} label="Output" />
        </Shown>
      </div>
      <p className="sh-eq">
        red {num(each[0], 3)}, green {num(each[1], 3)}, blue {num(each[2], 3)}: together {num(add(each), 3)}
        <br />
        max(0, {num(add(each), 3)} × {num(net.lines[row].slope, 3)} {signed(net.lines[row].shift, 3)}) = <b>{num(net.conv[row][k], 3)}</b>
      </p>
    </Card>
  );
}

/** The largest terms of a 1×1 sum, one row each, then all the others. */
function MixTable({ mix, now, count, first, onPick }: { mix: Mix; now: number; count: number; first: string; onPick: (i: number) => void }) {
  const paint = usePaint();
  const [v, w] = [maxAbs(mix.values), maxAbs(mix.weights)];
  return (
    <table className="sh-mix">
      <thead>
        <tr>
          <th scope="col">{first}</th>
          <th scope="col">Value</th>
          <th scope="col">Weight</th>
          <th scope="col">Adds</th>
        </tr>
      </thead>
      <tbody>
        {mix.channels.map((c, i) => (
          <tr key={c} data-now={now === i || undefined} onPointerEnter={() => onPick(i)}>
            <td>{c}</td>
            <td>
              <i style={paint(mix.values[i] / v, 'signed')}>{num(mix.values[i])}</i>
            </td>
            <td>
              <i style={paint(mix.weights[i] / w, 'weight')}>×{num(mix.weights[i], 3)}</i>
            </td>
            <td>{num(mix.values[i] * mix.weights[i], 3)}</td>
          </tr>
        ))}
        <tr data-now={now === K || undefined} onPointerEnter={() => onPick(K)}>
          <td colSpan={3}>other {count - K} channels</td>
          <td>{num(mix.rest, 3)}</td>
        </tr>
        <tr data-sum="">
          <td colSpan={3}>sum</td>
          <td>{num(mix.z, 3)}</td>
        </tr>
      </tbody>
    </table>
  );
}
const K = 5;

export type Tab = 'split' | 'work' | 'shuffle' | 'reach' | 'skip';
export const UNIT_CARD = 760;
interface UnitProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  stage: number;
  unit: number;
  /** The row after the shuffle. */
  row: number;
}
export const stageName = (k: number) => `Stage ${k + 2}`;

export function UnitCard({ x, y, tab, onTab, cut, onCut, onClose, ...p }: UnitProps & { x: number; y: number; tab: Tab; onTab: (t: Tab) => void; cut: Cut; onCut: (c: Cut) => void; onClose: () => void }) {
  const long = !!p.net.stages[p.stage][p.unit].how[rowBefore(p.row)]?.first;
  const steps = { split: 1, work: long ? 24 : 18, shuffle: ROWS, reach: 1, skip: 1 }[tab];
  const sweep = useSweep(steps, tab === 'work' ? 460 : 1600, `${p.stage}-${p.unit}-${p.row}-${tab}`);
  return (
    <Card x={x} y={y} w={UNIT_CARD} title={`${stageName(p.stage)}, unit ${p.unit + 1}`} onClose={onClose} playing={sweep.playing} onPlay={steps > 1 ? sweep.toggle : undefined}>
      <div className="sh-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'split', label: p.unit === 0 ? '1. No split' : '1. Split' },
            { value: 'work', label: '2. Work' },
            { value: 'shuffle', label: '3. Join and shuffle' },
            { value: 'reach', label: 'Who hears whom' },
            { value: 'skip', label: 'Skip the shuffle' },
          ]}
        />
      </div>
      {tab === 'split' && <Split {...p} />}
      {tab === 'work' && <Work {...p} at={long ? sweep.at : sweep.at + 6} set={(i) => sweep.set(long ? i : i - 6)} />}
      {tab === 'shuffle' && <Shuffle {...p} key={`${p.stage}-${p.unit}`} at={sweep.at} set={sweep.set} />}
      {tab === 'reach' && <Reach {...p} key={p.stage} />}
      {tab === 'skip' && <Skip {...p} cut={cut} onCut={onCut} />}
    </Card>
  );
}

/** Both halves with the drawn channels, and what the work costs. */
function Split({ model, net, stage, unit }: UnitProps) {
  const s = model.meta.stages[stage];
  const h = s.channels / 2;
  const whole = (c: number) => 2 * c * c + 9 * c;
  if (unit === 0) {
    const maps = stage === 0 ? net.pool : net.stages[stage - 1].at(-1)!.out;
    const ids = stage === 0 ? model.meta.filters : model.meta.places[stage - 1].at(-1)!;
    const from = stage === 0 ? 56 : model.meta.stages[stage - 1].side;
    return (
      <>
        <p className="sh-lead">
          The first unit of a stage does not split. Both branches read all {s.in} channels and do their own work.
        </p>
        <div className="sh-maps">
          {maps.map((m, i) => (
            <Shown key={i} name={`${ids[i]}`}>
              <Pic data={m} side={from} size={78} label={`Channel ${ids[i]}`} />
            </Shown>
          ))}
        </div>
        <table className="sh-two">
          <tbody>
            <tr>
              <th scope="row">Upper branch</th>
              <td>3×3 with step 2, then 1×1</td>
              <td>
                {s.in} → {h} channels
              </td>
            </tr>
            <tr>
              <th scope="row">Lower branch</th>
              <td>1×1, then 3×3 with step 2, then 1×1</td>
              <td>
                {s.in} → {h} channels
              </td>
            </tr>
            <tr>
              <th scope="row">Joined</th>
              <td>
                Maps go from {from} × {from} to {s.side} × {s.side}
              </td>
              <td>
                {h} + {h} = {s.channels} channels
              </td>
            </tr>
          </tbody>
        </table>
        <p className="nx-card-foot">Step 2 means the window moves two cells at a time, so width and height halve. The number under a picture is its place among the {s.in} channels.</p>
      </>
    );
  }
  const ids = model.meta.places[stage][unit];
  const maps = net.stages[stage][unit - 1].out;
  const half = (from: number, name: string, text: string, work: boolean) => (
    <section className="sh-half" data-work={work || undefined}>
      <h3>{name}</h3>
      <p>{text}</p>
      <div className="sh-maps">
        {maps.slice(from, from + HALF).map((m, i) => (
          <Shown key={i} name={`${ids[from + i]}`}>
            <Pic data={m} side={s.side} size={78} label={`Channel at place ${ids[from + i]}`} />
          </Shown>
        ))}
      </div>
    </section>
  );
  return (
    <>
      <div className="sh-halves">
        {half(0, `Places 0 to ${h - 1}: untouched`, `${h} channels pass by. No weights, no sums.`, false)}
        {half(HALF, `Places ${h} to ${s.channels - 1}: to work`, `${h} channels go through three small layers.`, true)}
      </div>
      <p className="sh-lead">
        The working half uses <b>{s.params[unit].toLocaleString('en')}</b> filter weights. The same three layers over all {s.channels} channels would use{' '}
        {whole(s.channels).toLocaleString('en')}.
      </p>
      <p className="nx-card-foot">The number under a picture is its place among the {s.channels} channels. The split only looks at the place: the first half passes, the second half works.</p>
    </>
  );
}

/** The working branch, for the strongest cell of one new channel: every sum on the way. */
function Work({ model, net, stage, unit, row, at, set }: UnitProps & { at: number; set: (i: number) => void }) {
  const s = model.meta.stages[stage];
  const h = s.channels / 2;
  const u = net.stages[stage][unit];
  const j = rowBefore(row);
  const how = u.how[j] as How;
  const inSide = Math.sqrt(how.before.length);
  const { first, deep, last } = how;
  const step = s.side === inSide ? 1 : 2;
  const from = unit === 0 ? s.in : h;
  const middle = first ? h : s.in;
  const part = at < 6 ? 0 : at < 15 ? 1 : 2;
  const place = model.meta.places[stage][unit + 1][row];
  const m = last.channels[0];
  return (
    <>
      <div className="sh-work">
        <section data-now={part === 0 || undefined}>
          <h3>{first ? '1×1: mix channels at one spot' : 'No first 1×1 here'}</h3>
          {first ? (
            <>
              <MixTable mix={first} now={at} count={from} first="Place" onPick={set} />
              <Rescale s={first}>
                <b>{num(relu(first))}</b>
              </Rescale>
            </>
          ) : (
            <p className="sh-lead">
              The upper branch of a first unit starts with the 3×3, straight on its input. So it reads the {s.in} channels as they are.
            </p>
          )}
        </section>
        <section data-now={part === 1 || undefined}>
          <h3>3×3: one channel alone</h3>
          <div className="sh-pair sh-start">
            <Shown name={`Channel ${m}`} note={`(${inSide}, ${inSide})`}>
              <Pic data={how.before} side={inSide} size={92} at={{ row: how.row * step - 1, col: how.col * step - 1 }} win={3} label="Before the 3×3" />
            </Shown>
            <span className="sh-arrow">→</span>
            <Shown name="After the 3×3" note={`(${s.side}, ${s.side})`}>
              <Pic data={how.after} side={s.side} size={92} at={{ row: how.row, col: how.col }} label="After the 3×3" />
            </Shown>
          </div>
          <Nine values={deep.window} weights={deep.weights} now={at - 6} mark={first ? deep.at : undefined} limit={maxAbs(deep.window)} />
          <Rescale s={deep} plain>
            <b data-second="">{num(deep.z * deep.slope + deep.shift)}</b>
          </Rescale>
        </section>
        <section data-now={part === 2 || undefined}>
          <h3>1×1: mix again</h3>
          <MixTable mix={last} now={at - 15} count={middle} first="Channel" onPick={(i) => set(15 + i)} />
          <Rescale s={last}>
            <b data-third="">{num(how.value, 3)}</b>
          </Rescale>
          <div className="sh-pair sh-end">
            <Shown name={`New channel ${place}`}>
              <Pic data={u.out[row]} side={s.side} size={64} at={{ row: how.row, col: how.col }} label="The new channel" />
            </Shown>
          </div>
        </section>
      </div>
      <p className="nx-card-foot">
        This is the strongest cell of one new channel. The 3×3 is depthwise: each channel has its own 3×3 filter and never sees the others, so only the 1×1 layers mix channels. Each layer ends with batch norm
        (× and +), and ReLU is max(0, …).
      </p>
    </>
  );
}

/** Every channel as a line from its joined place to its new place. */
function Shuffle({ model, net, stage, unit, row, at, set }: UnitProps & { at: number; set: (i: number) => void }) {
  const s = model.meta.stages[stage];
  const [n, h] = [s.channels, s.channels / 2];
  const joined = model.meta.places[stage][unit];
  const [own, setOwn] = useState<number | null>(null);
  const [seen, setSeen] = useState(at);
  // Playing on, or pausing, lets go of a line chosen by hand.
  if (seen !== at) {
    setSeen(at);
    setOwn(null);
  }
  // The clicked channel comes first, then the others. Without motion the last step is what shows, so that is the clicked one.
  const p = own ?? joined[(rowBefore(row) + at + (reducedMotion() ? 1 : 0)) % ROWS];
  const to = shuffled(p, n);
  const w = 728;
  const px = (i: number) => ((i + 0.5) / n) * w;
  const drawn = joined.indexOf(p);
  const map = drawn < 0 ? null : net.stages[stage][unit].out[drawn < HALF ? drawn * 2 : (drawn - HALF) * 2 + 1];
  const lines = useMemo(() => [0, 1].map((g) => Array.from({ length: h }, (_, i) => `M${px(i + g * h).toFixed(1)} 40L${px(shuffled(i + g * h, n)).toFixed(1)} 170`).join('')), [n]); // eslint-disable-line react-hooks/exhaustive-deps
  const last = unit === s.units - 1;
  const names = unit === 0 ? ['from the upper branch', 'from the lower branch'] : ['untouched half', 'new from the work'];
  const pick = (ev: React.PointerEvent<SVGSVGElement>) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const i = Math.min(n - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * n)));
    const upper = (ev.clientY - b.top) / b.height < 0.5;
    set(at);
    // Pointing at the lower row finds the joined place that goes there.
    setOwn(upper ? i : i % 2 === 0 ? i / 2 : h + (i - 1) / 2);
  };
  const tone = (i: number) => (unit === 0 || i >= h ? 'var(--sh-work)' : 'var(--sh-kept)');
  return (
    <>
      <svg className="sh-lines" viewBox={`0 0 ${w} 212`} width={w} height={212} onPointerMove={pick} onPointerDown={pick} role="img" aria-label={`Place ${p} of the joined order goes to place ${to}`}>
        <text x={px(h / 2)} y={12}>
          joined: {names[0]}, 0 to {h - 1}
        </text>
        <text x={px(h * 1.5)} y={12}>
          {names[1]}, {h} to {n - 1}
        </text>
        <rect x={0} y={24} width={w / 2 - 1} height={14} fill={tone(0)} />
        <rect x={w / 2 + 1} y={24} width={w / 2 - 1} height={14} fill={tone(h)} opacity={unit === 0 ? 0.6 : 1} />
        {lines.map((d, g) => (
          <path key={g} d={d} stroke={tone(g * h)} opacity={0.28} strokeWidth={n > 200 ? 0.5 : 0.9} />
        ))}
        {Array.from({ length: n }, (_, i) => (
          <rect key={i} x={(i / n) * w} y={172} width={w / n} height={14} fill={tone(i % 2 ? h : 0)} opacity={unit === 0 && i % 2 ? 0.6 : 1} />
        ))}
        {!last && <path d={`M${w / 2} 168V190`} stroke="var(--ink)" strokeWidth={2} />}
        <text x={last ? w / 2 : px(h / 2)} y={204}>
          {last ? 'after the shuffle. The next layer reads all of them' : 'after the shuffle: next unit leaves these alone'}
        </text>
        {!last && (
          <text x={px(h * 1.5)} y={204}>
            next unit works on these
          </text>
        )}
        <path d={`M${px(p)} 24V40L${px(to)} 170V186`} stroke="var(--panel)" strokeWidth={7} />
        <path d={`M${px(p)} 24V40L${px(to)} 170V186`} stroke={tone(p)} strokeWidth={4} />
        <circle cx={px(p)} cy={31} r={5} fill="var(--ink)" />
        <circle cx={px(to)} cy={179} r={5} fill="var(--ink)" />
      </svg>
      <div className="sh-rule">
        <div className="sh-rule-map">{map ? <Pic data={map} side={s.side} size={64} label="The channel that moves" /> : <span>not drawn on the board</span>}</div>
        <p className="sh-eq">
          {p < h ? (
            <>
              place {p} is in the first half: 2 × {p} = <b>{to}</b>
            </>
          ) : (
            <>
              place {p} is in the second half: 2 × ({p} − {h}) + 1 = <b>{to}</b>
            </>
          )}
        </p>
      </div>
      <p className="nx-card-foot">
        Like shuffling two half decks of cards: one from the left, one from the right. The numbers inside a channel do not change, it only moves. Point at the lines to choose a channel.
      </p>
    </>
  );
}

/** How far information from one channel gets, with and without shuffling. */
function Reach({ model, stage }: UnitProps) {
  const s = model.meta.stages[stage];
  const n = s.channels;
  const [start, setStart] = useState(model.meta.places[stage][1][HALF]);
  const more = s.units - 1;
  const [on, off] = useMemo(() => [reach(n, start, more, true), reach(n, start, more, false)], [n, start, more]);
  // How long it would take if the stage simply went on.
  const long = useMemo(() => {
    const full = start === 0 ? -1 : reach(n, start, 20, true).findIndex((a) => total(a) === n - 1 || total(a) === n);
    return full;
  }, [n, start]);
  const next = stage < 2 ? `${stageName(stage + 1)}, unit 1` : 'conv5';
  const chart = (name: string, rows: Uint8Array[]) => (
    <section>
      <h3>{name}</h3>
      {rows.map((r, i) => (
        <div key={i} className="sh-reach-row">
          <span>{i === 0 ? 'after unit 1' : `after unit ${i + 1}`}</span>
          <ReachStrip data={r} onPick={setStart} />
          <b>{total(r)}</b>
        </div>
      ))}
      <div className="sh-reach-row">
        <span>{next}</span>
        <i>reads all {n}</i>
        <b />
      </div>
    </section>
  );
  return (
    <>
      <div className="sh-reach-pick">
        <label>
          Start from the channel at place <b>{start}</b>
          <input type="range" min={0} max={n - 1} value={start} onChange={(ev) => setStart(Number(ev.target.value))} />
        </label>
      </div>
      <div className="sh-reach">
        {chart('With the shuffle', on)}
        {chart('Without any shuffle', off)}
      </div>
      <p className="sh-lead" role="status">
        {start === 0
          ? 'Place 0 is special: the shuffle always sends it back to place 0, so no unit of this stage works on it. Only the next layer reads it.'
          : start < n / 2
            ? `Without shuffling this channel is never worked on, so no other channel of the stage hears it. With the shuffle, ${total(on[more])} of ${n} places carry something of it when the stage ends.`
            : `Without shuffling only the working half hears this channel: ${total(off[more])} of ${n} places. With the shuffle it is ${total(on[more])} of ${n} when the stage ends.`}
        {long > more && ` If the stage went on, every place but place 0 would carry something of it after unit ${long + 1}. Without shuffling that would never happen.`}
      </p>
      <p className="nx-card-foot">
        A filled mark is a place that can hold information from the chosen channel. {next} reads all channels at once, so there everything meets even without a shuffle.
      </p>
    </>
  );
}
function ReachStrip({ data, onPick }: { data: Uint8Array; onPick: (p: number) => void }) {
  const n = data.length;
  // One path for all filled places, joined where neighbours are filled too.
  let d = '';
  for (let i = 0; i < n; i++) if (data[i]) d += `M${i} 0h1v1h-1z`;
  return (
    <svg
      viewBox={`0 0 ${n} 1`}
      preserveAspectRatio="none"
      aria-hidden="true"
      onPointerDown={(ev) => {
        const b = ev.currentTarget.getBoundingClientRect();
        onPick(Math.min(n - 1, Math.floor(((ev.clientX - b.left) / b.width) * n)));
      }}
    >
      <path d={d} fill="var(--sh-work)" />
      {/* One lonely place is thinner than a screen pixel, so it gets a line of fixed width. */}
      {total(data) <= 2 && Array.from(data, (v, i) => (v ? <path key={i} d={`M${i + 0.5} 0V1`} stroke="var(--sh-work)" strokeWidth={3} vectorEffect="non-scaling-stroke" /> : null))}
    </svg>
  );
}

/** Real answers of the same network with shuffles left out. */
function Skip({ model, photo, stage, unit, cut, onCut }: UnitProps & { cut: Cut; onCut: (c: Cut) => void }) {
  const { off, classes, probs } = photo.meta;
  const { names, stages } = model.meta;
  const best = names[classes[0]];
  const run = cut && (cut.unit === 'all' ? off.stage[cut.stage] : off.one[cut.stage][cut.unit]);
  const runs = [...off.one.flat(), ...off.stage];
  const kept = runs.filter((r) => r.best[0] === classes[0]).length;
  const cell = (r: PhotoMeta['off']['stage'][number], name: string, k: number, u: number | 'all') => (
    <li key={name} data-now={(cut?.stage === k && cut.unit === u) || undefined} data-same={r.best[0] === classes[0] || undefined}>
      <span>{name}</span> {names[r.best[0]]} <small>{share(r.best[1])}</small>
    </li>
  );
  return (
    <>
      <div className="sh-tabs">
        <Choice
          label="Do not shuffle in"
          value={!cut ? 'none' : cut.unit === 'all' ? 'all' : 'one'}
          onChange={(v) => onCut(v === 'none' ? null : { stage, unit: v === 'all' ? 'all' : unit })}
          options={[
            { value: 'none', label: 'Shuffle everywhere' },
            { value: 'one', label: `Unit ${unit + 1}` },
            { value: 'all', label: `All units of ${stageName(stage)}` },
          ]}
        />
      </div>
      <p className="sh-verdict" role="status">
        {!run ? (
          <>
            With every shuffle, ShuffleNet says <b>{best}</b>, {pct(probs[0])}.
          </>
        ) : run.best[0] === classes[0] ? (
          <>
            It still says <b>{best}</b>: {pct(probs[0])} became {pct(run.best[1])}.
          </>
        ) : (
          <>
            Now it says <b>{names[run.best[0]]}</b>, {pct(run.best[1])}. {capital(best)} went from {pct(probs[0])} to {share(run.probs[0])}.
          </>
        )}
      </p>
      <div className="sh-skips">
        {stages.map((_, k) => (
          <section key={k}>
            <h3>{stageName(k)}</h3>
            <ol>
              {off.one[k].map((r, u) => cell(r, `${u + 1}`, k, u))}
              {cell(off.stage[k], 'all', k, 'all')}
            </ol>
          </section>
        ))}
      </div>
      <p className="nx-card-foot">
        Each line is the real answer of PyTorch without the shuffle of that unit, or of all units in the stage. {kept === 0 ? `${capital(best)} never wins.` : `${capital(best)} still wins in ${kept} of ${runs.length}.`} Be fair: this network was trained with shuffles,
        so every later weight expects its channel at a fixed place. It shows how much it depends on that order, not how good a network trained without shuffles would be.
      </p>
    </>
  );
}

/** conv5 and the average: 464 channels become 1,024, and each map becomes one number. */
export function LastCard({ x, y, net, model, row, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; row: number; onClose: () => void }) {
  const l = net.last[row];
  const sweep = useSweep(6 + 3, 700, row);
  const from = model.meta.stages[2].channels;
  const sum = add(l.map);
  return (
    <Card x={x} y={y} w={560} title={`conv5, channel ${model.meta.last[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`One last 1×1 layer reads all ${from} channels and makes 1,024. Then each map is averaged to a single number. The table explains its strongest cell.`}>
      <div className="sh-lastrow">
        <section>
          <MixTable mix={l.mix} now={sweep.at} count={from} first="Place" onPick={sweep.set} />
          <Rescale s={l.mix}>
            <b>{num(l.value, 3)}</b>
          </Rescale>
        </section>
        <section>
          <Shown name="New map" note="(7, 7)">
            <Pic data={l.map} side={7} size={150} at={{ row: l.row, col: l.col }} label="The new map" />
          </Shown>
          <p className="sh-eq">
            all 49 cells: {num(sum, 3)}
            <br />
            {num(sum, 3)} ÷ 49 = <b data-second="">{num(l.mean, 3)}</b>
          </p>
        </section>
      </div>
    </Card>
  );
}

/** Average each map, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, index, cut, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; cut: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const [now, setNow] = useState<number | null>(null);
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const shown = w.average.reduce((t, v, i) => t + v * w.weight[i], 0);
  return (
    <Card x={x} y={y} w={500} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Each of the 1,024 maps of conv5 is averaged to one number, and every class has its own weight for it.${cut ? ' This is the sum with every shuffle. The bars on the right are for the run without.' : ''}`}>
      <table className="sh-mix sh-why" onPointerLeave={() => setNow(null)}>
        <thead>
          <tr>
            <th scope="col">Map</th>
            <th scope="col">Average</th>
            <th scope="col">Weight</th>
            <th scope="col">Adds</th>
          </tr>
        </thead>
        <tbody>
          {w.channels.map((c, i) => (
            <tr key={c} data-now={now === i || undefined} onPointerEnter={() => setNow(i)}>
              <td>
                <span className="sh-mini">
                  <Pixels data={maps.subarray(i * 49, i * 49 + 49)} rows={7} cols={7} />
                </span>{' '}
                {c}
              </td>
              <td>{num(w.average[i], 3)}</td>
              <td>× {num(w.weight[i], 3)}</td>
              <td>{num(w.average[i] * w.weight[i], 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={3}>These eight, the largest</td>
            <td>{num(shown, 3)}</td>
          </tr>
          <tr>
            <td colSpan={3}>The other {(1024 - w.channels.length).toLocaleString('en')} maps</td>
            <td>{num(w.rest, 3)}</td>
          </tr>
          <tr>
            <td colSpan={3}>Bias</td>
            <td>{num(w.bias, 3)}</td>
          </tr>
          <tr data-sum="">
            <td colSpan={3}>Score</td>
            <td>{num(w.score, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="sh-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000
        <br />= {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}
