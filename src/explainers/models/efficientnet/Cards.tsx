import { useMemo, useState, type CSSProperties, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { sigmoid } from '../../engine/math';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, useTheme, type Scale } from '../../ui';
import { EVERY, MODES, mean, patch, silu, takeApart, type Block, type Held, type Line, type Mode, type ModelMeta, type Net, type PhotoMeta, type Size } from './data';

/* ---------------------------------------------------------------- small parts */

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, limit, at, win = 1, onCell, label }: { data: Float32Array; side: number; size: number; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron ef-pic" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
function Shown({ name, note, children }: { name: string; note?: string; children: ReactNode }) {
  return (
    <div className="ef-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
const sized = (side: number) => `(${side}, ${side})`;
const plus = (v: number, d = 2) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
const big = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString('en') : num(v));
function usePaint() {
  const { dark } = useTheme();
  return (v: number, scale: Scale): CSSProperties => {
    const c = colorOf(v, scale, dark);
    return { background: css(c), color: inkOn(c) };
  };
}
/** Walks over a map in at most 14 × 14 stops, so that a full pass stays short. */
function useWalk(side: number, ms: number, restartOn: unknown) {
  const n = Math.min(14, side);
  const step = side / n;
  const sweep = useSweep(n * n, ms, restartOn);
  const at = { row: Math.floor(sweep.at / n) * step, col: (sweep.at % n) * step };
  const choose = (from: number) => (c: Cell) => {
    const f = (v: number) => Math.min(n - 1, Math.floor((v / from) * n));
    sweep.set(f(c.row) * n + f(c.col));
  };
  return { ...sweep, cell: at, k: at.row * side + at.col, choose };
}

/** A curve with the current value on it: SiLU, or the sigmoid that makes a dial. */
function Curve({ kind, z, reach = 6 }: { kind: 'silu' | 'sigmoid'; z: number; reach?: number }) {
  const f = kind === 'silu' ? silu : sigmoid;
  const r = Math.max(4, Math.ceil(reach));
  const [w, h] = [168, 104];
  const top = kind === 'silu' ? r : 1;
  const low = kind === 'silu' ? -r * 0.16 : 0;
  const X = (v: number) => 8 + ((Math.max(-r, Math.min(r, v)) + r) / (2 * r)) * (w - 16);
  const Y = (v: number) => h - 18 - ((v - low) / (top - low)) * (h - 30);
  const d = useMemo(() => Array.from({ length: 61 }, (_, i) => -r + (i / 60) * 2 * r).map((v, i) => `${i ? 'L' : 'M'}${X(v).toFixed(1)} ${Y(f(v)).toFixed(1)}`).join(''), [r, kind]); // eslint-disable-line react-hooks/exhaustive-deps
  const color = kind === 'sigmoid' ? 'var(--share)' : 'var(--ink)';
  return (
    <svg className="ef-curve" viewBox={`0 0 ${w} ${h}`} width={w} height={h} role="img" aria-label={`${kind === 'silu' ? 'SiLU' : 'Sigmoid'} curve: ${num(z)} becomes ${num(f(z))}`}>
      <path d={`M8 ${Y(0)}H${w - 8}M${X(0)} 8V${h - 16}`} stroke="var(--line)" />
      <path d={d} fill="none" stroke={color} strokeWidth={2} />
      <path d={`M${X(z)} ${Y(0)}V${Y(f(z))}`} stroke="var(--control)" strokeDasharray="3 3" />
      <circle cx={X(z)} cy={Y(f(Math.max(-r, Math.min(r, z))))} r={5} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
      <text x={8} y={h - 4}>{num(-r, 0)}</text>
      <text x={w - 8} y={h - 4} textAnchor="end">{r}</text>
      <text x={8} y={18}>{kind === 'silu' ? 'SiLU' : 'sigmoid'}</text>
    </svg>
  );
}

/** A dial from 0 to 1: how far the ring is filled is how much of the channel is let through. */
export function Dial({ value, size = 38, digits = 2 }: { value: number; size?: number; digits?: number }) {
  const len = 2 * Math.PI * 16.5;
  return (
    <svg className="ef-dial" viewBox="0 0 38 38" width={size} height={size} aria-hidden="true">
      <circle cx={19} cy={19} r={16.5} className="ef-dial-track" />
      <circle cx={19} cy={19} r={16.5} className="ef-dial-fill" strokeDasharray={`${value * len} ${len}`} transform="rotate(-90 19 19)" />
      <text x={19} y={22.5} textAnchor="middle">
        {num(value, digits)}
      </text>
    </svg>
  );
}

/** Rescale and curve, written out: the same three lines after every convolution. */
function After({ sum, slope, shift, curved }: { sum: number; slope: number; shift: number; curved: boolean }) {
  const z = sum * slope + shift;
  return (
    <p className="ef-eq">
      <span>batch norm rescales it</span>
      <br />
      {num(sum, 3)} × {num(slope, 3)} {plus(shift, 3)} = {curved ? num(z, 3) : <b>{num(z, 3)}</b>}
      {curved && (
        <>
          <br />
          SiLU({num(z)}) = <b>{num(silu(z), 2)}</b>
        </>
      )}
    </p>
  );
}

/* ---------------------------------------------------------------- filters */

const COLORS = ['Red', 'Green', 'Blue'];
export function ConvCard({ x, y, net, row, channel, onClose }: { x: number; y: number; net: Net; row: number; channel: number; onClose: () => void }) {
  const paint = usePaint();
  const out = net.conv[row];
  const walk = useWalk(112, 420, row);
  const w = net.first.weight(channel);
  const wTop = maxAbs(w);
  const cells = net.planes.map((p) => patch(p, 224, 3, 2, walk.cell.row, walk.cell.col));
  const subs = cells.map((c, k) => c.reduce((t, v, i) => t + v * w[k * 9 + i], 0));
  const sum = subs.reduce((a, b) => a + b, 0);
  return (
    <Card x={x} y={y} w={690} title="First convolution, 3×3" onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot="In each cell the top number is the pixel and the bottom number is the filter weight. The filter moves 2 pixels at a time, so the map is half as wide. Outside the photo counts as 0.">
      <div className="ef-conv">
        <div className="ef-colors">
          {net.planes.map((p, k) => (
            <div key={k}>
              <Shown name={COLORS[k]}>
                <Pic data={p} side={224} size={80} at={{ row: walk.cell.row * 2 - 1, col: walk.cell.col * 2 - 1 }} win={3} onCell={walk.choose(224)} label={`${COLORS[k]} part of the photo`} />
              </Shown>
              <div className="ef-cells" style={{ gridTemplateColumns: 'repeat(3, 44px)' }} role="img" aria-label="Nine pixels, each times its weight">
                {cells[k].map((v, i) => (
                  <span key={i}>
                    <i style={paint(v / 2.7, 'signed')}>{num(v)}</i>
                    <i style={paint(w[k * 9 + i] / wTop, 'weight')}>×{num(w[k * 9 + i])}</i>
                  </span>
                ))}
              </div>
              <code>= {num(subs[k])}</code>
            </div>
          ))}
        </div>
        <div className="ef-side">
          <Shown name="New map" note="(112, 112)">
            <Pic data={out} side={112} size={120} at={walk.cell} onCell={walk.choose(112)} label="The map this filter makes" />
          </Shown>
          <p className="ef-eq">
            {num(subs[0])} {plus(subs[1])} {plus(subs[2])} = {num(sum, 3)}
          </p>
          <After sum={sum} slope={net.first.slope[channel]} shift={net.first.shift[channel]} curved />
          <Curve kind="silu" z={sum * net.first.slope[channel] + net.first.shift[channel]} />
        </div>
      </div>
    </Card>
  );
}

/** One filter per map: no mixing between channels. */
export function DepthCard({ x, y, b, index, row, channel, onClose }: { x: number; y: number; b: Block; index: number; row: number; channel: number; onClose: () => void }) {
  const paint = usePaint();
  const walk = useWalk(b.side, 320, `${index}-${row}`);
  const [map, out, w] = [b.read[row], b.dw[row], b.depth.weight(row)];
  const cells = patch(map, b.from, b.kernel, b.stride, walk.cell.row, walk.cell.col);
  const [vTop, wTop] = [maxAbs(cells), maxAbs(w)];
  const sum = cells.reduce((t, v, i) => t + v * w[i], 0);
  const z = sum * b.depth.slope[row] + b.depth.shift[row];
  const p = (b.kernel - 1) / 2;
  const plain = b.kernel * b.kernel * b.wide * b.wide;
  return (
    <Card x={x} y={y} w={690} title={`Block ${index + 1}: depthwise filter, channel ${channel}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle}>
      <div className="ef-row">
        <Shown name="One map in" note={sized(b.from)}>
          <Pic data={map} side={b.from} size={160} at={{ row: walk.cell.row * b.stride - p, col: walk.cell.col * b.stride - p }} win={b.kernel} onCell={walk.choose(b.from)} label="The map before the filter" />
        </Shown>
        <div className="ef-cells" style={{ gridTemplateColumns: `repeat(${b.kernel}, ${b.kernel === 3 ? 56 : 47}px)` }} role="img" aria-label={`${b.kernel ** 2} values, each times its weight`}>
          {cells.map((v, i) => (
            <span key={i}>
              <i style={paint(v / vTop, 'signed')}>{num(v)}</i>
              <i style={paint(w[i] / wTop, 'weight')}>×{num(w[i])}</i>
            </span>
          ))}
        </div>
        <Shown name="One map out" note={sized(b.side)}>
          <Pic data={out} side={b.side} size={160} at={walk.cell} onCell={walk.choose(b.side)} label="The map after the filter" />
        </Shown>
      </div>
      <div className="ef-row ef-under">
        <div>
          <p className="ef-eq">
            {b.kernel ** 2} products added up = {num(sum, 3)}
          </p>
          <After sum={sum} slope={b.depth.slope[row]} shift={b.depth.shift[row]} curved />
        </div>
        <Curve kind="silu" z={z} />
      </div>
      <p className="nx-card-foot">
        Each of the {b.wide.toLocaleString('en')} maps has its own {b.kernel}×{b.kernel} filter and never looks at the others. That takes {(b.kernel ** 2 * b.wide).toLocaleString('en')} weights. A normal {b.kernel}×{b.kernel} convolution between {b.wide.toLocaleString('en')} maps would need{' '}
        {plain.toLocaleString('en')}.{b.stride === 2 && ' This one moves 2 cells at a time, so the map gets half as wide.'}
      </p>
    </Card>
  );
}

/** 1×1 convolution: at one spot, every map times its weight. Used to widen, to narrow, and before the average. */
export function OneCard({ x, y, title, sources, side, channels, total, line, row, after, curved, out, foot, onClose }: { x: number; y: number; title: string; sources: Float32Array[]; side: number; channels: number[]; total: number; line: Line; row: number; after: Float32Array; curved: boolean; out: Float32Array; foot: ReactNode; onClose: () => void }) {
  const paint = usePaint();
  const strongest = useMemo(() => {
    let k = 0;
    out.forEach((v, i) => Math.abs(v) > Math.abs(out[k]) && (k = i));
    return k;
  }, [out]);
  const [picked, setPicked] = useState<{ out: Float32Array; k: number } | null>(null);
  const k = picked?.out === out ? picked.k : strongest;
  const { parts, sum, others } = takeApart(sources, line, row, after[k], k);
  const sweep = useSweep(parts.length + 4, 520, title);
  const vTop = maxAbs(parts.map((p) => p.value));
  const wTop = maxAbs(parts.map((p) => p.weight));
  const aTop = maxAbs([...parts.map((p) => p.adds), others]);
  const at = { row: Math.floor(k / side), col: k % side };
  const bar = (v: number) => <span className="ef-bar" style={{ ...paint(v < 0 ? -0.85 : 0.85, 'signed'), width: `${(Math.abs(v) / aTop) * 44}%`, left: v < 0 ? undefined : '50%', right: v < 0 ? '50%' : undefined }} />;
  const seen = (i: number): CSSProperties => ({ opacity: sweep.at >= i ? 1 : 0.28 });
  return (
    <Card x={x} y={y} w={690} title={title} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={foot}>
      <div className="ef-one">
        <table className="ef-table-sum">
          <thead>
            <tr>
              <th scope="col">Map</th>
              <th scope="col">Value here</th>
              <th scope="col">Weight</th>
              <th scope="col">Adds</th>
              <th aria-hidden="true" />
            </tr>
          </thead>
          <tbody>
            {parts.map((p, i) => (
              <tr key={i} style={seen(i)} data-now={sweep.at === i || undefined} onPointerEnter={() => sweep.set(i)}>
                <td>
                  <span className="ef-mini">
                    <Pixels data={sources[i]} rows={side} cols={side} />
                  </span>
                  {channels[i]}
                </td>
                <td>
                  <i style={paint(p.value / vTop, 'signed')}>{num(p.value)}</i>
                </td>
                <td>
                  <i style={paint(p.weight / wTop, 'weight')}>×{num(p.weight, 3)}</i>
                </td>
                <td>{num(p.adds, 3)}</td>
                <td className="ef-bar-cell">{bar(p.adds)}</td>
              </tr>
            ))}
            <tr style={seen(10)} data-sum="" data-now={sweep.at === 10 || undefined}>
              <td colSpan={3}>The other {(total - parts.length).toLocaleString('en')} maps together</td>
              <td>{num(others, 3)}</td>
              <td className="ef-bar-cell">{bar(others)}</td>
            </tr>
            <tr style={seen(11)} data-sum="">
              <td colSpan={3}>Sum</td>
              <td>{num(sum, 3)}</td>
              <td />
            </tr>
          </tbody>
        </table>
        <div className="ef-side">
          <Shown name="New map" note={`${sized(side)}, point to choose a spot`}>
            <Pic data={out} side={side} size={150} at={at} onCell={(c) => setPicked({ out, k: c.row * side + c.col })} label="The new map" />
          </Shown>
          <div style={seen(12)}>
            <After sum={sum} slope={line.slope[row]} shift={line.shift[row]} curved={curved} />
            {curved && <Curve kind="silu" z={after[k]} />}
          </div>
        </div>
      </div>
    </Card>
  );
}

export function SumCard({ x, y, b, index, row, channel, onClose }: { x: number; y: number; b: Block; index: number; row: number; channel: number; onClose: () => void }) {
  const walk = useWalk(b.side, 320, `${index}-${row}`);
  const maps = [b.input[row], b.change[row], b.result[row]];
  const limit = Math.max(...maps.map(maxAbs));
  const [a, c, o] = maps.map((m) => m[walk.k]);
  const pic = (i: number, name: string) => (
    <Shown name={name} note={sized(b.side)}>
      <Pic data={maps[i]} side={b.side} size={160} limit={limit} at={walk.cell} onCell={walk.choose(b.side)} label={name} />
    </Shown>
  );
  return (
    <Card x={x} y={y} w={620} title={`Block ${index + 1}: the shortcut, map ${channel}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot="What came into the block is added to what the block made. The block only has to learn a change. There is no curve after this sum. A block has a shortcut only when its maps keep their size and their number.">
      <div className="ef-row">
        {pic(0, 'What came in')}
        <span className="ef-op">+</span>
        {pic(1, 'What the block made')}
        <span className="ef-op">=</span>
        {pic(2, 'What goes on')}
      </div>
      <p className="ef-eq">
        {num(a, 3)} {plus(c, 3)} = <b>{num(o, 3)}</b>
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- the dials */

export type Tab = 'how' | 'photos' | 'hold';
interface DialProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  id: string;
  b: Block;
  index: number;
  row: number;
}
export const DIAL_CARD = 715;
export function DialCard({ x, y, tab, onTab, held, onHold, thumb, onClose, ...p }: DialProps & { x: number; y: number; tab: Tab; onTab: (t: Tab) => void; held: Held; onHold: (h: Held) => void; thumb: (id: string) => ReactNode; onClose: () => void }) {
  const sweep = useSweep(5, 1500, `${p.index}-${p.row}-${tab}`);
  return (
    <Card x={x} y={y} w={DIAL_CARD} title={`Block ${p.index + 1}: the dial of channel ${p.model.meta.inner[p.index][p.row]}`} onClose={onClose} playing={sweep.playing} onPlay={tab === 'how' ? sweep.toggle : undefined}>
      <div className="ef-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'how', label: 'How it is set' },
            { value: 'photos', label: 'Five photos' },
            { value: 'hold', label: 'Hold the dials' },
          ]}
        />
      </div>
      {tab === 'how' && <How {...p} at={sweep.at} set={sweep.set} />}
      {tab === 'photos' && <Photos {...p} thumb={thumb} />}
      {tab === 'hold' && <Hold {...p} held={held} onHold={onHold} />}
    </Card>
  );
}

function How({ model, b, index, row, at, set }: DialProps & { at: number; set: (i: number) => void }) {
  const paint = usePaint();
  const s = b.squeeze[row];
  const best = s.terms.reduce((m, t, j) => (Math.abs(t) > Math.abs(s.terms[m]) ? j : m), 0);
  const [picked, setPicked] = useState<number | null>(null);
  const j = picked !== null && picked < b.hidden.length ? picked : best;
  const h = b.hidden[j];
  const hTop = maxAbs(b.hidden.map((v) => v.value));
  const tTop = maxAbs([...s.terms, s.bias]);
  const limit = maxAbs(b.dw[row]);
  const strongest = useMemo(() => b.dw[row].reduce((m, v, k, a) => (Math.abs(v) > Math.abs(a[m]) ? k : m), 0), [b, row]);
  const [cell, setCell] = useState<{ k: number; of: Float32Array } | null>(null);
  const k = cell?.of === b.dw[row] ? cell.k : strongest;
  const spot = { row: Math.floor(k / b.side), col: k % b.side };
  const pick = (c: Cell) => setCell({ k: c.row * b.side + c.col, of: b.dw[row] });
  const step = (i: number, name: string, body: ReactNode) => (
    <section data-off={at < i || undefined} data-now={at === i || undefined} onPointerEnter={() => set(Math.max(i, at))}>
      <h3>
        {i + 1}. {name}
      </h3>
      {body}
    </section>
  );
  const pitch = Math.min(22, 210 / s.terms.length);
  return (
    <>
      <div className="ef-how">
        {step(
          0,
          'Average the map',
          <>
            <Pic data={b.dw[row]} side={b.side} size={78} limit={limit} label="The map after the depthwise filter" />
            <p className="ef-eq">
              {(b.side * b.side).toLocaleString('en')} values
              <br />
              average <b>{num(s.average, 3)}</b>
            </p>
          </>,
        )}
        {step(
          1,
          `First small layer, ${b.wide.toLocaleString('en')} → ${b.hidden.length}`,
          <>
            <div className="ef-hidden">
              {b.hidden.map((v, i) => (
                <button key={i} type="button" aria-pressed={i === j} aria-label={`Number ${i + 1}: ${num(v.value)}`} title={num(v.value)} style={paint(v.value / hTop, 'signed')} onClick={() => setPicked(i)} />
              ))}
            </div>
            <p className="ef-eq">
              <span>number {j + 1}, from all averages × weights</span>
              <br />
              10 drawn maps: {num(h.drawn)}
              <br />
              other {(b.wide - 10).toLocaleString('en')}: {num(h.others)}, bias: {num(h.bias)}
              <br />
              SiLU({num(h.sum)}) = <b>{num(h.value)}</b>
            </p>
          </>,
        )}
        {step(
          2,
          `Second small layer, ${b.hidden.length} → ${b.wide.toLocaleString('en')}`,
          <>
            <svg viewBox="0 0 220 78" width={220} height={78} role="img" aria-label={`What each of the ${s.terms.length} numbers adds to this dial`}>
              <path d="M0 39H220" stroke="var(--control)" />
              {s.terms.map((t, i) => {
                const height = (Math.abs(t) / tTop) * 36;
                return <rect key={i} x={i * pitch + pitch * 0.12} width={pitch * 0.76} y={t >= 0 ? 39 - height : 39} height={Math.max(0.8, height)} fill={paint(t < 0 ? -0.85 : 0.85, 'signed').background as string} stroke={i === j ? 'var(--ink)' : 'none'} strokeWidth={1.5} />;
              })}
            </svg>
            <p className="ef-eq">
              number {j + 1} adds {num(s.terms[j], 3)}
              <br />
              all {s.terms.length} add {num(s.sum - s.bias, 3)}
              <br />
              with bias {num(s.bias, 3)}: <b>{num(s.sum, 3)}</b>
            </p>
          </>,
        )}
        {step(
          3,
          'Sigmoid gives 0 to 1',
          <>
            <div className="ef-row">
              <Curve kind="sigmoid" z={s.sum} reach={Math.max(5, Math.abs(s.sum))} />
              <Dial value={s.dial} size={66} digits={2} />
            </div>
            <p className="ef-eq">
              sigmoid({num(s.sum, 3)}) = <b>{num(s.dial, 3)}</b>
            </p>
          </>,
        )}
        {step(
          4,
          'Turn the whole map down',
          <>
            <div className="ef-row">
              <Pic data={b.dw[row]} side={b.side} size={78} limit={limit} at={spot} onCell={pick} label="Before" />
              <span className="ef-op ef-op--dial">× {num(s.dial, 3)} =</span>
              <Pic data={b.turned[row]} side={b.side} size={78} limit={limit} at={spot} onCell={pick} label="After" />
            </div>
            <p className="ef-eq">
              {num(b.dw[row][k], 2)} × {num(s.dial, 3)} = <b>{num(b.turned[row][k], 2)}</b>
            </p>
          </>,
        )}
      </div>
      <p className="nx-card-foot">
        Every one of the {b.wide.toLocaleString('en')} dials of block {index + 1} is set this way, and each one depends on the averages of all {b.wide.toLocaleString('en')} maps. Click a small square in step 2 to follow that number. This part is called squeeze and excitation. The drawn channels are{' '}
        {model.meta.inner[index].join(', ')}.
      </p>
    </>
  );
}

function Photos({ model, id, b, index, row, thumb }: DialProps & { thumb: (id: string) => ReactNode }) {
  const paint = usePaint();
  const { photos, inner } = model.meta;
  const mine = photos.map((p) => p.dials[index][row]);
  const sorted = useMemo(() => Float32Array.from(b.dials).sort(), [b]);
  const w = 660;
  const area = useMemo(() => `M0 70${Array.from(sorted, (v, i) => `L${((i / (sorted.length - 1)) * w).toFixed(1)} ${(70 - v * 64).toFixed(1)}`).join('')}L${w} 70Z`, [sorted]);
  return (
    <>
      <table className="ef-photo-table">
        <thead>
          <tr>
            <th scope="col">Channel</th>
            {inner[index].map((c, r) => (
              <th key={c} scope="col" data-now={r === row || undefined}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {photos.map((p) => (
            <tr key={p.id} data-now={p.id === id || undefined}>
              <th scope="row">
                {thumb(p.id)} {p.id}
              </th>
              {p.dials[index].map((v, r) => (
                <td key={r} data-now={r === row || undefined} style={paint(v, 'share')}>
                  {num(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="ef-verdict">
        The dial of channel {inner[index][row]} goes from {num(Math.min(...mine))} to {num(Math.max(...mine))} between these photos.
      </p>
      <svg className="ef-sorted" viewBox={`0 0 ${w} 72`} width={w} height={72} role="img" aria-label={`All ${b.wide} dials of this block for this photo, from low to high`}>
        <path d={`M0 6H${w}M0 70H${w}`} stroke="var(--line)" />
        <path d={area} fill="var(--share)" />
      </svg>
      <p className="ef-eq">
        all {b.wide.toLocaleString('en')} dials for this photo, sorted: lowest {num(sorted[0])}, average {num(mean(sorted))}, highest {num(sorted[sorted.length - 1])}
      </p>
      <p className="nx-card-foot">The ten drawn channels are not typical: out of the busier half of the block, they are the ones whose dials differ most between these five photos.</p>
    </>
  );
}

const MODE_NAME: Record<Mode, string> = { one: 'All at 1', same: 'All the same', usual: 'Same for all photos' };
export const heldText = (h: NonNullable<Held>) => `${h.block === EVERY ? 'in all 16 blocks' : `in block ${h.block + 1}`} ${h.mode === 'one' ? 'at 1' : h.mode === 'same' ? 'at the average of their block' : 'at their own average over the five photos'}`;

function Hold({ model, photo, b, index, held, onHold }: DialProps & { held: Held; onHold: (h: Held) => void }) {
  const { off, classes, probs } = photo.meta;
  const { names, blocks } = model.meta;
  const best = names[classes[0]];
  const mode = held?.mode ?? 'usual';
  const run = held && off[held.mode][held.block];
  const runs = off[mode];
  const kept = runs.slice(0, EVERY).filter((r) => r.best[0] === classes[0]).length;
  const meaning = {
    one: 'Every dial is 1, so nothing is turned down.',
    same: `Every channel gets the block's average dial${held && held.block !== EVERY ? `, here ${num(mean(b.dials))}` : ''}. No channel is favoured.`,
    usual: 'Each channel keeps its own average over the five photos. The dials no longer react to this photo.',
  }[mode];
  return (
    <>
      <div className="ef-hold">
        <Choice
          label="Dials"
          value={held?.mode ?? 'free'}
          onChange={(v) => onHold(v === 'free' ? null : { block: held?.block ?? index, mode: v as Mode })}
          options={[{ value: 'free', label: 'Free' }, ...MODES.map((m) => ({ value: m as string, label: MODE_NAME[m] }))]}
        />
        {held && (
          <Choice
            label="Where"
            value={held.block === EVERY ? 'all' : 'one'}
            onChange={(v) => onHold({ ...held, block: v === 'all' ? EVERY : index })}
            options={[
              { value: 'one', label: `Only block ${index + 1}` },
              { value: 'all', label: 'All 16 blocks at once' },
            ]}
          />
        )}
      </div>
      <p className="ef-verdict" role="status">
        {!run ? (
          <>
            With its dials free, the network says <b>{best}</b>, {pct(probs[0])}. Choose how to hold them.
          </>
        ) : run.best[0] === classes[0] ? (
          <>
            {meaning} It still says <b>{best}</b>: {pct(probs[0])} became {pct(run.best[1])}.
          </>
        ) : (
          <>
            {meaning} Now it says <b>{names[run.best[0]]}</b>, {pct(run.best[1])}. {best} went from {pct(probs[0])} to {pct(run.probs[0])}.
          </>
        )}
      </p>
      <svg className="ef-runs" viewBox="0 0 680 150" width={680} height={150} role="img" aria-label={`Share of ${best} when one block is held, for each block: ${runs.map((r, i) => `${i === EVERY ? 'all' : i + 1} ${pct(r.probs[0])}`).join(', ')}`}>
        <path d={`M0 ${110 - probs[0] * 100}H680`} stroke="var(--ink)" strokeDasharray="4 4" />
        {runs.map((r, i) => {
          const x = i * 38 + (i === EVERY ? 24 : 0);
          const on = held?.block === i;
          return (
            <g key={i} transform={`translate(${x} 0)`} opacity={held ? 1 : 0.75}>
              <rect width={30} height={100} y={10} fill="var(--sunk)" opacity={0.7} />
              <rect width={30} height={r.probs[0] * 100} y={110 - r.probs[0] * 100} fill="var(--share)" />
              {r.best[0] !== classes[0] && <path d="M11 116l8 8m0 -8l-8 8" stroke="var(--ink)" strokeWidth={1.8} />}
              {on && <rect x={-3} y={7} width={36} height={121} fill="none" stroke="var(--ink)" strokeWidth={2} />}
              <text x={15} y={144} textAnchor="middle" fontWeight={on ? 800 : 400}>
                {i === EVERY ? 'all' : i + 1}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="nx-card-foot">
        Each bar is one real run with “{MODE_NAME[mode].toLowerCase()}” in that block, and “all” holds all {blocks.length} blocks. Its height is the share left for {best}. The dashed line is the share with free dials. A cross means another answer won. For this photo the
        answer stays the same in {kept} of {EVERY} single blocks. The maps on the board still show the free network.
      </p>
    </>
  );
}

/* ---------------------------------------------------------------- the end */

export function AverageCard({ x, y, net, row, channel, onClose }: { x: number; y: number; net: Net; row: number; channel: number; onClose: () => void }) {
  const paint = usePaint();
  const map = net.last.maps[row];
  const top = maxAbs(map);
  const sweep = useSweep(49, 160, row);
  const soFar = map.subarray(0, sweep.at + 1).reduce((t, v) => t + v, 0);
  return (
    <Card x={x} y={y} w={430} title={`Average of map ${channel}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="Each of the last 1,280 maps becomes one number: how strongly its pattern was found, wherever it was in the photo.">
      <div className="ef-seven" role="img" aria-label="The 49 values of the map">
        {Array.from(map, (v, i) => (
          <span key={i} style={{ ...paint(v / top, 'signed'), opacity: i <= sweep.at ? 1 : 0.3 }} onPointerEnter={() => sweep.set(i)}>
            {num(v)}
          </span>
        ))}
      </div>
      <p className="ef-eq">
        {sweep.at + 1} of 49 added up: {num(soFar, 3)}
        <br />
        all 49, divided by 49 = <b>{num(net.last.averages[row], 3)}</b>
      </p>
    </Card>
  );
}

/** Average of each map, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, index, held, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; held: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const [now, setNow] = useState<number | null>(null);
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const shown = w.average.reduce((t, v, i) => t + v * w.weight[i], 0);
  return (
    <Card x={x} y={y} w={500} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Every class has its own weight for each of the 1,280 averages. These are the ten maps that add most to this class, so they differ from the ten on the board.${held ? ' This is the sum with free dials. The bars on the right are for the run with held dials.' : ''}`}>
      <table className="ef-table-sum" onPointerLeave={() => setNow(null)}>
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
                <span className="ef-mini">
                  <Pixels data={maps.subarray(i * 49, i * 49 + 49)} rows={7} cols={7} />
                </span>
                {c}
              </td>
              <td>{num(w.average[i], 3)}</td>
              <td>× {num(w.weight[i], 3)}</td>
              <td>{num(w.average[i] * w.weight[i], 3)}</td>
            </tr>
          ))}
          {(
            [
              ['These ten, the largest', shown, true],
              ['The other 1,270 maps', w.rest, false],
              ['Bias', w.bias, false],
              ['Score', w.score, true],
            ] as const
          ).map(([name, v, line]) => (
            <tr key={name} data-sum={line ? '' : undefined}>
              <td colSpan={3}>{name}</td>
              <td>{num(v, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="ef-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000 = {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- B0 to B7 */

/** A network as a drawing to scale: the photo, then one bar per block. Longer is deeper, taller is wider. */
export function Outline({ size, unit, over }: { size: Size; unit: { photo: number; bar: number; gap: number; high: number }; over?: Size }) {
  const { photo, bar, gap, high } = unit;
  const base = Math.max(size.picture * photo, Math.max(...size.channels) * high);
  const side = size.picture * photo;
  let x = side + gap * 2;
  const stages = size.blocks.map((n, s) => {
    const from = x;
    x += n * bar + gap;
    return { n, s, from, h: size.channels[s] * high };
  });
  return (
    <svg width={x} height={base} viewBox={`0 0 ${x} ${base}`} aria-hidden="true" className="ef-outline">
      <rect className="ef-outline-photo" x={0.5} y={base - side + 0.5} width={side - 1} height={side - 1} />
      {stages.map(({ n, s, from, h }) => Array.from({ length: n }, (_, i) => <rect key={`${s}-${i}`} x={from + i * bar} y={base - h} width={bar - Math.max(0.5, bar * 0.16)} height={h} />))}
      {over && (
        <g className="ef-outline-over">
          <rect x={1} y={base - over.picture * photo + 1} width={over.picture * photo - 2} height={over.picture * photo - 2} />
          {stages.map(({ s, from }) => (
            <rect key={s} x={from} y={base - over.channels[s] * high} width={over.blocks[s] * bar - bar * 0.16} height={over.channels[s] * high} />
          ))}
        </g>
      )}
    </svg>
  );
}
const total = (s: Size) => s.blocks.reduce((a, b) => a + b, 0);

export function ScaleCard({ x, y, sizes, n, onSize, onClose }: { x: number; y: number; sizes: Size[]; n: number; onSize: (n: number) => void; onClose: () => void }) {
  const s = sizes[n];
  const b0 = sizes[0];
  const times = (a: number, b: number) => (a === b ? '' : `× ${num(a / b, a / b < 10 ? 2 : 1)}`);
  const facts: Array<[string, string, string]> = [
    ['Depth', `${total(s)} blocks`, times(total(s), total(b0))],
    ['Width, last stage', `${s.channels[6]} maps`, times(s.channels[6], b0.channels[6])],
    ['Picture', `${s.picture} × ${s.picture}`, times(s.picture, b0.picture)],
    ['Weights', `${(s.params / 1e6).toFixed(1)} million`, times(s.params, b0.params)],
    ['Multiply-adds', `${s.ops.toFixed(1)} billion`, times(s.ops, b0.ops)],
    ['Right first time', `${s.top1.toFixed(1)}%`, n ? `+ ${(s.top1 - b0.top1).toFixed(1)} points` : ''],
  ];
  const X = (v: number) => 30 + (v / 70e6) * 170;
  const Y = (v: number) => 118 - ((v - 77) / 8) * 100;
  return (
    <Card x={x} y={y} w={760} title={`EfficientNet-${s.name}: ${n ? 'deeper, wider, larger picture' : 'the base network'}`} onClose={onClose} foot="Drawn to scale: the square is the picture, each bar is a block, and its height is the number of maps. The yellow outline is B0. Only B0 runs on this page. The other sizes show their real structure and published results, not values from a photo.">
      <div className="ef-tabs">
        <Choice label="Size" hideLabel value={n} onChange={onSize} options={sizes.map((z, i) => ({ value: i, label: z.name }))} />
      </div>
      <div className="ef-drawing" role="img" aria-label={`${s.name}: ${s.blocks.map((k, i) => `stage ${i + 1} has ${k} blocks of ${s.channels[i]} maps`).join(', ')}`}>
        <Outline size={s} over={b0} unit={{ photo: 0.24, bar: 8.3, gap: 13, high: 0.225 }} />
      </div>
      <div className="ef-facts">
        <table className="ef-table-sum">
          <tbody>
            {facts.map(([name, v, t]) => (
              <tr key={name}>
                <td>{name}</td>
                <td>{v}</td>
                <td>{t}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <svg viewBox="0 0 230 146" width={230} height={146} role="img" aria-label={`Weights against accuracy: ${sizes.map((z) => `${z.name} ${(z.params / 1e6).toFixed(1)} million, ${z.top1.toFixed(1)}%`).join('; ')}`} className="ef-chart">
          {[78, 80, 82, 84].map((v) => (
            <g key={v}>
              <path d={`M30 ${Y(v)}H204`} stroke="var(--line)" />
              <text x={26} y={Y(v) + 4} textAnchor="end">{v}%</text>
            </g>
          ))}
          <path d={sizes.map((z, i) => `${i ? 'L' : 'M'}${X(z.params)} ${Y(z.top1)}`).join('')} fill="none" stroke="var(--control)" strokeWidth={1.5} />
          {sizes.map((z, i) => (
            <circle key={i} cx={X(z.params)} cy={Y(z.top1)} r={i === n ? 6 : 4} fill={i === n ? 'var(--mark)' : 'var(--panel)'} stroke="var(--ink)" strokeWidth={1.5} />
          ))}
          <text x={30} y={138}>0</text>
          <text x={204} y={138} textAnchor="end">70 million weights</text>
        </svg>
      </div>
    </Card>
  );
}
