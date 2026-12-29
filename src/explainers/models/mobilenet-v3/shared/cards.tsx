import { useMemo, useState, type CSSProperties, type ReactNode } from 'react';
import { Card, Pixels, useSweep, type Cell } from '../../../net';
import { colorOf, css, inkOn, maxAbs, num, pct, useTheme, type Scale } from '../../../ui';
import { CURVES, CURVE_NAMES, add, patch, takeApart, type CurveName, type Dials, type Line, type Run, type Split, type Why } from './maths';
import './parts.css';

/* ---------------------------------------------------------------- small parts */

/** A map inside a card. Point at it to choose a cell. */
export function Pic({ data, side, size, limit, at, win = 1, onCell, scale, label }: { data: ArrayLike<number>; side: number; size: number; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; scale?: Scale; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron m3-pic" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} scale={scale} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
export function Shown({ name, note, children }: { name: string; note?: string; children: ReactNode }) {
  return (
    <div className="m3-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
export const sized = (side: number) => `(${side}, ${side})`;
export const plus = (v: number, d = 2) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
export const whole = (v: number) => Math.round(v).toLocaleString('en');
export const big = (v: number) => (v >= 1000 ? whole(v) : num(v));
/** Multiplications in millions, with digits where they matter. */
export const million = (v: number) => (v >= 1e8 ? whole(v / 1e6) : v >= 1e7 ? (v / 1e6).toFixed(1) : (v / 1e6).toFixed(2));
export function usePaint() {
  const { dark } = useTheme();
  return (v: number, scale: Scale): CSSProperties => {
    const c = colorOf(v, scale, dark);
    return { background: css(c), color: inkOn(c) };
  };
}
/** Walks over a map in at most 14 × 14 stops, so that a full pass stays short. */
export function useWalk(side: number, ms: number, restartOn: unknown) {
  const n = Math.min(14, side);
  const step = side / n;
  const sweep = useSweep(n * n, ms, restartOn);
  const at = { row: Math.floor(Math.floor(sweep.at / n) * step), col: Math.floor((sweep.at % n) * step) };
  const choose = (from: number) => (c: Cell) => {
    const f = (v: number) => Math.min(n - 1, Math.floor((v / from) * n));
    sweep.set(f(c.row) * n + f(c.col));
  };
  return { ...sweep, cell: at, k: at.row * side + at.col, choose };
}

/** A curve with the current value on it. `twin` is a second curve, drawn dashed, to compare with. */
export function Curve({ kind, z, reach = 6, twin, w = 168, h = 104, onPick }: { kind: CurveName; z: number; reach?: number; twin?: CurveName; w?: number; h?: number; onPick?: (z: number) => void }) {
  const f = CURVES[kind];
  const gate = kind === 'sigmoid' || kind === 'hardsigmoid';
  const r = Math.max(4, Math.ceil(reach));
  const [top, low] = gate ? [1, 0] : [r, kind === 'relu' ? 0 : -r * 0.16];
  const X = (v: number) => 8 + ((Math.max(-r, Math.min(r, v)) + r) / (2 * r)) * (w - 16);
  const Y = (v: number) => h - 18 - ((v - low) / (top - low)) * (h - 32);
  const trace = (g: (x: number) => number) => Array.from({ length: 121 }, (_, i) => -r + (i / 120) * 2 * r).map((v, i) => `${i ? 'L' : 'M'}${X(v).toFixed(1)} ${Y(g(v)).toFixed(1)}`).join('');
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    onPick?.(Math.max(-r, Math.min(r, (((ev.clientX - b.left) / b.width) * w - 8) / (w - 16) * 2 * r - r)));
  };
  return (
    <svg className="m3-curve" viewBox={`0 0 ${w} ${h}`} width={w} height={h} role="img" aria-label={`${CURVE_NAMES[kind]} curve: ${num(z)} becomes ${num(f(z))}`} onPointerMove={onPick && pick} onPointerDown={onPick && pick} style={{ cursor: onPick && 'crosshair' }}>
      <path d={`M8 ${Y(0)}H${w - 8}M${X(0)} 8V${h - 16}`} stroke="var(--line)" />
      {twin && <path d={trace(CURVES[twin])} fill="none" stroke="var(--control)" strokeWidth={2} strokeDasharray="5 4" />}
      <path d={trace(f)} fill="none" stroke={gate ? 'var(--share)' : 'var(--ink)'} strokeWidth={2.2} />
      <path d={`M${X(z)} ${Y(0)}V${Y(f(Math.max(-r, Math.min(r, z))))}`} stroke="var(--control)" strokeDasharray="3 3" />
      <circle cx={X(z)} cy={Y(f(Math.max(-r, Math.min(r, z))))} r={5} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
      <text x={8} y={h - 4}>{num(-r, 0)}</text>
      <text x={w - 8} y={h - 4} textAnchor="end">{r}</text>
      <text x={X(0)} y={h - 4} textAnchor="middle">0</text>
      <text x={8} y={14}>{CURVE_NAMES[kind]}</text>
    </svg>
  );
}

/** A dial from 0 to 1: how far the ring is filled is how much of the channel is let through. */
export function Dial({ value, size = 38, digits = 2 }: { value: number; size?: number; digits?: number }) {
  const len = 2 * Math.PI * 16.5;
  return (
    <svg className="m3-dial" viewBox="0 0 38 38" width={size} height={size} aria-hidden="true">
      <circle cx={19} cy={19} r={16.5} className="m3-dial-track" />
      <circle cx={19} cy={19} r={16.5} className="m3-dial-fill" strokeDasharray={`${value * len} ${len}`} transform="rotate(-90 19 19)" />
      <text x={19} y={22.5} textAnchor="middle">
        {num(value, digits)}
      </text>
    </svg>
  );
}

/** Rescale and curve, written out: the same lines after every layer. */
export function After({ sum, slope, shift, curve, digits = 3 }: { digits?: number; sum: number; slope: number; shift: number; curve: CurveName | null }) {
  const z = sum * slope + shift;
  // Enough digits of a small slope for the reader to redo the line.
  const fine = Math.min(5, Math.max(3, 2 - Math.floor(Math.log10(Math.abs(slope) + 1e-9))));
  return (
    <p className="m3-eq">
      <span>batch norm rescales it</span>
      <br />
      {num(sum, digits)} × {num(slope, fine)} {plus(shift, 3)} = {curve ? num(z, 3) : <b>{num(z, 3)}</b>}
      {curve && (
        <>
          <br />
          {CURVE_NAMES[curve]}({num(z, 3)}) = <b>{num(CURVES[curve](z), 3)}</b>
        </>
      )}
    </p>
  );
}

/** Values over their weights, as a square of cells. */
export function Cells({ values, weights, top, wTop, size = 44 }: { values: ArrayLike<number>; weights: ArrayLike<number>; top: number; wTop: number; size?: number }) {
  const paint = usePaint();
  const k = Math.round(Math.sqrt(values.length));
  return (
    <div className="m3-cells" style={{ gridTemplateColumns: `repeat(${k}, ${size}px)` }} role="img" aria-label={`${values.length} values, each times its weight`}>
      {Array.from(values, (v, i) => (
        <span key={i}>
          <i style={paint(v / top, 'signed')}>{num(v)}</i>
          <i style={paint(weights[i] / wTop, 'weight')}>×{num(weights[i])}</i>
        </span>
      ))}
    </div>
  );
}

/* ---------------------------------------------------------------- filters */

const COLORS = ['Red', 'Green', 'Blue'];
interface Place {
  x: number;
  y: number;
  onClose: () => void;
}
export function ConvCard({ first, side, row, channel, foot, ...place }: Place & { first: { planes: Float32Array[]; line: Line; maps: Float32Array[]; curve: CurveName }; side: number; row: number; channel: number; foot?: ReactNode }) {
  const half = side / 2;
  const walk = useWalk(half, 420, row);
  const w = first.line.weight(row);
  const cells = first.planes.map((p) => patch(p, side, 3, 2, walk.cell.row, walk.cell.col));
  const subs = cells.map((c, k) => c.reduce((t, v, i) => t + v * w[k * 9 + i], 0));
  const sum = add(subs);
  const [slope, shift] = [first.line.slope[row], first.line.shift[row]];
  return (
    <Card {...place} w={690} title={`First layer, filter ${channel}`} playing={walk.playing} onPlay={walk.toggle} foot={foot ?? 'In each cell the top number is the pixel and the bottom number is the filter weight. The filter moves 2 pixels at a time, so the map is half as wide. Outside the photo counts as 0.'}>
      <div className="m3-conv">
        <div className="m3-colors">
          {first.planes.map((p, k) => (
            <div key={k}>
              <Shown name={COLORS[k]}>
                <Pic data={p} side={side} size={80} at={{ row: walk.cell.row * 2 - 1, col: walk.cell.col * 2 - 1 }} win={3} onCell={walk.choose(side)} label={`${COLORS[k]} part of the photo`} />
              </Shown>
              <Cells values={cells[k]} weights={w.subarray(k * 9, k * 9 + 9)} top={2.7} wTop={maxAbs(w)} size={46} />
              <code>= {num(subs[k])}</code>
            </div>
          ))}
        </div>
        <div className="m3-side">
          <Shown name="New map" note={sized(half)}>
            <Pic data={first.maps[row]} side={half} size={120} at={walk.cell} onCell={walk.choose(half)} label="The map this filter makes" />
          </Shown>
          <p className="m3-eq">
            {num(subs[0])} {plus(subs[1])} {plus(subs[2])} = {num(sum, 3)}
          </p>
          <After sum={sum} slope={slope} shift={shift} curve={first.curve} />
          <Curve kind={first.curve} z={sum * slope + shift} />
        </div>
      </div>
    </Card>
  );
}

/** One filter per map: no mixing between channels. */
export function DepthCard({ b, row, channel, children, foot, ...place }: Place & { b: Split; row: number; channel: number; children?: ReactNode; foot?: ReactNode }) {
  const walk = useWalk(b.side, 320, `${b.index}-${row}`);
  const [map, out, w] = [b.read[row], b.dw[row], b.depth.weight(row)];
  const cells = patch(map, b.from, b.kernel, b.stride, walk.cell.row, walk.cell.col);
  const sum = cells.reduce((t, v, i) => t + v * w[i], 0);
  const p = (b.kernel - 1) / 2;
  return (
    <Card {...place} w={690} title={`Block ${b.index + 1}: one ${b.kernel}×${b.kernel} filter for map ${channel}`} playing={walk.playing} onPlay={walk.toggle}>
      <div className="m3-row">
        <Shown name="One map in" note={sized(b.from)}>
          <Pic data={map} side={b.from} size={160} at={{ row: walk.cell.row * b.stride - p, col: walk.cell.col * b.stride - p }} win={b.kernel} onCell={walk.choose(b.from)} label="The map before the filter" />
        </Shown>
        <Cells values={cells} weights={w} top={maxAbs(cells)} wTop={maxAbs(w)} size={b.kernel === 3 ? 56 : 48} />
        <Shown name="One map out" note={sized(b.side)}>
          <Pic data={out} side={b.side} size={160} at={walk.cell} onCell={walk.choose(b.side)} label="The map after the filter" />
        </Shown>
      </div>
      <div className="m3-row m3-under">
        <div>
          <p className="m3-eq">
            {b.kernel ** 2} products added up = {num(sum, 3)}
          </p>
          <After sum={sum} slope={b.depth.slope[row]} shift={b.depth.shift[row]} curve={b.curve} />
        </div>
        <Curve kind={b.curve} z={sum * b.depth.slope[row] + b.depth.shift[row]} />
      </div>
      {children}
      <p className="nx-card-foot">
        {foot ?? (
          <>
            This is a depthwise filter: each of the {whole(b.wide)} maps has its own {b.kernel}×{b.kernel} filter and never looks at the others. That takes {whole(b.kernel ** 2 * b.wide)} weights. A normal {b.kernel}×{b.kernel} layer between {whole(b.wide)} maps would need{' '}
            {whole(b.kernel ** 2 * b.wide ** 2)}.{b.stride === 2 && ' This one moves 2 cells at a time, so the map gets half as wide.'}
          </>
        )}
      </p>
    </Card>
  );
}

/** For layers whose values are known only at a grid of spots: smaller pictures of the whole maps, and the maps' real side. */
export interface Overview {
  maps: Float32Array[];
  out: Float32Array;
  side: number;
  real: number;
}
/** 1×1 layer: at one spot, every map times its weight. Used to widen, to narrow, and before the average. */
export function OneCard({ title, sources, side, channels, of, line, row, after, curve, foot, overview, ...place }: Place & { overview?: Overview; title: string; sources: Float32Array[]; side: number; channels: number[]; of: number; line: Line; row: number; after: Float32Array; curve: CurveName | null; foot: ReactNode }) {
  const paint = usePaint();
  const strongest = useMemo(() => after.reduce((m, v, i) => (v > after[m] ? i : m), 0), [after]);
  const out = useMemo(() => (curve ? after.map(CURVES[curve]) : after), [after, curve]);
  const [picked, setPicked] = useState<{ of: Float32Array; k: number } | null>(null);
  const k = picked?.of === after ? picked.k : strongest;
  const { parts, sum, others, digits } = takeApart(sources, line, row, after, k);
  const n = parts.length;
  const shown = overview?.side ?? side;
  const spot = { row: Math.floor(((Math.floor(k / side) + (overview ? 0.5 : 0)) / side) * shown), col: Math.floor((((k % side) + (overview ? 0.5 : 0)) / side) * shown) };
  const to = (v: number) => Math.floor((v / shown) * side);
  const sweep = useSweep(n + 4, 520, title);
  const vTop = maxAbs(parts.map((p) => p.value));
  const wTop = maxAbs(parts.map((p) => p.weight));
  const aTop = maxAbs([...parts.map((p) => p.adds), others]);
  const seen = (i: number): CSSProperties => ({ opacity: sweep.at >= i ? 1 : 0.28 });
  return (
    <Card {...place} w={690} title={title} playing={sweep.playing} onPlay={sweep.toggle} foot={foot}>
      <div className="m3-one">
        <table className="m3-sum">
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
                  <span className="m3-mini">
                    <Pixels data={overview ? overview.maps[i] : sources[i]} rows={shown} cols={shown} />
                  </span>
                  {channels[i]}
                </td>
                <td>
                  <i style={paint(p.value / vTop, 'signed')}>{num(p.value)}</i>
                </td>
                <td>
                  <i style={paint(p.weight / wTop, 'weight')}>×{num(p.weight, 3)}</i>
                </td>
                <td>{num(p.adds, digits)}</td>
                <td className="m3-bar-cell">
                  <AddBar v={p.adds} top={aTop} />
                </td>
              </tr>
            ))}
            {of > n && (
              <tr style={seen(n)} data-sum="" data-now={sweep.at === n || undefined}>
                <td colSpan={3}>The other {whole(of - n)} maps together</td>
                <td>{num(others, digits)}</td>
                <td className="m3-bar-cell">
                  <AddBar v={others} top={aTop} />
                </td>
              </tr>
            )}
            <tr style={seen(n + 1)} data-sum="">
              <td colSpan={3}>Sum</td>
              <td>{num(sum, digits)}</td>
              <td />
            </tr>
          </tbody>
        </table>
        <div className="m3-side">
          <Shown name="New map" note={`${sized(overview?.real ?? side)}, point to choose a spot`}>
            <Pic data={overview?.out ?? out} side={shown} size={150} at={spot} onCell={(c) => setPicked({ of: after, k: to(c.row) * side + to(c.col) })} label="The new map" />
          </Shown>
          <div style={seen(n + 2)}>
            <After sum={sum} digits={digits} slope={line.slope[row]} shift={line.shift[row]} curve={curve} />
            {curve && <Curve kind={curve} z={after[k]} />}
          </div>
        </div>
      </div>
    </Card>
  );
}
/** What one part adds: a bar to the right for more, to the left for less. */
export function AddBar({ v, top }: { v: number; top: number }) {
  const paint = usePaint();
  return <span className="m3-bar" style={{ ...paint(v < 0 ? -0.85 : 0.85, 'signed'), width: `${(Math.abs(v) / top) * 46}%`, left: v < 0 ? undefined : '50%', right: v < 0 ? '50%' : undefined }} />;
}

export function SumCard({ title, maps, side, foot, overview, ...place }: Place & { overview?: { maps: Float32Array[]; side: number; real: number }; title: string; maps: [Float32Array, Float32Array, Float32Array]; side: number; foot: ReactNode }) {
  const walk = useWalk(side, 320, title);
  const pics = overview?.maps ?? maps;
  const shown = overview?.side ?? side;
  const cell = overview ? { row: Math.floor(((walk.cell.row + 0.5) / side) * shown), col: Math.floor(((walk.cell.col + 0.5) / side) * shown) } : walk.cell;
  const limit = Math.max(...pics.map(maxAbs));
  const [a, c, o] = maps.map((m) => m[walk.k]);
  const pic = (i: number, name: string) => (
    <Shown name={name} note={sized(overview?.real ?? side)}>
      <Pic data={pics[i]} side={shown} size={160} limit={limit} at={cell} onCell={walk.choose(shown)} label={name} />
    </Shown>
  );
  return (
    <Card {...place} w={620} title={title} playing={walk.playing} onPlay={walk.toggle} foot={foot}>
      <div className="m3-row">
        {pic(0, 'What came in')}
        <span className="m3-op">+</span>
        {pic(1, 'What the block made')}
        <span className="m3-op">=</span>
        {pic(2, 'What goes on')}
      </div>
      <p className="m3-eq">
        {num(a, 3)} {plus(c, 3)} = <b>{num(o, 3)}</b>
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- dials */

/** How one dial is set, in five steps. */
export function HowDial({ b, d, row, at, set }: { b: Split; d: Dials; row: number; at: number; set: (i: number) => void }) {
  const paint = usePaint();
  const s = d.each[row];
  const best = s.terms.reduce((m, t, j) => (Math.abs(t) > Math.abs(s.terms[m]) ? j : m), 0);
  const [picked, setPicked] = useState<number | null>(null);
  const j = picked !== null && picked < d.hidden.length ? picked : best;
  const h = d.hidden[j];
  const n = d.hidden.length;
  const hTop = maxAbs(d.hidden.map((v) => v.value));
  const tTop = maxAbs(s.terms);
  const map = b.dw[row];
  const limit = maxAbs(map);
  const strongest = useMemo(() => map.reduce((m, v, k) => (Math.abs(v) > Math.abs(map[m]) ? k : m), 0), [map]);
  const [cell, setCell] = useState<{ k: number; of: Float32Array } | null>(null);
  const k = cell?.of === map ? cell.k : strongest;
  const spot = { row: Math.floor(k / b.side), col: k % b.side };
  const pick = (c: Cell) => setCell({ k: c.row * b.side + c.col, of: map });
  const step = (i: number, name: string, body: ReactNode) => (
    <section data-off={at < i || undefined} onPointerEnter={() => set(Math.max(i, at))}>
      <h3>
        {i + 1}. {name}
      </h3>
      {body}
    </section>
  );
  const pitch = 220 / n;
  const size = n > 100 ? 11 : n > 60 ? 13 : 18;
  return (
    <div className="m3-how">
      {step(
        0,
        'Average the map',
        <>
          <Pic data={map} side={b.side} size={78} limit={limit} label="The map after the filter" />
          <p className="m3-eq">
            {whole(b.side * b.side)} values
            <br />
            average <b>{num(s.average, 3)}</b>
          </p>
        </>,
      )}
      {step(
        1,
        `First small layer, ${whole(b.wide)} → ${n}`,
        <>
          <div className="m3-hidden" style={{ ['--cell' as string]: `${size}px` }}>
            {d.hidden.map((v, i) => (
              <button key={i} type="button" aria-pressed={i === j} aria-label={`Number ${i + 1}: ${num(v.value)}`} title={num(v.value)} style={paint(v.value / hTop, 'signed')} onClick={() => setPicked(i)} />
            ))}
          </div>
          <p className="m3-eq">
            <span>number {j + 1}, from all averages × weights</span>
            <br />
            {b.dw.length} drawn: {num(h.drawn)}, other {whole(b.wide - b.dw.length)}: {num(h.others)}
            <br />
            bias: {num(h.bias)}
            <br />
            {CURVE_NAMES[d.small]}({num(h.sum)}) = <b>{num(h.value)}</b>
          </p>
        </>,
      )}
      {step(
        2,
        `Second small layer, ${n} → ${whole(b.wide)}`,
        <>
          <svg viewBox="0 0 220 78" width={220} height={78} role="img" aria-label={`What each of the ${n} numbers adds to this dial`}>
            <path d="M0 39H220" stroke="var(--control)" />
            {s.terms.map((t, i) => {
              const height = (Math.abs(t) / tTop) * 36;
              return <rect key={i} x={i * pitch + pitch * 0.12} width={pitch * 0.76} y={t >= 0 ? 39 - height : 39} height={t === 0 ? 0 : Math.max(0.8, height)} fill={paint(t < 0 ? -0.85 : 0.85, 'signed').background as string} stroke={i === j ? 'var(--ink)' : 'none'} strokeWidth={1.5} />;
            })}
          </svg>
          <p className="m3-eq">
            number {j + 1} adds {num(s.terms[j], 3)}
            <br />
            all {n} add {num(s.sum - s.bias, 3)}
            <br />
            with bias {num(s.bias, 3)}: <b>{num(s.sum, 3)}</b>
          </p>
        </>,
      )}
      {step(
        3,
        `${CURVE_NAMES[d.gate][0].toUpperCase()}${CURVE_NAMES[d.gate].slice(1)} gives 0 to 1`,
        <>
          <div className="m3-row">
            <Curve kind={d.gate} z={s.sum} reach={Math.max(5, Math.min(12, Math.abs(s.sum)))} />
            <Dial value={s.dial} size={66} digits={2} />
          </div>
          <p className="m3-eq">
            {d.gate === 'hardsigmoid' ? (
              <>
                ({num(s.sum, 3)} + 3) ÷ 6 = {num((s.sum + 3) / 6, 3)}
                <br />
                kept between 0 and 1: <b>{num(s.dial, 3)}</b>
              </>
            ) : (
              <>
                sigmoid({num(s.sum, 3)}) = <b>{num(s.dial, 3)}</b>
              </>
            )}
          </p>
        </>,
      )}
      {step(
        4,
        'Turn the whole map down',
        <>
          <div className="m3-row">
            <Pic data={map} side={b.side} size={78} limit={limit} at={spot} onCell={pick} label="Before" />
            <span className="m3-op m3-op--dial">× {num(s.dial, 3)} =</span>
            <Pic data={b.turned[row]} side={b.side} size={78} limit={limit} at={spot} onCell={pick} label="After" />
          </div>
          <p className="m3-eq">
            {num(map[k], 2)} × {num(s.dial, 3)} = <b>{num(b.turned[row][k], 2)}</b>
          </p>
        </>,
      )}
    </div>
  );
}

/* ---------------------------------------------------------------- experiments */

/** One bar for each real run: the share left for the answer the untouched network gives. Null where a block has no such part. */
export function Runs({ runs, labels, best, before, name, now, gapAt, width = 658 }: { runs: Array<Run | null>; labels: string[]; best: number; before: number; name: string; now: number | null; gapAt?: number[]; width?: number }) {
  const gaps = gapAt ?? [];
  const pitch = (width - gaps.length * 12) / runs.length;
  const w = pitch * 0.76;
  const X = (i: number) => i * pitch + gaps.filter((g) => g <= i).length * 12;
  const highest = Math.max(before, ...runs.map((r) => r?.probs[0] ?? 0));
  const end = [0.25, 0.5, 1].find((v) => v >= highest) ?? 1;
  const c = Math.min(4, w / 2 - 1);
  return (
    <svg className="m3-runs" viewBox={`0 0 ${width} 144`} width={width} height={144} role="img" aria-label={`Share left for ${name} in each run: ${runs.map((r, i) => `${labels[i]} ${r ? pct(r.probs[0]) : 'none'}`).join(', ')}`}>
      <text x={0} y={11}>
        Share left for {name}. Full height is {end * 100}%, the dashed line is the untouched network.
      </text>
      {runs.map((r, i) => (
        <g key={i} transform={`translate(${X(i)} 20)`}>
          {r ? (
            <>
              <rect width={w} height={86} fill="var(--sunk)" />
              <rect width={w} y={86 - (r.probs[0] / end) * 86} height={(r.probs[0] / end) * 86} fill="var(--share)" />
              {r.best[0] !== best && <path d={`M${w / 2 - c} ${96 - c}l${2 * c} ${2 * c}m0 ${-2 * c}l${-2 * c} ${2 * c}`} stroke="var(--ink)" strokeWidth={1.7} />}
            </>
          ) : (
            <path d={`M${w * 0.25} 84H${w * 0.75}`} stroke="var(--control)" strokeWidth={2} />
          )}
          {now === i && <rect x={-2} y={-3} width={w + 4} height={125} fill="none" stroke="var(--ink)" strokeWidth={2} />}
          <text x={w / 2} y={117} textAnchor="middle" fontWeight={now === i ? 800 : 400}>
            {labels[i]}
          </text>
        </g>
      ))}
      <path d={`M0 ${106 - (before / end) * 86}H${width}`} stroke="var(--ink)" strokeDasharray="4 4" />
    </svg>
  );
}
/** What one run said, next to the untouched network. */
export function Verdict({ run, classes, probs, names, lead }: { run: Run | null; classes: number[]; probs: number[]; names: Record<string, string>; lead: ReactNode }) {
  const best = names[classes[0]];
  return (
    <p className="m3-verdict" role="status">
      {!run ? (
        <>
          The untouched network says <b>{best}</b>, {pct(probs[0])}. {lead}
        </>
      ) : run.best[0] === classes[0] ? (
        <>
          {lead} The answer is still <b>{best}</b>: {pct(probs[0])} became {pct(run.best[1])}.
        </>
      ) : (
        <>
          {lead} Now the answer is <b>{names[run.best[0]]}</b>, {pct(run.best[1])}. {best} went from {pct(probs[0])} to {pct(run.probs[0])}.
        </>
      )}
    </p>
  );
}

/* ---------------------------------------------------------------- the end */

/** The ten inputs that add most to one number, the rest together, the bias and the total. */
export function WhyTable({ w, of, maps, side = 7, unit, value, end }: { w: Why; of: number; maps?: Float32Array; side?: number; unit: string; value: string; end: string }) {
  const [now, setNow] = useState<number | null>(null);
  const shown = w.average.reduce((t, v, i) => t + v * w.weight[i], 0);
  const n = w.channels.length;
  const cells = side * side;
  const tail: Array<[string, number, boolean]> = [
    [`These ${n}, the largest`, shown, true],
    [`The other ${whole(of - n)}`, w.rest, false],
    ['Bias', w.bias, false],
    [end, w.score, true],
  ];
  return (
    <table className="m3-sum" onPointerLeave={() => setNow(null)}>
      <thead>
        <tr>
          <th scope="col">{unit}</th>
          <th scope="col">{value}</th>
          <th scope="col">Weight</th>
          <th scope="col">Adds</th>
        </tr>
      </thead>
      <tbody>
        {w.channels.map((c, i) => (
          <tr key={c} data-now={now === i || undefined} onPointerEnter={() => setNow(i)}>
            <td>
              {maps && (
                <span className="m3-mini">
                  <Pixels data={maps.subarray(i * cells, i * cells + cells)} rows={side} cols={side} />
                </span>
              )}
              {c}
            </td>
            <td>{num(w.average[i], 3)}</td>
            <td>× {num(w.weight[i], 3)}</td>
            <td>{num(w.average[i] * w.weight[i], 3)}</td>
          </tr>
        ))}
        {tail.map(([name, v, line]) => (
          <tr key={name} data-sum={line ? '' : undefined}>
            <td colSpan={3}>{name}</td>
            <td>{num(v, 3)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
/** Weights times inputs, added up, then softmax. */
export function ClassCard({ name, w, prob, expSum, of, maps, side, unit, value, foot, ...place }: Place & { name: string; w: Why; prob: number; expSum: number; of: number; maps?: Float32Array; side?: number; unit: string; value: string; foot: ReactNode }) {
  return (
    <Card {...place} w={500} title={`Why “${name}”?`} foot={foot}>
      <WhyTable w={w} of={of} maps={maps} side={side} unit={unit} value={value} end="Score" />
      <p className="m3-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000 = {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(prob)}</b>
      </p>
    </Card>
  );
}
