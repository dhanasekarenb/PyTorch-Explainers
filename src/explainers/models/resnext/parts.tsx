import { memo, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Card, Pixels, Wire, curve, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, reducedMotion, usePack, useTheme, type Scale } from '../../ui';
import { count, shrink, takeApart, takeWindow, type BaseModel, type BasePhoto, type Cost, type Line, type PhotoInfo, type Run, type Stem } from './shared';
import './parts.css';

/** Parts of the board and cards that ResNeXt, Wide ResNet and RegNet share. */

/* ---------------------------------------------------------------- photos */

export function PhotoCanvas({ pixels, size }: { pixels: Float32Array; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(224, 224);
    for (let i = 0; i < 224 * 224; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels]);
  return <canvas ref={ref} width={224} height={224} style={{ width: size }} aria-hidden="true" />;
}
function Thumb({ path }: { path: string }) {
  const { pack } = usePack<BasePhoto>(path);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}
export function PhotoPicker({ folder, photos, value, onChange }: { folder: string; photos: PhotoInfo[]; value: string; onChange: (id: string) => void }) {
  return (
    <div className="rx-photos">
      <Choice label="Photo" hideLabel value={value} onChange={onChange} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb path={`${folder}/${p.id}`} /> }))} />
    </div>
  );
}
/** The chosen photo. The old one stays on the board until the new one is here. */
export function usePhoto<P extends BasePhoto>(folder: string, id: string) {
  const { pack, gate } = usePack<P>(`${folder}/${id}`);
  const last = useRef<{ id: string; pack: Pack<P> } | null>(null);
  if (pack) last.current = { id, pack };
  return { photo: last.current?.pack ?? null, shown: last.current?.id ?? id, gate };
}
/** The photo and its credit, beside the first words of the article. */
export function Intro({ photo, credit, children }: { photo: Pack<BasePhoto> | null; credit: string; children: ReactNode }) {
  return (
    <div className="rx-intro">
      {photo && (
        <div className="rx-photo-big">
          <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
          <p className="xp-source">Photo: {credit}</p>
        </div>
      )}
      {children}
    </div>
  );
}

/* ---------------------------------------------------------------- board */

/** Every part on the left feeds every part on the right. `row` lights the lines into one of them. */
export const Fan = memo(function Fan({ x1, x2, from, to, row, off, color }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean; color?: string }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} color={row === j ? color : undefined} />))}
    </>
  );
});
/** One map of a thin block. Opens the block. */
export const Thin = memo(function Thin({ x, y, size, map, side, limit, label, dim, onOpen }: { x: number; y: number; size: number; map: Float32Array; side: number; limit: number; label: string; dim: boolean; onOpen: () => void }) {
  const n = Math.min(side, 28);
  const small = useMemo(() => shrink(map, side, n), [map, side, n]);
  return (
    <At x={x} y={y} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="nx-neuron" style={{ width: size, height: size }} title={label} aria-label={label} onClick={onOpen}>
        <Pixels data={small} rows={n} cols={n} limit={limit} />
      </button>
    </At>
  );
});
export function ColorScale({ x, y, w, limit }: { x: number; y: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={y} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="rx-scale">
        <span>{num(-limit, 1)}</span>
        <span>{num(limit, 1)}</span>
      </div>
    </At>
  );
}
/** The ten best answers, with the shares of the run that is on. */
export function Answers({ names, classes, probs, run, x, y, w, last, dim, active, onOpen, onOver }: { names: Record<string, string>; classes: number[]; probs: ArrayLike<number>; run: Run | null; x: number; y: (j: number) => number; w: number; last: number; dim: boolean; active: number | null; onOpen: (j: number) => void; onOver: (j: number | null) => void }) {
  return (
    <>
      {classes.map((c, j) => (
        <At key={c} x={x} y={y(j)} w={w} dim={dim}>
          <button type="button" data-nav="" tabIndex={-1} className="rx-out" data-on={active === j || undefined} onClick={() => onOpen(j)} onPointerEnter={() => onOver(j)} onPointerLeave={() => onOver(null)} aria-label={`${names[c]}, ${pct(probs[j])}`}>
            <span>
              {names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: w - 6, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== classes[0] && (
        <At x={x} y={last} w={w} className="rx-now">
          Now it says {names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}
    </>
  );
}
/** On a screen that shows only part of the board, bring the open block into view. Cards do this for themselves. */
export function useFollow(open: number, x: number, width: number, active: boolean) {
  const mark = useRef<HTMLSpanElement>(null);
  const shown = useRef(open);
  useEffect(() => {
    const stage = mark.current?.closest('.nx-stage');
    const same = shown.current === open;
    shown.current = open;
    if (same || !active || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: ((x - 60) * stage.scrollWidth) / width, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  return <span ref={mark} hidden />;
}
/** Opening a block with the keyboard keeps the focus in its column. */
export function useKeepFocus(open: number) {
  const row = useRef<number | null>(null);
  useEffect(() => {
    if (row.current !== null) document.querySelector<HTMLElement>(`[data-row="${row.current}"] button`)?.focus({ preventScroll: true });
    row.current = null;
  }, [open]);
  return row;
}

/* ---------------------------------------------------------------- small parts of cards */

/** A map inside a card. Point at it to choose a cell. */
export function Pic({ data, side, size, limit, at, win = 1, onCell, label, scale }: { data: Float32Array; side: number; size: number; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string; scale?: Scale }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron rx-pic" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} scale={scale} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
export function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="rx-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
export const sized = (side: number) => `(${side}, ${side})`;
export const plus = (v: number, d = 2) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
const big = (v: number) => (v >= 1000 ? count(Math.round(v)) : num(v));
export function usePaint() {
  const { dark } = useTheme();
  return (v: number, scale: Scale): CSSProperties => {
    const c = colorOf(v, scale, dark);
    return { background: css(c), color: inkOn(c) };
  };
}
const strongest = (map: Float32Array) => map.reduce((m, v, k, a) => (v > a[m] ? k : m), 0);
/** Walks over a map in at most 14 × 14 stops. It starts at the strongest cell, and stays there with reduced motion. */
export function useWalk(map: Float32Array, side: number, ms: number) {
  const n = Math.min(14, side);
  const step = side / n;
  const start = useMemo(() => {
    const k = strongest(map);
    return Math.floor(Math.floor(k / side) / step) * n + Math.floor((k % side) / step);
  }, [map, side, step, n]);
  const all = n * n;
  const sweep = useSweep(all, ms, map);
  const i = (start + sweep.at + 1) % all;
  // The very strongest cell may lie between two stops.
  const exact = strongest(map);
  const at = i === start ? { row: Math.floor(exact / side), col: exact % side } : { row: Math.floor(i / n) * step, col: (i % n) * step };
  const choose = (from: number) => (c: Cell) => {
    const f = (v: number) => Math.min(n - 1, Math.floor((v / from) * n));
    sweep.set((f(c.row) * n + f(c.col) - start - 1 + 2 * all) % all);
  };
  return { ...sweep, cell: at, k: at.row * side + at.col, choose };
}
/** Batch norm and ReLU, written out: the same lines after every convolution. */
export function After({ sum, slope, shift, curved }: { sum: number; slope: number; shift: number; curved: boolean }) {
  const z = sum * slope + shift;
  return (
    <p className="rx-eq">
      <span>batch norm rescales it</span>
      <br />
      {num(sum, 3)} × {num(slope, 3)} {plus(shift, 3)} = {curved ? num(z, 3) : <b>{num(z, 3)}</b>}
      {curved && (
        <>
          <br />
          <span>ReLU turns negative values into 0</span>
          <br />
          max(0, {num(z, 3)}) = <b>{num(Math.max(0, z), 3)}</b>
        </>
      )}
    </p>
  );
}
/** Values under a filter, each with its weight below it. */
export function Cells({ values, weights, vTop, wTop, size, label }: { values: ArrayLike<number>; weights: ArrayLike<number>; vTop: number; wTop: number; size: number; label: string }) {
  const paint = usePaint();
  const k = Math.sqrt(values.length);
  return (
    <div className="rx-cells" style={{ gridTemplateColumns: `repeat(${k}, ${size}px)` }} role="img" aria-label={label}>
      {Array.from(values, (v, i) => (
        <span key={i}>
          <i style={paint(v / vTop, 'signed')}>{num(v)}</i>
          <i style={paint(weights[i] / wTop, 'weight')}>×{num(weights[i])}</i>
        </span>
      ))}
    </div>
  );
}

/* ---------------------------------------------------------------- the first layers */

const COLORS = ['Red', 'Green', 'Blue'];
export function StemCard({ x, y, stem, filter, name = filter, foot, onClose }: { x: number; y: number; stem: Stem; filter: number; /** Its number in the real layer, when only some filters were saved. */ name?: number; foot?: string; onClose: () => void }) {
  const { k, line } = stem;
  const out = stem.maps[filter];
  const [color, setColor] = useState(0);
  const walk = useWalk(out, 112, 420);
  const w = line.weight(filter);
  const wTop = maxAbs(w);
  const pad = (k - 1) / 2;
  const cells = stem.planes.map((p) => Array.from({ length: k * k }, (_, i) => {
    const [r, c] = [walk.cell.row * 2 - pad + Math.floor(i / k), walk.cell.col * 2 - pad + (i % k)];
    return r < 0 || c < 0 || r > 223 || c > 223 ? 0 : p[r * 224 + c];
  }));
  const subs = cells.map((c, j) => c.reduce((t, v, i) => t + v * w[j * k * k + i], 0));
  const sum = subs[0] + subs[1] + subs[2];
  return (
    <Card x={x} y={y} w={720} title={`First layer, filter ${name}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot={`In each cell the top number is the pixel and the bottom number is the weight. The filter moves 2 pixels at a time, so the map is half as wide. Outside the photo counts as 0. ${foot ?? ''}`}>
      <div className="rx-row">
        <div className="rx-stem-planes">
          {stem.planes.map((p, c) => (
            <button key={c} type="button" aria-pressed={c === color} onClick={() => setColor(c)}>
              <Pic data={p} side={224} size={74} at={{ row: walk.cell.row * 2 - pad, col: walk.cell.col * 2 - pad }} win={k} label={`${COLORS[c]} part of the photo`} />
              <span>
                {COLORS[c]}
                <br />
                {num(subs[c], 3)}
              </span>
            </button>
          ))}
        </div>
        <div>
          <Cells values={cells[color]} weights={w.subarray(color * k * k, (color + 1) * k * k)} vTop={2.7} wTop={wTop} size={k > 3 ? 41 : 60} label={`${k * k} pixels, each times its weight`} />
          <p className="rx-eq">
            {COLORS[color].toLowerCase()}: {k * k} products add up to {num(subs[color], 3)}
          </p>
        </div>
        <div className="rx-side">
          <Shown name="New map" note={sized(112)}>
            <Pic data={out} side={112} size={130} at={walk.cell} onCell={walk.choose(112)} label="The map this filter makes" />
          </Shown>
        </div>
      </div>
      <p className="rx-eq">
        red {num(subs[0], 3)} {plus(subs[1], 3)} green {plus(subs[2], 3)} blue = {num(sum, 3)}
      </p>
      <After sum={sum} slope={line.slope[filter]} shift={line.shift[filter]} curved />
    </Card>
  );
}
export function PoolCard({ x, y, map, out, filter, onClose }: { x: number; y: number; map: Float32Array; out: Float32Array; filter: number; onClose: () => void }) {
  const paint = usePaint();
  const walk = useWalk(out, 56, 320);
  const top = maxAbs(map);
  const cells = Array.from({ length: 9 }, (_, i) => {
    const [r, c] = [walk.cell.row * 2 - 1 + Math.floor(i / 3), walk.cell.col * 2 - 1 + (i % 3)];
    return r < 0 || c < 0 || r > 111 || c > 111 ? null : map[r * 112 + c];
  });
  const best = out[walk.k];
  return (
    <Card x={x} y={y} w={580} title={`Max pooling, map ${filter}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot="Of every 3×3 window only the largest value is kept. The window moves 2 cells at a time, so the map gets half as wide.">
      <div className="rx-row">
        <Shown name="Before" note={sized(112)}>
          <Pic data={map} side={112} size={180} at={{ row: walk.cell.row * 2 - 1, col: walk.cell.col * 2 - 1 }} win={3} onCell={walk.choose(112)} label="Before pooling" />
        </Shown>
        <div>
          <div className="rx-three">
            {cells.map((v, i) => (
              <span key={i} data-max={(v !== null && v === best && best > 0) || undefined} style={v === null ? undefined : paint(v / top, 'signed')}>
                {v === null ? '' : num(v)}
              </span>
            ))}
          </div>
          <p className="rx-eq">
            largest = <b>{num(best)}</b>
          </p>
        </div>
        <Shown name="After" note={sized(56)}>
          <Pic data={out} side={56} size={180} limit={top} at={walk.cell} onCell={walk.choose(56)} label="After pooling" />
        </Shown>
      </div>
    </Card>
  );
}

/* ---------------------------------------------------------------- inside a block */

/** 1×1 convolution: at one spot, every map times its weight. `after` is the map after batch norm. */
export function OneCard({ x, y, title, sources, side, channels, total, line, row, after, curved, foot, onClose }: { x: number; y: number; title: string; sources: Float32Array[]; side: number; channels: number[]; total: number; line: Line; row: number; after: Float32Array; curved: boolean; foot: ReactNode; onClose: () => void }) {
  const paint = usePaint();
  const out = useMemo(() => (curved ? after.map((v) => Math.max(0, v)) : after), [after, curved]);
  const [picked, setPicked] = useState<{ out: Float32Array; k: number } | null>(null);
  const k = picked?.out === out ? picked.k : strongest(out);
  const { parts, sum, others } = takeApart(sources, line, row, after[k], k);
  const n = parts.length;
  const sweep = useSweep(n + 4, 520, title);
  const vTop = maxAbs(parts.map((p) => p.value));
  const wTop = maxAbs(parts.map((p) => p.weight));
  const aTop = maxAbs([...parts.map((p) => p.adds), others]);
  const bar = (v: number) => <span className="rx-bar" style={{ ...paint(v < 0 ? -0.85 : 0.85, 'signed'), width: `${(Math.abs(v) / aTop) * 44}%`, left: v < 0 ? undefined : '50%', right: v < 0 ? '50%' : undefined }} />;
  const seen = (i: number): CSSProperties => ({ opacity: sweep.at >= i ? 1 : 0.28 });
  return (
    <Card x={x} y={y} w={690} title={title} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={foot}>
      <div className="rx-one">
        <table className="rx-sums">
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
                  <span className="rx-mini">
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
                <td className="rx-bar-cell">{bar(p.adds)}</td>
              </tr>
            ))}
            <tr style={seen(n)} data-sum="" data-now={sweep.at === n || undefined}>
              <td colSpan={3}>The other {count(total - n)} maps together</td>
              <td>{num(others, 3)}</td>
              <td className="rx-bar-cell">{bar(others)}</td>
            </tr>
            <tr style={seen(n + 1)} data-sum="">
              <td colSpan={3}>Sum</td>
              <td>{num(sum, 3)}</td>
              <td />
            </tr>
          </tbody>
        </table>
        <div className="rx-side">
          <Shown name="New map" note={`${sized(side)}, point to choose a spot`}>
            <Pic data={out} side={side} size={150} at={{ row: Math.floor(k / side), col: k % side }} onCell={(c) => setPicked({ out, k: c.row * side + c.col })} label="The new map" />
          </Shown>
          <div style={seen(n + 2)}>
            <After sum={sum} slope={line.slope[row]} shift={line.shift[row]} curved={curved} />
          </div>
        </div>
      </div>
    </Card>
  );
}

/** A 3×3 filter over several maps: every product of the shown maps, what the other maps add, and the full sum. */
export function FilterCard({ x, y, title, sources, channels, from, side, stride, line, row, raw, rest, foot, children, onClose }: { x: number; y: number; title: string; sources: Float32Array[]; channels: number[]; from: number; side: number; stride: number; line: Line; row: number; raw: Float32Array; /** Name of the maps that are not shown, or null when there are none. */ rest: string | null; foot: ReactNode; children?: ReactNode; onClose: () => void }) {
  const out = useMemo(() => raw.map((v) => Math.max(0, v)), [raw]);
  const walk = useWalk(out, side, 420);
  const { parts, sum, others } = takeWindow(sources, from, stride, line, row, raw[walk.k], walk.cell.row, walk.cell.col);
  const vTop = maxAbs(parts.flatMap((p) => p.cells));
  const wTop = maxAbs(line.weight(row));
  const small = sources.length > 4;
  return (
    <Card x={x} y={y} w={FILTER_CARD} title={title} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot={foot}>
      <div className="rx-filter">
        <div className="rx-members">
          {parts.map((p, j) => (
            <div key={j}>
              <Shown name={`map ${channels[j]}`}>
                <Pic data={sources[j]} side={from} size={small ? 62 : 88} at={{ row: walk.cell.row * stride - 1, col: walk.cell.col * stride - 1 }} win={3} onCell={walk.choose(from)} label={`Map ${channels[j]}`} />
              </Shown>
              <Cells values={p.cells} weights={p.weights} vTop={vTop} wTop={wTop} size={41} label="Nine values, each times its weight" />
              <code>= {num(p.adds, 3)}</code>
            </div>
          ))}
        </div>
        <div className="rx-side">
          <Shown name="New map" note={sized(side)}>
            <Pic data={out} side={side} size={112} at={walk.cell} onCell={walk.choose(side)} label="The map this filter makes" />
          </Shown>
          <p className="rx-eq">
            <span>
              {parts.length} maps shown{rest ? `, then ${rest}` : ''}
            </span>
            <br />
            {num(sum - others, 3)}
            {rest && ` ${plus(others, 3)}`}
            {rest && ` = ${num(sum, 3)}`}
          </p>
          <After sum={sum} slope={line.slope[row]} shift={line.shift[row]} curved />
        </div>
      </div>
      {children}
    </Card>
  );
}
export const FILTER_CARD = 780;

export function SumCard({ x, y, title, parts, side, resized, extra, onClose }: { x: number; y: number; title: string; parts: [skip: Float32Array, change: Float32Array, result: Float32Array]; side: number; /** Said when the shortcut has a layer of its own. */ resized: string | null; extra?: string; onClose: () => void }) {
  const walk = useWalk(parts[2], side, 320);
  const limit = Math.max(...parts.map(maxAbs));
  const [a, c, o] = parts.map((m) => m[walk.k]);
  const pic = (i: number, name: string, note: string) => (
    <Shown name={name} note={note}>
      <Pic data={parts[i]} side={side} size={164} limit={limit} at={walk.cell} onCell={walk.choose(side)} label={name} />
    </Shown>
  );
  return (
    <Card x={x} y={y} w={620} title={title} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot={`${resized ?? 'What came in is added to what the block made, so the block only has to learn a change.'} ${extra ?? ''}`}>
      <div className="rx-row">
        {pic(0, 'Shortcut', resized ? 'the input, resized' : 'the input, untouched')}
        <span className="rx-op">+</span>
        {pic(1, 'Change', 'what the block made')}
        <span className="rx-op">=</span>
        {pic(2, 'Result', 'sum, then ReLU')}
      </div>
      <p className="rx-eq">
        {num(a, 3)} {plus(c, 3)} = {num(a + c, 3)}, max(0, {num(a + c, 3)}) = <b>{num(o, 3)}</b>
      </p>
    </Card>
  );
}

/** Two blocks as bars of weights, drawn to one scale. */
export function CostBars({ rows, width, height }: { rows: Array<{ name: string; cost: Cost }>; width: number; height: number }) {
  const { dark } = useTheme();
  const totals = rows.map((r) => r.cost.weights.reduce((a, b) => a + b, 0));
  const top = Math.max(...totals);
  const paint = [css(colorOf(0.4, 'weight', dark)), css(colorOf(0.95, 'weight', dark)), css(colorOf(0.4, 'weight', dark))];
  return (
    <span className="rx-cost">
      {rows.map((r, i) => (
        <span key={r.name}>
          <b>{r.name}</b>
          <span style={{ width, height }}>
            {r.cost.weights.map((w, j) => (
              <i key={j} style={{ width: (w / top) * width, background: paint[j] }} />
            ))}
          </span>
          <em>{count(totals[i])} weights</em>
        </span>
      ))}
    </span>
  );
}

/* ---------------------------------------------------------------- the end */

export function AverageCard({ x, y, map, channel, total, onClose }: { x: number; y: number; map: Float32Array; channel: number; total: number; onClose: () => void }) {
  const paint = usePaint();
  const top = maxAbs(map);
  const sweep = useSweep(49, 160, map);
  const soFar = map.subarray(0, sweep.at + 1).reduce((t, v) => t + v, 0);
  const all = map.reduce((t, v) => t + v, 0);
  return (
    <Card x={x} y={y} w={430} title={`Average of map ${channel}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Each of the last ${count(total)} maps becomes one number: how strongly its pattern was found, wherever it was in the photo.`}>
      <div className="rx-seven" role="img" aria-label="The 49 values of the map">
        {Array.from(map, (v, i) => (
          <span key={i} style={{ ...paint(v / top, 'signed'), opacity: i <= sweep.at ? 1 : 0.3 }} onPointerEnter={() => sweep.set(i)}>
            {num(v)}
          </span>
        ))}
      </div>
      <p className="rx-eq">
        {sweep.at + 1} of 49 added up: {num(soFar, 3)}
        <br />
        all 49, divided by 49 = <b>{num(all / 49, 3)}</b>
      </p>
    </Card>
  );
}
/** Average of each map, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, index, total, changed, onClose }: { x: number; y: number; model: Pack<BaseModel>; photo: Pack<BasePhoto>; index: number; total: number; changed: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const [now, setNow] = useState<number | null>(null);
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const shown = w.average.reduce((t, v, i) => t + v * w.weight[i], 0);
  return (
    <Card x={x} y={y} w={500} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Every class has its own weight for each of the ${count(total)} averages. These are the ten maps that add most to this class, so they differ from the ones on the board.${changed ? ' This is the sum of the full network. The bars on the right are for the changed one.' : ''}`}>
      <table className="rx-sums" onPointerLeave={() => setNow(null)}>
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
                <span className="rx-mini">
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
              [`The other ${count(total - 10)} maps`, w.rest, false],
              ['Bias', w.bias, false],
              ['Score', w.score, true],
            ] as const
          ).map(([name, v, sum]) => (
            <tr key={name} data-sum={sum ? '' : undefined}>
              <td colSpan={3}>{name}</td>
              <td>{num(v, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="rx-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000 = {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}

/** Says what a changed network answers, next to the full one. */
export function Verdict({ names, photo, run, what }: { names: Record<string, string>; photo: Pack<BasePhoto>; run: Run | null; what: ReactNode }) {
  const { classes, probs } = photo.meta;
  const best = names[classes[0]];
  return (
    <p className="rx-verdict" role="status">
      {!run ? (
        <>
          The full network says <b>{best}</b>, {pct(probs[0])}. {what}
        </>
      ) : run.best[0] === classes[0] ? (
        <>
          {what} It still says <b>{best}</b>: {pct(probs[0])} became {pct(run.probs[0])}.
        </>
      ) : (
        <>
          {what} Now it says <b>{names[run.best[0]]}</b>, {pct(run.best[1])}. {best} went from {pct(probs[0])} to {pct(run.probs[0])}.
        </>
      )}
    </p>
  );
}
