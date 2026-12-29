import { memo } from 'react';
import { At, Pixels, ribbon } from '../../net';
import { pct } from '../../ui';
import { Dots, type CellAt } from '../transformer/Dots';
import '../transformer/tf.css';
import './gp.css';

/** One attention drawn large: queries come in from the left, keys over the top, values under it, and the mix leaves on the right. */
export interface Geo {
  x: number;
  y: number;
  w: number;
  h: number;
  /** Places kept for rows and columns. */
  rows: number;
  cols: number;
  cell: number;
  mx: number;
  my: number;
  outX: number;
  /** Top of the strip with all heads. */
  strip: number;
}
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** `open` goes from 0, only the circles, to 1, with all names and the strip of heads. `drop` shares out room that is left over: 0 keeps the circles at the top. */
export function geo(x: number, y: number, w: number, h: number, rows: number, cols: number, open = 1, drop = 0): Geo {
  const [label, side, head, foot] = [lerp(18, 92, open), lerp(46, 88, open), lerp(30, 96, open), lerp(8, 74, open)];
  const cell = Math.min(23, (w - label - side) / cols, (h - head - foot - lerp(20, 40, open)) / rows);
  return { x, y, w, h, rows, cols, cell, mx: x + label, my: y + head + drop * (h - head - foot - lerp(20, 40, open) - rows * cell), outX: x + w - lerp(20, 36, open), strip: y + h - foot };
}
const rowY = (g: Geo, i: number) => g.my + (i + 0.5) * g.cell;
const colX = (g: Geo, i: number) => g.mx + (i + 0.5) * g.cell;
const busK = (g: Geo, i: number) => g.y + 8 + i * Math.min(2, 24 / g.cols);
const busV = (g: Geo, i: number) => g.my + g.rows * g.cell + 14 + i * Math.min(2, 26 / g.cols);
export type Place = (i: number) => [x: number, y: number];
export const range = (n: number) => Array.from({ length: n }, (_, i) => i);
export const mark = (busy: boolean, on: boolean) => (busy ? (on ? 'on' : 'off') : undefined);

export function PanelWires({ g, share, rows, cols, q, k, mixed, qIn, kIn, vIn, from, out, fan = 7.5, dim }: {
  g: Geo;
  /** rows × cols. */
  share: Float32Array;
  rows: number;
  cols: number;
  /** The lit row and column. */
  q?: number;
  k?: number;
  /** The row whose mix is drawn. */
  mixed: number;
  qIn: Place;
  /** Leave out where keys and values arrive by a way of their own. */
  kIn?: Place;
  vIn?: Place;
  /** Cross-attention: where each column's key and value start, in the lane above. */
  from?: Place;
  out: Place;
  /** Height of one query, key or value where it leaves the token. */
  fan?: number;
  dim?: boolean;
}) {
  const busy = q !== undefined || k !== undefined;
  const bottom = g.my + g.rows * g.cell;
  const right = g.mx + g.cols * g.cell;
  const drop = (i: number) => right + 5 + i * Math.min(1.6, (g.outX - right - 14) / g.cols);
  const fall = (x: number, y: number, x2: number) => `M${x} ${y}C${x + 46} ${y} ${x + 46} ${g.y - 26} ${(x + x2) / 2} ${g.y - 26}S${x2} ${g.y - 26} ${x2} ${g.y + 4}`;
  return (
    <g className="tf-g" data-dim={dim || undefined}>
      {from &&
        range(cols).map((i) => (
          <g key={`f${i}`}>
            <path className="tf-line" stroke="var(--tf-k)" data-state={mark(busy, i === k)} d={`${fall(from(i)[0], from(i)[1] - 2, colX(g, i))}V${g.my}`} />
            <path className="tf-line" stroke="var(--tf-v)" data-state={mark(busy, i === k)} d={`${fall(from(i)[0], from(i)[1] + 2, drop(i))}V${rowY(g, mixed)}`} />
            <path fill="none" stroke="var(--tf-v)" opacity={0.8} strokeWidth={Math.max(0.3, share[mixed * cols + i] * 9)} d={`M${drop(i)} ${g.my - 8}V${rowY(g, mixed) - 8}q0 8 8 8H${g.outX}`} />
          </g>
        ))}
      {range(cols).map((i) => (
        <g key={`c${i}`}>
          {kIn && <path className="tf-band tf-band--fan" data-state={mark(busy, i === k)} fill="url(#gp-k)" d={ribbon(kIn(i)[0], kIn(i)[1] - fan / 2, fan, g.x, busK(g, i) - 0.75, 1.5)} />}
          {vIn && <path className="tf-band tf-band--fan" data-state={mark(busy, i === k)} fill="url(#gp-v)" d={ribbon(vIn(i)[0], vIn(i)[1] - fan / 2, fan, g.x, busV(g, i) - 0.75, 1.5)} />}
          {kIn && <path className="tf-line" stroke="var(--tf-k)" data-state={mark(busy, i === k)} d={`M${g.x} ${busK(g, i)}H${colX(g, i) - 6}q6 0 6 6V${g.my}`} />}
        </g>
      ))}
      {range(rows).map((i) => (
        <g key={`r${i}`}>
          <path className="tf-band tf-band--fan" data-state={mark(busy, i === q)} fill="url(#gp-q)" d={ribbon(qIn(i)[0], qIn(i)[1] - fan / 2, fan, g.x, rowY(g, i) - 0.75, 1.5)} />
          <path className="tf-line" stroke="var(--tf-q)" data-state={mark(busy, i === q)} d={`M${g.x} ${rowY(g, i)}H${g.mx}`} />
        </g>
      ))}
      {vIn && (
        <path
          className="tf-mix"
          d={`M${g.x} ${busV(g, 0) - 1}H${right}C${right + 40} ${busV(g, 0)} ${g.outX - 30} ${g.my} ${g.outX} ${g.my}V${bottom}C${g.outX - 14} ${bottom} ${right + 44} ${busV(g, cols)} ${right} ${busV(g, cols)}H${g.x}Z`}
        />
      )}
      <path className="tf-mix" d={ribbon(right + 2, g.my, bottom - g.my, g.outX, g.my, bottom - g.my)} />
      {vIn &&
        range(cols).map((i) => (
          <path
            key={i}
            fill="none"
            stroke="var(--tf-v)"
            opacity={0.8}
            strokeWidth={Math.max(0.3, share[mixed * cols + i] * 9)}
            d={`M${g.x} ${busV(g, i)}H${right}C${right + 48} ${busV(g, i)} ${g.outX - 40} ${rowY(g, mixed)} ${g.outX} ${rowY(g, mixed)}`}
          />
        ))}
      <path className="tf-line" stroke="var(--tf-p)" data-state="on" d={`M${right} ${rowY(g, mixed)}H${g.outX}`} />
      {range(rows).map((i) => (
        <g key={`o${i}`}>
          <rect x={g.outX} y={rowY(g, i) - 1.5} width={12} height={3} fill="var(--tf-p-ink)" opacity={mark(busy, i === q) === 'off' ? 0.12 : 1} />
          <path className="tf-band" data-state={mark(busy, i === q)} fill="url(#gp-up)" d={ribbon(g.outX + 12, rowY(g, i) - 0.75, 1.5, out(i)[0], out(i)[1] - 6, 12)} />
        </g>
      ))}
    </g>
  );
}

/** One head as a tiny picture of its shares, filled in as far as the text goes. */
export const Mini = memo(function Mini({ share, rows, cols, upTo, w, h, x, y, label, active, onOpen }: { share: Float32Array; rows: number; cols: number; upTo: number; w: number; h: number; x: number; y: number; label: string; active?: boolean; onOpen: () => void }) {
  return (
    <button type="button" className="gp-mini" data-nav="" tabIndex={-1} data-active={active || undefined} aria-label={label} title={label} style={{ left: x, top: y, width: w, height: h }} onClick={onOpen}>
      <Pixels data={share} rows={rows} cols={cols} scale="share" limit={1} upTo={upTo * cols} />
    </button>
  );
});

export function PanelParts({ g, name, share, full, rowNames, colNames, head, masked, q, k, pair, dim, note, open = 1, cross, onOver, onPair, onHead, onOpen }: {
  g: Geo;
  name: string;
  share: Float32Array;
  /** All heads of this block, places kept included. */
  full: Float32Array[];
  rowNames: string[];
  colNames: string[];
  head: number;
  masked?: boolean;
  q?: number;
  k?: number;
  pair: CellAt;
  dim?: boolean;
  /** Under the strip of heads. */
  note?: string;
  /** See `geo`. While it is small, a press makes it large. */
  open?: number;
  /** Keys and values come from above. */
  cross?: boolean;
  onOver: (c: CellAt | null) => void;
  onPair: (c: CellAt) => void;
  onHead: (h: number) => void;
  onOpen: () => void;
}) {
  const [rows, cols] = [rowNames.length, colNames.length];
  const busy = q !== undefined || k !== undefined;
  let top = 0;
  if (q !== undefined) for (let i = 1; i < cols; i++) if (share[q * cols + i] > share[q * cols + top]) top = i;
  const one = k !== undefined;
  const at = k ?? top;
  const pitch = Math.min(34, (g.w - 24) / full.length);
  const size = pitch - 5;
  const x0 = g.x + (g.w - pitch * full.length) / 2;
  return (
    <>
      <At x={g.mx} y={g.my} dim={dim} className="gp-at">
        <Dots
          nav
          data={share}
          rows={rows}
          cols={cols}
          rowSlots={g.rows}
          colSlots={g.cols}
          rowPitch={g.cell}
          colPitch={g.cell}
          masked={masked}
          row={q}
          col={k}
          pair={pair}
          label={`${name}, head ${head + 1}. ${rowNames[pair.q]} takes ${pct(share[pair.q * cols + pair.k])} from ${colNames[pair.k]}. Arrow keys pick a circle, Enter ${open === 1 ? 'opens the sum' : 'makes it large'}.`}
          onOver={onOver}
          onPick={onPair}
          onEnter={onOpen}
        />
      </At>
      {open > 0.9 && rowNames.map((n, i) => (
        <At key={`r${i}`} x={g.mx - 78} y={rowY(g, i) - 7} w={75} h={14} className="tf-axis tf-axis--row" dim={dim || (busy && i !== q)}>
          <span>{n}</span>
        </At>
      ))}
      {open > 0.9 && colNames.map((n, i) => (
        <At key={`c${i}`} x={colX(g, i) - 7} y={g.my - 67} w={14} h={64} className="tf-axis tf-axis--col" dim={dim || (busy && k !== undefined && i !== k)}>
          <span>{n}</span>
        </At>
      ))}
      {open > 0.9 && (
        <>
      <At x={g.x + 4} y={g.my - 20} className="tf-name tf-name--q" dim={dim}>
        Query
      </At>
      <At x={g.x + 4} y={g.y + 36} className="tf-name tf-name--k" dim={dim}>
        Key
      </At>
      <At x={cross ? g.mx + g.cols * g.cell + 6 : g.x + 4} y={cross ? g.my - 38 : busV(g, 0) - 19} className="tf-name tf-name--v" dim={dim}>
        Value
      </At>
      <At x={g.outX - 10} y={g.my - 20} className="tf-name tf-name--out" dim={dim}>
        Out
      </At>
        </>
      )}
      {open > 0.9 && q !== undefined && (
        <At x={g.x + 8} y={g.strip - 25} w={g.w - 16} className="gp-say" dim={dim}>
          {masked && one && at > q ? (
            <>
              “{colNames[at]}” comes later: <b>hidden</b>
            </>
          ) : (
            <>
              “{rowNames[q]}” takes {!one && 'most, '}
              <b>{pct(share[q * cols + at])}</b>
              {!one && ','} from {at === q && rows === cols ? 'itself' : `“${colNames[at]}”`}
            </>
          )}
        </At>
      )}
      {open > 0.9 && (<At x={x0} y={g.strip} w={pitch * full.length} h={64} dim={dim} className="gp-strip">
        {full.map((s, h) => (
          <Mini key={h} share={s} rows={g.rows} cols={g.cols} upTo={rows} w={size} h={size} x={h * pitch + 2} y={0} label={`${name}, head ${h + 1}`} active={h === head} onOpen={() => onHead(h)} />
        ))}
        <span style={{ top: size + 5 }}>
          Head <b>{head + 1}</b> of {full.length}
          {note && `, ${note}`}
        </span>
      </At>)}
    </>
  );
}

export const Defs = () => (
  <defs>
    {(['q', 'k', 'v'] as const).map((c) => (
      <linearGradient key={c} id={`gp-${c}`}>
        <stop offset="0" stopColor={`var(--tf-${c})`} stopOpacity="0.55" />
        <stop offset="1" stopColor={`var(--tf-${c})`} stopOpacity="0.95" />
      </linearGradient>
    ))}
    {(
      [
        ['in', '--tf-flow', 0.35, '--tf-flow', 1],
        ['up', '--tf-p', 0.95, '--tf-p', 0.4],
        ['back', '--tf-p-soft', 1, '--tf-flow', 1],
      ] as const
    ).map(([id, a, ao, b, bo]) => (
      <linearGradient key={id} id={`gp-${id}`}>
        <stop offset="0" stopColor={`var(${a})`} stopOpacity={ao} />
        <stop offset="1" stopColor={`var(${b})`} stopOpacity={bo} />
      </linearGradient>
    ))}
  </defs>
);

export function Title({ x, y, w, name, dim, active, onClick }: { x: number; y: number; w: number; name: string; dim?: boolean; active?: boolean; onClick: () => void }) {
  return (
    <At x={x} y={y} w={w} className="tf-title" dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} data-active={active || undefined} onClick={onClick}>
        {name}
      </button>
    </At>
  );
}
