import { useState, type ReactNode } from 'react';
import { Card, useSweep } from '../../net';
import { Grid, Key, maxAbs, num, pct, type Scale } from '../../ui';
import { Dots, type CellAt } from '../transformer/Dots';
import { chances, plain, type Head, type Scores } from './text';

/** For a sum: “+ 0.64” or “− 0.06”. */
export const plus = (v: number, digits = 2) => (v < 0 ? `− ${num(-v, digits)}` : `+ ${num(v, digits)}`);
export const small = (v: number) => (v !== 0 && Math.abs(v) < 0.001 ? v.toExponential(1).replace('-', '−').replace('e−', '·10^−') : v.toFixed(3));
/** A chance that is never rounded to nothing. */
export const share = (v: number) => (v > 0 && v < 0.001 ? `${(v * 100).toFixed(4)}%` : pct(v));

export function Strip({ name, data, limit, cols = 16, pick, onPick, scale }: { name: string; data: Float32Array; limit?: number; cols?: number; pick?: number; onPick?: (i: number) => void; scale?: Scale }) {
  return (
    <div className="tf-strip">
      <span>{name}</span>
      <Grid
        data={data}
        rows={data.length / cols}
        cols={cols}
        limit={limit}
        scale={scale}
        label={`${name}, ${data.length} numbers`}
        selected={pick === undefined ? null : { row: Math.floor(pick / cols), col: pick % cols }}
        onSelect={onPick && ((c) => onPick(c.row * cols + c.col))}
      />
    </div>
  );
}

export function TokenPick({ names, token, onToken, label = 'Token' }: { names: string[]; token: number; onToken: (t: number) => void; label?: string }) {
  return (
    <label className="tf-pick">
      {label}
      <select value={token} onChange={(ev) => onToken(Number(ev.target.value))}>
        {names.map((n, t) => (
          <option key={t} value={t}>
            {t + 1}: {n}
          </option>
        ))}
      </select>
    </label>
  );
}

export interface MapSpec {
  name: string;
  sub: string;
  data: Float32Array;
  limit: number;
  scale: Scale;
  masked?: boolean;
  value: string;
}
/** Matrices side by side that fill in row by row, one after the other. */
export function Maps({ maps, rowNames, colNames, pair, onPair, sweep, room, tall = 215 }: { maps: MapSpec[]; rowNames: string[]; colNames: string[]; pair: CellAt; onPair: (p: CellAt) => void; sweep: ReturnType<typeof useSweep>; /** Width of one matrix with its names. */ room: number; /** Height kept for the rows. */ tall?: number }) {
  const [rows, cols] = [rowNames.length, colNames.length];
  const cell = Math.min(18, (room - 66) / cols, tall / rows);
  return (
    <div className="gp-maps">
      {maps.map((m, mi) => (
        <figure key={m.name} style={{ width: room }}>
          <figcaption>
            <b>{m.name}</b>
            <span>{m.sub}</span>
          </figcaption>
          <div className="tf-map" style={{ paddingLeft: 66, paddingTop: 58 }}>
            {rowNames.map((n, t) => (
              <span key={t} className="tf-map-row" data-on={t === pair.q || undefined} style={{ top: 58 + (t + 0.5) * cell - 7, width: 63 }}>
                {n}
              </span>
            ))}
            {colNames.map((n, t) => (
              <span key={t} className="tf-map-col" data-on={t === pair.k || undefined} style={{ left: 66 + (t + 0.5) * cell - 7, height: 56 }}>
                {n}
              </span>
            ))}
            <Dots
              data={m.data}
              rows={rows}
              cols={cols}
              rowPitch={cell}
              colPitch={cell}
              scale={m.scale}
              limit={m.limit}
              masked={m.masked}
              shown={sweep.playing ? Math.min(rows, Math.max(0, sweep.at + 1 - mi * rows)) : rows}
              row={pair.q}
              col={pair.k}
              pair={pair}
              label={`${m.name}. Row ${rowNames[pair.q]}, column ${colNames[pair.k]}: ${m.value}. Arrow keys pick a circle.`}
              onPick={(p) => {
                if (sweep.playing) sweep.toggle();
                onPair(p);
              }}
            />
          </div>
          <span className="gp-value" style={{ paddingLeft: 66, textAlign: 'left' }}>
            {m.value}
          </span>
        </figure>
      ))}
    </div>
  );
}

/** Dot product → scale → (what the model adds) → mask → softmax, and the full sum for one pair. */
export function AttentionCard({ x, y, title, head, masked, rowNames, colNames, pair, onPair, onClose, bias, foot, children, sweepKey, long }: {
  x: number;
  y: number;
  title: string;
  head: Head;
  masked?: boolean;
  rowNames: string[];
  colNames: string[];
  pair: CellAt;
  onPair: (p: CellAt) => void;
  onClose: () => void;
  /** Name of a value added to every score, such as T5's distance value. */
  bias?: string;
  foot: ReactNode;
  children?: ReactNode;
  sweepKey: string;
  /** For texts of more than about 20 pieces: two larger matrices, the mask drawn on the first. */
  long?: boolean;
}) {
  const { rows, cols, dim } = head;
  const { q, k } = pair;
  const i = q * cols + k;
  const hidden = !!masked && k > q;
  const root = head.root;
  const scaled = head.bias ? head.scores.map((v, j) => v - head.bias![j]) : head.scores;
  const dot = scaled.map((v) => v * root);
  const limit = maxAbs(dot) / root;
  const maps: MapSpec[] = [{ name: root === 1 ? 'Dot product' : `Dot product ÷ √${dim}`, sub: 'how well they match', data: scaled, limit, scale: 'signed', masked: long && masked, value: num(scaled[i]) }];
  if (head.bias) maps.push({ name: `+ ${bias}`, sub: 'depends on the distance only', data: head.scores, limit: maxAbs(head.scores), scale: 'signed', value: num(head.scores[i]) });
  if (masked && !long) maps.push({ name: 'Mask', sub: 'later pieces are hidden', data: head.scores, limit: maxAbs(head.scores), scale: 'signed', masked, value: hidden ? '−∞' : num(head.scores[i]) });
  maps.push({ name: 'Softmax', sub: 'a row adds up to 100%', data: head.share, limit: 1, scale: 'share', masked, value: hidden ? '0%' : pct(head.share[i]) });
  const sweep = useSweep(rows * maps.length + 16, 90, sweepKey);
  const seen = masked ? q + 1 : cols;
  // Counted from the best score of the row, so the numbers stay readable. The shares are the same.
  const row = head.scores.subarray(q * cols, q * cols + seen);
  const best = Math.max(...row);
  let total = 0;
  for (const v of row) total += Math.exp(v - best);
  const e = Math.exp(head.scores[i] - best);
  const room = long ? 376 : maps.length > 3 ? 226 : maps.length > 2 ? 262 : 300;
  return (
    <Card x={x} y={y} w={maps.length * (room + 14) + 296} title={title} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <div className="tf-att">
        <Maps maps={maps} rowNames={rowNames} colNames={colNames} pair={pair} onPair={onPair} sweep={sweep} room={room} tall={long ? 308 : undefined} />
        <div className="tf-pair" style={{ flex: '0 0 264px' }}>
          <p>
            <b>“{rowNames[q]}”</b> looks at <b>{q === k && rows === cols ? 'itself' : `“${colNames[k]}”`}</b>
          </p>
          <Strip name="Query" data={head.q.slice(q * dim, q * dim + dim)} />
          <Strip name="Key" data={head.k.slice(k * dim, k * dim + dim)} />
          {children}
          <p className="tf-calc">
            {dim} pairs multiplied, added = {num(dot[i])}
            {root !== 1 && (
              <>
                <br />÷ {num(root)} = {num(scaled[i])}
              </>
            )}
            {head.bias && (
              <>
                <br />+ {bias} {num(head.bias[i])} = {num(head.scores[i])}
              </>
            )}
            <br />
            {hidden ? (
              <>
                hidden: set to −∞
                <br />
                share = <mark>0%</mark>
              </>
            ) : (
              <>
                minus the row’s best ({num(best)}) = {num(head.scores[i] - best)}
                <br />e to that power = {small(e)}
                <br />÷ {total.toFixed(3)} (row) = <mark>{pct(head.share[i])}</mark>
              </>
            )}
          </p>
        </div>
      </div>
      <p className="nx-card-foot">{foot}</p>
    </Card>
  );
}

/** Last row × learned list = score → temperature → top-k → softmax. */
export function NextCard({ x, y, w = 640, title = 'From the last row to the next piece', scores, temperature, k, row, list, bias = 0, foot, vocab, onClose, rowName }: {
  x: number;
  y: number;
  w?: number;
  title?: string;
  scores: Scores;
  temperature: number;
  k: number;
  /** The row that is read, after the last norm. */
  row: Float32Array;
  /** The learned list of candidate `i`. */
  list: (i: number) => Float32Array;
  bias?: number | ((i: number) => number);
  foot: ReactNode;
  vocab: number;
  rowName: string;
  onClose: () => void;
}) {
  const [i, setI] = useState(0);
  const { p, total } = chances(scores, temperature, k);
  const weights = list(i);
  const gap = (scores.top[i] - scores.top[0]) / temperature;
  const cut = i >= k;
  const whole = (n: number) => n.toLocaleString('en');
  const cols = row.length % 96 === 0 ? 96 : 64;
  const b = typeof bias === 'number' ? bias : bias(i);
  return (
    <Card x={x} y={y} w={w} title={title} onClose={onClose}>
      <div className="xp-choice" role="radiogroup" aria-label="Piece">
        {scores.names.slice(0, 6).map((n, j) => (
          <button key={j} type="button" role="radio" aria-checked={j === i} tabIndex={0} onClick={() => setI(j)}>
            {plain(n)}
          </button>
        ))}
      </div>
      <div className="tf-strips">
        <Strip name={rowName} data={row} cols={cols} limit={limitOf(row)} />
        <Strip name={`× list of “${plain(scores.names[i])}”`} data={weights} cols={cols} scale="weight" limit={limitOf(weights)} />
        <Strip name="= multiplied" data={row.map((v, j) => v * weights[j])} cols={cols} limit={limitOf(row.map((v, j) => v * weights[j]))} />
      </div>
      <p className="tf-calc">
        all {row.length} added{b !== 0 && `, plus ${num(b)}`} = score {num(scores.top[i])}
        <br />
        minus the best score ({num(scores.top[0])}){temperature !== 1 && `, ÷ temperature ${temperature.toFixed(1)}`} = {num(gap)}
        <br />
        {cut ? (
          <>
            not among the best {k}: left out, chance = <mark>0%</mark>
          </>
        ) : (
          <>
            e to that power = {small(Math.exp(gap))}, ÷ {total.toFixed(3)} (all {whole(Math.min(k, vocab))}) = <mark>{share(p[i])}</mark>
          </>
        )}
      </p>
      <p className="nx-card-foot">{foot}</p>
    </Card>
  );
}
/** Full colour for the 98th percentile: a few places are far larger than the rest. */
export function limitOf(a: Float32Array): number {
  const s = Array.from(a, Math.abs).sort((m, n) => m - n);
  return s[Math.floor(s.length * 0.98)] || 1;
}

/** A small grid of blocks × heads: how much the answer changes with that head off. */
export function OffGrid({ data, rows, cols, limit, at, onAt, width = 300, label }: { data: Float32Array; rows: number; cols: number; limit: number; at: { row: number; col: number }; onAt: (c: { row: number; col: number }) => void; width?: number; label: string }) {
  return (
    <div style={{ width }}>
      <div className="gp-off-grid">
        <span />
        <small>head 1 to {cols}</small>
        <div className="gp-off-side">
          {Array.from({ length: rows }, (_, r) => (
            <span key={r}>{r + 1}</span>
          ))}
        </div>
        <Grid data={data} rows={rows} cols={cols} limit={limit} label={label} selected={at} onSelect={onAt} />
      </div>
      <p className="gp-small">
        Rows are blocks. <Key low="less" high="more" />
      </p>
    </div>
  );
}

/** Chances after a change, with a mark where they were before. */
export function BeforeAfter({ items, label }: { items: Array<{ name: string; before: number; after: number }>; label: string }) {
  return (
    <ul className="gp-two" aria-label={label}>
      {items.map((it, i) => (
        <li key={i}>
          <b>{it.name}</b>
          <span aria-hidden="true">
            <i style={{ transform: `scaleX(${Math.max(0.003, it.after)})` }} />
            <u style={{ left: `${it.before * 100}%` }} />
          </span>
          <small>
            {(it.before * 100).toFixed(1)} → {(it.after * 100).toFixed(1)}%
          </small>
        </li>
      ))}
    </ul>
  );
}
