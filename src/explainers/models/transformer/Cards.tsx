import { useEffect, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { softmax } from '../../engine/math';
import { Card, useSweep } from '../../net';
import { Grid, Key, maxAbs, num, pct, type Scale } from '../../ui';
import { Dots, type CellAt } from './Dots';
import { lastRow, wave, type Attention, type Decoded, type Embedded, type Mlp } from './engine';
import { KIND, type Kind } from './Net';
import type { Meta } from './engine';

const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
const q = (s: string) => `“${s}”`;

function Strip({ name, data, limit, cols = 16, pick, onPick, scale }: { name: string; data: Float32Array; limit?: number; cols?: number; pick?: number; onPick?: (i: number) => void; scale?: Scale }) {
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

export function TokenPick({ names, token, onToken }: { names: string[]; token: number; onToken: (t: number) => void }) {
  return (
    <label className="tf-pick">
      Token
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

/** Learned list + position wave = token. */
export function EmbeddingCard({ x, y, D, embed, names, token, written, onToken, onClose }: { x: number; y: number; D: number; embed: Embedded; names: string[]; token: number; written: boolean; onToken: (t: number) => void; onClose: () => void }) {
  const [d, setD] = useState(4);
  const of = (a: Float32Array) => a.slice(token * D, (token + 1) * D);
  const own = of(embed.own);
  const sum = of(embed.sum);
  const pos = Float32Array.from({ length: D }, (_, i) => wave(token, i, D));
  const limit = Math.max(maxAbs(own), maxAbs(pos), maxAbs(sum));
  const over = 10000 ** ((d - (d % 2)) / D);
  return (
    <Card x={x} y={y} w={640} title={`Embedding: ${q(names[token])} becomes ${D} numbers`} onClose={onClose}>
      <TokenPick names={names} token={token} onToken={onToken} />
      <div className="tf-strips">
        <Strip name="Learned list" data={own} limit={limit} pick={d} onPick={setD} />
        <Strip name="+ position" data={pos} limit={limit} pick={d} onPick={setD} />
        <Strip name="= token" data={sum} limit={limit} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="tf-calc">
        <b>
          Number {d + 1}, place {token}
        </b>
        <br />
        position = {d % 2 ? 'cos' : 'sin'}({token} ÷ {num(over, over < 100 ? 2 : 0)}) = {num(pos[d])}
        <br />
        {num(own[d])} + {num(pos[d])} = <mark>{num(sum[d])}</mark>
      </p>
      <p className="nx-card-foot">
        {written ? 'The decoder has its own learned lists for the tokens it writes. ' : 'Every known token has its own learned list. '}
        The position is a fixed wave of sines and cosines, as in the first Transformer. Without it the model could not tell 12 from 21. Places
        count from 0. Click any square to see its sum.
      </p>
    </Card>
  );
}

/** Dot product → scale → mask → softmax, filled in row by row, with the full sum for one pair. */
export function AttentionCard({
  x,
  y,
  kind,
  att,
  block,
  head,
  heads,
  rowNames,
  colNames,
  next,
  pair,
  onPair,
  onClose,
}: {
  x: number;
  y: number;
  kind: Kind;
  att: Attention;
  block: number;
  head: number;
  heads: number;
  rowNames: string[];
  colNames: string[];
  /** What each decoder row writes next. */
  next: string[];
  pair: CellAt;
  onPair: (p: CellAt) => void;
  onClose: () => void;
}) {
  const { rows, cols } = att;
  const hd = att.q.length / heads / rows;
  const cut = (a: Float32Array) => a.subarray(head * rows * cols, (head + 1) * rows * cols);
  const scaled = cut(att.scores);
  const share = cut(att.attn);
  const root = Math.sqrt(hd);
  const dot = scaled.map((v) => v * root);
  const masked = kind === 'self';
  const maps: Array<{ name: string; sub: string; data: Float32Array; limit: number; scale: Scale; masked?: boolean; value: string }> = [];
  const { q: r, k: c } = pair;
  const i = r * cols + c;
  const hidden = masked && c > r;
  const limit = maxAbs(dot);
  maps.push({ name: 'Dot product', sub: 'how well they match', data: dot, limit, scale: 'signed', value: num(dot[i]) });
  maps.push({ name: `Scale: ÷ √${hd}`, sub: 'keeps numbers small', data: scaled, limit, scale: 'signed', value: num(scaled[i]) });
  if (masked) maps.push({ name: 'Mask', sub: 'later tokens are hidden', data: scaled, limit, scale: 'signed', masked, value: hidden ? '−∞' : num(scaled[i]) });
  maps.push({ name: 'Softmax', sub: 'a row adds up to 100%', data: share, limit: 1, scale: 'share', masked, value: hidden ? '0%' : pct(share[i]) });

  const sweep = useSweep(rows * maps.length + 14, 130, `${kind}-${block}-${head}-${rows}-${cols}`);
  const seen = masked ? r + 1 : cols;
  let total = 0;
  for (let j = 0; j < seen; j++) total += Math.exp(scaled[r * cols + j]);
  const wide = masked ? 176 : 206;
  const rp = Math.min(18, 140 / rows);
  const cp = Math.min(18, (wide - 54) / cols);
  const query = att.q.slice((head * rows + r) * hd, (head * rows + r + 1) * hd);
  const key = att.k.slice((head * cols + c) * hd, (head * cols + c + 1) * hd);
  const e = Math.exp(scaled[i]);
  const small = (v: number) => (v < 0.001 ? v.toExponential(1).replace('-', '−') : v.toFixed(3));
  return (
    <Card x={x} y={y} w={1000} title={`${KIND[kind]}, ${kind === 'enc' ? 'encoder' : 'decoder'} block ${block + 1}, head ${head + 1}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <div className="tf-att">
        <div className="tf-maps">
          {maps.map((m, mi) => (
            <figure key={m.name} style={{ width: wide }}>
              <figcaption>
                <b>{m.name}</b>
                <span>{m.sub}</span>
              </figcaption>
              <div className="tf-map" style={{ paddingLeft: 54, paddingTop: 48 }}>
                {rowNames.map((n, t) => (
                  <span key={t} className="tf-map-row" data-on={t === r || undefined} style={{ top: 48 + (t + 0.5) * rp - 7 }}>
                    {n}
                  </span>
                ))}
                {colNames.map((n, t) => (
                  <span key={t} className="tf-map-col" data-on={t === c || undefined} style={{ left: 54 + (t + 0.5) * cp - 7 }}>
                    {n}
                  </span>
                ))}
                <Dots
                  data={m.data}
                  rows={rows}
                  cols={cols}
                  rowPitch={rp}
                  colPitch={cp}
                  scale={m.scale}
                  limit={m.limit}
                  masked={m.masked}
                  shown={sweep.playing ? Math.min(rows, Math.max(0, sweep.at + 1 - mi * rows)) : rows}
                  row={r}
                  col={c}
                  pair={pair}
                  label={`${m.name}. Row ${rowNames[r]}, column ${colNames[c]}: ${m.value}. Arrow keys pick a circle.`}
                  onPick={(p) => {
                    if (sweep.playing) sweep.toggle();
                    onPair(p);
                  }}
                />
              </div>
              <span className="tf-value">{m.value}</span>
            </figure>
          ))}
        </div>
        <div className="tf-pair">
          <p>
            <b>{cap(q(rowNames[r]))}</b> looks at <b>{kind !== 'cross' && r === c ? 'itself' : q(colNames[c])}</b>
            {kind === 'cross' && <>, to write {q(next[r])}</>}
          </p>
          <Strip name="Query" data={query} cols={hd} />
          <Strip name="Key" data={key} cols={hd} />
          <p className="tf-calc">
            pairs multiplied and
            <br />
            added = {num(dot[i])}
            <br />
            {num(dot[i])} ÷ {num(root)} = {num(scaled[i])}
            <br />
            {hidden ? (
              <>
                hidden: set to −∞
                <br />e to the power −∞ = 0
                <br />
                share = <mark>0%</mark>
              </>
            ) : (
              <>
                e to that power = {small(e)}
                <br />÷ {small(total)} (row) = <mark>{pct(share[i])}</mark>
              </>
            )}
          </p>
        </div>
      </div>
      <p className="nx-card-foot">
        {kind === 'enc' && 'Rows look, columns are looked at. The whole input is known from the start, so every token may look at every other. Nothing is hidden.'}
        {kind === 'self' &&
          'In training the model sees the whole right answer at once. The mask stops it from copying the token it should guess. When it writes, later tokens do not exist yet, so the rule is the same.'}
        {kind === 'cross' &&
          'The rows are the answer so far, the columns are the input. Queries come from the decoder, keys and values from the encoder. The input is all there, so nothing is hidden.'}
      </p>
    </Card>
  );
}

export function MlpCard({ x, y, mlp, D, side, block, names, token, onToken, onClose }: { x: number; y: number; mlp: Mlp; D: number; side: string; block: number; names: string[]; token: number; onToken: (t: number) => void; onClose: () => void }) {
  const [d, setD] = useState(0);
  const M = (mlp.wide.length / mlp.input.length) * D;
  const of = (a: Float32Array, n: number) => a.slice(token * n, (token + 1) * n);
  const [input, wide, act, narrow, out] = [of(mlp.input, D), of(mlp.wide, M), of(mlp.act, M), of(mlp.narrow, D), of(mlp.out, D)];
  const sum = input.map((v, i) => v + narrow[i]);
  const limit = Math.max(maxAbs(input), maxAbs(narrow), maxAbs(sum), maxAbs(out));
  const wideLimit = maxAbs(wide);
  const zero = act.reduce((n, v) => n + (v === 0 ? 1 : 0), 0);
  return (
    <Card x={x} y={y} w={510} title={`MLP, ${side} block ${block + 1}: each token alone`} onClose={onClose}>
      <TokenPick names={names} token={token} onToken={onToken} />
      <div className="tf-strips">
        <Strip name={`In (${D})`} data={input} limit={limit} pick={d} onPick={setD} />
        <Strip name={`Widen (${M})`} data={wide} limit={wideLimit} cols={32} />
        <Strip name={`ReLU (${M})`} data={act} limit={wideLimit} cols={32} />
        <Strip name={`Narrow (${D})`} data={narrow} limit={limit} pick={d} onPick={setD} />
        <Strip name="In + narrow" data={sum} limit={limit} pick={d} onPick={setD} />
        <Strip name="Rescaled" data={out} limit={limit} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="tf-calc">
        <b>Number {d + 1}</b>
        <br />
        in {num(input[d])} + narrow {num(narrow[d])} = {num(sum[d])}
        <br />
        rescaled (layer norm) = <mark>{num(out[d])}</mark>
      </p>
      <p className="nx-card-foot">
        ReLU sets negative numbers to 0. For this token that is {zero} of {M}. The input is added back, which is the residual. Then the {D} numbers
        are rescaled to a common size.
      </p>
    </Card>
  );
}

export function OutputCard({ x, y, pack, dec, temperature, onClose }: { x: number; y: number; pack: Pack<Meta>; dec: Decoded; temperature: number; onClose: () => void }) {
  const m = pack.meta;
  const D = m.d_model;
  const logits = lastRow(m, dec);
  const probs = softmax(logits, temperature);
  const best = probs.indexOf(Math.max(...probs));
  const [token, setToken] = useState(best);
  useEffect(() => setToken(best), [best, dec.ids.length]);
  const name = (i: number) => (i === m.edge ? 'end' : m.tgt[i]);
  const last = dec.final.slice(-D);
  const weight = pack.get('out.weight').data.slice(token * D, token * D + D);
  const top = maxAbs(logits);
  // Counted from the best score, so the numbers stay readable. The shares are the same.
  const gap = (i: number) => (logits[i] - logits[best]) / temperature;
  const e = Array.from(logits, (_, i) => Math.exp(gap(i)));
  const total = e.reduce((a, b) => a + b, 0);
  const small = (v: number) => (v < 0.001 ? v.toExponential(1).replace('-', '−') : v.toFixed(3));
  let foot: ReactNode = 'Pick a token to see its sum. ';
  if (temperature !== 1) foot = `Temperature ${temperature.toFixed(1)} divides every score first. ${temperature > 1 ? 'Above 1 the chances move closer together.' : 'Below 1 the best score wins more clearly.'} `;
  return (
    <Card x={x} y={y} w={600} title="From the last row to the next token" onClose={onClose}>
      <div className="tf-strips">
        <Strip name="Last row" data={last} />
        <Strip name={`× weights for ${q(name(token))}`} data={weight} scale="weight" />
        <Strip name="= multiplied" data={last.map((v, i) => v * weight[i])} />
      </div>
      <p className="tf-calc">
        all {D} added, plus {num(pack.get('out.bias').data[token])} = score {num(logits[token])}
        <br />
        minus the best score {num(logits[best])}
        {temperature !== 1 && <>, ÷ {temperature.toFixed(1)}</>} = {num(gap(token))}
        <br />e to that power = {small(e[token])}, ÷ {small(total)} (all {m.tgt.length}) = <mark>{pct(probs[token])}</mark>
      </p>
      <div className="tf-scores" role="radiogroup" aria-label="Token">
        {Array.from(logits, (s, i) => (
          <button key={i} type="button" role="radio" aria-checked={i === token} aria-label={`${name(i)}: score ${num(s)}, ${pct(probs[i])}`} onClick={() => setToken(i)}>
            <b>{name(i)}</b>
            <span aria-hidden="true">
              <i data-neg={s < 0 || undefined} style={{ height: `${(Math.abs(s) / top) * 50}%` }} />
            </span>
            <small>{num(s, 1)}</small>
            <small>{(probs[i] * 100).toFixed(0)}%</small>
          </button>
        ))}
      </div>
      <p className="nx-card-foot">{foot}Only the last row is read, because it is the one that knows everything written so far.</p>
    </Card>
  );
}
