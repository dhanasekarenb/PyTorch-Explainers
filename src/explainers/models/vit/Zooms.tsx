import { useEffect, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { softmax } from '../../engine/math';
import type { VitMeta, VitRun } from '../../engine/vit';
import { Card, useSweep } from '../../net';
import { Grid, Key, maxAbs, num, pct } from '../../ui';
import { blockDetail, classVector } from './detail';
import { patchPixels, tokenName, type Pair } from './Net';

const T = 17;
const cap = (s: string) => s[0].toUpperCase() + s.slice(1);

function Strip({ name, data, limit, cols = 24, pick, onPick, scale }: { name: string; data: Float32Array; limit?: number; cols?: number; pick?: number; onPick?: (i: number) => void; scale?: 'weight' }) {
  return (
    <div className="vit-strip">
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

function TokenPick({ token, onToken }: { token: number; onToken: (t: number) => void }) {
  return (
    <label className="vit-pick">
      Token
      <select value={token} onChange={(ev) => onToken(Number(ev.target.value))}>
        {Array.from({ length: T }, (_, t) => (
          <option key={t} value={t}>
            {t === 0 ? 'class token' : `patch ${t}`}
          </option>
        ))}
      </select>
    </label>
  );
}

/** Patch pixels → 48 numbers → plus position. */
export function EmbeddingCard({ pack, image, run, token, onToken, onClose }: { pack: Pack<VitMeta>; image: Float32Array; run: VitRun; token: number; onToken: (t: number) => void; onClose: () => void }) {
  const D = pack.meta.hidden_dim;
  const [d, setD] = useState(0);
  const px = token ? patchPixels(image, token) : null;
  const own = token ? run.patches.subarray((token - 1) * D, token * D) : pack.get('class_token').data;
  const pos = pack.get('encoder.pos_embedding').data.subarray(token * D, (token + 1) * D);
  const sum = run.tokens.subarray(token * D, (token + 1) * D);
  const limit = Math.max(maxAbs(own), maxAbs(pos), maxAbs(sum));
  // The class expects 3 colours. A grey picture repeats in all 3, so their weights add up.
  const cw = pack.get('conv_proj.weight').data;
  const w = [0, 1, 2, 3].map((i) => cw[d * 12 + i] + cw[d * 12 + 4 + i] + cw[d * 12 + 8 + i]);
  const bias = pack.get('conv_proj.bias').data[d];
  return (
    <Card x={250} y={96} w={650} title="Embedding: a patch becomes 48 numbers" onClose={onClose}>
      <div className="vit-embed">
        <div>
          <TokenPick token={token} onToken={onToken} />
          {px ? (
            <>
              <Grid data={px} rows={2} cols={2} scale="gray" limit={1} numbers={2} width={132} label={`The 4 pixels of patch ${token}: ${px.map((v) => num(v)).join(', ')}`} />
              <p className="vit-small">All this patch can see: 4 pixels. 0 is no ink, 1 is full ink.</p>
            </>
          ) : (
            <p className="vit-small">The class token sees no pixels. It starts as 48 learned numbers, the same for every picture.</p>
          )}
        </div>
        <div className="vit-strips">
          <Strip name={token ? 'From the pixels' : 'Learned start'} data={own} limit={limit} pick={d} onPick={setD} />
          <Strip name="+ position" data={pos} limit={limit} pick={d} onPick={setD} />
          <Strip name="= token" data={sum} limit={limit} pick={d} onPick={setD} />
          <Key />
        </div>
      </div>
      <p className="vit-calc">
        <b>Number {d + 1}</b>
        {px && (
          <>
            <br />
            {px.map((v, i) => `${num(v)}×${num(w[i])}`).join(' + ')} + {num(bias)} = {num(own[d])}
          </>
        )}
        <br />
        {num(own[d])} + {num(pos[d])} = <mark>{num(sum[d])}</mark>
      </p>
      <p className="nx-card-foot">Pixels are multiplied by learned weights. The position tells the model where the patch was. Click any square to see its sum.</p>
    </Card>
  );
}

/** Dot product → scale → softmax, filled in row by row, with the full sum for one pair. */
export function AttentionCard({ pack, run, block, head, pair, onPair, onClose }: { pack: Pack<VitMeta>; run: VitRun; block: number; head: number; pair: Pair; onPair: (p: Pair) => void; onClose: () => void }) {
  const hd = pack.meta.hidden_dim / pack.meta.num_heads;
  const l = run.layers[block];
  const scaled = l.scores.subarray(head * T * T, (head + 1) * T * T);
  const share = l.attn.subarray(head * T * T, (head + 1) * T * T);
  const root = Math.sqrt(hd);
  const dot = scaled.map((v) => v * root);
  const sweep = useSweep(T * 3 + 14, 110, `${block}-${head}`);
  const { q, k } = pair;
  const i = q * T + k;
  const query = l.q.slice((head * T + q) * hd, (head * T + q + 1) * hd);
  const key = l.k.slice((head * T + k) * hd, (head * T + k + 1) * hd);
  const limit = maxAbs(dot);
  let total = 0;
  for (let j = 0; j < T; j++) total += Math.exp(scaled[q * T + j]);
  const maps = [
    { name: 'Dot product', sub: 'how well query and key match', data: dot, limit, scale: 'signed' as const, value: num(dot[i]) },
    { name: `Scale: ÷ √${hd}`, sub: 'keeps the numbers small', data: scaled, limit, scale: 'signed' as const, value: num(scaled[i]) },
    { name: 'Softmax', sub: 'each row adds up to 100%', data: share, limit: 1, scale: 'share' as const, value: pct(share[i]) },
  ];
  return (
    <Card x={196} y={82} w={850} title={`Attention, block ${block + 1}, head ${head + 1}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <div className="vit-maps">
        {maps.map((m, mi) => {
          const done = Math.min(T, Math.max(0, sweep.at + 1 - mi * T));
          const filled = Float32Array.from(m.data, (v, j) => (j < done * T ? v : 0));
          return (
            <figure key={m.name}>
              <figcaption>
                <b>{m.name}</b>
                <span>{m.sub}</span>
              </figcaption>
              <Grid
                data={sweep.playing ? filled : m.data}
                rows={T}
                cols={T}
                limit={m.limit}
                scale={m.scale}
                label={m.name}
                selected={{ row: q, col: k }}
                onSelect={(c) => {
                  if (sweep.playing) sweep.toggle();
                  onPair({ q: c.row, k: c.col });
                }}
              />
              <span className="vit-value">{m.value}</span>
            </figure>
          );
        })}
      </div>
      <div className="vit-pair">
        <div>
          <p>
            <b>{cap(tokenName(q))}</b> looks at <b>{q === k ? 'itself' : tokenName(k)}</b>
          </p>
          <Strip name="Its query" data={query} cols={12} />
          <Strip name={q === k ? 'Its key' : 'The key'} data={key} cols={12} />
        </div>
        <p className="vit-calc">
          multiply pairs and add = {num(dot[i])}
          <br />
          {num(dot[i])} ÷ {num(root)} = {num(scaled[i])}
          <br />e to the power {num(scaled[i])} = {Math.exp(scaled[i]).toFixed(3)}
          <br />
          {Math.exp(scaled[i]).toFixed(3)} ÷ {total.toFixed(3)} (whole row) = <mark>{pct(share[i])}</mark>
        </p>
      </div>
      <p className="nx-card-foot">Rows look, columns are looked at. GPT hides later words with a mask. A picture has no “later”, so here every token may look at every other.</p>
    </Card>
  );
}

export function MlpCard({ pack, run, block, token, onToken, onClose }: { pack: Pack<VitMeta>; run: VitRun; block: number; token: number; onToken: (t: number) => void; onClose: () => void }) {
  const D = pack.meta.hidden_dim;
  const M = pack.meta.mlp_dim;
  const b = blockDetail(pack, run, block);
  const of = (a: Float32Array, n: number) => a.slice(token * n, (token + 1) * n);
  const [d, setD] = useState(0);
  const wide = of(b.wide, M);
  const act = of(b.act, M);
  const [mid, narrow, out] = [of(b.mid, D), of(b.narrow, D), of(b.out, D)];
  const limit = Math.max(maxAbs(mid), maxAbs(narrow), maxAbs(out));
  const wideLimit = Math.max(maxAbs(wide), maxAbs(act));
  return (
    <Card x={400} y={96} w={540} title={`MLP, block ${block + 1}: each token thinks alone`} onClose={onClose}>
      <TokenPick token={token} onToken={onToken} />
      <div className="vit-strips">
        <Strip name="In (48)" data={mid} limit={limit} pick={d} onPick={setD} />
        <Strip name="Widen (96)" data={wide} limit={wideLimit} />
        <Strip name="GELU (96)" data={act} limit={wideLimit} />
        <Strip name="Narrow (48)" data={narrow} limit={limit} pick={d} onPick={setD} />
        <Strip name="Out (48)" data={out} limit={limit} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="vit-calc">
        <b>Number {d + 1}</b>
        <br />
        in {num(mid[d])} + narrow {num(narrow[d])} = <mark>{num(out[d])}</mark>
      </p>
      <p className="nx-card-foot">GELU keeps positive numbers and pushes negative ones close to 0. The input is added back at the end. That is the residual. Before widening, the numbers are rescaled (layer norm).</p>
    </Card>
  );
}

export function AnswerCard({ pack, run, temperature, onClose }: { pack: Pack<VitMeta>; run: VitRun; temperature: number; onClose: () => void }) {
  const D = pack.meta.hidden_dim;
  const probs = softmax(run.logits, temperature);
  const best = probs.indexOf(Math.max(...probs));
  const [digit, setDigit] = useState(best);
  useEffect(() => setDigit(best), [best]);
  const cls = classVector(pack, run);
  const weight = pack.get('heads.head.weight').data.slice(digit * D, digit * D + D);
  const parts = cls.map((v, i) => v * weight[i]);
  const top = maxAbs(run.logits);
  const e = Array.from(run.logits, (s) => Math.exp(s / temperature));
  const total = e.reduce((a, b) => a + b, 0);
  return (
    <Card x={620} y={82} w={640} title="From the class token to an answer" onClose={onClose}>
      <div className="vit-strips">
        <Strip name="Class token" data={cls} />
        <Strip name={`× weights for ${digit}`} data={weight} scale="weight" />
        <Strip name="= multiplied" data={parts} />
      </div>
      <p className="vit-calc">
        all 48 added, plus {num(pack.get('heads.head.bias').data[digit])} = score {num(run.logits[digit])}
        <br />
        {temperature !== 1 && `${num(run.logits[digit])} ÷ temperature ${temperature} = ${num(run.logits[digit] / temperature)}, then `}e to that power = {num(e[digit])}, ÷ {num(total)} (all ten) = <mark>{pct(probs[digit])}</mark>
      </p>
      <div className="vit-scores" role="radiogroup" aria-label="Digit">
        {Array.from(run.logits, (s, i) => (
          <button key={i} type="button" role="radio" aria-checked={i === digit} aria-label={`${i}: score ${num(s)}, ${pct(probs[i])}`} onClick={() => setDigit(i)}>
            <b>{i}</b>
            <span aria-hidden="true">
              <i data-neg={s < 0 || undefined} style={{ height: `${(Math.abs(s) / top) * 50}%` }} />
            </span>
            <small>{num(s, 1)}</small>
            <small>{(probs[i] * 100).toFixed(0)}%</small>
          </button>
        ))}
      </div>
      <p className="nx-card-foot">Top line: the score. Bottom line: the share after softmax. Pick a digit to see its sum.</p>
    </Card>
  );
}
