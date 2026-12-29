import { useMemo, useState, type KeyboardEvent } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Card, Pixels } from '../../net';
import { Grid, num, pct } from '../../ui';
import { Pager, Picks, Terms } from '../wav2vec2/kit';
import { ROWS, WIDE, best, cell, joinSum, pieceName, spell, stepSum, type ClipMeta, type Meta } from './data';
import './rt.css';

export const clock = (t: number) => `${(t * 0.04).toFixed(2)} s`;

/** Sound to the right, written pieces downwards. The colour is the wish to write. */
export function Way({ x, y, w, rh, clip, meta: k, t, u, upTo, dim, onPick, onEnter }: { x: number; y: number; w: number; rh: number; clip: Pack<unknown>; meta: ClipMeta; t: number; u: number; upTo: number; dim?: boolean; onPick: (t: number, u: number) => void; onEnter: () => void }) {
  const T = k.steps;
  const U = k.tokens.length + 1;
  const h = U * rh;
  const wish = useMemo(() => {
    const b = clip.get('blank').data;
    return Float32Array.from({ length: T * U }, (_, i) => 1 - b[(i % T) * U + Math.floor(i / T)]);
  }, [clip, T, U]);
  const px = (v: number) => ((v + 0.5) / T) * w;
  const py = (v: number) => (v + 0.5) * rh;
  const line = (from: number, to: number) => k.path.slice(from, to).map(([a, b], i) => `${i ? 'L' : 'M'}${px(a).toFixed(1)} ${py(b).toFixed(1)}`).join('');
  const key = (ev: KeyboardEvent) => {
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      return onEnter();
    }
    const d = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[ev.key];
    if (!d) return;
    const [a, b] = [t + d[0], u + d[1]];
    if (a < 0 || b < 0 || a >= T || b >= U) return;
    ev.preventDefault();
    ev.stopPropagation();
    onPick(a, b);
  };
  const top = best(clip, t, u)[0];
  return (
    <At x={x} y={y} w={w} h={h} dim={dim}>
      <div
        className="rt2-grid"
        role="application"
        data-nav=""
        tabIndex={-1}
        style={{ width: w, height: h }}
        aria-label={`Every moment with every number of written pieces. At ${clock(t)} with ${u} pieces written, the best answer has ${pct(top.share)}. Arrow keys move, Enter opens the sum.`}
        onKeyDown={key}
        onClick={(ev) => {
          const b = ev.currentTarget.getBoundingClientRect();
          onPick(Math.min(T - 1, Math.floor(((ev.clientX - b.left) / b.width) * T)), Math.min(U - 1, Math.floor(((ev.clientY - b.top) / b.height) * U)));
          onEnter();
        }}
      >
        <Pixels data={wish} rows={U} cols={T} scale="share" limit={1} />
        <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
          {Array.from({ length: U + 1 }, (_, i) => (
            <path key={i} className="rt2-line" d={`M0 ${i * rh}H${w}`} />
          ))}
          <path className="rt2-way" data-rest="" d={line(upTo, k.path.length)} />
          <path className="rt2-way" d={line(0, upTo + 1)} />
          <circle className="rt2-here" cx={px(t)} cy={py(u)} r={6} />
        </svg>
      </div>
    </At>
  );
}

/** Source plus target, then one score for each answer. */
export function JoinCard({ x, y, model, clip, k, t, u, onT, onClose }: { x: number; y: number; model: Pack<Meta>; clip: Pack<unknown>; k: ClipMeta; t: number; u: number; onT: (t: number) => void; onClose: () => void }) {
  const m = model.meta;
  const top = best(clip, t, u);
  const [chosen, setChosen] = useState<number | null>(null);
  const answer = top.some((b) => b.id === chosen) ? chosen! : top[0].id;
  const s = useMemo(() => joinSum(model, clip, t, u, answer), [model, clip, t, u, answer]);
  const order = [...s.parts].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 4);
  const some = order.reduce((a, p) => a + p.value, 0);
  const written = spell(m, k.tokens.slice(0, u));
  const signed = (v: number) => (v < 0 ? `− ${num(-v)}` : `+ ${num(v)}`);
  return (
    <Card x={x} y={y} w={576} title="Write a piece, or listen on?" onClose={onClose} foot={`Both lists have ${WIDE.toLocaleString('en')} numbers. Add them, set everything below 0 to 0, and multiply by the weights of each answer. There are 4,096 word pieces and the blank, which means “listen on”.`}>
      <p className="w2-pick">
        <Pager plain name="Moment" text={clock(t)} value={t} count={k.steps} onChange={onT} />
        <span>
          Written so far: <b>{written || 'nothing'}</b>
        </span>
      </p>
      <div className="w2-two rt2-join" style={{ gridTemplateColumns: 'minmax(0, 1fr) 210px' }}>
        <div>
          <h3>The score for “{pieceName(m, answer)}”</h3>
          <Terms
            label="Joiner sum"
            terms={[
              ...order.map((p) => ({ name: `No. ${p.i}`, how: `(${num(p.source)} ${signed(p.target)}) × ${num(p.weight)}`, value: p.value })),
              { name: `Other ${(WIDE - 4).toLocaleString('en')}`, value: s.score - s.bias - some },
              { name: 'Bias', value: s.bias },
              { name: '= score', value: s.score, strong: true },
            ]}
          />
        </div>
        <div>
          <h3>Best five answers</h3>
          <div>
            <Picks label="Answers" value={answer} onPick={setChosen} items={top.map((b) => ({ id: b.id, name: b.id === m.blank ? '→' : pieceName(m, b.id), share: b.share }))} />
          </div>
          <p className="w2-calc">
            e^{num(s.score)} ÷ {s.total.toExponential(2)}
            <br />= <mark>{pct(s.share)}</mark>
          </p>
        </div>
      </div>
      <p className="w2-cap" style={{ marginTop: 6 }}>
        {top[0].id === m.blank ? 'The arrow wins: write nothing and take the next 40 ms of sound.' : `“${pieceName(m, top[0].id)}” wins: write it, then ask again at the same moment.`}
      </p>
    </Card>
  );
}

/** Four short frames of 80 pitch bands become one step of 512 numbers. */
export function StepCard({ x, y, model, clip, row, t, onRow, onClose }: { x: number; y: number; model: Pack<Meta>; clip: Pack<unknown>; row: number; t: number; onRow: (r: number) => void; onClose: () => void }) {
  const s = stepSum(model, clip, row, t);
  const order = s.values.map((v, i) => ({ i, v, w: s.weights[i], p: v * s.weights[i] })).sort((a, b) => Math.abs(b.p) - Math.abs(a.p));
  const some = order.slice(0, 4);
  return (
    <Card x={x} y={y} w={540} title="From pitches to steps" onClose={onClose} foot="Every 10 ms the sound is measured in 80 pitch bands. Each such frame becomes 128 numbers. Four frames are put side by side: 512 numbers for 40 ms.">
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${s.d} of 512, at ${clock(t)}`} value={row} count={ROWS} onChange={onRow} />
      </p>
      <p className="w2-cap">80 pitch bands of frame {s.frame % 4 + 1} of 4, low to high</p>
      <Grid data={s.values} rows={2} cols={40} label="Loudness in 80 pitch bands" />
      <p className="w2-cap" style={{ marginTop: 6 }}>
        × 80 weights
      </p>
      <Grid data={s.weights} rows={2} cols={40} scale="weight" label="Weights" />
      <div style={{ marginTop: 8 }}>
        <Terms label="The sum" terms={[...some.map((o) => ({ name: `Band ${o.i + 1}`, how: `${num(o.v)} × ${num(o.w)}`, value: o.p })), { name: 'Other 76 bands', value: s.sum - some.reduce((a, o) => a + o.p, 0) }, { name: '= number', value: s.sum, strong: true }]} />
      </div>
    </Card>
  );
}

/** The predictor's memory: one number in one LSTM layer. */
export function MemoryCard({ x, y, model, clip, k, layer, row, u, onRow, onU, onClose }: { x: number; y: number; model: Pack<Meta>; clip: Pack<unknown>; k: ClipMeta; layer: number; row: number; u: number; onRow: (r: number) => void; onU: (u: number) => void; onClose: () => void }) {
  const m = model.meta;
  const v = cell(clip, layer, row, u);
  return (
    <Card x={x} y={y} w={520} title={`Memory layer ${layer + 1}: keep, add, show`} onClose={onClose} foot="This is an LSTM. For each written piece it decides how much of its memory to keep, how much news to let in, and how much to show. It never hears the sound.">
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${m.dims.lstm[layer][row]} of 512`} value={row} count={ROWS} onChange={onRow} />
        <Pager plain name="Piece" text={u ? `after “${pieceName(m, k.tokens[u - 1])}”` : 'at the start'} value={u} count={k.tokens.length + 1} onChange={onU} />
      </p>
      <Terms
        label="One memory cell"
        terms={[
          { name: 'Kept', how: `${pct(v.keep)} of ${num(v.before)}`, value: v.keep * v.before },
          { name: '+ news', how: `${pct(v.let)} of ${num(v.fresh)}`, value: v.let * v.fresh },
          { name: '= sum', value: v.sum, strong: true },
          { name: 'New memory', how: 'layer norm', value: v.cell },
          { name: 'Shown', how: `${pct(v.show)} of tanh`, value: v.out },
        ]}
      />
    </Card>
  );
}

/** The experiment: the predictor is never told what was written. */
export function DeafCard({ x, y, model, k, onClose }: { x: number; y: number; model: Pack<Meta>; k: ClipMeta; onClose: () => void }) {
  const m = model.meta;
  const most = Math.round(Math.exp(k.beam[0].score - k.beam[1].score) / 100) * 100;
  return (
    <Card x={x} y={y} w={572} title="Without the writer" onClose={onClose} foot="We ran the joiner again in PyTorch, but always gave it the predictor’s first list, the one for “nothing written yet”. It could write at most one piece every 40 ms, or it would never stop.">
      <p className="w2-cap">With the predictor</p>
      <p className="w2-written" style={{ marginTop: 0, fontSize: 16 }}>
        {k.text}
      </p>
      <p className="w2-cap" style={{ marginTop: 10 }}>
        Predictor cut off
      </p>
      <p className="w2-written" style={{ marginTop: 0, fontSize: 16, whiteSpace: 'normal' }}>
        {spell(m, k.deaf)}
      </p>
      <p style={{ marginTop: 8 }}>It still hears the right words. But it does not know that a word is already written, so it writes it again and again.</p>
      <p className="w2-cap" style={{ marginTop: 10 }}>
        A search that keeps ten sentences at once finds the same text first. Its second choice is about {most.toLocaleString('en')} times less likely:
      </p>
      <p>“{k.beam[1].text}”</p>
    </Card>
  );
}
