import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { topK } from '../../engine/math';
import { Card, useSweep } from '../../net';
import { Grid, maxAbs, num, pct } from '../../ui';
import { PlayButton, Wave, sharedGain, type Clip } from '../tacotron2/sound';
import { ctcText, readScores } from './ctc';
import { HEADS, KEY, ROWS, WIDE, afterNorm, blockSum, convSum, reach, silenced, startSum, type Front, type FrontMeta, type Meta } from './data';
import { Pager, Picks, Terms, TimeMatrix } from './kit';

export const seconds = (s: number) => `${s.toFixed(2)} s`;
const whole = (n: number) => n.toLocaleString('en');
/** Small values need more digits, or the sum on screen would not add up. */
const fit = (v: number, top: number) => num(v, top < 0.02 ? 5 : top < 0.5 ? 4 : 2);

/** Channels side by side, moments below each other. */
const across = (rows: number[][]) => rows[0].flatMap((_, i) => rows.map((r) => r[i]));

/** One convolution: a short window slides along, multiplies by weights and adds up. */
export function ConvCard({ x, y, model, clip, front, sound, layer, row, step, onRow, onClose }: { x: number; y: number; model: Pack<FrontMeta>; clip: Pack<unknown>; front: Front; sound: Float32Array; layer: number; row: number; step: number; onRow: (r: number) => void; onClose: () => void }) {
  const m = model.meta;
  const n = m.lengths[layer];
  // The window walks through the picked step and a little further.
  const home = Math.min(n - 41, Math.max(0, Math.floor((step / front.steps) * n)));
  const sweep = useSweep(40, 420, `${layer}-${home}`);
  const t = home + sweep.at;
  const s = convSum(model, sound, front, layer, row, t);
  const [a, b] = reach(m, layer, t);
  const ms = ((b - a) / m.rate) * 1000;
  const limit = layer ? maxAbs(front.conv[layer - 1].flatMap((r) => Array.from(r.subarray(home * m.strides[layer], (home + 40) * m.strides[layer] + s.k)))) : 0;
  const mid = layer ? s.raw : afterNorm(model, clip, row, s.raw);
  const top = Math.max(...s.parts.map((p) => maxAbs(p.values.map((v, i) => v * p.weights[i]))));
  const from = home * m.strides[layer];
  const seen = 40 * m.strides[layer] + s.k;
  const outs = front.conv[layer][row].subarray(home, home + 40);
  return (
    <Card
      x={x}
      y={y}
      w={560}
      title={`Convolution ${layer + 1}, channel ${m.channels[layer][row]}`}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={
        layer
          ? `The window covers ${s.k} steps of the layer before and moves ${m.strides[layer]} steps at a time, so the row gets ${m.strides[layer]} times shorter. One value here has heard ${num(ms, 1)} ms of sound.`
          : `The window covers ${s.k} samples and moves ${m.strides[0]} at a time. This first layer is also evened out over the whole recording (group norm), so a quiet and a loud recording look alike.`
      }
    >
      <p className="w2-pick">
        <Pager plain name="Channel" text={`Channel ${m.channels[layer][row]} (one of ${m.width})`} value={row} count={ROWS} onChange={onRow} />
      </p>
      {layer === 0 ? (
        <>
          <p className="w2-cap">The sound, sample by sample</p>
          <Wave data={sound} rate={m.rate} w={528} h={70} from={from / m.rate} to={(from + seen) / m.rate} label="A few hundredths of a second of the recording" marks={[{ from: s.from / m.rate, to: (s.from + s.k) / m.rate }]} />
          <div className="w2-cells" style={{ gridTemplateColumns: `50px repeat(${s.k}, minmax(0, 1fr))`, gap: '2px 0', marginTop: 8, fontSize: 10.5 }}>
            <span>sound</span>
            {s.parts[0].values.map((v, i) => (
              <span key={i}>{num(v, 3)}</span>
            ))}
            <span>weight</span>
            {s.parts[0].weights.map((v, i) => (
              <span key={i}>{num(v, 2)}</span>
            ))}
            <span>product</span>
            {s.parts[0].weights.map((v, i) => (
              <span key={i}>{num(v * s.parts[0].values[i], 4)}</span>
            ))}
          </div>
          <p className="w2-calc">
            all {s.k} products added = {num(s.raw, 5)}
            <br />
            evened out (group norm) = {num(mid, 3)}, then GELU = <mark>{num(s.out, 3)}</mark>
          </p>
        </>
      ) : (
        <>
          <div className="w2-two">
            <div>
              <h3>Ten channels before, {s.k} moments</h3>
              <Grid data={across(s.parts.map((p) => p.values))} rows={s.k} cols={ROWS} limit={limit} label="The values in the window, one row per moment" />
            </div>
            <div>
              <h3>× weights</h3>
              <Grid data={across(s.parts.map((p) => p.weights))} rows={s.k} cols={ROWS} scale="weight" label="The weights of these ten channels, one row per moment" />
            </div>
          </div>
          <p className="w2-calc">
            these ten channels add {fit(s.drawn, top)}
            <br />
            the other {m.width - ROWS} channels add {fit(s.rest, top)}
            <br />
            together {fit(s.raw, top)}, then GELU = <mark>{fit(s.out, top)}</mark>
          </p>
        </>
      )}
      <p className="w2-cap" style={{ marginTop: 8 }}>
        The new row, one value for every stop of the window
      </p>
      <Grid data={outs} rows={1} cols={40} label="Forty values of this channel" selected={{ row: 0, col: sweep.at }} onSelect={(c) => sweep.set(c.col)} />
    </Card>
  );
}

/** Content plus place, before the first block. */
export function StartCard({ x, y, model, front, row, step, onRow, onClose }: { x: number; y: number; model: Pack<FrontMeta>; front: Front; row: number; step: number; onRow: (r: number) => void; onClose: () => void }) {
  const m = model.meta;
  const s = startSum(model, front, row, step);
  return (
    <Card x={x} y={y} w={500} title="Every step becomes 768 numbers" onClose={onClose} foot="The place is not a fixed table. A convolution looks at 128 steps around, 2.56 seconds, and works out what to add. So the model knows what comes before and after.">
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${m.dims[row]} of 768, at ${seconds((step * m.hop) / m.rate)}`} value={row} count={ROWS} onChange={onRow} />
      </p>
      <Terms
        label="Content plus place"
        terms={[
          { name: 'What is heard', how: 'from the 512 channels', value: front.p[row][step] },
          { name: '+ where it is', how: 'from the steps around it', value: front.pos[row][step] },
          { name: '= sum', value: s.sum, strong: true },
          { name: 'Rescaled', how: 'layer norm over all 768', value: s.out },
        ]}
      />
    </Card>
  );
}

/** The two sums of a block: input plus attention, then plus MLP. */
export function BlockCard({ x, y, model, front, block, row, step, onRow, onClose }: { x: number; y: number; model: Pack<FrontMeta>; front: Front; block: number; row: number; step: number; onRow: (r: number) => void; onClose: () => void }) {
  const m = model.meta;
  const b = front.blocks[block];
  const s = blockSum(model, front, block, row, step);
  return (
    <Card x={x} y={y} w={520} title={`Block ${block + 1}: two changes added`} onClose={onClose} foot="Attention brings in news from other moments. The MLP then works on each moment alone. Both add to what was there, so what came in can travel on through all 12 blocks.">
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${m.dims[row]} of 768, at ${seconds((step * m.hop) / m.rate)}`} value={row} count={ROWS} onChange={onRow} />
      </p>
      <Terms
        label="Both sums of the block"
        terms={[
          { name: 'Comes in', value: b.before[row][step] },
          { name: '+ attention', how: 'news from other moments', value: b.att[row][step] },
          { name: '= sum', value: s.y, strong: true },
          { name: 'Rescaled', how: 'layer norm', value: s.mid },
          { name: '+ MLP', how: 'this moment alone', value: b.ff[row][step] },
          { name: '= sum', value: s.z, strong: true },
          { name: 'Goes on', how: 'layer norm', value: s.out },
        ]}
      />
    </Card>
  );
}

/** One head: query times key, softmax, share. */
export function AttentionCard({ x, y, clip, meta, head, onHead, map, step, col, onPick, letters, onClose }: { x: number; y: number; clip: Pack<unknown>; meta: Meta; head: number; onHead: (h: number) => void; map: { scores: Float32Array; shares: Float32Array }; step: number; col: number; onPick: (q: number, k: number) => void; letters: string[]; onClose: () => void }) {
  const T = letters.length;
  const q = clip.get('q').data.slice((head * T + step) * KEY, (head * T + step + 1) * KEY);
  const k = clip.get('k').data.slice((head * T + col) * KEY, (head * T + col + 1) * KEY);
  const score = map.scores[step * T + col];
  const share = map.shares[step * T + col];
  let top = -Infinity;
  for (let j = 0; j < T; j++) top = Math.max(top, map.scores[step * T + j]);
  const at = (t: number) => seconds((t * meta.hop) / meta.rate);
  return (
    <Card x={x} y={y} w={572} title={`Attention, block ${meta.open + 1}, head ${head + 1}`} onClose={onClose} foot="Rows look, columns are looked at. Shares of one row add up to 100%. A bright diagonal means the head looks near the same moment. The values of the other moments are then mixed with these shares.">
      <p className="w2-pick">
        <Pager plain name="Head" value={head} count={HEADS} onChange={onHead} />
      </p>
      <div style={{ display: 'grid', gridTemplateColumns: '262px 1fr', gap: 16 }}>
        <TimeMatrix data={map.shares} rows={T} size={262} row={step} col={col} limit={0.3} onPick={onPick} label={`Shares of head ${head + 1}. ${at(step)} takes ${pct(share)} from ${at(col)}. Arrow keys move.`} />
        <div>
          <p>
            <b>{at(step)}</b> looks at <b>{at(col)}</b>
          </p>
          <p className="w2-cap" style={{ marginTop: 6 }}>
            Its query, 64 numbers
          </p>
          <Grid data={q} rows={4} cols={16} label="Query" />
          <p className="w2-cap" style={{ marginTop: 6 }}>
            The key there, 64 numbers
          </p>
          <Grid data={k} rows={4} cols={16} label="Key" />
          <p className="w2-calc">
            multiply and add = {num(score * 8)}
            <br />÷ √64 = {num(score)}
            <br />
            softmax = <mark>{pct(share)}</mark>
          </p>
        </div>
      </div>
    </Card>
  );
}

/** 768 numbers times one letter's weights. */
export function LetterCard({ x, y, model, clip, step, onStep, onClose }: { x: number; y: number; model: Pack<Meta>; clip: Pack<unknown>; step: number; onStep: (s: number) => void; onClose: () => void }) {
  const m = model.meta;
  const L = m.labels.length;
  const logits = clip.get('logits').data.subarray(step * L, (step + 1) * L);
  const read = useMemo(() => readScores(logits, L), [logits, L]);
  const top = topK(read.shares, 5);
  const [chosen, setChosen] = useState<number | null>(null);
  const letter = chosen ?? top[0].index;
  const features = clip.get('last').data.slice(step * WIDE, (step + 1) * WIDE);
  const weights = model.get('aux.w').data.slice(letter * WIDE, (letter + 1) * WIDE);
  const products = features.map((v, i) => v * weights[i]);
  const order = topK(products.map(Math.abs), 4).map((o) => o.index);
  const bias = model.get('aux.b').data[letter];
  const all = products.reduce((a, v) => a + v, 0);
  const some = order.reduce((a, i) => a + products[i], 0);
  const name = (i: number) => (i === 0 ? 'blank' : m.labels[i] === '|' ? 'space' : m.labels[i]);
  let total = 0;
  for (const v of logits) total += Math.exp(v);
  return (
    <Card x={x} y={y} w={572} title={`Which letter at ${seconds((step * m.hop) / m.rate)}?`} onClose={onClose} foot="Each of the 29 answers has its own 768 weights. The blank means “nothing new”. It is the most common answer, because a step is much shorter than a letter.">
      <p className="w2-pick">
        <Pager plain name="Step" value={step} count={clip.get('logits').shape[0]} onChange={onStep} />
      </p>
      <div className="w2-two" style={{ gridTemplateColumns: 'minmax(0, 1.5fr) minmax(0, 1fr)' }}>
        <div>
          <h3>What each part adds to “{name(letter)}”</h3>
          <Terms
            label={`The score for ${name(letter)}`}
            terms={[
              ...order.map((i) => ({ name: `Number ${i}`, how: `${num(features[i])} × ${num(weights[i])}`, value: products[i] })),
              { name: `Other ${WIDE - 4}`, value: all - some },
              { name: 'Bias', value: bias },
              { name: '= score', value: logits[letter], strong: true },
            ]}
          />
        </div>
        <div>
          <h3>Best five answers</h3>
          <Picks label="Letters" value={letter} onPick={setChosen} items={top.map((o) => ({ id: o.index, name: o.index === 0 ? '·' : m.labels[o.index] === '|' ? '␣' : m.labels[o.index], share: o.value }))} />
          <p className="w2-calc">
            e^{num(logits[letter])} ÷ {total > 1e5 ? total.toExponential(2) : whole(Number(total.toFixed(1)))}
            <br />= <mark>{pct(read.shares[letter])}</mark>
          </p>
        </div>
      </div>
    </Card>
  );
}

/** Words that differ from the normal reading are marked. */
export function Reading({ text, normal }: { text: string; normal: string }) {
  const usual = new Set(normal.trim().split(/\s+/));
  return (
    <>
      {text
        .trim()
        .split(/\s+/)
        .map((w, i) => (
          <span key={i}>
            {i > 0 && ' '}
            {usual.has(w) ? w : <s>{w}</s>}
          </span>
        ))}
    </>
  );
}

/** The experiment: a short silence, moved along the recording. Every position was run in PyTorch. */
export function HideCard({ x, y, meta, clip, at, onAt, normal, onClose }: { x: number; y: number; meta: Meta; clip: Clip; at: number; onAt: (i: number) => void; normal: string; onClose: () => void }) {
  const { hide, rate, labels } = meta;
  const from = at * hide.every;
  const sound = clip.sound.channels[0];
  const quiet = useMemo(() => silenced(sound, from, hide.width, rate), [sound, from, hide.width, rate]);
  const other: Clip = { id: `${clip.id}-quiet-${at}`, timeline: clip.timeline ?? clip.id, sound: { ...clip.sound, channels: [quiet] }, gain: sharedGain([clip.sound]) };
  const text = ctcText(hide.runs[clip.id][at], labels);
  const runs = hide.runs[clip.id].map((r) => ctcText(r, labels).trim());
  const same = runs.filter((r) => r === normal.trim()).length;
  return (
    <Card x={x} y={y} w={572} title="Silence a moment" onClose={onClose} foot={`We cut out 0.2 seconds at ${runs.length} places in this recording and ran the whole model again each time. ${same} times the text stayed exactly the same.`}>
      <Wave data={quiet} rate={rate} w={540} h={64} label={`The recording with silence from ${seconds(from)} to ${seconds(from + hide.width)}`} clip={other} marks={[{ from, to: from + hide.width }]} />
      <input className="w2-range" type="range" aria-label="Where the silence starts" aria-valuetext={seconds(from)} min={0} max={runs.length - 1} value={at} onChange={(ev) => onAt(Number(ev.target.value))} />
      <p className="w2-pick">
        <PlayButton plain clip={other} name="the recording with the silence">
          Play
        </PlayButton>
        Silent from {seconds(from)} to {seconds(from + hide.width)}
      </p>
      <p className="w2-cap">The model now writes</p>
      <p className="w2-written" role="status" style={{ marginTop: 0 }}>
        <span className="w2-text" style={{ fontSize: 17 }}>
          <Reading text={text} normal={normal} />
        </span>
      </p>
      <p className="w2-cap" style={{ marginTop: 8 }}>
        {text.trim() === normal.trim() ? 'The same as before. The sound around the gap was enough.' : 'New words are red, and a word can also be missing. It guesses from what is left.'}
      </p>
    </Card>
  );
}
