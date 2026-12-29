import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { topK } from '../../engine/math';
import { Card, useSweep } from '../../net';
import { Grid, maxAbs, num, pct } from '../../ui';
import { Wave } from '../tacotron2/sound';
import { Pager, Picks, Terms } from '../wav2vec2/kit';
import { Reading, seconds } from '../wav2vec2/Cards';
import { readScores, turn } from '../wav2vec2/ctc';
import { LAST, ROWS, convSum, letterName, letterSign, raw, reach, views, type Meta } from './data';

const whole = (n: number) => n.toLocaleString('en');
const big = (n: number) => (n > 1e5 ? n.toExponential(3) : num(n, 1));
const across = (parts: Float32Array[]) => {
  const k = parts[0].length;
  const out = new Float32Array(k * parts.length);
  parts.forEach((p, r) => out.set(p, r * k));
  return out;
};

/** One convolution: a window over the layer before. */
export function ConvCard({ x, y, m, model, clip, sound, layer, row, step, onRow, onClose }: { x: number; y: number; m: Meta; model: Pack<Meta>; clip: Pack<unknown>; sound: Float32Array; layer: number; row: number; step: number; onRow: (r: number) => void; onClose: () => void }) {
  const line = raw(clip, layer, row);
  const [a, b] = reach(m, layer, step);
  // Start the walk a little before the strongest answer in the part this letter depends on.
  const home = useMemo(() => {
    let top = Math.max(0, a);
    for (let i = top; i < Math.min(line.length, b); i++) if (line[i] > line[top]) top = i;
    return Math.max(0, Math.min(line.length - 24, top - 4));
  }, [line, a, b]);
  const sweep = useSweep(24, 460, `${layer}-${home}`);
  const s = convSum(m, model, clip, sound, layer, row, home + sweep.at);
  const values = across(s.parts.map((p) => p.values));
  const weights = across(s.parts.map((p) => p.weights));
  const see = views(m)[layer].sees / m.rate;
  const from = Math.max(0, (home * m.strides[0] - m.pads[0]) / m.rate);
  return (
    <Card
      x={x}
      y={y}
      w={560}
      title={`Layer ${layer + 1}, channel ${m.keep[layer][row]}`}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={
        layer
          ? `The window covers ${s.k} ${s.k === 1 ? 'moment' : 'moments'} of the layer before${m.strides[layer] > 1 ? ' and moves 2 at a time, so the row gets half as long' : ''}. One value here has heard ${seconds(see)} of sound.`
          : 'The window covers 250 samples, about 16 ms, and moves 160 samples at a time. These 250 weights were learned, nobody chose the pitches.'
      }
    >
      <p className="w2-pick">
        <Pager plain name="Channel" text={`Channel ${m.keep[layer][row]} (one of ${whole(m.widths[layer])})`} value={row} count={ROWS} onChange={onRow} />
      </p>
      {layer === 0 ? (
        <>
          <p className="w2-cap">The sound</p>
          <Wave data={sound} rate={m.rate} w={528} h={64} from={from} to={from + (24 * 160 + 250) / m.rate} label="A quarter of a second of the recording" marks={[{ from: Math.max(0, s.from) / m.rate, to: (s.from + s.k) / m.rate }]} />
          <p className="w2-cap" style={{ marginTop: 8 }}>
            The 250 samples in the window
          </p>
          <Wave data={s.parts[0].values} rate={250} w={528} h={50} label="The samples in the window" />
          <p className="w2-cap" style={{ marginTop: 8 }}>
            × the 250 weights of this channel
          </p>
          <Wave data={s.parts[0].weights} rate={250} w={528} h={50} label="The weights, drawn as a wave" />
          <p className="w2-calc">
            250 products added = {num(s.drawn, 3)}, bias {num(s.rest, 3)}, together {num(s.raw, 3)}
            <br />
            ReLU, below 0 becomes 0 = <mark>{num(s.out, 3)}</mark>
          </p>
        </>
      ) : (
        <>
          {s.k < 10 ? (
            <div className="w2-two">
              <div>
                <h3>
                  Ten channels before, {s.k} {s.k === 1 ? 'moment' : 'moments'}
                </h3>
                <Grid data={turn(values, ROWS, s.k)} rows={s.k} cols={ROWS} limit={maxAbs(values) || 1} label="The values in the window, one row per moment" />
              </div>
              <div>
                <h3>× weights</h3>
                <Grid data={turn(weights, ROWS, s.k)} rows={s.k} cols={ROWS} scale="weight" label="The weights of these ten channels, one row per moment" />
              </div>
            </div>
          ) : (
            <>
              <p className="w2-cap">Ten channels before, {s.k} moments</p>
              <Grid data={values} rows={ROWS} cols={s.k} limit={maxAbs(values) || 1} label="The values in the window, one row per channel" />
              <p className="w2-cap" style={{ marginTop: 6 }}>
                × the weights for these ten channels
              </p>
              <Grid data={weights} rows={ROWS} cols={s.k} scale="weight" label="The weights, one row per channel" />
            </>
          )}
          <p className="w2-calc">
            these ten channels add {num(s.drawn, 3)}
            <br />
            the other {whole(m.widths[layer - 1] - ROWS)} channels and the bias add {num(s.rest, 3)}
            <br />
            together {num(s.raw, 3)}, then ReLU = <mark>{num(s.out, 3)}</mark>
          </p>
        </>
      )}
      <p className="w2-cap" style={{ marginTop: 8 }}>
        The new row, one value for every stop of the window
      </p>
      <Grid data={line.slice(home, home + 24).map((v) => Math.max(0, v))} rows={1} cols={24} label="Twenty-four values of this channel" selected={{ row: 0, col: sweep.at }} onSelect={(c) => sweep.set(c.col)} />
    </Card>
  );
}

/** The sum behind the view: every layer adds (window - 1) x jump. */
export function ViewCard({ x, y, m, layer, onLayer, onClose }: { x: number; y: number; m: Meta; layer: number; onLayer: (l: number) => void; onClose: () => void }) {
  const v = views(m);
  const s = v[layer];
  const ms = (n: number) => (n / m.rate < 0.1 ? `${num((n / m.rate) * 1000, 1)} ms` : seconds(n / m.rate));
  return (
    <Card x={x} y={y} w={560} title="How the view grows" onClose={onClose} foot="A jump is how far the sound moves when the layer before moves by one. Layers 1 and 2 skip ahead, so every later window reaches much further.">
      <table className="wl-grow">
        <thead>
          <tr>
            <th scope="col">Layer</th>
            <th scope="col">Window</th>
            <th scope="col">Jump</th>
            <th scope="col">Has heard</th>
            <td />
          </tr>
        </thead>
        <tbody>
          {v.map((l, i) => (
            <tr key={i} style={i === layer ? { fontWeight: 700 } : undefined}>
              <th scope="row">
                <button type="button" className="xp-link" onClick={() => onLayer(i)} aria-pressed={i === layer}>
                  {i + 1}
                </button>
              </th>
              <td>{l.kernel}</td>
              <td>{l.before === 1 ? '1 sample' : `${l.before} samples`}</td>
              <td>{ms(l.sees)}</td>
              <td>
                <i style={{ width: `${(l.sees / v[LAST].sees) * 100}%` }} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="w2-calc">
        layer {layer + 1}: {whole(s.sees - s.adds)} + ({s.kernel} − 1) × {s.before} = {whole(s.sees)} samples
        <br />
        {whole(s.sees)} ÷ {whole(m.rate)} = <mark>{ms(s.sees)}</mark>
      </p>
    </Card>
  );
}

/** One step at the end: scores, never below 0, and shares. */
export function LetterCard({ x, y, m, clip, step, onStep, onClose }: { x: number; y: number; m: Meta; clip: Pack<unknown>; step: number; onStep: (s: number) => void; onClose: () => void }) {
  const L = m.chars.length;
  const row = clip.get('last').data.subarray(step * L, (step + 1) * L);
  const scores = useMemo(() => row.map((v) => Math.max(0, v)), [row]);
  const { shares } = useMemo(() => readScores(scores, L), [scores, L]);
  const top = topK(shares, 5);
  const [chosen, setChosen] = useState<number | null>(null);
  const letter = chosen ?? top[0].index;
  const total = scores.reduce((a, v) => a + Math.exp(v), 0);
  return (
    <Card x={x} y={y} w={560} title={`Which letter at ${seconds(step * 0.02 + 0.005)}?`} onClose={onClose} foot="The model has a ReLU even after its last layer. So a score is never below 0, and every letter keeps a tiny share. The blank means “nothing new”.">
      <p className="w2-pick">
        <Pager plain name="Step" value={step} count={clip.get('last').shape[0]} onChange={onStep} />
      </p>
      <div className="w2-two">
        <div>
          <h3>Best five answers</h3>
          <Picks label="Letters" value={letter} onPick={setChosen} items={top.map((o) => ({ id: o.index, name: letterSign(m.chars[o.index]), share: o.value }))} />
        </div>
        <div>
          <h3>“{letterName(m.chars[letter])}”</h3>
          <Terms
            label={`The score for ${letterName(m.chars[letter])}`}
            terms={[
              { name: 'Added up', value: row[letter] },
              { name: 'After ReLU', value: scores[letter], strong: true },
            ]}
          />
          <p className="w2-calc">
            e^{num(scores[letter])} = {big(Math.exp(scores[letter]))}
            <br />÷ {big(total)}, all {L} added
            <br />= <mark>{pct(shares[letter])}</mark>
          </p>
        </div>
      </div>
    </Card>
  );
}

/** The experiment: every step hears only a small part of the sound around it. */
export function NearCard({ x, y, m, id, near, onNear, onClose }: { x: number; y: number; m: Meta; id: string; near: number; onNear: (n: number) => void; onClose: () => void }) {
  const k = m.clips.find((c) => c.id === id)!;
  const said = k.said.split(' ');
  const texts = [...k.near, k.text];
  const name = (i: number) => (i < m.radii.length ? `${m.radii[i].toFixed(2)} s to each side` : 'Its whole view');
  const got = (t: string) => new Set(t.split(' '));
  return (
    <Card x={x} y={y} w={560} title="Let every letter hear less" onClose={onClose} foot="For every step we made all sound further away silent and ran the whole model again. Then we put the answers of all steps together. In training it always heard everything, so the sudden silence is new to it too.">
      <p className="w2-pick">
        <Pager plain name="How far" text={name(near)} value={near} count={texts.length} onChange={onNear} />
      </p>
      <p className="w2-cap">The model now writes</p>
      <p className="w2-written" role="status" style={{ marginTop: 0, fontSize: 16, whiteSpace: 'normal' }}>
        <span className="w2-text" style={{ fontSize: 16, whiteSpace: 'normal' }}>
          {texts[near] ? <Reading text={texts[near]} normal={k.said} /> : 'nothing'}
        </span>
      </p>
      <table className="wl-grow" style={{ marginTop: 8 }}>
        <thead>
          <tr>
            <th scope="col">Hears</th>
            <th scope="col">Words that were said</th>
            <td />
          </tr>
        </thead>
        <tbody>
          {texts.map((t, i) => {
            const n = said.filter((w) => got(t).has(w)).length;
            return (
              <tr key={i} style={i === near ? { fontWeight: 700 } : undefined}>
                <th scope="row">
                  <button type="button" className="xp-link" onClick={() => onNear(i)} aria-pressed={i === near}>
                    {name(i)}
                  </button>
                </th>
                <td>
                  {n} of {said.length}
                </td>
                <td>
                  <i style={{ width: `${(n / said.length) * 100}%` }} />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </Card>
  );
}
