import { useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Neuron, useSweep } from '../../net';
import { num, pct } from '../../ui';
import { BANDS, TESTS, cellSum, convSum, loud, scores, testWeight, type ConvLayer, type ModelMeta, type Run } from './data';
import { PlayButton, Wave, type Clip } from './sound';
import { Chart, Pick, Sum, type Line } from './sound/kit';

export type Part = 'letter' | 'conv' | 'codes' | 'attention' | 'context' | 'ah' | 'dh' | 'prenet' | 'frame' | 'stop' | 'fix' | 'final' | 'wave';
export interface Spot {
  /** The letter a card is about. Null follows the attention. */
  letter: number | null;
  layer: number;
  channel: number;
  unit: number;
  band: number;
  fix: number;
}
const W = 400;
/** Each card sits beside what it explains. */
export const CARD: Record<Part, { x: number; y: number }> = {
  letter: { x: 142, y: 80 },
  conv: { x: 366, y: 80 },
  codes: { x: 436, y: 80 },
  attention: { x: 628, y: 248 },
  context: { x: 700, y: 110 },
  dh: { x: 786, y: 110 },
  ah: { x: 760, y: 296 },
  prenet: { x: 20, y: 70 },
  frame: { x: 286, y: 90 },
  stop: { x: 286, y: 90 },
  fix: { x: 420, y: 150 },
  final: { x: 440, y: 150 },
  wave: { x: 420, y: 330 },
};
const show = (c: string) => (c === ' ' ? 'space' : c);

interface Props {
  part: Part;
  at: { x: number; y: number };
  model: Pack<ModelMeta>;
  run: Run;
  letters: string[];
  t: number;
  spot: Spot & { letter: number };
  pick: (s: Partial<Spot>) => void;
  clip: Clip | null;
  setFrame: (t: number) => void;
  onClose: () => void;
}
export function PartCard(p: Props) {
  switch (p.part) {
    case 'letter':
      return <LetterCard {...p} />;
    case 'conv': {
      const i = Math.max(1, Math.min(3, p.spot.layer));
      return (
        <ConvCard
          {...p}
          title={`Conv ${i}: five letters at a time`}
          layer={p.run.enc[i - 1]}
          row={p.spot.channel}
          where={p.spot.letter}
          place={(k) => (p.letters[k] === undefined ? 'nothing there' : `“${show(p.letters[k])}”`)}
          text={`A filter covers a letter and two letters on each side. For each of them it multiplies all 512 numbers by learned weights and adds them up.`}
          foot={<Pick name="Letter" value={p.spot.letter} count={p.letters.length} onChange={(v) => p.pick({ letter: v })} show={(v) => show(p.letters[v])} />}
        />
      );
    }
    case 'fix': {
      const i = Math.min(3, p.spot.fix);
      return (
        <ConvCard
          {...p}
          title={`Correcting layer ${i + 1}`}
          layer={p.run.post[i]}
          row={p.spot.channel}
          where={p.t}
          place={(k) => (k < 0 || k >= p.run.T ? 'outside the picture' : `frame ${k + 1}`)}
          text={`This filter covers five frames, so it sees a little of the past and of the future. ${i ? 'It adds up all 512 rows of the layer before.' : 'It adds up all 80 pitch bands.'}`}
          foot={<Pick name="Frame" value={p.t} count={p.run.T} onChange={p.setFrame} />}
        />
      );
    }
    case 'codes':
      return <CodesCard {...p} />;
    case 'attention':
      return <AttentionCard {...p} />;
    case 'context':
      return <ContextCard {...p} />;
    case 'ah':
    case 'dh':
      return <MemoryCard {...p} which={p.part} />;
    case 'prenet':
      return <PrenetCard {...p} />;
    case 'frame':
      return <FrameCard {...p} />;
    case 'stop':
      return <StopCard {...p} />;
    case 'final':
      return <FinalCard {...p} />;
    case 'wave':
      return <WaveCard {...p} />;
  }
}

const Say = ({ children }: { children: ReactNode }) => <p className="tc-card-text">{children}</p>;

function LetterCard({ at, model, run, letters, spot, pick, onClose }: Props) {
  const c = letters[spot.letter];
  const row = Array.from({ length: 10 }, (_, k) => run.emb[k * run.L + spot.letter]);
  const same = letters.map((l, i) => [l, i] as const).filter(([l, i]) => l === c && i !== spot.letter).length;
  return (
    <Card {...at} w={W} title="A letter becomes numbers" onClose={onClose}>
      <Say>
        The model knows {model.meta.symbols.length} signs: 26 letters, the space and some marks. “{show(c)}” is number {model.meta.symbols.indexOf(c)}. That number picks one row of a learned table. Capital letters are read as small ones.
      </Say>
      <table className="tc-row">
        <tbody>
          <tr>
            {row.map((v, k) => (
              <td key={k}>{num(v, 2)}</td>
            ))}
          </tr>
        </tbody>
      </table>
      <Say>
        These are 10 of its 512 numbers. {same ? `The same letter comes ${same === 1 ? 'once' : `${same} times`} more in this sentence, with exactly the same row.` : 'This sign comes only once in this sentence.'} The next layers make them different.
      </Say>
      <Pick name="Letter" value={spot.letter} count={letters.length} onChange={(v) => pick({ letter: v })} show={(v) => show(letters[v])} />
    </Card>
  );
}

function ConvCard({ at, title, layer, row, where, place, text, foot, pick, onClose }: Props & { title: string; layer: ConvLayer; row: number; where: number; place: (k: number) => string; text: string; foot: ReactNode }) {
  const s = convSum(layer, row, where);
  const lines: Line[] = [
    ...s.parts.map((v, k) => ({ sign: k ? '+' : '', value: num(v, 3), name: `from ${place(where + k - 2)}` })),
    { sign: '+', value: num(s.bias, 3), name: 'fixed number (bias)' },
    { sign: '=', value: num(s.sum, 3), name: 'sum' },
    { sign: '×', value: num(s.slope, 3), name: 'batch norm: stretch' },
    { sign: '+', value: num(s.shift, 3), name: 'batch norm: shift' },
    { sign: '=', value: num(s.normed, 3), name: 'after batch norm' },
    layer.act === 'relu' ? { sign: 'ReLU', value: num(s.value, 3), name: s.normed < 0 ? 'negative becomes 0' : 'positive stays', result: true } : { sign: 'tanh', value: num(s.value, 3), name: 'squeezed to −1 to 1', result: true },
  ];
  const sweep = useSweep(lines.length, 650, `${title}-${row}-${where}`);
  return (
    <Card {...at} w={W} title={title} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>{text}</Say>
      <Sum lines={lines} at={sweep.at} />
      <Pick name="Drawn number" value={row} count={layer.rows} onChange={(v) => pick({ channel: v })} />
      {foot}
    </Card>
  );
}

function CodesCard({ at, model, run, letters, spot, pick, onClose }: Props) {
  const channel = Math.min(9, spot.channel);
  const id = model.meta.pick.codes[channel];
  const forward = id < 256;
  const data = letters.map((_, j) => run.codes[j * 512 + id]);
  return (
    <Card {...at} w={W} title="Reading both ways" onClose={onClose}>
      <Say>
        One LSTM reads the sentence from the first letter to the last and keeps 256 numbers per letter. A second one reads from the last letter to the first and keeps 256 more. Together they are the 512 numbers of a letter’s final code.
      </Say>
      <p className="tc-card-note">
        Number {id + 1} belongs to the LSTM that reads <b>{forward ? 'forwards →' : '← backwards'}</b>
      </p>
      <Chart series={[{ data, color: 'var(--ink)' }]} w={W - 32} h={90} low={-1} high={1} at={spot.letter} line={{ value: 0, name: '' }} label={`This number for every letter: ${data.map((v) => num(v, 2)).join(', ')}`} />
      <div className="tc-under" aria-hidden="true">
        {letters.map((c, j) => (
          <span key={j} data-on={j === spot.letter || undefined}>
            {c === ' ' ? '␣' : c}
          </span>
        ))}
      </div>
      <Pick name="Drawn number" value={channel} count={10} onChange={(v) => pick({ channel: v })} />
      <Pick name="Letter" value={spot.letter} count={letters.length} onChange={(v) => pick({ letter: v })} show={(v) => `${show(letters[v])}: ${num(data[v], 2)}`} />
      <p className="nx-card-foot">
        How an LSTM keeps and forgets is the subject of the <a href="#/lstm">LSTM explainer</a>.
      </p>
    </Card>
  );
}

function AttentionCard({ at, model, run, letters, t, spot, pick, onClose }: Props) {
  const all = useMemo(() => scores(model, run, t), [model, run, t]);
  const j = spot.letter;
  const { each, place, score } = all[j];
  const [test, setTest] = useState<number | null>(null);
  const strongest = each.reduce((b, v, i) => (Math.abs(v) > Math.abs(each[b]) ? i : b), 0);
  const a = test ?? strongest;
  const q = run.query[t * TESTS + a];
  const l = run.memory[j * TESTS + a];
  const share = run.alpha[t * run.L + j];
  const top = Math.max(...all.map((s) => s.score));
  const sum = all.reduce((s, v) => s + Math.exp(v.score - top), 0);
  const lines: Line[] = [
    { value: num(q, 3), name: 'what the question LSTM asks for' },
    { sign: '+', value: num(l, 3), name: `what the letter “${show(letters[j])}” offers` },
    { sign: '+', value: num(place[a], 3), name: run.lost ? 'where it looked last (the rest is hidden)' : 'where it has looked before' },
    { sign: 'tanh', value: num(Math.tanh(q + l + place[a]), 3), name: 'squeezed to −1 to 1' },
    { sign: '×', value: num(testWeight(model, a), 3), name: 'learned weight of this test' },
    { sign: '=', value: num(each[a], 3), name: `test ${a + 1}` },
    { sign: '+', value: num(score - each[a], 3), name: 'the other 127 tests' },
    { sign: '=', value: num(score, 3), name: `score of “${show(letters[j])}”`, result: true },
  ];
  const sweep = useSweep(lines.length, 750, `${j}-${a}`);
  return (
    <Card {...at} w={W + 20} title={`Attention for “${show(letters[j])}”`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>128 small tests ask: is this the letter to say now? Three things are added in each test.</Say>
      <Sum lines={lines} at={sweep.at} />
      <p className="tc-card-note">
        Softmax: e<sup>{num(score - top, 2)}</sup> ÷ {num(sum, 3)} = <b>{pct(share)}</b> of the attention. {j === all.findIndex((s) => s.score === top) ? 'It has the best score, which counts as 0 here.' : `The best letter is ${num(top - score, 2)} ahead.`}
      </p>
      <Pick name="Letter" value={j} count={letters.length} onChange={(v) => pick({ letter: v })} show={(v) => show(letters[v])} />
      <Pick name="Test" value={a} count={TESTS} onChange={setTest} show={(v) => `${v + 1}`} />
    </Card>
  );
}

function ContextCard({ at, model, run, letters, t, spot, pick, onClose }: Props) {
  const channel = Math.min(9, spot.channel);
  const id = model.meta.pick.codes[channel];
  const each = letters.map((c, j) => ({ c, share: run.alpha[t * run.L + j], code: run.codes[j * 512 + id] }));
  const best = [...each].sort((a, b) => b.share - a.share).slice(0, 4);
  const value = run.contexts[t * 10 + channel];
  const rest = value - best.reduce((s, b) => s + b.share * b.code, 0);
  const lines: Line[] = [
    ...best.map((b, i) => ({ sign: i ? '+' : '', value: num(b.share * b.code, 3), name: `“${show(b.c)}”: ${pct(b.share)} × ${num(b.code, 3)}` })),
    { sign: '+', value: num(rest, 3), name: `the other ${letters.length - 4} letters` },
    { sign: '=', value: num(value, 3), name: 'in the mix', result: true },
  ];
  const sweep = useSweep(lines.length, 800, channel);
  return (
    <Card {...at} w={W} title="Mixing the letters" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>Each letter’s number is multiplied by its share of the attention. Then all are added. This happens for all 512 numbers.</Say>
      <Sum lines={lines} at={sweep.at} />
      <Pick name="Drawn number" value={channel} count={10} onChange={(v) => pick({ channel: v })} />
    </Card>
  );
}

function MemoryCard({ at, run, t, spot, pick, which, onClose }: Props & { which: 'ah' | 'dh' }) {
  const u = spot.unit;
  const s = cellSum(run, which, t, u);
  const [gate, setGate] = useState(0);
  const from = which === 'ah' ? ['the last frame, through the helpers', 'the last mix of letters'] : ['the question LSTM', 'the new mix of letters'];
  const names = ['write', 'keep', 'new idea', 'show'];
  const g = s.gates[gate];
  const lines: Line[] = [
    { value: num(s.before, 3), name: 'old memory' },
    { sign: '×', value: pct(s.forget), name: 'kept' },
    { sign: '+', value: num(s.input * s.idea, 3), name: `new idea ${num(s.idea, 2)} × ${pct(s.input)}` },
    { sign: '=', value: num(s.after, 3), name: 'new memory', result: true },
    { sign: '→', value: num(s.out, 3), name: `sent on: tanh, then ${pct(s.output)} shown` },
  ];
  return (
    <Card {...at} w={W} title={which === 'ah' ? 'The LSTM that asks' : 'The LSTM that speaks'} onClose={onClose}>
      <Say>{which === 'ah' ? 'It decides what to look for next. Its 1,024 numbers become the question for the attention.' : 'It knows how the speech has gone so far. Its 1,024 numbers become the new frame.'}</Say>
      <Sum lines={lines} />
      <Chart series={[{ data: Array.from({ length: run.T }, (_, i) => Math.tanh(run.cells[which].c[i * 10 + u])), color: 'var(--ink)' }]} w={W - 32} h={56} low={-1} high={1} at={t} line={{ value: 0, name: '' }} label="This memory cell over all frames, squeezed to between -1 and 1" />
      <div className="tc-tabs" role="group" aria-label="Which sum to show">
        {names.map((n, i) => (
          <button key={n} type="button" aria-pressed={gate === i} onClick={() => setGate(i)}>
            {n}
          </button>
        ))}
      </div>
      <Sum
        lines={[
          { value: num(g.parts[0], 3), name: `from ${from[0]}` },
          { sign: '+', value: num(g.parts[1], 3), name: `from ${from[1]}` },
          { sign: '+', value: num(g.parts[2], 3), name: 'from its own last output' },
          { sign: '+', value: num(g.parts[3], 3), name: 'bias' },
          { sign: gate === 2 ? 'tanh' : 'σ', value: gate === 2 ? num(s.idea, 3) : pct([s.input, s.forget, 0, s.output][gate]), name: names[gate], result: true },
        ]}
      />
      <Pick name="Memory cell" value={u} count={10} onChange={(v) => pick({ unit: v })} />
    </Card>
  );
}

function PrenetCard({ at, run, t, onClose }: Props) {
  const full = run.pre.subarray(t * 256, t * 256 + 256);
  const after = Float32Array.from(full, (v, i) => (run.heads(t, i) ? v * 2 : 0));
  const active = Array.from(full).filter((v) => v > 0).length;
  const off = Array.from(full).filter((v, i) => v > 0 && !run.heads(t, i)).length;
  const best = Array.from(full, (v, i) => ({ v, i }))
    .sort((a, b) => b.v - a.v)
    .slice(0, 5);
  const top = Math.max(...best.map((b) => b.v), 0.01) * 2;
  return (
    <Card {...at} w={W} title="Half is switched off by chance" onClose={onClose}>
      <Say>
        The last frame passes two small layers of 256 helper numbers. After each, a coin is flipped for every number. Heads: it is doubled. Tails: it becomes 0.
      </Say>
      <div className="tc-coins">
        <figure>
          <span>
            <Neuron x={0} y={0} size={140} data={full} rows={16} cols={16} limit={top} label="Before the coins" />
          </span>
          <figcaption>before</figcaption>
        </figure>
        <figure>
          <span>
            <Neuron x={0} y={0} size={140} data={after} rows={16} cols={16} limit={top} label="After the coins" />
          </span>
          <figcaption>after</figcaption>
        </figure>
      </div>
      <p className="tc-card-note">
        At this frame {active} of 256 are above 0, and <b>{off}</b> of those were switched off.
      </p>
      <Sum lines={best.map((b) => ({ value: num(b.v, 3), name: run.heads(t, b.i) ? `× 2 = ${num(b.v * 2, 3)}` : '× 0 = 0, switched off' }))} />
      <p className="nx-card-foot">Most networks do this only while they learn. Tacotron2 also does it while it speaks.</p>
    </Card>
  );
}

function FrameCard({ at, run, t, spot, pick, setFrame, onClose }: Props) {
  const b = spot.band;
  const o = t * BANDS + b;
  const lines: Line[] = [
    { value: num(run.mdec[o], 3), name: 'from the 1,024 numbers of the speech LSTM' },
    { sign: '+', value: num(run.mctx[o], 3), name: 'from the 512 numbers of the mix' },
    { sign: '+', value: num(run.bias[b], 3), name: 'bias' },
    { sign: '=', value: num(run.draft[o], 3), name: 'strength of this band', result: true },
  ];
  const sweep = useSweep(lines.length, 800, b);
  return (
    <Card {...at} w={W} title="One frame: 80 pitch bands" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>Band 1 is the lowest pitch and band 80 the highest. Each band gets its own weighted sum.</Say>
      <Sum lines={lines} at={sweep.at} />
      <p className="tc-card-note">
        The number is a natural logarithm, so −11.5 is silence. Drawn as loudness from 0 to 1 this is <b>{num(loud(run.draft[o]), 2)}</b>.
      </p>
      <Chart series={[{ data: Array.from({ length: BANDS }, (_, i) => loud(run.draft[t * BANDS + i])), color: 'var(--pos)' }]} w={W - 32} h={70} low={0} high={1} at={b} label="Loudness of all 80 bands in this frame" />
      <div className="tc-ends">
        <span>low pitch</span>
        <span>high pitch</span>
      </div>
      <Pick name="Pitch" value={b} count={BANDS} onChange={(v) => pick({ band: v })} show={(v) => `band ${v + 1}`} />
      <Pick name="Frame" value={t} count={run.T} onChange={setFrame} />
    </Card>
  );
}

function StopCard({ at, model, run, t, setFrame, onClose }: Props) {
  const [d, c] = [run.gate[t * 2], run.gate[t * 2 + 1]];
  const p = run.stop[t];
  const lines: Line[] = [
    { value: num(d, 3), name: 'from the speech LSTM' },
    { sign: '+', value: num(c, 3), name: 'from the mix' },
    { sign: '+', value: num(model.meta.gateBias, 3), name: 'bias' },
    { sign: '=', value: num(d + c + model.meta.gateBias, 3), name: 'score' },
    { sign: 'σ', value: pct(p), name: 'chance that the sentence is over', result: true },
  ];
  const sweep = useSweep(lines.length, 800, 0);
  return (
    <Card {...at} w={W} title="Stop, or one more frame?" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>Speech has no fixed length, so the model must decide for itself when it is done.</Say>
      <Sum lines={lines} at={sweep.at} />
      <p className="tc-card-note">
        {p > 0.5 ? (
          <>
            More than 50%: <b>stop</b>. This is the last frame.
          </>
        ) : (
          <>
            Not more than 50%: <b>go on</b>.
          </>
        )}
      </p>
      <Chart series={[{ data: run.stop, color: 'var(--share)' }]} w={W - 32} h={80} low={0} high={1} at={t} line={{ value: 0.5, name: '50%' }} label="Chance to stop over all frames" />
      <Pick name="Frame" value={t} count={run.T} onChange={setFrame} />
    </Card>
  );
}

function FinalCard({ at, model, run, t, spot, pick, setFrame, onClose }: Props) {
  const { bands } = model.meta;
  const row = bands.reduce((b, v, i) => (Math.abs(v - spot.band) < Math.abs(bands[b] - spot.band) ? i : b), 0);
  const band = bands[row];
  const s = convSum(run.post[4], row, t);
  const o = t * BANDS + band;
  const name = (k: number) => (k < 0 || k >= run.T ? 'outside the picture' : `frame ${k + 1}`);
  const lines: Line[] = [
    ...s.parts.map((v, k) => ({ sign: k ? '+' : '', value: num(v, 3), name: `from ${name(t + k - 2)}, layer 4` })),
    { sign: '+', value: num(s.bias, 3), name: 'bias' },
    { sign: '×', value: num(s.slope, 3), name: `batch norm, then ${num(s.shift, 3)} added` },
    { sign: '=', value: num(s.value, 3), name: 'correction' },
    { sign: '+', value: num(run.draft[o], 3), name: 'first draft' },
    { sign: '=', value: num(run.final[o], 3), name: 'final strength', result: true },
  ];
  const sweep = useSweep(lines.length, 700, `${row}-${t}`);
  let size = 0;
  for (const v of run.change) size += Math.abs(v) / run.change.length;
  return (
    <Card {...at} w={W + 20} title="First draft + correction" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <Say>
        The fifth layer writes a correction for every band and frame. It is added to the draft, as in a <a href="#/resnet">ResNet shortcut</a>.
      </Say>
      <Sum lines={lines} at={sweep.at} />
      <p className="tc-card-note">Over this whole picture the average correction is {num(size, 2)}.</p>
      <Pick name="Pitch" value={row} count={bands.length} onChange={(v) => pick({ band: bands[v] })} show={(v) => `band ${bands[v] + 1}`} />
      <Pick name="Frame" value={t} count={run.T} onChange={setFrame} />
    </Card>
  );
}

function WaveCard({ at, model, run, t, clip, setFrame, onClose }: Props) {
  const { hop, rate } = model.meta;
  const from = (t * hop) / rate;
  const to = ((t + 1) * hop) / rate;
  return (
    <Card {...at} w={W} title="From picture to sound" onClose={onClose}>
      <Say>
        Tacotron2 stops at the picture. A second network, WaveRNN, writes the wave. This one frame becomes {hop} samples:
      </Say>
      {clip && <Wave data={clip.sound.channels[0]} rate={rate} from={from} to={to} w={W - 32} h={110} label={`The ${hop} samples of frame ${t + 1}`} />}
      <div className="tc-ends">
        <span>{num(from, 3)} s</span>
        <span>{num(to, 3)} s</span>
      </div>
      <Pick name="Frame" value={t} count={run.T} onChange={setFrame} />
      <div className="tc-play">
        <PlayButton clip={clip} name="the sentence">
          Play the sentence
        </PlayButton>
        <a href="#/wavernn">See how WaveRNN does it</a>
      </div>
    </Card>
  );
}
