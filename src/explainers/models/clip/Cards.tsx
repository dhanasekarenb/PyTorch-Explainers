import { useMemo, useState } from 'react';
import { softmax } from '../../engine/math';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { maxAbs, num, pct } from '../../ui';
import { Mark, Pic, Shown, usePaint, whole } from '../unet/parts';
import { HEADS, SIZE, STATE, clean, degrees, dot, look, lookAll, pairLoss, part, readPatch, toArrow, type Arrow, type Meta, type Tower } from './model';
import { Shot } from './parts';

interface Base {
  x: number;
  y: number;
  pack: Pack<Meta>;
  onClose: () => void;
}
const COLOURS = ['red', 'green', 'blue'];

/** One patch times one filter. */
export function PatchCard({ x, y, pack, photo, k, onClose }: Base & { photo: number; k: number }) {
  const sweep = useSweep(49, 900, `${photo}-${k}`);
  const place = (sweep.at + 24) % 49;
  const [row, col] = [Math.floor(place / 7), place % 7];
  const [colour, setColour] = useState(0);
  const parts = useMemo(() => readPatch(pack, photo, k, row, col), [pack, photo, k, row, col]);
  const map = part(pack, 'patch', photo, k);
  const now = parts[colour];
  return (
    <Card x={x} y={y} w={600} title="Cut the photo into patches" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`The photo becomes 7 × 7 patches of 32 × 32 pixels. Each of 768 filters gives one number per patch, so every patch becomes a list of 768 numbers. This is filter ${pack.meta.drawn[k]}. Then each patch gets the numbers of its place added.`}>
      <div className="un-row">
        <Shown name="the photo" note={`patch ${place + 1} of 49`}>
          <Shot pack={pack} i={photo} size={140}>
            <Mark row={row} col={col} rows={7} cols={7} />
          </Shot>
        </Shown>
        <Shown name={`patch, ${COLOURS[colour]}`} note="32 × 32 values">
          <Pic data={now.values} rows={32} cols={32} size={112} label="Patch values" />
        </Shown>
        <span>×</span>
        <Shown name="filter" note="32 × 32 weights">
          <Pic data={now.weights} rows={32} cols={32} size={112} scale="weight" label="Filter weights" />
        </Shown>
        <Shown name="result" note="7 × 7">
          <Pic data={map} rows={7} cols={7} size={98} at={{ row, col }} onCell={(c) => sweep.set((c.row * 7 + c.col + 25) % 49)} label="Result" />
        </Shown>
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Colour</th>
            <th scope="col">1,024 products add</th>
          </tr>
        </thead>
        <tbody>
          {parts.map((q, i) => (
            <tr key={i}>
              <td>
                <button type="button" aria-pressed={i === colour} onClick={() => setColour(i)}>
                  {COLOURS[i]}
                </button>
              </td>
              <td>{num(q.adds, 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td>Sum</td>
            <td>{num(parts.reduce((t, q) => t + q.adds, 0), 3)}</td>
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

/** Words become numbers: a row of a table, plus the numbers of the place. */
export function WordCard({ x, y, pack, text, at, onClose }: Base & { text: number; at: number }) {
  const m = pack.meta;
  const word = part(pack, 'words', text, at);
  const place = part(pack, 'places', at);
  const sum = word.map((v, i) => v + place[i]);
  const limit = maxAbs(sum);
  const strip = (name: string, data: Float32Array) => (
    <div className="cl-strip">
      <span>{name}</span>
      <Pic data={data} rows={1} cols={24} size={400} limit={limit} label={name} />
    </div>
  );
  return (
    <Card x={x} y={y} w={600} title="Words become numbers" onClose={onClose} foot="Each list has 512 numbers; the first 24 are drawn. Both tables were learned. Long or rare words are cut into several pieces, but these sentences have only whole words.">
      <p>
        The piece “{clean(m.tokens[text][at])}” has number {whole(m.ids[text][at])} in a list of {whole(m.vocab)} pieces. That row of a big table is its list of numbers.
        It is piece {at + 1} of the sentence, so the numbers of place {at + 1} are added.
      </p>
      {strip('the piece', word)}
      {strip(`+ place ${at + 1}`, place)}
      {strip('= together', sum)}
      <p className="un-eq">
        {num(word[0], 4)} {place[0] < 0 ? '−' : '+'} {num(Math.abs(place[0]), 4)} = <b>{num(sum[0], 4)}</b>
      </p>
    </Card>
  );
}

/** Attention of the place that ends up as the arrow. */
export function LookCard({ x, y, pack, tower, which, layer, onLayer, onClose }: Base & { tower: Tower; which: number; layer: number; onLayer: (l: number) => void }) {
  const [head, setHead] = useState(-1);
  const photo = tower === 'photo';
  const one = head >= 0 ? look(pack, tower, which, layer, head) : null;
  const shares = one ? one.shares : lookAll(pack, tower, which, layer);
  const names = photo ? (i: number) => (i ? `patch ${i} (row ${Math.floor((i - 1) / 7) + 1}, column ${((i - 1) % 7) + 1})` : 'the summary itself') : (i: number) => clean(pack.meta.tokens[which][i]);
  const order = Array.from(shares.keys()).sort((a, b) => shares[b] - shares[a]);
  const top = photo ? order.slice(0, 5) : Array.from(shares.keys());
  const rest = photo ? order.slice(5) : [];
  const total = one ? one.scores.reduce((t, v) => t + Math.exp(v), 0) : 0;
  const paint = usePaint();
  return (
    <Card
      x={x}
      y={y}
      w={600}
      title={photo ? `Where does the summary look? Layer ${layer + 1}` : `What does the end mark read? Layer ${layer + 1}`}
      onClose={onClose}
      foot={photo ? 'Before the first layer, one extra list is added to the 49 patches: the summary. In every layer it collects from the patches. At the end, only the summary is used.' : 'Each word may read only itself and the words before it. The end mark comes last, so it can read the whole sentence. At the end, only the end mark is used.'}
    >
      <div className="cl-pick">
        <label>
          Layer{' '}
          <select value={layer} onChange={(ev) => onLayer(Number(ev.target.value))}>
            {Array.from({ length: 12 }, (_, i) => (
              <option key={i} value={i}>
                {i + 1}
              </option>
            ))}
          </select>
        </label>
        <label>
          Head{' '}
          <select value={head} onChange={(ev) => setHead(Number(ev.target.value))}>
            <option value={-1}>average of all {HEADS[tower]}</option>
            {Array.from({ length: HEADS[tower] }, (_, i) => (
              <option key={i} value={i}>
                {i + 1}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="cl-look">
        {photo && (
          <Shot pack={pack} i={which} size={196}>
            {Array.from({ length: 49 }, (_, i) => (
              <i key={i} style={{ left: `${((i % 7) / 7) * 100}%`, top: `${(Math.floor(i / 7) / 7) * 100}%`, opacity: 0.88 * (1 - Math.sqrt(shares[i + 1] / Math.max(...shares.slice(1)))) }} />
            ))}
          </Shot>
        )}
        <table className="un-table">
          <thead>
            <tr>
              <th scope="col">Place</th>
              {one && <th scope="col">Score</th>}
              {one && <th scope="col">e^score</th>}
              <th scope="col">Share</th>
            </tr>
          </thead>
          <tbody>
            {top.map((i) => (
              <tr key={i}>
                <td className="cl-plain">{names(i)}</td>
                {one && <td>{num(one.scores[i], 3)}</td>}
                {one && <td>{num(Math.exp(one.scores[i]), 3)}</td>}
                <td>
                  <span className="cl-share" style={paint(shares[i], 'share')}>
                    {pct(shares[i])}
                  </span>
                </td>
              </tr>
            ))}
            {rest.length > 0 && (
              <tr>
                <td className="cl-plain">the other {rest.length}</td>
                {one && <td />}
                {one && <td>{num(rest.reduce((t, i) => t + Math.exp(one.scores[i]), 0), 3)}</td>}
                <td>{pct(rest.reduce((t, i) => t + shares[i], 0))}</td>
              </tr>
            )}
            <tr data-sum="">
              <td className="cl-plain">Together</td>
              {one && <td />}
              {one && <td>{num(total, 3)}</td>}
              <td>100%</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="cl-gap">
        {one ? 'Share = e^score ÷ the sum of all. ' : 'Choose one head to see its scores. '}
        How a score is made, question times key, is on the <a href="#/transformer">Transformer</a> page.
      </p>
    </Card>
  );
}

/** One of the 512 numbers of an arrow. */
export function ArrowCard({ x, y, pack, tower, a, onClose }: Base & { tower: Tower; a: Arrow }) {
  const best = useMemo(() => a.arrow.reduce((b, v, i) => (Math.abs(v) > Math.abs(a.arrow[b]) ? i : b), 0), [a]);
  const [own, setOwn] = useState<number | null>(null);
  const o = own ?? best;
  const n = STATE[tower];
  const w = pack.get(`${tower}.project`).data.slice(o * n, (o + 1) * n);
  const adds = a.state.map((v, i) => v * w[i]);
  const order = Array.from(adds.keys()).sort((p, q) => Math.abs(adds[q]) - Math.abs(adds[p]));
  const rows = n / 32;
  return (
    <Card x={x} y={y} w={620} title={tower === 'photo' ? 'The photo becomes an arrow' : 'The sentence becomes an arrow'} onClose={onClose} foot="An arrow here is a list of 512 numbers. Dividing by the length makes every arrow equally long, so only its direction counts. Both towers end with 512 numbers. That is why a photo and a sentence can be compared.">
      <div className="un-row">
        <Shown name={tower === 'photo' ? 'the summary' : 'the end mark'} note={`${n} numbers`}>
          <Pic data={a.state} rows={rows} cols={32} size={170} label="Last state" />
        </Shown>
        <span>×</span>
        <Shown name={`weights for number ${o}`} note={`${n} weights`}>
          <Pic data={w} rows={rows} cols={32} size={170} scale="weight" label="Weights" />
        </Shown>
        <Shown name="the arrow" note={`number ${o} of 512`}>
          <Pic data={a.arrow} rows={16} cols={32} size={170} at={{ row: Math.floor(o / 32), col: o % 32 }} onCell={(c) => setOwn(c.row * 32 + c.col)} label="The arrow's 512 numbers" />
        </Shown>
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Strongest products</th>
            <th scope="col">What it adds</th>
          </tr>
        </thead>
        <tbody>
          {order.slice(0, 3).map((i) => (
            <tr key={i}>
              <td>
                {num(a.state[i], 3)} × {num(w[i], 4)}
              </td>
              <td>{num(adds[i], 4)}</td>
            </tr>
          ))}
          <tr>
            <td>the other {n - 3}</td>
            <td>{num(order.slice(3).reduce((t, i) => t + adds[i], 0), 4)}</td>
          </tr>
          <tr data-sum="">
            <td>Sum</td>
            <td>{num(a.raw[o], 4)}</td>
          </tr>
        </tbody>
      </table>
      <p className="un-eq">
        {num(a.raw[o], 4)} ÷ length {num(a.length, 3)} = <b>{num(a.arrow[o], 4)}</b>
      </p>
    </Card>
  );
}

/** Two arrows, one similarity. */
export function PairCard({ x, y, pack, photo, text, a, b, onClose }: Base & { photo: number; text: number; a: Float32Array; b: Float32Array }) {
  const adds = a.map((v, i) => v * b[i]);
  const best = adds.reduce((t, v, i) => (Math.abs(v) > Math.abs(adds[t]) ? i : t), 0);
  const [own, setOwn] = useState<number | null>(null);
  const o = own ?? best;
  const cell = { row: Math.floor(o / 32), col: o % 32 };
  const pick = (c: { row: number; col: number }) => setOwn(c.row * 32 + c.col);
  const plus = adds.reduce((t, v) => t + Math.max(0, v), 0);
  const minus = adds.reduce((t, v) => t + Math.min(0, v), 0);
  const sim = plus + minus;
  return (
    <Card x={x} y={y} w={640} title="Do the two arrows point the same way?" onClose={onClose} foot="The same direction gives 1, a right angle gives 0. Because both arrows have length 1, this sum is also the cosine of the angle between them.">
      <div className="un-row">
        <Shot pack={pack} i={photo} size={64} />
        <span>and “{pack.meta.sentences[text]}”</span>
      </div>
      <div className="un-row" style={{ marginTop: 10 }}>
        <Shown name="photo arrow" note={num(a[o], 4)}>
          <Pic data={a} rows={16} cols={32} size={180} limit={0.12} at={cell} onCell={pick} label="Photo arrow" />
        </Shown>
        <span>×</span>
        <Shown name="sentence arrow" note={num(b[o], 4)}>
          <Pic data={b} rows={16} cols={32} size={180} limit={0.12} at={cell} onCell={pick} label="Sentence arrow" />
        </Shown>
        <span>=</span>
        <Shown name="products" note={num(adds[o], 5)}>
          <Pic data={adds} rows={16} cols={32} size={180} at={cell} onCell={pick} label="Products" />
        </Shown>
      </div>
      <table className="un-table">
        <tbody>
          <tr>
            <td className="cl-plain">All positive products</td>
            <td>{num(plus, 4)}</td>
          </tr>
          <tr>
            <td className="cl-plain">All negative products</td>
            <td>{num(minus, 4)}</td>
          </tr>
          <tr data-sum="">
            <td className="cl-plain">Similarity: the sum of all {SIZE}</td>
            <td>{num(sim, 4)}</td>
          </tr>
        </tbody>
      </table>
      <p className="un-eq">
        angle = arccos({num(sim, 4)}) = <b>{num(degrees(sim), 1)}°</b>
      </p>
    </Card>
  );
}

/** Similarities × scale, then softmax over the sentences. */
export function ShareCard({ x, y, pack, photo, sims, scale, onScale, onClose }: Base & { photo: number; sims: number[]; scale: number; onScale: (v: number) => void }) {
  const m = pack.meta;
  const shares = softmax(sims.map((v) => v * scale));
  const paint = usePaint();
  return (
    <Card x={x} y={y} w={640} title="Which sentence fits best?" onClose={onClose} foot={`Softmax: e^(similarity × factor), divided by the sum of all. The factor is learned; training was not allowed to push it above 100, and it ended there. The shares only compare these ${sims.length} sentences. If none of them fits, one still wins.`}>
      <div className="cl-scale">
        <Shot pack={pack} i={photo} size={72} />
        <label>
          Factor <output>{Math.round(scale)}</output>
          {Math.round(scale) === Math.round(m.scale) && ' (the trained one)'}
          <input type="range" min={1} max={100} value={Math.round(scale)} onChange={(ev) => onScale(Number(ev.target.value))} />
        </label>
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Sentence</th>
            <th scope="col">Similarity</th>
            <th scope="col">× {Math.round(scale)}</th>
            <th scope="col">Share</th>
          </tr>
        </thead>
        <tbody>
          {sims.map((v, i) => (
            <tr key={i}>
              <td className="cl-plain">{m.sentences[i]}</td>
              <td>{num(v, 3)}</td>
              <td>{num(v * scale, 2)}</td>
              <td>
                <span className="cl-share" style={paint(shares[i], 'share')}>
                  {pct(shares[i])}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

/** How CLIP learned, shown with our six pairs. */
export function LearnCard({ x, y, pack, sim, onClose }: Base & { sim: number[][] }) {
  const six = sim.map((r) => r.slice(0, 6));
  const loss = pairLoss(six, pack.meta.scale);
  const paint = usePaint();
  return (
    <Card x={x} y={y} w={620} title="How did it learn this?" onClose={onClose} foot="CLIP was trained by OpenAI on 400 million pictures with their texts from the internet, in batches of 32,768 pairs. We show the same calculation with six pairs. Nothing is trained on this page.">
      <p>Take a batch of photos with their own sentences. Compare all with all. The diagonal should win, in every row and in every column.</p>
      <table className="cl-learn">
        <thead>
          <tr>
            <td />
            {six.map((_, i) => (
              <th key={i} scope="col">
                {'ABCDEF'[i]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {six.map((r, i) => (
            <tr key={i}>
              <th scope="row">
                <Shot pack={pack} i={i} size={34} />
              </th>
              {r.map((v, j) => (
                <td key={j} data-own={i === j || undefined} style={paint(v / 0.35, 'signed')}>
                  {num(v * pack.meta.scale, 1)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="cl-letters">
        {six.map((_, i) => (
          <span key={i}>
            <b>{'ABCDEF'[i]}</b> {pack.meta.sentences[i]}
          </span>
        ))}
      </p>
      <p>
        Similarities × 100. For each row: softmax, then −log of the share on the diagonal. The average is {loss.photos.toFixed(6)}. The same for the columns:{' '}
        {loss.texts.toFixed(6)}. Their mean is the loss: <b>{((loss.photos + loss.texts) / 2).toFixed(6)}</b>. That is almost 0, because these six pairs are easy to tell apart.
      </p>
    </Card>
  );
}

/** The experiment: the same words in another order. */
export function ShuffleCard({ x, y, pack, photo, arrows, onPhoto, onClose }: Base & { photo: number; arrows: Float32Array[]; onPhoto: (i: number) => void }) {
  const m = pack.meta;
  const sims = useMemo(() => m.mixed[photo].map((_, t) => {
    const s = toArrow(pack, 'text', part(pack, 'mixed.state', photo * m.tries + t)).arrow;
    return arrows.map((a) => dot(a, s));
  }), [pack, m, photo, arrows]);
  const [at, setAt] = useState(0);
  const e = m.shuffle[photo];
  const kept = m.shuffle.reduce((t, r) => t + r.kept, 0);
  const px = (v: number) => 20 + (v / 0.35) * 560;
  return (
    <Card x={x} y={y} w={660} title="Does CLIP read the order of the words?" onClose={onClose} foot={`Real runs in PyTorch: ${m.tries} random orders for each of the six sentences. Your browser does the last step again from the recorded end marks.`}>
      <div className="cl-pick">
        <label>
          Sentence for{' '}
          <select value={photo} onChange={(ev) => (onPhoto(Number(ev.target.value)), setAt(0))}>
            {m.photos.map((p, i) => (
              <option key={p} value={i}>
                {p}
              </option>
            ))}
          </select>
        </label>
        <button type="button" className="xp-btn" onClick={() => setAt((at + 1) % m.tries)}>
          Another order
        </button>
      </div>
      <div className="cl-orders">
        <Shot pack={pack} i={photo} size={78} />
        <div>
          <p>
            “{m.sentences[photo]}” <b>{num(e.normal, 3)}</b>
          </p>
          <p>
            “{m.mixed[photo][at]}” <b>{num(sims[at][photo], 3)}</b>
          </p>
        </div>
      </div>
      <svg className="cl-dots" width={600} height={62} viewBox="0 0 600 62" role="img" aria-label={`Similarities with the photo: normal order ${num(e.normal, 3)}, shuffled between ${num(e.low, 3)} and ${num(e.high, 3)}, best other photo ${num(e.other, 3)}`}>
        <path d="M20 34H580" />
        {[0, 0.1, 0.2, 0.3].map((v) => (
          <text key={v} x={px(v)} y={56} textAnchor="middle">
            {v}
          </text>
        ))}
        {sims.map((s, i) => (
          <circle key={i} cx={px(s[photo])} cy={34} r={i === at ? 7 : 4} data-now={i === at || undefined} />
        ))}
        <path data-kind="normal" d={`M${px(e.normal)} 20V46`} />
        <path data-kind="other" d={`M${px(e.other)} 20V46`} />
        <text x={px(e.normal)} y={13} textAnchor="middle">
          normal order
        </text>
        <text x={px(e.other)} y={13} textAnchor="middle">
          best other photo
        </text>
      </svg>
      <p>
        The similarity drops a little, but the right photo still wins in <b>{kept} of {m.tries * 6}</b> shuffled sentences. For this task CLIP mostly checks which words are there.
      </p>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Swap the meaning</th>
            <th scope="col">Photo</th>
            <th scope="col">Similarity</th>
          </tr>
        </thead>
        <tbody>
          {m.swaps.flatMap((s) => [
            <tr key={s.a} data-sum="">
              <td className="cl-plain">{s.a}</td>
              <td className="cl-plain">{s.photo}</td>
              <td>{num(s.simA, 3)}</td>
            </tr>,
            <tr key={s.b}>
              <td className="cl-plain">{s.b}</td>
              <td />
              <td>{num(s.simB, 3)}</td>
            </tr>,
          ])}
        </tbody>
      </table>
    </Card>
  );
}
