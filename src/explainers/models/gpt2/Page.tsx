import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, NetPage, type TourStep } from '../../net';
import { Key, maxAbs, num, pct, usePack } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { Pieces, TextBoard } from './Board';
import { AttentionCard, BeforeAfter, NextCard, OffGrid, Strip, TokenPick, plus, share } from './Cards';
import { chances, crop, exact, heads as headsOf, listed, pathRows, pieceList, plain, scoresAt, stepAt, type Meta, type Sentence } from './text';

type Zoom = 'embed' | 'attention' | 'mlp' | 'next' | 'lens' | 'off' | null;
const whole = (n: number) => n.toLocaleString('en');
const FIRST = 2;
const KS = [Infinity, 1, 3, 10, 50];

export default function Page() {
  const { pack, gate } = usePack<Meta>('gpt2/model');
  return pack ? <Loader pack={pack} /> : <div className="xp-page">{gate}</div>;
}
function Loader({ pack }: { pack: Pack<Meta> }) {
  const [s, setS] = useState(FIRST);
  const [last, setLast] = useState<Pack<Sentence> | null>(null);
  const { pack: text, gate } = usePack<Sentence>(`gpt2/s${s}`);
  useEffect(() => {
    if (text) setLast(text);
  }, [text]);
  // While the next sentence loads, the page keeps showing the last one.
  const shown = text ?? last;
  return shown ? <Explainer meta={pack.meta} p={shown} s={s} onSentence={setS} /> : <div className="xp-page">{gate}</div>;
}

const TOUR: Array<TourStep & { zoom: Zoom; at?: [block: number, head: number]; step?: number }> = [
  { zoom: null, step: 0, at: [5, 5], title: 'What does GPT-2 do?', text: 'It reads a text and gives every possible next piece a chance. Then one piece is added, and it starts again. That is all it does. Data flows from left to right.' },
  { zoom: 'embed', step: 0, title: 'Pieces become numbers', text: 'The text is cut into pieces. Many are whole words, but a rare word is cut into several. Each piece has 768 learned numbers. Its place in the text has 768 more. They are added.' },
  { zoom: null, step: 0, at: [5, 5], title: '12 blocks, 144 heads', text: 'One block is open and the others are thin. Each tiny picture is one head: rows look, columns are looked at. Click any of them to open it.' },
  { zoom: null, step: 0, at: [4, 11], title: 'The mask hides the future', text: 'The crossed-out circles are pieces that come later. No row may look at them. This head, number 12 in block 5, nearly always looks at the piece just before.' },
  { zoom: 'attention', step: 0, at: [5, 5], title: 'A head that finds repeats', text: 'The last piece is “red”. This head looks for an earlier “red” and lands on what came after it: “bike”. The card shows the real sum for that circle.' },
  { zoom: null, step: 0, at: [0, 0], title: 'Many look at the first piece', text: 'Look at the left column of the tiny pictures. In many heads nearly every row looks at the first piece. It is a resting place for a head that has nothing to add here.' },
  { zoom: 'mlp', step: 0, at: [5, 5], left: true, title: 'The MLP', text: 'Now each piece works alone. Its 768 numbers are widened to 3,072, most of them go close to 0, and the rest write something back. The input is added again.' },
  { zoom: 'lens', step: 0, left: true, title: 'The guess grows', text: 'What if the network stopped early? For this text “bike” is the best guess only from block 9 on. The early blocks prepare, and the late ones decide.' },
  { zoom: 'next', step: 0, left: true, title: 'A score for every piece', text: 'The last row is compared with the learned list of all 50,257 pieces. Softmax turns the scores into chances. Temperature and top-k, in the strip above, change this last step only.' },
  { zoom: null, step: 3, title: 'One piece at a time', text: 'The chosen piece joins the text and everything runs again. Use Next and Back above. The rows that were there before do not change, because no row ever sees what comes later.' },
  { zoom: 'off', step: 0, left: true, title: 'Switch off a head', text: 'PyTorch ran this text 144 more times, each time with one head set to 0. Most heads hardly matter for this one answer. Some in the first block matter a lot.' },
];

function Explainer({ meta: m, p, s, onSentence }: { meta: Meta; p: Pack<Sentence>; s: number; onSentence: (s: number) => void }) {
  const S = p.meta;
  const [path, setPath] = useState(0);
  const [step, setStep] = useState(0);
  const [at, setAt] = useState<[number, number]>([5, 5]);
  const [zoom, setZoom] = useState<Zoom>(null);
  const [picked, setPicked] = useState<CellAt | null>(null);
  const [token, setToken] = useState(0);
  const [temperature, setTemperature] = useState(1);
  const [k, setK] = useState(Infinity);
  const [playing, setPlaying] = useState(false);
  const [off, setOff] = useState<{ row: number; col: number }>({ row: 0, col: 7 });
  const [block, head] = at;
  const T = S.prompt + S.new;
  const t = S.prompt + step;

  useEffect(() => {
    setPath(0);
    setStep(0);
    setPicked(null);
    setPlaying(false);
    setToken(S.prompt - 1);
    // Start at the head that matters most for this sentence.
    const w = p.get('without').data;
    const n = p.get('without').shape[2];
    let best = 0;
    const base = chances(scoresAt(p, 0), 1).p[0];
    for (let i = 0; i < m.layers * m.heads; i++) if (Math.abs(w[i * n] - base) > Math.abs(w[best * n] - base)) best = i;
    setOff({ row: Math.floor(best / m.heads), col: best % m.heads });
  }, [p, S, m]);
  useEffect(() => {
    if (!playing) return;
    if (step >= S.new) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(() => setStep(step + 1), 1100);
    return () => clearTimeout(id);
  }, [playing, step, S.new]);

  const all = useMemo(() => headsOf(p, m, path), [p, m, path]);
  const full = useMemo(() => all.map((b) => b.map((h) => h.share)), [all]);
  const rows = pathRows(S, path);
  const names = rows.map((r) => plain(S.names[r]));
  const shown = names.slice(0, t);
  const H = all[block][head];
  const part = useMemo(() => ({ ...H, rows: t, cols: t, scores: crop(H.scores, T, t, t), share: crop(H.share, T, t, t) }), [H, T, t]);
  const si = stepAt(S, path, t);
  const st = S.steps[si];
  const scores = useMemo(() => scoresAt(p, si), [p, si]);
  const { p: chance, rest } = chances(scores, temperature, k);
  const tok = Math.min(token, t - 1);

  // Until a circle is picked: the newest row and what it looks at most.
  const last = part.share.subarray((t - 1) * t, t * t);
  const pair = picked && picked.q < t && picked.k < t ? picked : { q: t - 1, k: last.indexOf(Math.max(...last)) };

  const go = (n: number) => {
    setPlaying(false);
    setPicked(null);
    setStep(n);
    setToken(S.prompt + n - 1);
  };
  const close = () => setZoom(null);
  const n = p.get('emb').shape[1];
  const N = S.names.length;
  const nums = (name: string, b: number) => p.get(name).data.slice((b * N + rows[tok]) * n, (b * N + rows[tok] + 1) * n);

  return (
    <NetPage
      title="GPT-2 Explainer"
      tagline="Watch a text grow, one piece at a time"
      kind="recorded"
      tour={TOUR}
      onTour={(i) => {
        setPlaying(false);
        const step = i === null ? null : TOUR[i];
        setZoom(step?.zoom ?? null);
        if (!step) return;
        // The texts describe this sentence.
        onSentence(FIRST);
        setPath(0);
        go(step.step ?? 0);
        if (step.at) setAt(step.at);
      }}
      controls={
        <>
          <label className="gp-select">
            <select aria-label="Text" value={s} onChange={(ev) => (onSentence(Number(ev.target.value)), close())}>
              {m.sentences.map((x, i) => (
                <option key={i} value={i}>
                  {x.text} …
                </option>
              ))}
            </select>
          </label>
          <span className="xp-player">
            <button type="button" className="xp-btn" disabled={step === 0} onClick={() => go(step - 1)}>
              Back
            </button>
            <button
              type="button"
              className="xp-btn"
              onClick={() => {
                if (!playing && step >= S.new) go(0);
                setPlaying(!playing);
              }}
            >
              {playing ? 'Pause' : 'Write'}
            </button>
            <button type="button" className="xp-btn" disabled={step >= S.new} onClick={() => go(step + 1)}>
              Next
            </button>
          </span>
          <label className="gp-select">
            Temperature
            <input type="range" min={0.3} max={2} step={0.1} value={temperature} onChange={(ev) => setTemperature(Number(ev.target.value))} />
            <output className="xp-num">{temperature.toFixed(1)}</output>
          </label>
          <label className="gp-select gp-select--short">
            From
            <select value={KS.indexOf(k)} onChange={(ev) => setK(KS[Number(ev.target.value)])}>
              {KS.map((v, i) => (
                <option key={i} value={i}>
                  {v === Infinity ? 'all pieces' : v === 1 ? 'the best one' : `the best ${v}`}
                </option>
              ))}
            </select>
          </label>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'off'} onClick={() => (go(0), setZoom(zoom === 'off' ? null : 'off'))}>
            Switch off a head
          </button>
        </>
      }
      article={<Article m={m} />}
    >
      <TextBoard<NonNullable<Zoom>>
        label="GPT-2: the text on the left, 12 blocks, the next piece on the right"
        layers={m.layers}
        full={full}
        share={part.share}
        names={shown}
        slots={T}
        block={block}
        head={head}
        masked
        read={t - 1}
        tokenState={(i) => (i >= S.prompt ? 'new' : undefined)}
        answersTitle="Next piece"
        answers={listed(st.names.slice(0, 10)).map((name, i) => ({
          name,
          p: chance[i],
          chosen: step < S.new && (step ? i === 0 : i === path),
          open: step === 0 && i < S.paths,
          hint: step === 0 && i < S.paths ? 'Go on with this piece' : undefined,
          onPick:
            step === 0 && i < S.paths
              ? () => {
                  setPath(i);
                  go(1);
                  close();
                }
              : undefined,
        }))}
        rest={k === Infinity ? `all ${whole(m.vocab - 10)} others: ${pct(rest + chance.slice(10).reduce((a, b) => a + b, 0))}` : k > 10 ? `the next ${k - 10}: ${pct(chance.slice(10).reduce((a, b) => a + b, 0))}` : 'the others are left out'}
        lens={st.lens.map(([name, pr], b) => ({ block: b, name: plain(name), p: pr }))}
        zoom={zoom}
        pair={pair}
        onZoom={(z) => setZoom(z)}
        onToken={(i) => {
          setToken(i);
          setZoom('embed');
        }}
        onBlock={(b, h) => {
          setAt([b, h ?? head]);
          setPicked(null);
          if (zoom !== 'mlp') close();
        }}
        onHead={(h) => (setAt([block, h]), setPicked(null))}
        onPair={setPicked}
        below={<Pieces label="The text" names={shown} from={S.prompt} more={T - t} onPick={(i) => go(i - S.prompt)} dim={zoom !== null} />}
      >
        {zoom === 'embed' && <EmbedCard m={m} names={rows.slice(0, t).map((r) => S.names[r])} ids={rows.map((r) => S.ids[r])} token={tok} onToken={setToken} own={p.get('emb').data.slice(rows[tok] * n, rows[tok] * n + n)} pos={p.get('pos').data.slice(rows[tok] * n, rows[tok] * n + n)} onClose={close} />}
        {zoom === 'attention' && (
          <AttentionCard
            x={150}
            y={90}
            title={`Masked self-attention, block ${block + 1}, head ${head + 1}`}
            head={part}
            masked
            rowNames={shown}
            colNames={shown}
            pair={pair}
            onPair={setPicked}
            onClose={close}
            sweepKey={`${s}-${path}-${block}-${head}-${t}`}
            foot="Rows look, columns are looked at. Each head turns every piece into 64 numbers for its query and 64 for its key. All 12 heads of the block do this at the same time, each with its own weights."
          />
        )}
        {zoom === 'mlp' && (
          <MlpCard
            m={m}
            block={block}
            names={shown}
            token={tok}
            onToken={setToken}
            pre={nums('pre', block)}
            att={nums('att', block)}
            mlp={nums('mlp', block)}
            active={p.get('active').data[block * N + rows[tok]]}
            neurons={Array.from({ length: 8 }, (_, i) => {
              const o = (block * N + rows[tok]) * 8 + i;
              return [p.get('nid').data[o], p.get('nin').data[o], p.get('nout').data[o]];
            })}
            onClose={close}
          />
        )}
        {zoom === 'next' && (
          <NextCard
            key={si}
            x={560}
            y={96}
            scores={scores}
            temperature={temperature}
            k={k}
            vocab={m.vocab}
            rowName="Last row"
            row={p.get('final').data.slice(st.row * m.width, (st.row + 1) * m.width)}
            list={(i) => pieceList(p, p.get('which').data[si * 10 + i])}
            foot={
              <>
                {temperature !== 1 && (temperature > 1 ? 'Above 1, the chances move closer together. ' : 'Below 1, the best score wins more clearly. ')}
                These lists are the same ones that turn pieces into numbers at the start. A few of the 768 places are far larger than the rest, so the colours are cut off at the 98th percentile. The sum uses the real numbers.
              </>
            }
            onClose={close}
          />
        )}
        {zoom === 'lens' && <LensCard st={st} onClose={close} />}
        {zoom === 'off' && <OffCard m={m} p={p} at={off} onAt={setOff} onClose={close} />}
      </TextBoard>
    </NetPage>
  );
}

function EmbedCard({ m, names, ids, token, own, pos, onToken, onClose }: { m: Meta; names: string[]; ids: number[]; token: number; own: Float32Array; pos: Float32Array; onToken: (t: number) => void; onClose: () => void }) {
  const [d, setD] = useState(0);
  const sum = own.map((v, i) => v + pos[i]);
  const limit = Math.max(maxAbs(own), maxAbs(pos), maxAbs(sum));
  return (
    <Card x={150} y={110} w={540} title="From a piece to 768 numbers" onClose={onClose}>
      <TokenPick names={names.map(exact)} token={token} onToken={onToken} />
      <p className="gp-small" style={{ marginTop: 8 }}>
        “{exact(names[token])}” is number {whole(ids[token])} in a list of {whole(m.vocab)} pieces. ␣ is a space: it belongs to the piece.
      </p>
      <div className="tf-strips">
        <Strip name="Learned list" data={own} limit={limit} pick={d} onPick={setD} />
        <Strip name="+ place" data={pos} limit={limit} pick={d} onPick={setD} />
        <Strip name="= token" data={sum} limit={limit} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="tf-calc">
        square {d + 1}: {num(own[d], 3)} {plus(pos[d], 3)} = <mark>{num(sum[d], 3)}</mark>
      </p>
      <p className="nx-card-foot">
        Shown are {own.length} of the {m.width} numbers. GPT-2 also learned the place: there is one list for each of its {whole(m.context)} places. So it cannot read a longer text at once.
      </p>
    </Card>
  );
}

function MlpCard({ m, block, names, token, pre, att, mlp, active, neurons, onToken, onClose }: { m: Meta; block: number; names: string[]; token: number; pre: Float32Array; att: Float32Array; mlp: Float32Array; active: number; neurons: number[][]; onToken: (t: number) => void; onClose: () => void }) {
  const [d, setD] = useState(0);
  const out = pre.map((v, i) => v + att[i] + mlp[i]);
  const limit = Math.max(maxAbs(pre), maxAbs(att), maxAbs(mlp), maxAbs(out));
  return (
    <Card x={330} y={96} w={700} title={`MLP, block ${block + 1}: each piece alone`} onClose={onClose}>
      <TokenPick names={names} token={token} onToken={onToken} />
      <div className="gp-split" style={{ gridTemplateColumns: '1fr 250px', marginTop: 10 }}>
        <div>
          <div className="tf-strips">
            <Strip name="Comes in" data={pre} limit={limit} pick={d} onPick={setD} />
            <Strip name="+ attention" data={att} limit={limit} pick={d} onPick={setD} />
            <Strip name="+ MLP" data={mlp} limit={limit} pick={d} onPick={setD} />
            <Strip name="= goes out" data={out} limit={limit} pick={d} onPick={setD} />
            <Key />
          </div>
          <p className="tf-calc">
            square {d + 1}: {num(pre[d])} {plus(att[d])} {plus(mlp[d])}
            <br />= <mark>{num(pre[d] + att[d] + mlp[d])}</mark>
          </p>
        </div>
        <div>
          <b>The strongest of {whole(m.wide)} inner numbers</b>
          <table className="gp-rows">
            <thead>
              <tr>
                <th>number</th>
                <th>before</th>
                <th>after GELU</th>
              </tr>
            </thead>
            <tbody>
              {neurons.map(([id, a, b]) => (
                <tr key={id}>
                  <td>{whole(id + 1)}</td>
                  <td>{num(a, 3)}</td>
                  <td>{num(b, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="gp-small">
            Above 0 for this piece: {whole(active)} of {whole(m.wide)}, or {pct(active / m.wide)}.
          </p>
        </div>
      </div>
      <p className="nx-card-foot">
        The strips show 16 of the 768 numbers. GELU keeps positive numbers and pushes negative ones close to 0. Attention moves facts between pieces. The MLP works on each piece alone.
      </p>
    </Card>
  );
}

function LensCard({ st, onClose }: { st: Sentence['steps'][number]; onClose: () => void }) {
  const goal = plain(st.names[0]);
  return (
    <Card x={600} y={150} w={560} title="What if it stopped after this block?" onClose={onClose}>
      <table className="gp-rows">
        <thead>
          <tr>
            <th>after block</th>
            <th>best guess</th>
            <th>its chance</th>
            <th>chance of “{goal}”</th>
          </tr>
        </thead>
        <tbody>
          {st.lens.map(([name, a, b], i) => (
            <tr key={i} data-on={name === st.names[0] || undefined}>
              <td>{i + 1}</td>
              <td>{exact(name)}</td>
              <td>{pct(a)}</td>
              <td>{b < 0.0005 ? '<0.1%' : pct(b)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        We took the last row after each block and gave it straight to the last step: the same norm and the same lists. GPT-2 does not do this itself, and it was not trained for it, so early guesses can look odd. Rows that already have the final answer are marked.
      </p>
    </Card>
  );
}

function OffCard({ m, p, at, onAt, onClose }: { m: Meta; p: Pack<Sentence>; at: { row: number; col: number }; onAt: (c: { row: number; col: number }) => void; onClose: () => void }) {
  const S = p.meta;
  const w = p.get('without').data;
  const n = p.get('without').shape[2];
  const base = chances(scoresAt(p, 0), 1).p;
  const count = m.layers * m.heads;
  const change = Float32Array.from({ length: count }, (_, i) => w[i * n] - base[0]);
  const i = at.row * m.heads + at.col;
  const names = S.steps[0].names;
  const [best, chance] = S.best[i];
  const little = change.filter((v) => Math.abs(v) < 0.02).length;
  const flips = S.best.filter((b) => b[0] !== names[0]).length;
  return (
    <Card x={456} y={84} w={800} title="Switch off one head" onClose={onClose}>
      <p className="gp-lead">
        “{S.text} …” How does the chance of “{plain(names[0])}” change?
      </p>
      <div className="gp-split" style={{ gridTemplateColumns: '330px 1fr' }}>
        <OffGrid data={change} rows={m.layers} cols={m.heads} limit={maxAbs(change)} at={at} onAt={onAt} width={330} label={`Change in the chance of ${plain(names[0])} with one head off`} />
        <div>
          <b>
            Block {at.row + 1}, head {at.col + 1} off
          </b>
          <BeforeAfter label="Chances with this head off" items={names.slice(0, 7).map((name, j) => ({ name: plain(name), before: base[j], after: w[i * n + j] }))} />
          <p className="gp-small" style={{ marginTop: 8 }}>
            The line marks the chance with all heads on. Now the best piece is “{plain(best)}” with {share(chance)}.
          </p>
          <p style={{ marginTop: 10 }}>
            For this text {little} of the {count} heads change the chance by less than 2 points. {flips === 0 ? 'No single head changes which piece is best.' : flips === 1 ? 'One head changes which piece is best.' : `${flips} heads change which piece is best.`}
          </p>
        </div>
      </div>
      <p className="nx-card-foot">
        PyTorch ran the text again {count} times, each time with the output of one head set to 0. A big change does not prove that a head knows the answer: many later parts depend on what the first block hands on.
      </p>
    </Card>
  );
}

function Article({ m }: { m: Meta }) {
  return (
    <>
      <h2>What is GPT-2?</h2>
      <p>
        GPT-2 is a language model from OpenAI, released in 2019. It does one thing: it reads a text and gives every possible next piece a chance.
        Add a piece, run it again, and it writes. It learned this from about 8 million web pages.
      </p>
      <p>
        It keeps only the decoder half of the <a href="#/transformer">Transformer</a>, without cross-attention. The question and the answer are one
        text. GPT stands for “generative pre-trained transformer”.
      </p>
      <h2>Why the mask matters</h2>
      <p>
        A row never sees what comes later. This has two effects. In training, every place in a text is an exercise at the same time, because the
        right answer is hidden from each of them. And when the model writes, the old rows stay the same. A program can keep them and work out only the
        new row.
      </p>
      <h2>Choosing the next piece</h2>
      <p>
        The network ends with chances. Which piece is taken is a separate rule. Always taking the best one is safe but often repeats itself. Drawing
        by chance gives more variety. Temperature makes the chances sharper or flatter first. Top-k allows only the best few.
      </p>
      <h2>What is real on this page</h2>
      <p>
        Everything was computed by the smallest GPT-2 with its published weights, and saved for four texts. Your browser rebuilds the attention of
        all {m.layers * m.heads} heads from the saved queries and keys, and the chances from the saved scores. The 60 best scores are saved one by
        one. The others are counted in {256} steps, which is close enough for every percentage you see here.
      </p>
      <p>
        The text goes on with the best piece each time. Only for the first new piece can you choose between the best three, because only those were
        recorded. Temperature and top-k change the chances, not the recorded text.
      </p>
      <div className="tf-scroll">
        <table className="tf-table">
          <tbody>
            {(
              [
                ['Blocks', m.layers],
                ['Heads per block', m.heads],
                ['Numbers per piece', m.width],
                ['Numbers inside the MLP', whole(m.wide)],
                ['Pieces it knows', whole(m.vocab)],
                ['Longest text, in pieces', whole(m.context)],
                ['Learned numbers in the piece lists', whole(m.tableParams)],
                ['Learned numbers in the place lists', whole(m.posParams)],
                ['Learned numbers in one block', whole(m.layerParams)],
                ['Learned numbers in total', whole(m.params)],
              ] as const
            ).map(([a, b]) => (
              <tr key={a}>
                <th scope="row">{a}</th>
                <td>{b}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Counted from the model itself, run with PyTorch {m.torch.split('+')[0]} and the Hugging Face transformers library.
      </p>
      <h2>What it cannot do</h2>
      <p>
        GPT-2 writes what is likely, not what is true. It does not look anything up, and it was not trained to follow instructions. This smallest
        version loses the thread quickly. Its training pages also hold mistakes and prejudice, and the model learned from those too.
      </p>
      <h2>Go on from here</h2>
      <p>
        <a href="#/bert">BERT</a> reads in both directions. <a href="#/llama">Llama</a> shows what changed in newer models.{' '}
        <a href="#/lstm">LSTM</a> is how text was often written before.
      </p>
    </>
  );
}
