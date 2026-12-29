import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, NetPage, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, usePack } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { Pieces, TextBoard } from '../gpt2/Board';
import { AttentionCard, NextCard, Strip, TokenPick, plus } from '../gpt2/Cards';
import { chances, pieceList, plain } from '../gpt2/text';
import { headsOf, passage, runName, scoresOf, type Guess, type Meta, type Run } from './run';
import './be.css';

type Zoom = 'embed' | 'attention' | 'mlp' | 'next' | 'lens' | null;
const whole = (n: number) => n.toLocaleString('en');

export default function Page() {
  const { pack, gate } = usePack<Meta>('bert/model');
  return pack ? <Loader model={pack} /> : <div className="xp-page">{gate}</div>;
}
function Loader({ model }: { model: Pack<Meta> }) {
  const [at, setAt] = useState<[sentence: number, word: number]>([0, 0]);
  const [last, setLast] = useState<Pack<Run> | null>(null);
  const { pack, gate } = usePack<Run>(runName(...at));
  useEffect(() => {
    if (pack) setLast(pack);
  }, [pack]);
  const shown = pack ?? last;
  return shown ? <Explainer model={model} p={shown} at={at} onAt={(s, w) => setAt([s, w])} /> : <div className="xp-page">{gate}</div>;
}

const TOUR: Array<TourStep & { zoom: Zoom; open?: [block: number, head: number]; token?: number; run?: [number, number] }> = [
  { zoom: null, open: [9, 7], title: 'What does BERT do?', text: 'It fills in hidden words. The word “opened” was replaced by [MASK], and BERT guesses it from the words on both sides. The guesses are on the right.' },
  { zoom: 'embed', token: 2, title: 'The hidden word is a token too', text: '[MASK] has its own learned list of 768 numbers, the same for every hidden word. Its place in the text is added. So BERT knows where something is missing, not what.' },
  { zoom: null, open: [2, 0], title: 'No mask over the future', text: 'In GPT-2 half of the circles are crossed out. Here none are: every token may look at every other. Head 1 in block 3 looks at the next piece, which GPT-2 could never do.' },
  { zoom: null, open: [9, 7], title: 'Looking to the right', text: 'In this head the row of [MASK] takes most from “key”, six pieces further on. That is the word that gives the answer away.' },
  { zoom: 'attention', open: [9, 7], title: 'The sum behind it', text: 'It is the same sum as in every Transformer: query times key, divided by 8, then softmax. Only the crossing out is missing.' },
  { zoom: null, open: [5, 1], title: 'Two extra tokens', text: '[CLS] opens every text and [SEP] closes it. In the middle blocks many heads look mostly at them. It is a way to say: nothing for me here.' },
  { zoom: 'mlp', open: [9, 7], left: true, token: 2, title: 'The MLP, and a rescaling', text: 'Each token then works alone. BERT rescales its numbers after every addition. GPT-2 does it before each part instead.' },
  { zoom: 'next', left: true, title: 'Reading the hidden place', text: 'GPT-2 reads its last row. BERT reads the row of the hidden word. It is compared with the lists of all 30,522 pieces, and softmax turns the scores into chances.' },
  { zoom: 'lens', left: true, title: 'Cover one side', text: 'PyTorch ran BERT again with one side covered. With only “she” on the left, it cannot know. With only the right side, “key” is enough. GPT-2 always sees the left side only.' },
  { zoom: null, run: [0, 2], open: [9, 7], title: 'It can be wrong', text: 'Now “key” is hidden. BERT guesses “smile”: she opened the door with a small smile. That is good English too. The model gives likely words, not the true one.' },
];

function Explainer({ model, p, at, onAt }: { model: Pack<Meta>; p: Pack<Run>; at: [number, number]; onAt: (s: number, w: number) => void }) {
  const m = model.meta;
  const S = p.meta;
  const [open, setOpen] = useState<[number, number]>([9, 7]);
  const [zoom, setZoom] = useState<Zoom>(null);
  const [picked, setPicked] = useState<CellAt | null>(null);
  const [token, setToken] = useState(2);
  const [block, head] = open;
  const sentence = m.sentences[at[0]];
  const n = S.names.length;
  const all = useMemo(() => headsOf(p, m), [p, m]);
  const full = useMemo(() => all.map((b) => b.map((h) => h.share)), [all]);
  const H = all[block][head];
  const scores = useMemo(() => scoresOf(p), [p]);
  const { p: chance, rest } = chances(scores, 1);
  useEffect(() => setPicked(null), [p]);
  const row = H.share.subarray(S.at * n, S.at * n + n);
  const pair = picked && picked.q < n && picked.k < n ? picked : { q: S.at, k: row.indexOf(Math.max(...row)) };
  const tok = Math.min(token, n - 1);
  const close = () => setZoom(null);
  /** Places of the words that can be hidden in this sentence. */
  const places = sentence.words.map((w) => (w === S.word ? S.at : S.names.indexOf(w)));
  const show = (i: number) => (i === S.at ? '[MASK]' : S.names[i]);

  return (
    <NetPage
      title="BERT Explainer"
      tagline="Hide a word and see it guessed from both sides"
      kind="recorded"
      tour={TOUR}
      onTour={(i) => {
        const t = i === null ? null : TOUR[i];
        setZoom(t?.zoom ?? null);
        if (!t) return;
        onAt(...(t.run ?? [0, 0]));
        if (t.open) setOpen(t.open);
        if (t.token !== undefined) setToken(t.token);
        setPicked(null);
      }}
      controls={
        <>
          <label className="gp-select">
            <select aria-label="Text" value={at[0]} onChange={(ev) => (onAt(Number(ev.target.value), 0), close())}>
              {m.sentences.map((x, i) => (
                <option key={i} value={i}>
                  {x.text}
                </option>
              ))}
            </select>
          </label>
          <Choice label="Hide the word" options={sentence.words.map((w, i) => ({ value: i, label: w }))} value={at[1]} onChange={(w) => (onAt(at[0], w), close())} />
          <button type="button" className="xp-btn" aria-pressed={zoom === 'lens'} onClick={() => setZoom(zoom === 'lens' ? null : 'lens')}>
            Cover one side
          </button>
        </>
      }
      article={<Article m={m} />}
    >
      <TextBoard<NonNullable<Zoom>>
        label="BERT: a text with one hidden word on the left, 12 blocks, the guesses on the right"
        layers={m.layers}
        full={full}
        share={H.share}
        names={S.names}
        slots={n}
        block={block}
        head={head}
        attentionTitle="Self-attention, both ways"
        read={S.at}
        tokenState={(i) => (i === S.at ? 'hidden' : undefined)}
        answersTitle="Guesses"
        answers={S.top.slice(0, 10).map((name, i) => ({ name, p: chance[i], chosen: name === S.word, hint: name === S.word ? 'The word that was hidden' : undefined }))}
        rest={`all ${whole(m.vocab - 10)} others: ${pct(rest + chance.slice(10).reduce((a, b) => a + b, 0))}`}
        lensTitle="GPT-2, left side only"
        lensRanks
        lens={S.gpt.guesses.map(([name, v], i) => ({ block: i, name: plain(name), p: v }))}
        zoom={zoom}
        pair={pair}
        onZoom={setZoom}
        onToken={(i) => {
          setToken(i);
          setZoom('embed');
        }}
        onBlock={(b, h) => {
          setOpen([b, h ?? head]);
          setPicked(null);
          if (zoom !== 'mlp') close();
        }}
        onHead={(h) => (setOpen([block, h]), setPicked(null))}
        onPair={setPicked}
        below={
          <Pieces
            label="Press a word to hide it"
            names={S.names}
            from={n}
            more={0}
            state={(i) => (i === S.at ? 'hidden' : undefined)}
            can={(i) => (places.includes(i) && i !== S.at ? `Hide “${S.names[i]}”` : undefined)}
            onPick={(i) => onAt(at[0], places.indexOf(i))}
            dim={zoom !== null}
          />
        }
      >
        {zoom === 'embed' && <EmbedCard model={model} p={p} token={tok} onToken={setToken} onClose={close} />}
        {zoom === 'attention' && (
          <AttentionCard
            x={150}
            y={90}
            title={`Self-attention, block ${block + 1}, head ${head + 1}`}
            head={H}
            rowNames={S.names}
            colNames={S.names}
            pair={pair}
            onPair={setPicked}
            onClose={close}
            sweepKey={`${at}-${block}-${head}`}
            foot="Rows look, columns are looked at. The whole text is there from the start, so nothing is hidden from any row. That is why BERT cannot write a text piece by piece as GPT-2 does: it always expects both sides."
          />
        )}
        {zoom === 'mlp' && <MlpCard model={model} p={p} block={block} token={tok} onToken={setToken} onClose={close} />}
        {zoom === 'next' && (
          <NextCard
            x={560}
            y={96}
            key={S.word + S.text}
            title="From the hidden place to a word"
            scores={scores}
            temperature={1}
            k={Infinity}
            vocab={m.vocab}
            rowName="Row of [MASK]"
            row={p.get('final').data}
            list={(i) => pieceList(p, i)}
            bias={(i) => p.get('bias').data[i]}
            foot="Before this step the row goes through one more small layer. Then it is compared with the same lists that turned the pieces into numbers. Each piece also has one learned number of its own, which is added."
            onClose={close}
          />
        )}
        {zoom === 'lens' && <SidesCard S={S} show={show} onClose={close} />}
      </TextBoard>
    </NetPage>
  );
}

function EmbedCard({ model, p, token, onToken, onClose }: { model: Pack<Meta>; p: Pack<Run>; token: number; onToken: (t: number) => void; onClose: () => void }) {
  const m = model.meta;
  const S = p.meta;
  const [d, setD] = useState(0);
  const D = p.get('piece').shape[1];
  const cut = (name: string) => p.get(name).data.slice(token * D, token * D + D);
  const [piece, place, part, out] = [cut('piece'), cut('place'), p.get('part').data, cut('emb')];
  const sum = piece.map((v, i) => v + place[i] + part[i]);
  const small = Math.max(maxAbs(piece), maxAbs(place), maxAbs(part), maxAbs(sum));
  const [mean, spread] = p.get('embStat').data.slice(token * 2, token * 2 + 2);
  const [w, b] = [model.get('w0').data[d], model.get('b0').data[d]];
  return (
    <Card x={150} y={110} w={600} title="From a piece to 768 numbers" onClose={onClose}>
      <TokenPick names={S.names} token={token} onToken={onToken} />
      <p className="gp-small" style={{ marginTop: 8 }}>
        “{S.names[token]}” is number {whole(S.ids[token])} in a list of {whole(m.vocab)} pieces. {S.names[token].startsWith('##') ? '## means: this goes on from the piece before it.' : ''}
      </p>
      <div className="tf-strips">
        <Strip name="Learned list" data={piece} limit={small} pick={d} onPick={setD} />
        <Strip name="+ place" data={place} limit={small} pick={d} onPick={setD} />
        <Strip name="+ part of text" data={part} limit={small} pick={d} onPick={setD} />
        <Strip name="= sum" data={sum} limit={small} pick={d} onPick={setD} />
        <Strip name="rescaled" data={out} limit={maxAbs(out)} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="tf-calc">
        square {d + 1}: {num(piece[d], 3)} {plus(place[d], 3)} {plus(part[d], 3)} = {num(sum[d], 3)}
        <br />
        minus the mean ({num(mean, 4)}), ÷ the spread ({num(spread, 4)}),
        <br />× {num(w, 3)} {plus(b, 3)} (both learned) = <mark>{num(out[d], 3)}</mark>
      </p>
      <p className="nx-card-foot">
        Shown are {D} of the {m.width} numbers. BERT can read two texts at once, so a third list says which text a piece belongs to. Here there is only the first one. Mean and spread are taken over all {m.width} numbers of the token.
      </p>
    </Card>
  );
}

function MlpCard({ model, p, block, token, onToken, onClose }: { model: Pack<Meta>; p: Pack<Run>; block: number; token: number; onToken: (t: number) => void; onClose: () => void }) {
  const m = model.meta;
  const S = p.meta;
  const [d, setD] = useState(0);
  const x = passage(p, model, block, token);
  const limit = Math.max(maxAbs(x.pre), maxAbs(x.att), maxAbs(x.mid), maxAbs(x.mlp), maxAbs(x.out));
  const o = block * S.names.length + token;
  const active = p.get('active').data[o];
  const line = (v: number, add: number, s: Float32Array, w: number, b: number, out: number) => (
    <>
      {num(v, 3)} {plus(add, 3)} = {num(v + add, 3)}
      <br />({num(v + add, 3)} {plus(-s[0], 3)}) ÷ {num(s[1], 3)} × {num(w, 3)} {plus(b, 3)} = <mark>{num(out, 3)}</mark>
    </>
  );
  return (
    <Card x={300} y={84} w={760} title={`Block ${block + 1}: add, rescale, MLP, add, rescale`} onClose={onClose}>
      <TokenPick names={S.names} token={token} onToken={onToken} />
      <div className="gp-split" style={{ gridTemplateColumns: '1fr 250px', marginTop: 10 }}>
        <div>
          <div className="tf-strips">
            <Strip name="Comes in" data={x.pre} limit={limit} pick={d} onPick={setD} />
            <Strip name="+ attention" data={x.att} limit={limit} pick={d} onPick={setD} />
            <Strip name="rescaled" data={x.mid} limit={limit} pick={d} onPick={setD} />
            <Strip name="+ MLP" data={x.mlp} limit={limit} pick={d} onPick={setD} />
            <Strip name="rescaled, goes out" data={x.out} limit={limit} pick={d} onPick={setD} />
            <Key />
          </div>
          <p className="tf-calc">
            <b>square {d + 1}</b>
            <br />
            {line(x.pre[d], x.att[d], x.s1, x.w1[d], x.b1[d], x.mid[d])}
            <br />
            {line(x.mid[d], x.mlp[d], x.s2, x.w2[d], x.b2[d], x.out[d])}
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
              {Array.from({ length: 8 }, (_, i) => (
                <tr key={i}>
                  <td>{whole(p.get('nid').data[o * 8 + i] + 1)}</td>
                  <td>{num(p.get('nin').data[o * 8 + i], 3)}</td>
                  <td>{num(p.get('nout').data[o * 8 + i], 3)}</td>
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
        Shown are 16 of the 768 numbers. Rescaling takes away the mean, divides by the spread, then multiplies by one learned number and adds another. It keeps the numbers at a similar size in all 12 blocks.
      </p>
    </Card>
  );
}

function SidesCard({ S, show, onClose }: { S: Run; show: (i: number) => string; onClose: () => void }) {
  const n = S.names.length;
  const inner = Array.from({ length: n - 2 }, (_, i) => i + 1);
  const list = (guesses: Guess[]) => (
    <ul className="be-list">
      {guesses.slice(0, 6).map(([name, v], i) => (
        <li key={i} data-real={plain(name) === S.word || undefined}>
          <b>{plain(name)}</b>
          <span aria-hidden="true">
            <i style={{ transform: `scaleX(${Math.max(0.005, v)})` }} />
          </span>
          <small>{pct(v).replace('under ', '<')}</small>
        </li>
      ))}
    </ul>
  );
  const sees = (gone: (i: number) => boolean) => (
    <p className="be-sees">
      {inner.map((i) => (
        <span key={i}>
          <span data-gone={(i !== S.at && gone(i)) || undefined} data-hidden={i === S.at || undefined}>
            {i === S.at ? '?' : show(i)}
          </span>{' '}
        </span>
      ))}
    </p>
  );
  const place = (r: { real: number; rank: number }) => (
    <p className="gp-small">
      “{S.word}”: {pct(r.real)}, place {whole(r.rank)}
    </p>
  );
  return (
    <Card x={230} y={96} w={930} title={`What if one side is covered? Hidden: “${S.word}”`} onClose={onClose}>
      <div className="be-four">
        <div>
          <h3>BERT, both sides</h3>
          {sees(() => false)}
          {list(S.sides.both.guesses)}
          {place(S.sides.both)}
        </div>
        <div>
          <h3>BERT, left side only</h3>
          {sees((i) => i > S.at)}
          {list(S.sides.left.guesses)}
          {place(S.sides.left)}
        </div>
        <div>
          <h3>BERT, right side only</h3>
          {sees((i) => i < S.at)}
          {list(S.sides.right.guesses)}
          {place(S.sides.right)}
        </div>
        <div>
          <h3>GPT-2, left side only</h3>
          {sees((i) => i > S.at)}
          {list(S.gpt.guesses)}
          <p className="gp-small">it read “{S.gpt.left}”</p>
        </div>
      </div>
      <p className="nx-card-foot">
        PyTorch ran BERT three times. Covered pieces keep their place, but no token may look at them. BERT was never trained this way, so its guesses there can be strange, such as a full stop where the text seems to end. GPT-2 is a different model with other pieces, so compare the idea, not the exact percentages.
      </p>
    </Card>
  );
}

function Article({ m }: { m: Meta }) {
  return (
    <>
      <h2>What is BERT?</h2>
      <p>
        BERT reads text. Google published it in 2018. The name stands for “bidirectional encoder representations from transformers”. It keeps only the encoder half of the{' '}
        <a href="/transformer/">Transformer</a>, so every word can look at the words before it and after it.
      </p>
      <h2>Learning by filling gaps</h2>
      <p>
        In training, about 15% of the pieces were chosen, and most of those were hidden. BERT had to guess them. Nobody has to label anything for this: any text is an exercise with the
        answers included. It also had to say whether two sentences follow each other. The text came from Wikipedia and from books.
      </p>
      <h2>BERT and GPT-2</h2>
      <div className="tf-scroll">
        <table className="tf-table">
          <thead>
            <tr>
              <td />
              <th scope="col">BERT base</th>
              <th scope="col">GPT-2 small</th>
            </tr>
          </thead>
          <tbody>
            {[
              ['Sees', 'both sides', 'only what came before'],
              ['Learned by', 'filling in hidden words', 'guessing the next piece'],
              ['Good at', 'understanding a finished text', 'writing on'],
              ['Rescales', 'after each addition', 'before each part'],
              ['Blocks and heads', '12 × 12', '12 × 12'],
              ['Numbers per piece', '768', '768'],
            ].map(([a, b, c]) => (
              <tr key={a}>
                <th scope="row">{a}</th>
                <td>{b}</td>
                <td>{c}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        People rarely use BERT to fill gaps. They take what it learned and train it a little more for a task: sorting messages, finding names in a text, or matching a question to a page.
        Then the first token, [CLS], often stands for the whole text.
      </p>
      <h2>What is real on this page</h2>
      <p>
        All numbers come from bert-base-uncased with its published weights. It knows no capital letters. For each of three sentences we hid three words, one at a time, and saved those nine
        runs. Your browser rebuilds the shares of all {m.layers * m.heads} heads from the saved queries and keys. GPT-2’s guesses come from the smallest GPT-2, which you can open on{' '}
        <a href="/gpt2/">its own page</a>.
      </p>
      <div className="tf-scroll">
        <table className="tf-table">
          <tbody>
            {(
              [
                ['Blocks', m.layers],
                ['Heads per block', m.heads],
                ['Numbers inside the MLP', whole(m.wide)],
                ['Pieces it knows', whole(m.vocab)],
                ['Longest text, in pieces', whole(m.context)],
                ['Learned numbers in the piece lists', whole(m.tableParams)],
                ['Learned numbers in one block', whole(m.layerParams)],
                ['Learned numbers in total, with the guessing part', whole(m.params)],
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
      <p>Counted from the model itself, run with PyTorch {m.torch.split('+')[0]} and the Hugging Face transformers library.</p>
      <h2>What it cannot do</h2>
      <p>
        BERT guesses words that fit. Look at “She opened the door with a small …”: “smile” wins, and “key” does not. It also learned the habits and prejudices of its texts, so a
        guess about people says something about the texts, not about the person.
      </p>
      <h2>Go on from here</h2>
      <p>
        <a href="/gpt2/">GPT-2</a> writes from left to right. <a href="/t5/">T5</a> has both halves. The <a href="/vit/">Vision Transformer</a> reads pictures the way BERT reads words.
      </p>
    </>
  );
}
