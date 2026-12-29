import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { NetPage, type TourStep } from '../../net';
import { pct, usePack } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { AttentionCard, NextCard } from '../gpt2/Cards';
import { chances } from '../gpt2/text';
import { Net, type Zoom } from './Net';
import { BalanceCard, ClosedCard, MixCard, RouterCard, WhoCard } from './cards';
import { headsOf, letter, route, scoresAt, type Meta, type Run } from './run';
import './me.css';

const whole = (n: number) => n.toLocaleString('en');

export default function Page() {
  const { pack, gate } = usePack<Meta>('moe/model');
  return pack ? <Loader model={pack} /> : <div className="xp-page">{gate}</div>;
}
function Loader({ model }: { model: Pack<Meta> }) {
  const [s, setS] = useState(0);
  const [last, setLast] = useState<Pack<Run> | null>(null);
  const { pack, gate } = usePack<Run>(`moe/t${s}`);
  useEffect(() => {
    if (pack) setLast(pack);
  }, [pack]);
  const shown = pack ?? last;
  return shown ? <Explainer model={model} p={shown} s={s} onText={setS} /> : <div className="xp-page">{gate}</div>;
}

const TOUR: Array<TourStep & { zoom: Zoom; at?: number; block?: number }> = [
  { zoom: null, title: 'Many small networks, few at work', text: 'This network guesses the next letter of a text. Each block has four experts, but only two of them work on each letter. We trained it here, on Shakespeare’s plays.' },
  { zoom: 'attention', title: 'First half: attention, as always', text: 'Each letter collects something from the letters before it. This half has no experts. It is the same as in GPT-2.' },
  { zoom: null, title: 'The router chooses', text: 'Follow the coloured bands. The router looks at each row and picks two experts. A bigger dot means a bigger weight. Hover over a letter, or over an expert, to see its bands alone.' },
  { zoom: 'router', title: 'One score for each expert', text: 'The row is multiplied with a learned list for each expert. For this “t”, experts 2 and 1 have the best scores. Softmax gives them 72.5% and 27.5%. The other two do nothing.' },
  { zoom: 'mix', title: 'Two answers become one', text: 'Both chosen experts work on the row. Their answers are multiplied by the weights and added. After that everything goes on as in any other block.' },
  { zoom: 'who', title: 'Who gets which letter?', text: 'In block 1 the split is mostly by letter. Expert 1 nearly always comes first for “e”, expert 2 for “i” and “o”, expert 3 for “a”. Nobody asked for this.' },
  { zoom: 'who', block: 2, title: 'Later it gets less clear', text: 'In block 3 many letters are split between several experts. By now a row holds more than its letter: the letters before it count too.' },
  { zoom: 'next', left: true, title: 'The next letter', text: 'After four blocks the row of “t” gives “h” a chance of 88%. That is right: the word is “the”. Use Next above to move through the text.' },
  { zoom: 'balance', left: true, title: 'Nobody should be idle', text: 'An expert that is chosen more learns more, and is chosen even more. An extra loss works against that. Without it, one expert in block 4 got only 5% of the work.' },
  { zoom: 'closed', left: true, title: 'Close one expert', text: 'PyTorch ran the test text again with one expert closed. In block 1 this hurts most: the loss goes from 1.48 to 1.98. The one who takes over has hardly learned those letters.' },
];

function Explainer({ model, p, s, onText }: { model: Pack<Meta>; p: Pack<Run>; s: number; onText: (s: number) => void }) {
  const m = model.meta;
  const S = p.meta;
  const letters = S.letters.slice(0, m.slots);
  const [at, setAt] = useState(8);
  const [block, setBlock] = useState(0);
  const [head, setHead] = useState(0);
  const [zoom, setZoom] = useState<Zoom>(null);
  const [picked, setPicked] = useState<CellAt | null>(null);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    if (at >= m.slots - 1) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(() => (setPicked(null), setAt(at + 1)), 900);
    return () => clearTimeout(id);
  }, [playing, at, m.slots]);

  const all = useMemo(() => headsOf(p, m), [p, m]);
  const full = useMemo(() => all.map((b) => b.map((h) => h.share)), [all]);
  const routes = useMemo(() => all.map((_, b) => letters.map((__, t) => route(p, model, b, t))), [p, model]);
  const known = useMemo(() => {
    const first = model.get('first').data;
    const E = m.experts;
    // Letters seen at least 300 times whose first choice is this expert most often.
    return Array.from({ length: E }, (_, e) =>
      m.chars
        .map((c, i) => {
          const row = first.subarray((block * m.chars.length + i) * E, (block * m.chars.length + i + 1) * E);
          const sum = row.reduce((a, b) => a + b, 0);
          return { c, sum, v: row[e] / sum, top: row[e] === Math.max(...row) };
        })
        .filter((x) => x.sum >= 300 && x.top)
        .sort((a, b) => b.v - a.v)
        .slice(0, 7)
        .map((x) => letter(x.c)),
    );
  }, [model, m, block]);
  const H = all[block][head];
  const row = H.share.subarray(at * m.slots, (at + 1) * m.slots);
  const pair = picked ?? { q: at, k: row.indexOf(Math.max(...row)) };
  const scores = useMemo(() => scoresAt(p, model, at), [p, model, at]);
  const { p: chance } = chances(scores, 1);
  const real = S.letters[at + 1];
  const place = scores.names.indexOf(real);
  const go = (i: number) => {
    setPlaying(false);
    setPicked(null);
    setAt(i);
  };
  const close = () => setZoom(null);
  const toggle = (z: Zoom) => setZoom(zoom === z ? null : z);

  return (
    <NetPage
      title="Mixture of Experts Explainer"
      tagline="A router sends each letter to two of four experts"
      kind="recorded"
      tour={TOUR}
      onTour={(i) => {
        const x = i === null ? null : TOUR[i];
        setPlaying(false);
        setZoom(x?.zoom ?? null);
        if (!x) return;
        onText(0);
        go(x.at ?? 8);
        setBlock(x.block ?? 0);
        setHead(0);
      }}
      controls={
        <>
          <label className="gp-select">
            <select aria-label="Text" value={s} onChange={(ev) => (onText(Number(ev.target.value)), close())}>
              {m.texts.map((x, i) => (
                <option key={i} value={i}>
                  {x}
                </option>
              ))}
            </select>
          </label>
          <span className="xp-player">
            <button type="button" className="xp-btn" disabled={at === 0} onClick={() => go(at - 1)}>
              Back
            </button>
            <button
              type="button"
              className="xp-btn"
              onClick={() => {
                if (!playing && at >= m.slots - 1) go(0);
                setPlaying(!playing);
              }}
            >
              {playing ? 'Pause' : 'Read'}
            </button>
            <button type="button" className="xp-btn" disabled={at >= m.slots - 1} onClick={() => go(at + 1)}>
              Next
            </button>
          </span>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'who'} onClick={() => toggle('who')}>
            Who gets what
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'balance'} onClick={() => toggle('balance')}>
            Balance
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'closed'} onClick={() => toggle('closed')}>
            Close an expert
          </button>
        </>
      }
      article={<Article m={m} />}
    >
      <Net
        layers={m.layers}
        experts={m.experts}
        letters={letters}
        at={at}
        block={block}
        head={head}
        full={full}
        share={H.share}
        pair={pair}
        routes={routes}
        load={m.result.balanced.load![block]}
        known={known}
        answers={scores.names.slice(0, 8).map((c, i) => ({ name: letter(c), p: chance[i], chosen: c === real, hint: c === real ? 'This letter really comes next.' : undefined }))}
        reads={
          <>
            all {m.chars.length - 8} others: {pct(chance.slice(8).reduce((a, b) => a + b, 0))}
            <br />
            really next: <b>{letter(real)}</b>, {pct(chance[place])}
            {place > 0 && `, place ${place + 1}`}
          </>
        }
        zoom={zoom}
        onZoom={setZoom}
        onAt={go}
        onBlock={(b, h) => {
          setBlock(b);
          if (h !== undefined) setHead(h);
          setPicked(null);
          if (zoom === 'attention') close();
        }}
        onHead={(h) => (setHead(h), setPicked(null))}
        onPair={setPicked}
      >
        {zoom === 'attention' && (
          <AttentionCard
            x={90}
            y={84}
            title={`Masked self-attention, block ${block + 1}, head ${head + 1}`}
            head={H}
            masked
            long
            rowNames={letters.map(letter)}
            colNames={letters.map(letter)}
            pair={pair}
            onPair={setPicked}
            onClose={close}
            sweepKey={`${s}-${block}-${head}`}
            foot="This half of the block is the same as in GPT-2. Rows look, columns are looked at, and later letters are crossed out. Only the other half, the MLP, was replaced by experts."
          />
        )}
        {zoom === 'router' && <RouterCard key={`${at}-${block}`} model={model} p={p} block={block} at={at} letters={letters} r={routes[block][at]} onAt={go} onClose={close} />}
        {zoom === 'mix' && <MixCard model={model} p={p} block={block} at={at} letters={letters} r={routes[block][at]} onAt={go} onClose={close} />}
        {zoom === 'next' && (
          <NextCard
            x={560}
            y={96}
            key={`${s}-${at}`}
            title="From the row to the next letter"
            scores={{ ...scores, names: scores.names.map(letter) }}
            temperature={1}
            k={Infinity}
            vocab={m.chars.length}
            rowName={`Row of “${letter(letters[at])}”`}
            row={p.get('final').data.slice(at * m.width, (at + 1) * m.width)}
            list={(i) => model.get('head').data.slice(scores.order[i] * m.width, (scores.order[i] + 1) * m.width)}
            foot={`There are only ${m.chars.length} signs to choose from: letters, a few marks, the space ␣ and the new line ↵.`}
            onClose={close}
          />
        )}
        {zoom === 'who' && <WhoCard model={model} block={block} onBlock={setBlock} onClose={close} />}
        {zoom === 'balance' && <BalanceCard m={m} onClose={close} />}
        {zoom === 'closed' && <ClosedCard model={model} onClose={close} />}
      </Net>
    </NetPage>
  );
}

function Article({ m }: { m: Meta }) {
  const { balanced, free, plain } = m.result;
  const active = balanced.params - m.layers * (m.experts - m.top) * m.expertParams;
  return (
    <>
      <h2>What is a mixture of experts?</h2>
      <p>
        In a <a href="#/gpt2">Transformer</a> the MLP holds most of the learned numbers, and every piece of text goes through all of them. A mixture of experts has several MLPs side by side
        and a small router. The router picks a few for each piece. The network can know more without doing more work for each piece. Many large language models are built this way.
      </p>
      <h2>Are they really experts?</h2>
      <p>
        The name promises a lot. Nobody gives an expert a subject. The router and the experts learn together, and any split that helps the guesses can appear. Here you can partly see one by
        letter, but often it has no simple name.
      </p>
      <h2>The trouble with balance</h2>
      <p>
        An expert that is chosen more often learns more, and is then chosen even more. The balance number punishes this. For each expert it multiplies the share of places it really gets with
        the mean chance the router gives it, and adds these up. Times the number of experts, an even split gives 1.
      </p>
      <h2>What is real on this page</h2>
      <p>
        We trained this small network ourselves, on Shakespeare’s plays, letter by letter. It saw {whole(m.trainLetters)} letters of text in {whole(m.steps)} steps of {m.batch} pieces with{' '}
        {m.context} letters each. That took about {Math.round(balanced.seconds / 60)} minutes on a small graphics card. All results are for {whole(m.heldLetters)} letters it never trained on.
        Your browser works out the attention, the router and the chances again from the saved numbers.
      </p>
      <div className="tf-scroll">
        <table className="tf-table">
          <tbody>
            {(
              [
                ['Blocks', m.layers],
                ['Experts per block, and chosen for each letter', `${m.experts}, ${m.top}`],
                ['Numbers per letter', m.width],
                ['Numbers inside one expert', m.wide],
                ['Learned numbers in one expert', whole(m.expertParams)],
                ['Learned numbers in one router', whole(m.routerParams)],
                ['Learned numbers in one block', whole(m.blockParams)],
                ['Learned numbers in total', whole(balanced.params)],
                ['… of these used for one letter', whole(active)],
                ['Loss on new text: experts with balance', balanced.loss.toFixed(3)],
                ['Loss on new text: experts without balance', free.loss.toFixed(3)],
                [`Loss on new text: one plain MLP, ${whole(plain.params)} numbers in total`, plain.loss.toFixed(3)],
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
        Trained and counted with PyTorch {m.torch.split('+')[0]}. The loss is the mean surprise per letter: 0 is a perfect guess, and picking all {m.chars.length} signs with the same chance would
        give {Math.log(m.chars.length).toFixed(2)}.
      </p>
      <h2>What it writes</h2>
      <p>This is what the network wrote on its own, starting from a new line. Letters were drawn by chance, with temperature 0.8. The words look right, but the sense is missing:</p>
      <p className="me-sample">{m.sample}</p>
      <h2>Go on from here</h2>
      <p>
        <a href="#/llama">Llama</a> shows the other changes in newer language models. <a href="#/lstm">LSTM</a> and <a href="#/rnn">RNN</a> also work through a text step by step.
      </p>
    </>
  );
}
