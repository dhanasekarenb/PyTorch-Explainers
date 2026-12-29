import { useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { softmax } from '../../engine/math';
import { NetPage, type TourStep } from '../../net';
import { reducedMotion, usePack } from '../../ui';
import { AttentionCard, EmbeddingCard, MlpCard, OutputCard } from './Cards';
import type { CellAt } from './Dots';
import { best, decode, draw, encode, lastRow, tokenize, write, type Meta } from './engine';
import { Net, W, type Kind, type Part } from './Net';
import './tf.css';

const MAX = 44;
const EXAMPLES = ['monday, december 28th, 2026', '3 may 1999', 'the 21st of october 2015', '7/4/2031', '4.7.2031', 'wed 1 jan 2025', 'wednesday, the 30th of september 2026'];
const FIRST = 5;
/** Heads whose pattern is easy to read in this trained model. */
const CLEAR: Record<Kind, number> = { enc: 1, self: 0, cross: 2 };

export default function Page() {
  const { pack, gate } = usePack<Meta>('transformer/model');
  return pack ? <Explainer pack={pack} /> : <div className="xp-page">{gate}</div>;
}

/** Each tour step, the attention it makes large and the card it opens. */
const TOUR: Array<TourStep & { big: Kind; zoom: Part | null }> = [
  { big: 'cross', zoom: null, title: 'What is a Transformer?', text: 'It turns one list of tokens into another. This small one rewrites dates: you type “28 december 2026” in any common style, and it writes 2026-12-28. It runs live in your browser.' },
  { big: 'cross', zoom: null, title: 'Two halves', text: 'The upper lane is the encoder. It reads the whole input at once. The lower lane is the decoder. It writes the answer one token at a time. Data flows from left to right.' },
  { big: 'enc', zoom: 'srcEmbed', title: 'Words become numbers', text: 'The input is cut into tokens: words, single digits and signs. Each token becomes 32 numbers. A wave that depends on its place is added, so order is not lost.' },
  { big: 'enc', zoom: null, title: 'Encoder: self-attention', text: 'Every input token makes a query, a key and a value. Then it looks at all the others. In block 2, head 2, the digits of a year usually look at each other.' },
  { big: 'enc', zoom: 'enc', title: 'The sum behind a circle', text: 'A query and a key are multiplied and added. The result is divided by a fixed number, and softmax turns each row into shares. The card shows it being built up, row by row.' },
  { big: 'enc', zoom: 'encMlp', left: true, title: 'The MLP', text: 'Now each token works alone. Its 32 numbers are widened to 64, negative ones become 0, and it is brought back to 32. There are two such blocks, each with its own weights.' },
  { big: 'self', zoom: null, title: 'Decoder: masked self-attention', text: 'The decoder first looks at what it has written so far. It starts with only a start token. The crossed-out circles are hidden: a token may not look at later ones.' },
  { big: 'self', zoom: 'self', title: 'Why the mask?', text: 'In training the whole right answer is there. Without a mask the model could copy the next token instead of learning to guess it. Hidden scores become −∞, so their share is 0.' },
  { big: 'cross', zoom: null, left: true, title: 'Cross-attention', text: 'Here the two halves meet. The queries come from the answer so far. The keys and values come down from the encoder. So each written token can look back at the input.' },
  { big: 'cross', zoom: 'cross', left: true, title: 'Who looks at what', text: 'Rows are the answer, columns are the input. With the first example, the row that writes “1” looks at “december”. Try other rows and heads.' },
  { big: 'cross', zoom: 'output', left: true, title: 'The next token', text: 'Only the last row is used to choose. It gives one score for each of 12 tokens, and softmax turns the scores into chances. The best one is written down.' },
  { big: 'cross', zoom: null, left: true, title: 'Again, until the end', text: 'The new token goes back into the decoder, and the whole lower lane runs again. Press Play to watch it write. Click another token on the right to force a mistake and see what follows.' },
];

function Explainer({ pack }: { pack: Pack<Meta> }) {
  const m = pack.meta;
  const [raw, setRaw] = useState(EXAMPLES[0]);
  const [step, setStep] = useState(FIRST);
  /** An answer the visitor made by drawing or forcing tokens. Otherwise the model takes the best token each time. */
  const [own, setOwn] = useState<number[] | null>(null);
  const [temperature, setTemperature] = useState(1);
  const [block, setBlock] = useState({ enc: 1, dec: 1 });
  const [heads, setHeads] = useState(CLEAR);
  const [big, setBig] = useState<Kind>('cross');
  const [zoom, setZoom] = useState<Part | null>(null);
  const [token, setToken] = useState({ src: 2, tgt: 0 });
  const [picked, setPicked] = useState<Partial<Record<Kind, CellAt>>>({});
  const [playing, setPlaying] = useState(false);

  const cutUp = useMemo(() => tokenize(m, raw), [m, raw]);
  const ids = cutUp.ids.join();
  const enc = useMemo(() => (ids ? encode(pack, ids.split(',').map(Number)) : null), [pack, ids]);
  const greedy = useMemo(() => (enc ? write(pack, enc, [], best) : []), [pack, enc]);
  const answer = own ?? greedy;
  const at = Math.max(0, Math.min(step, answer.length - 1));
  const dec = useMemo(() => enc && decode(pack, enc, [m.edge, ...answer.slice(0, at)]), [pack, enc, answer, at, m.edge]);
  const probs = useMemo(() => dec && softmax(lastRow(m, dec), temperature), [m, dec, temperature]);

  useEffect(() => {
    if (!playing) return;
    if (at >= answer.length - 1) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => setStep(at + 1), 900);
    return () => clearTimeout(t);
  }, [playing, at, answer.length]);

  // Where the board is wider than the screen, bring the attention that was made large into view. Cards do this themselves.
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    const stage = document.querySelector('.nx-stage');
    if (zoom || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: (big === 'cross' ? 640 : 190) * (stage.scrollWidth / W), behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [big, zoom]);

  const setText = (text: string, to = 99) => {
    setRaw(text);
    setOwn(null);
    setStep(to);
    setPlaying(false);
    setPicked({});
  };
  const go = (s: number) => {
    setPlaying(false);
    setStep(s);
  };
  const srcNames = enc ? enc.ids.map((i) => m.src[i]) : [];
  const readNames = dec ? dec.ids.map((i) => (i === m.edge ? 'start' : m.tgt[i])) : [];
  const nextNames = answer.map((i) => (i === m.edge ? 'end' : m.tgt[i]));

  // Until a circle is picked: the newest row and what it looks at most. The first row for the encoder.
  const pairs = {} as Record<Kind, CellAt>;
  for (const k of ['enc', 'self', 'cross'] as const) {
    const a = k === 'enc' ? enc?.blocks[block.enc].self : dec?.blocks[block.dec][k];
    const p = picked[k];
    if (!a) pairs[k] = { q: 0, k: 0 };
    else if (p) pairs[k] = { q: Math.min(p.q, a.rows - 1), k: Math.min(p.k, a.cols - 1) };
    else {
      const row = k === 'enc' ? 0 : a.rows - 1;
      const shares = a.attn.subarray((heads[k] * a.rows + row) * a.cols, (heads[k] * a.rows + row + 1) * a.cols);
      pairs[k] = { q: row, k: shares.indexOf(Math.max(...shares)) };
    }
  }

  const src = Math.min(token.src, srcNames.length - 1);
  const tgt = Math.min(token.tgt, readNames.length - 1);
  const close = () => setZoom(null);
  const encEnd = big === 'enc' ? 726 : 421;
  const attention = (k: Kind) => {
    const a = k === 'enc' ? enc!.blocks[block.enc].self : dec!.blocks[block.dec][k];
    return (
      <AttentionCard
        x={8}
        y={k === 'enc' ? 404 : 10}
        kind={k}
        att={a}
        block={k === 'enc' ? block.enc : block.dec}
        head={heads[k]}
        heads={m.nhead}
        rowNames={k === 'enc' ? srcNames : readNames}
        colNames={k === 'self' ? readNames : srcNames}
        next={nextNames}
        pair={pairs[k]}
        onPair={(p) => setPicked({ ...picked, [k]: p })}
        onClose={close}
      />
    );
  };
  const wrote = answer.filter((i) => i !== m.edge).map((i) => m.tgt[i]).join('');

  return (
    <NetPage
      title="Transformer Explainer"
      tagline="Watch an encoder read and a decoder write"
      kind="live"
      tour={TOUR}
      onTour={(s) => {
        setPlaying(false);
        setZoom(s === null ? null : TOUR[s].zoom);
        if (s !== null) {
          setBig(TOUR[s].big);
          // The texts describe these blocks and heads.
          setBlock({ enc: 1, dec: 1 });
          setHeads(CLEAR);
          setToken({ src: 2, tgt: 0 });
          setPicked({});
        }
      }}
      controls={
        <>
          <span className="tf-field">
            <select
              aria-label="Examples"
              value=""
              onChange={(ev) => {
                setText(EXAMPLES[Number(ev.target.value)], FIRST);
                close();
              }}
            >
              <option value="" disabled>
                Examples
              </option>
              {EXAMPLES.map((e, i) => (
                <option key={e} value={i}>
                  {e}
                </option>
              ))}
            </select>
            <input
              type="text"
              aria-label="A date to rewrite"
              value={raw}
              maxLength={MAX}
              autoComplete="off"
              autoCapitalize="off"
              spellCheck={false}
              placeholder="Type a date, such as 3 may 1999"
              onChange={(ev) => setText(ev.target.value)}
            />
            <button
              type="button"
              className="tf-generate"
              disabled={!enc}
              title="Writes a new answer. Each token is drawn by its chance."
              onClick={() => {
                setOwn(write(pack, enc!, [], draw(temperature)));
                setStep(0);
                close();
                setPlaying(true);
              }}
            >
              Generate
            </button>
          </span>
          <label className="tf-temp" title="Used when you press Generate. High values make unlikely tokens come up more often.">
            Temperature
            <input type="range" min={0.2} max={5} step={0.1} value={temperature} onChange={(ev) => setTemperature(Number(ev.target.value))} />
            <span className="xp-num">{temperature.toFixed(1)}</span>
          </label>
          <span className="tf-writes" role="status">
            {enc ? (
              <>
                {own ? 'Your answer' : 'Writes'} <b>{wrote || 'nothing'}</b>
                {own && (
                  <button type="button" onClick={() => setOwn(null)}>
                    Back to the model’s own
                  </button>
                )}
              </>
            ) : (
              'Type a date first'
            )}
            {cutUp.unknown.length > 0 && <em>Left out, not in its vocabulary: {cutUp.unknown.slice(0, 3).join(' ')}</em>}
            {cutUp.cut && <em>Only the first {m.maxSource} tokens are used</em>}
          </span>
        </>
      }
      article={<Article meta={m} />}
    >
      <Net
        meta={m}
        enc={enc}
        dec={dec}
        answer={answer}
        step={at}
        probs={probs}
        block={block}
        heads={heads}
        big={big}
        zoom={enc ? zoom : null}
        pairs={pairs}
        playing={playing}
        onStep={go}
        onPlay={() => {
          if (!playing && at >= answer.length - 1) setStep(0);
          setPlaying(!playing);
        }}
        onForce={(id) => {
          const start = [...answer.slice(0, at), id];
          setPlaying(false);
          setOwn(write(pack, enc!, start, best));
          setStep(at + 1);
        }}
        onBlock={(side, b) => setBlock({ ...block, [side]: b })}
        onHead={(k, h) => setHeads({ ...heads, [k]: h })}
        onBig={(k) => {
          setBig(k);
          close();
        }}
        onZoom={setZoom}
        onToken={(side, i) => {
          setToken({ ...token, [side]: i });
          setZoom(side === 'src' ? 'srcEmbed' : 'tgtEmbed');
        }}
        onPair={(k, p) => setPicked({ ...picked, [k]: p })}
      >
        {enc && dec && (
          <>
            {zoom === 'srcEmbed' && <EmbeddingCard x={210} y={60} D={m.d_model} embed={enc.embed} names={srcNames} token={src} written={false} onToken={(t) => setToken({ ...token, src: t })} onClose={close} />}
            {zoom === 'tgtEmbed' && <EmbeddingCard x={210} y={285} D={m.d_model} embed={dec.embed} names={readNames} token={tgt} written onToken={(t) => setToken({ ...token, tgt: t })} onClose={close} />}
            {(zoom === 'enc' || zoom === 'self' || zoom === 'cross') && attention(zoom)}
            {zoom === 'encMlp' && <MlpCard x={encEnd + 184} y={40} mlp={enc.blocks[block.enc].mlp} D={m.d_model} side="encoder" block={block.enc} names={srcNames} token={src} onToken={(t) => setToken({ ...token, src: t })} onClose={close} />}
            {zoom === 'decMlp' && <MlpCard x={556} y={230} mlp={dec.blocks[block.dec].mlp} D={m.d_model} side="decoder" block={block.dec} names={readNames} token={tgt} onToken={(t) => setToken({ ...token, tgt: t })} onClose={close} />}
            {zoom === 'output' && <OutputCard x={440} y={150} pack={pack} dec={dec} temperature={temperature} onClose={close} />}
          </>
        )}
      </Net>
    </NetPage>
  );
}

function Article({ meta: m }: { meta: Meta }) {
  const whole = (n: number) => n.toLocaleString('en');
  return (
    <>
      <h2>What is a Transformer?</h2>
      <p>
        A Transformer is a network for lists of tokens. It was introduced in 2017 in the paper “Attention Is All You Need”, for translating
        text. Earlier translation networks often read one word after another. A Transformer lets every token look directly at every other token. That is
        attention.
      </p>
      <p>
        This page uses PyTorch’s own nn.Transformer class. It has the two halves of the 2017 design, an encoder and a decoder. Most well-known
        models today use only one of them.
      </p>
      <h2>Encoder and decoder</h2>
      <p>
        The encoder reads the input. All of it is there from the start, so it works on all tokens at the same time, and it runs once. The decoder
        writes the answer. It works one token at a time, and each token it writes becomes part of what it reads next.
      </p>
      <h2>The three attentions</h2>
      <p>All three do the same sum. They differ in who asks and who answers.</p>
      <div className="tf-scroll">
        <table className="tf-table">
          <thead>
            <tr>
              <td />
              <th scope="col">Queries from</th>
              <th scope="col">Keys and values from</th>
              <th scope="col">Hidden</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Self-attention</th>
              <td>the input</td>
              <td>the input</td>
              <td>nothing</td>
            </tr>
            <tr>
              <th scope="row">Masked self-attention</th>
              <td>the answer so far</td>
              <td>the answer so far</td>
              <td>later tokens</td>
            </tr>
            <tr>
              <th scope="row">Cross-attention</th>
              <td>the answer so far</td>
              <td>the encoder’s output</td>
              <td>nothing</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        On this page, writing the day or the second digit of the month usually takes most from one input token. That is easy to follow. A leading 0, as in 05, is
        often less direct. By then the encoder has already mixed the tokens, so the decoder can find the same fact in several places.
      </p>
      <h2>The family</h2>
      <p>
        <b>GPT</b> keeps only the decoder, without cross-attention. There is no separate input: the question and the answer are one text, and the
        model keeps writing the next token.
      </p>
      <p>
        <b>BERT</b> keeps only the encoder. It does not write text from left to right. In training it fills in hidden words, and it may look at both sides of
        them.
      </p>
      <p>
        The <b>Vision Transformer</b> is an encoder too. Its tokens are small squares of a picture. You can try one on the{' '}
        <a href="#/vit">ViT page</a>.
      </p>
      <h2>How to use this page</h2>
      <p>
        Type a date or pick an example. Press Play to watch the answer being written. Point at a token of the answer to light the input tokens it
        looks at. One attention is drawn large; click another to swap. Click a heading or a circle in the large one to see the real sums. Click
        empty space or press Escape to go back.
      </p>
      <p>
        Click a token under “Next token” to force it. The model then goes on from your token. Generate draws each token by its chance. At temperature 1 this
        model is so sure of itself that you will nearly always get the same answer. Higher values make mistakes more likely.
      </p>
      <h2>What this small model is</h2>
      <p>
        It was trained for one job: rewriting dates from 1900 to 2099 as year-month-day. It learned from {whole(m.seenDates)} dates in {m.styles}{' '}
        styles, all made by our own script. Slashes mean month first, as in 7/4/2031. Dots mean day first, as in 4.7.2031.
      </p>
      <div className="tf-scroll">
        <table className="tf-table">
          <thead>
            <tr>
              <td />
              <th scope="col">This model</th>
              <th scope="col">Base model of 2017</th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ['Encoder blocks', m.num_encoder_layers, 6],
                ['Decoder blocks', m.num_decoder_layers, 6],
                ['Heads', m.nhead, 8],
                ['Numbers per token', m.d_model, 512],
                ['Numbers inside the MLP', m.dim_feedforward, '2,048'],
                ['Learned numbers', whole(m.params), 'about 65 million'],
              ] as const
            ).map(([name, a, b]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{a}</td>
                <td>{b}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        We tested it on {whole(m.heldDates)} dates it had never seen, each in {m.styles} styles. The whole answer was right in {whole(m.right)} of{' '}
        {whole(m.tests)} tests.
      </p>
      <h2>What it cannot do</h2>
      <p>
        It knows only {m.src.length} input tokens: digits, a few signs, and the English words used in dates. Other words are left out. Text that is not a date gives
        nonsense, and the model may look very sure about it. It does not check that a date exists, so it will rewrite 31 february without
        complaint.
      </p>
    </>
  );
}
