import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { softmax, topK } from '../../engine/math';
import { runVit, type VitMeta } from '../../engine/vit';
import { NetPage, type TourStep } from '../../net';
import { Grid, pct, usePack } from '../../ui';
import { Board } from './Board';
import { fit, isTiny, shrink, type Stroke } from './drawing';
import { Net, type Pair, type Zoom } from './Net';
import { AnswerCard, AttentionCard, EmbeddingCard, MlpCard } from './Zooms';
import './vit.css';

const BLANK = new Float32Array(64);

export default function Page() {
  const { pack, gate } = usePack<VitMeta>('vit/model');
  return pack ? <Explainer pack={pack} /> : <div className="xp-page">{gate}</div>;
}

/** Each tour step and the part it zooms to. */
const TOUR: Array<TourStep & { zoom: Zoom }> = [
  { zoom: null, title: 'What is a Vision Transformer?', text: 'It is the Transformer behind language models, used on pictures. It reads patches of a picture the way GPT reads words. Here a small one reads digits, live in your browser.' },
  { zoom: null, title: 'How to read this screen', text: 'Data flows from left to right. Each of the 17 rows is one token. Point at a row or a circle to follow it. Click a heading to see its sums.' },
  { zoom: 'embedding', title: 'Cut into patches', text: 'The 8 × 8 picture is cut into 16 patches of 4 pixels. Each patch becomes 48 numbers. Its position is added, so the model knows where the patch was.' },
  { zoom: null, title: 'The class token', text: 'The first row, marked C, is not a patch. It starts the same for every picture. Its job is to collect what is needed for the answer.' },
  { zoom: null, title: 'Query, key and value', text: 'Every token makes three lists. The query says what it looks for. The key says what it has. The value is what it hands over.' },
  { zoom: 'attention', title: 'Who looks at whom', text: 'Each query is compared with each key. Softmax turns the matches into shares. A stronger colour means a bigger share. Press Play to see it built up.' },
  { zoom: null, title: 'Four heads', text: 'The sheets behind are three more heads. They do the same sums with their own weights, so each can look for something else. Use the arrows on the panel to switch.' },
  { zoom: 'mlp', left: true, title: 'The MLP', text: 'Now each token works alone. Its 48 numbers are widened to 96, bent by GELU, and brought back to 48. The input is added back, so nothing is lost.' },
  { zoom: null, title: 'Again, and again', text: 'The same kind of block runs three times, each with its own weights. Use the arrows at the top to look inside block 2 and block 3.' },
  { zoom: 'answer', left: true, title: 'The answer', text: 'Only the class token is read at the end. It gives ten scores, and softmax turns them into shares. Close the tour and draw your own digit.' },
];

function Explainer({ pack }: { pack: Pack<VitMeta> }) {
  const m = pack.meta;
  const examples = useMemo(() => {
    const all = pack.get('examples').data;
    return m.labels.map((digit, i) => {
      const image = all.slice(i * 64, i * 64 + 64);
      return { digit, image, guess: topK(runVit(pack, image).probs, 1)[0].index };
    });
  }, [pack, m.labels]);
  const split = examples.length - m.misread;

  const [example, setExample] = useState<number | null>(m.refExample);
  const [strokes, setStrokes] = useState<Stroke[]>([]);
  const [drawing, setDrawing] = useState(false);
  const [block, setBlock] = useState(0);
  const [head, setHead] = useState(0);
  const [token, setToken] = useState(7);
  const [zoom, setZoom] = useState<Zoom>(null);
  const [picked, setPicked] = useState<Pair | null>(null);
  const [temperature, setTemperature] = useState(1);

  const image = useMemo(() => {
    if (example !== null) return examples[example].image;
    return isTiny(strokes) ? null : shrink(fit(strokes));
  }, [example, examples, strokes]);
  const run = useMemo(() => image && runVit(pack, image), [pack, image]);
  const probs = useMemo(() => run && softmax(run.logits, temperature), [run, temperature]);
  const best = probs && topK(probs, 1)[0];
  // Until a circle is picked: the class token and what it looks at most.
  const pair = picked ?? { q: 0, k: run ? topK(run.layers[block].attn.subarray(head * 289, head * 289 + 17), 1)[0].index : 1 };

  const choose = (i: number) => {
    setExample(i);
    setStrokes([]);
    setDrawing(false);
  };
  const exampleButton = (i: number) => {
    const x = examples[i];
    const wrong = i >= split;
    return (
      <button
        key={i}
        type="button"
        className="vit-example"
        aria-pressed={example === i}
        aria-label={wrong ? `A ${x.digit} that the model reads as ${x.guess}` : `Example ${x.digit}`}
        title={wrong ? `This is a ${x.digit}. The model reads ${x.guess}.` : `Example ${x.digit}`}
        onClick={() => choose(i)}
      >
        <Grid data={x.image} rows={8} cols={8} scale="gray" limit={1} label="" />
      </button>
    );
  };
  const close = () => setZoom(null);

  return (
    <NetPage
      title="ViT Explainer"
      tagline="Learn how a Vision Transformer reads a picture"
      kind="live"
      tour={TOUR}
      onTour={(s) => {
        setZoom(s === null ? null : TOUR[s].zoom);
        if (s !== null) setDrawing(false);
      }}
      controls={
        <>
          <div className="vit-draw">
            <button type="button" className="xp-btn" aria-expanded={drawing} onClick={() => setDrawing(!drawing)}>
              Draw a digit
            </button>
            {drawing && (
              <div className="vit-pad" onKeyDown={(ev) => ev.key === 'Escape' && setDrawing(false)}>
                <Board
                  strokes={strokes}
                  example={example === null ? null : examples[example].image}
                  onStrokes={(s) => {
                    // A first line on top of an example starts a fresh drawing.
                    setStrokes(s);
                    setExample(null);
                  }}
                />
                <div className="vit-pad-side">
                  <Grid data={image ?? BLANK} rows={8} cols={8} scale="gray" limit={1} width={96} label="The 8 by 8 picture the model gets" />
                  <p>What the model gets. Your drawing is centred, stretched to full height and given the ink of a training digit.</p>
                </div>
                <div className="vit-pad-foot">
                  <button
                    type="button"
                    className="xp-btn"
                    disabled={example === null && !strokes.length}
                    onClick={() => {
                      setStrokes([]);
                      setExample(null);
                      setZoom(null);
                    }}
                  >
                    Clear the board
                  </button>
                  <button type="button" className="xp-btn" onClick={() => setDrawing(false)}>
                    Done
                  </button>
                </div>
              </div>
            )}
          </div>
          <div className="vit-examples" role="group" aria-label="Examples the model never trained on">
            {examples.slice(0, split).map((_, i) => exampleButton(i))}
          </div>
          {m.misread > 0 && (
            <div className="vit-examples" role="group" aria-label="Examples the model gets wrong">
              <span className="xp-label">Gets wrong</span>
              {examples.slice(split).map((_, i) => exampleButton(split + i))}
            </div>
          )}
          <label className="vit-temp" title="The trained model always uses 1. Other values are an experiment.">
            <span className="xp-label">Temperature (experiment)</span>
            <input type="range" min={0.2} max={3} step={0.1} value={temperature} onChange={(ev) => setTemperature(Number(ev.target.value))} />
            <span className="xp-num">{temperature.toFixed(1)}</span>
          </label>
          <span className="vit-reads" role="status">
            {best ? (
              <>
                Reads <b>{best.index}</b>
                {example !== null && examples[example].digit !== best.index && `, really a ${examples[example].digit}`}
              </>
            ) : strokes.length ? (
              'Keep drawing'
            ) : (
              'Draw a digit first'
            )}
          </span>
        </>
      }
      article={<Article meta={m} />}
    >
      <Net
        meta={m}
        image={image ?? BLANK}
        run={run}
        probs={probs}
        block={block}
        head={head}
        zoom={run ? zoom : null}
        pair={pair}
        onBlock={setBlock}
        onHead={setHead}
        onZoom={setZoom}
        onToken={(t) => {
          setToken(t);
          setZoom('embedding');
        }}
        onPair={setPicked}
      >
        {run && image && zoom === 'embedding' && <EmbeddingCard pack={pack} image={image} run={run} token={token} onToken={setToken} onClose={close} />}
        {run && zoom === 'attention' && <AttentionCard pack={pack} run={run} block={block} head={head} pair={pair} onPair={setPicked} onClose={close} />}
        {run && zoom === 'mlp' && <MlpCard pack={pack} run={run} block={block} token={token} onToken={setToken} onClose={close} />}
        {run && zoom === 'answer' && <AnswerCard pack={pack} run={run} temperature={temperature} onClose={close} />}
      </Net>
    </NetPage>
  );
}

function Article({ meta: m }: { meta: VitMeta }) {
  return (
    <>
      <h2>What is a Vision Transformer?</h2>
      <p>
        A Transformer works on a list of tokens. In a language model a token is a piece of a word. In a Vision Transformer, or ViT, a token is a
        small square of the picture. The rest is almost the same: tokens look at each other, then each one works alone, again and again.
      </p>
      <p>
        One thing differs from GPT. GPT writes from left to right, so a word may not look at later words. A picture is there all at once, so
        every patch may look at every other patch.
      </p>
      <h2>How to use this page</h2>
      <p>
        Draw a digit or pick an example. Point at a token to follow it through the network, or at a circle to see who takes how much from whom.
        Click Embedding, Attention, MLP or Probabilities to see the real sums. Click empty space or press Escape to go back.
      </p>
      <p>
        The temperature is an experiment we added. A low value makes the answer look surer, a high value makes it look less sure. The scores stay
        the same.
      </p>
      <h2>How big is it?</h2>
      <p>
        This is torchvision's VisionTransformer class, made small and trained on {m.trainCount.toLocaleString('en')} handwritten digits. The
        well-known ViT-B/16 has the same parts, and many more of them.
      </p>
      <div className="vit-scroll">
        <table className="vit-table">
          <thead>
            <tr>
              <td />
              <th scope="col">This model</th>
              <th scope="col">ViT-B/16</th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ['Picture', `${m.image_size} × ${m.image_size}`, '224 × 224'],
                ['Patches', (m.image_size / m.patch_size) ** 2, 196],
                ['Numbers per token', m.hidden_dim, 768],
                ['Blocks', m.num_layers, 12],
                ['Heads per block', m.num_heads, 12],
                ['Possible answers', m.num_classes, '1,000'],
                ['Learned numbers', m.params.toLocaleString('en'), '86,567,656'],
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
      <h2>How good is it?</h2>
      <p>
        We tested it on {m.testCount} digits it had never seen. It read {Math.round(m.testAccuracy * m.testCount)} of them correctly, which is{' '}
        {pct(m.testAccuracy)}. Your own drawings can be harder for it, because they were not made like the training digits. It knows only ten
        answers, so it will call a star a digit too.
      </p>
    </>
  );
}
