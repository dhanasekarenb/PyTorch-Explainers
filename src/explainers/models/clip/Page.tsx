import { useMemo, useState } from 'react';
import { softmax } from '../../engine/math';
import type { Pack } from '../../engine/pack';
import { At, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, usePack } from '../../ui';
import { useLook, usePaint, whole } from '../unet/parts';
import { ArrowCard, LearnCard, LookCard, PairCard, PatchCard, ShareCard, ShuffleCard, WordCard } from './Cards';
import { LAYERS, clean, degrees, dot, lookAll, part, toArrow, type Meta, type Tower } from './model';
import { Fan, Shot } from './parts';
import '../unet/unet.css';
import './clip.css';

type View = { at: 'home' } | { at: 'patch' | 'word'; i: number } | { at: 'look'; tower: Tower; layer: number } | { at: 'arrow'; tower: Tower } | { at: 'pair' | 'share' | 'learn' | 'shuffle' };
type Show = 'sim' | 'share';
interface Step extends TourStep {
  view: View;
  photo?: number;
  say?: number;
  show?: Show;
  look?: number;
}
const TOUR: Step[] = [
  { view: { at: 'home' }, look: 0, title: 'What is CLIP?', text: 'A network with two towers. One reads a photo, the other reads a sentence. Both end with an arrow, and arrows that belong together should point the same way.' },
  { view: { at: 'patch', i: 1 }, title: 'The photo tower', text: 'The photo is cut into 49 patches. Filters turn each patch into a list of numbers, like a word in a sentence.' },
  { view: { at: 'look', tower: 'photo', layer: 11 }, left: true, title: 'A summary collects', text: 'Twelve layers of attention follow. One extra place, the summary, collects what matters from the patches. Bright patches got a bigger share.' },
  { view: { at: 'word', i: 6 }, title: 'The sentence tower', text: 'Each word becomes a list of numbers from a big learned table. The numbers of its place are added, so the network can know the order.' },
  { view: { at: 'look', tower: 'text', layer: 11 }, title: 'The end mark reads', text: 'Here the place that collects is the end mark. It stands last, so it can read all words before it.' },
  { view: { at: 'arrow', tower: 'photo' }, title: 'An arrow of 512 numbers', text: 'The summary is turned into 512 numbers and made exactly 1 long. The sentence gets the same treatment. Now both live on the same map.' },
  { view: { at: 'pair' }, title: 'Compare two arrows', text: 'Multiply the arrows number by number and add everything. The sum is high when they point the same way.' },
  { view: { at: 'home' }, look: 900, left: true, title: 'All with all', text: 'Every photo is compared with every sentence. Look at the diagonal: about 0.30 for the right pairs, and less for the others. The differences are small, but steady.' },
  { view: { at: 'share' }, title: 'Small differences, clear answer', text: 'The similarities are multiplied by 100 before softmax. That turns 0.31 against 0.22 into almost 100%. Move the factor to see what it does.' },
  { view: { at: 'learn' }, title: 'Learning from pairs', text: 'Nobody gave CLIP a list of object names. It learned from pictures and the texts that came with them: find the right partner in a big batch.' },
  { view: { at: 'shuffle' }, photo: 3, say: 3, title: 'Shuffle the words', text: 'We mixed the words of each sentence. The right photo still won every time. “A green flower and orange leaves” also scores nearly as high as the true sentence.' },
  { view: { at: 'home' }, look: 0, title: 'Your turn', text: 'Choose a photo and a sentence, open any layer, or switch the grid to shares.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('clip/model');
  if (!pack) return gate;
  return <Clip pack={pack} />;
}

function Clip({ pack }: { pack: Pack<Meta> }) {
  const m = pack.meta;
  const [photo, setPhoto] = useState(0);
  const [text, setText] = useState(0);
  const [show, setShow] = useState<Show>('sim');
  const [scale, setScale] = useState(m.scale);
  const [view, setView] = useState<View>({ at: 'home' });
  const [look, setLook] = useState<number | null>(null);
  useLook(look, W);
  return (
    <NetPage
      title="CLIP Explainer"
      tagline="Pictures and words on the same map"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setPhoto(t?.photo ?? 0);
        setText(t?.say ?? 0);
        setShow(t?.show ?? 'sim');
        setScale(m.scale);
        setLook(t?.look ?? null);
      }}
      controls={
        <>
          <div className="un-thumbs">
            <Choice label="Photo" hideLabel value={photo} onChange={setPhoto} options={m.photos.map((n, i) => ({ value: i, title: n, label: <Shot pack={pack} i={i} size={38} /> }))} />
          </div>
          <label className="cl-choose">
            Sentence{' '}
            <select value={text} onChange={(ev) => setText(Number(ev.target.value))}>
              {m.sentences.map((s, i) => (
                <option key={s} value={i}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <Choice label="Grid shows" value={show} onChange={setShow} options={[{ value: 'sim', label: 'Similarity' }, { value: 'share', label: 'Share' }]} />
        </>
      }
      article={<Article m={m} />}
    >
      <Board {...{ pack, photo, setPhoto, text, setText, show, scale, setScale, view, setView }} />
    </NetPage>
  );
}

const W = 1560;
const H = 768;
const X = { in: 14, patch: 214, layers: 344, arrow: 762, grid: 890 };
const PHOTO = { y: 60, s: 168 };
const PMID = PHOTO.y + PHOTO.s / 2;
const TEXT_Y = 392;
const ROW = 20;
const T = 44;
const LAYER = { s: 56, step: 64 };
const ARROW = { w: 64, h: 128 };
const GRID = { label: 340, w: 52, h: 36, y: 96 };

interface BoardProps {
  pack: Pack<Meta>;
  photo: number;
  setPhoto: (i: number) => void;
  text: number;
  setText: (i: number) => void;
  show: Show;
  scale: number;
  setScale: (v: number) => void;
  view: View;
  setView: (v: View) => void;
}
function Board({ pack, photo, setPhoto, text, setText, show, scale, setScale, view, setView }: BoardProps) {
  const m = pack.meta;
  const paint = usePaint();
  const home = view.at === 'home';
  const back = () => setView({ at: 'home' });
  const photos = useMemo(() => m.photos.map((_, i) => toArrow(pack, 'photo', part(pack, 'photo.state', i))), [pack, m]);
  const texts = useMemo(() => m.sentences.map((_, i) => toArrow(pack, 'text', part(pack, 'text.state', i))), [pack, m]);
  const arrows = useMemo(() => photos.map((a) => a.arrow), [photos]);
  const sim = useMemo(() => photos.map((a) => texts.map((t) => dot(a.arrow, t.arrow))), [photos, texts]);
  const shares = useMemo(() => sim.map((r) => softmax(r.map((v) => v * scale))), [sim, scale]);
  const seen = useMemo(() => Array.from({ length: LAYERS }, (_, l) => lookAll(pack, 'photo', photo, l).slice(1)), [pack, photo]);
  const read = useMemo(() => Array.from({ length: LAYERS }, (_, l) => lookAll(pack, 'text', text, l)), [pack, text]);
  const patches = useMemo(() => Array.from({ length: 8 }, (_, k) => part(pack, 'patch', photo, k)), [pack, photo]);
  const tokens = m.tokens[text];
  const n = tokens.length;
  const tall = n * ROW;
  const TMID = TEXT_Y + tall / 2;
  const words = useMemo(() => {
    const all = new Float32Array(n * 24);
    for (let t = 0; t < n; t++) all.set(part(pack, 'words', text, t).map((v, i) => v + pack.get('places').data[t * 24 + i]), t * 24);
    return all;
  }, [pack, text, n]);

  const id = view.at === 'look' ? `look-${view.tower}` : view.at === 'arrow' ? `arrow-${view.tower}` : view.at;
  const READS: Record<string, string[]> = {
    patch: ['photo'], 'look-photo': ['photo', 'patch'], 'arrow-photo': ['look-photo'], word: ['tokens'], 'look-text': ['tokens', 'word'], 'arrow-text': ['look-text'],
    pair: ['photo', 'tokens', 'arrow-photo', 'arrow-text', 'grid'], share: ['grid', 'photo'], learn: ['grid'], shuffle: ['grid'],
  };
  const off = (key: string) => !home && key !== id && !READS[id]?.includes(key);
  const wire = (to: string) => (home ? 'idle' : to === id ? 'on' : 'off');
  const cellY = GRID.y + text * GRID.h + 16;
  const four = [0, 1, 2, 3];
  const gridX = X.grid + GRID.label;
  const deg = degrees(sim[photo][text]);
  const strongest = sim[photo].indexOf(Math.max(...sim[photo]));
  return (
    <Stage width={W} height={H} label="CLIP: a photo tower and a sentence tower that meet in a grid" onBack={back}>
      <Wires width={W} height={H}>
        {four.map((r) => (
          <Wire key={`a${r}`} d={curve(X.in + PHOTO.s, PMID, X.patch, PMID - 70 + r * 47)} state={wire('patch')} />
        ))}
        {four.map((r) => (
          <Wire key={`b${r}`} d={curve(X.patch + 91, PMID - 70 + r * 47, X.layers, PMID - 36 + (r > 1 ? 72 : 0))} state={wire('look-photo')} />
        ))}
        {[-36, 36].map((dy) => (
          <Wire key={`c${dy}`} d={curve(X.layers + LAYER.step * 6 - 8, PMID + dy, X.arrow, PMID)} state={wire('arrow-photo')} width={2} />
        ))}
        {tokens.map((_, i) => (
          <Wire key={`d${i}`} d={`M${X.in + 118} ${TEXT_Y + i * ROW + 9}H${X.patch - 20}`} state={wire('word')} />
        ))}
        {tokens.map((_, i) => (
          <Wire key={`e${i}`} d={`M${X.patch + 91} ${TEXT_Y + i * ROW + 9}H${X.layers}`} state={wire('look-text')} />
        ))}
        <Wire d={curve(X.layers + LAYER.step * 6 - 8, TEXT_Y + tall - 11, X.arrow, TMID)} state={wire('arrow-text')} width={2} />
        <Wire d={curve(X.arrow + ARROW.w, PMID, X.grid + 14, cellY)} state={home ? 'idle' : view.at === 'pair' ? 'on' : 'off'} width={3} />
        <Wire d={curve(X.arrow + ARROW.w, TMID, X.grid + 14, cellY)} state={home ? 'idle' : view.at === 'pair' ? 'on' : 'off'} width={3} />
      </Wires>

      <At x={X.in} y={6} className="un-side" dim={!home}>
        Photo tower
      </At>
      <At x={X.in} y={PHOTO.y - 20} w={PHOTO.s} className="un-name" dim={off('photo')}>
        {m.photos[photo]}
      </At>
      <At x={X.in} y={PHOTO.y} dim={off('photo')}>
        <button type="button" data-nav="" tabIndex={-1} className="cl-photo" aria-label="The photo, cut into 49 patches" onClick={() => setView({ at: 'patch', i: 0 })}>
          <Shot pack={pack} i={photo} size={PHOTO.s}>
            <span className="cl-lines" />
          </Shot>
        </button>
      </At>
      <At x={X.in} y={PHOTO.y + PHOTO.s + 3} w={PHOTO.s} className="un-size" dim={off('photo')}>
        224×224, 49 patches
      </At>
      <At x={X.patch - 20} y={PMID - 112} w={131} className="un-name" dim={off('patch')}>
        <span data-on={id === 'patch' || undefined}>patches to numbers</span>
      </At>
      {patches.map((d, k) => {
        const mine = view.at === 'patch' && view.i === k;
        return <Neuron key={k} x={X.patch + (k % 2) * (T + 3)} y={PMID - 92 + Math.floor(k / 2) * (T + 3)} size={T} data={d} rows={7} cols={7} limit={maxAbs(d)} label={`Patch filter ${m.drawn[k]} of 768`} dim={off('patch') || (view.at === 'patch' && !mine)} active={mine} onOpen={() => setView({ at: 'patch', i: k })} />;
      })}
      <At x={X.patch - 20} y={PMID + 96} w={131} className="un-size" dim={off('patch')}>
        7×7, 768 filters
      </At>
      <At x={X.layers} y={PMID - 112} w={LAYER.step * 6 - 8} className="un-name" dim={off('look-photo')}>
        <span data-on={id === 'look-photo' || undefined}>12 layers: where the summary looks</span>
      </At>
      {seen.map((d, l) => {
        const mine = view.at === 'look' && view.tower === 'photo' && view.layer === l;
        const [x, y] = [X.layers + (l % 6) * LAYER.step, PMID - 74 + Math.floor(l / 6) * 82];
        return (
          <div key={l}>
            <Neuron x={x} y={y} size={LAYER.s} data={d} rows={7} cols={7} scale="share" limit={maxAbs(d)} label={`Photo tower, layer ${l + 1}`} dim={off('look-photo') || (id === 'look-photo' && !mine)} active={mine} onOpen={() => setView({ at: 'look', tower: 'photo', layer: l })} />
            <At x={x} y={y + LAYER.s + 2} w={LAYER.s} className="un-size" dim={off('look-photo')}>
              {l + 1}
            </At>
          </div>
        );
      })}
      <At x={X.arrow - 30} y={PMID - ARROW.h / 2 - 20} w={ARROW.w + 60} className="un-name" dim={off('arrow-photo')}>
        <span data-on={id === 'arrow-photo' || undefined}>photo arrow</span>
      </At>
      <Neuron x={X.arrow} y={PMID - ARROW.h / 2} size={ARROW.w} height={ARROW.h} data={photos[photo].arrow} rows={32} cols={16} limit={0.12} label="The photo arrow: 512 numbers" dim={off('arrow-photo')} active={id === 'arrow-photo'} onOpen={() => setView({ at: 'arrow', tower: 'photo' })} />
      <At x={X.arrow - 30} y={PMID + ARROW.h / 2 + 3} w={ARROW.w + 60} className="un-size" dim={off('arrow-photo')}>
        512 numbers
      </At>

      <At x={X.in} y={TEXT_Y - 58} className="un-side" dim={!home}>
        Sentence tower
      </At>
      <At x={X.in} y={TEXT_Y - 20} w={118} className="un-name" dim={off('tokens')}>
        pieces
      </At>
      {tokens.map((t, i) => (
        <At key={i} x={X.in} y={TEXT_Y + i * ROW} w={118} dim={off('tokens')}>
          <button type="button" data-nav="" tabIndex={-1} className="cl-word" data-end={i === 0 || i === n - 1 || undefined} onClick={() => setView({ at: 'word', i })}>
            {clean(t)}
          </button>
        </At>
      ))}
      <At x={X.patch - 20} y={TEXT_Y - 20} w={111} className="un-name" dim={off('word')}>
        <span data-on={id === 'word' || undefined}>words to numbers</span>
      </At>
      <Neuron x={X.patch - 20} y={TEXT_Y} size={111} height={tall - 2} data={words} rows={n} cols={24} limit={maxAbs(words) * 0.4} label="Each word as a list of numbers" dim={off('word')} active={id === 'word'} onOpen={() => setView({ at: 'word', i: Math.min(6, n - 2) })} />
      <At x={X.patch - 20} y={TEXT_Y + tall + 1} w={111} className="un-size" dim={off('word')}>
        24 of 512 drawn
      </At>
      <At x={X.layers} y={TEXT_Y - 20} w={LAYER.step * 6 - 8} className="un-name" dim={off('look-text')}>
        <span data-on={id === 'look-text' || undefined}>12 layers: what the end mark reads</span>
      </At>
      {read.map((d, l) => {
        const mine = view.at === 'look' && view.tower === 'text' && view.layer === l;
        return (
          <div key={l}>
            <Neuron x={X.layers + l * 32} y={TEXT_Y} size={24} height={tall - 2} data={d} rows={n} cols={1} scale="share" limit={1} label={`Sentence tower, layer ${l + 1}`} dim={off('look-text') || (id === 'look-text' && !mine)} active={mine} onOpen={() => setView({ at: 'look', tower: 'text', layer: l })} />
            <At x={X.layers + l * 32} y={TEXT_Y + tall + 1} w={24} className="un-size" dim={off('look-text')}>
              {l + 1}
            </At>
          </div>
        );
      })}
      <At x={X.arrow - 30} y={TMID - ARROW.h / 2 - 20} w={ARROW.w + 60} className="un-name" dim={off('arrow-text')}>
        <span data-on={id === 'arrow-text' || undefined}>sentence arrow</span>
      </At>
      <Neuron x={X.arrow} y={TMID - ARROW.h / 2} size={ARROW.w} height={ARROW.h} data={texts[text].arrow} rows={32} cols={16} limit={0.12} label="The sentence arrow: 512 numbers" dim={off('arrow-text')} active={id === 'arrow-text'} onOpen={() => setView({ at: 'arrow', tower: 'text' })} />
      <At x={X.arrow - 30} y={TMID + ARROW.h / 2 + 3} w={ARROW.w + 60} className="un-size" dim={off('arrow-text')}>
        512 numbers
      </At>

      <At x={X.grid + 20} y={6} className="un-side" dim={off('grid')}>
        {show === 'sim' ? 'Similarity of all arrows' : 'Share of each sentence, per photo'}
      </At>
      {m.photos.map((name, i) => (
        <At key={name} x={gridX + i * GRID.w + 1} y={GRID.y - 54} dim={off('grid')}>
          <button type="button" data-nav="" tabIndex={-1} className="cl-head" aria-pressed={i === photo} aria-label={`Photo: ${name}`} onClick={() => setPhoto(i)}>
            <Shot pack={pack} i={i} size={48} />
          </button>
        </At>
      ))}
      {m.sentences.map((s, j) => (
        <div key={s}>
          <At x={X.grid + 16} y={GRID.y + j * GRID.h} w={GRID.label - 16} dim={off('grid')} style={{ textAlign: 'right' }}>
            <button type="button" data-nav="" tabIndex={-1} className="cl-row" aria-pressed={j === text} onClick={() => setText(j)}>
              {s}
            </button>
          </At>
          {m.photos.map((name, i) => (
            <At key={name} x={gridX + i * GRID.w + 1} y={GRID.y + j * GRID.h} dim={off('grid')}>
              <button type="button" data-nav="" tabIndex={-1} className="cl-cell" aria-pressed={i === photo && j === text} aria-label={`${name} and “${s}”: ${show === 'sim' ? num(sim[i][j], 3) : pct(shares[i][j])}`} style={show === 'sim' ? paint(sim[i][j] / 0.35, 'signed') : paint(shares[i][j], 'share')} onClick={() => (setPhoto(i), setText(j), setView({ at: show === 'sim' ? 'pair' : 'share' }))}>
                {show === 'sim' ? num(sim[i][j]) : `${Math.round(shares[i][j] * 100)}%`}
              </button>
            </At>
          ))}
        </div>
      ))}
      <At x={X.grid + 30} y={496} dim={off('grid')}>
        <Fan angles={sim[photo].map(degrees)} chosen={text} size={236} names={m.sentences} />
      </At>
      <At x={X.grid + 300} y={492} w={350} dim={off('grid')} className="cl-says">
        <p>
          The angle between the photo’s arrow and this sentence’s arrow is {num(deg, 1)}°, so the similarity is <b>{num(sim[photo][text], 3)}</b>. The other sentences are drawn thin.
        </p>
        <p>
          Best sentence for this photo: “{m.sentences[strongest]}” with <b>{pct(shares[photo][strongest])}</b>.
        </p>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'share' })}>
          From similarity to share
        </button>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'learn' })}>
          How did it learn this?
        </button>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'shuffle' })}>
          Shuffle the words
        </button>
      </At>
      <Note x={X.in} y={H - 62} w={420}>
        Eight patch filters are drawn. In the layers, stronger purple means a bigger share.
      </Note>

      {view.at === 'patch' && <PatchCard x={X.layers - 20} y={40} pack={pack} photo={photo} k={view.i} onClose={back} />}
      {view.at === 'word' && <WordCard x={X.layers - 20} y={330} pack={pack} text={text} at={Math.min(view.i, n - 1)} onClose={back} />}
      {view.at === 'look' && <LookCard key={view.tower} x={X.arrow - 20} y={40} pack={pack} tower={view.tower} which={view.tower === 'photo' ? photo : text} layer={view.layer} onLayer={(layer) => setView({ ...view, layer })} onClose={back} />}
      {view.at === 'arrow' && <ArrowCard key={`${view.tower}${photo}${text}`} x={X.arrow + ARROW.w + 24} y={50} pack={pack} tower={view.tower} a={view.tower === 'photo' ? photos[photo] : texts[text]} onClose={back} />}
      {view.at === 'pair' && <PairCard key={`${photo}-${text}`} x={X.arrow - 660} y={110} {...{ pack, photo, text }} a={photos[photo].arrow} b={texts[text].arrow} onClose={back} />}
      {view.at === 'share' && <ShareCard x={X.arrow - 540} y={90} {...{ pack, photo, scale }} sims={sim[photo]} onScale={setScale} onClose={back} />}
      {view.at === 'learn' && <LearnCard x={X.arrow - 540} y={60} {...{ pack, sim }} onClose={back} />}
      {view.at === 'shuffle' && <ShuffleCard x={X.arrow - 560} y={40} {...{ pack, photo, arrows }} onPhoto={(i) => (setPhoto(i), setText(i))} onClose={back} />}
    </Stage>
  );
}

function Article({ m }: { m: Meta }) {
  const c = m.counts;
  return (
    <>
      <h2>What is CLIP?</h2>
      <p>
        CLIP stands for contrastive language-image pre-training. OpenAI published it in 2021. It does not write captions and it does not draw. It only
        answers one question: how well do this picture and this text fit together?
      </p>
      <h2>What is it good for?</h2>
      <p>
        You can sort photos into groups that you describe in words, without training again. You can search photos with a sentence. Other models use its
        arrows too: the first versions of <a href="#/stable-diffusion">Stable Diffusion</a> read your words with a CLIP text tower.
      </p>
      <h2>The two towers</h2>
      <p>
        Both are transformers with 12 layers. The photo tower is a <a href="#/vit">Vision Transformer</a>. This one is called ViT-B/32, because its patches are
        32 pixels wide. The sentence tower reads from left to right, like <a href="#/transformer">GPT-style models</a>, and holds at most 77 pieces.
      </p>
      <h2>What we tried</h2>
      <p>
        We mixed the words of six sentences, {m.tries} times each. The average similarity fell, for example from {num(m.shuffle[3].normal, 3)} to {num(m.shuffle[3].mean, 3)} for the
        flower, but the right photo stayed first in all {m.shuffle.reduce((t, s) => t + s.kept, 0)} cases. That is six easy photos and not a general test. It fits a known weak point: CLIP
        often notices which things are named, but not who does what to whom, or which colour belongs to which thing.
      </p>
      <h2>Be careful with its answers</h2>
      <p>
        CLIP learned from texts on the internet, with all their errors and prejudices. OpenAI’s own notes advise against using it to sort or judge people. We
        use only neutral sentences here.
      </p>
      <h2>What is real here</h2>
      <p>
        All numbers come from OpenAI’s published weights, run in PyTorch on six photos and ten sentences. The attention scores and the last state of each
        tower are recorded. Your browser calculates the rest: patches, shares, arrows, similarities and softmax. We checked these against PyTorch. New sentences are not
        possible here, because the whole model has {whole(c.all)} numbers.
      </p>
      <div className="un-scroll">
        <table className="un-read">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Learned numbers</th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ['Photo: patch filters', c.patches],
                ['Photo: summary, places, 12 layers', c.photoRest],
                ['Photo: weights for the arrow', c.photoProject],
                ['Sentence: tables of pieces and places', c.words],
                ['Sentence: 12 layers', c.textRest],
                ['Sentence: weights for the arrow', c.textProject],
                ['The factor before softmax', 1],
                ['Together', c.all],
              ] as const
            ).map(([n, v]) => (
              <tr key={n}>
                <th scope="row">{n}</th>
                <td>{whole(v)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Model: CLIP ViT-B/32 by OpenAI. Photos: {m.photos.map((p) => `${p}: ${m.credits[p]}`).join('; ')}.
      </p>
      <h2>How to use this page</h2>
      <p>
        Choose a photo and a sentence above or in the grid. Click a number in the grid to compare its two arrows. Click any layer to see where it looks.
        Escape or a click on empty space goes back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, shares <Key scale="share" low="0%" high="100%" />, and for weights <Key scale="weight" low="negative" high="positive" />
      </p>
    </>
  );
}
