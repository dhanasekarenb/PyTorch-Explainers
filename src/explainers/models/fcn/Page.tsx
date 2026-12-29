import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, usePack } from '../../ui';
import { Answer, H, MIDDLE, Mark, PITCH, Photos, Pick, TOP, W, fit, photoUrl, tenMid, useAnswer, type AnswerView } from './Answer';
import { EnlargeCard, SoftmaxCard, middleOf, under } from './Cards';
import { ClassCard, GapCard, HeadCard, IdeaCard, LAYERS, SizeCard, StageCard } from './OwnCards';
import { ROWS, SIDES, buildNet, type ModelMeta, type Net, type PhotoMeta, type Side } from './data';
import { strongest, type Cell } from './seg';

type View = { at: 'home' } | { at: 'stage'; col: number; row: number } | { at: 'gap'; stage: number } | { at: 'head'; row: number } | { at: 'idea' } | { at: 'size' } | AnswerView;

const TOUR: Array<TourStep & { view: View; side?: Side; photo?: string }> = [
  { view: { at: 'home' }, title: 'This is all of FCN', text: 'A photo goes in on the left. On the right, every single pixel gets a name: person, cat, table or one of 18 others. FCN means fully convolutional network. Point at the coloured photo and watch the numbers change.' },
  { view: { at: 'stage', col: 2, row: 4 }, title: 'A known body: ResNet-50', text: 'The first part is ResNet-50, a network that names whole photos. It turns the photo into maps. Each map is strong where the filters find something. The marked cell stands for the marked place in the photo.' },
  { view: { at: 'home' }, title: 'It stops shrinking', text: 'ResNet-50 makes its maps 32 times smaller than the photo. That is fine for one answer, but too coarse for outlines. This version stops at 8 times. The boxes under the columns show the real sizes on one scale.' },
  { view: { at: 'gap', stage: 3 }, title: 'Filters with gaps', left: true, text: 'If maps stay large, a filter covers less of the photo. So stage 3 and 4 spread their nine weights out. In stage 4 they read every fourth cell. The nine boxes on the photo are the real places.' },
  { view: { at: 'head', row: 4 }, title: 'The head begins', left: true, text: 'Now 2,048 maps become 512. A 3×3 filter weighs a cell and its neighbours in all maps. These are the real numbers behind one cell.' },
  { view: { at: 'idea' }, title: 'The big idea', text: 'A network that names photos ends with one set of class weights, used once. FCN uses the weights as a 1×1 filter that visits every cell. So each place gets its own answer, and where things are is not lost.' },
  { view: { at: 'class', index: 15 }, title: 'A score for “person”', text: 'At one cell, 512 values are multiplied by the 512 weights for “person” and added up. The 21 classes make 21 maps. Blue means yes, red means no.' },
  { view: { at: 'enlarge', index: 15 }, title: 'Back to the size of the photo', left: true, text: 'The class maps are small. Every pixel mixes the four nearest scores. Point at the coloured photo and see the four cells move.' },
  { view: { at: 'softmax' }, title: 'One winner per pixel', left: true, text: 'Softmax turns the 21 scores of a pixel into shares that add up to 100%. The largest share gives the pixel its colour.' },
  { view: { at: 'size' }, photo: 'flower', side: 520, title: 'Any size goes in', text: 'Without a fixed layer at the end, the photo can have any size. We ran four sizes with the same weights. The flower is only found when the photo is large enough. “Potted plant” is the nearest name the model knows.' },
  { view: { at: 'home' }, photo: 'astronaut', title: 'It is not always right', left: true, text: 'Look at the small patch at the top right of the photo. It is a model of a spacecraft, and FCN calls it a bottle. It knows only 20 kinds of things, and “spacecraft” is not one of them.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('fcn/model');
  return model.pack ? <Fcn model={model.pack} /> : <>{model.gate}</>;
}

function Fcn({ model }: { model: Pack<ModelMeta> }) {
  const { photos, classes } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`fcn/${id}`);
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo.pack), [model, photo?.pack]); // eslint-disable-line react-hooks/exhaustive-deps
  const [view, setView] = useState<View>({ at: 'home' });
  const [side, setSide] = useState<Side>(520);
  return (
    <NetPage
      title="FCN Explainer"
      tagline="See how a network names every pixel"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setSide(t?.side ?? 520);
        if (t?.photo) setId(t.photo);
        else if (t && s! < 9) setId('astronaut');
      }}
      controls={
        <>
          <Photos folder="fcn" photos={photos} value={id} onChange={setId} />
          <Choice label="Photo size" value={side} onChange={setSide} options={SIDES.map((s) => ({ value: s, label: String(s), title: `${s} pixels on the short side` }))} />
          <button type="button" className="xp-btn" onClick={() => setView({ at: 'size' })}>
            Compare sizes
          </button>
          {side !== 520 && (
            <span className="xp-muted" role="status">
              From the class maps on, you see the run at {side}
            </span>
          )}
        </>
      }
      article={<Reading model={model} id={id} classes={classes} />}
    >
      {photo && net ? <Board key={photo.id} {...{ model, photo: photo.pack, id: photo.id, net, view, setView, side, setSide }} /> : gate}
    </NetPage>
  );
}

const COLS_X = [170, 226, 282, 338, 394, 450];
const HEAD_X = 634;
const PHOTO_W = 128;
const MIDS = Array.from({ length: ROWS }, (_, r) => tenMid(r));

function Board({ model, photo, id, net, view, setView, side, setSide }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; id: string; net: Net; view: View; setView: (v: View) => void; side: Side; setSide: (s: Side) => void }) {
  const m = model.meta;
  const [pixel, setPixel] = useState<Cell | null>(null);
  const [over, setOver] = useState<string | null>(null);
  const a = useAnswer(net.runs[side], pixel);
  const src = photoUrl('fcn', id);
  const [h, w] = photo.meta.size;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const answer = view.at === 'class' || view.at === 'enlarge' || view.at === 'softmax' ? view : null;
  const limits = useMemo(() => net.columns.map((c) => Math.max(...c.maps.map(maxAbs)) * 0.7), [net]);
  const headLimit = useMemo(() => Math.max(...net.head.map(maxAbs)) * 0.8, [net]);
  const small = fit(h, w, [PHOTO_W, 150]);
  const photoTop = MIDDLE - small.h / 2;
  const names = ['conv1', 'pool', 'stage 1', 'stage 2', 'stage 3', 'stage 4'];
  const total = [64, 64, 256, 512, 1024, 2048];
  const sums = { model, photo, net, a, src, setPixel, onClose: back };
  // The sums of the head were recorded at the normal size.
  const open = (v: View) => {
    if (v.at === 'class' || v.at === 'head' || v.at === 'gap') setSide(520);
    setView(v);
  };
  const lit = (col: number, row: number) => home || (view.at === 'stage' && view.col === col && view.row === row) || (view.at === 'head' && col === 5 && row === m.pair[view.row]);
  const headLit = (r: number) => home || view.at === 'class' || view.at === 'idea' || (view.at === 'head' && view.row === r);
  const wins = under(a);
  // A sum card opens where its filter finds something. After that the pixel is free to move.
  useEffect(() => {
    const [map, rows, cols, edge] =
      view.at === 'head' ? [net.head[view.row], ...photo.meta.map, 1] : view.at === 'gap' ? [photo.get(`gap${view.stage}.z`).data, ...(photo.get(`gap${view.stage}.z`).shape as [number, number]), m.gap[view.stage].gap] : [null, 0, 0, 0];
    if (map) setPixel(middleOf(strongest(map, rows, cols, edge), rows, cols));
  }, [view, net]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Stage width={W} height={H} label="FCN, from photo to a name for every pixel" onBack={back}>
      <div className="fn-board">
        <Wires width={W} height={H}>
          {MIDS.map((y, r) => (
            <Wire key={r} d={curve(18 + PHOTO_W, MIDDLE, COLS_X[0], y)} state={home ? 'idle' : 'off'} />
          ))}
          {COLS_X.slice(1).flatMap((x, i) => MIDS.map((y, r) => <Wire key={`${i}-${r}`} d={`M${COLS_X[i] + 44} ${y}H${x}`} state={home ? 'idle' : 'off'} />))}
          {MIDS.flatMap((y, i) => MIDS.map((z, r) => <Wire key={`${i}-${r}`} d={curve(COLS_X[5] + 44, y, HEAD_X, z)} state={(view.at === 'head' && view.row === r) || (home && over === `head${r}`) ? 'on' : home ? 'idle' : 'off'} />))}
        </Wires>

        <Label x={18 + PHOTO_W / 2} y={photoTop - 44} w={140} name="photo" size={`(${h}, ${w}, 3)`} strong dim={!home} />
        <At x={18 + (PHOTO_W - small.w) / 2} y={photoTop} dim={!home}>
          <Pick h={h} w={w} size={small} pixel={a.at} label="The photo">
            <img src={src} alt="" className="fn-fill" />
            <Mark {...wins} rows={a.scores.rows} cols={a.scores.cols} />
          </Pick>
        </At>
        {home && (
          <Note x={16} y={photoTop + small.h + 10} w={136} align="center">
            The box is the cell under the chosen pixel. It can be followed through all maps.
          </Note>
        )}

        {net.columns.map((c, col) => {
          const s = fit(c.rows, c.cols, [44, 44]);
          const at = under(a, c.rows, c.cols);
          return (
            <div key={col}>
              <Label x={COLS_X[col] + 22} y={12} w={64} name={names[col]} size={`${total[col].toLocaleString('en')}${col ? '' : ' maps'}`} dim={!home && !(view.at === 'stage' && view.col === col)} />
              {c.maps.map((map, r) => (
                <Neuron
                  key={r}
                  x={COLS_X[col] + 22 - s.w / 2}
                  y={MIDS[r] - s.h / 2}
                  size={s.w}
                  height={s.h}
                  data={map}
                  rows={c.rows}
                  cols={c.cols}
                  limit={limits[col]}
                  label={`${LAYERS[col]}, map ${[m.first, m.first, ...m.stage][col][r]}`}
                  dim={!lit(col, r)}
                  active={view.at === 'stage' && view.col === col && view.row === r}
                  window={{ ...at }}
                  onOpen={() => open({ at: 'stage', col, row: r })}
                />
              ))}
              <Size x={COLS_X[col] + 22} real={photo.meta.sizes[col]} photo={[h, w]} dim={!home} />
              {col > 1 && (
                <At x={COLS_X[col] - 5} y={824} w={54} dim={!home && !(view.at === 'gap' && view.stage === col - 2)} className="nx-label">
                  <button type="button" data-nav="" tabIndex={-1} className="fn-step" aria-label={`Spacing of the filters in stage ${col - 1}`} onClick={() => open({ at: 'gap', stage: col - 2 })}>
                    <Dots gap={m.gap[col - 2].gap} />
                    <small>{m.gap[col - 2].gap === 1 ? 'no gaps' : `step ${m.gap[col - 2].gap}`}</small>
                  </button>
                </At>
              )}
            </div>
          );
        })}
        {home && (
          <>
            <Note x={16} y={782} w={136} align="right">
              Real sizes of the maps, on one scale
            </Note>
            <Note x={150} y={838} w={116} align="right">
              Spacing of the filters
            </Note>
          </>
        )}

        <At x={548} y={16} w={70} dim={!home && view.at !== 'head'} className="fn-op">
          3×3 filters
        </At>
        <Label x={HEAD_X + 28} y={12} w={110} name="head" size={`(${photo.meta.map.join(', ')}, 512)`} strong dim={!home && view.at !== 'head' && view.at !== 'class' && view.at !== 'idea'} />
        {net.head.map((map, r) => {
          const [rows, cols] = photo.meta.map;
          const s = fit(rows, cols, [56, 48]);
          return (
            <Neuron key={r} x={HEAD_X + 28 - s.w / 2} y={MIDS[r] - s.h / 2} size={s.w} height={s.h} data={map} rows={rows} cols={cols} limit={headLimit} label={`Head, map ${m.head[r]}`} dim={!headLit(r)} active={view.at === 'head' && view.row === r} window={under(a, rows, cols)} onOver={(on) => setOver(on ? `head${r}` : null)} onOpen={() => open({ at: 'head', row: r })} />
          );
        })}
        <At x={704} y={800} w={96} dim={!home && view.at !== 'idea'} className="nx-label">
          <button type="button" data-nav="" tabIndex={-1} className="fn-step" onClick={() => open({ at: 'idea' })}>
            <b>1×1 filters</b>
            <small>the big idea</small>
          </button>
        </At>

        <Answer a={a} src={src} names={m.classes} view={answer} dim={!home && !answer && view.at !== 'idea' && view.at !== 'size'} setPixel={setPixel} open={open} from={HEAD_X + 56} fromMids={MIDS} />

        {view.at === 'stage' && <StageCard {...sums} col={view.col} row={view.row} x={COLS_X[view.col] + 64} onGap={() => open({ at: 'gap', stage: view.col - 2 })} />}
        {view.at === 'gap' && <GapCard {...sums} stage={view.stage} onStage={(stage) => setView({ at: 'gap', stage })} />}
        {view.at === 'head' && <HeadCard {...sums} row={view.row} />}
        {view.at === 'idea' && <IdeaCard {...sums} />}
        {view.at === 'size' && <SizeCard {...sums} side={side} onSide={setSide} />}
        {view.at === 'class' && <ClassCard {...sums} index={view.index} />}
        {view.at === 'enlarge' && <EnlargeCard a={a} index={view.index} names={m.classes} setPixel={setPixel} onIndex={(index) => setView({ at: 'enlarge', index })} onClose={back} />}
        {view.at === 'softmax' && <SoftmaxCard a={a} names={m.classes} onClose={back} />}
      </div>
    </Stage>
  );
}

/** The real sizes of the maps, all drawn on one scale. */
export function Size({ x, real, photo, dim }: { x: number; real: [number, number]; photo: [number, number]; dim: boolean }) {
  const s = Math.min(54 / photo[0], 88 / photo[1]);
  return (
    <At x={x - 27} y={TOP + 21 * PITCH - 1} w={54} h={48} dim={dim} className="fn-size">
      <small>1/{Math.round(photo[0] / real[0])}</small>
      <i style={{ width: real[1] * s, height: real[0] * s }} />
    </At>
  );
}
/** Nine dots, spaced like the filter. */
export function Dots({ gap }: { gap: number }) {
  return (
    <svg width="26" height="26" viewBox="-13 -13 26 26" aria-hidden="true">
      {[-1, 0, 1].flatMap((r) => [-1, 0, 1].map((c) => <rect key={`${r}${c}`} x={c * gap * 2.6 - 1.2} y={r * gap * 2.6 - 1.2} width="2.4" height="2.4" fill="currentColor" />))}
    </svg>
  );
}

function Reading({ model, id, classes }: { model: Pack<ModelMeta>; id: string; classes: string[] }) {
  const m = model.meta;
  const credit = m.photos.find((p) => p.id === id)!.credit;
  const million = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  return (
    <>
      <h2>What is FCN?</h2>
      <div className="fn-intro">
        <div className="fn-photo-big">
          <img src={photoUrl('fcn', id)} alt="" />
          <p className="xp-source">Photo: {credit}</p>
        </div>
        <p>
          FCN is a network that gives every pixel of a photo a name. This is called semantic segmentation. It does not count things: two people
          side by side become one area called “person”.
        </p>
        <p>
          Jonathan Long, Evan Shelhamer and Trevor Darrell presented it in the paper “Fully Convolutional Networks for Semantic Segmentation”
          (2014, CVPR 2015). They took networks that name whole photos and turned their last layers into convolutions.
        </p>
      </div>
      <h2>Why does the swap work?</h2>
      <p>
        A fully connected layer has one weight for each input number, so it needs an input of a fixed size and gives one answer. A 1×1 filter does
        the same sum, but at one cell at a time, with the same weights everywhere. Nothing new has to be invented: the answer for one photo becomes
        a grid of answers. And because no layer has a fixed size, the photo can be small or large.
      </p>
      <h2>What PyTorch's version does differently</h2>
      <p>
        The paper's networks make their maps 32 times smaller than the photo. To get finer outlines, the paper adds skip connections: scores from
        earlier, larger maps are added to the enlarged late ones. Torchvision's FCN does not have these. It keeps the maps at an eighth of the photo
        instead. Stage 3 and stage 4 do not shrink. From their second block on, their 3×3 filters read every second and every fourth cell. At the
        end the model enlarges once, by 8, with a plain mix of four neighbours.
      </p>
      <p>
        <a href="#/lraspp">LRASPP</a> does add an earlier, sharper map at the end. <a href="#/deeplabv3">DeepLabV3</a> is all about filters with gaps.
      </p>
      <h2>The numbers</h2>
      <div className="fn-scroll">
        <table className="fn-facts">
          <tbody>
            <tr>
              <th scope="row">Weights in use</th>
              <td>{million(m.cost.params)}</td>
            </tr>
            <tr>
              <th scope="row">Of these, in the two layers of the head</th>
              <td>{million(m.headParams)}</td>
            </tr>
            <tr>
              <th scope="row">Multiplications for a photo of 520 × 520</th>
              <td>{(m.cost.mults / 1e9).toFixed(0)} billion</td>
            </tr>
            <tr>
              <th scope="row">Pixels named correctly</th>
              <td>{m.metrics.pixel_acc}%</td>
            </tr>
            <tr>
              <th scope="row">Overlap with the true areas, averaged over the classes (mean IoU)</th>
              <td>{m.metrics.miou}%</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        The last two rows are published with torchvision's weights, measured on COCO val2017 photos with the 20 Pascal VOC classes. We counted the first three
        in the model. They leave out a second small head that only helps during training. With it there are {million(m.allParams)} weights.
      </p>
      <p>
        Many pixels are background, so being right about pixels is easier than it sounds. The overlap is stricter: for each class it divides the pixels that
        are right by all pixels that are in the true area, in the guessed area or in both.
      </p>
      <h2>The experiment: four sizes</h2>
      <p>
        We gave the model each photo at 130, 260, 520 and 780 pixels on the short side. It runs at every size without a change. But the answer moves. The flower
        is background at 130 and 260 and becomes “potted plant” at 520 and 780. The cat keeps its outline at all sizes, but at 780 about 5% of the
        photo is called “dog”. Bigger is not simply better.
      </p>
      <h2>The names it knows</h2>
      <p>{classes.slice(1).join(', ')}. Everything else should be background. The model has no way to say “I do not know”.</p>
      <h2>How to use this page</h2>
      <p>
        Point at the coloured photo to read any pixel. Click a class map, a score or the word softmax to see the sums behind it, and any other picture to see where it
        comes from. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and
        Enter to open. The coloured photo is one more Tab stop, and there the arrow keys move the pixel.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />. The classes have colours of their own, always
        with their name.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's FCN with a ResNet-50 body and its published weights. All maps and scores were saved from PyTorch, because the model
        is too big to load here. Your browser enlarges the 21 maps, calculates softmax and picks the winner for all pixels,
        270,400 of them in the first photo. We checked this against PyTorch. You can explore these four photos, but not add your own.
      </p>
      <p>The rocket and the temple from the other explainers are not here, because this model finds almost nothing it knows in them.</p>
    </>
  );
}
