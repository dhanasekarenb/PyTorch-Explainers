import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, usePack } from '../../ui';
import { Answer, H, MAPS_X, MAP_BOX, MIDDLE, Mark, Photos, Pick, TOP, W, fit, photoUrl, rowMid, tenMid, useAnswer, type AnswerView } from '../fcn/Answer';
import { EnlargeCard, SoftmaxCard, middleOf, under } from '../fcn/Cards';
import { CLASSES, strongest, type Cell } from '../fcn/seg';
import { BodyCard, CostCard, DialCard, MapCard, RUN_NAMES, RunCard, ScoreCard, SumCard, TurnedCard } from './Cards';
import { CHANGES, buildNet, type Change, type ModelMeta, type Net, type PhotoMeta } from './data';
import './lraspp.css';

type View = { at: 'home' | 'runs' | 'cost' } | { at: 'body'; col: number; row: number } | { at: 'map' | 'dial' | 'turned'; row: number } | { at: 'late' | 'early'; index: number } | AnswerView;

const TOUR: Array<TourStep & { view: View; change?: Change; photo?: string }> = [
  { view: { at: 'home' }, title: 'This is all of LRASPP', text: 'A photo goes in on the left, and on the right every pixel has a name. The part that does the naming is tiny. It has two tricks: a set of dials, and a short cut for sharp early maps.' },
  { view: { at: 'body', col: 4, row: 2 }, title: 'What is in the photo?', text: 'The body, MobileNet V3, turns the photo into 960 small maps. They tell well what is there, but one cell stands for about 16 × 16 pixels.' },
  { view: { at: 'map', row: 0 }, title: 'From 960 maps to 128', left: true, text: 'A 1×1 filter weighs all 960 maps at one cell. 128 of them make 128 new maps. There is no 3×3 filter in this head at all.' },
  { view: { at: 'dial', row: 0 }, title: 'A dial for each map', left: true, text: 'A second way looks at the whole photo at once: it averages every map to one number. From these averages come 128 dials between 0 and 1.' },
  { view: { at: 'turned', row: 0 }, title: 'Turn it down', text: 'Each map is multiplied by its dial. A dial near 1 keeps the map, a dial near 0 almost removes it, at every place of the photo.' },
  { view: { at: 'late', index: 15 }, title: 'The late score', text: 'A 1×1 filter turns the 128 maps into one map of scores for each class. This table is one of its sums, for the marked cell.' },
  { view: { at: 'early', index: 15 }, title: 'The early score', text: 'The orange way starts at the third column of the body. Those 40 maps are twice as fine. They skip everything else and get scores of their own.' },
  { view: { at: 'class', index: 15 }, title: 'Add the two', text: 'Late plus early is the score. The late map says what is there, the early one adds detail. Point at the pictures to compare the numbers.' },
  { view: { at: 'softmax' }, title: 'One winner per pixel', left: true, text: 'The maps are enlarged 8 times. Softmax turns the 21 scores of each pixel into shares, and the largest one gives the name.' },
  { view: { at: 'runs' }, photo: 'coffee', change: 'dials1', title: 'What if no dial turns?', text: 'We held all dials at 1 and ran the model again. The whole table is gone: every pixel is now background. In this photo the model leans strongly on its dials.' },
  { view: { at: 'runs' }, photo: 'cat', change: 'noEarly', title: 'And without the early map?', text: 'Much less happens. Nearly all pixels keep their name. The pixels that change lie mostly near the outlines.' },
  { view: { at: 'cost' }, title: 'What do you save?', text: 'LRASPP needs a fifth of the multiplications of DeepLabV3, with the same kind of body. Its overlap is a little lower.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('lraspp/model');
  return model.pack ? <Lraspp model={model.pack} /> : <>{model.gate}</>;
}

function Lraspp({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`lraspp/${id}`);
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo.pack), [model, photo?.pack]); // eslint-disable-line react-hooks/exhaustive-deps
  const [view, setView] = useState<View>({ at: 'home' });
  const [change, setChange] = useState<Change>('full');
  return (
    <NetPage
      title="LRASPP Explainer"
      tagline="See how little it takes to name every pixel"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setChange(t?.change ?? 'full');
        if (t) setId(t.photo ?? 'astronaut');
      }}
      controls={
        <>
          <Photos folder="lraspp" photos={photos} value={id} onChange={setId} />
          <Choice label="Model" value={change} onChange={setChange} options={CHANGES.map((c) => ({ value: c, label: RUN_NAMES[c] }))} />
          <button type="button" className="xp-btn" onClick={() => setView({ at: 'runs' })}>
            Compare
          </button>
          <button type="button" className="xp-btn" onClick={() => setView({ at: 'cost' })}>
            Cost
          </button>
        </>
      }
      article={<Reading model={model} id={id} />}
    >
      {photo && net ? <Board key={photo.id} {...{ model, photo: photo.pack, id: photo.id, net, view, setView, change, setChange }} /> : gate}
    </NetPage>
  );
}

const PHOTO_W = 104;
const BODY_X = [136, 183, 230, 277, 330];
const BODY_BOX = [40, 40] as const;
const MAP_X = 430;
const DIAL_X = 494;
const TURN_X = 560;
const LATE_X = 640;
const EARLY_X = 722;
const TEN = Array.from({ length: 10 }, (_, r) => tenMid(r));
const ALL = Array.from({ length: CLASSES }, (_, k) => rowMid(k));
const WIDE_Y = 786;
const EARLY_Y = 818;

function Board({ model, photo, id, net, view, setView, change, setChange }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; id: string; net: Net; view: View; setView: (v: View) => void; change: Change; setChange: (c: Change) => void }) {
  const m = model.meta;
  const [pixel, setPixel] = useState<Cell | null>(null);
  const run = net.runs[change];
  const a = useAnswer(run.scores, pixel);
  const src = photoUrl('lraspp', id);
  const { low, high } = net;
  const [h, w] = photo.meta.size;
  const home = view.at === 'home';
  const wholeHead = home || view.at === 'runs' || view.at === 'cost';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const answer = view.at === 'class' || view.at === 'enlarge' || view.at === 'softmax' ? view : null;
  const limits = useMemo(() => {
    const top = (maps: Float32Array[]) => Math.max(...maps.map(maxAbs)) * 0.75;
    return { body: net.body.map((c) => top(c.maps)), maps: top(net.maps) };
  }, [net]);
  const small = fit(h, w, [PHOTO_W, 130]);
  const photoTop = MIDDLE - small.h / 2;
  const atHigh = under(a, high.rows, high.cols);
  const atLow = under(a, low.rows, low.cols);
  const sums = { model, photo, net, a, src, setPixel, onClose: back };
  // The sums belong to the model as it was trained.
  const open = (v: View) => {
    if (['dial', 'turned', 'late', 'early', 'class'].includes(v.at)) setChange('full');
    setView(v);
  };
  // These cards open where their map is strong.
  useEffect(() => {
    const map = view.at === 'map' || view.at === 'turned' ? net.maps[view.row] : null;
    if (map) setPixel(middleOf(strongest(map, high.rows, high.cols, 1), high.rows, high.cols));
  }, [view, net]); // eslint-disable-line react-hooks/exhaustive-deps

  const row = 'row' in view ? view.row : -1;
  const index = 'index' in view ? view.index : -1;
  const bodyLit = (col: number, r: number) => home || (view.at === 'body' && view.col === col && row === r) || (col === 4 && (view.at === 'map' || view.at === 'dial')) || (col === 2 && view.at === 'early');
  const mapLit = (r: number) => wholeHead || ((view.at === 'map' || view.at === 'turned') && row === r);
  const dialLit = (r: number) => wholeHead || ((view.at === 'dial' || view.at === 'turned') && row === r);
  const turnLit = (r: number) => wholeHead || view.at === 'late' || (view.at === 'turned' && row === r);
  const lateLit = (k: number) => wholeHead || ((view.at === 'late' || view.at === 'class') && index === k);
  const earlyLit = (k: number) => wholeHead || ((view.at === 'early' || view.at === 'class') && index === k);
  const wideWay = wholeHead || view.at === 'dial';
  const earlyWay = wholeHead || view.at === 'early';
  const box = fit(high.rows, high.cols, [44, 40]);
  const lateBox = fit(high.rows, high.cols, MAP_BOX);
  const earlyBox = fit(low.rows, low.cols, MAP_BOX);
  const flow = home ? 'idle' : 'off';
  return (
    <Stage width={W} height={H} label="LRASPP, from photo to a name for every pixel" onBack={back}>
      <div className="fn-board lr-board">
        <Wires width={W} height={H}>
          {TEN.map((y, r) => (
            <Wire key={r} d={curve(14 + PHOTO_W, MIDDLE, BODY_X[0], y)} state={flow} />
          ))}
          {BODY_X.slice(1).flatMap((x, i) => TEN.map((y, r) => <Wire key={`${i}-${r}`} d={`M${BODY_X[i] + 40} ${y}H${x}`} state={flow} />))}
          {TEN.flatMap((y, i) => TEN.map((z, r) => <Wire key={`${i}-${r}`} d={curve(BODY_X[4] + 40, y, MAP_X, z)} state={view.at === 'map' && row === r ? 'on' : wholeHead ? 'idle' : 'off'} />))}
          {TEN.flatMap((y, i) => ALL.map((z, k) => <Wire key={`${i}-${k}`} d={curve(TURN_X + 44, y, LATE_X, z)} state={view.at === 'late' && index === k ? 'on' : wholeHead ? 'idle' : 'off'} />))}
          {/* The two ways of their own: averages to the dials, early maps to the end. */}
          <path className="lr-way" data-faint={!wideWay || undefined} data-off={change === 'dials1' || undefined} style={{ stroke: 'var(--lr-wide)' }} d={`M${BODY_X[4] + 20} ${TEN[0]}V${WIDE_Y}H${DIAL_X + 22}V${TEN[0]}`} />
          <path className="lr-way" data-faint={!earlyWay || undefined} data-off={change === 'noEarly' || undefined} style={{ stroke: 'var(--lr-early)' }} d={`M${BODY_X[2] + 20} ${TEN[0]}V${EARLY_Y}H${EARLY_X + 22}V${ALL[0]}`} />
        </Wires>

        <Label x={14 + PHOTO_W / 2} y={photoTop - 40} w={120} name="photo" size={`(${h}, ${w}, 3)`} strong dim={!home} />
        <At x={14 + (PHOTO_W - small.w) / 2} y={photoTop} dim={!home}>
          <Pick h={h} w={w} size={small} pixel={a.at} label="The photo">
            <img src={src} alt="" className="fn-fill" />
            <Mark {...atHigh} rows={high.rows} cols={high.cols} />
          </Pick>
        </At>

        {net.body.map((c, col) => {
          const s = fit(c.rows, c.cols, BODY_BOX);
          const part = ['1/2', '1/4', '1/8', '1/16', '1/16'][col];
          const total = [m.bodyMaps[0], m.bodyMaps[1], 40, m.bodyMaps[2], 960][col];
          const ids = [m.body[0], m.body[1], m.low, m.body[2], m.high][col];
          return (
            <div key={col}>
              <Label x={BODY_X[col] + 20} y={12} w={52} name={part} size={`${total}${col ? '' : ' maps'}`} strong={col === 4 || col === 2} dim={!bodyLit(col, view.at === 'body' ? row : 0)} />
              {c.maps.map((map, r) => (
                <Neuron key={r} x={BODY_X[col] + 20 - s.w / 2} y={TEN[r] - s.h / 2} size={s.w} height={s.h} data={map} rows={c.rows} cols={c.cols} limit={limits.body[col]} label={`Body, ${part} of the photo, map ${ids[r]}`} dim={!bodyLit(col, r)} active={view.at === 'body' && view.col === col && row === r} window={under(a, c.rows, c.cols)} onOpen={() => open({ at: 'body', col, row: r })} />
              ))}
            </div>
          );
        })}
        <At x={10} y={TOP + 722} w={228} className="nx-note" dim={!home}>
          Body: MobileNet V3. The numbers on top are the size next to the photo and the number of maps
        </At>

        <Label x={MAP_X + 22} y={12} w={80} name="1×1" size="128 maps" strong dim={!wholeHead && view.at !== 'map' && view.at !== 'turned'} />
        <Label x={DIAL_X + 22} y={12} w={64} name="dials" size="0 to 1" strong dim={!wholeHead && view.at !== 'dial' && view.at !== 'turned'} />
        <Label x={TURN_X + 22} y={12} w={72} name="turned" size="128 maps" strong dim={!wholeHead && view.at !== 'turned' && view.at !== 'late'} />
        <Label x={LATE_X + 22} y={12} w={76} name="late" size={`(${high.rows}, ${high.cols})`} strong dim={!wholeHead && view.at !== 'late' && view.at !== 'class'} />
        <Label x={EARLY_X + 22} y={12} w={76} name="early" size={`(${low.rows}, ${low.cols})`} strong dim={!wholeHead && view.at !== 'early' && view.at !== 'class'} />
        {TEN.map((y, r) => (
          <div key={r}>
            <Neuron x={MAP_X + 22 - box.w / 2} y={y - box.h / 2} size={box.w} height={box.h} data={net.maps[r]} rows={high.rows} cols={high.cols} limit={limits.maps} label={`1×1, map ${m.maps[r]}`} dim={!mapLit(r)} active={view.at === 'map' && row === r} window={atHigh} onOpen={() => open({ at: 'map', row: r })} />
            <At x={MAP_X + 44} y={y - 9} w={20} className="lr-op" dim={!dialLit(r)}>
              ×
            </At>
            <At x={DIAL_X} y={y - 14} w={44} h={28} dim={!dialLit(r)}>
              <button type="button" data-nav="" tabIndex={-1} className="lr-dial" aria-label={`Dial for map ${m.maps[r]}: ${num(run.dial[r], 2)}`} data-active={(view.at === 'dial' && row === r) || undefined} onClick={() => open({ at: 'dial', row: r })}>
                <i>
                  <b style={{ transform: `scaleX(${run.dial[r]})` }} />
                </i>
                {num(run.dial[r], 2)}
              </button>
            </At>
            <At x={DIAL_X + 45} y={y - 9} w={20} className="lr-op" dim={!turnLit(r) || view.at === 'late'}>
              =
            </At>
            <Neuron x={TURN_X + 22 - box.w / 2} y={y - box.h / 2} size={box.w} height={box.h} data={run.turned[r]} rows={high.rows} cols={high.cols} limit={limits.maps} label={`Turned map ${m.maps[r]}`} dim={!turnLit(r)} active={view.at === 'turned' && row === r} window={atHigh} onOpen={() => open({ at: 'turned', row: r })} />
          </div>
        ))}
        {ALL.map((y, k) => (
          <div key={k}>
            <Neuron x={LATE_X + 22 - lateBox.w / 2} y={y - lateBox.h / 2} size={lateBox.w} height={lateBox.h} data={run.late[k]} rows={high.rows} cols={high.cols} limit={a.limit} label={`Late map for ${m.classes[k]}`} dim={!lateLit(k)} active={view.at === 'late' && index === k} window={atHigh} onOpen={() => open({ at: 'late', index: k })} />
            <At x={LATE_X + 44} y={y - 9} w={EARLY_X - LATE_X - 44} className="lr-op" dim={!(lateLit(k) && earlyLit(k))}>
              +
            </At>
            <Neuron x={EARLY_X + 22 - earlyBox.w / 2} y={y - earlyBox.h / 2} size={earlyBox.w} height={earlyBox.h} data={run.early[k]} rows={low.rows} cols={low.cols} limit={a.limit} label={`Early map for ${m.classes[k]}`} dim={!earlyLit(k)} active={view.at === 'early' && index === k} window={atLow} onOpen={() => open({ at: 'early', index: k })} />
            <At x={EARLY_X + 44} y={y - 9} w={MAPS_X - EARLY_X - 44} className="lr-op" dim={!(lateLit(k) && earlyLit(k))}>
              =
            </At>
          </div>
        ))}
        <At x={BODY_X[4] + 30} y={WIDE_Y + 5} w={150} className="lr-way-name" dim={!wideWay} style={{ color: 'var(--lr-wide)' }}>
          {change === 'dials1' ? 'dials held at 1' : 'average of each map'}
        </At>
        <At x={BODY_X[2] + 30} y={EARLY_Y + 5} w={420} className="lr-way-name" dim={!earlyWay} style={{ color: 'var(--lr-early)' }}>
          {change === 'noEarly' ? 'early maps left out' : 'the early, sharper maps skip the rest'}
        </At>

        <Answer a={a} src={src} names={m.classes} view={answer} dim={!home && !answer && view.at !== 'runs'} setPixel={setPixel} open={open} />

        {view.at === 'body' && <BodyCard {...sums} col={view.col} row={view.row} x={BODY_X[view.col] + 62} />}
        {view.at === 'map' && <MapCard {...sums} row={view.row} />}
        {view.at === 'dial' && <DialCard {...sums} row={view.row} />}
        {view.at === 'turned' && <TurnedCard {...sums} row={view.row} />}
        {(view.at === 'late' || view.at === 'early') && <ScoreCard key={view.at} {...sums} index={view.index} early={view.at === 'early'} />}
        {view.at === 'class' && <SumCard {...sums} index={view.index} />}
        {view.at === 'runs' && <RunCard {...sums} change={change} onChange={setChange} />}
        {view.at === 'cost' && <CostCard model={model} onClose={back} />}
        {view.at === 'enlarge' && <EnlargeCard a={a} index={view.index} names={m.classes} setPixel={setPixel} onIndex={(k) => setView({ at: 'enlarge', index: k })} onClose={back} />}
        {view.at === 'softmax' && <SoftmaxCard a={a} names={m.classes} onClose={back} />}
      </div>
    </Stage>
  );
}

function Reading({ model, id }: { model: Pack<ModelMeta>; id: string }) {
  const m = model.meta;
  const [own, deeplab, fcn] = m.compare;
  return (
    <>
      <h2>What is LRASPP?</h2>
      <div className="fn-intro">
        <div className="fn-photo-big">
          <img src={photoUrl('lraspp', id)} alt="" />
          <p className="xp-source">Photo: {m.photos.find((p) => p.id === id)!.credit}</p>
        </div>
        <p>
          LRASPP gives every pixel of a photo a name, like <a href="#/fcn">FCN</a> and <a href="#/deeplabv3">DeepLabV3</a>. It is made for phones, so it
          does this with very little work. The name is short for “Lite Reduced Atrous Spatial Pyramid Pooling”.
        </p>
        <p>
          Andrew Howard and his colleagues at Google presented it in 2019 in “Searching for MobileNetV3”, together with the body it sits
          on, <a href="#/mobilenet-v3">MobileNet V3</a>.
        </p>
      </div>
      <h2>Two small tricks</h2>
      <p>
        DeepLabV3 looks at each place with five branches and joins them with more filters. LRASPP keeps only the narrowest and the widest look: one 1×1
        filter, and the average of the whole picture. The averages do not become maps here. They become 128 dials that turn the 128 maps down where
        they do not fit the photo. You may know this from the squeeze and excite blocks in <a href="#/efficientnet">EfficientNet</a>.
      </p>
      <p>
        The second trick brings back detail. The last maps are 16 times smaller than the photo. So the head also takes 40 early maps, which are only 8 times smaller,
        gives them scores of their own and adds the two.
      </p>
      <p>
        The paper averages over large windows. Torchvision averages over the whole picture, and that is what you see here.
      </p>
      <h2>The numbers</h2>
      <div className="fn-scroll">
        <table className="fn-facts lr-facts">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Body</th>
              <th scope="col">Weights</th>
              <th scope="col">In the head</th>
              <th scope="col">Multiplications</th>
              <th scope="col">Mean IoU</th>
              <th scope="col">Pixels right</th>
            </tr>
          </thead>
          <tbody>
            {m.compare.map((c) => (
              <tr key={c.id}>
                <th scope="row">{c.name}</th>
                <td>{c.body}</td>
                <td>{(c.params / 1e6).toFixed(1)} million</td>
                <td>{(c.head / 1e6).toFixed(2)} million</td>
                <td>{(c.mults / 1e9).toFixed(1)} billion</td>
                <td>{c.metrics.miou}%</td>
                <td>{c.metrics.pixel_acc}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Mean IoU is the overlap with the true areas, averaged over the classes. The last two columns are published with torchvision's weights, measured on COCO val2017 photos with the 20 Pascal VOC
        classes. We counted the others in the models, for a photo of 520 × 520 and without the extra head that only helps during training.
      </p>
      <p>
        So LRASPP needs {num(deeplab.mults / own.mults, 0)} times fewer multiplications than DeepLabV3 and {num(fcn.mults / own.mults, 0)} times fewer than FCN with its larger body.
        It gives up {num(deeplab.metrics.miou - own.metrics.miou, 1)} points of overlap compared with DeepLabV3.
      </p>
      <h2>The experiment: leave something out</h2>
      <p>
        We ran the model again without the early scores. In the photos of the cat and of the person {pct(0.965)} of the pixels keep their name, and in the coffee photo nearly
        all of them do. Most of the pixels that change lie within 8 pixels of an outline: {pct(0.815)} for the person and {pct(0.677)} for the cat. The early scores are also small, on average
        about 0.25, while the late ones are about 2 or more.
      </p>
      <p>
        Then we held all 128 dials at 1. Now {pct(0.895)} of the pixels keep their name for the person and {pct(0.84)} for the cat. In the coffee photo none do: the dining table turns
        into background everywhere. The dials are about 0.5 on average, so without them the late maps are also about twice as strong as the model is used to. A model
        trained without dials could do better than this.
      </p>
      <h2>How to use this page</h2>
      <p>
        Point at the coloured photo to read any pixel. Click any picture or dial to see its sum. “Model” switches the whole board between the three runs,
        “Compare” shows them side by side, and “Cost” compares this model with the other two. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter
        the network, the arrow keys to move and Enter to open. The coloured photo is one more Tab stop, and there the arrow keys move the pixel.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for shares and dials <Key scale="share" />. The two special ways and the classes
        have colours of their own, always with their name.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's LRASPP with a MobileNet V3 body and its published weights. Maps, dials, scores and the runs with a part left out were saved
        from PyTorch. Your browser does the sums in the cards, adds late and early, enlarges the 21 maps and picks the winner of every pixel. We checked this against
        PyTorch. You can explore these three photos, but not add your own. In the flower, the rocket and the temple from the other explainers this model finds only
        background.
      </p>
      <p>
        The model is not always right. In the photo with the space suit it calls a few parts of the picture motorbike or bottle, and there is neither.
      </p>
    </>
  );
}
