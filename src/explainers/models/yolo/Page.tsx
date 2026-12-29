import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, pct, usePack } from '../../ui';
import type { Candidate, Limits } from '../ssd/boxes';
import { Photo, Photos, Rect, rowsOf, same, strong } from '../ssd/parts';
import { useLook, whole } from '../unet/parts';
import { DoublesCard, GridsCard, LayerCard, PlaceCard, SliceCard } from './Cards';
import { GRIDS, answer, candidates, gridMaps, gridOf, placeAt, toPhoto, type Layer, type Meta, type Shot } from './model';
import { Frame, asInfo } from './parts';
import '../unet/unet.css';
import './yolo.css';

type View = { at: 'home' } | { at: 'layer'; layer: Layer; k: number } | { at: 'place'; tab: 'score' | 'box' } | { at: 'doubles' | 'grids' };
interface Step extends TourStep {
  view: View;
  /** The answer whose place is opened. */
  nth?: number;
  photo?: string;
  scale?: number;
  off?: number;
  look?: number;
}
const TOUR: Step[] = [
  { view: { at: 'home' }, look: 0, title: 'What is YOLO?', text: 'You Only Look Once. One look at the photo gives all boxes and names at the same time. This is YOLOX-Tiny, a small member of the YOLO family.' },
  { view: { at: 'layer', layer: 'stem', k: 0 }, title: 'Cut into four', text: 'First the photo is cut into four small pictures. The network can then work on half the size without losing a pixel.' },
  { view: { at: 'layer', layer: 'b4', k: 0 }, title: 'Smaller and deeper', text: 'Blocks of filters make the maps smaller: 52, 26 and at last 13 cells wide. Deep cells have seen more of the photo.' },
  { view: { at: 'layer', layer: 'up1', k: 0 }, title: 'Share the wide view', text: 'The deep maps know what is there, the fine maps know where. So the wide view goes up to the fine grid.' },
  { view: { at: 'layer', layer: 'down3', k: 0 }, left: true, title: 'And back down', text: 'Then the details go down again. Now all three grids know both.' },
  { view: { at: 'place', tab: 'score' }, nth: 0, left: true, title: 'Something here?', text: 'Every place in every grid answers two questions: is something here, and what is it? The two answers are multiplied.' },
  { view: { at: 'place', tab: 'box' }, nth: 1, left: true, title: 'No preset boxes', text: 'The place also draws its box: four numbers give the middle and the size. Here a place in the 13 × 13 grid finds the table.' },
  { view: { at: 'doubles' }, left: true, title: 'Remove doubles', text: 'Places next to each other see the same thing. The best box stays, and the others with much overlap go.' },
  { view: { at: 'home' }, off: 1, look: 900, left: true, title: 'Switch off a grid', text: 'Now the 26 × 26 grid is off. The spoon is gone, but the cup and the table are still there.' },
  { view: { at: 'grids' }, title: 'Who finds what?', text: 'We switched off one grid at a time in PyTorch, for five photos in three sizes. Click a row to see it.' },
  { view: { at: 'home' }, photo: 'astronaut', scale: 50, look: 0, title: 'A smaller photo', text: 'At full size the 13 × 13 grid finds the person. At half size the 26 × 26 grid does it. Smaller things often move to a finer grid.' },
  { view: { at: 'home' }, look: 0, title: 'Your turn', text: 'Choose a photo and its size, switch grids on and off, and click any place.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('yolo/model');
  const [id, setId] = useState('coffee');
  const [scale, setScale] = useState(100);
  const key = `${id}-${scale}`;
  const shot = usePack<Shot>(`yolo/${key}`);
  // Keep the last picture on the board while the next one loads.
  const [last, setLast] = useState<{ key: string; pack: Pack<Shot> } | null>(null);
  if (shot.pack && last?.key !== key) setLast({ key, pack: shot.pack });
  const now = shot.pack ? { key, pack: shot.pack } : last;
  if (!pack) return gate;
  if (!now) return shot.gate;
  return <Yolo model={pack} shot={now.pack} current={now.key} onCase={(p, s) => (setId(p), setScale(s))} />;
}

function Yolo({ model, shot, current, onCase }: { model: Pack<Meta>; shot: Pack<Shot>; current: string; onCase: (photo: string, scale: number) => void }) {
  const [id, size] = current.split('-');
  const [on, setOn] = useState([true, true, true]);
  const [limits, setLimits] = useState<Limits>(model.meta.limits);
  const [place, setPlace] = useState<{ key: string; i: number } | null>(null);
  const [view, setView] = useState<View>({ at: 'home' });
  const [look, setLook] = useState<number | null>(null);
  useLook(look, W);
  return (
    <NetPage
      title="YOLO Explainer"
      tagline="All boxes in one look"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t: Step | null = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        onCase(t?.photo ?? 'coffee', t?.scale ?? 100);
        setOn([0, 1, 2].map((g) => g !== t?.off));
        setLimits(model.meta.limits);
        setPlace(t?.nth === undefined ? null : { key: 'answer', i: t.nth });
        setLook(t?.look ?? null);
      }}
      controls={
        <>
          <Photos photos={model.meta.photos.map(asInfo)} value={id} onChange={(p) => onCase(p, Number(size))} />
          <Choice label="Photo size" value={size} onChange={(v) => onCase(id, Number(v))} options={[{ value: '100', label: 'full' }, { value: '50', label: 'half' }, { value: '25', label: 'quarter' }]} />
        </>
      }
      article={<Article m={model.meta} />}
    >
      <Board {...{ model, shot, current, on, setOn, limits, setLimits, view, setView, onCase }} place={place?.key === 'answer' ? (shot.meta.keep[place.i] ?? null) : place?.key === current ? place.i : null} onPlace={(i) => setPlace({ key: current, i })} />
    </NetPage>
  );
}

const W = 1560;
const H = 768;
const X = { photo: 14, stem: 196, b1: 256, back: 336, up: 512, down: 688, head: 870, out: 1236 };
const S = 40;
const Q = 3 * S + 6;
const ROWS = [146, 388, 630];
const HEAT = 100;
const FINAL = 310;
interface Square {
  layer: Layer;
  x: number;
  row: number;
  name: string;
}
const SQUARES: Square[] = [
  { layer: 'b2', x: X.back, row: 0, name: 'block 2' },
  { layer: 'b3', x: X.back, row: 1, name: 'block 3' },
  { layer: 'b4', x: X.back, row: 2, name: 'block 4' },
  { layer: 'up1', x: X.up, row: 0, name: 'join, fine' },
  { layer: 'up2', x: X.up, row: 1, name: 'join, middle' },
  { layer: 'up3', x: X.up, row: 2, name: 'make thinner' },
  { layer: 'down2', x: X.down, row: 1, name: 'join again' },
  { layer: 'down3', x: X.down, row: 2, name: 'join again' },
];
const READS: Partial<Record<Layer, Layer[]>> = { b1: ['stem'], b2: ['b1'], b3: ['b2'], b4: ['b3'], up3: ['b4'], up2: ['up3', 'b3'], up1: ['up2', 'b2'], down2: ['up1', 'up2'], down3: ['down2', 'up3'] };
const FEEDS: Layer[] = ['up1', 'down2', 'down3'];

interface BoardProps {
  model: Pack<Meta>;
  shot: Pack<Shot>;
  current: string;
  on: boolean[];
  setOn: (on: boolean[]) => void;
  limits: Limits;
  setLimits: (l: Limits) => void;
  view: View;
  setView: (v: View) => void;
  onCase: (photo: string, scale: number) => void;
  place: number | null;
  onPlace: (i: number) => void;
}
function Board({ model, shot, current, on, setOn, limits, setLimits, view, setView, onCase, place, onPlace }: BoardProps) {
  const m = model.meta;
  const [hover, setHover] = useState<Candidate | null>(null);
  const photo = m.photos.find((p) => p.id === current.split('-')[0])!;
  const all = useMemo(() => candidates(shot), [shot]);
  const done = useMemo(() => answer(all, on, limits), [all, on, limits]);
  const heads = useMemo(() => GRIDS.map((_, g) => gridMaps(shot, g)), [shot]);
  const maps = useMemo(() => {
    const of = (layer: Layer) => {
      const { data, shape } = shot.get(layer);
      const list = rowsOf({ data: data as Float32Array, shape });
      return { list, rows: shape[1], limit: strong(list) };
    };
    return Object.fromEntries((Object.keys(m.drawn) as Layer[]).map((l) => [l, of(l)])) as Record<Layer, ReturnType<typeof of>>;
  }, [shot, m]);
  const home = view.at === 'home';
  const back = () => setView({ at: 'home' });
  const now = place ?? done.kept[0]?.anchor ?? all[0]?.anchor ?? placeAt(1, 8, 8);
  const grid = gridOf(now);
  const layerOff = (l: Layer) => !home && !(view.at === 'layer' ? view.layer === l || READS[view.layer]?.includes(l) : view.at === 'place' && FEEDS[grid] === l);
  const headOff = (g: number) => !home && !(view.at === 'place' ? g === grid : view.at === 'doubles');
  const wire = (to: Layer) => (home ? 'idle' : view.at === 'layer' && view.layer === to ? 'on' : 'off');
  const headWire = (g: number) => (!on[g] ? 'off' : home ? 'idle' : view.at === 'place' && g === grid ? 'on' : 'off');
  const outWire = (g: number) => (!on[g] ? 'off' : home ? 'idle' : view.at === 'doubles' ? 'on' : 'off');
  const k = Math.min(FINAL / photo.w, 300 / photo.h);
  const fin = { w: photo.w * k, h: photo.h * k };
  const open = (l: Layer, i: number) => setView({ at: 'layer', layer: l, k: i });
  const openPlace = (i: number, tab: 'score' | 'box' = 'score') => (onPlace(i), setView({ at: 'place', tab }));
  const best = (g: number) => heads[g][2].reduce((t, v, i, a) => (v > a[t] ? i : t), 0);
  const events = (c: Candidate) => ({ onPointerEnter: () => setHover(c), onPointerLeave: () => setHover(null), onClick: () => openPlace(c.anchor) });
  const mapProps = (l: Layer, i: number) => ({
    data: maps[l].list[i],
    rows: maps[l].rows,
    cols: maps[l].rows,
    limit: maps[l].limit,
    dim: layerOff(l) || (view.at === 'layer' && view.layer === l && view.k !== i),
    active: view.at === 'layer' && view.layer === l && view.k === i,
    onOpen: () => open(l, i),
  });
  const squareRight = X.up + Q;
  const props = { model, shot, photo, onClose: back };
  return (
    <Stage width={W} height={H} label="YOLOX-Tiny: backbone, three grids, and one head for each grid" onBack={back}>
      <Wires width={W} height={H}>
        {[0, 1, 2, 3, 4, 5, 6, 7].map((i) => (
          <Wire key={`a${i}`} d={curve(X.photo + 160, 388, X.stem, 202 + i * 53)} state={wire('stem')} />
        ))}
        {[0, 1, 2, 3, 4, 5, 6, 7].map((i) => (
          <Wire key={`b${i}`} d={`M${X.stem + S} ${202 + i * 53}H${X.b1}`} state={wire('b1')} />
        ))}
        {[0, 1, 2, 3].map((i) => (
          <Wire key={`c${i}`} d={curve(X.b1 + S, 202 + i * 53, X.back, ROWS[0] - 40 + i * 26)} state={wire('b2')} />
        ))}
        {[0, 1].map((r) => (
          <Wire key={`d${r}`} d={`M${X.back + Q / 2} ${ROWS[r] + 82}V${ROWS[r + 1] - 88}`} state={wire(r ? 'b4' : 'b3')} width={3} />
        ))}
        {[0, 1, 2].map((r) => (
          <Wire key={`e${r}`} d={`M${X.back + Q} ${ROWS[r]}H${X.up}`} state={wire((['up1', 'up2', 'up3'] as Layer[])[r])} width={3} />
        ))}
        {[0, 1].map((r) => (
          <Wire key={`f${r}`} d={`M${X.up + Q / 2} ${ROWS[r + 1] - 88}V${ROWS[r] + 82}`} state={wire(r ? 'up2' : 'up1')} width={3} />
        ))}
        <Wire d={`M${squareRight} ${ROWS[0] + 24}H${X.down + Q / 2}V${ROWS[1] - 88}`} state={wire('down2')} width={3} />
        <Wire d={`M${squareRight} ${ROWS[1]}H${X.down}`} state={wire('down2')} width={3} />
        <Wire d={`M${X.down + Q / 2} ${ROWS[1] + 82}V${ROWS[2] - 88}`} state={wire('down3')} width={3} />
        <Wire d={`M${squareRight} ${ROWS[2]}H${X.down}`} state={wire('down3')} width={3} />
        {[0, 1, 2].map((g) => (
          <Wire key={`g${g}`} d={`M${g ? X.down + Q : squareRight} ${ROWS[g]}H${X.head}`} state={headWire(g)} width={3} />
        ))}
        {[0, 1, 2].map((g) => (
          <Wire key={`h${g}`} d={curve(X.head + 3 * HEAT + 16, ROWS[g], X.out, 70 + fin.h / 2)} state={outWire(g)} width={3} />
        ))}
      </Wires>

      <At x={X.photo} y={280} w={160} className="un-name" dim={!home && !(view.at === 'layer' && view.layer === 'stem')}>
        the photo
      </At>
      <At x={X.photo} y={308} dim={!home && !(view.at === 'layer' && view.layer === 'stem')}>
        <Frame shot={shot} id={photo.id} size={160} label={`Photo: ${photo.id}, in a frame of 416 × 416 pixels`} />
      </At>
      <At x={X.photo} y={472} w={160} className="un-size" dim={!home && !(view.at === 'layer' && view.layer === 'stem')}>
        416×416, the rest is grey
      </At>

      {(['stem', 'b1'] as const).map((l) => (
        <div key={l}>
          <At x={X[l] - 10} y={156} w={S + 20} className="un-name" dim={layerOff(l)}>
            {l === 'stem' ? 'cut in 4' : 'block 1'}
          </At>
          {m.drawn[l].map((c, i) => (
            <Neuron key={c} x={X[l]} y={182 + i * 53} size={S} label={`${l === 'stem' ? 'First layer' : 'Block 1'}, map ${c}`} {...mapProps(l, i)} />
          ))}
          <At x={X[l] - 14} y={600} w={S + 28} className="un-size" dim={layerOff(l)}>
            {l === 'stem' ? '208×208' : '104×104'}
            <br />
            {m.channels[l]} maps
          </At>
        </div>
      ))}
      {SQUARES.map((q) => (
        <div key={q.layer}>
          <At x={q.x - 12} y={ROWS[q.row] - Q / 2 - 22} w={Q + 24} className="un-name" dim={layerOff(q.layer)}>
            {q.name}
          </At>
          {m.drawn[q.layer].map((c, i) => (
            <Neuron key={c} x={q.x + (i % 3) * (S + 3)} y={ROWS[q.row] - Q / 2 + Math.floor(i / 3) * (S + 3)} size={S} label={`${q.name}, ${GRIDS[q.row]} × ${GRIDS[q.row]}, map ${c}`} {...mapProps(q.layer, i)} />
          ))}
          <At x={q.x - 12} y={ROWS[q.row] + Q / 2 + 2} w={Q + 24} className="un-size" dim={layerOff(q.layer)}>
            {GRIDS[q.row]}×{GRIDS[q.row]}, {m.channels[q.layer]} maps
          </At>
        </div>
      ))}

      {GRIDS.map((n, g) => (
        <div key={g}>
          <At x={X.head} y={ROWS[g] - 98} w={320} className="yo-grid" dim={headOff(g)}>
            <b>
              Grid {n} × {n}
            </b>
            <span>{whole(n * n)} places</span>
            <button type="button" className="xp-btn" data-nav="" tabIndex={-1} aria-pressed={on[g]} aria-label={`Switch the ${n} × ${n} grid ${on[g] ? 'off' : 'on'}`} onClick={() => setOn(on.map((v, i) => (i === g ? !v : v)))}>
              {on[g] ? 'Switch off' : 'Switch on'}
            </button>
          </At>
          {['something?', 'best class', 'both ×'].map((name, i) => (
            <div key={i} className="yo-heat" data-out={!on[g] || undefined}>
              <At x={X.head + i * (HEAT + 8)} y={ROWS[g] - 68} w={HEAT} className="un-name" dim={headOff(g)}>
                {name}
              </At>
              <Neuron x={X.head + i * (HEAT + 8)} y={ROWS[g] - 48} size={HEAT} data={heads[g][i]} rows={n} cols={n} scale="share" limit={1} label={`Grid ${n} × ${n}: ${name}`} dim={headOff(g)} active={view.at === 'place' && g === grid && i === 2} onOpen={() => openPlace(placeAt(g, 0, 0) + best(g))} />
            </div>
          ))}
        </div>
      ))}

      <At x={X.out} y={44} w={FINAL} className="un-side" dim={!home && view.at !== 'doubles'}>
        {done.kept.length ? `${done.kept.length} ${done.kept.length === 1 ? 'answer' : 'answers'}` : 'Nothing found'}
      </At>
      <At x={X.out} y={70} dim={!home && view.at !== 'doubles'}>
        <Photo info={asInfo(photo)} w={fin.w} h={fin.h} label={`The photo with ${done.kept.length} answers`}>
          {[...done.kept].reverse().map((c) => (
            <Rect key={c.anchor} box={toPhoto(c.box, shot.meta.ratio, photo.w, photo.h)} kind={hover ? (same(hover, c) ? 'now' : 'faint') : 'keep'} {...events(c)} />
          ))}
        </Photo>
      </At>
      <At x={X.out} y={70 + fin.h + 10} w={FINAL} dim={!home && view.at !== 'doubles'}>
        <div className="yo-list">
          {done.kept.slice(0, 5).map((c) => (
            <button key={c.anchor} type="button" data-nav="" tabIndex={-1} data-on={same(hover, c) || undefined} {...events(c)} onFocus={() => setHover(c)} onBlur={() => setHover(null)}>
              <b>{m.names[c.label]}</b>
              <small>
                grid {GRIDS[c.level]} × {GRIDS[c.level]}
              </small>
              <span>{pct(c.score)}</span>
            </button>
          ))}
          {done.kept.length > 5 && <p>and {done.kept.length - 5} weaker</p>}
        </div>
      </At>
      <At x={X.out} y={588} w={FINAL} className="yo-side" dim={!home && view.at !== 'doubles' && view.at !== 'grids'}>
        <p>
          Places with a score above {pct(limits.score)}: {done.strong.length}. Doubles among them: {done.doubles.length}.
        </p>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'doubles' })}>
          How are doubles removed?
        </button>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'grids' })}>
          What does each grid find?
        </button>
      </At>
      <Note x={X.photo} y={690} w={300}>
        Eight or nine maps are drawn for each layer.
      </Note>

      {view.at === 'layer' && view.layer === 'stem' && <SliceCard x={X.b1 + S + 40} y={150} {...props} k={view.k} data={maps.stem.list[view.k]} side={maps.stem.rows} />}
      {view.at === 'layer' && view.layer !== 'stem' && <LayerCard {...cardAt(view.layer)} {...props} layer={view.layer} k={view.k} data={maps[view.layer].list[view.k]} rows={maps[view.layer].rows} />}
      {view.at === 'place' && <PlaceCard x={X.head - 690} y={[60, 180, 130][grid]} {...props} place={now} tab={view.tab} onTab={(tab) => setView({ at: 'place', tab })} onPlace={onPlace} />}
      {view.at === 'doubles' && <DoublesCard x={X.out - 700} y={60} {...props} done={done} limits={limits} onLimits={setLimits} />}
      {view.at === 'grids' && <GridsCard x={330} y={40} model={model} current={current} onCase={onCase} onClose={back} />}
    </Stage>
  );
}
/** Beside its layer, on the side that it does not read from. */
function cardAt(l: Layer) {
  const q = SQUARES.find((s) => s.layer === l);
  return q ? { x: q.x + Q + 40, y: [70, 170, 250][q.row] } : { x: X.b1 + S + 40, y: 170 };
}

function Article({ m }: { m: Meta }) {
  const c = m.counts;
  return (
    <>
      <h2>What is YOLO?</h2>
      <p>
        YOLO means You Only Look Once. The first YOLO was published in 2015 by Joseph Redmon and others. Before that, good detectors such as{' '}
        <a href="#/faster-rcnn">Faster R-CNN</a> first proposed regions and then looked at each of them again. YOLO gives all boxes and names in one pass, and that is fast.
      </p>
      <h2>One member of a big family</h2>
      <p>
        There are many versions of YOLO, from different people. They share the idea of one look, but the details differ. This page shows YOLOX-Tiny, made by Megvii in 2021,
        because it is small and its licence is open. Other versions may have preset boxes, other blocks, or other ways to handle doubles.
      </p>
      <h2>Three grids</h2>
      <p>
        The network lays three grids over the photo: {GRIDS.map((g) => `${g} × ${g}`).join(', ')}. Together they have 3,549 places. Each place gives 85 numbers: four for a box,
        one for “something here”, and one for each of 80 classes. Fine grids are meant for small things and coarse grids for big ones. YOLOX does not fix this with a hard rule. In
        training, the places that fit a thing best were chosen for it. That is why the fine grid finds the big cup here.
      </p>
      <h2>What we tried</h2>
      <p>
        We switched off one grid at a time, for five photos in three sizes. When the grid that found a thing was off, the thing was mostly lost. We also made the photos smaller. The
        person moved from the 13 × 13 grid to the 26 × 26 grid, but the cat stayed at 26 × 26 in all three sizes. These are only 15 pictures, so it is a look and not a full test.
      </p>
      <h2>Its mistakes</h2>
      <p>
        The tiny network calls the flower a donut and the temple a boat. It knows only 80 classes, and flowers and temples are not among them. It is also one of the smallest YOLOX
        models. Bigger ones have far more weights.
      </p>
      <h2>What is real here</h2>
      <p>
        We wrote the network in PyTorch to fit Megvii’s published weights, and every weight is used. All maps and numbers were recorded from it. Your browser computes the scores, the
        boxes and the removal of doubles again, and we checked them against PyTorch for every choice of grids.
      </p>
      <div className="un-scroll">
        <table className="un-read">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">What it does</th>
              <th scope="col">Learned numbers</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Backbone</th>
              <td>reads the photo</td>
              <td>{whole(c.backbone)}</td>
            </tr>
            <tr>
              <th scope="row">Joins, up and down</th>
              <td>share the wide view and the details</td>
              <td>{whole(c.neck)}</td>
            </tr>
            <tr>
              <th scope="row">Three heads</th>
              <td>85 numbers per place</td>
              <td>{whole(c.head)}</td>
            </tr>
            <tr>
              <th scope="row">Together</th>
              <td />
              <td>{whole(c.backbone + c.neck + c.head)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        Other detectors to compare: <a href="#/ssd">SSD</a> and <a href="#/retinanet">RetinaNet</a> use preset boxes, <a href="#/fcos">FCOS</a> also works without them.
      </p>
      <p className="xp-source">
        Model: YOLOX-Tiny by Megvii, Apache 2.0, trained on COCO. Photos: {m.photos.map((p) => `${p.id}: ${p.credit}`).join('; ')}.
      </p>
      <h2>How to use this page</h2>
      <p>
        Choose a photo and its size. Click any map to see its sum. Click a purple map or an answer to see one place, and point at the picture there to choose another place. Escape or a
        click on empty space goes back. With a keyboard, use Tab to enter the network, then the arrow keys and Enter.
      </p>
      <p>
        Colours: <Key />, and for shares <Key scale="share" low="0" high="1" />
      </p>
    </>
  );
}
