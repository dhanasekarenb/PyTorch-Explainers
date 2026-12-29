import { useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { sigmoid } from '../../engine/math';
import { pct, usePack } from '../../ui';
import { area } from '../faster-rcnn/boxes';
import { BackCard } from '../faster-rcnn/Cards';
import { BoxButton, Brace, Fan, PhotoBoxes, PhotoChoice, Slider, labelled, photoUrl, split, strongest } from '../faster-rcnn/parts';
import { Reading } from './Article';
import { BoxCard, CellCard, ClassCard, LayerCard, LevelCard, PasteCard, WithoutCard, colorFor, title } from './Cards';
import { N, buildThings, headMaps, part, paste, type ModelMeta, type PhotoMeta } from './data';
import { BACK, BOTTOM, BOXES, CARD, CLASS, FINAL, H, HEAD, MID, PHOTO, PYR, S, TOP, W, rowMid, rowY } from './layout';
import { MaskCanvas } from './MaskCanvas';
import './mask.css';

type View = { at: 'home' } | { at: 'back'; stage: number; row: number } | { at: 'level'; level: number; row: number } | { at: 'box' } | { at: 'layer'; layer: number; row: number } | { at: 'cell' } | { at: 'class'; row: number } | { at: 'paste' } | { at: 'without' };

const TOUR: Array<TourStep & { view: View }> = [
  { view: { at: 'home' }, title: 'Boxes, and now shapes', text: 'Mask R-CNN is Faster R-CNN with one more part. It still finds boxes and names them. Then, for each box, it draws which pixels belong to the object. The new part is open wide in the middle.' },
  { view: { at: 'level', level: 0, row: 0 }, title: 'Five levels, drawn at their real sizes', text: 'This model has a larger backbone, ResNet-50, and a real pyramid. The first level is 16 times as wide as the last. Small things are found on the large maps, large things on the small ones.' },
  { view: { at: 'box' }, title: 'The box comes first', text: 'An anchor is moved to a proposal, and the proposal to a final box with a name. Only then does the mask head begin. Pick an object on the board to follow it.' },
  { view: { at: 'layer', layer: 0, row: 0 }, left: true, title: 'Cut the object out, finer', text: 'The final box is cut out of the pyramid again. For the name 7 by 7 cells were enough. For the shape it takes 14 by 14.' },
  { view: { at: 'layer', layer: 2, row: 1 }, left: true, title: 'Four layers that keep the place', text: 'The part that names the object flattens its crop, and the place of each cell is lost. The mask head only uses 3 by 3 filters, so the top left cell still means the top left of the box.' },
  { view: { at: 'layer', layer: 5, row: 2 }, title: 'Twice as fine', text: 'One more layer turns each cell into 2 by 2. The mask will have 28 by 28 cells. That is small, but it is drawn for each object alone.' },
  { view: { at: 'cell' }, title: 'One question per cell', text: 'Does this place belong to the object? 256 numbers are weighed and added, and the sigmoid turns the sum into a share from 0 to 1.' },
  { view: { at: 'class', row: 0 }, left: true, title: 'The name picks the mask', text: 'The head draws one mask for every class it knows. The name of the box decides which one is used. So drawing and naming do not get in each other\'s way.' },
  { view: { at: 'paste' }, left: true, title: 'Back into the photo', text: 'The small mask is stretched to the size of its box. Pixels above 0.5 are coloured. Move the mask limit above the network and watch the edge.' },
  { view: { at: 'without' }, title: 'Take a level away', text: 'PyTorch ran it again without the proposals of one level. For large objects the last level matters most. Try the temple photo: there the first levels find the tiny things.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('mask-rcnn/model');
  return model.pack ? <Mask model={model.pack} /> : <>{model.gate}</>;
}

function Mask({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState('coffee');
  const { pack, gate } = usePack<PhotoMeta>(`mask-rcnn/${id}`);
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const shown = last.current;
  const [view, setView] = useState<View>({ at: 'home' });
  const [score, setScore] = useState(0.5);
  const [limit, setLimit] = useState(0.5);
  const [sel, setSel] = useState(0);
  return (
    <NetPage
      title="Mask R-CNN Explainer"
      tagline="Find each object, then draw its exact shape"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setSel(0);
      }}
      controls={
        <>
          <PhotoChoice
            model="mask-rcnn"
            photos={photos}
            value={id}
            onChange={(v) => {
              setId(v);
              setSel(0);
            }}
          />
          <Slider label="Score limit" value={score} min={0.05} max={0.95} onChange={setScore} />
          <Slider label="Mask limit" value={limit} min={0.05} max={0.95} onChange={setLimit} />
        </>
      }
      article={<Reading model={model} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {shown ? <Board key={shown.id} model={model} photo={shown.pack} src={photoUrl('mask-rcnn', shown.id)} {...{ view, setView, score, limit, sel, setSel }} /> : gate}
    </NetPage>
  );
}

const ROWS = Array.from({ length: 10 }, (_, r) => r);
const MIDS = ROWS.map(rowMid);
const LAYERS = ['crop', 'layer 1', 'layer 2', 'layer 3', 'layer 4', 'doubled'];
const STAGES = [
  'The first of four groups of ResNet-50 layers, at a quarter of the size of the photo. The backbone has its own explainer: ResNet.',
  'The second group, at an eighth of the size.',
  'The third group, at a sixteenth of the size.',
  'The last group, at a thirty-second of the size. It has 2,048 maps. The pyramid reads all four groups.',
];

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  src: string;
  view: View;
  setView: (v: View) => void;
  score: number;
  limit: number;
  sel: number;
  setSel: (i: number) => void;
}
function Board({ model, photo, src, view, setView, score, limit, sel, setSel }: BoardProps) {
  const m = model.meta;
  const { size, padded, real, detail, classes } = photo.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const things = useMemo(() => buildThings(photo), [photo]);
  const shown = useMemo(() => things.filter((t) => t.score > score), [things, score]);
  const thing = things[sel];
  const deep = sel < detail;
  const backs = useMemo(() => m.back.map((_, i) => split(photo.get(`back${i}`))), [m, photo]);
  const levels = useMemo(() => [0, 1, 2, 3, 4].map((i) => split(photo.get(`level${i}`))), [photo]);
  const head = useMemo(() => (deep ? ['head0', 'head1', 'head2', 'head3', 'head4', 'up'].map((n) => headMaps(photo, n, sel)) : null), [photo, deep, sel]);
  const own = useMemo(() => (deep ? classes[sel].map((_, i) => part(photo.get('byclass'), sel, i).map(sigmoid)) : [thing.mask]), [photo, deep, sel, classes, thing]);
  const limits = useMemo(() => ({ back: backs.map((b) => strongest(b.maps)), level: levels.map((l) => strongest(l.maps)), head: head?.map((h) => strongest(h.maps)) ?? [] }), [backs, levels, head]);
  const pasted = useMemo(() => things.map((t) => paste(t.mask, t.box, size)), [things, size]);
  const drawn = useMemo(() => {
    const list = [...shown].sort((a, b) => area(b.box) - area(a.box));
    if (!shown.includes(thing) && view.at === 'paste') list.push(thing);
    return list.map((t) => ({ pasted: pasted[t.index], color: colorFor(t.index), x: pasted[t.index].x, y: pasted[t.index].y, faint: view.at === 'paste' && t !== thing }));
  }, [shown, pasted, thing, view.at]);

  const ratio = size[0] / size[1];
  const photoH = PHOTO.w * ratio;
  const boxesH = BOXES.w * ratio;
  const finalH = FINAL.w * ratio;
  const backH = BACK.w * ratio;
  const backX = (i: number) => BACK.x + i * BACK.pitch;
  const backY = (r: number) => MID + (r - 2.5) * 60 - backH / 2;
  // The pyramid from large to small: two maps of the first level, four of the others.
  const pyramid = useMemo(() => {
    let y = TOP;
    return levels.map((l, i) => {
      const [w, h] = [l.cols * PYR.cell, l.rows * PYR.cell];
      const cols = i === 0 ? 1 : i === 1 ? 2 : 4;
      const top = y;
      const places = l.maps.map((_, k) => ({ x: PYR.x + (k % cols) * (w + 4), y: top + Math.floor(k / cols) * (h + 4) }));
      y = places.at(-1)!.y + h + 40;
      return { w, h, top, places, bottom: y - 40 };
    });
  }, [levels]);
  const boxesY = TOP + 26;
  const boxMid = (panel: { x: number; w: number }, y: number, height: number) => ({ x: panel.x + (((thing.box[0] + thing.box[2]) / 2) * panel.w) / size[1], right: panel.x + (thing.box[2] * panel.w) / size[1], left: panel.x + (thing.box[0] * panel.w) / size[1], y: y + (((thing.box[1] + thing.box[3]) / 2) * height) / size[0] });
  const inBoxes = boxMid(BOXES, boxesY, boxesH);
  const inFinal = boxMid(FINAL, TOP, finalH);

  const lit = (name: string, row = -1): boolean => {
    if (home) return true;
    switch (view.at) {
      case 'back':
        return name === 'photo' || (name === `back${view.stage}` && (row < 0 || row === view.row));
      case 'level':
        return name.startsWith('back') || (name === `level${view.level}` && (row < 0 || row === view.row));
      case 'box':
        return name === 'boxes' || name.startsWith('level');
      case 'layer':
        if (name === `head${view.layer}`) return row < 0 || row === view.row;
        return view.layer === 0 ? name === 'boxes' || name === `level${thing.level - 1}` : name === `head${view.layer - 1}`;
      case 'cell':
        return name === 'head5' || (name === 'class' && row <= 0);
      case 'class':
        return (name === 'class' && (row < 0 || row === 0 || row === view.row));
      case 'paste':
        return (name === 'class' && row <= 0) || name === 'final';
      default:
        return name.startsWith('level') || name === 'final';
    }
  };
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const fanRow = (i: number) => (view.at === 'layer' && view.layer === i ? view.row : home && over?.startsWith(`h${i}:`) ? Number(over.split(':')[1]) : null);
  const choose = (i: number) => {
    setSel(i);
    if (view.at === 'back' || view.at === 'level' || view.at === 'without') setView({ at: 'home' });
    // The layers were saved for the surest objects only.
    else if (i >= detail && view.at !== 'home') setView({ at: 'paste' });
  };
  const list = things.filter((t) => t.score > score || t.index === sel).slice(0, 8);
  const named = new Set(shown.slice(0, 6));
  const headX = (i: number) => HEAD[i];

  return (
    <Stage width={W} height={H} label="Mask R-CNN, from photo to masks" onBack={back}>
      <Wires width={W} height={H}>
        {backs[0].maps.map((_, r) => (
          <Wire key={r} d={curve(PHOTO.x + PHOTO.w, MID, BACK.x, backY(r) + backH / 2)} state={home ? 'idle' : 'off'} />
        ))}
        {pyramid.map((p, i) => (
          <Wire key={i} d={curve(backX(3) + BACK.w + 2, MID + (i - 2) * 40, PYR.x - 4, (p.top + p.bottom) / 2)} state={home || view.at === 'level' ? 'idle' : 'off'} />
        ))}
        {pyramid.map((p, i) => (
          <Wire key={`b${i}`} d={curve(p.places.at(-1)!.x + p.w + 4, (p.top + p.bottom) / 2, BOXES.x - 4, boxesY + boxesH / 2)} state={home ? 'idle' : 'off'} />
        ))}
        {deep && (
          <>
            {MIDS.map((y, r) => (
              <Wire key={r} d={curve(BOXES.x + BOXES.w + 3, inBoxes.y, HEAD[0] - 2, y)} state={home || (view.at === 'layer' && view.layer === 0) ? 'on' : 'off'} />
            ))}
            {[1, 2, 3, 4, 5].map((i) => (
              <Fan key={i} x1={headX(i - 1) + S} x2={headX(i)} from={MIDS} to={MIDS} row={fanRow(i)} off={!home} />
            ))}
            <Fan x1={headX(5) + S} x2={CLASS.x} from={MIDS} to={MIDS} row={view.at === 'cell' ? 0 : fanRow(6)} off={!home} />
          </>
        )}
        {/* The mask is cut from the level that fits the size of the box. */}
        {deep && <Wire d={`M${PYR.x + 116} ${pyramid[thing.level - 1].top + 8}H${PYR.x + 124}V68Q${PYR.x + 124} 58 ${PYR.x + 134} 58H${HEAD[0] + 10}Q${HEAD[0] + 20} 58 ${HEAD[0] + 20} 68V${TOP - 4}`} state={home || (view.at === 'layer' && view.layer === 0) ? 'on' : 'off'} />}
      </Wires>

      <Brace x1={PHOTO.x} x2={BOXES.x + BOXES.w} name="As before: find boxes and name them" dim={!home && !['back', 'level', 'box', 'without'].includes(view.at)} />
      <Brace x1={HEAD[0]} x2={CLASS.x + S + CLASS.name} name="New: the mask head" dim={!home && !['layer', 'cell', 'class', 'paste'].includes(view.at)} />
      <Brace x1={FINAL.x} x2={FINAL.x + FINAL.w} name="Answer" dim={!home && view.at !== 'paste' && view.at !== 'without'} />

      <Label x={PHOTO.x + PHOTO.w / 2} y={MID - photoH / 2 - 40} w={150} name="Photo" size={`${size[1]} × ${size[0]}`} dim={!lit('photo')} />
      <At x={PHOTO.x} y={MID - photoH / 2} dim={!lit('photo')}>
        <PhotoBoxes src={src} size={size} width={PHOTO.w} boxes={[]} label="The photo that goes in" />
      </At>
      <Label x={backX(1.5) + BACK.w / 2} y={backY(0) - 40} w={140} name="Backbone" size="ResNet-50" dim={!lit('back0')} />
      {backs.map((b, i) => (
        <div key={i}>
          <Label x={backX(i) + BACK.w / 2} y={backY(5) + backH + 6} w={BACK.pitch} name={real[i][0]} size={`1/${Math.round(padded[1] / real[i][2])}`} dim={!lit(`back${i}`)} />
          {b.maps.map((map, r) => (
            <Neuron key={r} x={backX(i)} y={backY(r)} size={BACK.w} height={backH} data={map} rows={b.rows} cols={b.cols} limit={limits.back[i]} label={`Backbone, group ${i + 1} of 4, map ${m.back[i][r]}`} dim={!lit(`back${i}`, r)} active={view.at === 'back' && view.stage === i && view.row === r} onOpen={() => setView({ at: 'back', stage: i, row: r })} />
          ))}
        </div>
      ))}
      {levels.map((l, i) => (
        <div key={i}>
          {l.maps.map((map, k) => (
            <Neuron key={k} x={pyramid[i].places[k].x} y={pyramid[i].places[k].y} size={pyramid[i].w} height={pyramid[i].h} data={map} rows={l.rows} cols={l.cols} limit={limits.level[i]} label={`Pyramid level ${i + 1}, map ${m.pyramid[k]}`} dim={!lit(`level${i}`, k)} active={view.at === 'level' && view.level === i && view.row === k} onOpen={() => setView({ at: 'level', level: i, row: k })} />
          ))}
          <At x={PYR.x - 4} y={pyramid[i].bottom + 3} w={124} className="fr-tag" style={{ textAlign: 'left' }} dim={!lit(`level${i}`)}>
            Level {i + 1}: {l.cols}×{l.rows}
          </At>
        </div>
      ))}
      <Label x={PYR.x + 56} y={pyramid[4].bottom + 26} w={130} name="Take a level out" dim={!home && view.at !== 'without'} onClick={() => setView({ at: 'without' })} />

      <Label x={BOXES.x + BOXES.w / 2} y={boxesY - 38} w={178} name="Boxes with names" size="from 1,000 proposals" dim={!lit('boxes')} />
      <At x={BOXES.x} y={boxesY} dim={!lit('boxes')}>
        <button type="button" data-nav="" tabIndex={-1} className="fr-panel" data-on={view.at === 'box' || undefined} aria-label={`How ${title(m, thing)} was found`} onClick={() => setView({ at: 'box' })}>
          <PhotoBoxes src={src} size={size} width={BOXES.w} faded label="Final boxes" boxes={[...shown.map((t) => ({ box: t.box })), { box: thing.box, strong: true }]} />
        </button>
      </At>
      <At x={BOXES.x} y={boxesY + boxesH + 12} w={BOXES.w} className="mr-objects" dim={!lit('boxes')}>
        {list.map((t) => (
          <button key={t.index} type="button" data-nav="" tabIndex={-1} aria-pressed={t.index === sel} onClick={() => choose(t.index)}>
            <i style={{ background: colorFor(t.index) }} />
            {title(m, t)}
            <span>{pct(t.score)}</span>
          </button>
        ))}
        {shown.length === 0 && <span className="fr-tag">Nothing passes the score limit.</span>}
        {shown.length > list.length && <span className="fr-tag">and {shown.length - list.length} more</span>}
      </At>

      {head ? (
        <>
          {head.map((h, i) => (
            <div key={i}>
              <Label x={headX(i) + S / 2} y={BOTTOM + 5} w={60} name={LAYERS[i]} size={`${h.cols}×${h.rows}`} strong={view.at === 'layer' && view.layer === i} dim={!lit(`head${i}`)} />
              {h.maps.map((map, r) => (
                <Neuron
                  key={r}
                  x={headX(i)}
                  y={rowY(r)}
                  size={S}
                  data={map}
                  rows={h.rows}
                  cols={h.cols}
                  limit={limits.head[i]}
                  label={`Mask head, ${LAYERS[i]}, map ${i === 5 ? m.up[r] : m.head[i][r]}`}
                  dim={!lit(`head${i}`, r)}
                  active={view.at === 'layer' && view.layer === i && view.row === r}
                  onOver={hover(`h${i}:${r}`)}
                  onOpen={() => setView({ at: 'layer', layer: i, row: r })}
                />
              ))}
            </div>
          ))}
          <Label x={CLASS.x + 62} y={BOTTOM + 5} w={130} name="a mask per class" size="28×28, 10 of 91 drawn" dim={!lit('class')} />
          {own.map((mask, r) => (
            <div key={r}>
              <Neuron x={CLASS.x} y={rowY(r)} size={S} data={mask} rows={N} cols={N} scale="share" limit={1} label={`Mask for ${m.names[classes[sel][r]]}${r === 0 ? ', the one that is used' : ''}`} dim={!lit('class', r)} active={r === 0} onOver={hover(`h6:${r}`)} onOpen={() => setView(r === 0 ? { at: 'cell' } : { at: 'class', row: r })} />
              <At x={CLASS.x + S + 6} y={rowMid(r) - 15} w={CLASS.name - 6} h={30} dim={!lit('class', r)} style={{ display: 'grid', alignItems: 'center' }}>
                <span className="mr-class" data-own={r === 0 || undefined}>
                  {m.names[classes[sel][r]]}
                </span>
              </At>
            </div>
          ))}
        </>
      ) : (
        <At x={HEAD[0]} y={TOP + 60} w={400} className="mr-gone">
          The layers of the mask head were saved for the {detail} surest {detail === 1 ? 'object' : 'objects'} of this photo. For this one only the finished mask was kept. Click it in the photo to see how it is pasted.
        </At>
      )}

      <At x={FINAL.x} y={TOP} dim={!lit('final')}>
        <PhotoBoxes src={src} size={size} width={FINAL.w} boxes={[]} label="The photo with its masks">
          <MaskCanvas width={size[1]} height={size[0]} things={drawn} limit={limit} />
          {labelled(
            [...shown].sort((a, b) => area(b.box) - area(a.box)),
            FINAL.w / size[1],
            (t) => (named.has(t) ? title(m, t).length + 6 : 0),
            size[1],
          ).map(({ item: t, low }) => (
            <BoxButton
              key={t.index}
              box={t.box}
              size={size}
              low={low}
              quiet={!named.has(t)}
              name={`${title(m, t)} ${pct(t.score)}`}
              on={t.index === sel}
              onOpen={() => {
                setSel(t.index);
                setView({ at: 'paste' });
              }}
            />
          ))}
        </PhotoBoxes>
      </At>
      <At x={FINAL.x} y={TOP + finalH + 10} w={FINAL.w} className="fr-text" dim={!lit('final')}>
        {shown.length} of {things.length} boxes pass the score limit. A pixel is coloured when its mask value is above {limit.toFixed(2)}.
      </At>

      <Wires width={W} height={H} over>
        {(home || view.at === 'paste') && (shown.includes(thing) || view.at === 'paste') && (
          <g>
            {[deep ? curve(CLASS.x + S + 12 + Math.min(CLASS.name - 14, m.names[thing.label].length * 7), rowMid(0), FINAL.x - 2, inFinal.y) : ''].filter(Boolean).map((d) => (
              <g key={d}>
                <path d={d} className="fr-under" />
                <path d={d} className="fr-path" />
              </g>
            ))}
          </g>
        )}
      </Wires>
      {home && (
        <Note x={PHOTO.x} y={BOTTOM + 58} w={1100}>
          Pick an object in the list to send it through the mask head. Ten of the 256 maps of each layer are drawn, two to four in the pyramid and six in each backbone layer.
        </Note>
      )}

      {view.at === 'back' && <BackCard x={BOXES.x} y={TOP} src={src} size={size} maps={backs[view.stage]} row={view.row} channel={m.back[view.stage][view.row]} real={real[view.stage]} limit={limits.back[view.stage]} note={STAGES[view.stage]} onClose={back} />}
      {view.at === 'level' && <LevelCard x={BOXES.x} y={TOP} {...{ photo, things }} model={m} level={view.level} map={{ data: levels[view.level].maps[view.row], rows: levels[view.level].rows, cols: levels[view.level].cols, channel: m.pyramid[view.row] }} limit={limits.level[view.level]} onClose={back} />}
      {view.at === 'box' && <BoxCard key={sel} x={HEAD[0] - 20} y={TOP} {...{ photo, src, thing }} model={m} next="The mask head only starts now, with the final box." onClose={back} />}
      {view.at === 'layer' && deep && (
        <LayerCard x={view.layer < 3 ? headX(view.layer) + S + 18 : headX(view.layer - 1) - CARD - 18} y={TOP - 14} {...{ model, photo, src, thing }} layer={view.layer} row={view.row} limits={limits.head} onRow={(row) => setView({ ...view, row })} onClose={back} />
      )}
      {view.at === 'cell' && deep && <CellCard key={sel} x={headX(5) - CARD - 18} y={TOP - 14} {...{ model, photo, src, thing, limit }} onClose={back} />}
      {view.at === 'class' && deep && <ClassCard x={CLASS.x - CARD - 18} y={TOP + 20} {...{ model, photo, src, thing }} row={view.row} masks={own} onRow={(row) => setView({ at: 'class', row })} onClose={back} />}
      {view.at === 'paste' && <PasteCard key={sel} x={CLASS.x - CARD - 18} y={TOP - 14} {...{ model, photo, src, thing, limit }} pasted={pasted[sel]} onClose={back} />}
      {view.at === 'without' && <WithoutCard x={BOXES.x} y={TOP} {...{ model, photo, src, things }} onClose={back} />}
    </Stage>
  );
}
