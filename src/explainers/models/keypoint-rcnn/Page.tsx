import { useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { maxAbs, num, pct, usePack } from '../../ui';
import { area } from '../faster-rcnn/boxes';
import { BackCard } from '../faster-rcnn/Cards';
import { BoxButton, Brace, Fan, PhotoBoxes, PhotoChoice, Slider, photoUrl, split, strongest } from '../faster-rcnn/parts';
import { BoxCard, LevelCard } from '../mask-rcnn/Cards';
import { headMaps, part } from '../mask-rcnn/data';
import { Reading } from './Article';
import { CoverCard, JointsCard, LayerCard, LowCard, PeakCard, TwiceCard, short } from './Cards';
import { HEAT, JOINTS, LOW, buildPeople, twice, type ModelMeta, type PhotoMeta } from './data';
import { BACK, BOTTOM, BOXES, CARD, COLORS, FINAL, H, HEATX, HOT, LOWX, MID, NAME, PHOTO, PYR, S, TOP, W, headX, hotY, rowY } from './layout';
import { Skeleton } from './Skeleton';
import '../mask-rcnn/mask.css';
import './keypoint.css';

type View =
  | { at: 'home' }
  | { at: 'back'; stage: number; row: number }
  | { at: 'level'; level: number; row: number }
  | { at: 'box' }
  | { at: 'layer'; layer: number; row: number }
  | { at: 'low' }
  | { at: 'twice' }
  | { at: 'peak' }
  | { at: 'joints' }
  | { at: 'cover' };

const TOUR: Array<TourStep & { view: View; joint?: number }> = [
  { view: { at: 'home' }, title: 'From boxes to joints', text: 'Keypoint R-CNN finds people, and then 17 places on each body: nose, eyes, ears, shoulders, elbows, wrists, hips, knees and ankles. The first half is Faster R-CNN. The new part is open wide in the middle.' },
  { view: { at: 'box' }, title: 'First a box around the person', text: 'This model knows one name only: person. An anchor becomes a proposal, and the proposal becomes a box. Pick another box in the list to follow that one.' },
  { view: { at: 'layer', layer: 0, row: 0 }, left: true, title: 'Cut the person out', text: 'The box is cut out of the pyramid into 14 by 14 cells, as Mask R-CNN does it.' },
  { view: { at: 'layer', layer: 8, row: 0 }, title: 'Eight layers that keep the place', text: 'Eight filter layers follow. With each one a cell learns about a wider part of the body, but it still stands for its own place in the box.' },
  { view: { at: 'low' }, joint: 0, title: 'One map for each joint', text: 'Now 512 maps become 17. In the map for the nose, a cell is hot where the network expects the nose.' },
  { view: { at: 'twice' }, joint: 0, title: 'Finer without learning', text: 'The map is made twice as large by mixing neighbours. 56 by 56 cells is four times finer than the crop in each direction.' },
  { view: { at: 'peak' }, joint: 0, title: 'The hottest place is the joint', text: 'The network does not give x and y as two numbers. It paints heat, and the answer is where the peak is. Try other joints.' },
  { view: { at: 'peak' }, joint: 13, title: 'A joint that is not there', text: 'The knees of the astronaut are below the edge of the photo. Their maps still have a hottest pixel, so the network still points somewhere. But the peak is low: its height is below 0.' },
  { view: { at: 'joints' }, joint: 10, title: 'So a limit is needed', text: 'Joints with a high peak are drawn, the rest stay empty rings. Move the joint limit above the network and watch the body appear and vanish.' },
  { view: { at: 'cover' }, joint: 2, title: 'Hide a joint', text: 'A grey square covers the right eye, and PyTorch runs everything again. For the astronaut the eye is still put near its place, although it cannot be seen. Its peak is lower.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('keypoint-rcnn/model');
  return model.pack ? <Keypoints model={model.pack} /> : <>{model.gate}</>;
}

function Keypoints({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState('astronaut');
  const { pack, gate } = usePack<PhotoMeta>(`keypoint-rcnn/${id}`);
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const shown = last.current;
  const [view, setView] = useState<View>({ at: 'home' });
  const [score, setScore] = useState(0.5);
  const [sure, setSure] = useState(3);
  const [sel, setSel] = useState(0);
  const [joint, setJoint] = useState(0);
  return (
    <NetPage
      title="Keypoint R-CNN Explainer"
      tagline="Find each person, then 17 joints as hot places"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setSel(0);
        if (s !== null) setJoint(TOUR[s].joint ?? 0);
      }}
      controls={
        <>
          <PhotoChoice
            model="keypoint-rcnn"
            photos={photos}
            value={id}
            onChange={(v) => {
              setId(v);
              setSel(0);
            }}
          />
          <Slider label="Score limit" value={score} min={0.05} max={0.95} onChange={setScore} />
          <Slider label="Joint limit" value={sure} min={-5} max={18} step={0.5} onChange={setSure} />
        </>
      }
      article={<Reading model={model} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {shown ? <Board key={shown.id} model={model} photo={shown.pack} src={photoUrl('keypoint-rcnn', shown.id)} {...{ view, setView, score, sure, sel, setSel, joint, setJoint }} /> : gate}
    </NetPage>
  );
}

const TEN = Array.from({ length: 10 }, (_, r) => rowY(r) + S / 2);
const ALL = Array.from({ length: JOINTS }, (_, j) => hotY(j) + HOT.size / 2);
const LAYERS = Array.from({ length: 9 }, (_, i) => i);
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
  sure: number;
  sel: number;
  setSel: (i: number) => void;
  joint: number;
  setJoint: (j: number) => void;
}
function Board({ model, photo, src, view, setView, score, sure, sel, setSel, joint, setJoint }: BoardProps) {
  const m = model.meta;
  const names = useMemo(() => ({ names: ['nothing', 'person'] }), []);
  const { size, padded, real, detail } = photo.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const people = useMemo(() => buildPeople(photo), [photo]);
  const shown = useMemo(() => people.filter((p) => p.score > score), [people, score]);
  const person = people[sel];
  const deep = sel < detail;
  const backs = useMemo(() => m.back.map((_, i) => split(photo.get(`back${i}`))), [m, photo]);
  const levels = useMemo(() => [0, 1, 2, 3, 4].map((i) => split(photo.get(`level${i}`))), [photo]);
  const head = useMemo(() => (deep ? LAYERS.map((i) => headMaps(photo, `head${i}`, sel)) : null), [photo, deep, sel]);
  const lows = useMemo(() => (deep ? Array.from({ length: JOINTS }, (_, j) => part(photo.get('low'), sel, j)) : null), [photo, deep, sel]);
  const heats = useMemo(() => lows?.map((l) => twice(l)) ?? null, [lows]);
  const limits = useMemo(() => ({ back: backs.map((b) => strongest(b.maps)), level: levels.map((l) => strongest(l.maps)), head: head?.map((h) => strongest(h.maps)) ?? [], heat: lows ? Math.max(...lows.map(maxAbs)) : 1 }), [backs, levels, head, lows]);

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
  const boxMid = boxesY + (((person.box[1] + person.box[3]) / 2) * boxesH) / size[0];
  const unit = size[1] / FINAL.w;
  const spot = { x: FINAL.x + person.joints[joint].x / unit, y: TOP + Math.min(size[0], person.joints[joint].y) / unit };

  const path = `${curve(NAME.x + NAME.w + 1, ALL[joint], FINAL.x - 3, spot.y)}H${spot.x - 6}`;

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
        return view.layer === 0 ? name === 'boxes' || name === `level${person.level - 1}` : name === `head${view.layer - 1}`;
      case 'low':
        return name === 'head8' || (name === 'low' && (row < 0 || row === joint));
      case 'twice':
        return (name === 'low' || name === 'heat') && (row < 0 || row === joint);
      case 'peak':
        return name === 'final' || (name === 'heat' && (row < 0 || row === joint));
      case 'joints':
        return name === 'final' || name === 'heat';
      default:
        return name === 'final' || name === 'photo';
    }
  };
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const fanRow = (i: number) => (view.at === 'layer' && view.layer === i ? view.row : home && over?.startsWith(`h${i}:`) ? Number(over.split(':')[1]) : null);
  const choose = (i: number) => {
    setSel(i);
    if (['back', 'level', 'cover'].includes(view.at)) setView({ at: 'home' });
    // The layers were saved for the surest people only.
    else if (i >= detail && !home) setView({ at: 'joints' });
  };
  const open = (at: 'low' | 'twice' | 'peak', j: number) => {
    setJoint(j);
    setView({ at });
  };
  const list = people.filter((p) => p.score > score || p.index === sel).slice(0, 8);
  const drawn = [...people.filter((p) => shown.includes(p) && p !== person), person];
  const one = { model, photo, src, person, joint, onJoint: setJoint, onClose: back };

  return (
    <Stage width={W} height={H} label="Keypoint R-CNN, from photo to joints" onBack={back}>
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
            {TEN.map((y, r) => (
              <Wire key={r} d={curve(BOXES.x + BOXES.w + 3, boxMid, headX(0) - 2, y)} state={home || (view.at === 'layer' && view.layer === 0) ? 'on' : 'off'} />
            ))}
            {LAYERS.slice(1).map((i) => (
              <Fan key={i} x1={headX(i - 1) + S} x2={headX(i)} from={TEN} to={TEN} row={fanRow(i)} off={!home} />
            ))}
            <Fan x1={headX(8) + S} x2={LOWX} from={TEN} to={ALL} row={view.at === 'low' ? joint : home && over?.startsWith('j:') ? Number(over.slice(2)) : null} off={!home} />
            {ALL.map((y, j) => (
              <Wire key={j} d={`M${LOWX + HOT.size} ${y}H${HEATX}`} state={(home && over === `j:${j}`) || (view.at === 'twice' && j === joint) ? 'on' : home ? 'idle' : 'off'} />
            ))}
            <Wire d={`M${PYR.x + 104} ${pyramid[person.level - 1].top + 8}H${PYR.x + 112}V68Q${PYR.x + 112} 58 ${PYR.x + 122} 58H${headX(0) + 8}Q${headX(0) + 18} 58 ${headX(0) + 18} 68V${TOP - 4}`} state={home || (view.at === 'layer' && view.layer === 0) ? 'on' : 'off'} />
          </>
        )}
      </Wires>

      <Brace x1={PHOTO.x} x2={BOXES.x + BOXES.w} name="As before: find boxes" dim={!home && !['back', 'level', 'box'].includes(view.at)} />
      <Brace x1={headX(0)} x2={NAME.x + NAME.w} name="New: the keypoint head" dim={!home && !['layer', 'low', 'twice', 'peak', 'joints'].includes(view.at)} />
      <Brace x1={FINAL.x} x2={FINAL.x + FINAL.w} name="Answer" dim={!home && !['peak', 'joints', 'cover'].includes(view.at)} />

      <Label x={PHOTO.x + PHOTO.w / 2} y={MID - photoH / 2 - 40} w={130} name="Photo" size={`${size[1]} × ${size[0]}`} dim={!lit('photo')} />
      <At x={PHOTO.x} y={MID - photoH / 2} dim={!lit('photo')}>
        <PhotoBoxes src={src} size={size} width={PHOTO.w} boxes={[]} label="The photo that goes in" />
      </At>
      <Label x={PHOTO.x + PHOTO.w / 2} y={MID + photoH / 2 + 12} w={130} name="Cover a joint" dim={!home && view.at !== 'cover'} onClick={() => (setSel(0), setView({ at: 'cover' }))} />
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
          <At x={PYR.x - 4} y={pyramid[i].bottom + 3} w={112} className="fr-tag" style={{ textAlign: 'left' }} dim={!lit(`level${i}`)}>
            Level {i + 1}: {l.cols}×{l.rows}
          </At>
        </div>
      ))}

      <Label x={BOXES.x + BOXES.w / 2} y={boxesY - 38} w={BOXES.w} name="Boxes" size="from 1,000 proposals" dim={!lit('boxes')} />
      <At x={BOXES.x} y={boxesY} dim={!lit('boxes')}>
        <button type="button" data-nav="" tabIndex={-1} className="fr-panel" data-on={view.at === 'box' || undefined} aria-label={`How person ${sel + 1} was found`} onClick={() => setView({ at: 'box' })}>
          <PhotoBoxes src={src} size={size} width={BOXES.w} faded label="Final boxes" boxes={[...shown.map((t) => ({ box: t.box })), { box: person.box, strong: true }]} />
        </button>
      </At>
      <At x={BOXES.x} y={boxesY + boxesH + 12} w={BOXES.w} className="mr-objects" dim={!lit('boxes')}>
        {list.map((t) => (
          <button key={t.index} type="button" data-nav="" tabIndex={-1} aria-pressed={t.index === sel} onClick={() => choose(t.index)}>
            <i style={{ background: COLORS[t.index % COLORS.length] }} />
            person {t.index + 1}
            <span>{pct(t.score)}</span>
          </button>
        ))}
        {shown.length === 0 && <span className="fr-tag">Nothing passes the score limit.</span>}
        {shown.length > list.length && <span className="fr-tag">and {shown.length - list.length} more</span>}
      </At>

      {head && lows && heats ? (
        <>
          {head.map((h, i) => (
            <div key={i}>
              <Label x={headX(i) + S / 2} y={BOTTOM + 5} w={47} name={i ? `${i}` : 'crop'} size="14×14" strong={view.at === 'layer' && view.layer === i} dim={!lit(`head${i}`)} />
              {h.maps.map((map, r) => (
                <Neuron
                  key={r}
                  x={headX(i)}
                  y={rowY(r)}
                  size={S}
                  data={map}
                  rows={14}
                  cols={14}
                  limit={limits.head[i]}
                  label={`Keypoint head, ${i ? `layer ${i} of 8` : 'crop'}, map ${m.head[i][r]}`}
                  dim={!lit(`head${i}`, r)}
                  active={view.at === 'layer' && view.layer === i && view.row === r}
                  onOver={hover(`h${i}:${r}`)}
                  onOpen={() => setView({ at: 'layer', layer: i, row: r })}
                />
              ))}
            </div>
          ))}
          <Label x={LOWX + HOT.size / 2} y={BOTTOM + 5} w={56} name="17" size="28×28" dim={!lit('low')} />
          <Label x={HEATX + HOT.size / 2} y={BOTTOM + 5} w={56} name="17" size="56×56" dim={!lit('heat')} />
          <At x={LOWX - 6} y={TOP - 24} w={210} className="fr-tag" style={{ textAlign: 'left' }} dim={!lit('heat') && !lit('low')}>
            a heatmap per joint, height of the peak
          </At>
          {m.joints.map((name, j) => (
            <div key={name}>
              <Neuron x={LOWX} y={hotY(j)} size={HOT.size} data={lows[j]} rows={LOW} cols={LOW} limit={limits.heat} label={`Small heatmap for ${short(name)}`} dim={!lit('low', j)} active={view.at === 'low' && j === joint} onOver={hover(`j:${j}`)} onOpen={() => open('low', j)} />
              <Neuron x={HEATX} y={hotY(j)} size={HOT.size} data={heats[j]} rows={HEAT} cols={HEAT} limit={limits.heat} label={`Heatmap for ${short(name)}`} dim={!lit('heat', j)} active={j === joint} onOver={hover(`j:${j}`)} onOpen={() => open('twice', j)} />
              <At x={NAME.x} y={hotY(j) + 4} w={NAME.w} dim={!lit('heat', j)}>
                <button type="button" data-nav="" tabIndex={-1} className="kr-name" aria-pressed={j === joint} data-low={person.joints[j].score <= sure || undefined} title={`Where is the ${short(name)}?`} onClick={() => open('peak', j)}>
                  {short(name)} <span>{num(person.joints[j].score, 1)}</span>
                </button>
              </At>
            </div>
          ))}
        </>
      ) : (
        <At x={headX(0)} y={TOP + 60} w={400} className="mr-gone">
          The layers of the keypoint head were saved for the {detail} surest people of this photo. For this one only the joints were kept. Click a joint in the photo to see all 17.
        </At>
      )}

      <At x={FINAL.x} y={TOP} dim={!lit('final')}>
        <PhotoBoxes src={src} size={size} width={FINAL.w} boxes={[]} label="The photo with its joints">
          {[...shown].sort((a, b) => area(b.box) - area(a.box)).map((t) => (
            <BoxButton
              key={t.index}
              box={t.box}
              size={size}
              name={`person ${t.index + 1} ${pct(t.score)}`}
              on={t.index === sel}
              above={t.box[1] / unit > 20}
              quiet={t.index > 2}
              onOpen={() => {
                setSel(t.index);
                setView({ at: 'joints' });
              }}
            />
          ))}
          <svg className="kr-top" viewBox={`0 0 ${size[1]} ${size[0]}`}>
            {drawn.map((t) => (
              <Skeleton key={t.index} size={size} joints={t.joints} limit={sure} color={COLORS[t.index % COLORS.length]} picked={t === person ? joint : undefined} thin={t !== person} names={m.joints} unit={unit * Math.min(1, Math.max(0.35, Math.sqrt(area(t.box)) / unit / 90))} onPick={t === person ? (j) => (setJoint(j), setView({ at: deep ? 'peak' : 'joints' })) : undefined} />
            ))}
          </svg>
        </PhotoBoxes>
      </At>
      <At x={FINAL.x} y={TOP + finalH + 10} w={FINAL.w} className="fr-text" dim={!lit('final')}>
        {person.joints.filter((j) => j.score > sure).length} of the 17 joints of person {sel + 1} have a peak above {num(sure, 1)}. Empty rings are the others: the network points there too, but without much heat.
      </At>
      <Label x={FINAL.x + FINAL.w / 2} y={TOP + finalH + 102} w={160} name="All 17 joints" dim={!home && view.at !== 'joints'} onClick={() => setView({ at: 'joints' })} />

      <Wires width={W} height={H} over>
        {deep && (home || view.at === 'peak') && (
          <g>
            <path d={path} className="fr-under" />
            <path d={path} className="fr-path" />
          </g>
        )}
      </Wires>
      {home && (
        <Note x={PHOTO.x} y={BOTTOM + 52} w={1100}>
          Click a joint name to see how its peak becomes a place in the photo. Ten of the 512 maps of each head layer are drawn (10 of 256 in the crop), two to four in the pyramid and six in each backbone layer.
        </Note>
      )}

      {view.at === 'back' && <BackCard x={BOXES.x} y={TOP} src={src} size={size} maps={backs[view.stage]} row={view.row} channel={m.back[view.stage][view.row]} real={real[view.stage]} limit={limits.back[view.stage]} note={STAGES[view.stage]} onClose={back} />}
      {view.at === 'level' && <LevelCard x={BOXES.x} y={TOP} {...{ photo }} model={names} things={people} level={view.level} map={{ data: levels[view.level].maps[view.row], rows: levels[view.level].rows, cols: levels[view.level].cols, channel: m.pyramid[view.row] }} limit={limits.level[view.level]} onClose={back} />}
      {view.at === 'box' && <BoxCard key={sel} x={headX(0) - 20} y={TOP} {...{ photo, src }} model={names} thing={person} next="The keypoint head only starts now, with the final box." onClose={back} />}
      {view.at === 'layer' && deep && <LayerCard x={view.layer < 5 ? headX(view.layer) + S + 18 : headX(view.layer - 1) - CARD - 18} y={TOP - 14} {...one} layer={view.layer} row={view.row} limits={limits.head} onRow={(row) => setView({ ...view, row })} />}
      {view.at === 'low' && deep && <LowCard x={headX(8) - CARD - 18} y={TOP - 14} {...one} limit={limits.heat} />}
      {view.at === 'twice' && heats && <TwiceCard key={`${sel}-${joint}`} x={LOWX - CARD - 18} y={TOP - 14} {...one} heat={heats[joint]} limit={limits.heat} />}
      {view.at === 'peak' && heats && <PeakCard x={HEATX - CARD - 18} y={TOP - 14} {...one} heat={heats[joint]} limit={limits.heat} sure={sure} />}
      {view.at === 'joints' && <JointsCard x={HEATX - CARD - 18} y={TOP - 14} {...one} sure={sure} />}
      {view.at === 'cover' && <CoverCard x={BOXES.x} y={TOP - 14} {...one} person={people[0]} sure={sure} />}
    </Stage>
  );
}
