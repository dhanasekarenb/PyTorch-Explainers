import { useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Pixels, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { maxAbs, num, pct, usePack } from '../../ui';
import { Reading } from './Article';
import { area, finish, roiAlign } from './boxes';
import { BackCard, DoublesCard, FewerCard, LevelCard, PathCard, name, type Tab } from './Cards';
import { buildNet, type ModelMeta, type Net, type PhotoMeta } from './data';
import { BACK, BOTTOM, CARD, CROP, FATE, FINAL, H, MID, PHOTO, PYR, REGION, S, SCORE, STRIP, TOP, W, chooseRows, fateOf, rowMid, rowY } from './layout';
import { BoxButton, Brace, PhotoBoxes, PhotoChoice, Slider, labelled, photoUrl, split, strongest } from './parts';

type View = { at: 'home' } | { at: 'back'; stage: number; row: number } | { at: 'level'; level: number; row: number } | { at: 'path'; tab: Tab } | { at: 'doubles' } | { at: 'fewer' };

const TOUR: Array<TourStep & { view: View }> = [
  { view: { at: 'home' }, title: 'Two steps: guess, then name', text: 'Faster R-CNN finds objects and draws a box around each. First it guesses regions where something might be. Then it looks at each region and names it. The dark line follows one answer all the way back.' },
  { view: { at: 'back', stage: 2, row: 0 }, title: 'The backbone reads the photo', text: 'A normal picture network, MobileNet V3, turns the photo into maps. They get smaller and smaller, and each cell knows about a larger part of the photo.' },
  { view: { at: 'level', level: 0, row: 0 }, title: 'The feature pyramid', text: 'The maps are drawn at their real sizes. The last layer knows best what is there, an earlier one still knows more details. The pyramid adds them, so each level has both.' },
  { view: { at: 'path', tab: 'anchor' }, left: true, title: 'Start from fixed boxes', text: 'The network does not draw boxes from nothing. At every place of every level there are 15 fixed boxes, called anchors: five sizes and three shapes.' },
  { view: { at: 'path', tab: 'score' }, left: true, title: 'Is there anything here?', text: 'Each anchor gets a score that says how likely it is near some object. The small purple maps show these scores, one map for each kind of anchor.' },
  { view: { at: 'path', tab: 'move' }, left: true, title: 'Move the anchor', text: 'Four more numbers shift and stretch the anchor, so it fits better. The result is a proposal. The best ones go on. That was the first step.' },
  { view: { at: 'path', tab: 'crop' }, title: 'Cut the region out', text: 'Now the second step. Each proposal is cut out of the pyramid, not out of the photo. Whatever its size, it becomes 7 by 7 numbers in each of 256 maps.' },
  { view: { at: 'path', tab: 'name' }, title: 'Give it a name', text: 'Two dense layers and a softmax give each region a share for every class. “Background” is one of them, so the network can say that a region holds nothing.' },
  { view: { at: 'path', tab: 'box' }, title: 'Fit the box again', text: 'Now that the class is known, the box is corrected a second time. The formula is the same, but it starts from the proposal.' },
  { view: { at: 'doubles' }, title: 'Remove doubles', text: 'Many proposals land on the same object. The surest box stays, and boxes of the same class that overlap it a lot are removed. Try the two sliders above the network.' },
  { view: { at: 'fewer' }, title: 'How many proposals are needed?', text: 'PyTorch ran the network again and let fewer proposals through. For large, clear objects a handful is enough. Pick a number to see what is lost.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('faster-rcnn/model');
  return model.pack ? <Faster model={model.pack} /> : <>{model.gate}</>;
}

function Faster({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState('coffee');
  const { pack, gate } = usePack<PhotoMeta>(`faster-rcnn/${id}`);
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const shown = last.current;
  const net = useMemo(() => shown && buildNet(model, shown.pack), [model, shown]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [score, setScore] = useState(0.5);
  const [limit, setLimit] = useState(0.5);
  const [sel, setSel] = useState<number | null>(null);
  return (
    <NetPage
      title="Faster R-CNN Explainer"
      tagline="First guess where something is, then name it"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setSel(null);
      }}
      controls={
        <>
          <PhotoChoice
            model="faster-rcnn"
            photos={photos}
            value={id}
            onChange={(v) => {
              setId(v);
              setSel(null);
            }}
          />
          <Slider label="Score limit" value={score} min={0.05} max={0.95} onChange={setScore} />
          <Slider label="Overlap limit" value={limit} min={0.05} max={0.95} onChange={setLimit} />
        </>
      }
      article={<Reading model={model} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {shown && net ? <Board key={shown.id} model={model} photo={shown.pack} src={photoUrl('faster-rcnn', shown.id)} {...{ net, view, setView, score, limit, sel, setSel }} /> : gate}
    </NetPage>
  );
}

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  src: string;
  view: View;
  setView: (v: View) => void;
  score: number;
  limit: number;
  sel: number | null;
  setSel: (p: number | null) => void;
}
const NOTES = [
  'The first layer. Its 16 maps keep edges and colours at half the size of the photo. This backbone is MobileNet V3, which has its own explainer in the gallery.',
  'A quarter of the size. The maps still look like the photo, but each one answers to its own pattern.',
  'An eighth of the size. A cell now covers 8 × 8 pixels and has seen a good deal more around them.',
  'A sixteenth of the size. Details fade, and the maps begin to mark parts of things.',
  'The first layer the pyramid reads: 160 maps at a thirty-second of the size. It still knows more about details than the last layer.',
  'The last layer of the backbone, and the second one the pyramid reads. Its 960 maps know most about what is there, and least about where exactly.',
];

function Board({ model, photo, net, src, view, setView, score, limit, sel, setSel }: BoardProps) {
  const m = model.meta;
  const { size, resized, padded, real } = photo.meta;
  const [over, setOver] = useState<number | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const done = useMemo(() => finish(net.candidates, score, limit), [net, score, limit]);
  const best = done.final[0]?.proposal ?? 0;
  const chosen = sel ?? best;
  const rows = useMemo(() => chooseRows(net, done.strong, done.judged, chosen), [net, done, chosen]);
  const now = (home ? over : null) ?? chosen;
  const p = net.proposals[now];
  const fate = useMemo(() => fateOf(net, done.strong, done.judged, now), [net, done, now]);
  const backs = useMemo(() => m.stages.map((_, i) => split(photo.get(`back${i}`))), [m, photo]);
  const limits = useMemo(() => ({ back: backs.map((b) => strongest(b.maps)), level: net.levels.map((l) => strongest(l.maps)) }), [backs, net]);
  const crops = useMemo(() => new Map(rows.map((r) => [r.proposal, roiAlign(net.levels[0].maps[0], net.levels[0].rows, net.levels[0].cols, net.proposals[r.proposal].box, net.cropScale)])), [rows, net]);

  const tab = view.at === 'path' ? view.tab : null;
  const part = (...on: string[]) => home || on.includes(tab ?? view.at);
  const lit = {
    photo: part('back', 'anchor'),
    back: part('back', 'level'),
    level: (i: number) => (view.at === 'level' ? view.level === i : tab === 'crop' ? i === 0 : part('score')),
    score: part('score', 'anchor'),
    anchor: part('anchor', 'score', 'move'),
    region: part('move', 'fewer'),
    crop: part('crop', 'name'),
    fate: part('name', 'box', 'doubles'),
    final: part('box', 'doubles', 'fewer'),
  };
  const ratio = size[0] / size[1];
  const photoH = PHOTO.w * ratio;
  const regionH = REGION.w * ratio;
  const finalH = FINAL.w * ratio;
  const anchorY = TOP;
  const regionY = Math.max(anchorY + regionH + 50, BOTTOM - regionH - 20);
  const photoY = MID - photoH / 2;
  const mapH = BACK.w * ratio;
  const backPitch = 66;
  const backY = (r: number) => MID + (r - 2.5) * backPitch - mapH / 2;
  const levelW = (i: number) => net.levels[i].cols * PYR.cell;
  const levelH = (i: number) => net.levels[i].rows * PYR.cell;
  const levelX = (i: number, k: number) => PYR.x + (k % 2) * (levelW(i) + PYR.gap);
  const levelY = (i: number, k: number) => PYR.y[i] + Math.floor(k / 2) * (levelH(i) + PYR.gap);
  const levelMid = (i: number) => PYR.y[i] + levelH(i) + PYR.gap / 2;
  const levelRight = (i: number) => PYR.x + 2 * levelW(i) + PYR.gap;
  const scoreH = (SCORE.w * padded[0]) / padded[1];
  const scoreY = (k: number) => MID + (k - 2) * 56 - scoreH / 2 + 8;
  const backX = (i: number) => BACK.x + i * BACK.pitch;

  const place = (y: number, box: readonly number[], panel: { x: number; w: number }, height: number, of: readonly number[]) => ({
    x: panel.x + (((box[0] + box[2]) / 2) * panel.w) / of[1],
    right: panel.x + (box[2] * panel.w) / of[1],
    left: panel.x + (box[0] * panel.w) / of[1],
    y: y + (((box[1] + box[3]) / 2) * height) / of[0],
  });
  const rowAt = rows.findIndex((r) => r.proposal === now);
  const shape = { col: Math.floor(p.shape / 5), row: p.shape % 5 };
  const anchorBox = p.anchor.map((v, i) => Math.min(Math.max(v, 0), resized[1 - (i % 2)]));
  const aAt = place(anchorY, anchorBox, REGION, regionH, resized);
  const pAt = place(regionY, p.box, REGION, regionH, resized);
  const ends = fate.fate === 'weak' ? null : fate.fate === 'kept' ? now : fate.by!;
  const target = ends === null ? undefined : done.final.find((c) => c.proposal === ends && c.label === fate.label);
  const fAt = target && place(TOP, target.box, FINAL, finalH, resized);
  const l = net.levels[p.level];
  const cell = { x: levelX(p.level, 1) + ((Math.min(p.col, l.cols - 1) + 0.5) / l.cols) * levelW(p.level), y: levelY(p.level, 1) + ((p.row + 0.5) / l.rows) * levelH(p.level) };
  const sAt = { x: SCORE.x + shape.col * SCORE.pitch, y: scoreY(shape.row) + scoreH / 2 };
  const steps: Array<[string, boolean]> = [
    [curve(cell.x, cell.y, SCORE.x - 31, sAt.y), home || tab === 'score'],
    [curve(sAt.x + SCORE.w, sAt.y, aAt.left, aAt.y), home || tab === 'score' || tab === 'anchor'],
    [`M${aAt.x} ${anchorY + (anchorBox[3] * regionH) / resized[0]}C${aAt.x} ${regionY - 20} ${pAt.x} ${anchorY + regionH + 20} ${pAt.x} ${regionY + (p.box[1] * regionH) / resized[0]}`, home || tab === 'move'],
    ...(rowAt >= 0
      ? ([
          [curve(pAt.right, pAt.y, CROP.x - 2, rowMid(rowAt)), home],
          [`M${CROP.x + S} ${rowMid(rowAt)}H${FATE.x}`, home || tab === 'name' || tab === 'box'],
          ...(fAt ? [[curve(FATE.x + FATE.w, rowMid(rowAt), fAt.left, fAt.y), home || tab === 'box']] : []),
        ] as Array<[string, boolean]>)
      : []),
  ];
  const pointed = (q: number) => ({ onPointerEnter: () => setOver(q), onPointerLeave: () => setOver(null), onFocus: () => setOver(q), onBlur: () => setOver(null) });
  const open = (q: number, t: Tab) => {
    setSel(q);
    setView({ at: 'path', tab: t });
  };
  /** The proposal whose edges are nearest to the pointer. */
  const nearest = (x: number, y: number) => {
    const gap = (b: readonly number[]) => {
      const dx = Math.max(b[0] - x, 0, x - b[2]);
      const dy = Math.max(b[1] - y, 0, y - b[3]);
      return dx || dy ? Math.hypot(dx, dy) : Math.min(x - b[0], b[2] - x, y - b[1], b[3] - y);
    };
    return net.proposals.reduce((a, b) => (gap(b.box) < gap(a.box) ? b : a)).index;
  };
  const firstFive = view.at === 'path' && (tab === 'anchor' || tab === 'score' || tab === 'move');
  const shownFinal = done.final.slice(0, 40);
  const named = new Set(done.final.slice(0, 6));
  const doubles = done.judged.filter((j) => j.by !== null).length;

  return (
    <Stage width={W} height={H} label="Faster R-CNN, from photo to boxes" onBack={back}>
      <Wires width={W} height={H}>
        {backs[0].maps.map((_, r) => (
          <Wire key={r} d={curve(PHOTO.x + PHOTO.w, MID, BACK.x, backY(r) + mapH / 2)} state={home ? 'idle' : view.at === 'back' ? 'idle' : 'off'} />
        ))}
        {/* The pyramid reads the last two columns. */}
        <Wire d={`M${backX(4) + BACK.w / 2} ${backY(0) - 5}V${PYR.y[0] - 14}Q${backX(4) + BACK.w / 2} ${PYR.y[0] - 24} ${backX(4) + BACK.w / 2 + 10} ${PYR.y[0] - 24}H${PYR.x + 20}V${PYR.y[0] - 4}`} state={home || view.at === 'level' ? 'on' : 'off'} />
        <Wire d={`M${backX(5) + BACK.w + 3} ${levelMid(1)}H${PYR.x - 6}`} state={home || view.at === 'level' ? 'on' : 'off'} />
        <Wire d={`M${PYR.x + 12} ${PYR.y[1] - 4}V${levelY(0, 2) + levelH(0) + 38}`} state={home || view.at === 'level' ? 'on' : 'off'} />
        <Wire d={`M${PYR.x + 12} ${levelY(1, 2) + levelH(1) + 38}V${PYR.y[2] - 4}`} state={home || view.at === 'level' ? 'on' : 'off'} />
        {net.levels.map((_, i) => (
          <Wire key={i} d={curve(levelRight(i) + 3, levelMid(i), SCORE.x - 22, MID + 8)} state={home ? 'idle' : 'off'} />
        ))}
        {/* Crops are cut from level 1. */}
        <Wire d={`M${levelRight(0) - 14} ${PYR.y[0] - 4}V${66}Q${levelRight(0) - 14} 58 ${levelRight(0) - 6} 58H${CROP.x + 12}Q${CROP.x + 20} 58 ${CROP.x + 20} 66V${TOP - 24}`} state={home || tab === 'crop' ? 'on' : 'off'} />
        {rows.map((r, i) => {
          const b = place(regionY, net.proposals[r.proposal].box, REGION, regionH, resized);
          const e = r.fate === 'kept' ? done.final.find((c) => c.proposal === r.proposal && c.label === r.label) : undefined;
          const f = e && place(TOP, e.box, FINAL, finalH, resized);
          return (
            <g key={r.proposal}>
              <Wire d={curve(REGION.x + REGION.w + 2, b.y, CROP.x - 2, rowMid(i))} state={home ? 'idle' : 'off'} />
              <Wire d={`M${CROP.x + S} ${rowMid(i)}H${FATE.x}`} state={home ? 'idle' : 'off'} />
              {f && <Wire d={curve(FATE.x + FATE.w, rowMid(i), FINAL.x, f.y)} state={home ? 'idle' : 'off'} />}
            </g>
          );
        })}
      </Wires>

      <Brace x1={PYR.x} x2={REGION.x + REGION.w} name="Step 1: guess regions" dim={!home && !firstFive && view.at !== 'level' && view.at !== 'fewer'} />
      <Brace x1={CROP.x} x2={W - 16} name="Step 2: name each one" dim={!home && (firstFive || view.at === 'level' || view.at === 'back' || view.at === 'fewer')} />
      <Brace x1={BACK.x} x2={backX(5) + BACK.w} name="Backbone" dim={!home && view.at !== 'back' && view.at !== 'level'} />

      <Label x={PHOTO.x + PHOTO.w / 2} y={photoY - 40} w={180} name="Photo" size={`${size[1]} × ${size[0]}, read at ${resized[1]} × ${resized[0]}`} dim={!lit.photo} />
      <At x={PHOTO.x} y={photoY} dim={!lit.photo}>
        <PhotoBoxes src={src} size={size} width={PHOTO.w} boxes={[]} label="The photo that goes in" />
      </At>

      {backs.map((b, i) => (
        <div key={i}>
          <Label x={backX(i) + BACK.w / 2} y={backY(5) + mapH + 6} w={BACK.pitch} name={real[i][0]} size={`1/${Math.round(padded[1] / real[i][2])}`} dim={!(view.at === 'level' ? i > 3 : lit.back)} />
          {b.maps.map((map, r) => (
            <Neuron
              key={r}
              x={backX(i)}
              y={backY(r)}
              size={BACK.w}
              height={mapH}
              data={map}
              rows={b.rows}
              cols={b.cols}
              limit={limits.back[i]}
              label={`Backbone, layer ${i + 1} of 6, map ${m.back[i][r]}`}
              dim={!(view.at === 'level' ? i > 3 : view.at === 'back' ? view.stage === i && view.row === r : lit.back)}
              active={view.at === 'back' && view.stage === i && view.row === r}
              onOpen={() => setView({ at: 'back', stage: i, row: r })}
            />
          ))}
        </div>
      ))}

      {net.levels.map((v, i) => (
        <div key={i}>
          {[0, 1, 2, 3].map((k) => (
            <Neuron
              key={k}
              x={levelX(i, k)}
              y={levelY(i, k)}
              size={levelW(i)}
              height={levelH(i)}
              data={v.maps[k]}
              rows={v.rows}
              cols={v.cols}
              limit={limits.level[i]}
              label={`Pyramid level ${i + 1}, map ${m.pyramid[k]}`}
              dim={!lit.level(i)}
              active={view.at === 'level' && view.level === i && view.row === k}
              window={i === p.level && (home || tab === 'score') ? { row: Math.min(p.row, v.rows - 1), col: Math.min(p.col, v.cols - 1) } : undefined}
              onOpen={() => setView({ at: 'level', level: i, row: k })}
            />
          ))}
          <Label x={PYR.x + 52} y={levelY(i, 2) + levelH(i) + 4} w={104} name={`Level ${i + 1}`} size={`${v.cols}×${v.rows}`} dim={!lit.level(i)} />
        </div>
      ))}

      <Label x={SCORE.x + 53} y={scoreY(0) - 60} w={140} name="Objectness" size={`level ${p.level + 1}, 15 anchors`} dim={!lit.score} />
      {['wide', 'square', 'tall'].map((s, i) => (
        <At key={s} x={SCORE.x + i * SCORE.pitch - 4} y={scoreY(0) - 18} w={SCORE.w + 8} className="fr-tag" dim={!lit.score}>
          {s}
        </At>
      ))}
      {l.scores.map((map, a) => {
        const [c, r] = [Math.floor(a / 5), a % 5];
        return (
          <Neuron
            key={a}
            x={SCORE.x + c * SCORE.pitch}
            y={scoreY(r)}
            size={SCORE.w}
            height={scoreH}
            data={map}
            rows={l.rows}
            cols={l.cols}
            scale="share"
            limit={1}
            label={`Objectness of anchors: ${['wide', 'square', 'tall'][c]}, size ${m.anchorSizes[r]}`}
            dim={!lit.score || (!home && a !== p.shape)}
            active={a === p.shape}
            window={a === p.shape ? { row: p.row, col: p.col } : undefined}
            onOpen={() => open(now, 'score')}
          />
        );
      })}
      {m.anchorSizes.map((s, r) => (
        <At key={s} x={SCORE.x - 30} y={scoreY(r) + scoreH / 2 - 7} w={26} className="fr-tag" style={{ textAlign: 'right' }} dim={!lit.score}>
          {s}
        </At>
      ))}

      <Label x={REGION.x + REGION.w / 2} y={anchorY - 36} w={190} name="Anchors at one place" size="fixed boxes, the start" dim={!lit.anchor} />
      <At x={REGION.x} y={anchorY} dim={!lit.anchor}>
        <button type="button" data-nav="" tabIndex={-1} className="fr-panel" data-on={tab === 'anchor' || undefined} aria-label="The 15 anchors at one place" onClick={() => open(now, 'anchor')}>
          <PhotoBoxes src={src} size={resized} width={REGION.w} faded label="Anchors" boxes={[...Array.from({ length: 15 }, (_, s) => ({ box: l.at(p.row, p.col, s).anchor, faint: true })), { box: p.anchor, strong: true }]} />
        </button>
      </At>
      <Label x={REGION.x + REGION.w / 2} y={regionY + regionH + 5} w={190} name={`${net.proposals.length} proposals`} size="purple: how sure it is an object" dim={!lit.region} />
      <At x={REGION.x} y={regionY} dim={!lit.region}>
        <button type="button" data-nav="" tabIndex={-1} className="fr-panel" data-on={tab === 'move' || undefined} aria-label="All region proposals" onPointerLeave={() => setOver(null)} onClick={() => open(now, 'move')}>
          <PhotoBoxes src={src} size={resized} width={REGION.w} faded label="Proposals" onPoint={home ? (x, y) => setOver(nearest(x, y)) : undefined} boxes={[...[...net.proposals].reverse().map((q) => ({ box: q.box, share: q.score, faint: true })), { box: p.box, strong: true }]} />
        </button>
      </At>
      <Label x={REGION.x + REGION.w / 2} y={regionY + regionH + 46} w={190} name="Try fewer proposals" dim={!lit.region} onClick={() => setView({ at: 'fewer' })} />

      <Label x={CROP.x + S / 2} y={TOP - 22} w={64} name="7×7 crops" dim={!lit.crop} />
      <At x={STRIP.x - 24} y={BOTTOM + 6} w={64} className="fr-tag" dim={!lit.crop}>
        1,024
        <br />
        numbers
      </At>
      <Label x={FATE.x + FATE.w / 2} y={TOP - 22} w={FATE.w} name="Class and share" dim={!lit.fate} />
      {rows.map((r, i) => {
        const mine = r.proposal === now;
        const dim = !home && !mine;
        const features = net.features(r.proposal);
        const label = `Proposal ${r.proposal + 1}`;
        return (
          <div key={r.proposal}>
            <Neuron x={CROP.x} y={rowY(i)} size={S} data={crops.get(r.proposal)!} rows={7} cols={7} limit={limits.level[0]} label={`${label}, its crop`} dim={!lit.crop || dim} active={mine} onOver={(on) => setOver(on ? r.proposal : null)} onOpen={() => open(r.proposal, 'crop')} />
            <At x={STRIP.x} y={rowY(i)} w={STRIP.w} h={S} dim={!lit.crop || dim}>
              <Pixels data={features} rows={64} cols={16} limit={maxAbs(features) * 0.6} />
            </At>
            <At x={FATE.x} y={rowY(i)} w={FATE.w} dim={!lit.fate || (dim && view.at !== 'doubles')}>
              <button type="button" data-nav="" tabIndex={-1} className="fr-fate" data-on={mine || undefined} {...pointed(r.proposal)} onClick={() => open(r.proposal, 'name')} aria-label={`${label}: ${name(m.names, r.label)}, ${pct(r.share)}`}>
                <b>{name(m.names, r.label)}</b> {pct(r.share)}
                <i style={{ transform: `scaleX(${Math.max(0.01, r.share)})` }} />
                {r.fate === 'kept' ? 'kept' : r.fate === 'double' ? `a double, overlap ${num(r.iou!)}` : r.label === 0 ? 'nothing here' : 'not sure enough'}
              </button>
            </At>
          </div>
        );
      })}

      <Label x={FINAL.x + FINAL.w / 2} y={TOP - 32} w={150} name="Remove doubles" dim={!lit.final} onClick={() => setView({ at: 'doubles' })} />
      <At x={FINAL.x} y={TOP} dim={!lit.final}>
        <PhotoBoxes src={src} size={resized} width={FINAL.w} boxes={[]} label="The photo with its answers">
          {labelled(
            [...shownFinal].sort((a, b) => area(b.box) - area(a.box)),
            FINAL.w / resized[1],
            (c) => (named.has(c) ? m.names[c.label].length + 6 : 0),
            resized[1],
          ).map(({ item: c, low }) => (
              <BoxButton
                key={`${c.proposal}-${c.label}`}
                box={c.box}
                size={resized}
                low={low}
                quiet={!named.has(c)}
                name={`${m.names[c.label]} ${pct(c.score)}`}
                on={target === c}
                onOver={(on) => setOver(on ? c.proposal : null)}
                onOpen={() => open(c.proposal, 'box')}
              />
            ))}
        </PhotoBoxes>
      </At>
      <At x={FINAL.x} y={TOP + finalH + 10} w={FINAL.w} className="fr-answers" dim={!lit.final}>
        {done.final.slice(0, 6).map((c) => (
          <button key={`${c.proposal}-${c.label}`} type="button" data-nav="" tabIndex={-1} data-on={target === c || undefined} {...pointed(c.proposal)} onClick={() => open(c.proposal, 'box')}>
            {m.names[c.label]}
            <i style={{ transform: `scaleX(${c.score})` }} />
            {pct(c.score)}
          </button>
        ))}
        <p>
          {done.final.length > 6 && `And ${done.final.length - 6} more. `}
          {done.strong.length} {done.strong.length === 1 ? 'guess passes' : 'guesses pass'} the score limit, {doubles} {doubles === 1 ? 'is a double' : 'are doubles'}, {done.final.length} {done.final.length === 1 ? 'stays' : 'stay'}.
        </p>
      </At>

      <Wires width={W} height={H} over>
        {steps.map(([d, on], i) =>
          on ? (
            <g key={i}>
              <path d={d} className="fr-under" />
              <path d={d} className="fr-path" data-lost={(i === steps.length - 1 && fate.fate === 'double') || undefined} />
            </g>
          ) : null,
        )}
      </Wires>
      {home && (
        <Note x={PHOTO.x} y={BOTTOM + 70} w={960}>
          Six maps of each backbone layer and four of the 256 in each pyramid level are drawn. Ten of the {net.proposals.length} proposals continue on the right: answers, doubles and regions without a sure object. Point at a box to see where it came from.
        </Note>
      )}

      {view.at === 'back' && (
        <BackCard x={PYR.x} y={TOP} src={src} size={size} maps={backs[view.stage]} row={view.row} channel={m.back[view.stage][view.row]} real={real[view.stage]} limit={limits.back[view.stage]} note={NOTES[view.stage]} onClose={back} />
      )}
      {view.at === 'level' && <LevelCard x={SCORE.x - 14} y={TOP} {...{ model, photo, net }} level={view.level} row={view.row} limits={limits.level} onRow={(row) => setView({ ...view, row })} onClose={back} />}
      {view.at === 'path' && (
        <PathCard x={firstFive ? CROP.x - 6 : CROP.x - CARD - 14} y={62} {...{ model, photo, net, src }} tab={view.tab} p={p} row={fate} limits={limits.level} onTab={(t) => open(now, t)} onClose={back} />
      )}
      {view.at === 'doubles' && <DoublesCard x={FATE.x - CARD - 14} y={TOP} src={src} size={size} names={m.names} done={done} net={net} limit={limit} onClose={back} />}
      {view.at === 'fewer' && <FewerCard x={REGION.x - CARD - 16} y={TOP} {...{ photo, net, src }} names={m.names} onClose={back} />}
    </Stage>
  );
}
