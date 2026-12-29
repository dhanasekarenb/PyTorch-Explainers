import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Pixels, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, reducedMotion, usePack } from '../../ui';
import { Photo, Picker, Seven } from '../swin/parts';
import { AverageCard, ClassCard, ConvCard, LOOK_CARD, LookCard, MODE_NAMES, ReachCard, ReachPhoto, StemCard, WayCard, WhatIfCard, reachLayers, type ConvTab, type LookTab } from './Cards';
import { EVERY, MODES, ROWS, buildNet, groupOf, look, patchOf, settle, type Changed, type Look, type ModelMeta, type Net, type PhotoMeta, type Step } from './data';
import { AVG, BOTTOM, H, OUT_X, PANEL, PHOTO, S, STEM_X, THIN, TOP, W, layout, midY, rowY } from './layout';
import { Dials, LookPhoto, Together } from './parts';
import '../swin/swin.css';
import './maxvit.css';

type View =
  | { at: 'home' }
  | { at: 'panel'; which: 'near' | Step }
  | { at: 'stem' | 'way' | 'average'; row: number }
  | { at: 'conv'; tab: ConvTab; row: number }
  | { at: 'look'; step: Step; tab: LookTab; row: number }
  | { at: 'reach' }
  | { at: 'class'; index: number }
  | { at: 'what' };

const OPEN = 3;
const TOUR: Array<TourStep & { view: View; open: number; changed?: Changed }> = [
  { view: { at: 'home' }, open: OPEN, title: 'This is all of MaxViT-T', text: 'A photo goes in on the left and the answer comes out on the right. In between are 11 blocks. One block is open. In every block, each patch looks around three times: next to it, nearby, and across the whole photo.' },
  { view: { at: 'stem', row: 0 }, open: OPEN, title: 'Start with small filters', text: 'Two layers of 3 × 3 filters turn the photo into 64 maps, half as wide as the photo. Here you see the first of the two at work.' },
  { view: { at: 'panel', which: 'near' }, open: OPEN, title: 'Look 1: right next to you', text: 'A convolution reads 3 × 3 patches. The bright square on the photo is all that the yellow patch can hear in this look. It is cheap and good for edges and texture.' },
  { view: { at: 'conv', tab: 'dials', row: 4 }, open: OPEN, title: 'Turn channels up and down', text: 'Each inner channel has a dial. The network sets all dials for every photo anew. EfficientNet works with the same trick. Pick another channel, or another photo at the top, and watch the dials.' },
  { view: { at: 'panel', which: 'w' }, open: OPEN, left: true, title: 'Look 2: a close block', text: 'Now attention. The map is cut into blocks of 7 × 7 patches, and a patch takes from the 49 patches of its block. Purple shows how much. Everything outside the block stays silent.' },
  { view: { at: 'panel', which: 'g' }, open: OPEN, left: true, title: 'Look 3: a wide grid', text: 'Again 49 patches, but now they lie evenly spaced over the photo. Put together, they make a small, coarse copy of the whole photo. So a patch can hear the far corner at the same price.' },
  { view: { at: 'look', step: 'g', tab: 'one', row: 0 }, open: OPEN, title: 'Who takes how much?', text: 'The query of the yellow patch meets the keys of its 49 patches. A learned position number is added, and softmax makes shares. The block step does the same sum with its own weights.' },
  { view: { at: 'reach' }, open: OPEN, title: 'Near times far is everywhere', text: 'Each patch of the grid has already heard its own block. So after the grid step, news from the whole photo can reach the yellow patch, within a single block. Step through the three looks.' },
  { view: { at: 'way', row: 0 }, open: OPEN, title: 'Each look adds a change', text: 'Nothing is replaced. Every look only adds a change to the number that came in. The bars show the real sum for the yellow patch.' },
  { view: { at: 'what' }, open: OPEN, changed: { mode: 'grid', block: EVERY }, left: true, title: 'What if a look is left out?', text: 'Here all 11 blocks run without the grid step, and most answers change. Try “No block step”, or leave it out of one block only. PyTorch really ran every case.' },
  { view: { at: 'class', index: 0 }, open: 10, left: true, title: 'From patches to an answer', text: 'The last 49 patches are averaged. One more layer mixes the averages, each class weighs the result in its own way, and softmax turns the scores into shares.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('maxvit/model');
  return model.pack ? <MaxVit model={model.pack} /> : <>{model.gate}</>;
}
function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`maxvit/${id}`);
  return pack ? <Photo pixels={pack.get('pixels').data} size={40} /> : <span className="sw-wait" />;
}

function MaxVit({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`maxvit/${id}`);
  // The old photo stays on the board until the new one is here.
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const shown = last.current;
  const photo = shown?.pack ?? null;
  const net = useMemo(() => shown && buildNet(model, shown.pack, shown.id), [model, shown?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(OPEN);
  const [heads, setHeads] = useState<Record<Step, number>>({ w: 1, g: 1 });
  const [own, setAt] = useState<{ id: string; at: Cell } | null>(null);
  const [changed, setChanged] = useState<Changed>(null);
  const start = photo?.meta.spots[0];
  const at = own && own.id === shown?.id ? own.at : start ? { row: start[0], col: start[1] } : { row: 0, col: 0 };
  return (
    <NetPage
      title="MaxViT Explainer"
      tagline="See every patch look next to it, nearby, and across the whole photo"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setOpen(t?.open ?? OPEN);
        setChanged(t?.changed ?? null);
      }}
      controls={
        <>
          <div className="sw-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="sw-status" role="status">
            {changed ? (
              <>
                <span>
                  <strong>{MODE_NAMES[changed.mode]}</strong> in {changed.block === EVERY ? 'all blocks' : `block ${changed.block + 1}`}. Only the answers change, the maps show the normal run
                </span>
                <button type="button" className="xp-btn" onClick={() => setChanged(null)}>
                  Back to normal
                </button>
              </>
            ) : (
              <span className="xp-muted">Click a photo in the open block to move the yellow patch. Click a thin block to open it</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === shown?.id)?.credit ?? ''} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, heads, setHeads, at, changed, setChanged }} setAt={(c) => setAt({ id: shown!.id, at: c })} id={shown!.id} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
const sideOf = (m: Float32Array) => Math.round(Math.sqrt(m.length));
/** A large map drawn very small: neighbouring cells are averaged, because skipping cells would look like noise. */
function shrink(map: Float32Array, side: number, to: number) {
  const k = side / to;
  if (k <= 1) return map;
  const out = new Float32Array(to * to);
  for (let i = 0; i < map.length; i++) out[Math.floor(Math.floor(i / side) / k) * to + Math.floor((i % side) / k)] += map[i] / (k * k);
  return out;
}
/** The value nearly all others stay under, so a few very strong cells do not turn the rest pale. */
function strong(map: Float32Array) {
  const s = Float32Array.from(map, Math.abs).sort();
  return s[Math.floor(s.length * 0.93)] || 1;
}
const SmallMap = memo(function SmallMap({ x, row, map, dim, name, onOpen }: { x: number; row: number; map: Float32Array; dim: boolean; name: string; onOpen: () => void }) {
  const side = sideOf(map);
  const n = Math.min(side, 28);
  const small = useMemo(() => shrink(map, side, n), [map, side, n]);
  const limit = useMemo(() => strong(map), [map]);
  return (
    <At x={x} y={rowY(row) + (S - THIN.map) / 2} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="sw-thin" title={name} aria-label={`${name}, row ${row + 1}`} onClick={onOpen}>
        <Pixels data={small} rows={n} cols={n} limit={limit} />
      </button>
    </At>
  );
}, (a, b) => a.x === b.x && a.map === b.map && a.dim === b.dim && a.name === b.name);

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  id: string;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  heads: Record<Step, number>;
  setHeads: (h: Record<Step, number>) => void;
  at: Cell;
  setAt: (c: Cell) => void;
  changed: Changed;
  setChanged: (c: Changed) => void;
}
const strongest = (l: Look) => l.share.indexOf(Math.max(...l.share));
function Board({ model, photo, net, id, view, setView, open, setOpen, heads, setHeads, at, setAt, changed, setChanged }: BoardProps) {
  const m = model.meta;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const { places, panels, middle } = useMemo(() => layout(m.layers, open), [m, open]);
  const l = net.layers[open];
  const here = places[open];
  const channels = m.channels[l.stage];
  const pixels = photo.get('pixels').data;
  const row = 'row' in view ? view.row : -1;

  // The patch that looks, and its two groups of 49.
  const place = useMemo(() => settle(l, at), [l, at.row, at.col]); // eslint-disable-line react-hooks/exhaustive-deps
  const looks = useMemo(() => ({ w: look(model, photo, l, 'w', heads.w, place), g: look(model, photo, l, 'g', heads.g, place) }), [model, photo, l, heads, place]);
  const [picked, setPicked] = useState<{ now: Look; k: number } | null>(null);
  const [hover, setHover] = useState<{ step: Step; k: number } | null>(null);
  const kOf = (t: Step) => (hover?.step === t ? hover.k : picked?.now === looks[t] ? picked.k : strongest(looks[t]));
  const setCell = (c: Cell) => (setHover(null), setAt({ row: ((c.row + 0.5) * 56) / l.side, col: ((c.col + 0.5) * 56) / l.side }));
  /** A patch under the pointer counts only if it belongs to the 49. */
  const over = (step: Step) => (c: Cell | null) => {
    const q = c && groupOf(step, l.side, c);
    setHover(q && q.g === place[step].g ? { step, k: q.cell } : null);
  };
  const stem = useMemo(() => net.first.map((map) => shrink(map, 112, 56)), [net]);
  const heard = useMemo(() => reachLayers(l, place), [l, place]);

  // Opening a block with the keyboard keeps the focus in it.
  const focusOn = useRef(false);
  useEffect(() => {
    if (focusOn.current) document.querySelector<HTMLElement>('.mx-look .sw-picker')?.focus({ preventScroll: true });
    focusOn.current = false;
  }, [open]);
  const openBlock = (n: number) => {
    focusOn.current = document.activeElement?.matches(':focus-visible') ?? false;
    setHover(null);
    setOpen(n);
    setView({ at: 'home' });
  };
  // On a screen that shows only part of the board, bring the open block or the described panel into view. Cards do this for themselves.
  const board = useRef<HTMLSpanElement>(null);
  const target = view.at === 'panel' ? panels[{ near: 0, w: 1, g: 2 }[view.which]] - 20 : here.x - 20;
  const shown = useRef(target);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    const same = shown.current === target;
    shown.current = target;
    if (same || !(home || view.at === 'panel') || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: (target * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [target]); // eslint-disable-line react-hooks/exhaustive-deps

  /** Beside its part: on the right where it fits, else on the left. */
  const beside = (x: number, size: number, w: number) => (x + size + 12 + w <= W - 8 ? x + size + 12 : x - 12 - w >= 8 ? x - 12 - w : null);
  /** Where neither side has room, the card lies over its part, which then fades. */
  const near = (x: number, size: number, w: number) => beside(x, size, w) ?? Math.max(8, Math.min(W - 8 - w, x + size / 2 - w / 2));

  /** Which parts stay bright while a card is open. */
  type Part = 'photo' | 'stem' | 'near' | 'w' | 'g' | 'conv' | 'mid' | 'out' | 'average' | 'class' | 'reach' | 'what';
  const bright = (part: Part, r = -1): boolean => {
    if (home) return true;
    const mine = r === -1 || r === row;
    if (view.at === 'panel') return part === view.which;
    if (view.at === 'stem') return part === 'photo' || (part === 'stem' && mine);
    if (view.at === 'conv') return part === 'near' || (view.tab === 'back' && part === 'conv' && mine);
    if (view.at === 'look') return part === view.step && beside(panels[view.step === 'w' ? 1 : 2], PANEL.w, LOOK_CARD) !== null;
    if (view.at === 'way') return mine && (part === 'conv' || part === 'mid' || part === 'out');
    if (view.at === 'average') return mine && part === 'average';
    if (view.at === 'class') return part === 'class' || part === 'average';
    if (view.at === 'reach') return part === 'reach';
    return part === 'class' || part === 'what';
  };

  const { classes } = photo.meta;
  const run = changed ? photo.meta.off[changed.mode][changed.block] : null;
  const probs = run ? run.probs : photo.meta.probs;
  const cardY = 60;
  const stages = m.facts.blocks.map((n, s) => {
    const ks = m.layers.flatMap((q, i) => (q.stage === s ? [i] : []));
    const [a, z] = [places[ks[0]], places[ks.at(-1)!]];
    return { s, n, ks, x: (a.x + z.x + z.w) / 2, w: z.x + z.w - a.x, open: ks.includes(open) };
  });
  const topAvg = maxAbs(net.averages);
  const conv = (tab: ConvTab) => () => setView({ at: 'conv', tab, row: 4 });
  const space = l.side / 7;
  const spread = space === 1 ? 'All 49 patches of this small map' : `49 patches, spread ${space} apart`;
  /** The columns of maps a shortcut runs over, from one look to the next. */
  const before = open === 0 ? STEM_X + S / 2 : places[open - 1].outX + places[open - 1].outW / 2;
  const hops = [before, middle[0] + THIN.map / 2, middle[1] + THIN.map / 2, here.outX + S / 2];

  const attention = (step: Step) => {
    const px = panels[step === 'w' ? 1 : 2];
    const now = looks[step];
    const k = kOf(step);
    const most = strongest(now);
    const dim = !bright(step);
    const far = patchOf(step, l.side, now.g, k);
    return (
      <div key={step}>
        <At x={px} y={PANEL.y} w={PANEL.w} h={PANEL.h} className="sw-panel" dim={dim} />
        <At x={px + 8} y={PANEL.y + 7} w={PANEL.pic} className="mx-head" dim={dim}>
          <b>{step === 'w' ? '2. A close block' : '3. A wide grid'}</b>
          <span>attention with 49 patches</span>
        </At>
        <At x={px + 8} y={PANEL.y + 46} dim={dim} className="mx-look">
          <Picker nav side={l.side} size={PANEL.pic} at={place} onPick={setCell} onOver={over(step)} onEnter={() => setView({ at: 'look', step, tab: 'one', row: 0 })} label={`${step === 'w' ? 'Block' : 'Grid'} step of block ${open + 1}. The patch in row ${place.row + 1}, column ${place.col + 1} takes ${pct(now.share[k])} from row ${far.row + 1}, column ${far.col + 1}. Enter opens the sum`}>
            <LookPhoto pixels={pixels} size={PANEL.pic} kind={step} side={l.side} at={place} g={now.g} k={k} share={now.share} dots={l.whole ? undefined : l.spots} />
          </Picker>
        </At>
        <At x={px + 8} y={PANEL.y + 247} w={PANEL.pic} className="mx-under" dim={dim}>
          {step === 'w' ? '49 patches side by side' : spread}
        </At>
        <At x={px + 8} y={PANEL.y + 284} w={PANEL.pic} className="mx-heads" dim={dim}>
          <span>
            Head<small>{l.heads > 2 ? `2 of ${l.heads}` : 'both'}</small>
          </span>
          {l.kept[step].map((h, i) => (
            <button key={h} type="button" data-nav="" tabIndex={-1} aria-pressed={i === heads[step]} aria-label={`${step === 'w' ? 'Block' : 'Grid'} step, head ${h + 1}, looks ${i ? 'furthest' : 'nearest'}`} title={i ? 'Looks furthest on average' : 'Looks nearest on average'} onClick={() => setHeads({ ...heads, [step]: i })}>
              <b>{h + 1}</b> {i ? 'far' : 'near'}
            </button>
          ))}
        </At>
        <At x={px + 8} y={PANEL.y + 330} w={92} dim={dim} className="mx-small">
          <span>put together</span>
          <Together pixels={pixels} step={step} side={l.side} g={now.g} size={92} />
        </At>
        <At x={px + 112} y={PANEL.y + 330} w={92} dim={dim} className="mx-small">
          <span>shares</span>
          <Seven data={now.share} size={92} scale="share" limit={now.share[most]} q={now.q} k={k} onOver={(c) => setHover(c === null ? null : { step, k: c })} onPick={(c) => (setPicked({ now, k: c }), setView({ at: 'look', step, tab: 'one', row: 0 }))} label="Shares of the 49 patches" />
        </At>
        <At x={px + 8} y={PANEL.y + 448} w={PANEL.pic} className="mx-says" dim={dim}>
          Yellow takes <b>{pct(now.share[k])}</b> from {k === now.q ? 'itself' : 'the white one'}
          {k === most && ', the most of all'}.
        </At>
        <At x={px + 8} y={PANEL.y + 516} w={PANEL.pic} className="mx-buttons" dim={dim}>
          <button type="button" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'look', step, tab: 'one', row: 0 })}>
            Step by step
          </button>
          <button type="button" data-nav="" tabIndex={-1} aria-label={`MLP after the ${step === 'w' ? 'block' : 'grid'} step`} onClick={() => setView({ at: 'look', step, tab: 'mlp', row: 0 })}>
            MLP
          </button>
        </At>
      </div>
    );
  };

  return (
    <Stage width={W} height={H} label="MaxViT-T, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <g className="sw-g" data-dim={!home || undefined}>
          {ALL.map((r) => (
            <g key={r}>
              <Wire d={curve(PHOTO.x + PHOTO.w, PHOTO.y + PHOTO.w / 2, STEM_X, midY(r))} />
              <Wire d={`M${STEM_X + S} ${midY(r)}H${places[0].x}`} />
              {places.slice(1).map((p, i) => (
                <Wire key={i} d={`M${places[i].outX + places[i].outW} ${midY(r)}H${p.x}`} />
              ))}
              <Wire d={`M${here.x} ${midY(r)}H${middle[0]}M${middle[0] + THIN.map} ${midY(r)}H${middle[1]}M${middle[1] + THIN.map} ${midY(r)}H${here.outX}`} />
              <Wire d={`M${places[10].outX + places[10].outW} ${midY(r)}H${AVG.x}`} />
              {ALL.map((j) => (
                <Wire key={j} d={curve(AVG.x + AVG.w, midY(r), OUT_X, midY(j))} />
              ))}
            </g>
          ))}
        </g>
        {hops.slice(1).map((x, i) => (
          <g key={i} className="sw-plus" data-faint={(!home && view.at !== 'way') || undefined}>
            <path className="mx-skip" d={`M${hops[i] + (i ? 8 : 0)} ${i ? 93 : TOP - 6}${i ? 'l4 -3' : ''}V64q0 -7 7 -7H${x - 7}q7 0 7 7V${93 - 7}`} />
            <circle cx={x} cy={93} r={6.5} />
            <path d={`M${x - 3.5} 93h7M${x} 89.5v7`} />
          </g>
        ))}
      </Wires>
      <span ref={board} hidden />

      <At x={PHOTO.x} y={PHOTO.y} dim={!bright('photo')}>
        <Photo pixels={pixels} size={PHOTO.w} />
      </At>
      <Label x={PHOTO.x + PHOTO.w / 2} y={PHOTO.y - 38} w={100} name="photo" size="(224, 224, 3)" dim={!bright('photo')} />
      <Label x={STEM_X + S / 2 - 6} y={BOTTOM + 6} w={92} name="first filters" size="(112, 112, 64)" strong={view.at === 'stem'} dim={!bright('stem')} />
      {stem.map((map, r) => (
        <Neuron key={r} x={STEM_X} y={rowY(r)} size={S} data={map} rows={56} cols={56} limit={strong(map)} label={`First filters, channel ${m.first[r]}`} dim={!bright('stem', r)} active={view.at === 'stem' && row === r} onOpen={() => setView({ at: 'stem', row: r })} />
      ))}

      {stages.map(({ s, n, ks, x, w, open: wide }) => (
        <At key={s} x={x - Math.max(w, 66) / 2} y={6} w={Math.max(w, 66)} dim={!home && !(wide && ['panel', 'conv', 'look', 'way'].includes(view.at))} className="nx-label sw-stage">
          <button type="button" data-nav="" tabIndex={-1} data-open={wide || undefined} aria-label={`Stage ${s + 1}, ${n} blocks. Open its first block`} onClick={() => openBlock(ks[0])}>
            <b>{w < 60 ? `Stage ${s + 1}` : `Stage ${s + 1}${wide ? `, block ${open + 1}` : ''}`}</b>
            <small>
              ({56 >> s}, {56 >> s}, {m.facts.channels[s]})
            </small>
          </button>
        </At>
      ))}
      {net.layers.map((q, i) => i !== open && (
        <div key={i}>
          {ALL.map((r) => (
            <SmallMap key={r} x={places[i].x} row={r} map={q.out[r]} dim={!home} name={`Open block ${i + 1}`} onOpen={() => openBlock(i)} />
          ))}
          <At x={places[i].x} y={BOTTOM + 6} w={places[i].w} className="sw-count" dim={!home}>
            {i + 1}
          </At>
        </div>
      ))}

      {/* The open block: three looks side by side, each with its result. */}
      <At x={panels[0]} y={PANEL.y} w={PANEL.w} h={PANEL.h} className="sw-panel" dim={!bright('near')} />
      <At x={panels[0] + 8} y={PANEL.y + 7} w={PANEL.pic} className="mx-head" dim={!bright('near')}>
        <b>1. Right next to it</b>
        <span>convolution with dials</span>
      </At>
      <At x={panels[0] + 8} y={PANEL.y + 46} dim={!bright('near')} className="mx-look">
        <Picker nav side={l.side} size={PANEL.pic} at={place} onPick={setCell} onEnter={conv('near')} label={`Convolution of block ${open + 1}. The patch in row ${place.row + 1}, column ${place.col + 1} hears 3 by 3 places. Enter opens the sum`}>
          <LookPhoto pixels={pixels} size={PANEL.pic} kind="near" side={l.side} stride={l.stride} at={place} dots={l.whole ? undefined : l.spots} />
        </Picker>
      </At>
      <At x={panels[0] + 8} y={PANEL.y + 247} w={PANEL.pic} className="mx-under" dim={!bright('near')}>
        {l.stride === 2 ? '3 × 3 places of the finer input map' : 'The patch and its 8 neighbours'}
      </At>
      <At x={panels[0] + 8} y={PANEL.y + 286} w={PANEL.pic} className="mx-chain" dim={!bright('near')}>
        <button type="button" data-nav="" tabIndex={-1} aria-label="3 by 3 filters" onClick={conv('near')}>
          <span className="mx-kernel">
            <Pixels data={Float32Array.from(l.filter[4].weights)} rows={3} cols={3} scale="weight" />
          </span>
          <span>
            <b>3 × 3 filters</b>
            one for each of {l.wide.toLocaleString('en')} inner channels
          </span>
        </button>
        <button type="button" data-nav="" tabIndex={-1} aria-label="Channel dials" onClick={conv('dials')} data-tall="">
          <span>
            <b>Dials</b>
            10 of {l.wide.toLocaleString('en')}, set for this photo
          </span>
          <Dials dials={l.dials} size={[178, 74]} />
        </button>
        <button type="button" data-nav="" tabIndex={-1} aria-label="Back to fewer channels, plus the shortcut" onClick={conv('back')}>
          <span>
            <b>Back to {l.channels} channels</b>
            and add the shortcut
          </span>
        </button>
      </At>
      {attention('w')}
      {attention('g')}
      {([l.conv, l.mid] as const).map((maps, i) => maps.map((map, r) => <SmallMap key={`${i}-${r}`} x={middle[i]} row={r} map={map} dim={!bright(i ? 'mid' : 'conv', r)} name={`Block ${open + 1} after look ${i + 1}, channel ${channels[r]}`} onOpen={() => setView({ at: 'way', row: r })} />))}
      {l.out.map((map, r) => (
        <Neuron key={r} x={here.outX} y={rowY(r)} size={S} data={map} rows={l.side} cols={l.side} limit={strong(map)} label={`Block ${open + 1}, result, channel ${channels[r]}`} dim={!bright('out', r)} active={view.at === 'way' && row === r} onOpen={() => setView({ at: 'way', row: r })} />
      ))}
      <Label x={here.outX + S / 2 - 2} y={BOTTOM + 6} w={64} name="result" size={`${l.channels} maps`} strong={view.at === 'way'} dim={!bright('out')} />

      <Label x={AVG.x + AVG.w / 2 + 8} y={BOTTOM + 6} w={64} name="average" size="(512)" strong={view.at === 'average'} dim={!bright('average')} />
      {ALL.map((r) => (
        <Neuron key={r} x={AVG.x} y={midY(r) - 8} size={AVG.w} height={16} data={Float32Array.of(net.averages[r])} rows={1} cols={1} limit={topAvg} label={`Average of channel ${m.channels[3][r]}: ${num(net.averages[r], 2)}`} dim={!bright('average', r)} active={view.at === 'average' && row === r} onOpen={() => setView({ at: 'average', row: r })} />
      ))}
      <Label x={OUT_X + 54} y={TOP - 46} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!bright('class')} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 5} y={rowY(j) + 1} w={W - OUT_X - 9} dim={!bright('class')}>
          <button type="button" data-nav="" tabIndex={-1} className="sw-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} aria-label={`${m.names[c]}, ${pct(probs[j])}`}>
            <span>
              {m.names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 104, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== classes[0] && (
        <At x={OUT_X + 5} y={BOTTOM + 14} w={W - OUT_X - 9} className="sw-now">
          Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}

      {/* How far news travels in the open block, and the experiment. */}
      <At x={16} y={646} dim={!bright('reach')}>
        <button type="button" className="mx-reach-button" data-nav="" tabIndex={-1} aria-label={`How far news travels in block ${open + 1}: ${heard.map((h) => pct(h.part)).join(', ')} of the photo`} data-on={view.at === 'reach' || undefined} onClick={() => setView({ at: 'reach' })}>
          <span className="mx-reach-text">
            <b>What can reach the yellow patch in block {open + 1}?</b>
            Bright is heard, after each look
          </span>
          {heard.map((h, i) => (
            <span key={i} className="mx-reach-one">
              <ReachPhoto pixels={pixels} size={80} layer={l} at={place} heard={h} />
              <span>
                look {i + 1}
                <b>{pct(h.part)}</b>
              </span>
            </span>
          ))}
        </button>
      </At>
      <At x={930} y={660} w={420} className="sw-what" dim={!bright('what')}>
        <span>What if a look is left out?</span>
        <div>
          {MODES.map((mode) => (
            <button key={mode} type="button" data-nav="" tabIndex={-1} aria-pressed={changed?.mode === mode} onClick={() => (setChanged({ mode, block: changed?.block ?? EVERY }), setView({ at: 'what' }))}>
              {MODE_NAMES[mode]}
            </button>
          ))}
        </div>
      </At>

      {view.at === 'stem' && <StemCard x={STEM_X + S + 18} y={cardY} model={model} net={net} row={row} onClose={back} />}
      {view.at === 'conv' && <ConvCard x={near(panels[0], PANEL.w, 700)} y={cardY} model={model} layer={l} row={view.row} onRow={(r) => setView({ ...view, row: r })} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} onClose={back} />}
      {view.at === 'look' && (
        <LookCard x={near(panels[view.step === 'w' ? 1 : 2], PANEL.w, LOOK_CARD)} y={cardY} {...{ model, photo, place }} layer={l} head={heads[view.step]} now={looks[view.step]} k={kOf(view.step)} onK={(k) => (setHover(null), setPicked({ now: looks[view.step], k }))} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} row={view.row} onRow={(r) => setView({ ...view, row: r })} onClose={back} />
      )}
      {view.at === 'way' && <WayCard x={Math.max(8, here.outX - 660 - 14)} y={cardY} photo={photo} layer={l} row={view.row} channel={channels[view.row]} place={place} onAt={setCell} onClose={back} />}
      {view.at === 'reach' && <ReachCard x={200} y={cardY} photo={photo} layer={l} place={place} onAt={setCell} onClose={back} />}
      {view.at === 'average' && <AverageCard x={AVG.x - 430 - 18} y={cardY} net={net} row={row} channel={m.channels[3][row]} onClose={back} />}
      {view.at === 'class' && <ClassCard x={AVG.x - 520 - 18} y={cardY} model={model} photo={photo} index={view.index} changed={!!changed} onClose={back} />}
      {view.at === 'what' && changed && <WhatIfCard x={OUT_X - 700 - 40} y={cardY} model={model} photo={photo} id={id} block={open} changed={changed} onChange={setChanged} onClose={back} />}
    </Stage>
  );
}

/* ---------------------------------------------------------------- article */

const NICE: Record<string, [name: string, link: string]> = { resnet50: ['ResNet-50', '/resnet/'], efficientnet_b4: ['EfficientNet-B4', '/efficientnet/'], swin_t: ['Swin-T', '/swin/'], vit_b_16: ['ViT-B/16', '/vit/'] };
function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { facts, others, kept } = model.meta;
  const table = [...others.map((o) => ({ ...o, nice: NICE[o.name][0], link: NICE[o.name][1] as string | null })), { ...facts, nice: 'MaxViT-T', link: null }];
  return (
    <>
      <h2>What is MaxViT?</h2>
      <div className="sw-intro">
        {photo && (
          <div className="sw-photo-big">
            <Photo pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          MaxViT is a network for pictures that mixes two families. From convolutional networks it takes small filters, which are good at details next to each
          other. From transformers it takes attention, where a patch chooses what to listen to. The name stands for “multi-axis” attention: one step looks
          close by, one step looks far. Zhengzhong Tu and colleagues at Google presented it in 2022.
        </p>
        <p>
          All blocks are built the same way, from the first to the last. So even the first block, where the map is still large, can bring in news from far away.
        </p>
      </div>
      <h2>Why two kinds of attention?</h2>
      <p>
        Letting every patch look at every other patch gets very expensive on a large map. In the first stage there are 3,136 patches, which makes almost 10
        million pairs for one head. MaxViT lets a patch look at only 49 patches, but twice. First at a block of 7 × 7 neighbours, then at a grid of 7 × 7
        patches spread evenly over the photo. Both cost the same, together about 307 thousand pairs.
      </p>
      <p>
        <a href="/swin/">Swin Transformer</a> has the same small blocks, but solves the borders differently. It moves the blocks a little in every second
        step, so news travels further from block to block. MaxViT's grid jumps across the whole photo at once.
      </p>
      <h2>The convolution and its dials</h2>
      <p>
        Each block starts with the building part of <a href="/efficientnet/">EfficientNet</a>: make many channels, filter each one on its own, turn each up or
        down with a dial, and go back to fewer channels. The dials depend on the photo.
      </p>
      <h2>What the experiment shows</h2>
      <p>
        If the block step or the grid step is left out of one single block, almost nothing happens: {kept.block[0]} and {kept.grid[0]} of 55 runs keep their answer. Left out
        of all blocks, it hurts. Without block steps {kept.block[1]} of 5 photos keep their answer, without grid steps {kept.grid[1]}, and without both {kept.both[1] || 'none'}. Five
        photos are few, and the network never learned to work without a step. So this shows what this trained network leans on, not how good a network would be that was
        trained without it.
      </p>
      <h2>Next to its relatives</h2>
      <div className="sw-scroll">
        <table className="sw-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Picture</th>
              <th scope="col">Weights</th>
              <th scope="col">Billion multiplications</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {table.map((o) => (
              <tr key={o.nice}>
                <th scope="row">{o.link ? <a href={o.link}>{o.nice}</a> : o.nice}</th>
                <td>{o.picture}</td>
                <td>{(o.params / 1e6).toFixed(1)} million</td>
                <td>{o.ops.toFixed(1)}</td>
                <td>{o.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        The numbers are published by torchvision with the first ImageNet weights of each model. “Right first time” is the share of ImageNet validation photos where the best
        guess was correct. The models were trained with different recipes, so the table does not compare the designs alone. MaxViT-T has {facts.blocks.join(', ')} blocks in its four stages,
        with {facts.channels.join(', ')} channels.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click one of the three photos in the open block to move the yellow patch, and point at other patches to see how much it takes from them.
        Choose a head under the photo, or open another block by clicking it. Click any map to see what each look adds. Escape or a click on empty space brings you
        back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for weights <Key scale="weight" low="negative" high="positive" /> and for shares and dials <Key scale="share" />. Each map on the board has its own colour strength,
        because some channels hold much larger numbers than others.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's MaxViT-T with its ImageNet weights. Your browser calculates the first filters, the dials, the attention shares and the sums in the cards from
        saved numbers. Everything else, and every run of the experiment, was saved from PyTorch. So you can explore these five photos, but not add your own.
      </p>
      <p>
        Some of it is a selection. Ten channels per stage are drawn, out of 64 to 512, and ten of the inner channels of each convolution, those whose dials differ most between the
        photos. In each attention step two heads are kept, the one that looks nearest and the one that looks furthest, on average over the five photos. In the first two stages four patches can look, the most
        detailed place in each quarter of the photo. From stage 3 on, every patch can. The model is not always sure: it gives the flower photo only a small share for daisy.
      </p>
    </>
  );
}
