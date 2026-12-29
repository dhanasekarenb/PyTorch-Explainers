import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Pixels, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, reducedMotion, usePack } from '../../ui';
import { ATTENTION_CARD, AttentionCard, AverageCard, ClassCard, CostCard, EmbedCard, MODE_NAMES, MergeCard, MlpCard, PairSquare, ShiftCard, SumCard, WhatIfCard, type AttentionTab, type ShiftTab, type SumTab } from './Cards';
import { EVERY, MODES, ROWS, WIN, buildNet, look, pairs, patchOf, settle, type Changed, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG, BOTTOM, EMBED_X, H, OUT_X, PANEL, PHOTO, S, THIN, TOP, W, layout, midY, rowY } from './layout';
import { Patch, Photo, Picker, Seven, WindowPhoto, WindowSign } from './parts';
import './swin.css';

type View =
  | { at: 'home' }
  | { at: 'embed' | 'mlp' | 'average'; row: number }
  | { at: 'sum'; row: number; tab: SumTab }
  | { at: 'merge'; stage: number; row: number }
  | { at: 'attention'; tab: AttentionTab }
  | { at: 'shift'; tab: ShiftTab }
  | { at: 'class'; index: number }
  | { at: 'cost'; stage: number }
  | { at: 'what' };

const TOUR: Array<TourStep & { view: View; open: number; changed?: Changed }> = [
  { view: { at: 'home' }, open: 5, title: 'This is all of Swin-T', text: 'A photo goes in on the left and the answer comes out on the right. In between are 12 blocks in 4 stages. One block is open and shows a window at work, the others are thin. Blue is positive, red is negative, purple is a share.' },
  { view: { at: 'embed', row: 0 }, open: 5, title: 'Cut the photo into patches', text: 'Swin cuts the photo into 56 × 56 tiny patches of 4 × 4 pixels. Each patch is turned into 96 numbers. Every map on the board shows one of these numbers for all patches.' },
  { view: { at: 'home' }, open: 4, title: 'The first big idea: windows', left: true, text: 'In a plain Vision Transformer, every patch looks at every other patch. Here a patch looks only at the 49 patches in its own window. The white lines are the windows. Click any patch on the big photo to let it look.' },
  { view: { at: 'attention', tab: 'one' }, open: 4, title: 'Who takes how much?', text: 'The query of the yellow patch meets the key of every patch in the window. A good match gives a high number. The learned position number is added, and softmax turns the 49 results into shares.' },
  { view: { at: 'attention', tab: 'position' }, open: 7, title: 'Where is the other patch?', left: true, text: 'Each head has learned one number for every step up, down, left and right. This head has learned to look very close by. Pick another place and see which number is used.' },
  { view: { at: 'shift', tab: 'shift' }, open: 5, title: 'The second big idea: the shift', text: 'If windows never moved, neighbours on two sides of a border would never meet. So in every second block all windows move by 3 patches. Watch the photo roll, so that only full windows remain.' },
  { view: { at: 'shift', tab: 'reach' }, open: 5, title: 'News travels further', text: 'The bright part is what can have reached the yellow patch so far. With the shift it soon covers the whole photo. Without it, the border stays closed until the last stage. Press Play below the photos.' },
  { view: { at: 'merge', stage: 1, row: 0 }, open: 5, title: 'Merge patches', left: true, text: 'After each stage but the last, 2 × 2 neighbours become one patch with twice as many numbers. The map shrinks from 56 to 28, 14 and 7. A window always has 49 patches, so it covers more and more of the photo.' },
  { view: { at: 'cost', stage: 0 }, open: 5, title: 'Why bother with windows?', text: 'The first stage has 3,136 patches. Comparing all of them with each other would take almost 10 million pairs for each head. Windows need 64 times fewer.' },
  { view: { at: 'what' }, open: 5, changed: { mode: 'bias', block: EVERY }, left: true, title: 'What if we take a part away?', text: 'Here all position numbers are 0, and most answers break. Now try “Windows never move”. PyTorch ran every case, and the result may surprise you.' },
  { view: { at: 'class', index: 0 }, open: 11, left: true, title: 'From patches to an answer', text: 'The last 49 patches are averaged. Each class weighs the 768 averages in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('swin/model');
  return model.pack ? <Swin model={model.pack} /> : <>{model.gate}</>;
}

function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`swin/${id}`);
  return pack ? <Photo pixels={pack.get('pixels').data} size={40} /> : <span className="sw-wait" />;
}

/** Where the yellow patch starts, on the 56 × 56 grid: somewhere with detail in the photo. */
const START: Record<string, Cell> = { cat: { row: 22, col: 22 }, coffee: { row: 26, col: 34 }, rocket: { row: 34, col: 26 }, flower: { row: 28, col: 26 }, temple: { row: 22, col: 26 } };

function Swin({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`swin/${id}`);
  // The old photo stays on the board until the new one is here.
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const photo = last.current?.pack ?? null;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(5);
  const [head, setHead] = useState(0);
  const [at, setAt] = useState<Cell>(START[id]);
  const [changed, setChanged] = useState<Changed>(null);
  return (
    <NetPage
      title="Swin Transformer Explainer"
      tagline="See how patches talk inside windows, and how the windows move"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(t.open);
        setChanged(t?.changed ?? null);
      }}
      controls={
        <>
          <div className="sw-photos">
            <Choice label="Photo" hideLabel value={id} onChange={(v) => (setId(v), setAt(START[v]))} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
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
              <span className="xp-muted">Click a patch on the big photo to let it look. Click a thin block to open it</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === last.current?.id)?.credit ?? ''} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, head, setHead, at, setAt, changed, setChanged }} id={last.current!.id} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);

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
const ThinRow = memo(function ThinRow({ block, row, x, map, side, dim, onOpen }: { block: number; row: number; x: number; map: Float32Array; side: number; dim: boolean; onOpen: (block: number, row: number) => void }) {
  const n = Math.min(side, 28);
  const small = useMemo(() => shrink(map, side, n), [map, side, n]);
  const limit = useMemo(() => strong(map), [map]);
  return (
    <At x={x} y={rowY(row) + (S - THIN.map) / 2} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="sw-thin" title={`Block ${block + 1}`} aria-label={`Open block ${block + 1}, row ${row + 1}`} onClick={() => onOpen(block, row)}>
        <Pixels data={small} rows={n} cols={n} limit={limit} />
      </button>
    </At>
  );
});

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  id: string;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  head: number;
  setHead: (h: number) => void;
  at: Cell;
  setAt: (c: Cell) => void;
  changed: Changed;
  setChanged: (c: Changed) => void;
}
const KIND = ['near', 'far', 'uneven'];
function Board({ model, photo, net, id, view, setView, open, setOpen, head, setHead, at, setAt, changed, setChanged }: BoardProps) {
  const m = model.meta;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const { places, merges } = useMemo(() => layout(m.blocks, open), [m, open]);
  const b = net.blocks[open];
  const here = places[open];
  const channels = m.channels[b.stage];
  const pixels = photo.get('pixels').data;
  const row = 'row' in view ? view.row : -1;

  // The patch that looks, its window, and the patch it is compared with.
  const place = useMemo(() => settle(b, at), [b, at]);
  const now = useMemo(() => look(model, photo, b, head, place.saved, place.win, place.cell), [model, photo, b, head, place]);
  const most = useMemo(() => now.share.indexOf(Math.max(...now.share)), [now]);
  const [picked, setPicked] = useState<{ now: typeof now; k: number } | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const k = hover ?? (picked?.now === now ? picked.k : most);
  const kAt = patchOf(b.side, b.shift, place.win, k);
  const setCell = useCallback((c: Cell, side: number) => (setHover(null), setAt({ row: ((c.row + 0.5) * 56) / side, col: ((c.col + 0.5) * 56) / side })), [setAt]);
  const setQ = (cell: number) => setCell(patchOf(b.side, b.shift, place.win, cell), b.side);
  /** A patch under the pointer counts only if it lies in the window of the looking patch. */
  const over = (c: Cell | null) => {
    if (!c) return setHover(null);
    const s = settle(b, { row: ((c.row + 0.5) * 56) / b.side, col: ((c.col + 0.5) * 56) / b.side });
    setHover(!s.moved && s.saved === place.saved ? s.cell : null);
  };

  // Opening a block with the keyboard keeps the focus in it.
  const focusOn = useRef(false);
  useEffect(() => {
    if (focusOn.current) document.querySelector<HTMLElement>('.sw-big .sw-picker')?.focus({ preventScroll: true });
    focusOn.current = false;
  }, [open]);
  const openBlock = useCallback(
    (n: number) => {
      focusOn.current = document.activeElement?.matches(':focus-visible') ?? false;
      setHover(null);
      setOpen(n);
      setView({ at: 'home' });
    },
    [setOpen, setView],
  );
  // On a screen that shows only part of the board, bring the open block into view. Cards do this for themselves.
  const board = useRef<HTMLDivElement>(null);
  const shown = useRef(open);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    const same = shown.current === open;
    shown.current = open;
    if (same || !home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: ((here.x - 20) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const before = open === 0 ? { x: EMBED_X, w: S } : { x: places[open - 1].outX, w: places[open - 1].outW };
  /** Which parts stay bright while a card is open. */
  const bright = (col: 'photo' | 'embed' | 'before' | 'panel' | 'mlp' | 'out' | 'average' | 'class' | 'cost' | 'what' | 'signs', r = -1): boolean => {
    if (home) return true;
    const mine = r === -1 || r === row;
    if (view.at === 'embed') return col === 'photo' || (col === 'embed' && mine);
    if (view.at === 'attention') return false;
    if (view.at === 'shift') return col === 'signs';
    if (view.at === 'mlp') return col === 'mlp' || (col === 'out' && mine);
    if (view.at === 'sum') return mine && (col === 'before' || col === 'out');
    if (view.at === 'average') return mine && col === 'average';
    if (view.at === 'class') return col === 'class' || col === 'average';
    if (view.at === 'cost') return col === 'cost';
    if (view.at === 'what') return col === 'class' || col === 'what';
    return false;
  };
  const stageLit = (s: number) => view.at === 'merge' && (s === view.stage || s === view.stage + 1);

  const { classes } = photo.meta;
  const run = changed ? photo.meta.off[changed.mode][changed.block] : null;
  const probs = run ? run.probs : photo.meta.probs;
  /** Beside its part: on the right where it fits, else on the left. */
  const beside = (x: number, w: number, size: number) => (x + size + 14 + w <= W - 8 ? x + size + 14 : Math.max(8, x - 14 - w));
  const cardY = 60;
  const px = here.panel;
  const stages = m.sizes[0].blocks.map((n, s) => {
    const ks = m.blocks.flatMap((q, i) => (q.stage === s ? [i] : []));
    const [l, r] = [places[ks[0]], places[ks.at(-1)!]];
    return { s, n, ks, x: (l.x + r.x + r.w) / 2, w: r.x + r.w - l.x, open: ks.includes(open) };
  });
  const topAvg = maxAbs(net.averages);
  const whole = b.side === WIN;
  const grids = [
    { name: 'match', data: now.scaled, value: num(now.scaled[k], 1) },
    { name: 'position', data: now.bias, value: num(now.bias[k], 1), sign: '+' },
    ...(now.masked ? [{ name: 'mask', data: now.mask, value: now.mask[k] ? '−100' : '0', sign: '+' }] : []),
  ];
  const gridTop = maxAbs([...now.scaled, ...now.bias]);
  const G = 92;
  const gx = (i: number) => px + 16 + i * (G + 34) + (now.masked ? 0 : 40);

  return (
    <Stage width={W} height={H} label="Swin-T, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        {/* A shortcut keeps every channel in its row, so the rows run through a whole stage. */}
        <g className="sw-g" data-dim={!home || undefined}>
          {ALL.map((r) => (
            <g key={r}>
              <Wire d={curve(PHOTO.x + PHOTO.w, PHOTO.y + PHOTO.w / 2, EMBED_X, midY(r))} />
              <Wire d={`M${EMBED_X + S} ${midY(r)}H${places[0].x}`} />
              {places.slice(1).map((p, i) => (
                <Wire key={i} d={`M${places[i].outX + places[i].outW} ${midY(r)}H${i + 1 === open ? p.x : p.outX}`} />
              ))}
              <Wire d={curve(here.x, midY(r), px, PANEL.y + PANEL.h / 2)} />
              <Wire d={curve(here.mlp + 44, 336, here.outX, midY(r))} />
              <Wire d={`M${places[11].outX + places[11].outW} ${midY(r)}H${AVG.x}`} />
              {ALL.map((j) => (
                <Wire key={j} d={curve(AVG.x + AVG.w, midY(r), OUT_X, midY(j))} />
              ))}
            </g>
          ))}
          <path className="sw-skip" d={`M${here.x + 4} 336H${px}M${px + PANEL.w} 336H${here.mlp}`} />
        </g>
        <path className="sw-skip" data-faint={(!home && view.at !== 'sum') || undefined} d={`M${before.x + before.w / 2} ${TOP - 4}V60q0 -8 8 -8H${here.mlp - 15}q8 0 8 8V322M${here.mlp - 7} 60q0 -8 8 -8H${here.mlp + 50}q8 0 8 8V322`} />
        {[here.mlp - 7, here.mlp + 58].map((x) => (
          <g key={x} className="sw-plus" data-faint={(!home && view.at !== 'sum') || undefined}>
            <circle cx={x} cy={329} r={6.5} />
            <path d={`M${x - 3.5} 329h7M${x} 325.5v7`} />
          </g>
        ))}
      </Wires>
      <span ref={board} hidden />

      <At x={PHOTO.x} y={PHOTO.y} dim={!bright('photo')}>
        <Photo pixels={pixels} size={PHOTO.w} />
      </At>
      <Label x={PHOTO.x + PHOTO.w / 2} y={PHOTO.y - 38} w={100} name="photo" size="(224, 224, 3)" dim={!bright('photo')} />
      <Label x={EMBED_X + S / 2 - 6} y={BOTTOM + 6} w={92} name="patches" size="(56, 56, 96)" strong={view.at === 'embed'} dim={!bright('embed') && !(open === 0 && bright('before'))} />
      {net.maps.map((map, r) => (
        <Neuron key={r} x={EMBED_X} y={rowY(r)} size={S} data={map} rows={56} cols={56} limit={strong(map)} label={`Patch embedding, channel ${m.channels[0][r]}`} dim={!bright('embed', r) && !(open === 0 && bright('before', r))} active={view.at === 'embed' && row === r} onOpen={() => setView({ at: 'embed', row: r })} />
      ))}

      {stages.map(({ s, n, ks, x, w, open: wide }) => (
        <At key={s} x={x - Math.max(w, 70) / 2} y={6} w={Math.max(w, 70)} dim={!home && !(wide && ['attention', 'shift', 'mlp', 'sum'].includes(view.at)) && !stageLit(s)} className="nx-label sw-stage">
          <button type="button" data-nav="" tabIndex={-1} data-open={wide || undefined} aria-label={`Stage ${s + 1}, ${n} blocks. Open its first block`} onClick={() => openBlock(ks[0])}>
            <b>Stage {s + 1}</b>
            <small>
              ({56 >> s}, {56 >> s}, {m.sizes[0].channels[s]})
            </small>
          </button>
        </At>
      ))}
      {net.blocks.map((q, i) => {
        if (i === open) return null;
        const p = places[i];
        const source = i === open - 1;
        const lit = stageLit(q.stage) && (i === (view.at === 'merge' && q.stage === view.stage ? m.blocks.filter((z) => z.stage <= q.stage).length - 1 : m.blocks.findIndex((z) => z.stage === q.stage)));
        return (
          <div key={i}>
            <At x={p.x} y={68} dim={!bright('signs')}>
              <button type="button" className="sw-thin" data-nav="" tabIndex={-1} aria-label={`Block ${i + 1}: ${q.shift ? 'shifted windows' : 'windows'}. Open it`} title={q.shift ? 'Shifted windows' : 'Windows'} onClick={() => openBlock(i)}>
                <WindowSign side={q.side} shift={q.shift} size={THIN.map} />
              </button>
            </At>
            {ALL.map((r) => (
              <ThinRow key={r} block={i} row={r} x={p.x} map={q.out[r]} side={q.side} dim={!home && !(source && bright('before', r)) && !lit} onOpen={openBlock} />
            ))}
            <At x={p.x} y={BOTTOM + 6} w={p.w} className="sw-count" dim={!home && !bright('signs')}>
              {i + 1}
            </At>
          </div>
        );
      })}
      {merges.map((x, s) => (
        <At key={s} x={x} y={300} dim={!home && !(view.at === 'merge' && view.stage === s)}>
          <button type="button" className="sw-merge" data-nav="" tabIndex={-1} data-active={(view.at === 'merge' && view.stage === s) || undefined} aria-label={`Patch merging after stage ${s + 1}`} title="Patch merging" onClick={() => setView({ at: 'merge', stage: s, row: 0 })}>
            <svg width={28} height={52} viewBox="0 0 28 52" aria-hidden="true">
              {[0, 1, 2, 3].map((c) => (
                <rect key={c} x={4 + (c & 1) * 10.5} y={3 + (c >> 1) * 10.5} width={9} height={9} />
              ))}
              <path d="M14 26v8m-3.5-3.5l3.5 3.5l3.5-3.5" />
              <rect x={7} y={37} width={13} height={13} />
            </svg>
            <span>merge</span>
          </button>
        </At>
      ))}

      {/* The open block: one window at work. */}
      <At x={px} y={PANEL.y} w={PANEL.w} h={PANEL.h} className="sw-panel" dim={!bright('panel')} />
      <At x={px + 16} y={PANEL.y + 10} w={PANEL.w - 32} className="sw-panel-head" dim={!bright('panel')}>
        <span>
          <b>Block {open + 1}</b>: {whole ? 'one window holds all patches' : b.shift ? 'windows moved by 3 patches' : 'windows in their usual place'}
        </span>
        {!whole && (
          <button type="button" className="sw-link" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'shift', tab: 'shift' })}>
            Play the shift
          </button>
        )}
      </At>
      <At x={px + 16} y={PANEL.y + 44} dim={!bright('panel')} className="sw-big">
        <Picker nav side={b.side} size={300} at={place} onPick={(c) => setCell(c, b.side)} onOver={over} onEnter={() => setView({ at: 'attention', tab: 'one' })} label={`Photo with the windows of block ${open + 1}. The patch in row ${place.row + 1}, column ${place.col + 1} takes most, ${pct(now.share[most])}, from row ${patchOf(b.side, b.shift, place.win, most).row + 1}, column ${patchOf(b.side, b.shift, place.win, most).col + 1}. Enter opens the sum`}>
          <WindowPhoto pixels={pixels} size={300} side={b.side} shift={b.shift} area={b.area} win={place.win} q={place.cell} k={k} share={now.share} mask={now.masked ? now.mask : undefined} />
        </Picker>
      </At>
      <At x={px + 16} y={PANEL.y + 349} w={326} className="sw-under" dim={!bright('panel')}>
        {b.side} × {b.side} patches, {(b.side / WIN) ** 2} {whole ? 'window' : 'windows'}{b.area.n * WIN < b.side && ', the bright 4 are recorded'}
      </At>

      <At x={px + 334} y={PANEL.y + 44} w={190} className="sw-heads" dim={!bright('panel')}>
        <span>
          Head{b.heads > 3 && <small> (3 of {b.heads} recorded)</small>}
        </span>
        <div role="group" aria-label="Head">
          {b.kept.map((h, i) => (
            <button key={h} type="button" data-nav="" tabIndex={-1} aria-pressed={i === head} aria-label={`Head ${h + 1}, ${KIND[i]}`} title={['Looks nearest', 'Looks furthest', 'Most uneven shares'][i]} onClick={() => setHead(i)}>
              <b>{h + 1}</b>
              <small>{KIND[i]}</small>
            </button>
          ))}
        </div>
      </At>
      <At x={px + 334} y={PANEL.y + 130} w={190} className="sw-two" dim={!bright('panel')}>
        <div data-kind="q">
          <Patch pixels={pixels} side={b.side} row={place.row} col={place.col} size={46} kind="q" />
          <span>
            <b>Query</b>
            <span className="sw-vec">
              <Pixels data={now.query as Float32Array} rows={4} cols={8} />
            </span>
          </span>
        </div>
        <div data-kind="k">
          <Patch pixels={pixels} side={b.side} row={kAt.row} col={kAt.col} size={46} kind="k" />
          <span>
            <b>Key</b>
            <span className="sw-vec">
              <Pixels data={now.key(k) as Float32Array} rows={4} cols={8} />
            </span>
          </span>
        </div>
        <p>
          {now.mask[k] ? (
            <>
              <b>Blocked.</b> This patch lies in another part of the photo.
            </>
          ) : (
            <>
              The yellow patch takes <b>{pct(now.share[k])}</b> from {k === place.cell ? 'itself' : 'this one'}
              {k === most && ', the most of all 49'}.
            </>
          )}
        </p>
      </At>

      {/* The sum for all 49 patches of the window. */}
      {grids.map((g, i) => (
        <At key={g.name} x={gx(i)} y={PANEL.y + 388} dim={!bright('panel')} className="sw-grid" w={G}>
          {g.sign && <i>{g.sign}</i>}
          <b>{g.name}</b>
          <Seven data={g.data} size={G} limit={g.name === 'mask' ? 100 : gridTop} q={place.cell} k={k} onOver={setHover} onPick={() => setView({ at: 'attention', tab: g.name === 'position' ? 'position' : 'one' })} label={`${g.name} for the 49 patches of the window`} />
          <span className="xp-num">{g.value}</span>
        </At>
      ))}
      <At x={gx(grids.length)} y={PANEL.y + 388} dim={!bright('panel')} className="sw-grid" w={G}>
        <i>→</i>
        <b>share</b>
        <Seven data={now.share} size={G} scale="share" limit={now.share[most]} q={place.cell} k={k} onOver={setHover} onPick={() => setView({ at: 'attention', tab: 'one' })} label="Shares of the 49 patches of the window" />
        <span className="xp-num">{pct(now.share[k])}</span>
      </At>
      <At x={px + PANEL.w / 2 - 80} y={PANEL.y + PANEL.h - 38} w={160} dim={!bright('panel')} className="nx-label">
        <button type="button" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'attention', tab: 'one' })}>
          <b>Attention, step by step</b>
        </button>
      </At>

      <At x={here.mlp} y={280} dim={!bright('mlp')}>
        <button type="button" className="sw-mlp" data-nav="" tabIndex={-1} data-active={view.at === 'mlp' || undefined} aria-label={`MLP of block ${open + 1}`} onClick={() => setView({ at: 'mlp', row: 0 })}>
          <svg width={44} height={112} viewBox="0 0 44 112" aria-hidden="true">
            <path d="M8 42L20 4V108L8 70ZM36 42L24 4V108L36 70Z" />
            <rect x={3} y={42} width={5} height={28} />
            <rect x={19.5} y={4} width={5} height={104} />
            <rect x={36} y={42} width={5} height={28} />
          </svg>
          <span>MLP</span>
        </button>
      </At>
      {b.out.map((map, r) => (
        <Neuron key={r} x={here.outX} y={rowY(r)} size={S} data={map} rows={b.side} cols={b.side} limit={strong(map)} label={`Block ${open + 1}, result, channel ${channels[r]}`} dim={!bright('out', r) && !stageLit(b.stage)} active={(view.at === 'sum' || view.at === 'mlp') && row === r} onOpen={() => setView({ at: 'sum', row: r, tab: 'add' })} />
      ))}
      <Label x={here.outX + S / 2 - 4} y={BOTTOM + 6} w={74} name={`${open + 1}: result`} size={`${b.channels} maps`} strong={view.at === 'sum'} dim={!bright('out')} />

      <Label x={AVG.x + AVG.w / 2 + 8} y={BOTTOM + 6} w={64} name="average" size="(768)" strong={view.at === 'average'} dim={!bright('average')} />
      {ALL.map((r) => (
        <Neuron key={r} x={AVG.x} y={midY(r) - 8} size={AVG.w} height={16} data={net.averages.slice(r, r + 1)} rows={1} cols={1} limit={topAvg} label={`Average of channel ${m.channels[3][r]}: ${num(net.averages[r], 3)}`} dim={!bright('average', r)} active={view.at === 'average' && row === r} onOpen={() => setView({ at: 'average', row: r })} />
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

      {/* What windows save, stage by stage, and the experiment. */}
      <At x={16} y={654} w={150} className="nx-note" dim={!bright('cost')}>
        Every patch with every patch would be the <b>whole square</b>. Windows need only the <b>dark part</b>.
      </At>
      {stages.map(({ s }) => (
        <At key={s} x={184 + s * 178} y={650} dim={!bright('cost')}>
          <button type="button" className="sw-cost-button" data-nav="" tabIndex={-1} data-on={(view.at === 'cost' && view.stage === s) || undefined} onClick={() => setView({ at: 'cost', stage: s })}>
            <PairSquare side={56 >> s} size={76} />
            <span>
              <b>Stage {s + 1}</b>
              {s < 3 ? (
                <>
                  {pairs(56 >> s).all / pairs(56 >> s).windows} times
                  <br />
                  fewer pairs
                </>
              ) : (
                <>
                  one window,
                  <br />
                  all pairs
                </>
              )}
            </span>
          </button>
        </At>
      ))}
      <At x={912} y={656} w={420} className="sw-what" dim={!bright('what')}>
        <span>What if we take a part away?</span>
        <div>
          {MODES.map((mode) => (
            <button key={mode} type="button" data-nav="" tabIndex={-1} aria-pressed={changed?.mode === mode} onClick={() => (setChanged({ mode, block: changed?.block ?? EVERY }), setView({ at: 'what' }))}>
              {MODE_NAMES[mode]}
            </button>
          ))}
        </div>
      </At>

      {view.at === 'embed' && <EmbedCard x={EMBED_X + S + 18} y={cardY} net={net} row={row} channel={m.channels[0][row]} onClose={back} />}
      {view.at === 'attention' && (
        <AttentionCard x={px + PANEL.w + 14 + ATTENTION_CARD <= W - 8 ? px + PANEL.w + 14 : Math.max(8, Math.min(W - ATTENTION_CARD - 8, px + PANEL.w / 2 - ATTENTION_CARD / 2))} y={cardY} {...{ model, photo, head, place, now, k }} block={b} tab={view.tab} onTab={(tab) => setView({ at: 'attention', tab })} onK={(c) => (setHover(null), setPicked({ now, k: c }))} onQ={setQ} onClose={back} />
      )}
      {view.at === 'shift' && <ShiftCard x={px - 90} y={cardY} tab={view.tab} onTab={(tab) => setView({ at: 'shift', tab })} model={model} photo={photo} side={whole ? 14 : b.side} at={at} onAt={setAt} onClose={back} />}
      {view.at === 'mlp' && <MlpCard x={beside(here.mlp, 700, 114)} y={cardY} block={b} row={row} onRow={(r) => setView({ at: 'mlp', row: r })} channels={channels} onClose={back} />}
      {view.at === 'sum' && <SumCard x={Math.min(here.outX - 720 - 14, W - 728)} y={cardY} block={b} row={row} channel={channels[row]} tab={view.tab} onTab={(tab) => setView({ at: 'sum', row, tab })} onClose={back} />}
      {view.at === 'merge' && <MergeCard x={merges[view.stage] + 50 + 700 + 60 <= W ? merges[view.stage] + 74 : merges[view.stage] - 700 - 74} y={cardY} net={net} photo={photo} stage={view.stage} row={row} onRow={(r) => setView({ at: 'merge', stage: view.stage, row: r })} meta={m} onClose={back} />}
      {view.at === 'average' && <AverageCard x={AVG.x - 430 - 18} y={cardY} net={net} row={row} channel={m.channels[3][row]} onClose={back} />}
      {view.at === 'class' && <ClassCard x={AVG.x - 520 - 18} y={cardY} model={model} photo={photo} net={net} index={view.index} changed={!!changed} onClose={back} />}
      {view.at === 'cost' && <CostCard x={420} y={cardY + 40} stage={view.stage} onStage={(stage) => setView({ at: 'cost', stage })} size={m.sizes[0]} onClose={back} />}
      {view.at === 'what' && changed && <WhatIfCard x={OUT_X - 700 - 40} y={cardY} model={model} photo={photo} id={id} block={open} changed={changed} onChange={setChanged} onClose={back} />}
    </Stage>
  );
}

/* ---------------------------------------------------------------- article */

const NICE: Record<string, string> = { swin_t: 'Swin-T', swin_s: 'Swin-S', swin_b: 'Swin-B', swin_v2_t: 'Swin V2-T', swin_v2_s: 'Swin V2-S', swin_v2_b: 'Swin V2-B' };
function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { sizes, kept } = model.meta;
  const first = pairs(56);
  return (
    <>
      <h2>What is a Swin Transformer?</h2>
      <div className="sw-intro">
        {photo && (
          <div className="sw-photo-big">
            <Photo pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          A <a href="/vit/">Vision Transformer</a> cuts a picture into patches and lets every patch look at every other patch. That gets very
          expensive when patches are small. Swin keeps the idea of attention but makes it local: a patch looks only at the 49 patches in its own
          window. The name stands for “shifted windows”. Ze Liu and colleagues at Microsoft presented it in 2021.
        </p>
        <p>
          In the first stage there are 3,136 patches. All pairs would be {first.all.toLocaleString('en')} for each head. In windows there are{' '}
          {first.windows.toLocaleString('en')}. That is why Swin can afford patches of only 4 × 4 pixels, while a common Vision Transformer uses 16 × 16.
        </p>
      </div>
      <h2>Why the windows move</h2>
      <p>
        Fixed windows have hard borders. Two patches can be direct neighbours and still never hear each other. So blocks come in pairs. The first one
        uses windows in their usual place, the second one moves them by 3 patches. What was a border is now inside a window.
      </p>
      <p>
        Moving the windows would leave small pieces at the edges. The trick is to roll the photo instead, so that the number of windows stays the same.
        Some windows then hold parts that do not touch in the photo, and a mask keeps those parts apart. In the last stage the map has 7 × 7 patches. One
        window covers it all, so nothing moves there, although block 12 was built as a shifted block.
      </p>
      <h2>From small to large, like a convolutional network</h2>
      <p>
        Patch merging joins 2 × 2 patches after each of the first three stages. The maps shrink from 56 to 7 patches on a side, and each patch gets more numbers.{' '}
        <a href="/resnet/">ResNet</a> has the same pyramid, with the same map sizes. This makes Swin useful for finding objects and labelling pixels too, where small
        details matter.
      </p>
      <h2>What the experiment shows</h2>
      <p>
        We set all learned position numbers to 0. The answer stays the same for {kept.bias[1]} of 5 photos. Then we stopped the windows from moving, and the
        answer stays the same for {kept.shift[1]} of 5, often with a higher share. So on these photos, the trained network does not need the shift to
        get to its answer. It also does not show that the shift is useless. Five photos are very few, and this network was trained with moving windows. The
        authors trained both kinds from the start: 81.3% right with the shift, 80.2% without it.
      </p>
      <h2>The family</h2>
      <div className="sw-scroll">
        <table className="sw-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Blocks</th>
              <th scope="col">First and last stage</th>
              <th scope="col">Heads</th>
              <th scope="col">Window</th>
              <th scope="col">Picture</th>
              <th scope="col">Weights</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s.name}>
                <th scope="row">{NICE[s.name]}</th>
                <td>{s.blocks.join(', ')}</td>
                <td>
                  {s.channels[0]} to {s.channels[3].toLocaleString('en')}
                </td>
                <td>{s.heads.join(', ')}</td>
                <td>
                  {s.window} × {s.window}
                </td>
                <td>{s.picture}</td>
                <td>{(s.params / 1e6).toFixed(1)} million</td>
                <td>{s.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        The structure is read from torchvision's own models. “Right first time” is the share of ImageNet validation photos where the best guess was
        correct, as published with the weights. You can see the same idea with a wide grid added in <a href="/maxvit/">MaxViT</a>.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a patch on the big photo to let it look, and point at the others to see how much it takes from them. Choose a head
        beside the photo and open another block by clicking it. Click any map, the MLP or a merge step to see its sum. Escape or a click on empty space brings
        you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />. Each map on the board has
        its own colour strength, because some channels hold much larger numbers than others.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's Swin-T with its ImageNet weights. Your browser calculates the patch embedding, all attention shares and results from the
        saved queries, keys and values, and the sums in the cards. Everything else, and every run of the experiment, was saved from PyTorch. So you can
        explore these five photos, but not add your own.
      </p>
      <p>
        Some of it is a selection. Ten channels per stage are drawn, out of 96 to 768. In each block three heads are kept: the one that looks nearest, the
        one that looks furthest, and of the others the one with the most uneven shares, on average over the five photos. In the first two stages, 4 neighbouring windows are kept,
        out of 64 and 16, where the photo has the most detail. The model is not always right: it takes the rocket for a drilling platform and the flower for a vase.
      </p>
    </>
  );
}
