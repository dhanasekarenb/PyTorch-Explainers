import { memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Pixels, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, colorOf, css, maxAbs, num, pct, reducedMotion, usePack, useTheme } from '../../ui';
import { AverageCard, ClassCard, ConvCard, DIAL_CARD, DepthCard, Dial, DialCard, OneCard, Outline, ScaleCard, SumCard, heldText, type Tab } from './Cards';
import { EVERY, ROWS, buildNet, heldDial, type Held, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG, BOTTOM, CONV_X, H, INPUT_X, LAST_X, OUT_X, S, THIN, TOP, W, layout, midY, rowY } from './layout';
import './efficientnet.css';

/** Everything except the ends and the sizes is about the block that is open. */
type View =
  | { at: 'home' }
  | { at: 'conv' | 'widen' | 'depth' | 'narrow' | 'sum' | 'last' | 'average'; row: number }
  | { at: 'dial'; row: number; tab: Tab }
  | { at: 'class'; index: number }
  | { at: 'scale'; n: number };

const TOUR: Array<TourStep & { view: View; open: number; held?: Held }> = [
  { view: { at: 'home' }, open: 6, title: 'This is all of EfficientNet-B0', text: 'A photo goes in on the left and the answer comes out on the right. In between are 16 blocks in 7 stages. One block is open and shows its inside, the others are thin. Blue is positive, red is negative.' },
  { view: { at: 'conv', row: 0 }, open: 6, title: 'First, small filters', text: 'A 3×3 filter slides over the red, green and blue parts of the photo. It multiplies, adds up, and makes one new map. There are 32 filters.' },
  { view: { at: 'widen', row: 1 }, open: 6, title: 'A block first makes more maps', text: 'Block 7 gets 80 maps and mixes them into 480 new ones. Each new value is a weighted sum of all 80 maps at one spot. The SiLU curve then lets positive values through and nearly stops negative ones.' },
  { view: { at: 'depth', row: 1 }, open: 6, title: 'One filter for each map', text: 'Now each of the 480 maps gets its own small filter, which looks at neighbouring spots. Maps are not mixed here, and that saves a great many weights.' },
  { view: { at: 'dial', row: 1, tab: 'how' }, open: 6, title: 'The first big idea: dials', text: 'Each map is averaged to one number. Two small layers read all the averages and set a dial from 0 to 1 for every channel. The whole map is then multiplied by its dial.' },
  { view: { at: 'dial', row: 5, tab: 'photos' }, open: 9, title: 'The dials react to the photo', text: 'These are the same ten channels of block 10 for all five photos. Channel 375 is wide open for the cat and almost shut for the coffee. Change the photo at the top and watch the purple bars.' },
  { view: { at: 'sum', row: 1 }, open: 6, title: 'Make it narrow, then add', text: 'The 480 maps are mixed back into 80. Then the input of the block is added on top, along the shortcut. So the block only has to learn a change.' },
  { view: { at: 'dial', row: 1, tab: 'hold' }, held: { block: 7, mode: 'one' }, open: 7, title: 'What if a dial cannot move?', left: true, text: 'Here all dials of block 8 are 1. For the cat, that breaks the answer. Try the other ways to hold them: when each channel keeps its usual dial, one block rarely changes the answer. PyTorch really ran every case.' },
  { view: { at: 'scale', n: 4 }, open: 6, title: 'The second big idea: grow evenly', text: 'To make a stronger network, EfficientNet grows three things together: more blocks, more maps, and a larger picture. B0 to B7 are the same design in eight sizes.' },
  { view: { at: 'class', index: 0 }, open: 15, left: true, title: 'From maps to an answer', text: 'The last 1,280 maps are averaged. Each class weighs the averages in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('efficientnet/model');
  return model.pack ? <EfficientNet model={model.pack} /> : <>{model.gate}</>;
}

function PhotoCanvas({ pixels, size }: { pixels: Float32Array; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(224, 224);
    for (let i = 0; i < 224 * 224; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels]);
  return <canvas ref={ref} width={224} height={224} style={{ width: size }} aria-hidden="true" />;
}
function Thumb({ id, size = 40 }: { id: string; size?: number }) {
  const { pack } = usePack<PhotoMeta>(`efficientnet/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={size} /> : <canvas width={size} height={size} aria-hidden="true" />;
}

function EfficientNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`efficientnet/${id}`);
  // The old photo stays on the board until the new one is here.
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const photo = last.current?.pack ?? null;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(6);
  const [held, setHeld] = useState<Held>(null);
  return (
    <NetPage
      title="EfficientNet Explainer"
      tagline="See how a network turns its own channels up and down"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(t.open);
        setHeld(t?.held ?? null);
      }}
      controls={
        <>
          <div className="ef-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="ef-status" role="status">
            {held ? (
              <>
                <span>
                  Dials held <strong>{heldText(held)}</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setHeld(null)}>
                  Let go
                </button>
              </>
            ) : (
              <span className="xp-muted">Click a thin block to open it. Click a picture or a dial to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === last.current?.id)?.credit ?? ''} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, held, setHeld }} id={last.current!.id} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
/** Every part on the left feeds every part on the right. `row` lights the lines into one of them. */
const Fan = memo(function Fan({ x1, x2, from, row, off, color }: { x1: number; x2: number; from: number[]; row: number | null; off: boolean; color?: string }) {
  return (
    <>
      {from.flatMap((a, i) => ALL.map((j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, midY(j))} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} color={row === j ? color : undefined} />))}
    </>
  );
});

/** A large map drawn very small: neighbouring cells are averaged, because skipping cells would look like noise. */
function shrink(map: Float32Array, side: number, to: number) {
  const k = side / to;
  if (k <= 1) return map;
  const out = new Float32Array(to * to);
  for (let i = 0; i < map.length; i++) out[Math.floor(Math.floor(i / side) / k) * to + Math.floor((i % side) / k)] += map[i] / (k * k);
  return out;
}

/** One row of a thin block: a bar for a dial inside the block, and one of the maps it makes. */
const ThinRow = memo(function ThinRow({ block, row, x, map, side, limit, dial, dimBar, dimMap, onOpen }: { block: number; row: number; x: number; map: Float32Array; side: number; limit: number; dial: number; dimBar: boolean; dimMap: boolean; onOpen: (block: number, row: number) => void }) {
  const n = Math.min(side, 28);
  const small = useMemo(() => shrink(map, side, n), [map, side, n]);
  return (
    <At x={x} y={rowY(row) + (S - THIN.map) / 2}>
      <button type="button" data-nav="" tabIndex={-1} className="ef-thin" style={{ width: THIN.w, height: THIN.map }} title={`Block ${block + 1}`} aria-label={`Open block ${block + 1}, row ${row + 1}. Dial ${num(dial)}`} onClick={() => onOpen(block, row)}>
        <span className="ef-bar-dial" data-faint={dimBar || undefined} style={{ width: THIN.bar }}>
          <i style={{ transform: `scaleY(${dial})` }} />
        </span>
        <span className="ef-thin-map" data-faint={dimMap || undefined} style={{ left: THIN.bar + 2, width: THIN.map }}>
          <Pixels data={small} rows={n} cols={n} limit={limit} />
        </span>
      </button>
    </At>
  );
});

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const step = Math.max(1, Math.floor(maps.reduce((t, m) => t + m.length, 0) / 12000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.985)] || 1;
}

function Scale({ x, w, limit }: { x: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={BOTTOM + 48} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="ef-scale">
        <span>{num(-limit, 1)}</span>
        <span>{num(limit, 1)}</span>
      </div>
    </At>
  );
}

const inputY = (c: number) => midY(1.7 + c * 2.8) - 20;
interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  id: string;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  held: Held;
  setHeld: (h: Held) => void;
}
function Board({ model, photo, net, id, view, setView, open, setOpen, held, setHeld }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const places = useMemo(() => layout(m.blocks, open), [m, open]);
  const b = net.blocks[open];
  const here = places[open];
  const at = here.parts!;
  const before = open === 0 ? { x: CONV_X, w: S } : { x: places[open - 1].outX, w: places[open - 1].outW };
  const make: 'change' | 'out' = b.shortcut ? 'change' : 'out';
  const plusX = b.shortcut ? (at.change! + S + at.out!) / 2 : 0;

  // Opening a block with the keyboard keeps the focus in it.
  const focusOn = useRef<string | null>(null);
  useEffect(() => {
    if (focusOn.current) document.querySelector<HTMLElement>(`[data-row="${focusOn.current}"] button`)?.focus({ preventScroll: true });
    focusOn.current = null;
  }, [open]);
  const openBlock = useCallback(
    (k: number, row?: number) => {
      if (row !== undefined) focusOn.current = String(row);
      // Dials held in one block are switched from that block's card.
      if (held && held.block !== EVERY && held.block !== k) setHeld(null);
      setOpen(k);
      setView({ at: 'home' });
    },
    [setOpen, setView, held, setHeld],
  );

  const limits = useMemo(
    () => ({ conv: strong(net.conv), outs: m.sizes[0].blocks.map((_, s) => strong(net.blocks.filter((q) => q.stage === s).flatMap((q) => q.result))), last: strong(net.last.maps), average: maxAbs(net.last.averages) }),
    [net, m],
  );
  const inside = useMemo(() => ({ read: strong(b.read), dw: strong(b.dw) }), [b]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);

  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const row = 'row' in view ? view.row : -1;
  /** Which parts stay bright while a card is open: what goes in, and what comes out. */
  const bright = (col: 'input' | 'conv' | 'before' | 'widen' | 'depth' | 'dial' | 'turned' | 'change' | 'out' | 'last' | 'average' | 'class', r = 0): boolean => {
    if (home) return true;
    const mine = r === row;
    if (view.at === 'conv') return col === 'input' || (col === 'conv' && mine);
    if (view.at === 'widen') return col === 'before' || (col === 'widen' && mine);
    if (view.at === 'depth') return mine && (col === 'depth' || col === (b.widen ? 'widen' : 'before'));
    if (view.at === 'dial') return view.tab === 'hold' ? col === 'dial' || col === 'class' : view.tab === 'photos' ? col === 'dial' : col === 'depth' || (mine && (col === 'dial' || col === 'turned'));
    if (view.at === 'narrow') return col === 'turned' || (mine && col === make);
    if (view.at === 'sum') return mine && (col === 'before' || col === 'change' || col === 'out');
    if (view.at === 'last') return (col === 'last' && mine) || (col === 'out' && open === 15);
    if (view.at === 'average') return mine && (col === 'last' || col === 'average');
    if (view.at === 'class') return col === 'class' || col === 'average';
    return false;
  };
  const lit = (col: string, viewAt: View['at']) => (view.at === viewAt && 'row' in view ? view.row : overRow(col));
  const straight = (col: string, viewAt: View['at'], r: number) => (lit(col, viewAt) === r ? 'on' : home ? 'idle' : 'off');

  // On a screen that shows only part of the board, bring the open block into view. Cards do this for themselves.
  const board = useRef<HTMLDivElement>(null);
  const shown = useRef(open);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    const same = shown.current === open;
    shown.current = open;
    if (same || !home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: ((here.x - 60) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const { classes } = photo.meta;
  const run = held ? photo.meta.off[held.mode][held.block] : null;
  const probs = run ? run.probs : photo.meta.probs;
  /** Beside its part: on the right where it fits, else on the left of what feeds it. */
  const beside = (x: number, w: number, source: number, clearAnswers = false) => {
    const limit = (clearAnswers ? OUT_X - 10 : W - 8) - w;
    if (x + S + 4 <= limit) return Math.min(x + S + 18, limit);
    return source - w >= 8 ? Math.max(4, source - 18 - w) : Math.max(8, x - 18 - w);
  };
  const cardY = TOP - 34;
  const setAt = (kind: 'conv' | 'widen' | 'depth' | 'narrow' | 'sum' | 'last' | 'average') => (r: number) => () => setView({ at: kind, row: r });
  const { inner, outs } = m;
  const stageOuts = outs[b.stage];
  const stages = m.sizes[0].blocks.map((n, s) => {
    const ks = m.blocks.flatMap((q, i) => (q.stage === s ? [i] : []));
    const [l, r] = [places[ks[0]], places[ks.at(-1)!]];
    return { s, n, ks, x: (l.x + r.x + r.w) / 2, w: r.x + r.w - l.x, open: ks.includes(open) };
  });

  const column = (key: string, x: number, maps: Float32Array[], side: number, limit: number, name: (r: number) => string, col: Parameters<typeof bright>[0], onOpen: (r: number) => () => void, active: View['at'], firstOne = false) =>
    maps.map((map, r) => (
      <div key={`${key}${r}`} data-row={firstOne ? r : undefined}>
        <Neuron x={x} y={rowY(r)} size={S} data={map} rows={side} cols={side} limit={limit} label={name(r)} dim={!bright(col, r)} active={view.at === active && row === r} onOver={hover(`${key}:${r}`)} onOpen={onOpen(r)} />
      </div>
    ));

  return (
    <Stage width={W} height={H} label="EfficientNet-B0, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <Fan x1={INPUT_X + 40} x2={CONV_X} from={[0, 1, 2].map((c) => inputY(c) + 20)} row={lit('conv', 'conv')} off={!home} />
        {b.widen && <Fan x1={before.x + before.w} x2={at.widen!} from={ALL.map(midY)} row={lit('widen', 'widen')} off={!home} />}
        {ALL.map((r) => (
          <g key={r}>
            <Wire d={`M${b.widen ? at.widen! + S : before.x + before.w} ${midY(r)}H${at.depth}`} state={straight('depth', 'depth', r)} />
            <Wire d={`M${at.dial! + S} ${midY(r)}H${at.turned}`} state={straight('turned', 'dial', r)} color={lit('turned', 'dial') === r ? 'var(--share)' : undefined} />
          </g>
        ))}
        <Fan x1={at.depth! + S} x2={at.dial!} from={ALL.map(midY)} row={view.at === 'dial' && view.tab !== 'how' ? null : lit('dial', 'dial')} off={!home} color="var(--share)" />
        <Fan x1={at.turned! + S} x2={at[make]!} from={ALL.map(midY)} row={lit(make, 'narrow')} off={!home} />
        {b.shortcut && (
          <>
            {ALL.map((r) => (
              <Wire key={r} d={`M${at.change! + S} ${midY(r)}H${at.out}`} state={straight('out', 'sum', r)} />
            ))}
            <path className="ef-skip" data-faint={(!home && view.at !== 'sum') || undefined} d={`M${before.x + before.w / 2} ${TOP - 3}V${TOP - 14}Q${before.x + before.w / 2} ${TOP - 24} ${before.x + before.w / 2 + 10} ${TOP - 24}H${plusX}V${midY(9)}`} />
          </>
        )}
        {places.map((p, i) => {
          if (i === open || !m.blocks[i].shortcut) return null;
          const q = places[i - 1];
          const [a, z] = [q.outX + q.outW / 2, p.outX + p.outW / 2];
          return <path key={i} className="ef-skip" data-faint={!home || undefined} d={`M${a + 3} ${TOP + 1}C${a + 3} ${TOP - 18} ${z - 3} ${TOP - 18} ${z - 3} ${TOP + 1}`} />;
        })}
        {ALL.map((r) => (
          <Wire key={r} d={`M${LAST_X + S} ${midY(r)}H${AVG.x}`} state={straight('average', 'average', r)} />
        ))}
        <Fan x1={AVG.x + AVG.w} x2={OUT_X} from={ALL.map(midY)} row={view.at === 'class' ? view.index : overRow('class')} off={!home} />
      </Wires>
      <span ref={board} hidden />

      <Label x={INPUT_X + 20} y={inputY(0) - 42} w={90} name="photo" size="(224, 224, 3)" dim={!bright('input')} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={40} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!bright('input')} />
          <Label x={INPUT_X + 20} y={inputY(c) + 43} w={60} name={name} dim={!bright('input')} />
        </div>
      ))}
      <Label x={CONV_X + S / 2 - 6} y={BOTTOM + 4} w={84} name="first conv" size="(112, 112, 32)" strong={view.at === 'conv'} dim={!ALL.some((r) => bright('conv', r)) && !(open === 0 && ALL.some((r) => bright('before', r)))} />
      {net.conv.map((map, r) => (
        <Neuron key={r} x={CONV_X} y={rowY(r)} size={S} data={map} rows={112} cols={112} limit={limits.conv} label={`First convolution, filter ${inner[0][r]}`} dim={!bright('conv', r) && !(open === 0 && bright('before', r))} active={view.at === 'conv' && row === r} onOver={hover(`conv:${r}`)} onOpen={setAt('conv')(r)} />
      ))}

      {stages.map(({ s, n, ks, x, w, open: wide }) => (
        <At key={s} x={x - Math.max(w, 58) / 2} y={6} w={Math.max(w, 58)} dim={!home && !wide} className="nx-label ef-stage">
          <button type="button" data-nav="" tabIndex={-1} data-open={wide || undefined} aria-label={`Stage ${s + 1}, ${n} ${n === 1 ? 'block' : 'blocks'}. Open its first block`} onClick={() => openBlock(ks[0])}>
            <b>Stage {s + 1}</b>
            <small>{m.sizes[0].channels[s]} maps</small>
          </button>
        </At>
      ))}

      {net.blocks.map((q, i) => {
        if (i === open) return null;
        const p = places[i];
        const source = i === open - 1;
        return (
          <div key={i}>
            {ALL.map((r) => (
              <ThinRow key={r} block={i} row={r} x={p.x} map={q.result[r]} side={q.side} limit={limits.outs[q.stage]} dial={heldDial(m, q, i, r, held)} dimBar={!home && !(view.at === 'dial' && view.tab === 'hold')} dimMap={!home && !(source && bright('before', r))} onOpen={openBlock} />
            ))}
            <At x={p.x} y={BOTTOM + 4} w={p.w} className="ef-count" dim={!home}>
              {i + 1}
            </At>
          </div>
        );
      })}

      {/* The open block. */}
      <At x={here.x - 24} y={50} w={here.w + 60} className="ef-title" dim={!home && ['conv', 'scale', 'class', 'average'].includes(view.at)}>
        <b>Block {open + 1}</b>: {b.in} → {b.wide.toLocaleString('en')} → {b.out} maps, {b.side} × {b.side}
      </At>
      {b.widen && column('widen', at.widen!, b.read, b.from, inside.read, (r) => `Block ${open + 1}, widened channel ${inner[open][r]}`, 'widen', setAt('widen'), 'widen', true)}
      {column('depth', at.depth!, b.dw, b.side, inside.dw, (r) => `Block ${open + 1}, filtered channel ${inner[open][r]}`, 'depth', setAt('depth'), 'depth', !b.widen)}
      {ALL.map((r) => (
        <At key={r} x={at.dial!} y={rowY(r)} dim={!bright('dial', r)}>
          <button type="button" data-nav="" tabIndex={-1} className="ef-dial-button" data-active={(view.at === 'dial' && row === r) || undefined} title={`Dial of channel ${inner[open][r]}`} aria-label={`Dial of channel ${inner[open][r]}: ${num(heldDial(m, b, open, r, held))}`} onClick={() => setView({ at: 'dial', row: r, tab: view.at === 'dial' ? view.tab : 'how' })} onPointerEnter={() => setOver(`dial:${r}`)} onPointerLeave={() => setOver(null)} onFocus={() => setOver(`dial:${r}`)} onBlur={() => setOver(null)}>
            <Dial value={heldDial(m, b, open, r, held)} />
          </button>
        </At>
      ))}
      {column('turned', at.turned!, b.turned, b.side, inside.dw, (r) => `Block ${open + 1}, channel ${inner[open][r]} times its dial`, 'turned', (r) => () => setView({ at: 'dial', row: r, tab: 'how' }), 'dial')}
      {b.shortcut && column('change', at.change!, b.change, b.side, limits.outs[b.stage], (r) => `Block ${open + 1}, narrowed map ${stageOuts[r]}`, 'change', setAt('narrow'), 'narrow')}
      {column('out', at.out!, b.result, b.side, limits.outs[b.stage], (r) => `Block ${open + 1}, result ${stageOuts[r]}`, 'out', b.shortcut ? setAt('sum') : setAt('narrow'), b.shortcut ? 'sum' : 'narrow')}
      {b.shortcut && (
        <At x={plusX - 10} y={TOP - 34} dim={!home && view.at !== 'sum'}>
          <span className="ef-plus">+</span>
        </At>
      )}
      {(
        [
          ['widen', '1×1 widen', `${b.wide.toLocaleString('en')} maps`, 'widen'],
          ['depth', `${b.kernel}×${b.kernel} filter`, 'one per map', 'depth'],
          ['dial', 'dials', '0 to 1', 'dial'],
          ['turned', 'turned', 'map × dial', 'turned'],
          ['change', '1×1 narrow', `${b.out} maps`, 'change'],
          ['out', b.shortcut ? 'add input' : '1×1 narrow', `${b.out} maps`, 'out'],
        ] as const
      ).map(([part, name, size, col]) => (at[part] === undefined ? null : <Label key={part} x={at[part]! + S / 2} y={BOTTOM + 4} w={78} name={name} size={size} strong={!home && ALL.some((r) => bright(col, r))} dim={!home && !ALL.some((r) => bright(col, r))} />))}

      <Label x={LAST_X + S / 2} y={BOTTOM + 4} w={78} name="1×1" size="1,280 maps" strong={view.at === 'last'} dim={!ALL.some((r) => bright('last', r))} />
      {net.last.maps.map((map, r) => (
        <Neuron key={r} x={LAST_X} y={rowY(r)} size={S} data={map} rows={7} cols={7} limit={limits.last} label={`Last layer, map ${m.last[r]}`} dim={!bright('last', r)} active={view.at === 'last' && row === r} onOver={hover(`last:${r}`)} onOpen={() => (setOpen(15), setView({ at: 'last', row: r }))} />
      ))}
      <Label x={AVG.x + AVG.w / 2 + 6} y={BOTTOM + 4} w={60} name="average" size="(1280)" strong={view.at === 'average'} dim={!ALL.some((r) => bright('average', r))} />
      {ALL.map((r) => (
        <Neuron key={r} x={AVG.x} y={midY(r) - 8} size={AVG.w} height={16} data={net.last.averages.slice(r, r + 1)} rows={1} cols={1} limit={limits.average} label={`Average of map ${m.last[r]}: ${num(net.last.averages[r], 3)}`} dim={!bright('average', r)} active={view.at === 'average' && row === r} onOver={hover(`average:${r}`)} onOpen={setAt('average')(r)} />
      ))}

      <Label x={OUT_X + 54} y={TOP - 46} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!bright('class')} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 5} y={rowY(j) + 1} w={W - OUT_X - 9} dim={!bright('class')}>
          <button type="button" data-nav="" tabIndex={-1} className="ef-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`class:${j}`)} onPointerLeave={() => setOver(null)} aria-label={`${m.names[c]}, ${pct(probs[j])}`}>
            <span>
              {m.names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 104, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== classes[0] && (
        <At x={OUT_X + 5} y={BOTTOM + 14} w={W - OUT_X - 9} className="ef-now">
          Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}

      {home && (
        <>
          <Scale x={here.parts!.widen ?? here.parts!.depth!} w={S * 2 + 24} limit={inside.dw} />
          <Scale x={at[make]!} w={S + 60} limit={limits.outs[b.stage]} />
        </>
      )}

      {/* The same design in eight sizes, drawn to one scale. */}
      <At x={INPUT_X} y={656} w={150} className="nx-note" dim={!home && view.at !== 'scale'}>
        One design, eight sizes. Above you see <b>B0</b>. Square: picture. Bars: blocks.
      </At>
      <At x={196} y={650} dim={!home && view.at !== 'scale'} className="ef-sizes">
        {m.sizes.map((z, n) => (
          <button key={z.name} type="button" data-nav="" tabIndex={-1} data-on={(view.at === 'scale' && view.n === n) || undefined} aria-label={`EfficientNet-${z.name}, ${z.top1.toFixed(1)}% right first time`} onClick={() => setView({ at: 'scale', n })}>
            <Outline size={z} unit={{ photo: 0.076, bar: 2, gap: 3, high: 0.071 }} />
            <span>
              <b>{z.name}</b> {z.top1.toFixed(1)}%
            </span>
          </button>
        ))}
      </At>

      {view.at === 'conv' && <ConvCard x={beside(CONV_X, 690, 0)} y={cardY} net={net} row={row} channel={inner[0][row]} onClose={back} />}
      {view.at === 'widen' && b.widen && (
        <OneCard x={beside(at.widen!, 690, before.x)} y={cardY} title={`Block ${open + 1}: widen, channel ${inner[open][row]}`} sources={b.input} side={b.from} channels={outs[m.blocks[open - 1].stage]} total={b.in} line={b.widen} row={row} after={b.raw![row]} curved out={b.read[row]} onClose={back} foot={`A 1×1 convolution looks at one spot and mixes all ${b.in} maps. The block makes ${b.wide} new maps this way, each with its own weights, so that the next steps have more to work with.`} />
      )}
      {view.at === 'depth' && <DepthCard x={beside(at.depth!, 690, at.widen ?? before.x)} y={cardY} b={b} index={open} row={row} channel={inner[open][row]} onClose={back} />}
      {view.at === 'dial' && (
        <DialCard x={beside(view.tab === 'how' ? at.turned! : at.dial!, DIAL_CARD, view.tab === 'how' ? at.depth! : at.dial!, view.tab !== 'how')} y={cardY} {...{ model, photo, id, b, row, held }} index={open} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} onHold={setHeld} thumb={(p: string): ReactNode => <Thumb id={p} size={26} />} onClose={back} />
      )}
      {view.at === 'narrow' && (
        <OneCard
          x={beside(at[make]!, 690, at.turned!)}
          y={cardY}
          title={`Block ${open + 1}: narrow, map ${stageOuts[row]}`}
          sources={b.turned}
          side={b.side}
          channels={inner[open]}
          total={b.wide}
          line={b.narrow}
          row={row}
          after={b.change[row]}
          curved={false}
          out={b.change[row]}
          onClose={back}
          foot={`A second 1×1 convolution mixes the ${b.wide.toLocaleString('en')} maps back into ${b.out}. The ten drawn maps are only a small part of this sum. There is no curve here, so nothing is cut off. ${b.shortcut ? 'Next, the input of the block is added.' : `This block has no shortcut, because ${[b.in !== b.out && `it changes the number of maps from ${b.in} to ${b.out}`, b.stride === 2 && 'it makes the maps smaller'].filter(Boolean).join(' and ')}.`}`}
        />
      )}
      {view.at === 'sum' && b.shortcut && <SumCard x={beside(at.out!, 620, before.x)} y={cardY} b={b} index={open} row={row} channel={stageOuts[row]} onClose={back} />}
      {view.at === 'last' && (
        <OneCard x={LAST_X - 690 - (open === 15 ? 80 : 18)} y={cardY} title={`Last 1×1 layer, map ${m.last[row]}`} sources={net.blocks[15].result} side={7} channels={outs[6]} total={320} line={net.last.line} row={row} after={net.last.raw[row]} curved out={net.last.maps[row]} onClose={back} foot="The 320 maps of the last block are mixed into 1,280 maps. These carry the final evidence for the 1,000 classes." />
      )}
      {view.at === 'average' && <AverageCard x={LAST_X - 430 - 18} y={cardY} net={net} row={row} channel={m.last[row]} onClose={back} />}
      {view.at === 'class' && <ClassCard x={AVG.x - 500 - 18} y={cardY} model={model} photo={photo} index={view.index} held={!!held} onClose={back} />}
      {view.at === 'scale' && <ScaleCard x={330} y={74} sizes={m.sizes} n={view.n} onSize={(n) => setView({ at: 'scale', n })} onClose={back} />}
    </Stage>
  );
}

/* ---------------------------------------------------------------- article */

function Kept({ photo }: { photo: Pack<PhotoMeta> }) {
  const { off, classes } = photo.meta;
  const [one, same, usual] = [off.one, off.same, off.usual].map((o) => o.slice(0, EVERY).filter((r) => r.best[0] === classes[0]).length);
  return (
    <>
      For the chosen photo, the answer stays the same in {one} of {EVERY} blocks with all dials at 1, in {same} with every channel at the same average, and in{' '}
      {usual} when each channel keeps its usual dial.
    </>
  );
}

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { sizes, kept } = model.meta;
  return (
    <>
      <h2>What is EfficientNet?</h2>
      <div className="ef-intro">
        {photo && (
          <div className="ef-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          EfficientNet is a family of networks that name what is in a picture. Mingxing Tan and Quoc Le presented it in 2019. The goal was to
          get more right answers from fewer weights and less calculation. The smallest one, B0, has {(sizes[0].params / 1e6).toFixed(1)} million
          weights. <a href="/resnet/">ResNet-50</a> has 25.6 million.
        </p>
        <p>
          The authors did not design B0 by hand. An automatic search tried many networks built from the same kind of block and looked for a good
          balance between right answers and the amount of calculation. The search also chose where to use 3×3 and where to use 5×5 filters.
        </p>
      </div>
      <h2>Where the block comes from</h2>
      <p>
        The block comes from <a href="/mobilenet-v2/">MobileNet V2</a>. It makes the maps many, gives each map its own small filter, and then makes
        them few again. The shortcut joins the narrow ends. This is the opposite of ResNet-50, where the shortcut joins the wide ends. EfficientNet
        adds one step in the middle, the dials, and uses the smooth SiLU curve.
      </p>
      <h2>Channel attention</h2>
      <p>
        The dials are called squeeze and excitation. “Squeeze” is the average that turns each map into one number. “Excitation” is the two small
        layers that turn all these numbers into dials. A dial is one number for a whole map. So it can say that this kind of pattern matters for
        this photo, but not where in the photo it matters.
      </p>
      <h2>Do the dials need to react to the photo?</h2>
      <p>
        {photo && <Kept photo={photo} />} Over all five photos and 16 blocks, that is {kept.one[0]}, {kept.same[0]} and {kept.usual[0]} of 80 runs. So it
        matters a lot that channels are turned down, and that some are turned lower than others. In a single block, it matters much less that the dials
        move for each photo. The last block is the clearest exception: there, even the usual dials can cost the best answer much of its share.
      </p>
      <p>
        Holding all 16 blocks at once is much harder on the network. The answer then stays the same for {kept.one[1]}, {kept.same[1]} and {kept.usual[1]} of the
        five photos.
      </p>
      <p>
        Two warnings. The usual dial is an average over only these five photos, and the chosen photo is one of them. And the network was trained
        with moving dials. The runs show what this trained network relies on. They do not show how good a network trained without dials would be.
      </p>
      <h2>Growing three things together</h2>
      <p>
        You can make a network stronger with more layers, with more maps per layer, or with a larger picture. Each of these alone helps less and
        less. EfficientNet grows all three together, in a fixed balance. A larger picture has more small details, so it helps to have more layers that
        see a wider area, and more maps for the finer patterns.
      </p>
      <div className="ef-scroll">
        <table className="ef-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Blocks</th>
              <th scope="col">Layers with weights</th>
              <th scope="col">Last stage</th>
              <th scope="col">Picture</th>
              <th scope="col">Weights</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s.name}>
                <th scope="row">{s.name}</th>
                <td>{s.blocks.reduce((a, b) => a + b, 0)}</td>
                <td>{s.layers}</td>
                <td>{s.channels[6]} maps</td>
                <td>{s.picture}</td>
                <td>{(s.params / 1e6).toFixed(1)} million</td>
                <td>{s.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        The structure is read from torchvision's own models. “Layers with weights” counts convolutions and the final layer, with the small layers
        behind the dials included. “Right first time” is the share of ImageNet validation photos where the best guess was correct, as published with
        torchvision's first set of weights for each size.
      </p>
      <p>
        The steps get expensive. B7 has {(sizes[7].params / sizes[0].params).toFixed(1)} times the weights of B0 and needs about{' '}
        {Math.round(sizes[7].ops / sizes[0].ops)} times the calculation, for {(sizes[7].top1 - sizes[0].top1).toFixed(1)} more right answers per 100 photos.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a thin block to open it, and click a picture or a dial to see how it was made. Point at a picture to see what
        feeds it. Click B0 to B7 at the bottom to compare the sizes. Escape or a click on empty space brings you back. With a keyboard, use Tab to
        enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for dials <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's EfficientNet-B0 with its ImageNet weights. Your browser calculates the first convolution, all of block 1, and in
        every block the depthwise filters, the dials of the drawn channels and the shortcut sums. The other values and every run with held dials were
        saved from PyTorch. So you can explore these five photos, but not add your own. Batch norm rescales every sum before it goes on, and the
        cards show that step too. Ten channels per layer are drawn. The real layers have 16 to 1,280. In thin blocks, large maps are
        drawn smaller by averaging neighbouring cells. The model is not always right: for the flower
        its best guess is a honeycomb.
      </p>
    </>
  );
}
