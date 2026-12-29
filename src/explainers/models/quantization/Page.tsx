import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { Choice, colorOf, css, maxAbs, num, pct, reducedMotion, usePack, useTheme } from '../../ui';
import { Reading } from './Article';
import { BitsCard, BlockCard, ClassCard, FairCard, FirstCard, LastCard, RoundCard, decimals, type Tab } from './Cards';
import { THIN, WIDE, buildNet, groupOf, runOf, toDecimal, type Bits, type ModelMeta, type Net, type Per, type PhotoMeta, type Steps } from './data';
import { AVG_X, BOTTOM, CARD, FIRST_X, FREE_X, GAP, H, INPUT_X, LAST_X, OUT_X, RULE_0, RULE_UNIT, S, THIN_BOTTOM, THIN_TOP, TOP, W, WHOLE_X, bead, hop, layout, thinMid, wideMid, wideY } from './layout';
import { PhotoCanvas } from './PhotoCanvas';
import './quantization.css';

type View =
  | { at: 'home' }
  | { at: 'round'; color: number }
  | { at: 'first'; row: number }
  | { at: 'block'; block: number; tab: Tab; row: number }
  | { at: 'last'; row: number }
  | { at: 'bits' }
  | { at: 'fair' }
  | { at: 'class'; index: number };

const TOUR: Array<TourStep & { view: View; bits?: Bits; per?: Per }> = [
  { view: { at: 'home' }, title: 'A network of whole numbers', text: 'This is MobileNet V2, made small for phones. Every value in every map is a whole number from 0 to 255, so it fits in one byte. A normal network uses decimals that take four bytes each.' },
  { view: { at: 'round', color: 0 }, title: 'Round to the nearest step', text: 'The photo comes in as decimals. Each one is divided by the size of a step and rounded. The way back gives almost the same decimal. The small rest is lost.' },
  { view: { at: 'home' }, title: 'Every layer has its own steps', text: 'The rulers at the bottom show what the 256 steps of each layer cover. A small range gives fine steps. Layers with a ReLU never go below 0, so they spend no steps there.' },
  { view: { at: 'block', block: 2, tab: 'filter', row: 3 }, title: 'Multiply and add without decimals', text: 'Block 3 is open. Nine 8-bit values times nine 8-bit weights are added in 32 bits. One multiplication and one rounding bring the sum back to 8 bits.' },
  { view: { at: 'block', block: 2, tab: 'add', row: 1 }, title: 'Adding needs a common step', text: 'The shortcut adds two maps whose steps have different sizes. So both are first brought to the same step. Then the sum is rounded once more.' },
  { view: { at: 'block', block: 2, tab: 'weights', row: 3 }, title: 'The weights are steps too', text: 'All weights of a layer sit on at most 256 values. That makes the file about four times smaller. You can choose fewer bits in the card and watch the steps get coarse.' },
  { view: { at: 'bits' }, bits: 6, per: 'layer', left: true, title: 'How low can it go?', text: 'With 6 bits per weight and one scale for each layer, the espresso is lost. One filter with large weights sets the step for the whole layer, and the small filters suffer.' },
  { view: { at: 'bits' }, bits: 6, per: 'filter', left: true, title: 'One scale for each filter', text: 'Give every filter a scale of its own, and 6 bits bring the espresso back. With 4 bits only some photos still work, and with 2 bits none do. Try it.' },
  { view: { at: 'fair' }, left: true, title: 'What does rounding cost?', text: 'A fair test starts from the same weights. Here are two such pairs. The network on this page hardly changes, because it was trained with the rounding already in place.' },
  { view: { at: 'class', index: 0 }, left: true, title: 'From whole numbers to an answer', text: 'Even the score of each class is a whole number. Only the last step, softmax, needs decimals. It turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('quantization/model');
  return model.pack ? <Quantized model={model.pack} /> : <>{model.gate}</>;
}

function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`quantization/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

function Quantized({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { pack, gate } = usePack<PhotoMeta>(`quantization/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(2);
  const [bits, setBits] = useState<Bits>(8);
  const [per, setPer] = useState<Per>('layer');
  return (
    <NetPage
      title="Quantized Model Explainer"
      tagline="See a network run on whole numbers from 0 to 255"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(2);
        setBits(t?.bits ?? 8);
        setPer(t?.per ?? 'layer');
      }}
      controls={
        <>
          <div className="qt-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="qt-controls">
            <Choice
              label="Bits per weight"
              value={bits}
              onChange={(b) => {
                setBits(b);
                // The weights card shows the bits itself. Everywhere else the table opens, next to the answers.
                if (!(view.at === 'block' && view.tab === 'weights')) setView({ at: 'bits' });
              }}
              options={([8, 6, 4, 3, 2] as const).map((value) => ({ value, label: value }))}
            />
            <button type="button" className="xp-btn" aria-pressed={view.at === 'fair'} onClick={() => setView({ at: 'fair' })}>
              Compare with decimals
            </button>
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, bits, setBits, per, setPer }} /> : gate}
    </NetPage>
  );
}

const WIDES = Array.from({ length: WIDE }, (_, r) => r);
const THINS = Array.from({ length: THIN }, (_, r) => r);
const WIDE_MIDS = WIDES.map(wideMid);
const THIN_MIDS = THINS.map(thinMid);
const colorMid = (c: number) => wideMid(1.5 + c * 3);
const COLOR_MIDS = [0, 1, 2].map(colorMid);

/** Lines from every map to every map: a 1×1 layer mixes all of them. */
const Fan = memo(function Fan({ x1, x2, from, to, row, off }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});
/** Straight lines: each map goes on alone. */
function Rows({ x1, x2, ys, row, off, strong }: { x1: number; x2: number; ys: number[]; row: number | null; off: boolean; strong?: boolean }) {
  return (
    <>
      {ys.map((y, r) => (
        <Wire key={r} d={`M${x1} ${y}H${x2}`} state={row === r ? 'on' : off ? 'off' : 'idle'} width={row === r ? 3 : strong ? 2 : 1.5} />
      ))}
    </>
  );
}

/** The middle strip of ten wide maps: what shows of a closed block. */
const Strip = memo(function Strip({ maps, side, w, limit }: { maps: Float32Array[]; side: number; w: number; limit: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { dark } = useTheme();
  useEffect(() => {
    const cv = ref.current!;
    const k = 2;
    cv.width = Math.round(w * k);
    cv.height = (BOTTOM - TOP) * k;
    const g = cv.getContext('2d')!;
    g.imageSmoothingEnabled = false;
    const one = document.createElement('canvas');
    one.width = one.height = side;
    const og = one.getContext('2d')!;
    const im = og.createImageData(side, side);
    maps.forEach((m, r) => {
      for (let i = 0; i < m.length; i++) {
        const [a, b, c] = colorOf(m[i] / limit, 'signed', dark);
        im.data[i * 4] = a;
        im.data[i * 4 + 1] = b;
        im.data[i * 4 + 2] = c;
        im.data[i * 4 + 3] = 255;
      }
      og.putImageData(im, 0, 0);
      const part = (side * w) / S;
      g.drawImage(one, (side - part) / 2, 0, part, side, 0, r * GAP * k, w * k, S * k);
    });
  }, [maps, side, w, limit, dark]);
  return <canvas ref={ref} className="qt-strip" style={{ width: w, height: BOTTOM - TOP }} aria-hidden="true" />;
});

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const all = maps.reduce((t, m) => t + m.length, 0);
  const step = Math.max(1, Math.floor(all / 20000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.985)] || 1;
}

/** What the 256 steps of a layer cover, from its lowest to its highest decimal. Blue is above 0, red below. */
function Ruler({ x, w, s, on, off }: { x: number; w: number; s: Steps; on?: boolean; off?: boolean }) {
  const { dark } = useTheme();
  const up = toDecimal(255, s) * RULE_UNIT;
  const down = -toDecimal(0, s) * RULE_UNIT;
  return (
    <g opacity={off ? 0.2 : 1}>
      <rect x={x - w / 2} y={RULE_0 - up} width={w} height={up} fill={css(colorOf(on ? 1 : 0.5, 'signed', dark))} />
      {down > 0 && <rect x={x - w / 2} y={RULE_0} width={w} height={down} fill={css(colorOf(on ? -1 : -0.5, 'signed', dark))} />}
    </g>
  );
}
/** Scale and zero point under a column. */
function StepText({ x, y, s, on, dim }: { x: number; y: number; s: Steps; on: boolean; dim: boolean }) {
  return (
    <At x={x - 45} y={y} w={90} className="qt-steps" dim={dim}>
      <span data-on={on || undefined}>
        step
        <br />
        {num(s.scale, 4)}
        <br />
        zero {s.zero}
      </span>
    </At>
  );
}

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  bits: Bits;
  setBits: (b: Bits) => void;
  per: Per;
  setPer: (p: Per) => void;
}
function Board({ model, photo, net, view, setView, open, setOpen, bits, setBits, per, setPer }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const here = view.at === 'block' ? view : null;
  const card = !!here;
  const places = useMemo(() => layout(m.blocks, m.groups, open, card), [m, open, card]);
  const tab = here?.tab;

  // Opening a block with the keyboard moves the focus into it, because the closed block is gone.
  const focusOn = useRef<string | null>(null);
  useEffect(() => {
    if (focusOn.current) document.querySelector<HTMLElement>(focusOn.current)?.focus({ preventScroll: true });
    focusOn.current = null;
  }, [open]);
  const openBlock = (k: number, focus: boolean) => {
    if (focus) focusOn.current = `[data-col="${k}.filter"] button`;
    setOpen(k);
    setView({ at: 'home' });
  };
  const openPart = (block: number, t: Tab, row: number) => {
    setOpen(block);
    setView({ at: 'block', block, tab: t, row });
  };

  /** The decimals behind all drawn whole numbers, for the colours. */
  const real = useMemo(
    () => ({
      first: net.conv.map((x) => decimals(x, m.grids.first)),
      blocks: net.blocks.map((b) => ({
        wide: b.wideMaps.map((x) => decimals(x, b.grids.wide)),
        filtered: b.filtered.map((x) => decimals(x, b.grids.filtered)),
        change: b.change.map((x) => decimals(x, b.grids.change)),
        out: b.outMaps.map((x) => decimals(x, b.grids.out)),
      })),
      last: net.last.maps.map((x) => decimals(x, m.grids.last)),
      average: Array.from(net.last.average, (q) => toDecimal(q, m.grids.average)),
    }),
    [net, m],
  );
  const limits = useMemo(() => {
    const groups = m.groups.map((g) => strong(g.flatMap((b) => real.blocks[b].out)));
    return {
      first: strong(real.first),
      thin: m.blocks.map((_, i) => groups[groupOf(m, i)]),
      wide: real.blocks.map((b) => strong([...b.wide, ...b.filtered])),
      last: strong(real.last),
    };
  }, [real, m]);

  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const thinRow = here ? here.row % THIN : 0;

  /** What stays bright: the opened part and what feeds it. */
  const lit = (col: string, row = -1): boolean => {
    if (home) return true;
    const any = row < 0;
    switch (view.at) {
      case 'round':
        return (col === 'input' || col === 'whole') && (any || row === view.color);
      case 'first':
        return col === 'whole' || (col === 'first' && (any || row === view.row));
      case 'last':
        return col === '16.out' || ((col === 'last' || col === 'avg') && (any || row === view.row));
      case 'class':
        return col === 'last' || col === 'avg' || col === 'out';
      case 'bits':
      case 'fair':
        return col === 'out';
      case 'block': {
        const { block: k, row: r } = view;
        const b = m.blocks[k];
        const from = k === 0 ? 'first' : `${k - 1}.out`;
        const mine = (wanted: number) => any || row === wanted;
        // Without a shortcut the narrow result leaves the block directly.
        const made = b.shortcut ? `${k}.change` : `${k}.out`;
        switch (view.tab) {
          case 'widen':
            return col === from || (col === `${k}.wide` && mine(r));
          case 'filter':
            return (col === (b.widens ? `${k}.wide` : 'first') || col === `${k}.filter`) && mine(r);
          case 'narrow':
            return col === `${k}.filter` || (col === made && mine(thinRow));
          case 'add':
            return (col === from || col === made || col === `${k}.out`) && mine(thinRow);
          default:
            return col === from || col.startsWith(`${k}.`) || col === 'out';
        }
      }
    }
  };

  /** The cell a 1×1 card explains, marked on the maps it reads. */
  const mark = (col: string): Cell | undefined => {
    const cell = (s: Cell) => ({ row: s.row, col: s.col });
    if (view.at === 'last' && col === '16.out') return cell(net.last.mix[view.row]);
    if (!here) return undefined;
    const b = net.blocks[here.block];
    if (tab === 'widen' && (col === `${here.block - 1}.out` || col === `${here.block}.wide`)) return cell(b.widenMix![here.row]);
    if (tab === 'narrow' && (col === `${here.block}.filter` || col === (b.shortcut ? `${here.block}.change` : `${here.block}.out`))) return cell(b.narrowMix[thinRow]);
    return undefined;
  };

  // On a screen that shows only part of the board, bring the open block into view. Cards do this for themselves.
  const anchor = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const stage = anchor.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: open <= 2 ? 0 : ((places[open].from - 60) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const { classes } = photo.meta;
  const run = runOf(photo.meta, bits, per);
  const probs = run ? run.probs : photo.meta.probs;
  const edge = (k: number) => places[k].out + places[k].size;
  const cardX = (k: number) => {
    const right = edge(k) + 18;
    if (right + CARD <= OUT_X - 6) return right;
    const left = places[k].from - 34 - 18 - CARD;
    return left >= 8 ? left : right;
  };
  const openB = net.blocks[open];
  const at = places[open];
  const thinLabel = (x: number, name: string, size: string, col: string, s: Steps) => (
    <>
      <Label x={x} y={THIN_BOTTOM + 5} w={64} name={name} size={size} strong={!home && lit(col)} dim={!lit(col)} />
      <StepText x={x} y={THIN_BOTTOM + 38} s={s} on={!home && lit(col)} dim={!lit(col)} />
    </>
  );

  return (
    <Stage width={W} height={H} label="A MobileNet V2 that uses 8-bit whole numbers, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <Rows x1={INPUT_X + 44} x2={WHOLE_X} ys={COLOR_MIDS} row={view.at === 'round' ? view.color : overRow('whole')} off={!home} />
        <Fan x1={WHOLE_X + 44} x2={FIRST_X} from={COLOR_MIDS} to={WIDE_MIDS} row={view.at === 'first' ? view.row : overRow('first')} off={!home} />
        {places.map((p, k) => {
          if (k === open) return null;
          const on = home && over === `bead:${k}`;
          return <path key={k} d={bead(p.from, p.out, k === 0)} className="qt-bead" data-on={on || undefined} data-dim={!lit(`${k}.bead`) || undefined} />;
        })}
        {m.blocks.map((b, k) => {
          if (!b.shortcut) return null;
          const p = places[k];
          const [x1, x2] = [places[k - 1].out + places[k - 1].size / 2 + 5, p.out + p.size / 2 - 5];
          const on = here?.block === k && tab === 'add';
          return (
            <g key={k} className="qt-hop" data-dim={(!home && !on) || undefined} data-on={on || undefined}>
              <path d={hop(x1, x2)} />
              <circle cx={x2} cy={THIN_TOP - 11} r={6} />
              <path d={`M${x2 - 3} ${THIN_TOP - 11}h6m-3 -3v6`} />
            </g>
          );
        })}
        {openB.widens && at.wide !== null && <Fan x1={at.from} x2={at.wide} from={THIN_MIDS} to={WIDE_MIDS} row={tab === 'widen' ? here!.row : overRow(`${open}.wide`)} off={!home} />}
        <Rows x1={at.wide !== null ? at.wide + S : at.from} x2={at.filtered!} ys={WIDE_MIDS} row={tab === 'filter' ? here!.row : overRow(`${open}.filter`)} off={!home} strong />
        <Fan x1={at.filtered! + S} x2={at.change ?? at.out} from={WIDE_MIDS} to={THIN_MIDS} row={tab === 'narrow' ? thinRow : overRow(at.change === null ? `${open}.out` : `${open}.change`)} off={!home} />
        {at.change !== null && <Rows x1={at.change + at.size} x2={at.out} ys={THIN_MIDS} row={tab === 'add' ? thinRow : overRow(`${open}.out`)} off={!home} />}
        {open !== 0 && <Rows x1={FIRST_X + S} x2={places[0].from} ys={WIDE_MIDS} row={null} off={!home} />}
        <Fan x1={edge(16)} x2={LAST_X} from={THIN_MIDS} to={WIDE_MIDS} row={view.at === 'last' ? view.row : overRow('last')} off={!home} />
        <Rows x1={LAST_X + S} x2={AVG_X} ys={WIDE_MIDS} row={view.at === 'last' ? view.row : overRow('last')} off={!home && view.at !== 'class'} />
        <Fan x1={AVG_X + 14} x2={OUT_X} from={WIDE_MIDS} to={WIDE_MIDS} row={view.at === 'class' ? view.index : overRow('out')} off={!home} />

        <g className="qt-rule-text">
          <path d={`M${WHOLE_X} ${RULE_0}H${AVG_X}`} stroke="var(--control)" opacity={home ? 1 : 0.3} />
          {[10, 0, -10].map((v) => (
            <text key={v} x={WHOLE_X - 8} y={RULE_0 - v * RULE_UNIT + 4} textAnchor="end" opacity={home ? 1 : 0.3}>
              {num(v, 0)}
            </text>
          ))}
          <Ruler x={WHOLE_X + 22} w={12} s={m.grids.input} on={!home && lit('whole')} off={!lit('whole')} />
          <Ruler x={FIRST_X + S / 2} w={12} s={m.grids.first} on={!home && lit('first')} off={!lit('first')} />
          {net.blocks.map((b, k) => {
            const p = places[k];
            const g = b.grids;
            if (k !== open)
              return (
                <g key={k}>
                  <Ruler x={(p.from + p.out) / 2} w={8} s={g.filtered} off={!lit(`${k}.bead`)} />
                  <Ruler x={p.out + p.size / 2} w={8} s={g.out} on={!home && lit(`${k}.out`)} off={!lit(`${k}.out`)} />
                </g>
              );
            return (
              <g key={k}>
                {p.wide !== null && <Ruler x={p.wide + S / 2} w={12} s={g.wide} on={!home && lit(`${k}.wide`)} off={!lit(`${k}.wide`)} />}
                <Ruler x={p.filtered! + S / 2} w={12} s={g.filtered} on={!home && lit(`${k}.filter`)} off={!lit(`${k}.filter`)} />
                {p.change !== null && <Ruler x={p.change + p.size / 2} w={12} s={g.change} on={!home && lit(`${k}.change`)} off={!lit(`${k}.change`)} />}
                <Ruler x={p.out + p.size / 2} w={12} s={g.out} on={!home && lit(`${k}.out`)} off={!lit(`${k}.out`)} />
              </g>
            );
          })}
          <Ruler x={LAST_X + S / 2} w={12} s={m.grids.last} on={!home && lit('last')} off={!lit('last')} />
        </g>
      </Wires>
      <span ref={anchor} hidden />

      <Label x={INPUT_X + 22} y={TOP + 26} w={76} name="Photo" size="decimals" strong={view.at === 'round'} dim={!lit('input')} />
      <Label x={WHOLE_X + 22} y={TOP + 26} w={86} name="Rounded" size="0 to 255" strong={view.at === 'round'} dim={!lit('whole')} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={colorMid(c) - 22} size={44} data={net.real[c]} rows={224} cols={224} limit={2.7} label={`${name} part of the photo, as decimals`} dim={!lit('input', c)} />
          <Label x={INPUT_X + 22} y={colorMid(c) + 24} w={60} name={name} dim={!lit('input', c)} />
          <Neuron x={WHOLE_X} y={colorMid(c) - 22} size={44} data={net.input[c]} rows={224} cols={224} scale="gray" limit={255} label={`${name} part of the photo, rounded to whole numbers`} dim={!lit('whole', c)} active={view.at === 'round' && view.color === c} onOver={hover(`whole:${c}`)} onOpen={() => setView({ at: 'round', color: c })} />
        </div>
      ))}
      <StepText x={WHOLE_X + 22} y={BOTTOM + 38} s={m.grids.input} on={!home && lit('whole')} dim={!lit('whole')} />
      <Label x={FIRST_X + S / 2} y={BOTTOM + 5} w={72} name="3×3 filter" size="32 maps" strong={view.at === 'first'} dim={!lit('first')} />
      <StepText x={FIRST_X + S / 2} y={BOTTOM + 38} s={m.grids.first} on={!home && lit('first')} dim={!lit('first')} />
      {real.first.map((map, r) => (
        <Neuron key={r} x={FIRST_X} y={wideY(r)} size={S} data={map} rows={112} cols={112} limit={limits.first} label={`First layer, map ${m.wide[0][r]}`} dim={!lit('first', r)} active={view.at === 'first' && view.row === r} onOver={hover(`first:${r}`)} onOpen={() => setView({ at: 'first', row: r })} />
      ))}

      {m.groups.map((g, i) => {
        const [x1, x2] = [places[g[0]].from, edge(g.at(-1)!)];
        const { side, out } = m.blocks[g[0]];
        return (
          <div key={i}>
            <Label x={(x1 + x2) / 2} y={4} w={90} name={`Group ${i + 1}`} size={`(${side}, ${side}, ${out})`} strong={!!here && groupOf(m, here.block) === i} dim={!home && !(here && groupOf(m, here.block) === i)} />
            <At x={x1 + 2} y={38} w={x2 - x1 - 4} h={5} className="qt-brace" dim={!home && !(here && groupOf(m, here.block) === i)} />
          </div>
        );
      })}

      {net.blocks.map((b, k) => {
        const p = places[k];
        const isOpen = k === open;
        const name = `Block ${k + 1}`;
        const centre = isOpen ? (p.from + edge(k)) / 2 : (p.from + p.out) / 2;
        const thin = m.thin[groupOf(m, k)];
        const outName = b.shortcut ? 'sum' : 'result';
        return (
          <div key={k}>
            <Label x={centre} y={50} w={isOpen ? 90 : 34} name={isOpen ? name : k + 1} strong={isOpen} dim={!home && here?.block !== k} onClick={isOpen ? undefined : () => openBlock(k, false)} />
            {!isOpen && (
              <>
                <At x={p.from + 1} y={TOP - 4} w={p.out - p.from - 2} h={BOTTOM - TOP + 8} dim={!lit(`${k}.bead`)}>
                  <button type="button" data-nav="" tabIndex={-1} className="qt-open" aria-label={`Open ${name.toLowerCase()}`} title={`Open ${name.toLowerCase()}`} onClick={(ev) => openBlock(k, ev.detail === 0)} onPointerEnter={() => setOver(`bead:${k}`)} onPointerLeave={() => setOver(null)} onFocus={() => setOver(`bead:${k}`)} onBlur={() => setOver(null)}>
                    <Strip maps={real.blocks[k].filtered} side={b.side} w={8} limit={limits.wide[k]} />
                  </button>
                </At>
                <At x={centre - 20} y={BOTTOM + 6} w={40} className="qt-count" dim={!lit(`${k}.bead`)}>
                  {b.wide}
                </At>
              </>
            )}
            {isOpen && (
              <>
                {(
                  [
                    ['wide', 'widen', real.blocks[k].wide, p.wide, b.sideIn, 'widened'],
                    ['filter', 'filter', real.blocks[k].filtered, p.filtered, b.side, 'filtered'],
                  ] as const
                ).map(
                  ([col, t, maps, x, side, word]) =>
                    x !== null && (
                      <div key={col} data-col={`${k}.${col}`}>
                        <Label x={x + S / 2} y={BOTTOM + 5} w={66} name={t} size={`${b.wide} maps`} strong={!home && lit(`${k}.${col}`)} dim={!lit(`${k}.${col}`)} />
                        <StepText x={x + S / 2} y={BOTTOM + 38} s={b.grids[col === 'wide' ? 'wide' : 'filtered']} on={!home && lit(`${k}.${col}`)} dim={!lit(`${k}.${col}`)} />
                        {maps.map((map, r) => (
                          <Neuron
                            key={r}
                            x={x}
                            y={wideY(r)}
                            size={S}
                            data={map}
                            rows={side}
                            cols={side}
                            limit={limits.wide[k]}
                            label={`${name}, ${word} map ${m.wide[k][r]}`}
                            dim={!lit(`${k}.${col}`, r)}
                            active={here?.block === k && tab === t && here.row === r}
                            window={mark(`${k}.${col}`)}
                            onOver={hover(`${k}.${col}:${r}`)}
                            onOpen={() => openPart(k, t, r)}
                          />
                        ))}
                      </div>
                    ),
                )}
                {p.change !== null && (
                  <>
                    {thinLabel(p.change + p.size / 2, 'narrow', `${b.out} maps`, `${k}.change`, b.grids.change)}
                    {real.blocks[k].change.map((map, r) => (
                      <Neuron
                        key={r}
                        x={p.change!}
                        y={thinMid(r) - p.size / 2}
                        size={p.size}
                        data={map}
                        rows={b.side}
                        cols={b.side}
                        limit={limits.thin[k]}
                        label={`${name}, narrow result, map ${thin[r]}`}
                        dim={!lit(`${k}.change`, r)}
                        active={here?.block === k && tab === 'narrow' && thinRow === r}
                        window={mark(`${k}.change`)}
                        onOver={hover(`${k}.change:${r}`)}
                        onOpen={() => openPart(k, 'narrow', r)}
                      />
                    ))}
                  </>
                )}
              </>
            )}
            {isOpen ? (
              thinLabel(p.out + p.size / 2, b.shortcut ? 'sum' : 'narrow', `${b.out} maps`, `${k}.out`, b.grids.out)
            ) : (
              <At x={p.out + p.size / 2 - 20} y={THIN_BOTTOM + 5} w={40} className="qt-count" dim={!lit(`${k}.out`)}>
                {b.out}
              </At>
            )}
            {real.blocks[k].out.map((map, r) => (
              <Neuron
                key={r}
                x={p.out}
                y={thinMid(r) - p.size / 2}
                size={p.size}
                data={map}
                rows={b.side}
                cols={b.side}
                limit={limits.thin[k]}
                label={`${name}, ${outName}, map ${thin[r]}`}
                dim={!lit(`${k}.out`, r)}
                active={here?.block === k && thinRow === r && (tab === 'add' || (tab === 'narrow' && !b.shortcut))}
                window={mark(`${k}.out`)}
                onOver={hover(`${k}.out:${r}`)}
                onOpen={() => openPart(k, b.shortcut ? 'add' : 'narrow', r)}
              />
            ))}
          </div>
        );
      })}

      <Label x={LAST_X + S / 2} y={4} w={86} name="Last layer" size="(7, 7, 1280)" strong={view.at === 'last'} dim={!lit('last')} />
      <Label x={LAST_X + S / 2 - 4} y={BOTTOM + 5} w={70} name="widen" size="1,280 maps" dim={!lit('last')} />
      <StepText x={LAST_X + S / 2 - 4} y={BOTTOM + 38} s={m.grids.last} on={!home && lit('last')} dim={!lit('last')} />
      {real.last.map((map, r) => (
        <Neuron key={r} x={LAST_X} y={wideY(r)} size={S} data={map} rows={7} cols={7} limit={limits.last} label={`Last layer, map ${m.lastMaps[r]}`} dim={!lit('last', r)} active={view.at === 'last' && view.row === r} onOver={hover(`last:${r}`)} onOpen={() => setView({ at: 'last', row: r })} />
      ))}
      <Label x={AVG_X + 7} y={TOP - 22} w={60} name="average" dim={!lit('avg')} />
      <Average values={real.average} lit={(r) => lit('avg', r)} />

      <Label x={OUT_X + 62} y={4} w={110} name="Answer" size={bits === 8 ? '8-bit weights' : `${bits}-bit weights`} strong={!home && lit('out')} dim={!lit('out')} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 5} y={wideY(j)} w={W - OUT_X - 9} dim={!lit('out')}>
          <button type="button" data-nav="" tabIndex={-1} className="qt-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} onFocus={() => setOver(`out:${j}`)} onBlur={() => setOver(null)} aria-label={`${m.names[c]}, ${pct(probs[j])}`}>
            <span>
              {m.names[c]} {(j === 0 || probs[j] >= 0.01) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 126, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== classes[0] && (
        <At x={OUT_X + 5} y={BOTTOM + 8} w={W - OUT_X - 9} className="qt-now">
          Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}
      <Note x={WHOLE_X} y={H - 20} w={1100}>
        {home ? 'The rulers show which decimals the 256 steps of each layer cover. Colours on the maps show the decimals behind the whole numbers. ' : ''}
        {bits !== 8 ? 'The maps always show the 8-bit network.' : ''}
      </Note>

      {view.at === 'round' && <RoundCard x={FIRST_X + 6} y={TOP - 2} model={model} net={net} color={view.color} onClose={back} />}
      {view.at === 'first' && <FirstCard x={FIRST_X + S + 20} y={TOP - 18} net={net} row={view.row} filter={m.wide[0][view.row]} limit={limits.first} onClose={back} />}
      {here && (
        <BlockCard
          x={cardX(here.block)}
          y={TOP - 2}
          {...{ model, net, bits, per }}
          block={here.block}
          tab={here.tab}
          row={here.row}
          wideChannel={m.wide[here.block][here.row]}
          thinChannel={m.thin[groupOf(m, here.block)][thinRow]}
          limits={{ wide: limits.wide[here.block], thin: limits.thin[here.block] }}
          onTab={(t) => setView({ ...here, tab: t })}
          onBits={setBits}
          onPer={setPer}
          onClose={back}
        />
      )}
      {view.at === 'last' && <LastCard x={places[16].from - 14 - CARD} y={TOP - 2} net={net} row={view.row} channel={m.lastMaps[view.row]} limit={limits.last} onClose={back} />}
      {view.at === 'bits' && (
        <BitsCard
          x={FREE_X}
          y={TOP - 18}
          {...{ model, photo, bits, per }}
          onPick={(b, p) => {
            setBits(b);
            setPer(p);
          }}
          onClose={back}
        />
      )}
      {view.at === 'fair' && <FairCard x={FREE_X} y={TOP - 18} model={model} photo={photo} onClose={back} />}
      {view.at === 'class' && <ClassCard x={LAST_X - 14 - 490} y={62} model={model} photo={photo} index={view.index} changed={bits !== 8} onClose={back} />}
    </Stage>
  );
}

/** One number per map: the average, drawn as one cell. */
function Average({ values, lit }: { values: number[]; lit: (r: number) => boolean }) {
  const { dark } = useTheme();
  const top = maxAbs(values);
  return (
    <>
      {values.map((v, r) => (
        <At key={r} x={AVG_X} y={wideMid(r) - 7} w={14} h={14} dim={!lit(r)}>
          <span className="qt-avg" role="img" aria-label={`Average ${num(v)}`} title={num(v)} style={{ background: css(colorOf(v / top, 'signed', dark)) }} />
        </At>
      ))}
    </>
  );
}
