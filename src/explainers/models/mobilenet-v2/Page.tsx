import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { Choice, colorOf, css, maxAbs, num, pct, reducedMotion, usePack, useTheme } from '../../ui';
import { Reading } from './Article';
import { BlockCard, CUT_NAMES, ClassCard, ConvCard, LastCard, ReluCard, type Tab } from './Cards';
import { THIN, WIDE, buildNet, groupOf, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG_X, BOTTOM, CARD, CONV_X, GAP, H, INPUT_X, LAST_X, OUT_X, RELU_X, S, THIN_BOTTOM, THIN_TOP, TOP, W, bead, hop, layout, thinMid, wideMid, wideY } from './layout';
import { PhotoCanvas } from './PhotoCanvas';
import './mobilenet.css';

type View =
  | { at: 'home' }
  | { at: 'conv'; row: number }
  | { at: 'relu'; row: number }
  | { at: 'block'; block: number; tab: Tab; row: number }
  | { at: 'last'; row: number }
  | { at: 'class'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; cut?: Cut }> = [
  { view: { at: 'home' }, open: 2, title: 'This is all of MobileNet V2', text: 'A photo goes in on the left and the answer comes out on the right. In between are 17 blocks. Short columns are thin layers with few maps, tall ones are wide layers with many. Blue is positive, red is negative.' },
  { view: { at: 'conv', row: 6 }, open: 2, title: 'It starts with a normal filter', text: 'A filter of 3 by 3 weights slides over the photo. For every number it reads all three colours. That is cheap with 3 maps, but not with hundreds.' },
  { view: { at: 'relu', row: 6 }, open: 2, title: 'Two cuts: ReLU6', text: 'The map is brought to a steady range. Then everything below 0 becomes 0, and everything above 6 becomes 6. Numbers in a small, fixed range are easy to store with few bits, which suits phones.' },
  { view: { at: 'block', block: 2, tab: 'widen', row: 3 }, open: 2, title: 'Step 1: widen', text: 'Block 3 is open. It gets 24 thin maps and makes 144 from them. Each new map mixes all 24 at one spot, with a 1×1 filter. The block now has room to work.' },
  { view: { at: 'block', block: 2, tab: 'filter', row: 3 }, open: 2, title: 'Step 2: filter each map alone', text: 'This is the cheap trick. Each 3×3 filter reads one map and makes one map. See the straight lines on the board: nothing crosses over. A normal filter would read all 144.' },
  { view: { at: 'block', block: 2, tab: 'narrow', row: 1 }, open: 2, title: 'Step 3: narrow again', text: 'A 1×1 filter now mixes the 144 filtered maps into 24. No ReLU6 follows, so negative values survive. Only this thin result travels on.' },
  { view: { at: 'block', block: 2, tab: 'add', row: 1 }, open: 2, title: 'The shortcut joins the thin ends', text: 'In ResNet-50 the shortcut joins wide layers and the middle is thin. Here it is the other way round, so the block is called an inverted residual. Ten of the 17 blocks have a shortcut.' },
  { view: { at: 'block', block: 2, tab: 'cost', row: 1 }, open: 2, title: 'Count what it saves', text: 'With normal filters in its wide middle, this block would need 24 times as many multiplications. This is why the network is quick enough for a phone.' },
  { view: { at: 'block', block: 4, tab: 'break', row: 1 }, open: 4, cut: { block: 4, mode: 'shortcut' }, left: true, title: 'Now break it', text: 'PyTorch ran the network again without the shortcut of block 5. Look at the answers on the right. Then choose “No change” in the card: the block passes its input on, and the network often copes.' },
  { view: { at: 'class', index: 0 }, open: 15, left: true, title: 'From maps to an answer', text: 'The last layer has 1,280 maps. Each is averaged to one number, every class weighs these numbers in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('mobilenet-v2/model');
  return model.pack ? <MobileNet model={model.pack} /> : <>{model.gate}</>;
}

function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`mobilenet-v2/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

function MobileNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { pack, gate } = usePack<PhotoMeta>(`mobilenet-v2/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(2);
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="MobileNet V2 Explainer"
      tagline="See how thin layers with wide, cheap middles fit in a phone"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(t.open);
        setCut(t?.cut ?? null);
      }}
      controls={
        <>
          <div className="mb-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="mb-cut" role="status">
            {cut ? (
              <>
                <span>
                  Block {cut.block + 1} runs <strong>{CUT_NAMES[cut.mode]}</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                  Repair it
                </button>
              </>
            ) : (
              <span className="xp-muted">Click a block to open it. Click a picture to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, cut, setCut }} /> : gate}
    </NetPage>
  );
}

const WIDES = Array.from({ length: WIDE }, (_, r) => r);
const THINS = Array.from({ length: THIN }, (_, r) => r);
const WIDE_MIDS = WIDES.map(wideMid);
const THIN_MIDS = THINS.map(thinMid);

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
  return <canvas ref={ref} className="mb-strip" style={{ width: w, height: BOTTOM - TOP }} aria-hidden="true" />;
});

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const all = maps.reduce((t, m) => t + m.length, 0);
  const step = Math.max(1, Math.floor(all / 20000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.985)] || 1;
}

function Scale({ x, y, w, limit, signed }: { x: number; y: number; w: number; limit: number; signed?: boolean }) {
  const { dark } = useTheme();
  const stops = (signed ? [-1, -0.5, 0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]).map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={y} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="mb-scale">
        <span>{signed ? num(-limit, 1) : 0}</span>
        <span>{num(limit, 1)}</span>
      </div>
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
  cut: Cut;
  setCut: (c: Cut) => void;
}
function Board({ model, photo, net, view, setView, open, setOpen, cut, setCut }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const here = view.at === 'block' ? view : null;
  const places = useMemo(() => layout(m.blocks, m.groups, open, !!here), [m, open, !!here]); // eslint-disable-line react-hooks/exhaustive-deps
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
    // A card can only break its own block, so opening another one repairs the network.
    if (cut && cut.block !== block) setCut(null);
    setOpen(block);
    setView({ at: 'block', block, tab: t, row });
  };

  const limits = useMemo(() => {
    const groups = m.groups.map((g) => strong(g.flatMap((b) => net.blocks[b].outMaps)));
    return {
      conv: strong(net.conv),
      relu: strong(net.relu),
      thin: m.blocks.map((_, i) => groups[groupOf(m, i)]),
      wide: net.blocks.map((b) => strong([...b.wideMaps, ...b.filtered])),
      last: strong(net.last.maps),
    };
  }, [net, m]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);

  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const thinRow = here ? here.row % THIN : 0;

  /** What stays bright: the opened part and what feeds it. */
  const lit = (col: string, row = -1): boolean => {
    if (home) return true;
    const any = row < 0;
    switch (view.at) {
      case 'conv':
        return col === 'input' || (col === 'conv' && (any || row === view.row));
      case 'relu':
        return (col === 'conv' || col === 'relu') && (any || row === view.row);
      case 'last':
        return col === '16.out' || (col === 'last' && (any || row === view.row)) || (col === 'avg' && (any || row === view.row));
      case 'class':
        return col === 'last' || col === 'avg' || col === 'out';
      case 'block': {
        const { block: k, row: r } = view;
        const b = m.blocks[k];
        const from = k === 0 ? 'relu' : `${k - 1}.out`;
        const mine = (wanted: number) => any || row === wanted;
        // Without a shortcut the narrow result leaves the block directly.
        const made = b.shortcut ? `${k}.change` : `${k}.out`;
        switch (view.tab) {
          case 'widen':
            return col === from || (col === `${k}.wide` && mine(r));
          case 'filter':
            return (col === (b.widens ? `${k}.wide` : 'relu') || col === `${k}.filter`) && mine(r);
          case 'narrow':
            return col === `${k}.filter` || (col === made && mine(thinRow));
          case 'add':
            return (col === from || col === made || col === `${k}.out`) && mine(thinRow);
          default:
            return col === from || col.startsWith(`${k}.`) || (view.tab === 'break' && col === 'out');
        }
      }
    }
  };

  /** The cell a 1×1 card explains, marked on the maps it reads. */
  const spot = (col: string): (Cell & { h?: number; w?: number }) | undefined => {
    if (view.at === 'last' && col === '16.out') return net.last.mix[view.row];
    if (!here) return undefined;
    const b = net.blocks[here.block];
    if (tab === 'widen' && (col === `${here.block - 1}.out` || col === `${here.block}.wide`)) return b.widen![here.row];
    if (tab === 'narrow' && (col === `${here.block}.filter` || col === (b.shortcut ? `${here.block}.change` : `${here.block}.out`))) return b.narrow[thinRow];
    return undefined;
  };
  const mark = (col: string) => {
    const s = spot(col);
    return s && { row: s.row, col: s.col };
  };

  // On a screen that shows only part of the board, bring the open block into view. Cards do this for themselves.
  const anchor = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const stage = anchor.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: open <= 2 ? 0 : ((places[open].from - 60) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const { classes } = photo.meta;
  const run = cut ? photo.meta.off[cut.mode][cut.block] : null;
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
  const thinLabel = (x: number, name: string, size: string, col: string) => <Label x={x} y={THIN_BOTTOM + 5} w={64} name={name} size={size} strong={!home && lit(col)} dim={!lit(col)} />;

  return (
    <Stage width={W} height={H} label="MobileNet V2, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <Fan x1={INPUT_X + 44} x2={CONV_X} from={[0, 1, 2].map((c) => inputY(c) + 22)} to={WIDE_MIDS} row={view.at === 'conv' ? view.row : overRow('conv')} off={!home} />
        <Rows x1={CONV_X + S} x2={RELU_X} ys={WIDE_MIDS} row={view.at === 'relu' ? view.row : overRow('relu')} off={!home} />
        {places.map((p, k) => {
          if (k === open) return null;
          const on = home && over === `bead:${k}`;
          return <path key={k} d={bead(p.from, p.out, k === 0)} className="mb-bead" data-on={on || undefined} data-dim={!lit(`${k}.bead`) || undefined} />;
        })}
        {m.blocks.map((b, k) => {
          if (!b.shortcut) return null;
          const p = places[k];
          const [x1, x2] = [places[k - 1].out + places[k - 1].size / 2 + 5, p.out + p.size / 2 - 5];
          const gone = cut?.block === k && cut.mode === 'shortcut';
          const on = here?.block === k && (tab === 'add' || tab === 'break' || tab === 'cost');
          return (
            <g key={k} className="mb-hop" data-dim={(!home && !on) || undefined} data-gone={gone || undefined} data-on={(tab === 'add' && on) || undefined}>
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
        {open !== 0 && <Rows x1={RELU_X + S} x2={places[0].from} ys={WIDE_MIDS} row={null} off={!home} />}
        <Fan x1={edge(16)} x2={LAST_X} from={THIN_MIDS} to={WIDE_MIDS} row={view.at === 'last' ? view.row : overRow('last')} off={!home} />
        <Rows x1={LAST_X + S} x2={AVG_X} ys={WIDE_MIDS} row={view.at === 'last' ? view.row : overRow('last')} off={!home && view.at !== 'class'} />
        <Fan x1={AVG_X + 14} x2={OUT_X} from={WIDE_MIDS} to={WIDE_MIDS} row={view.at === 'class' ? view.index : overRow('out')} off={!home} />
      </Wires>
      <span ref={anchor} hidden />

      <Label x={INPUT_X + 26} y={TOP + 26} w={92} name="photo" size="(224, 224, 3)" strong={view.at === 'conv'} dim={!lit('input')} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={44} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!lit('input')} />
          <Label x={INPUT_X + 22} y={inputY(c) + 46} w={60} name={name} dim={!lit('input')} />
        </div>
      ))}
      {(
        [
          ['conv', '3×3 filter', net.conv, CONV_X, limits.conv],
          ['relu', 'ReLU6', net.relu, RELU_X, limits.relu],
        ] as const
      ).map(([col, name, maps, x, limit]) => (
        <div key={col}>
          <Label x={x + S / 2} y={BOTTOM + 5} w={72} name={name} size="32 maps" strong={view.at === col} dim={!lit(col)} />
          {maps.map((map, r) => (
            <Neuron
              key={r}
              x={x}
              y={wideY(r)}
              size={S}
              data={map}
              rows={112}
              cols={112}
              limit={limit}
              label={`First layer, ${name}, map ${m.wide[0][r]}`}
              dim={!lit(col, r)}
              active={view.at === col && view.row === r}
              onOver={hover(`${col}:${r}`)}
              onOpen={() => setView({ at: col, row: r })}
            />
          ))}
        </div>
      ))}

      {m.groups.map((g, i) => {
        const [x1, x2] = [places[g[0]].from, edge(g.at(-1)!)];
        const { side, out } = m.blocks[g[0]];
        return (
          <div key={i}>
            <Label x={(x1 + x2) / 2} y={4} w={90} name={`Group ${i + 1}`} size={`(${side}, ${side}, ${out})`} strong={!!here && groupOf(m, here.block) === i} dim={!home && !(here && groupOf(m, here.block) === i)} />
            <At x={x1 + 2} y={38} w={x2 - x1 - 4} h={5} className="mb-brace" dim={!home && !(here && groupOf(m, here.block) === i)} />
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
                  <button type="button" data-nav="" tabIndex={-1} className="mb-open" aria-label={`Open ${name.toLowerCase()}`} title={`Open ${name.toLowerCase()}`} onClick={(ev) => openBlock(k, ev.detail === 0)} onPointerEnter={() => setOver(`bead:${k}`)} onPointerLeave={() => setOver(null)} onFocus={() => setOver(`bead:${k}`)} onBlur={() => setOver(null)}>
                    <Strip maps={b.filtered} side={b.side} w={8} limit={limits.wide[k]} />
                  </button>
                </At>
                <At x={centre - 20} y={BOTTOM + 6} w={40} className="mb-count" dim={!lit(`${k}.bead`)}>
                  {b.wide}
                </At>
              </>
            )}
            {isOpen && (
              <>
                {(
                  [
                    ['wide', 'widen', b.wideMaps, p.wide, b.sideIn, 'widened'],
                    ['filter', 'filter', b.filtered, p.filtered, b.side, 'filtered'],
                  ] as const
                ).map(
                  ([col, t, maps, x, side, word]) =>
                    x !== null && (
                      <div key={col} data-col={`${k}.${col}`}>
                        <Label x={x + S / 2} y={BOTTOM + 5} w={66} name={t} size={`${b.wide} maps`} strong={!home && lit(`${k}.${col}`)} dim={!lit(`${k}.${col}`)} />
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
                    {thinLabel(p.change + p.size / 2, 'narrow', `${b.out} maps`, `${k}.change`)}
                    {b.change.map((map, r) => (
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
              thinLabel(p.out + p.size / 2, b.shortcut ? 'sum' : 'narrow', `${b.out}`, `${k}.out`)
            ) : (
              <At x={p.out + p.size / 2 - 20} y={THIN_BOTTOM + 5} w={40} className="mb-count" dim={!lit(`${k}.out`)}>
                {b.out}
              </At>
            )}
            {b.outMaps.map((map, r) => (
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
      {net.last.maps.map((map, r) => (
        <Neuron key={r} x={LAST_X} y={wideY(r)} size={S} data={map} rows={7} cols={7} limit={limits.last} label={`Last layer, map ${m.last[r]}`} dim={!lit('last', r)} active={view.at === 'last' && view.row === r} onOver={hover(`last:${r}`)} onOpen={() => setView({ at: 'last', row: r })} />
      ))}
      <Label x={AVG_X + 7} y={TOP - 22} w={60} name="average" dim={!lit('avg')} />
      <Average values={net.last.average} lit={(r) => lit('avg', r)} />

      <Label x={OUT_X + 62} y={4} w={90} name="Answer" size="(1000)" strong={view.at === 'class'} dim={!lit('out')} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 5} y={wideY(j)} w={W - OUT_X - 9} dim={!lit('out')}>
          <button type="button" data-nav="" tabIndex={-1} className="mb-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} onFocus={() => setOver(`out:${j}`)} onBlur={() => setOver(null)} aria-label={`${m.names[c]}, ${pct(probs[j])}`}>
            <span>
              {m.names[c]} {(j === 0 || probs[j] >= 0.01) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 126, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== classes[0] && (
        <At x={OUT_X + 5} y={BOTTOM + 8} w={W - OUT_X - 9} className="mb-now">
          Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}

      {home && (
        <>
          <Scale x={CONV_X} y={BOTTOM + 48} w={S} limit={limits.conv} signed />
          <Scale x={RELU_X} y={BOTTOM + 48} w={S} limit={limits.relu} />
          <Scale x={at.wide ?? at.filtered!} y={BOTTOM + 48} w={at.filtered! + S - (at.wide ?? at.filtered!)} limit={limits.wide[open]} />
          <Scale x={at.change ?? at.out - 28} y={THIN_BOTTOM + 46} w={edge(open) - (at.change ?? at.out - 28)} limit={limits.thin[open]} signed />
          <Note x={CONV_X} y={BOTTOM + 86} w={980}>
            Five maps of each thin layer and ten of each wide layer are drawn. The numbers below the columns are the real counts. A line over the top is a shortcut.
          </Note>
        </>
      )}

      {view.at === 'conv' && <ConvCard x={RELU_X + 10} y={TOP - 18} net={net} row={view.row} filter={m.wide[0][view.row]} onClose={back} />}
      {view.at === 'relu' && <ReluCard x={RELU_X + S + 20} y={TOP + 8} net={net} row={view.row} onClose={back} />}
      {here && (
        <BlockCard
          x={cardX(here.block)}
          y={TOP - 2}
          {...{ model, photo, net, cut }}
          block={here.block}
          tab={here.tab}
          row={here.row}
          wideChannel={m.wide[here.block][here.row]}
          thinChannel={m.thin[groupOf(m, here.block)][thinRow]}
          limits={{ wide: limits.wide[here.block], thin: Math.max(limits.thin[here.block], ...[net.blocks[here.block].change[thinRow]].map((a) => maxAbs(a) * 0.5)) }}
          onTab={(t) => setView({ ...here, tab: t })}
          onCut={setCut}
          onClose={back}
        />
      )}
      {view.at === 'last' && <LastCard x={edge(16) - 44 - CARD} y={TOP + 8} net={net} row={view.row} channel={m.last[view.row]} limit={limits.last} onClose={back} />}
      {view.at === 'class' && <ClassCard x={LAST_X - 500} y={62} model={model} photo={photo} index={view.index} cut={!!cut} onClose={back} />}
    </Stage>
  );
}
const inputY = (c: number) => wideMid(2.2 + c * 2.3) - 22;

/** One number per map: the average, drawn as one cell. */
function Average({ values, lit }: { values: number[]; lit: (r: number) => boolean }) {
  const { dark } = useTheme();
  const top = maxAbs(values);
  return (
    <>
      {values.map((v, r) => (
        <At key={r} x={AVG_X} y={wideMid(r) - 7} w={14} h={14} dim={!lit(r)}>
          <span className="mb-avg" role="img" aria-label={`Average ${num(v)}`} title={num(v)} style={{ background: css(colorOf(v / top, 'signed', dark)) }} />
        </At>
      ))}
    </>
  );
}
