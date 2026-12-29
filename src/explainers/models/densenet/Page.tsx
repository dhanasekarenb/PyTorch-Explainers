import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, colorOf, css, maxAbs, num, pct, reducedMotion, usePack, useTheme } from '../../ui';
import { ConvCard, PoolCard, ReluCard } from '../resnet/Cards';
import type { ModelMeta as FirstMeta, Net as FirstNet } from '../resnet/data';
import '../resnet/resnet.css';
import { conv1Map } from '../../engine/conv';
import { ClassCard, LAYER_CARD, LayerCard, TransitionCard, type Tab } from './Cards';
import { ROWS, buildNet, joined, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import { BARS, BOTTOM, GAP, H, INPUT_X, OUT_X, S, TOP, W, arc, layout, midY, rowY, type Col } from './layout';
import './densenet.css';

type View =
  | { at: 'home'; show?: [block: number, node: number] }
  | { at: 'conv'; row: number; color: number }
  | { at: 'relu'; row: number }
  | { at: 'pool'; row: number }
  | { at: 'layer'; block: number; layer: number; row: number; tab: Tab }
  | { at: 'trans'; block: number; row: number }
  | { at: 'class'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; cut?: Cut }> = [
  { view: { at: 'home' }, open: 0, title: 'This is all of DenseNet-121', text: 'A photo goes in on the left and the answer comes out on the right. In between are four dense blocks with 58 layers. One block is drawn wide, the others are drawn thin. Blue is positive, red is negative.' },
  { view: { at: 'conv', row: 0, color: 0 }, open: 0, title: 'It starts like ResNet', text: 'Filters slide over the photo and make 64 maps. Negative values become 0, and max pooling makes the maps smaller. Then the first dense block begins.' },
  { view: { at: 'home', show: [0, 5] }, open: 0, title: 'The big idea: read everything', text: 'Look at the bold links. Layer 5 reads the maps that entered the block and the new maps of layers 1, 2, 3 and 4. Every layer does this. Point at any layer to see its links.' },
  { view: { at: 'layer', block: 0, layer: 4, row: 2, tab: 'sum' }, open: 0, title: 'How a layer makes a new map', text: 'All earlier maps are joined. A 1×1 convolution weighs them, and each bar shows what one source adds. Then a 3×3 convolution makes the new map.' },
  { view: { at: 'layer', block: 0, layer: 4, row: 2, tab: 'join' }, open: 0, title: 'Joining is not adding', text: 'ResNet adds new values to old ones, so they are mixed. DenseNet puts the new map next to the old ones. Nothing is changed or lost, and later layers can still read each map.' },
  { view: { at: 'home' }, open: 2, title: 'The pile grows', text: 'Block 3 has 24 layers. The bars below count the joined maps: 256 come in, each layer adds 32, and 1,024 go out. Click the name of a block to open it wide.' },
  { view: { at: 'trans', block: 1, row: 1 }, open: 1, title: 'A transition makes it small again', text: 'Between two blocks, a 1×1 convolution halves the number of maps. Then every 2 by 2 cells are averaged into one, so the maps get smaller too.' },
  { view: { at: 'layer', block: 1, layer: 3, row: 0, tab: 'off' }, cut: { block: 1, layer: 3, mode: 'one' }, open: 1, left: true, title: 'Take one layer out', text: 'Here the 32 new maps of layer 4 are 0 for everything after it. The coffee answer hardly changes, because later layers still read all other maps. A cross marks a layer that changes the answer. The rocket, where the network is unsure, has many more.' },
  { view: { at: 'layer', block: 1, layer: 3, row: 0, tab: 'off' }, cut: { block: 1, layer: 3, mode: 'rest' }, open: 1, left: true, title: 'Now take out many', text: 'This time layer 4 and all later layers of the block are 0. Far more runs now end in another answer. A network that is sure can often miss one layer, but not a long row of them. PyTorch really ran every case.' },
  { view: { at: 'class', index: 0 }, open: 3, left: true, title: 'From maps to an answer', text: 'The last 1,024 maps are averaged. Each class weighs them in its own way, and softmax turns the scores into shares that add up to 100%. The table shows which layer made each map.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('densenet/model');
  return model.pack ? <DenseNet model={model.pack} /> : <>{model.gate}</>;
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
function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`densenet/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

function DenseNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos, dense } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { pack, gate } = usePack<PhotoMeta>(`densenet/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(0);
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="DenseNet Explainer"
      tagline="See how every layer reads all the layers before it"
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
          <div className="dn-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="dn-cut" role="status">
            {cut ? (
              <>
                <span>
                  Block {cut.block + 1} runs without{' '}
                  <strong>
                    {cut.mode === 'one' || cut.layer === dense[cut.block].layers - 1 ? `layer ${cut.layer + 1}` : `layers ${cut.layer + 1} to ${dense[cut.block].layers}`}
                  </strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                  Switch back on
                </button>
              </>
            ) : (
              <span className="xp-muted">Point at a layer to see its links. Click a picture to see how it was made</span>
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

const ALL = Array.from({ length: ROWS }, (_, r) => r);
const Fan = memo(function Fan({ x1, x2, from, row, off }: { x1: number; x2: number; from: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => ALL.map((j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, midY(j))} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});

/** Ten maps of one layer in one picture. A thin column shows the middle strip of each map, a wide one the whole map. */
const Strip = memo(function Strip({ maps, side, w, limit }: { maps: Float32Array[]; side: number; w: number; limit: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { dark } = useTheme();
  const thin = w < 14;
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
      const part = thin ? (side * w) / S : side;
      const h = thin ? S : w;
      g.drawImage(one, (side - part) / 2, 0, part, side, 0, (r * GAP + (S - h) / 2) * k, w * k, h * k);
    });
  }, [maps, side, w, limit, dark, thin]);
  return <canvas ref={ref} className="dn-strip" style={{ width: w, height: BOTTOM - TOP }} aria-hidden="true" />;
});

/** One dense layer on the board. Thin: one button that opens its block. Wide: a button per map. */
const Layer = memo(function Layer({ block, layer, col, wide, maps, side, limit, faint, gone, active, onOver, onOpen, onRow }: { block: number; layer: number; col: Col; wide: boolean; maps: Float32Array[]; side: number; limit: number; faint: boolean; gone: boolean; active: number | null; onOver: (key: string | null) => void; onOpen: (block: number, layer: number, row: number) => void; onRow: (block: number, layer: number, row: number) => void }) {
  const name = `Block ${block + 1}, layer ${layer + 1}`;
  const key = `${block}.${layer + 1}`;
  const hover = { onPointerEnter: () => onOver(key), onPointerLeave: () => onOver(null), onFocus: () => onOver(key), onBlur: () => onOver(null) };
  return (
    <>
      <At x={col.x} y={TOP} w={col.w} h={BOTTOM - TOP} dim={faint || active !== null} className={wide ? undefined : 'dn-thin'}>
        <div style={{ opacity: gone ? 0.12 : 1 }}>
          <Strip maps={maps} side={side} w={col.w} limit={limit} />
        </div>
        {gone && <span className="dn-gone" />}
        {/* A thin layer has a button per row too, so the arrow keys can walk through it in a straight line. */}
        {ALL.map((r) => (
          <button
            key={r}
            type="button"
            data-nav=""
            data-cell={`${key}.${r}`}
            tabIndex={-1}
            className="dn-cell"
            style={wide ? { top: r * GAP + (S - col.w) / 2, height: col.w } : { top: r * GAP, height: S }}
            aria-label={wide ? `${name}, map ${r + 1} of the ten drawn` : `${name}. Open block ${block + 1}`}
            title={name}
            onClick={() => (wide ? onRow(block, layer, r) : onOpen(block, layer, r))}
            {...hover}
          />
        ))}
      </At>
      {active !== null && <Neuron x={col.x} y={rowY(active) + (S - col.w) / 2} size={col.w} data={maps[active]} rows={side} cols={side} limit={limit} label={`${name}, open`} active />}
    </>
  );
});

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const all = maps.reduce((t, m) => t + m.length, 0);
  const step = Math.max(1, Math.floor(all / 20000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.985)] || 1;
}

function Scale({ x, w, limit }: { x: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={724} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="dn-scale">
        <span>{num(-limit, 1)}</span>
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
  const [source, setSource] = useState<number | null>(null);
  const home = view.at === 'home';
  const conv = view.at === 'conv' ? view : null;
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const at = useMemo(() => layout(m.dense.map((d) => d.layers), open, !!conv), [m, open, !!conv]); // eslint-disable-line react-hooks/exhaustive-deps
  const [cx, rx, px] = at.conv;
  const first = net.first;

  // Opening a block with the keyboard keeps the focus on the same layer.
  const focusOn = useRef<string | null>(null);
  useEffect(() => {
    if (focusOn.current) document.querySelector<HTMLElement>(`[data-cell="${focusOn.current}"]`)?.focus({ preventScroll: true });
    focusOn.current = null;
  }, [open]);
  const openBlock = useCallback(
    (k: number, layer?: number, row = 0) => {
      if (layer !== undefined) focusOn.current = `${k}.${layer + 1}.${row}`;
      setOpen(k);
      setView({ at: 'home' });
    },
    [setOpen, setView],
  );
  const openRow = useCallback(
    (block: number, layer: number, row: number) => {
      // A card can only switch its own layer, so opening another one switches the network back on.
      if (cut && (cut.block !== block || cut.layer !== layer)) setCut(null);
      setView({ at: 'layer', block, layer, row, tab: 'sum' });
    },
    [setView, cut, setCut],
  );

  const limits = useMemo(
    () => ({
      conv: Math.max(...first.conv.map(maxAbs)) * 0.7,
      relu: Math.max(...first.relu.map(maxAbs)) * 0.7,
      blocks: net.blocks.map((b) => strong(b.news.flat())),
      ends: net.ends.map((e) => strong(e.maps)),
    }),
    [net, first],
  );
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);
  const parts = useMemo(() => {
    if (!conv) return null;
    return [0, 1, 2].map((c) => {
      const only = new Float32Array(first.input.length);
      only.set(first.input.subarray(c * 224 * 224, (c + 1) * 224 * 224), c * 224 * 224);
      return conv1Map(only, 224, first.weight, m.filters[conv.row]);
    });
  }, [conv?.row, first, m]); // eslint-disable-line react-hooks/exhaustive-deps
  const partTop = parts ? Math.max(...parts.map(maxAbs)) : 1;

  /** The takeout tab shows the links that later parts lose, instead of what the layer reads. */
  const losing = view.at === 'layer' && view.tab === 'off' ? view : null;
  /** The part whose links are lit: node 0 is what enters a block, then its layers, then what takes the whole pile. */
  const lit: [number, number] | null =
    losing ? null : view.at === 'layer' ? [view.block, view.layer + 1] : view.at === 'trans' ? [view.block, m.dense[view.block].layers + 1] : home && over?.includes('.') ? (over.split('.').map(Number) as [number, number]) : home ? (view.show ?? null) : null;
  const goneAt = (k: number, i: number) => !!cut && cut.block === k && (cut.mode === 'one' ? i === cut.layer : i >= cut.layer);
  const overRow = (col: string) => (over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  /** Which columns stay bright, row by row for the first three. */
  const seen = (col: 'input' | 'conv' | 'relu' | 'pool' | 'out', row = 0) => {
    if (home) return true;
    if (view.at === 'conv') return col === 'input' || (col === 'conv' && row === view.row);
    if (view.at === 'relu') return row === view.row && (col === 'conv' || col === 'relu');
    if (view.at === 'pool') return row === view.row && (col === 'relu' || col === 'pool');
    return col === 'out' || (col === 'pool' && view.at !== 'class' && view.block === 0);
  };
  const brightNode = (k: number, node: number) => {
    if (home) return true;
    if (view.at === 'class') return k === 3 && node === m.dense[3].layers + 1;
    if (losing) return k === losing.block;
    if (view.at !== 'layer' && view.at !== 'trans') return false;
    return !!lit && k === lit[0] && node < lit[1];
  };

  const idle = useMemo(
    () =>
      at.nodes.map((nodes, k) => {
        const d: string[] = [];
        for (let a = 0; a < nodes.length - 1; a++) if (a === 0 || !goneAt(k, a - 1)) for (let b = a + 1; b < nodes.length; b++) d.push(arc(nodes, a, b));
        return d.join('');
      }),
    [at, cut], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const lost = useMemo(() => {
    if (!losing) return '';
    const nodes = at.nodes[losing.block];
    const d: string[] = [];
    for (let a = 1; a < nodes.length - 1; a++) if (a === losing.layer + 1 || goneAt(losing.block, a - 1)) for (let b = a + 1; b < nodes.length; b++) d.push(arc(nodes, a, b));
    return d.join('');
  }, [at, losing?.block, losing?.layer, cut]); // eslint-disable-line react-hooks/exhaustive-deps

  // On a screen that shows only part of the board, bring the block this is about into view. Cards do this for themselves.
  const board = useRef<HTMLDivElement>(null);
  const show = view.at === 'home' ? view.show : undefined;
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    const k = show?.[0] ?? open;
    stage.scrollTo({ left: k === 0 && !show ? 0 : ((at.nodes[k][0] - 30) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open, show]); // eslint-disable-line react-hooks/exhaustive-deps

  const { classes } = photo.meta;
  const run = cut ? photo.meta.off[cut.mode][cut.block][cut.layer] : null;
  const probs = run ? run.probs : photo.meta.probs;
  const beside = (col: Col, w: number) => (col.x + col.w + 18 + w < OUT_X - 8 ? col.x + col.w + 18 : Math.max(8, col.x - w - 18));
  const barTop = (count: number) => (count / 1024) * BARS.height;
  const totals = m.dense.flatMap((d, k) => {
    const cols = [
      ...(k === 0 ? [{ c: { x: px, w: S }, n: d.in, fresh: 0, show: true }] : []),
      ...at.blocks[k].map((c, i) => ({ c, n: joined(m, k, i + 1), fresh: m.growth, show: k === open })),
      ...(k < 3 ? [{ c: at.ends[k], n: d.end, fresh: 0, show: true }] : [{ c: at.ends[3], n: d.end, fresh: 0, show: true }]),
    ];
    return cols;
  });

  return (
    <Stage width={W} height={H} label="DenseNet-121, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        {!conv && <Fan x1={INPUT_X + 40} x2={cx} from={[0, 1, 2].map((c) => inputY(c) + 20)} row={overRow('conv')} off={!home} />}
        {conv &&
          [0, 1, 2].map((c) => (
            <g key={c}>
              <Wire d={`M${INPUT_X + 40} ${inputY(c) + 20}H170`} state="on" flow />
              <Wire d={curve(214, inputY(c) + 20, 296, midY(conv.row))} state="on" flow />
            </g>
          ))}
        {conv && <Wire d={`M318 ${midY(conv.row)}H${cx}`} state="on" flow />}
        {ALL.map((r) => (
          <g key={r}>
            <Wire d={`M${cx + S} ${midY(r)}H${rx}`} state={view.at === 'relu' && view.row === r ? 'on' : home ? (overRow('relu') === r ? 'on' : 'idle') : 'off'} />
            <Wire d={`M${rx + S} ${midY(r)}H${px}`} state={view.at === 'pool' && view.row === r ? 'on' : home ? (overRow('pool') === r ? 'on' : 'idle') : 'off'} />
          </g>
        ))}
        {idle.map((d, k) => (
          <path key={k} d={d} className="dn-arcs" data-faint={!!lit || !home || undefined} data-near={(lit && lit[0] === k && home) || undefined} />
        ))}
        {lit &&
          Array.from({ length: lit[1] }, (_, a) =>
            a > 0 && goneAt(lit[0], a - 1) ? null : (
              <Wire key={`${lit}-${a}`} d={arc(at.nodes[lit[0]], a, lit[1])} state="on" flow={source === a} width={source === a ? 4 : 2} color={source === a ? 'var(--focus)' : 'var(--ink)'} />
            ),
          )}
        {losing && <path d={lost} className="dn-lost" data-cut={!!cut || undefined} />}
        <Fan x1={at.ends[3].x + S} x2={OUT_X} from={ALL.map(midY)} row={view.at === 'class' ? view.index : home ? overRow('out') : null} off={!home} />
        <g className="dn-bars" data-faint={(!home && view.at !== 'layer' && view.at !== 'trans') || undefined}>
          {totals.map(({ c, n, fresh, show }, i) => (
            <g key={i}>
              <rect x={c.x} width={c.w} y={BARS.base - barTop(n)} height={barTop(n)} />
              {fresh > 0 && <rect className="dn-fresh" x={c.x} width={c.w} y={BARS.base - barTop(n)} height={barTop(fresh)} />}
              {show && (
                <text x={c.x + c.w / 2} y={BARS.base - barTop(n) - 4}>
                  {n}
                </text>
              )}
            </g>
          ))}
        </g>
      </Wires>

      <span ref={board} hidden />
      <Label x={INPUT_X + 24} y={TOP + 24} w={90} name="photo" size="(224, 224, 3)" strong={!!conv} dim={!seen('input')} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={40} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!seen('input')} active={conv?.color === c} onOpen={conv ? () => setView({ ...conv, color: c }) : undefined} />
          <Label x={INPUT_X + 20} y={inputY(c) + 43} w={60} name={name} dim={!seen('input')} />
        </div>
      ))}

      {conv && parts && (
        <>
          <Label x={192} y={TOP + 24} name="in between" size="(112, 112, 3)" strong />
          {parts.map((map, c) => (
            <Neuron key={c} x={172} y={inputY(c)} size={40} data={map} rows={112} cols={112} limit={partTop} label={`Result for ${['red', 'green', 'blue'][c]}`} active={conv.color === c} onOpen={() => setView({ ...conv, color: c })} />
          ))}
          <At x={296} y={midY(conv.row) - 11}>
            <span className="dn-dot">+</span>
          </At>
          <Note x={110} y={BOTTOM + 20} w={190} align="center">
            Add up the three results. Click one to see its sum.
          </Note>
        </>
      )}

      {(
        [
          ['conv', 'conv1', first.conv, 112, limits.conv, cx],
          ['relu', 'relu', first.relu, 112, limits.relu, rx],
          ['pool', 'pool', first.pool, 56, limits.relu, px],
        ] as const
      ).map(([col, name, maps, side, limit, x]) => (
        <div key={col}>
          <Label x={x + S / 2} y={BOTTOM + 4} w={84} name={name} size={col === 'relu' ? undefined : `(${side}, ${side}, 64)`} strong={view.at === col} dim={!ALL.some((r) => seen(col, r))} />
          {maps.map((map, r) => (
            <Neuron
              key={r}
              x={x}
              y={rowY(r)}
              size={S}
              data={map}
              rows={side}
              cols={side}
              limit={limit}
              label={`${name}, filter ${m.filters[r]}`}
              dim={!seen(col, r)}
              active={view.at === col && view.row === r}
              onOver={hover(`${col}:${r}`)}
              onOpen={() => setView(col === 'conv' ? { at: 'conv', row: r, color: 0 } : { at: col, row: r })}
            />
          ))}
        </div>
      ))}

      {net.blocks.map((b, k) => {
        const cols = at.blocks[k];
        const left = cols[0].x;
        const right = cols.at(-1)!.x + cols.at(-1)!.w;
        const wide = k === open;
        const mine = (view.at === 'layer' || view.at === 'trans') && view.block === k;
        const end = at.ends[k];
        const endKey = `${k}.${b.layers + 1}`;
        return (
          <div key={k}>
            <Label x={(left + right) / 2} y={6} w={wide ? 260 : 74} name={`Block ${k + 1}`} size={wide ? `${b.layers} layers, maps of ${b.side} × ${b.side}` : `${b.layers} layers`} strong={wide} dim={!home && !mine} onClick={() => openBlock(k)} />
            {cols.map((c, i) => (
              <Layer
                key={i}
                block={k}
                layer={i}
                col={c}
                wide={wide}
                maps={b.news[i]}
                side={b.side}
                limit={limits.blocks[k]}
                faint={!brightNode(k, i + 1) && !(view.at === 'layer' && view.block === k && view.layer === i)}
                gone={goneAt(k, i)}
                active={view.at === 'layer' && view.block === k && view.layer === i ? view.row : null}
                onOver={setOver}
                onOpen={openBlock}
                onRow={openRow}
              />
            ))}
            {wide &&
              cols.map((c, i) => (
                <At key={i} x={c.x - 6} y={BOTTOM + 4} w={c.w + 12} className="dn-count" dim={!home && !mine}>
                  <span data-on={(lit && lit[0] === k && lit[1] === i + 1) || undefined}>{i + 1}</span>
                </At>
              ))}
            <Label x={end.x + S / 2} y={BOTTOM + 4} w={80} name={k < 3 ? 'transition' : 'last maps'} size={`(${net.ends[k].side}, ${net.ends[k].side}, ${b.end})`} strong={view.at === 'trans' && view.block === k} dim={!home && !(view.at === 'trans' && view.block === k) && !brightNode(k + 1, 0) && !(view.at === 'class' && k === 3)} />
            {net.ends[k].maps.map((map, r) => (
              <Neuron
                key={r}
                x={end.x}
                y={rowY(r)}
                size={S}
                data={map}
                rows={net.ends[k].side}
                cols={net.ends[k].side}
                limit={limits.ends[k]}
                label={`${k < 3 ? `Transition ${k + 1}` : 'Last maps'}, map ${m.ends[k][r]}`}
                dim={!home && !(view.at === 'trans' && view.block === k && view.row === r) && !(k < 3 && brightNode(k + 1, 0)) && !(view.at === 'class' && k === 3)}
                active={view.at === 'trans' && view.block === k && view.row === r}
                onOver={(on) => setOver(on ? endKey : null)}
                onOpen={() => setView(k < 3 ? { at: 'trans', block: k, row: r } : { at: 'class', index: 0 })}
              />
            ))}
          </div>
        );
      })}

      <Label x={OUT_X + 54} y={TOP - 40} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!seen('out')} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 5} y={rowY(j) - 1} w={W - OUT_X - 9} dim={!seen('out')}>
          <button type="button" data-nav="" tabIndex={-1} className="dn-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} aria-label={`${m.names[c]}, ${pct(probs[j])}`}>
            <span>
              {m.names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 104, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== classes[0] && (
        <At x={OUT_X + 5} y={BOTTOM + 14} w={W - OUT_X - 9} className="dn-now">
          Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}

      {!conv && (
        <Note x={10} y={BOTTOM + 48} w={184} align="right">
          The bars count the joined maps. Ten maps per layer are drawn.
        </Note>
      )}
      {home && (
        <>
          <Scale x={cx} w={S * 3 + 12} limit={limits.conv} />
          <Scale x={at.blocks[open][0].x} w={150} limit={limits.blocks[open]} />
        </>
      )}

      {conv && parts && <ConvCard x={px + 70} y={Math.min(330, Math.max(150, midY(conv.row) - 160))} net={first as FirstNet} filter={m.filters[conv.row]} color={conv.color} part={parts[conv.color]} onClose={back} />}
      {view.at === 'relu' && <ReluCard x={rx + S + 24} y={Math.min(380, rowY(view.row))} net={first} row={view.row} model={model as unknown as Pack<FirstMeta>} onClose={back} />}
      {view.at === 'pool' && <PoolCard x={px + S + 24} y={Math.min(380, rowY(view.row))} net={first} row={view.row} onClose={back} />}
      {view.at === 'layer' && (
        <LayerCard
          x={beside(at.blocks[view.block][view.layer], LAYER_CARD)}
          y={TOP + 8}
          {...{ model, photo, net, cut }}
          block={view.block}
          layer={view.layer}
          row={view.row}
          tab={view.tab}
          onTab={(tab) => setView({ ...view, tab })}
          onSource={setSource}
          onCut={setCut}
          onClose={back}
        />
      )}
      {view.at === 'trans' && <TransitionCard x={beside(at.ends[view.block], 600)} y={TOP + 8} net={net} model={model} index={view.block} row={view.row} onClose={back} />}
      {view.at === 'class' && <ClassCard x={at.ends[3].x - 560} y={64} model={model} photo={photo} index={view.index} cut={!!cut} onClose={back} />}
    </Stage>
  );
}
const inputY = (c: number) => midY(1.9 + c * 2.7) - 20;

function Missed({ photo }: { photo: Pack<PhotoMeta> }) {
  const { off, classes } = photo.meta;
  const [one, rest] = [off.one, off.rest].map((m) => m.flat().filter((r) => r.best[0] === classes[0]).length);
  const all = off.one.flat().length;
  return (
    <>
      For the chosen photo the answer stays the same in {one} of {all} runs without one layer, and in {rest} of {all} runs without a layer and the
      rest of its block. Photos the network is unsure about change more easily.
    </>
  );
}

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { compare, sizes, growth, mid } = model.meta;
  const [dense, res] = compare;
  const mb = (n: number) => `${Math.round(n / 1e6)} MB`;
  const read = joined(model.meta, 2, model.meta.dense[2].layers - 1);
  return (
    <>
      <h2>What is DenseNet?</h2>
      {photo && (
        <div className="dn-photo-big">
          <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
          <p className="xp-source">Photo: {credit}</p>
        </div>
      )}
      <p>
        DenseNet is a network that names what is in a picture. Its layers are grouped into dense blocks. Inside a block, every layer reads the
        maps of all layers before it, not only the last one. So an edge found early can be used directly by a layer much later. Gao Huang,
        Zhuang Liu, Laurens van der Maaten and Kilian Weinberger presented it in 2017.
      </p>
      <h2>How it differs from ResNet</h2>
      <p>
        <a href="/resnet/">ResNet</a> adds: the new values are summed with the old ones, and the number of maps stays the same inside a stage.
        DenseNet joins: the new maps are placed next to the old ones, and the pile grows. Adding mixes old and new. Joining keeps both, and
        each later layer chooses by its weights what to read.
      </p>
      <h2>Growth rate</h2>
      <p>
        The number of new maps per layer is called the growth rate. Here it is {growth}. The first block starts with 64 maps and has 6 layers, so
        it ends with 64 + 6 × {growth} = 256. A 1×1 convolution first squeezes the pile to {mid} maps, so the 3×3 convolution stays cheap even
        when the pile is large. Between blocks, a transition halves the number of maps and their width and height.
      </p>
      <h2>Few weights, a lot of memory</h2>
      <p>
        A layer only has to make {growth} new maps, because it can use everything that is already there. That saves weights. The last layer of
        block 3 reads {read} maps with {(read * mid).toLocaleString('en')} weights and makes its new maps with only {(mid * growth * 9).toLocaleString('en')} more.
      </p>
      <p>
        Memory is the price. All maps of a block must be kept, because later layers still read them. In the simple way of running it, each layer
        also makes its own joined copy. During training those copies are kept too, so memory grows much faster than the number of layers.
        PyTorch has a slower mode that saves memory by making the copies again when they are needed.
      </p>
      <div className="dn-scroll">
        <table className="dn-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Kept for training, one photo</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {[dense, res].map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.name}</th>
                <td>{(c.params / 1e6).toFixed(1)} million</td>
                <td>{mb(c.kept)}</td>
                <td>{c.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        “Kept for training” was measured in PyTorch: the values it stores on the way forward so that it can learn from one photo of 224 by 224.
        The weights are not counted. “Right first time” is the share of ImageNet validation photos where the best guess was correct, as published with
        torchvision's first set of weights.
      </p>
      <h2>Can it miss a layer?</h2>
      <p>
        Every layer adds only a little to a big pile, so you might expect that one layer can be missed. {photo && <Missed photo={photo} />} Two layers
        matter for all five photos: the first of block 2 and the second of block 3. This shows what the trained network relies on. It does not show how good a smaller network would be if it
        was trained without those layers.
      </p>
      <h2>Four sizes</h2>
      <div className="dn-scroll">
        <table className="dn-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Layers per block</th>
              <th scope="col">Growth rate</th>
              <th scope="col">Weights</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s.depth}>
                <th scope="row">DenseNet-{s.depth}</th>
                <td>{s.blocks.join(', ')}</td>
                <td>{s.growth}</td>
                <td>{(s.params / 1e6).toFixed(1)} million</td>
                <td>{s.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        The 121 counts layers with weights: the first convolution, two for each of the 58 dense layers, three transitions, and the last layer
        that gives the scores.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Point at a layer to see everything it reads. Click a thin block to open it wide, and click a picture to see how
        it was made. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and
        Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's DenseNet-121 with its ImageNet weights. Your browser calculates the first three layers. The dense layers, the
        sums in the cards and every run with a layer taken out were saved from PyTorch, because the full model is too big to load here. So you
        can explore these five photos, but not add your own. The model is not always right: for the flower and the rocket its best guess is wrong.
      </p>
    </>
  );
}
