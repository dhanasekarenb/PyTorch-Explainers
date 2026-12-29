import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { conv1Map } from '../../engine/conv';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, colorOf, css, maxAbs, num, pct, reducedMotion, usePack, useTheme } from '../../ui';
import { ClassCard, ConvCard, MODULE_CARD, ModuleCard, PoolCard, ReluCard, SecondCard, ThirdCard, type Tab } from './Cards';
import { AFTER, BRANCHES, LANE, POOL, ROWS, buildNet, lanes, poolSide, saving, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG_X, BOTTOM, CENTER, H, INPUT_X, OUT_X, POOL_W, S, S1, TOP, W, evenMid, evenY, inputY, layout, midY, rowY } from './layout';
import './googlenet.css';

type First = 'relu1' | 'pool1' | 'conv2' | 'conv3' | 'pool2';
type View =
  | { at: 'home' }
  | { at: 'conv1'; row: number; color: number }
  | { at: First; row: number }
  | { at: 'module'; index: number; row: number; tab: Tab }
  | { at: 'after'; index: number; row: number }
  | { at: 'class'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; cut?: Cut }> = [
  { view: { at: 'home' }, open: 0, title: 'This is all of GoogLeNet', text: 'A photo goes in on the left and the answer comes out on the right. In between are nine inception modules, from 3a to 5b. One is drawn wide, the others thin. Click a name to open another one.' },
  { view: { at: 'conv1', row: 2, color: 0 }, open: 0, title: 'It starts with filters', text: 'A 7×7 filter slides over the photo. At each place 49 pixels are multiplied by 49 weights and added up. Two more convolutions and two poolings follow before the first module.' },
  { view: { at: 'home' }, open: 0, title: 'The big idea: four at once', text: 'How big should a filter be? GoogLeNet does not choose. Each module sends the same maps into four branches: 1×1, 3×3, “5×5” and pooling. Then it joins all results. Each branch has its own colour.' },
  { view: { at: 'module', index: 0, row: 4, tab: 'last' }, open: 0, title: 'A bigger look: 3×3', text: 'A 1×1 filter sees one spot. A 3×3 filter also sees the eight neighbours, so it can find edges and patterns. These are the real numbers behind one cell.' },
  { view: { at: 'module', index: 1, row: 3, tab: 'first' }, open: 1, title: 'Make it small first', text: 'Big filters over many maps cost a lot. So a 1×1 convolution first turns 256 maps into 128. The bars show how many multiplications that saves in this branch.' },
  { view: { at: 'module', index: 0, row: 6, tab: 'last' }, open: 0, title: 'A 5×5 that is really 3×3', text: 'The paper has 5×5 filters in this branch. PyTorch’s model has 3×3 filters, and this page shows what the model really does.' },
  { view: { at: 'module', index: 0, row: 0, tab: 'join' }, open: 0, title: 'Join the four branches', text: 'All branches keep the width and height, so their maps can be put in one pile: 64 + 128 + 32 + 32 = 256. Nothing is mixed. The next module can read every map.' },
  { view: { at: 'home' }, open: 4, title: 'Split and join, nine times', text: 'The coloured bars between the modules show the pile. It grows from 256 maps after 3a to 1,024 after 5b. Thicker lines carry more maps. Two poolings make the maps smaller on the way.' },
  { view: { at: 'module', index: 4, row: 0, tab: 'off' }, cut: { module: 4, branch: 0 }, open: 4, left: true, title: 'Switch a branch off', text: 'Here the 1×1 branch of 4c is set to 0. For the coffee photo the answer breaks. Now try “5×5”: the answer stays. Each cell of the table is one real run. Click any of them.' },
  { view: { at: 'class', index: 0 }, open: 8, left: true, title: 'From maps to an answer', text: 'Each of the last 1,024 maps is averaged to one number. Every class weighs these numbers in its own way. Softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('googlenet/model');
  return model.pack ? <GoogLeNet model={model.pack} /> : <>{model.gate}</>;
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
  const { pack } = usePack<PhotoMeta>(`googlenet/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

function GoogLeNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos, modules } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { pack, gate } = usePack<PhotoMeta>(`googlenet/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(0);
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="GoogLeNet Explainer"
      tagline="See how four kinds of filter work side by side"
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
          <div className="gn-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="gn-cut" role="status">
            {cut ? (
              <>
                <span>
                  Module {modules[cut.module].name} runs without its <strong>{BRANCHES[cut.branch]}</strong> branch
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                  Switch back on
                </button>
              </>
            ) : (
              <span className="xp-muted">Click a thin module to open it. Click a picture to see how it was made</span>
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
/** Every line from one column to the next. */
const Fan = memo(function Fan({ x1, x2, from, to, row, off }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});
const EVEN = ALL.map(evenMid);
const MIDS = ALL.map(midY);

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const step = Math.max(1, Math.floor(maps.reduce((t, m) => t + m.length, 0) / 20000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) if (m[i]) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.97)] || 1;
}

function Scale({ x, w, limit }: { x: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={786} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="gn-scale">
        <span>{num(-limit, 1)}</span>
        <span>{num(limit, 1)}</span>
      </div>
    </At>
  );
}

/** Height of the joined pile on the board: one map is this many pixels. */
const PILE = 0.16;
const thick = (maps: number) => Math.max(1, maps / 58);

/** The joined maps between two modules, one colour per branch. */
function Pile({ x, out, label, dim, gone, onOpen }: { x: number; out: number[]; label: string; dim: boolean; gone?: number; onOpen: () => void }) {
  const h = out.reduce((t, v) => t + v, 0) * PILE;
  return (
    <At x={x - 9} y={CENTER - h / 2} w={18} h={h} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="gn-bar" aria-label={label} title={label} onClick={onOpen}>
        {out.map((c, j) => (
          <i key={j} style={{ height: c * PILE, background: `var(--gn-${j})`, opacity: gone === j ? 0.2 : 1 }} />
        ))}
      </button>
    </At>
  );
}
/** Where a branch sits in the pile. */
const slot = (out: number[], j: number) => CENTER + PILE * (out.slice(0, j).reduce((t, v) => t + v, 0) + out[j] / 2 - out.reduce((t, v) => t + v, 0) / 2);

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
  const conv = view.at === 'conv1' ? view : null;
  const mod = view.at === 'module' ? view : null;
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const at = useMemo(() => layout(open, !!conv), [open, !!conv]); // eslint-disable-line react-hooks/exhaustive-deps
  const [cx, rx, p1x, c2x, c3x, p2x] = at.first;

  const openModule = (k: number) => {
    setOpen(k);
    setView({ at: 'home' });
  };
  const openCard = (index: number, row: number, tab: Tab) => {
    setOpen(index);
    setView({ at: 'module', index, row, tab });
  };

  const limits = useMemo(
    () => ({
      conv1: Math.max(...net.conv1.map(maxAbs)) * 0.7,
      relu1: strong(net.relu1),
      conv2: strong(net.conv2),
      conv3: strong(net.conv3),
      modules: net.modules.map((b) => ({ out: strong(b.maps), mid: strong(b.middle.filter((a) => a !== null)) })),
      average: maxAbs(net.average),
    }),
    [net],
  );
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);
  const averages = useMemo(() => net.average.map((v) => Float32Array.of(v)), [net]);
  const parts = useMemo(() => {
    if (!conv) return null;
    return [0, 1, 2].map((c) => {
      const only = new Float32Array(net.input.length);
      only.set(net.input.subarray(c * 224 * 224, (c + 1) * 224 * 224), c * 224 * 224);
      return conv1Map(only, 224, net.weight, m.filters[conv.row]);
    });
  }, [conv?.row, net, m]); // eslint-disable-line react-hooks/exhaustive-deps
  const partTop = parts ? Math.max(...parts.map(maxAbs)) : 1;

  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  /** Which of the first columns stay bright. */
  const seen = (col: 'input' | 'conv1' | First, row = 0) => {
    if (home) return true;
    if (view.at === 'conv1') return col === 'input' || (col === 'conv1' && row === view.row);
    if (view.at === 'relu1') return row === view.row && (col === 'conv1' || col === 'relu1');
    if (view.at === 'pool1') return row === view.row && (col === 'relu1' || col === 'pool1');
    if (view.at === 'conv2') return col === 'pool1' || (col === 'conv2' && row === view.row);
    if (view.at === 'conv3') return col === 'conv2' || (col === 'conv3' && row === view.row);
    if (view.at === 'pool2') return row === view.row && (col === 'conv3' || col === 'pool2');
    return !!mod && mod.index === 0 && col === 'pool2' && mod.tab !== 'join' && mod.tab !== 'off';
  };
  /** Which rows of a module stay bright. The two step tabs are about one branch, the others about the whole module. */
  const bright = (k: number, row: number) => {
    if (home) return true;
    if (view.at === 'after') return k === view.index && row === view.row;
    if (view.at === 'class') return k === 8;
    if (!mod || k !== mod.index) return false;
    return mod.tab === 'join' || mod.tab === 'off' || LANE[row] === LANE[mod.row];
  };
  const pileSeen = (k: number) => home || (!!mod && (k === mod.index || k === mod.index - 1)) || (view.at === 'after' && k === view.index) || (view.at === 'class' && k === 8);
  const gone = (k: number, row: number) => cut?.module === k && cut.branch === LANE[row];

  // On a screen that shows only part of the board, bring the open module into view. Cards do this for themselves.
  const board = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: open === 0 ? 0 : ((at.modules[open].x0 - 60) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const { classes } = photo.meta;
  const run = cut ? photo.meta.off[cut.module][cut.branch] : null;
  const probs = run ? run.probs : photo.meta.probs;
  const cardAt = (left: number, right: number, w: number) => (right + 20 + w < W - 8 ? right + 20 : Math.max(8, left - w - 20));
  const cardY = (row: number) => Math.min(400, Math.max(90, evenMid(row) - 170));
  const straight = (col: First, from: number, to: number) =>
    ALL.map((r) => <Wire key={`${col}${r}`} d={`M${from + S1} ${EVEN[r]}H${to}`} state={view.at === col && view.row === r ? 'on' : home ? (overRow(col) === r ? 'on' : 'idle') : 'off'} />);
  const columns: Array<{ col: 'conv1' | First; name: string; size?: string; maps: Float32Array[]; side: number; limit: number; x: number; title: (r: number) => string }> = [
    { col: 'conv1', name: 'conv1', size: '(112, 112, 64)', maps: net.conv1, side: 112, limit: limits.conv1, x: cx, title: (r) => `First convolution, filter ${m.filters[r]}` },
    { col: 'relu1', name: 'relu', maps: net.relu1, side: 112, limit: limits.relu1, x: rx, title: (r) => `Rescale and ReLU, map ${m.filters[r]}` },
    { col: 'pool1', name: 'pool', size: '(56, 56, 64)', maps: net.pool1, side: 56, limit: limits.relu1, x: p1x, title: (r) => `Max pooling, map ${m.filters[r]}` },
    { col: 'conv2', name: '1×1', size: '(56, 56, 64)', maps: net.conv2, side: 56, limit: limits.conv2, x: c2x, title: (r) => `1×1 convolution, map ${m.second[r]}` },
    { col: 'conv3', name: '3×3', size: '(56, 56, 192)', maps: net.conv3, side: 56, limit: limits.conv3, x: c3x, title: (r) => `3×3 convolution, map ${m.third[r]}` },
    { col: 'pool2', name: 'pool', size: '(28, 28, 192)', maps: net.pool2, side: 28, limit: limits.conv3, x: p2x, title: (r) => `Max pooling, map ${m.third[r]}` },
  ];

  return (
    <Stage width={W} height={H} label="GoogLeNet, from photo to answer" onBack={back}>
      <div className="gn-board" ref={board}>
        <Wires width={W} height={H}>
          {!conv && <Fan x1={INPUT_X + 40} x2={cx} from={[0, 1, 2].map((c) => inputY(c) + 20)} to={EVEN} row={overRow('conv1')} off={!home} />}
          {conv &&
            [0, 1, 2].map((c) => (
              <g key={c}>
                <Wire d={`M${INPUT_X + 40} ${inputY(c) + 20}H160`} state="on" flow />
                <Wire d={curve(200, inputY(c) + 20, 258, evenMid(conv.row))} state="on" flow />
              </g>
            ))}
          {conv && <Wire d={`M280 ${evenMid(conv.row)}H${cx}`} state="on" flow />}
          {straight('relu1', cx, rx)}
          {straight('pool1', rx, p1x)}
          <Fan x1={p1x + S1} x2={c2x} from={EVEN} to={EVEN} row={view.at === 'conv2' ? view.row : overRow('conv2')} off={!home} />
          <Fan x1={c2x + S1} x2={c3x} from={EVEN} to={EVEN} row={view.at === 'conv3' ? view.row : overRow('conv3')} off={!home} />
          {straight('pool2', c3x, p2x)}
          {ALL.map((r) => (
            <Wire key={r} d={curve(p2x + S1, EVEN[r], at.from, CENTER)} state={home ? 'idle' : seen('pool2') ? 'idle' : 'off'} />
          ))}

          {net.modules.map((b, k) => {
            const g = at.modules[k];
            return (
              <g key={k}>
                {ALL.map((r) => {
                  const j = LANE[r];
                  const color = `var(--gn-${j})`;
                  const faint = !bright(k, r) || undefined;
                  const n = lanes(j).length;
                  const hasMid = g.wide && j > 0;
                  return (
                    <g key={r} className="gn-flow" data-faint={faint} style={{ stroke: color }}>
                      <path d={g.wide ? `${curve(g.x0, CENTER, g.mid, MIDS[r])}${hasMid ? '' : `H${g.out}`}` : curve(g.x0, CENTER, g.out, MIDS[r])} strokeWidth={g.wide ? 1.6 : 1.1} opacity={0.75} />
                      {hasMid && lanes(j).map((q) => <path key={q} d={curve(g.mid + S, MIDS[r], g.out, MIDS[q])} strokeWidth={q === r ? 2 : 1} opacity={q === r ? 0.9 : 0.45} />)}
                      <path d={curve(g.out + g.size, MIDS[r], g.x1 - 4, slot(b.out, j))} strokeWidth={thick(b.out[j] / n)} data-off={gone(k, r) || undefined} />
                    </g>
                  );
                })}
                {AFTER[k] && (
                  <g className="gn-soft" data-faint={(!home && !(view.at === 'after' && view.index === k)) || undefined}>
                    <Wire d={`M${g.x1 + 5} ${CENTER}H${g.x1 + POOL_W}`} state="on" />
                  </g>
                )}
              </g>
            );
          })}
          <g className="gn-soft" data-faint={!home || undefined}>
            {[2, 5].map((k) => (
              <path key={k} d={`M${at.modules[k].x1} ${CENTER + 52}V758`} />
            ))}
          </g>
          {ALL.map((r) => (
            <g key={r} className="gn-flow" data-faint={(!home && view.at !== 'class') || undefined} style={{ stroke: `var(--gn-${LANE[r]})` }}>
              <path d={curve(at.modules[8].x1 + 5, slot(m.modules[8].out, LANE[r]), AVG_X, MIDS[r])} strokeWidth={1.1} opacity={0.75} />
            </g>
          ))}
          <Fan x1={AVG_X + 16} x2={OUT_X} from={MIDS} to={EVEN} row={view.at === 'class' ? view.index : overRow('out')} off={!home} />
        </Wires>

        <Label x={INPUT_X + 26} y={inputY(0) - 46} w={96} name="photo" size="(224, 224, 3)" strong={!!conv} dim={!seen('input')} />
        {['Red', 'Green', 'Blue'].map((name, c) => (
          <div key={name}>
            <Neuron x={INPUT_X} y={inputY(c)} size={40} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!seen('input')} active={conv?.color === c} onOpen={conv ? () => setView({ ...conv, color: c }) : undefined} />
            <Label x={INPUT_X + 20} y={inputY(c) + 42} w={60} name={name} dim={!seen('input')} />
          </div>
        ))}

        {conv && parts && (
          <>
            <Label x={180} y={inputY(0) - 46} name="in between" size="(112, 112, 3)" strong />
            {parts.map((map, c) => (
              <Neuron key={c} x={160} y={inputY(c)} size={40} data={map} rows={112} cols={112} limit={partTop} label={`Result for ${['red', 'green', 'blue'][c]}`} active={conv.color === c} onOpen={() => setView({ ...conv, color: c })} />
            ))}
            <At x={258} y={evenMid(conv.row) - 11}>
              <span className="gn-dot">+</span>
            </At>
            <Note x={96} y={inputY(2) + 60} w={190} align="center">
              Add up the three results. Click one to see its sum.
            </Note>
          </>
        )}

        {columns.map(({ col, name, size, maps, side, limit, x, title }, i) => (
          <div key={col}>
            <Label x={x + S1 / 2} y={BOTTOM + (i % 2 ? 40 : 8)} w={84} name={name} size={size} strong={view.at === col} dim={!ALL.some((r) => seen(col, r))} />
            {maps.map((map, r) => (
              <Neuron key={r} x={x} y={evenY(r)} size={S1} data={map} rows={side} cols={side} limit={limit} label={title(r)} dim={!seen(col, r)} active={view.at === col && view.row === r} onOver={hover(`${col}:${r}`)} onOpen={() => setView(col === 'conv1' ? { at: 'conv1', row: r, color: 0 } : { at: col, row: r })} />
            ))}
          </div>
        ))}

        {net.modules.map((b, k) => {
          const g = at.modules[k];
          const center = (g.x0 + g.x1) / 2;
          const mine = !home && ((mod && mod.index === k) || (view.at === 'class' && k === 8));
          return (
            <div key={k}>
              <Label x={center} y={14} w={g.wide ? 300 : 58} name={g.wide ? `Module ${b.name}` : b.name} size={g.wide ? `${b.in} maps in, ${b.total.toLocaleString('en')} out, each ${b.side} × ${b.side}` : undefined} strong={g.wide} dim={!home && !mine} onClick={() => openModule(k)} />
              <Label x={center} y={BOTTOM + 8} w={g.wide ? 200 : 62} name={b.total.toLocaleString('en')} size={g.wide ? `${b.out.join(' + ')} maps` : 'maps'} dim={!home && !mine} />
              {g.wide &&
                BRANCHES.map((name, j) => {
                  const r = lanes(j)[0];
                  const way = [`${b.in} → ${b.out[0]} maps`, `${b.in} → ${b.mid[0]} → ${b.out[1]} maps`, `${b.in} → ${b.mid[1]} → ${b.out[2]} maps`, `${b.in} → ${b.in} → ${b.out[3]} maps`][j];
                  return (
                    <div key={name}>
                      <At x={g.mid} y={rowY(r) - 24} className="gn-lane" dim={!bright(k, r)}>
                        <i style={{ background: `var(--gn-${j})` }} />
                        <b>{name}</b> {way}
                      </At>
                      <At x={g.mid + S + 26} y={midY(r + (n(j) > 2 ? 1 : 0)) + (n(j) > 2 ? 0 : 25) - 10} w={46} className="gn-step" dim={!bright(k, r)}>
                        {['1×1', '3×3', '3×3', '1×1'][j]}
                      </At>
                    </div>
                  );
                })}
              {g.wide &&
                b.middle.map(
                  (map, r) =>
                    map && (
                      <Neuron key={r} x={g.mid} y={rowY(r)} size={S} data={map} rows={b.side} cols={b.side} limit={LANE[r] === 3 ? strongOf(limits, k) : limits.modules[k].mid} label={LANE[r] === 3 ? `Module ${b.name}, pooled input map ${b.one[r].maps[0]}` : `Module ${b.name}, ${BRANCHES[LANE[r]]} branch, middle map ${b.three[r]!.map} after the 1×1`} dim={!bright(k, r)} active={mod?.row === r && mod.tab === 'first'} onOpen={() => openCard(k, r, 'first')} />
                    ),
                )}
              {b.maps.map((map, r) => {
                const j = LANE[r];
                const name = `Module ${b.name}, ${BRANCHES[j]} branch, map ${m.channels[k][j][r - lanes(j)[0]]}`;
                return <Neuron key={r} x={g.out} y={rowY(r) + (S - g.size) / 2} size={g.size} data={map} rows={b.side} cols={b.side} limit={limits.modules[k].out} label={g.wide ? name : `${name}. Open module ${b.name}`} dim={!bright(k, r) || gone(k, r)} active={mod?.index === k && mod.row === r && mod.tab === 'last'} onOpen={() => (g.wide ? openCard(k, r, 'last') : openModule(k))} />;
              })}
              {cut?.module === k && <At x={g.out - 5} y={rowY(lanes(cut.branch)[0]) - 4} w={g.size + 10} h={rowY(lanes(cut.branch).at(-1)!) - rowY(lanes(cut.branch)[0]) + S + 8} className="gn-gone" dim={!home && !mine} />}
              <Pile x={g.x1} out={b.out} label={`Module ${b.name} joins ${b.out.join(' + ')} = ${b.total} maps`} dim={!pileSeen(k)} gone={cut?.module === k ? cut.branch : undefined} onOpen={() => openCard(k, 0, 'join')} />
              {AFTER[k] && (
                <>
                  <Neuron x={g.x1 + POOL_W / 2 - 13} y={CENTER - 13} size={26} data={net.after[k][3]} rows={poolSide(b.side, AFTER[k])} cols={poolSide(b.side, AFTER[k])} limit={limits.modules[k].out} label={`Max pooling after module ${b.name}`} dim={!home && !(view.at === 'after' && view.index === k)} active={view.at === 'after' && view.index === k} onOpen={() => setView({ at: 'after', index: k, row: 3 })} />
                  <Label x={g.x1 + POOL_W / 2} y={CENTER + 18} w={50} name="pool" size={`to ${poolSide(b.side, AFTER[k])}`} dim={!home && !(view.at === 'after' && view.index === k)} />
                </>
              )}
            </div>
          );
        })}
        {[2, 5].map((k) => (
          <At key={k} x={at.modules[k].x1 - 48} y={758} w={96} className="gn-helper" dim={!home}>
            helper answer, only in training
          </At>
        ))}

        <Label x={AVG_X + 8} y={BOTTOM + 8} w={70} name="average" size="(1,024)" strong={view.at === 'class'} dim={!home && view.at !== 'class'} />
        {averages.map((v, r) => (
          <Neuron key={r} x={AVG_X} y={midY(r) - 8} size={16} data={v} rows={1} cols={1} limit={limits.average} label={`Average of map ${r + 1} of the ten drawn: ${num(v[0], 3)}`} dim={!home && view.at !== 'class'} onOpen={() => setView({ at: 'class', index: 0 })} />
        ))}

        <Label x={OUT_X + 50} y={TOP - 46} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!home && view.at !== 'class' && mod?.tab !== 'off'} />
        {classes.map((c, j) => (
          <At key={c} x={OUT_X + 5} y={evenMid(j) - 19} w={W - OUT_X - 9} dim={!home && view.at !== 'class' && mod?.tab !== 'off'}>
            <button type="button" data-nav="" tabIndex={-1} className="gn-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} aria-label={`${m.names[c]}, ${pct(probs[j])}`}>
              <span>
                {m.names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
              </span>
              <i style={{ width: 100, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
            </button>
          </At>
        ))}
        {run && run.best[0] !== classes[0] && (
          <At x={OUT_X + 5} y={BOTTOM + 12} w={W - OUT_X - 9} className="gn-now">
            Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
          </At>
        )}

        {home && (
          <>
            <Scale x={cx} w={118} limit={limits.conv1} />
            <Scale x={at.modules[open].x0 + 96} w={180} limit={limits.modules[open].out} />
          </>
        )}

        {conv && parts && <ConvCard x={p1x + 60} y={Math.min(330, cardY(conv.row))} {...{ net, model, parts }} row={conv.row} color={conv.color} onClose={back} />}
        {view.at === 'relu1' && <ReluCard x={rx + S1 + 20} y={cardY(view.row)} net={net} model={model} row={view.row} onClose={back} />}
        {view.at === 'pool1' && <PoolCard x={p1x + S1 + 20} y={cardY(view.row)} title={`Max pooling, map ${m.filters[view.row]}`} map={net.relu1[view.row]} side={112} out={net.pool1[view.row]} kind={POOL} onClose={back} />}
        {view.at === 'conv2' && <SecondCard x={c2x + S1 + 20} y={cardY(view.row)} net={net} model={model} row={view.row} onClose={back} />}
        {view.at === 'conv3' && <ThirdCard x={c3x + S1 + 20} y={cardY(view.row)} net={net} model={model} row={view.row} onClose={back} />}
        {view.at === 'pool2' && <PoolCard x={p2x + S1 + 20} y={cardY(view.row)} title={`Max pooling, map ${m.third[view.row]}`} map={net.conv3[view.row]} side={56} out={net.pool2[view.row]} kind={POOL} onClose={back} />}
        {view.at === 'after' && <PoolCard x={cardAt(at.modules[view.index].x0, at.modules[view.index].x1 + POOL_W, 560)} y={230} title={`Max pooling after ${m.modules[view.index].name}`} map={net.modules[view.index].maps[view.row]} side={m.modules[view.index].side} out={net.after[view.index][view.row]} kind={AFTER[view.index]} onClose={back} />}
        {mod && (
          <ModuleCard
            x={cardAt(at.modules[mod.index].x0, at.modules[mod.index].x1, MODULE_CARD)}
            y={100}
            {...{ model, photo, net, cut }}
            index={mod.index}
            row={mod.row}
            tab={mod.tab}
            onTab={(tab) => setView({ ...mod, tab })}
            onCut={(c) => {
              setCut(c);
              // The table can switch off a branch of any module: open that one.
              if (c && c.module !== mod.index) openCard(c.module, mod.row, 'off');
            }}
            onClose={back}
          />
        )}
        {view.at === 'class' && <ClassCard x={at.modules[8].x0 - 540} y={64} model={model} photo={photo} index={view.index} cut={!!cut} onClose={back} />}
      </div>
    </Stage>
  );
}
const n = (j: number) => lanes(j).length;
/** Pooled inputs of a module are maps of the module before it, so they are painted on the same scale. */
const strongOf = (limits: { conv3: number; modules: Array<{ out: number }> }, k: number) => (k === 0 ? limits.conv3 : limits.modules[k - 1].out);

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { compare, modules, stay, photos } = model.meta;
  const [goog, alex] = compare;
  const millions = (v: number) => (v < 1e9 ? `${(v / 1e6).toFixed(1)} million` : `${(v / 1e9).toFixed(1)} billion`);
  const kept = BRANCHES.map((_, j) => stay.reduce((t, s) => t + s[j], 0));
  const runs = stay.length * photos.length;
  const work = modules.flatMap((b) => ([1, 2] as const).map((j) => saving(b, j)));
  const straight = work.reduce((t, s) => t + s.straight, 0);
  const small = work.reduce((t, s) => t + s.reduce + s.filter, 0);
  return (
    <>
      <h2>What is GoogLeNet?</h2>
      <div className="gn-intro">
        {photo && (
          <div className="gn-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          GoogLeNet is a network that names what is in a picture. It is built from nine inception modules. Each module looks at its input in four
          ways at the same time and joins what it finds.
        </p>
        <p>
          Christian Szegedy and colleagues, most of them at Google, presented it in 2014 in the paper “Going Deeper with Convolutions”. It won the
          classification task of that year's ImageNet competition. VGG came second. The name is a nod to LeNet, an early network by Yann LeCun.
        </p>
      </div>
      <h2>Why several filter sizes side by side?</h2>
      <p>
        The same thing can be small in one photo and large in another. A small filter sees fine detail, a larger one sees more of the picture at
        once. Choosing one size for each layer is hard. An inception module has several sizes, and training decides how much to use each of them.
      </p>
      <p>
        This has a price: large filters on many maps need many multiplications. So a 1×1 convolution first makes fewer maps. Over all nine
        modules, the two branches with a 3×3 filter need {millions(small)} multiplications per photo. Without the 1×1 in front they would
        need {millions(straight)}.
      </p>
      <h2>The 5×5 that is a 3×3</h2>
      <p>
        In the paper, the third branch uses 5×5 filters. The model in PyTorch's torchvision library uses 3×3 filters there. Its source code
        calls this a known bug. It stays, because the published weights were made for 3×3 filters and would not fit anything else. This page
        writes “5×5” in quotation marks and shows the 3×3 sums that the model really does.
      </p>
      <p>
        Two more things differ from the paper. Torchvision adds batch norm after every convolution, an idea that was published in 2015. And the last of
        the four poolings between layers uses a 2×2 window instead of 3×3.
      </p>
      <h2>Helper classifiers</h2>
      <p>
        In 2014 deep networks were hard to train, because the signal that corrects the weights gets weak on its way back to the first layers.
        The authors attached two small extra classifiers in the middle, after 4a and 4d. During training their errors counted too, with less
        weight. When the network is used they are thrown away. They are not run here, and torchvision has no trained weights for them. One
        year later <a href="/resnet/">ResNet</a> made much deeper networks trainable with shortcuts.
      </p>
      <h2>Next to AlexNet</h2>
      <div className="gn-scroll">
        <table className="gn-facts">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Year</th>
              <th scope="col">Weights</th>
              <th scope="col">In fully connected layers</th>
              <th scope="col">Right first time</th>
              <th scope="col">Right in five</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.name}</th>
                <td>{c.year}</td>
                <td>{millions(c.params)}</td>
                <td>{millions(c.full)}</td>
                <td>{c.top1.toFixed(1)}%</td>
                <td>{c.top5.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Measured on ImageNet validation photos, as published with torchvision's weights. “Right in five” means the correct answer was among the
        five best guesses.
      </p>
      <p>
        GoogLeNet has {Math.round(alex.params / goog.params)} times fewer weights than <a href="/alexnet/">AlexNet</a> and is right more often. AlexNet keeps most of its weights in
        three large layers at the end. GoogLeNet averages each map to one number instead and needs only one such layer. It does more
        multiplications, though: {goog.ops.toFixed(1)} billion per photo against {alex.ops.toFixed(1)} billion.
      </p>
      <h2>Can it miss a branch?</h2>
      <p>
        We switched off every branch of every module, one at a time, for all five photos. That makes {runs} runs per kind of branch. The best
        answer stayed the same in {kept[0]} runs without a 1×1 branch, {kept[1]} without a 3×3 branch, {kept[2]} without a “5×5” branch and{' '}
        {kept[3]} without a pool branch.
      </p>
      <p>
        So this model leans most on its plain 1×1 branches, above all in the early modules, and often hardly notices when a “5×5” branch is missing. That
        branch is also one of the smallest. Five photos are few, and this only shows what the finished network relies on. It does not show how
        good a network would be that was trained without that branch.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click the name of a thin module to open it, and click a picture to see how it was made. Click a coloured bar to
        see how branches are joined. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow
        keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />. The branches have
        colours of their own.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's GoogLeNet with its ImageNet weights. Your browser calculates the first convolution and the poolings. The other
        maps, the sums in the cards and all runs with a branch switched off were saved from PyTorch, because the full model is too big to load
        here. So you can explore these five photos, but not add your own. The model is not always right: for the flower and the rocket its best
        guess is wrong.
      </p>
    </>
  );
}
