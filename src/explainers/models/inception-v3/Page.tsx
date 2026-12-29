import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, colorOf, css, maxAbs, num, pct, reducedMotion, usePack, useTheme } from '../../ui';
import { ClassCard, FirstCard, MODULE_CARD, ModuleCard, PoolCard, StemCard, type Tab } from './Cards';
import { PHOTO, ROLES, ROLE_NAMES, ROWS, STEM, buildNet, opsOf, stepName, swapsOf, weightsOf, type Branch, type BuiltModule, type Cut, type ModelMeta, type Net, type PhotoMeta, type StemCol } from './data';
import { AVG_X, BOTTOM, CENTER, H, OUT_X, PHOTO_W, PHOTO_X, S, S1, STEM_X, TOP, W, evenMid, layout, midY, rowY, stepX } from './layout';
import './inception.css';

type View = { at: 'home' } | { at: 'stem'; col: StemCol; row: number } | { at: 'module'; index: number; row: number; tab: Tab } | { at: 'class'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; cut?: Cut }> = [
  { view: { at: 'home' }, open: 4, title: 'This is all of Inception V3', text: 'A photo goes in on the left and the answer comes out on the right. In between are eleven modules. One is drawn wide, the others thin. Click a name to open another one.' },
  { view: { at: 'stem', col: '1a', row: 1 }, open: 4, title: 'It starts small', text: 'GoogLeNet starts with 7×7 filters. Here even the first layer has 3×3 filters. The card shows all 27 products of one filter at one place. Four more layers and two poolings follow.' },
  { view: { at: 'home' }, open: 0, title: 'Several branches, one pile', text: 'As in GoogLeNet, each module sends its input into several branches and joins what they find. New are the branches themselves. There are five kinds of module, A to E. The letter stands under each name.' },
  { view: { at: 'module', index: 0, row: 5, tab: 'swap' }, open: 0, title: 'Two 3×3 for one 5×5', text: 'The main idea: do not use a big filter when small ones can do the job. A 3×3 after a 3×3 sees 5×5 cells, just like one 5×5. It needs fewer weights.' },
  { view: { at: 'module', index: 4, row: 2, tab: 1 }, open: 4, title: 'A filter that is only a row', text: 'Module 6b goes further. This filter is 1 cell high and 7 wide. It has 7 weights per map, where a 7×7 has 49. Alone it only looks left and right.' },
  { view: { at: 'module', index: 4, row: 2, tab: 2 }, open: 4, title: 'Then a column', text: 'Next comes a filter 7 high and 1 wide. It reads cells that already looked left and right. So each cell of its result depends on 7×7 cells of the input.' },
  { view: { at: 'module', index: 4, row: 2, tab: 'swap' }, open: 4, title: 'Together almost a 7×7', text: 'Multiply the row by the column and you get a 7×7 pattern. The bars count what this saves in the whole branch: about four times fewer weights and multiplications.' },
  { view: { at: 'home' }, open: 3, title: 'Modules that shrink the maps', text: '6a and 7a make the maps about half as wide. Some filters move two cells at a time, and next to them a pooling does the same. All maps get smaller, but the pile grows from 288 to 768.' },
  { view: { at: 'module', index: 9, row: 1, tab: 'swap' }, open: 9, title: 'Row and column side by side', text: 'In the last two modules the maps are only 8 cells wide. Here a 1×3 and a 3×1 do not follow each other. Both read the same maps, and both results go into the pile.' },
  { view: { at: 'module', index: 4, row: 0, tab: 'join' }, open: 4, title: 'Join the branches', text: 'All branches of a module end with maps of the same size. So the maps can be put in one pile: 192 + 192 + 192 + 192 = 768. The next module can read every one of them.' },
  { view: { at: 'module', index: 1, row: 0, tab: 'off' }, cut: { module: 1, role: 0 }, open: 1, left: true, title: 'Switch a branch off', text: 'Here the 1×1 branch of 5c is set to 0, and the answer changes. Each cell of the table is one real run. Click any of them to see what the network says without that branch.' },
  { view: { at: 'class', index: 0 }, open: 10, left: true, title: 'From maps to an answer', text: 'Each of the last 2,048 maps is averaged to one number. Every class weighs these numbers in its own way. Softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('inception-v3/model');
  return model.pack ? <Inception model={model.pack} /> : <>{model.gate}</>;
}

function PhotoCanvas({ pixels, size }: { pixels: Float32Array; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(PHOTO, PHOTO);
    for (let i = 0; i < PHOTO * PHOTO; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels]);
  return <canvas ref={ref} width={PHOTO} height={PHOTO} style={{ width: size }} aria-hidden="true" />;
}
function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`inception-v3/${id}`);
  return pack ? <PhotoCanvas pixels={photoOf(pack)} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}
/** The pixels as 0 to 255, colour by colour for each pixel. */
const photoOf = (pack: Pack<PhotoMeta>) => pack.get('pixels').data;

function Inception({ model }: { model: Pack<ModelMeta> }) {
  const { photos, modules } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`inception-v3/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(TOUR[0].open);
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="Inception V3 Explainer"
      tagline="See how small filters take the place of big ones"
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
          <div className="i3-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="i3-cut" role="status">
            {cut ? (
              <>
                <span>
                  Module {modules[cut.module].name} runs without its <strong>{ROLE_NAMES[cut.role].toLowerCase()}</strong> branch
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
const EVEN = ALL.map(evenMid);
/** Every line from one column to the next. */
const Fan = memo(function Fan({ x1, x2, from, to, row, off }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});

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
    <At x={x} y={772} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="i3-scale">
        <span>{num(-limit, 1)}</span>
        <span>{num(limit, 1)}</span>
      </div>
    </At>
  );
}

/** Height of the joined pile on the board: one map is this many pixels. */
const PILE = 0.16;
/** The joined maps between two modules, one colour per branch. */
function Pile({ x, m, dim, gone, onOpen }: { x: number; m: BuiltModule; dim: boolean; gone?: number; onOpen: () => void }) {
  const h = m.total * PILE;
  const label = `Module ${m.name} joins ${m.branches.map((b) => b.out).join(' + ')} = ${m.total} maps`;
  return (
    <At x={x - 9} y={CENTER - h / 2} w={18} h={h} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="i3-bar" aria-label={label} title={label} onClick={onOpen}>
        {m.branches.map((b) => (
          <i key={b.role} style={{ height: b.out * PILE, background: `var(--i3-${b.role})`, opacity: gone === b.role ? 0.2 : 1 }} />
        ))}
      </button>
    </At>
  );
}
/** Where a drawn row's branch sits in the pile. */
function slot(m: BuiltModule, r: number) {
  let top = CENTER - (m.total * PILE) / 2;
  for (const b of m.branches) {
    if (b.role === m.rows[r].role) return top + (b.out * PILE) / 2;
    top += b.out * PILE;
  }
  return CENTER;
}
/** How many maps go through a branch, step by step. */
const wayOf = (b: Branch, from: number) => [from, ...b.steps.map((s) => s.map((x) => x.out).join(' + '))].map((v) => (typeof v === 'number' ? v.toLocaleString('en') : v)).join(' → ');
const HELPER = 7;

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
  const stem = view.at === 'stem' ? view : null;
  const mod = view.at === 'module' ? view : null;
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const at = useMemo(() => layout(open), [open]);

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
      stem: Object.fromEntries(STEM.map(({ col }) => [col, strong(net.stem[col])])) as Record<StemCol, number>,
      out: net.modules.map((b) => strong(b.rows.map((r) => r.links[r.links.length - 1].data))),
      // Maps on the way through a branch: one scale per step.
      way: net.modules.map((b) => b.rows.map((r) => r.links.slice(0, -1).map((_, k) => strong(b.rows.filter((q) => q.role === r.role).map((q) => q.links[k].data))))),
      average: maxAbs(net.average),
    }),
    [net],
  );
  const averages = useMemo(() => net.average.map((v) => Float32Array.of(v)), [net]);

  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  /** Which of the first columns stay bright: the one that is explained, and what it reads. */
  const seen = (i: number, row: number) => {
    if (home) return true;
    if (mod) return i === STEM.length - 1 && mod.index === 0 && typeof mod.tab === 'number';
    if (!stem) return false;
    const now = STEM.findIndex((l) => l.col === stem.col);
    if (i === now) return row === stem.row;
    return i === now - 1 && (STEM[now].name !== 'pool' || row === stem.row);
  };
  /** Which rows of a module stay bright. Steps and swaps are about one branch, the others about the whole module. */
  const bright = (k: number, row: number) => {
    if (home) return true;
    if (view.at === 'class') return k === 10;
    if (!mod || k !== mod.index) return false;
    const { rows } = net.modules[k];
    return mod.tab === 'join' || mod.tab === 'off' || rows[row].role === rows[mod.row].role;
  };
  const pileSeen = (k: number) => home || (!!mod && (k === mod.index || k === mod.index - 1)) || (view.at === 'class' && k === 10);
  const gone = (k: number, row: number) => cut?.module === k && cut.role === net.modules[k].rows[row].role;

  // On a screen that shows only part of the board, bring the open module into view. Cards do this for themselves.
  const board = useRef<HTMLDivElement>(null);
  const shown = useRef(open);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    if (shown.current === open) return;
    shown.current = open;
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: ((at[open].x0 - 30) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const { classes } = photo.meta;
  const run = cut ? photo.meta.off[cut.module][cut.role] : null;
  const probs = run ? run.probs : photo.meta.probs;
  const answers = home || view.at === 'class' || mod?.tab === 'off';
  const cardY = (row: number) => Math.min(300, Math.max(90, evenMid(row) - 170));
  const moduleX = () => {
    const { x0, x1 } = at[mod!.index];
    // The answers stay in sight while branches are switched off.
    const end = mod!.tab === 'off' ? OUT_X - 12 : W - 8;
    if (x1 + 20 + MODULE_CARD <= end) return x1 + 20;
    return x0 - 20 - MODULE_CARD >= 8 ? x0 - 20 - MODULE_CARD : mod!.index > 1 ? 8 : end - MODULE_CARD;
  };

  return (
    <Stage width={W} height={H} label="Inception V3, from photo to answer" onBack={back}>
      <div className="i3-board" ref={board}>
        <Wires width={W} height={H}>
          <Fan x1={PHOTO_X + PHOTO_W} x2={STEM_X[0]} from={[CENTER]} to={EVEN} row={stem?.col === '1a' ? stem.row : overRow('1a')} off={!home} />
          {STEM.slice(1).map(({ col, name }, i) => {
            const [x1, x2] = [STEM_X[i] + S1, STEM_X[i + 1]];
            const row = stem?.col === col ? stem.row : overRow(col);
            return name === 'pool' ? ALL.map((r) => <Wire key={`${col}${r}`} d={`M${x1} ${EVEN[r]}H${x2}`} state={row === r ? 'on' : home ? 'idle' : 'off'} />) : <Fan key={col} x1={x1} x2={x2} from={EVEN} to={EVEN} row={row} off={!home} />;
          })}
          {ALL.map((r) => (
            <Wire key={r} d={curve(STEM_X[6] + S1, EVEN[r], at[0].x0, CENTER)} state={seen(6, r) && !stem ? 'idle' : 'off'} />
          ))}

          {net.modules.map((b, k) => {
            const g = at[k];
            return (
              <g key={k}>
                {b.rows.map((row, r) => {
                  const n = row.links.length;
                  const mid = midY(b, r);
                  const lane = ALL.filter((i) => b.rows[i].role === row.role);
                  return (
                    <g key={r} className="i3-flow" data-faint={!bright(k, r) || undefined} style={{ stroke: `var(--i3-${row.role})` }}>
                      <path d={g.wide ? `${curve(g.x0, CENTER, g.x0 + 66, mid)}H${stepX(g, 0, n)}` : curve(g.x0, CENTER, g.out, mid)} strokeWidth={g.wide ? 1.6 : 1.1} opacity={0.75} />
                      {g.wide &&
                        row.links.slice(1).map((_, i) => lane.map((q) => <path key={`${i}-${q}`} d={curve(stepX(g, i, n) + S, midY(b, q), stepX(g, i + 1, n), mid)} strokeWidth={q === r ? 2 : 1} opacity={q === r ? 0.9 : 0.35} />))}
                      <path d={curve(g.out + g.size, mid, g.x1 - 4, slot(b, r))} strokeWidth={Math.max(1, b.branches.find((x) => x.role === row.role)!.out / lane.length / 58)} data-off={gone(k, r) || undefined} />
                    </g>
                  );
                })}
              </g>
            );
          })}
          <g className="i3-soft" data-faint={!home || undefined}>
            <path d={`M${at[HELPER].x1} ${CENTER + 68}V738`} />
          </g>
          {ALL.map((r) => (
            <g key={r} className="i3-flow" data-faint={(!home && view.at !== 'class') || undefined} style={{ stroke: `var(--i3-${net.modules[10].rows[r].role})` }}>
              <path d={curve(at[10].x1 + 5, slot(net.modules[10], r), AVG_X, midY(net.modules[10], r))} strokeWidth={1.1} opacity={0.75} />
            </g>
          ))}
          <Fan x1={AVG_X + 16} x2={OUT_X} from={ALL.map((r) => midY(net.modules[10], r))} to={EVEN} row={view.at === 'class' ? view.index : overRow('out')} off={!home} />
        </Wires>

        <Label x={PHOTO_X + PHOTO_W / 2} y={CENTER - PHOTO_W / 2 - 42} w={100} name="photo" size="(299, 299, 3)" strong={stem?.col === '1a'} dim={!home && stem?.col !== '1a'} />
        <At x={PHOTO_X} y={CENTER - PHOTO_W / 2} dim={!home && stem?.col !== '1a'} className="i3-photo">
          <PhotoCanvas pixels={photoOf(photo)} size={PHOTO_W} />
        </At>

        {STEM.map(({ col, name, side, maps }, i) => (
          <div key={col}>
            <Label x={STEM_X[i] + S1 / 2} y={BOTTOM + (i % 2 ? 42 : 8)} w={92} name={name} size={`(${side}, ${side}, ${maps})`} strong={stem?.col === col} dim={!ALL.some((r) => seen(i, r))} />
            {net.stem[col].map((map, r) => (
              <Neuron key={r} x={STEM_X[i]} y={EVEN[r] - S1 / 2} size={S1} data={map} rows={side} cols={side} limit={limits.stem[col]} label={`Layer ${i + 1}, ${name}, map ${m.stem[col === 'p1' ? '2b' : col === 'p2' ? '4a' : col][r]}`} dim={!seen(i, r)} active={stem?.col === col && stem.row === r} onOver={hover(`${col}:${r}`)} onOpen={() => setView({ at: 'stem', col, row: r })} />
            ))}
          </div>
        ))}

        {net.modules.map((b, k) => {
          const g = at[k];
          const center = (g.x0 + g.x1) / 2;
          const mine = !home && (mod?.index === k || (view.at === 'class' && k === 10));
          const same = b.side === b.sideOut;
          return (
            <div key={k}>
              <Label x={center} y={g.wide ? 14 : 46} w={g.wide ? 400 : 50} name={g.wide ? `Module ${b.name}, kind ${b.kind}` : b.name} size={g.wide ? `${b.in.toLocaleString('en')} maps in, ${b.total.toLocaleString('en')} out, ${same ? `each ${b.side} × ${b.side}` : `from ${b.side} × ${b.side} to ${b.sideOut} × ${b.sideOut}`}` : b.kind} strong={g.wide} dim={!home && !mine} onClick={() => openModule(k)} />
              <Label x={center} y={BOTTOM + 8} w={g.wide ? 240 : 50} name={b.total.toLocaleString('en')} size={g.wide ? `${b.branches.map((x) => x.out).join(' + ')} maps` : 'maps'} dim={!home && !mine} />
              {g.wide &&
                b.branches.map((x) => {
                  const lane = ALL.filter((r) => b.rows[r].role === x.role);
                  const mid = (rows: number[]) => (midY(b, rows[0]) + midY(b, rows[rows.length - 1])) / 2;
                  const dim = !bright(k, lane[0]);
                  return (
                    <div key={x.role}>
                      <At x={g.x0 + 66} y={rowY(b, lane[0]) - 21} className="i3-lane" dim={dim}>
                        <i style={{ background: `var(--i3-${x.role})` }} />
                        <b>{ROLE_NAMES[x.role]}</b> {wayOf(x, b.in)}
                      </At>
                      {x.steps.flatMap((layers, i) =>
                        layers.map((s, v) => (
                          <At key={`${i}-${v}`} x={stepX(g, i, x.steps.length) - 31} y={mid(layers.length > 1 ? lane.filter((r) => b.rows[r].variant === v) : lane) - 9} w={28} className="i3-step" dim={dim}>
                            {stepName(s)}
                          </At>
                        )),
                      )}
                    </div>
                  );
                })}
              {b.rows.map((row, r) => {
                const n = row.links.length;
                const branch = `Module ${b.name}, ${ROLE_NAMES[row.role]} branch`;
                return row.links.map((l, i) => {
                  const last = i === n - 1;
                  if (!last && !g.wide) return null;
                  return (
                    <Neuron
                      key={`${r}-${i}`}
                      x={g.wide ? stepX(g, i, n) : g.out}
                      y={rowY(b, r) + (S - g.size) / 2}
                      size={g.size}
                      data={l.data}
                      rows={l.step.side}
                      cols={l.step.side}
                      limit={last ? limits.out[k] : limits.way[k][r][i]}
                      label={g.wide ? `${branch}, ${stepName(l.step)}, map ${l.channel}` : `${branch}, map ${l.channel}. Open module ${b.name}`}
                      dim={!bright(k, r) || (last && gone(k, r))}
                      active={mod?.index === k && mod.row === r && mod.tab === i}
                      onOpen={() => (g.wide ? openCard(k, r, i) : openModule(k))}
                    />
                  );
                });
              })}
              {cut?.module === k && <Gone m={b} role={cut.role} x={g.out} size={g.size} dim={!home && !mine} />}
              <Pile x={g.x1} m={b} dim={!pileSeen(k)} gone={cut?.module === k ? cut.role : undefined} onOpen={() => openCard(k, 0, 'join')} />
            </div>
          );
        })}
        <At x={at[HELPER].x1 - 58} y={738} w={116} className="i3-helper" dim={!home}>
          helper answer, only in training
        </At>

        <Label x={AVG_X + 8} y={BOTTOM + 8} w={70} name="average" size="(2,048)" strong={view.at === 'class'} dim={!home && view.at !== 'class'} />
        {averages.map((v, r) => (
          <Neuron key={r} x={AVG_X} y={midY(net.modules[10], r) - 8} size={16} data={v} rows={1} cols={1} limit={limits.average} label={`Average of map ${net.modules[10].rows[r].pile}: ${num(v[0], 3)}`} dim={!home && view.at !== 'class'} onOpen={() => setView({ at: 'class', index: 0 })} />
        ))}

        <Label x={OUT_X + 50} y={TOP - 46} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!answers} />
        {classes.map((c, j) => (
          <At key={c} x={OUT_X + 5} y={evenMid(j) - 19} w={W - OUT_X - 9} dim={!answers}>
            <button type="button" data-nav="" tabIndex={-1} className="i3-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} aria-label={`${m.names[c]}, ${pct(probs[j])}`}>
              <span>
                {m.names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
              </span>
              <i style={{ width: 100, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
            </button>
          </At>
        ))}
        {run && run.best[0] !== classes[0] && (
          <At x={OUT_X + 5} y={BOTTOM + 12} w={W - OUT_X - 9} className="i3-now">
            Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
          </At>
        )}

        {home && (
          <>
            <Scale x={STEM_X[0]} w={118} limit={limits.stem['1a']} />
            <Scale x={at[open].x0 + 130} w={180} limit={limits.out[open]} />
          </>
        )}

        {stem?.col === '1a' && <FirstCard x={STEM_X[0] + S1 + 20} y={cardY(stem.row)} net={net} model={model} row={stem.row} onClose={back} />}
        {(stem?.col === '2a' || stem?.col === '2b' || stem?.col === '3b' || stem?.col === '4a') && <StemCard x={STEM_X[STEM.findIndex((l) => l.col === stem.col)] + S1 + 20} y={cardY(stem.row)} net={net} model={model} col={stem.col} row={stem.row} onClose={back} />}
        {(stem?.col === 'p1' || stem?.col === 'p2') && <PoolCard x={STEM_X[stem.col === 'p1' ? 3 : 6] + S1 + 20} y={cardY(stem.row)} net={net} model={model} col={stem.col} row={stem.row} onClose={back} />}
        {mod && (
          <ModuleCard
            x={moduleX()}
            y={76}
            {...{ model, photo, net, cut }}
            index={mod.index}
            row={mod.row}
            tab={mod.tab}
            onTab={(tab) => setView({ ...mod, tab })}
            onCut={(c) => {
              setCut(c);
              // The table can switch off a branch of any module: open that one.
              if (c && c.module !== mod.index) openCard(c.module, 0, 'off');
            }}
            onClose={back}
          />
        )}
        {view.at === 'class' && <ClassCard x={at[10].x0 - 540} y={26} {...{ model, photo, net }} index={view.index} cut={!!cut} onClose={back} />}
      </div>
    </Stage>
  );
}
/** A dashed frame around the maps of a branch that is switched off. */
function Gone({ m, role, x, size, dim }: { m: BuiltModule; role: number; x: number; size: number; dim: boolean }) {
  const lane = ALL.filter((r) => m.rows[r].role === role);
  const top = midY(m, lane[0]) - size / 2 - 5;
  return <At x={x - 5} y={top} w={size + 10} h={midY(m, lane[lane.length - 1]) + size / 2 + 5 - top} className="i3-gone" dim={dim} />;
}

/** What is new in each kind of module. */
const KINDS: Array<{ kind: BuiltModule['kind']; text: string }> = [
  { kind: 'A', text: 'One branch has a 5×5 filter, another has two 3×3 filters in a row.' },
  { kind: 'B', text: 'Makes the maps smaller. Filters that move two cells at a time work next to a max pooling.' },
  { kind: 'C', text: 'A 1×7 and a 7×1 follow each other. The long branch does this twice.' },
  { kind: 'D', text: 'Makes the maps smaller again. Its long branch looks at 7×7 cells first.' },
  { kind: 'E', text: 'A 1×3 and a 3×1 stand side by side and read the same maps.' },
];
function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { compare, modules, stay, photos, helper } = model.meta;
  const [goog, v3] = compare;
  const millions = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  const swaps = modules.flatMap((m) => m.branches.flatMap(swapsOf));
  const sum = (a: number[]) => a.reduce((t, v) => t + v, 0);
  const large = sum(swaps.map((s) => weightsOf(s.big)));
  const small = sum(swaps.map((s) => sum(s.small.map(weightsOf))));
  const ops = (f: (s: (typeof swaps)[number]) => number) => `${(sum(swaps.map(f)) / 1e9).toFixed(1)} billion`;
  const kept = ROLES.map((r) => {
    const runs = stay.map((s) => s[r]).filter((v) => v !== null);
    return `${sum(runs)} of ${runs.length * photos.length}`;
  });
  return (
    <>
      <h2>What is Inception V3?</h2>
      <div className="i3-intro">
        {photo && (
          <div className="i3-photo-big">
            <PhotoCanvas pixels={photoOf(photo)} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          Inception V3 is a network that names what is in a picture. It is a later version of <a href="/googlenet/">GoogLeNet</a>. Like GoogLeNet it is built
          from modules with several branches side by side. New is how the branches look around: with small filters, even where a big view is needed.
        </p>
        <p>
          Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jonathon Shlens and Zbigniew Wojna described it in December 2015 in the paper
          “Rethinking the Inception Architecture for Computer Vision”.
        </p>
      </div>
      <h2>Why swap big filters for small ones?</h2>
      <p>
        A 7×7 filter sees more than a 3×3 filter, but it has 49 weights per map instead of 9. The trick is to use several small filters, one after
        the other. The second one reads cells that already looked around, so it sees further than its own size. <a href="/vgg/">VGG</a> does this
        with stacks of 3×3 filters.
      </p>
      <p>
        Inception V3 goes one step further and splits a filter into a row and a column. A 1×7 and a 7×1 together have 14 weights per map and still
        see 7×7 cells. The paper reports that this works well on maps between 12 and 20 cells wide. That is why these modules sit in the middle, where maps
        are 17 cells wide.
      </p>
      <p>
        There are {swaps.length} such pairs in this network. Together they have {millions(small)} weights. Single big filters with the same number of maps in and out
        would have {millions(large)}, and {ops((s) => opsOf(s.big))} multiplications per photo instead of {ops((s) => sum(s.small.map(opsOf)))}.
      </p>
      <h2>Five kinds of module</h2>
      <div className="i3-scroll">
        <table className="i3-facts">
          <thead>
            <tr>
              <th scope="col">Kind</th>
              <th scope="col">Modules</th>
              <th scope="col">Map size</th>
              <th scope="col">What is special</th>
            </tr>
          </thead>
          <tbody>
            {KINDS.map(({ kind, text }) => {
              const own = modules.filter((m) => m.kind === kind);
              return (
                <tr key={kind}>
                  <th scope="row">{kind}</th>
                  <td>{own.map((m) => m.name).join(', ')}</td>
                  <td>
                    {own[0].side}
                    {own[0].sideOut !== own[0].side && ` to ${own[0].sideOut}`}
                  </td>
                  <td>{text}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>The letters are the names used in the source code of PyTorch's torchvision library.</p>
      <h2>Next to GoogLeNet</h2>
      <div className="i3-scroll">
        <table className="i3-facts">
          <thead>
            <tr>
              <td />
              <th scope="col">{goog.name}</th>
              <th scope="col">{v3.name}</th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ['Photo size', (c) => `${c.photo} × ${c.photo}`],
                ['Modules', (c) => c.modules],
                ['Convolution layers', (c) => c.convs],
                ['Maps at the end', (c) => c.last.toLocaleString('en')],
                ['Weights', (c) => millions(c.params)],
                ['Multiplications per photo', (c) => `${c.ops.toFixed(1)} billion`],
                ['Right first time', (c) => `${c.top1.toFixed(1)}%`],
                ['Right in five', (c) => `${c.top5.toFixed(1)}%`],
              ] as Array<[string, (c: ModelMeta['compare'][number]) => string | number]>
            ).map(([name, value]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{value(goog)}</td>
                <td>{value(v3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Counted in torchvision's models, without the helper classifiers. The last two rows are measured on ImageNet validation photos, as published
        with torchvision's weights. “Right in five” means the correct answer was among the five best guesses.
      </p>
      <p>
        So Inception V3 is not smaller than GoogLeNet. It has {(v3.params / goog.params).toFixed(1)} times as many weights. Small filters save a lot, and the
        saving is spent on more layers, more maps and a larger photo.
      </p>
      <h2>The helper classifier</h2>
      <p>
        During training, a small second classifier hangs on module 6e. It has {millions(helper)} weights of its own, and its errors count too. When the network is used, it is
        left out. So it is not run here, and its weights are not in the table. GoogLeNet has two such helpers.
      </p>
      <h2>Can it miss a branch?</h2>
      <p>
        We switched off every branch of every module, one at a time, for all five photos. The best answer stayed the same in {kept[0]} runs without a
        1×1 branch, {kept[1]} without a short branch, {kept[2]} without a long branch and {kept[3]} without a pool branch.
      </p>
      <p>
        Two results stand out. Without the 1×1 branch, the answer changed for all five photos in each of the first three modules. And in 6a and 7a,
        where the maps shrink, it changed for all five photos without the pooling. There the pooling hands all maps of the module before straight on. Five photos are
        few, and this only shows what the finished network relies on. It does not show how good a network would be that was trained without that branch.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click the name of a thin module to open it, and click a picture to see how it was made. In a card, “Swap” compares
        the small filters with the big one they replace. Click a coloured bar to see how branches are joined. Escape or a click on empty space brings
        you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />. The branches have
        colours of their own.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's Inception V3 with its ImageNet weights, which were converted from the original ones. Your browser calculates the first two layers and
        all poolings. The other maps, the sums in the cards and all runs with a branch switched off were saved from PyTorch, because the full model is
        too big to load here. So you can explore these five photos, but not add your own. The model is not always right: for the flower and the rocket
        its best guess is wrong.
      </p>
    </>
  );
}
