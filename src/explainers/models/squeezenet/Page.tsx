import { memo, useMemo, useRef, useState } from 'react';
import { softmax, topK } from '../../engine/math';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, ribbon, type TourStep } from '../../net';
import { Choice, colorOf, css, maxAbs, num, pct, usePack, useTheme } from '../../ui';
import { AverageCard, FirstCard, JoinCard, MixCard, PoolCard, ReluCard, SoftmaxCard, WeightsCard, count } from './Cards';
import { PhotoCanvas, Reading } from './Article';
import { ROWS, THIN, buildNet, slide, type LayerSize, type ModelMeta } from './data';
import { FIRES, type Cut, type Weights } from './engine';
import { readPhoto, useLive, type Picture, type Shown } from './live';
import './squeezenet.css';

type View =
  | { at: 'home' }
  | { at: 'first'; row: number; color: number }
  | { at: 'relu'; row: number }
  /** Pooling after conv1 has fire -1. */
  | { at: 'pool' | 'squeeze' | 'expand' | 'join'; fire: number; row: number }
  | { at: 'conv10' | 'average' | 'soft'; row: number }
  | { at: 'weights' };

/* Board geometry, in design pixels. */
const W = 1600;
const H = 768;
const S = 36;
const TOP = 98;
const rowY = (r: number) => TOP + r * 49.5;
/** After a fire module the first five rows come from the 1×1 half and the last five from the 3×3 half. */
const halfY = (r: number) => TOP + r * 47.5 + (r >= ROWS / 2 ? 18 : 0);
const END = rowY(ROWS - 1) + S;
const MIDDLE = (TOP + END) / 2;
const mid = (y: (r: number) => number) => (r: number) => y(r) + S / 2;
const rowMid = mid(rowY);
const halfMid = mid(halfY);
const INPUT_X = 36;
const inputY = (c: number) => rowMid(1.5 + c * 3) - 24;
const LAST_X = 1292;
const AVG_X = 1342;
const DOT = 18;
const OUT_X = 1388;
/** Squares stand on one line and share one scale: area is the number of weights. */
const BASE = 744;
const squareOf = (weights: number) => Math.max(3, Math.sqrt(weights / 2359808) * 78);

interface Place {
  squeeze: number;
  squeezeSize: number;
  /** Only in the open module: results before ReLU. */
  expand: number | null;
  out: number;
  size: number;
  pool: number | null;
  /** Right edge of the last column. */
  end: number;
}
/** One fire module is open wide, the others are thin. With a filter of conv1 open all are thin. */
function layout(open: number | null) {
  const conv = open === null ? 326 : 128;
  let x = conv + 104 + S;
  const fires = FIRES.map((l, i): Place => {
    const wide = i === open;
    const p = wide
      ? { squeeze: x + 48, squeezeSize: 42, expand: x + 156, out: x + 236, size: S, end: x + 236 + S }
      : { squeeze: x + 22, squeezeSize: 20, expand: null, out: x + 60, size: 30, end: x + 90 };
    x = p.end + (wide ? 10 : 0);
    const pool = l.pooled ? p.end + 11 : null;
    if (pool !== null) x = p.end = pool + 30;
    return { ...p, pool };
  });
  return { conv, relu: conv + 52, pool: conv + 104, fires };
}
const thinMid = (wide: boolean) => (r: number) => MIDDLE + (r - (THIN - 1) / 2) * (wide ? 62 : 40);

const TOUR: Array<TourStep & { view: View; open?: number; cut?: Cut }> = [
  { view: { at: 'home' }, title: 'This is all of SqueezeNet', text: 'A photo goes in on the left and the answer comes out on the right. In between, the network gets narrow and wide again, eight times. That is how it needs 50 times fewer weights than AlexNet. Blue is positive, red is negative.' },
  { view: { at: 'first', row: 3, color: 0 }, title: 'A small filter looks first', text: 'A square of 3 by 3 weights moves over each colour of the photo, 2 pixels at a time. At every stop it multiplies and adds. The three results and a bias make one map.' },
  { view: { at: 'pool', fire: -1, row: 3 }, title: 'Keep what stands out', text: 'ReLU has set everything below 0 to 0. Pooling then keeps the largest number of each small window, so the map is half as wide and half as high.' },
  { view: { at: 'squeeze', fire: 0, row: 1 }, title: 'First, squeeze', text: 'This filter is only 1 by 1. It does not look at neighbours. At each place it mixes the 64 maps into one number. The module has just 16 such filters, so 64 maps become 16.' },
  { view: { at: 'expand', fire: 0, row: 7 }, title: 'Then, expand', text: 'Half of the new maps come from cheap 1 by 1 filters. The other half, like this one, come from 3 by 3 filters that see shapes. They cost less here because they read only 16 maps, not 64.' },
  { view: { at: 'join', fire: 0, row: 7 }, title: 'Join the two halves', text: 'The 64 maps of each half are put into one stack of 128. Squeeze, expand and join together are called a fire module. SqueezeNet is mostly eight of them in a row.' },
  { view: { at: 'average', row: 0 }, open: 7, title: 'One map per answer', text: 'There is no fully connected layer at the end. The last layer makes one map for each of the 1,000 answers, and the average of a map is the score. An average needs no weights.' },
  { view: { at: 'soft', row: 0 }, open: 7, title: 'From scores to shares', text: 'Softmax turns the 1,000 scores into shares that add up to 100%. Small differences in score become large differences in share.' },
  { view: { at: 'weights' }, open: 7, title: 'What the squeeze saves', text: 'Look under the network. Each teal square is the weights of a layer. The dashed square around it is a plain 3 by 3 layer with the same maps in and out. For fire 9 that layer would need 12 times as many.', left: true },
  { view: { at: 'weights' }, open: 7, cut: { fire: 7, half: 'one' }, title: 'Do we need both halves?', text: 'The cheap 1 by 1 half of fire 9 is now off, and your browser ran the network again. Watch the answers on the right. Then try the 3 by 3 half, other modules, and your own photo.', left: true },
];

export default function Page() {
  const model = usePack<ModelMeta>('squeezenet/model');
  return model.pack ? <SqueezeNet model={model.pack} /> : <>{model.gate}</>;
}

function Thumb({ id }: { id: string }) {
  const { pack } = usePack<object>(`squeezenet/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}
const Progress = ({ done }: { done: number }) => (
  <span className="sq-progress" aria-hidden="true">
    <i style={{ transform: `scaleX(${done})` }} />
  </span>
);
const HALF_NAME = { one: '1×1', three: '3×3' };
const OWN = 'own';

function SqueezeNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const [own, setOwn] = useState<Picture | null>(null);
  const [reading, setReading] = useState(false);
  const [problem, setProblem] = useState('');
  const { pack, gate } = usePack<object>(`squeezenet/${id === OWN ? photos[1].id : id}`);
  const picture = useMemo(() => (id === OWN ? own : pack && { key: id, pixels: pack.get('pixels').data }), [id, own, pack]);
  const [cut, setCut] = useState<Cut | null>(null);
  const live = useLive(model, picture, cut);
  const { shown, waiting, progress } = live;
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(0);
  const file = useRef<HTMLInputElement>(null);

  const go = (v: View) => {
    setView(v);
    if ('fire' in v && v.at !== 'pool') setOpen(v.fire);
  };
  const add = async (f: File | undefined) => {
    if (!f) return;
    setProblem('');
    setReading(true);
    try {
      setOwn(await readPhoto(f));
      setId(OWN);
    } catch {
      setProblem('That file did not open as a photo. Try a JPG, PNG or WebP.');
    }
    setReading(false);
  };
  const choices = [...photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> })), ...(own ? [{ value: OWN, title: 'your photo', label: <PhotoCanvas pixels={own.pixels} size={40} /> }] : [])];
  return (
    <div className="sq-page">
      <NetPage
        title="SqueezeNet Explainer"
        tagline="See how a network gets by with 50 times fewer weights"
        kind="live"
        tour={TOUR}
        onTour={(s) => {
          setView(s === null ? { at: 'home' } : TOUR[s].view);
          setCut((s !== null && TOUR[s].cut) || null);
          setOpen((s !== null && TOUR[s].open) || 0);
        }}
        controls={
          <>
            <div className="sq-photos">
              <Choice
                label="Photo"
                hideLabel
                value={id}
                onChange={(v) => {
                  setProblem('');
                  setId(v);
                }}
                options={choices}
              />
            </div>
            <div className="sq-add">
              <button type="button" className="xp-btn" disabled={reading} onClick={() => file.current!.click()}>
                {reading ? 'Opening…' : 'Add your photo'}
              </button>
              <input
                ref={file}
                type="file"
                accept="image/*"
                hidden
                aria-label="Your photo"
                onChange={(ev) => {
                  void add(ev.target.files?.[0]);
                  ev.target.value = '';
                }}
              />
              <span className="xp-muted">It stays on your device</span>
            </div>
            <div className="sq-status" role="status">
              {problem ? (
                <span className="sq-error">{problem}</span>
              ) : live.failed && shown ? (
                <>
                  <span className="sq-error">The network stopped.</span>
                  <button type="button" className="xp-btn" onClick={live.retry}>
                    Run again
                  </button>
                </>
              ) : waiting && shown ? (
                <>
                  <span>Running the network</span>
                  <Progress done={progress.done} />
                </>
              ) : cut ? (
                <>
                  <span>
                    {FIRES[cut.fire].name} runs without its <strong>{HALF_NAME[cut.half]} half</strong>
                  </span>
                  <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                    Switch it on
                  </button>
                </>
              ) : (
                <span className="xp-muted">Click any picture to see how it was made</span>
              )}
            </div>
          </>
        }
        article={<Reading meta={model.meta} pixels={picture?.pixels ?? null} credit={id === OWN ? null : photos.find((p) => p.id === id)!.credit} ms={live.ms} />}
      >
        {shown ? (
          <Board model={model} weights={live.weights} shown={shown} waiting={waiting} view={view} setView={go} open={open} setOpen={setOpen} cut={cut} setCut={setCut} />
        ) : (
          <div className="sq-gate">
            {live.failed ? (
              <>
                <p role="alert">The network could not start in this browser.</p>
                <button type="button" className="xp-btn" onClick={live.retry}>
                  Try again
                </button>
              </>
            ) : (
              (gate ?? (
                <>
                  <p role="status">Running SqueezeNet on your device…</p>
                  <Progress done={progress.done} />
                </>
              ))
            )}
          </div>
        )}
      </NetPage>
    </div>
  );
}

/** Light lines from every row to every row: this layer mixes everything before it. */
const Fan = memo(function Fan({ x1, x2, from, to, row, off }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});
const ALL = Array.from({ length: ROWS }, (_, r) => r);
const FEW = ALL.slice(0, THIN);
const ROW_MIDS = ALL.map(rowMid);
const HALF_MIDS = ALL.map(halfMid);
const THIN_MIDS = FEW.map(thinMid(false));
const WIDE_MIDS = FEW.map(thinMid(true));
const INPUT_MIDS = [0, 1, 2].map((c) => inputY(c) + 24);

function Scale({ x, w, limit, hidden }: { x: number; w: number; limit: number; hidden: boolean }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  const d = limit < 10 ? 1 : 0;
  return (
    <At x={x} y={END + 12} w={w} hidden={hidden}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--soft)' }}>
        <span>{num(-limit, d)}</span>
        <span>{num(limit, d)}</span>
      </div>
    </At>
  );
}

function Board({ model, weights, shown, waiting, view, setView, open, setOpen, cut, setCut }: { model: Pack<ModelMeta>; weights: Weights; shown: Shown; waiting: boolean; view: View; setView: (v: View) => void; open: number; setOpen: (i: number) => void; cut: Cut | null; setCut: (c: Cut | null) => void }) {
  const [over, setOver] = useState<string | null>(null);
  const { names, channels, layers } = model.meta;
  const { picture, whole, run } = shown;
  const net = useMemo(() => buildNet(model.meta, weights, run), [model, weights, run]);
  const before = useMemo(() => softmax(whole.scores), [whole]);
  const probs = useMemo(() => softmax(run.scores), [run]);
  /** The ten best answers of the whole network keep their rows, so a change is easy to see. */
  const classes = useMemo(() => topK(before, ROWS).map((b) => b.index), [before]);
  const lastMaps = useMemo(() => classes.map((c) => run.conv10.subarray(c * 169, c * 169 + 169)), [classes, run]);

  const home = view.at === 'home';
  const first = view.at === 'first' ? view : null;
  const back = () => setView({ at: 'home' });
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const at = useMemo(() => layout(first ? null : open), [first, open]);
  const fireY = (i: number) => (i === open && !first ? WIDE_MIDS : THIN_MIDS);
  /** The right edge of what fire module i reads, and its rows. */
  const source = (i: number) => (i === 0 ? { x: at.pool + S, mids: ROW_MIDS } : { x: at.fires[i - 1].end, mids: HALF_MIDS });

  const limits = useMemo(() => {
    const top = (maps: Float32Array[], share = 0.7) => Math.max(...maps.map(maxAbs)) * share;
    // A few strong edges would leave most of conv1 pale.
    return { conv: top(net.conv1, 0.4), last: top(lastMaps), fires: net.fires.map((l) => ({ squeeze: top(l.squeeze), expand: top(l.expand) })) };
  }, [net, lastMaps]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => picture.pixels[i * 3 + c] / 255)), [picture]);
  const firstRow = first?.row ?? null;
  const parts = useMemo(() => (firstRow === null ? null : net.input.map((plane, c) => slide(plane, 224, net.kernels[firstRow][c], 2, 0))), [firstRow, net]);

  // What stays bright: the opened part and what feeds it.
  const reads = (i: number) => (i === 0 ? 'pool' : `${FIRES[i - 1].pooled ? 'p' : 'o'}${i - 1}`);
  const lit = (col: string, row: number): boolean => {
    switch (view.at) {
      case 'home':
        return true;
      case 'first':
        return col === 'input' || (col === 'conv' && row === view.row);
      case 'relu':
        return row === view.row && (col === 'conv' || col === 'relu');
      case 'pool':
        return row === view.row && (view.fire < 0 ? col === 'relu' || col === 'pool' : col === `o${view.fire}` || col === `p${view.fire}`);
      case 'squeeze':
        return (col === `s${view.fire}` && row === view.row) || col === reads(view.fire);
      case 'expand':
        return (col === `e${view.fire}` && row === view.row) || col === `s${view.fire}`;
      case 'join':
        return row === view.row && (col === `e${view.fire}` || col === `o${view.fire}`);
      case 'conv10':
        return (col === 'conv10' && row === view.row) || col === 'o7';
      case 'average':
        return row === view.row && (col === 'conv10' || col === 'avg');
      case 'soft':
        return col === 'avg' || col === 'out';
      case 'weights':
        return col === 'out' || col === 'weights' || [`s${open}`, `e${open}`, `o${open}`].includes(col);
    }
  };
  const some = (col: string) => ALL.some((r) => lit(col, r));
  const wire = (on: boolean) => (on ? 'on' : home ? 'idle' : 'off');
  const row = (kind: View['at'], fire?: number) => (view.at === kind && 'row' in view && (fire === undefined || ('fire' in view && view.fire === fire)) ? view.row : null);

  const [winner] = topK(probs, 1);
  const best = names[classes[0]];
  const changed = !!shown.cut && winner.index !== classes[0];
  const [was, now] = [pct(before[classes[0]]), pct(probs[classes[0]])];
  const verdict = !shown.cut
    ? `With everything on, SqueezeNet says ${best}, ${was}.`
    : changed
      ? `Now it says ${names[winner.index]}, ${pct(winner.value)}. The share of ${best} went from ${was} to ${now}.`
      : `It still says ${best}. Its share went from ${was} to ${now}.`;
  /** A card goes to the right of its column where it fits, else to the left of what feeds that column. */
  const cardX = (col: number, size: number, w: number, feeds: number) => (col + size + 26 + w < OUT_X - 10 ? col + size + 26 : Math.max(10, feeds - w - 26));
  const cardY = (y: number, h: number) => Math.max(66, Math.min(y - h / 2, 600 - h));
  const size = (n: number, c: number) => `(${n}, ${n}, ${c})`;
  const MIX_W = 590;

  return (
    <Stage width={W} height={H} label="SqueezeNet, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        {!first &&
          FIRES.map((_, i) => {
            const p = at.fires[i];
            const s = source(i);
            const [top, h] = [TOP - 5, END - TOP + 10];
            const mids = fireY(i);
            const [st, sh] = [mids[0] - p.squeezeSize / 2 - 5, mids[THIN - 1] - mids[0] + p.squeezeSize + 10];
            const right = p.squeeze + p.squeezeSize;
            return (
              <g key={i} className="sq-funnel" data-dim={(!home && !some(`s${i}`)) || undefined}>
                <path d={ribbon(s.x + 2, top, h, p.squeeze, st, sh)} />
                <rect x={p.squeeze} y={st} width={p.squeezeSize} height={sh} />
                <path d={ribbon(right, st, sh, p.expand ?? p.out, top, h)} />
              </g>
            );
          })}
        {!first && <Fan x1={INPUT_X + 48} x2={at.conv} from={INPUT_MIDS} to={ROW_MIDS} row={overRow('conv')} off={!home} />}
        {first && (
          <>
            {[0, 1, 2].map((c) => (
              <g key={c}>
                <Wire d={`M${INPUT_X + 48} ${INPUT_MIDS[c]}H156`} state="on" flow />
                <Wire d={curve(204, INPUT_MIDS[c], 262, rowMid(first.row))} state="on" flow />
              </g>
            ))}
            <Wire d={`M284 ${rowMid(first.row)}H${at.conv}`} state="on" flow />
          </>
        )}
        {ALL.map((r) => (
          <g key={r}>
            <Wire d={`M${at.conv + S} ${rowMid(r)}H${at.relu}`} state={wire(row('relu') === r || overRow('relu') === r)} />
            <Wire d={`M${at.relu + S} ${rowMid(r)}H${at.pool}`} state={wire(row('pool', -1) === r || overRow('pool') === r)} />
          </g>
        ))}
        {FIRES.map((l, i) => {
          const p = at.fires[i];
          const s = source(i);
          const right = p.squeeze + p.squeezeSize;
          return (
            <g key={l.name}>
              <Fan x1={s.x} x2={p.squeeze} from={s.mids} to={fireY(i)} row={row('squeeze', i) ?? overRow(`s${i}`)} off={!home} />
              <Fan x1={right} x2={p.expand ?? p.out} from={fireY(i)} to={HALF_MIDS} row={row('expand', i) ?? overRow(p.expand === null ? `o${i}` : `e${i}`)} off={!home} />
              {ALL.map((r) => (
                <g key={r}>
                  {p.expand !== null && <Wire d={`M${p.expand + S} ${halfMid(r)}H${p.out}`} state={wire(row('join', i) === r || overRow(`o${i}`) === r)} />}
                  {p.pool !== null && <Wire d={`M${p.out + p.size} ${halfMid(r)}H${p.pool}`} state={wire(row('pool', i) === r || overRow(`p${i}`) === r)} />}
                </g>
              ))}
            </g>
          );
        })}
        <Fan x1={at.fires[7].end} x2={LAST_X} from={HALF_MIDS} to={ROW_MIDS} row={row('conv10') ?? overRow('conv10')} off={!home} />
        {ALL.map((r) => (
          <g key={r}>
            <Wire d={`M${LAST_X + S} ${rowMid(r)}H${AVG_X}`} state={wire(row('average') === r || overRow('avg') === r)} />
            <Wire d={`M${AVG_X + DOT} ${rowMid(r)}H${OUT_X}`} state={wire(row('soft') === r || overRow('out') === r)} />
          </g>
        ))}
      </Wires>

      <Label x={(at.fires[0].squeeze + at.fires[7].end) / 2} y={4} w={520} name="8 fire modules: squeeze to a few maps, then expand. Click a name to open one." dim={!home} />

      <Label x={INPUT_X + 24} y={30} w={100} name="photo" size="(224, 224, 3)" strong={!!first} dim={!lit('input', 0)} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={48} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!lit('input', c)} active={first?.color === c} onOpen={first ? () => setView({ ...first, color: c }) : undefined} />
          <Label x={INPUT_X + 24} y={inputY(c) + 52} w={70} name={name} dim={!lit('input', c)} />
        </div>
      ))}
      {first && parts && (
        <>
          <Label x={180} y={30} w={100} name="in between" size="(111, 111, 3)" strong />
          {parts.map((m, c) => (
            <Neuron key={c} x={156} y={inputY(c)} size={48} data={m} rows={111} cols={111} limit={Math.max(...parts.map(maxAbs))} label={`Result for ${['red', 'green', 'blue'][c]}`} active={first.color === c} onOpen={() => setView({ ...first, color: c })} />
          ))}
          <At x={262} y={rowMid(first.row) - 11}>
            <span className="sq-dot">+</span>
          </At>
          <Note x={100} y={END + 10} w={220} align="center">
            The three results and the bias, {num(net.bias[first.row], 3)}, add up to one map. Click one to see its sum.
          </Note>
        </>
      )}

      {(
        [
          ['conv', 'conv1', net.conv1, 111, size(111, 64), limits.conv],
          ['relu', 'relu', net.relu1, 111, undefined, limits.conv],
          ['pool', 'max_pool', net.pool1, 55, size(55, 64), limits.conv],
        ] as const
      ).map(([kind, name, maps, side, shape, limit]) => (
        <div key={kind}>
          <Label x={at[kind] + S / 2} y={kind === 'relu' ? 68 : 30} w={kind === 'relu' ? 50 : 100} name={name} size={shape} strong={!home && some(kind)} dim={!some(kind)} />
          {maps.map((m, r) => (
            <Neuron
              key={r}
              x={at[kind]}
              y={rowY(r)}
              size={S}
              data={m}
              rows={side}
              cols={side}
              limit={limit}
              label={`conv1${kind === 'conv' ? '' : kind === 'relu' ? ' after ReLU' : ' after max pooling'}, channel ${channels.conv1[r]}`}
              dim={!lit(kind, r)}
              active={view.at === (kind === 'conv' ? 'first' : kind) && row(view.at) === r && (view.at !== 'pool' || view.fire < 0)}
              onOver={hover(`${kind}:${r}`)}
              onOpen={() => setView(kind === 'conv' ? { at: 'first', row: r, color: 0 } : kind === 'relu' ? { at: 'relu', row: r } : { at: 'pool', fire: -1, row: r })}
            />
          ))}
        </div>
      ))}

      {FIRES.map((l, i) => {
        const p = at.fires[i];
        const wide = p.expand !== null;
        const chans = channels.fires[i];
        const maps = net.fires[i];
        const dim = !['s', 'e', 'o', 'p'].some((k) => some(`${k}${i}`));
        const offHalf = shown.cut?.fire === i ? shown.cut.half : null;
        const center = (p.squeeze + p.out + p.size) / 2;
        return (
          <div key={l.name}>
            <Label x={center} y={26} w={88} name={l.name} size={size(l.side, 2 * l.half)} strong={wide} dim={dim} onClick={wide ? undefined : () => { setOpen(i); setView({ at: 'home' }); }} />
            {wide && (
              <>
                <Label x={p.squeeze + p.squeezeSize / 2} y={thinMid(true)(0) - 64} w={70} name="squeeze" size={`${l.squeeze} maps`} strong dim={dim} />
                <Label x={p.expand! + S / 2} y={64} w={74} name="expand" dim={dim} strong />
                <Label x={p.out + S / 2} y={64} w={74} name="join" dim={dim} strong />
                <At x={p.expand! - 24} y={TOP - 15} w={S + 48} className="sq-half" dim={dim}>
                  1×1: {l.half} maps
                </At>
                <At x={p.expand! - 24} y={halfY(4) + S + 13} w={S + 48} className="sq-half" dim={dim}>
                  3×3: {l.half} maps
                </At>
              </>
            )}
            {maps.squeeze.map((m, r) => (
              <Neuron
                key={r}
                x={p.squeeze}
                y={thinMid(wide)(r) - p.squeezeSize / 2}
                size={p.squeezeSize}
                data={m}
                rows={l.side}
                cols={l.side}
                limit={limits.fires[i].squeeze}
                label={`${l.name}, squeeze, channel ${chans.squeeze[r]}`}
                dim={!lit(`s${i}`, r)}
                active={row('squeeze', i) === r}
                onOver={hover(`s${i}:${r}`)}
                onOpen={() => setView({ at: 'squeeze', fire: i, row: r })}
              />
            ))}
            {wide &&
              maps.expand.map((m, r) => (
                <Neuron
                  key={r}
                  x={p.expand!}
                  y={halfY(r)}
                  size={S}
                  data={m}
                  rows={l.side}
                  cols={l.side}
                  limit={limits.fires[i].expand}
                  label={`${l.name}, expand ${r < 5 ? '1×1' : '3×3'}, channel ${chans.expand[r]}`}
                  dim={!lit(`e${i}`, r)}
                  active={row('expand', i) === r}
                  onOver={hover(`e${i}:${r}`)}
                  onOpen={() => setView({ at: 'expand', fire: i, row: r })}
                />
              ))}
            {maps.out.map((m, r) => (
              <Neuron
                key={r}
                x={p.out}
                y={halfY(r) + (S - p.size) / 2}
                size={p.size}
                data={m}
                rows={l.side}
                cols={l.side}
                limit={limits.fires[i].expand}
                label={`${l.name}, ${r < 5 ? '1×1' : '3×3'} half after ReLU, channel ${chans.expand[r]}${offHalf === (r < 5 ? 'one' : 'three') ? ', switched off' : ''}`}
                dim={!lit(`o${i}`, r)}
                active={row('join', i) === r}
                onOver={hover(`o${i}:${r}`)}
                onOpen={() => setView({ at: wide ? 'join' : 'expand', fire: i, row: r })}
              />
            ))}
            {maps.pool && (
              <>
                <Label x={p.pool! + 15} y={76} w={40} name="pool" dim={!some(`p${i}`)} strong={view.at === 'pool' && view.fire === i} />
                {maps.pool.map((m, r) => (
                  <Neuron
                    key={r}
                    x={p.pool!}
                    y={halfY(r) + (S - 30) / 2}
                    size={30}
                    data={m}
                    rows={l.pooled!}
                    cols={l.pooled!}
                    limit={limits.fires[i].expand}
                    label={`${l.name} after max pooling, channel ${chans.expand[r]}`}
                    dim={!lit(`p${i}`, r)}
                    active={row('pool', i) === r}
                    onOver={hover(`p${i}:${r}`)}
                    onOpen={() => setView({ at: 'pool', fire: i, row: r })}
                  />
                ))}
              </>
            )}
          </div>
        );
      })}

      <Label x={LAST_X + S / 2} y={30} w={96} name="conv10" size="(13, 13, 1000)" strong={view.at === 'conv10'} dim={!some('conv10')} />
      <Label x={AVG_X + DOT / 2} y={68} w={60} name="average" strong={view.at === 'average'} dim={!some('avg')} />
      <Label x={OUT_X + 60} y={30} w={100} name="softmax" size="(1000)" strong={view.at === 'soft'} dim={!lit('out', 0)} />
      {classes.map((c, r) => (
        <div key={c}>
          <Neuron x={LAST_X} y={rowY(r)} size={S} data={lastMaps[r]} rows={13} cols={13} limit={limits.last} label={`conv10, the map for ${names[c]}`} dim={!lit('conv10', r)} active={row('conv10') === r} onOver={hover(`conv10:${r}`)} onOpen={() => setView({ at: 'conv10', row: r })} />
          <Neuron x={AVG_X} y={rowMid(r) - DOT / 2} size={DOT} data={run.scores.subarray(c, c + 1)} rows={1} cols={1} limit={Math.max(1, maxAbs(run.scores))} label={`Score for ${names[c]}, ${num(run.scores[c])}`} dim={!lit('avg', r)} active={row('average') === r} onOver={hover(`avg:${r}`)} onOpen={() => setView({ at: 'average', row: r })} />
          <At x={OUT_X + 6} y={rowY(r) + 4} w={W - OUT_X - 16} dim={!lit('out', r)}>
            <button type="button" data-nav="" tabIndex={-1} className="sq-out" data-on={row('soft') === r || undefined} onClick={() => setView({ at: 'soft', row: r })} onPointerEnter={() => setOver(`out:${r}`)} onPointerLeave={() => setOver(null)} aria-label={`${names[c]}, ${pct(probs[c])}`}>
              <span>
                {names[c]} {(r === 0 || probs[c] > 0.02) && <span className="xp-num">{pct(probs[c])}</span>}
              </span>
              <i style={{ width: 150, transform: `scaleX(${Math.max(0.006, probs[c])})` }} />
            </button>
          </At>
        </div>
      ))}
      {changed && (
        <At x={OUT_X + 6} y={END + 10} w={W - OUT_X - 16}>
          <strong>
            Now it says {names[winner.index]}, {pct(winner.value)}
          </strong>
        </At>
      )}

      <Scale x={at.conv} w={104 + S} limit={limits.conv} hidden={!home} />
      {FIRES.map((l, i) => (
        <Scale key={l.name} x={at.fires[i].expand ?? at.fires[i].squeeze} w={at.fires[i].out + at.fires[i].size - (at.fires[i].expand ?? at.fires[i].squeeze)} limit={limits.fires[i].expand} hidden={!home} />
      ))}
      <Scale x={LAST_X - 8} w={S + 16} limit={limits.last} hidden={!home} />

      {(home || view.at === 'weights') && (
        <Note x={14} y={BASE - 84} w={172}>
          Teal: the <b>weights</b> of each layer, drawn as area. Dashed: a plain 3×3 layer with the same maps in and out.
        </Note>
      )}
      {layers.map((l, i) => {
        const fire = i - 1;
        const isFire = !!l.plain;
        const s = squareOf(l.weights);
        const box = squareOf(l.plain ?? l.weights);
        const p = at.fires[fire];
        const x = i === 0 ? at.pool + S / 2 : isFire ? (p.squeeze + p.out + p.size) / 2 : LAST_X + S / 2;
        return (
          <At key={l.name} x={x - 48} y={BASE - 98} w={96} h={114} dim={!home && view.at !== 'weights'}>
            <button
              type="button"
              data-nav=""
              tabIndex={-1}
              className="sq-weight"
              onClick={() => {
                if (isFire) setOpen(fire);
                setView({ at: 'weights' });
              }}
              aria-label={`${l.name}, ${count(l.weights)} weights${l.plain ? `, a plain layer would have ${count(l.plain)}` : ''}`}
            >
              <span style={{ width: box, height: box }} data-plain={isFire || undefined}>
                <i style={{ width: s, height: s }} />
              </span>
              {count(l.weights)}
            </button>
          </At>
        );
      })}

      {first && parts && <FirstCard x={at.conv + S + 26} y={cardY(rowMid(first.row), 330)} net={net} parts={parts} row={first.row} channel={channels.conv1[first.row]} color={first.color} onClose={back} />}
      {view.at === 'relu' && <ReluCard x={at.relu + S + 26} y={cardY(rowMid(view.row), 320)} net={net} row={view.row} onClose={back} />}
      {view.at === 'pool' &&
        (view.fire < 0 ? (
          <PoolCard x={at.pool + S + 26} y={cardY(rowMid(view.row), 330)} before={net.relu1[view.row]} after={net.pool1[view.row]} side={111} pooled={55} name="conv1" onClose={back} />
        ) : (
          <PoolCard x={cardX(at.fires[view.fire].pool!, 30, 590, at.fires[view.fire].out)} y={cardY(halfMid(view.row), 330)} before={net.fires[view.fire].out[view.row]} after={net.fires[view.fire].pool![view.row]} side={FIRES[view.fire].side} pooled={FIRES[view.fire].pooled!} name={FIRES[view.fire].name} onClose={back} />
        ))}
      {view.at === 'squeeze' && (
        <MixCard
          x={cardX(at.fires[view.fire].squeeze, at.fires[view.fire].squeezeSize, MIX_W, source(view.fire).x - S)}
          y={62}
          w={MIX_W}
          run={run}
          weights={weights}
          pick={{ kind: 'squeeze', fire: view.fire, channel: channels.fires[view.fire].squeeze[view.row] }}
          pictureKey={picture.key}
          title={`Squeeze, channel ${channels.fires[view.fire].squeeze[view.row]}: one 1×1 filter reads ${FIRES[view.fire].from} maps`}
          foot={`Then ReLU sets results below 0 to 0. ${FIRES[view.fire].squeeze} filters like this one turn ${FIRES[view.fire].from} maps into ${FIRES[view.fire].squeeze}. Four are drawn.`}
          cut={shown.cut}
          onClose={back}
        />
      )}
      {view.at === 'expand' && (
        <MixCard
          x={cardX(at.fires[view.fire].expand ?? 0, S, MIX_W, at.fires[view.fire].squeeze)}
          y={62}
          w={MIX_W}
          run={run}
          weights={weights}
          pick={{ kind: 'expand', fire: view.fire, channel: channels.fires[view.fire].expand[view.row] }}
          pictureKey={picture.key}
          title={`Expand, ${view.row < 5 ? '1×1' : '3×3'} half: one filter reads the ${FIRES[view.fire].squeeze} squeezed maps`}
          foot={view.row < 5 ? 'A 1×1 filter has one weight per map. It mixes maps but does not see neighbours.' : 'Choose a row to see its 9 products. A 3×3 filter has nine weights per map, so it can see edges and shapes.'}
          cut={shown.cut}
          onClose={back}
        />
      )}
      {view.at === 'join' && <JoinCard x={cardX(at.fires[view.fire].out, S, 580, at.fires[view.fire].expand ?? 0)} y={cardY(halfMid(view.row), 380)} run={run} fire={view.fire} channel={channels.fires[view.fire].expand[view.row]} cut={shown.cut} onClose={back} />}
      {view.at === 'conv10' && (
        <MixCard
          x={at.fires[7].out - MIX_W - 26}
          y={62}
          w={MIX_W}
          run={run}
          weights={weights}
          pick={{ kind: 'conv10', fire: 7, channel: classes[view.row] }}
          pictureKey={picture.key}
          title={`conv10: the map for “${names[classes[view.row]]}”`}
          foot="Also a 1×1 filter. There are 1,000 of them, one for each answer. These filters hold 42% of all the weights in the network."
          cut={null}
          onClose={back}
        />
      )}
      {view.at === 'average' && <AverageCard x={LAST_X - 616} y={cardY(rowMid(view.row), 340)} run={run} index={classes[view.row]} name={names[classes[view.row]]} onClose={back} />}
      {view.at === 'soft' && <SoftmaxCard x={AVG_X - 566} y={78} w={540} names={names} run={run} classes={classes} probs={probs} index={view.row} onClose={back} />}
      {view.at === 'weights' && (
        <WeightsCard
          x={open >= 3 ? Math.max(20, at.fires[open].squeeze - 616) : at.fires[open].out + S + 40}
          y={62}
          w={570}
          meta={model.meta}
          layer={layers[open + 1] as Required<LayerSize>}
          fire={open}
          onFire={(i) => {
            setOpen(i);
            if (cut) setCut({ ...cut, fire: i });
          }}
          cut={cut}
          onCut={setCut}
          verdict={verdict}
          waiting={waiting}
          onClose={back}
        />
      )}
    </Stage>
  );
}
