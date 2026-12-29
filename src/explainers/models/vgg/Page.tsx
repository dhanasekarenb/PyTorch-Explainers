import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, usePack } from '../../ui';
import { FirstCard, MixCard, PoolCard, ReluCard, RemoveCard, SoftmaxCard, StackCard, UnitCard, WeightsCard, count, type Cut, type Look } from './Cards';
import { CONVS, FULLS, ROWS, SIDE, buildNet, fieldOf, type Field, type ModelMeta, type Net, type PhotoMeta } from './data';
import './vgg.css';

type View =
  | { at: 'home' }
  | { at: 'conv' | 'relu' | 'pool' | 'full'; layer: number; row: number }
  | { at: 'soft'; index: number }
  | { at: 'stack' | 'weights' | 'remove' };

/* Board geometry, in design pixels. Maps are drawn smaller from block to block, as they are in the network. */
const W = 1600;
const H = 700;
const midY = (r: number) => 150 + r * 48;
const TOP = midY(0) - 20;
const END = midY(ROWS - 1) + 20;
const PHOTO_X = 16;
const PHOTO = 140;
const PHOTO_Y = 166;
const PATCH_Y = 366;
const COLS = (() => {
  const sizes = [40, 34, 30, 30, 26, 26, 24, 24];
  let x = 210;
  return CONVS.map((l, i) => {
    const s = sizes[i];
    const small = sizes[i + 1] ?? 22;
    const at = { s, small, conv: x, relu: x + s + 2, pool: x + 2 * s + 12, end: x + 2 * s + 2 + (l.pooled ? 10 + small : 0) };
    x = at.end + 34;
    return at;
  });
})();
/** Fully connected layers: a strip with every neuron, and ten of them drawn larger beside it. */
const FULL_X = [1158, 1252, 1346];
const STRIP = 28;
const DOT = 18;
const DOT_X = 42;
const OUT_X = 1424;
/** Neurons side by side in a strip: 16 × 256 for 4,096 and 8 × 125 for 1,000. */
const ACROSS = [16, 16, 8];
const unitY = (layer: number, n: number) => TOP + ((Math.floor(n / ACROSS[layer]) + 0.5) / (FULLS[layer].out / ACROSS[layer])) * (END - TOP);
const ALL = Array.from({ length: ROWS }, (_, r) => r);
const MIDS = ALL.map(midY);

const TOUR: Array<TourStep & { view: View; cut?: Cut }> = [
  { view: { at: 'home' }, title: 'This is all of VGG11', text: 'A photo goes in on the left. Eight convolutions look for patterns, three fully connected layers decide, and the answer comes out on the right. Blue is positive, red is negative.' },
  { view: { at: 'conv', layer: 0, row: 3 }, title: 'One small filter', text: 'Every filter in VGG is only 3 by 3. This one looks at 9 pixels in three colours. That is so little that all 27 products fit on the card. Its box on the photo is tiny.' },
  { view: { at: 'relu', layer: 0, row: 3 }, title: 'ReLU after every filter', text: 'Everything below 0 becomes 0. VGG does this after each convolution, so a deep stack of small layers bends the numbers many times.' },
  { view: { at: 'pool', layer: 0, row: 3 }, title: 'Pooling halves the map', text: 'Of every four numbers the largest one stays. The map shrinks from 224 to 112 cells a side. This happens five times, down to 7.' },
  { view: { at: 'stack' }, title: 'Why only small filters?', text: 'Two 3×3 layers in a row see as far as one 5×5 layer, and three see as far as one 7×7. The stack needs fewer weights and has more ReLUs. This is the idea of VGG.' },
  { view: { at: 'conv', layer: 3, row: 4 }, title: 'Later filters mix many maps', text: 'A filter in conv4 reads all 256 maps before it, each with its own 9 weights, and adds everything up. Look at the photo on the left: one cell here already sees 26 by 26 pixels.' },
  { view: { at: 'conv', layer: 7, row: 4 }, left: true, title: 'Deep cells see far', text: 'This is the last convolution. Its filters are still 3 by 3, but one cell now depends on 134 by 134 pixels of the photo. Small steps have added up.' },
  { view: { at: 'full', layer: 0, row: 4 }, left: true, title: 'Then one very big layer', text: 'The last maps become a list of 25,088 numbers. Each of the 4,096 neurons in fc1 has its own weight for every one of them.' },
  { view: { at: 'weights' }, title: 'Where are all the weights?', text: 'The bar at the top shows every weight to scale. The small filters take 7% of it. The first fully connected layer alone takes 77%.' },
  { view: { at: 'full', layer: 2, row: 0 }, left: true, title: 'One neuron per answer', text: 'The last layer has 1,000 neurons, one for each thing VGG can name. This is how the best answer got its score.' },
  { view: { at: 'soft', index: 0 }, left: true, title: 'From scores to shares', text: 'Softmax turns the 1,000 scores into shares that add up to 100%. Small differences in score become large differences in share.' },
  { view: { at: 'remove' }, cut: { layer: 5, level: 1 }, left: true, title: 'Now take maps away', text: 'The strongest 5% of the maps in conv6 are gone. On four of the five photos the first answer changes. Try the same in conv1 to conv5, where it does much less harm.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('vgg/model');
  return model.pack ? <Vgg model={model.pack} /> : <>{model.gate}</>;
}

/* ---------------------------------------------------------------- the photo */

function toCanvas(pixels: Float32Array) {
  const cv = document.createElement('canvas');
  cv.width = cv.height = SIDE;
  const g = cv.getContext('2d')!;
  const im = g.createImageData(SIDE, SIDE);
  for (let i = 0; i < SIDE * SIDE; i++) {
    for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
    im.data[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  return cv;
}
/** The photo, or only the part inside `field`. What lies outside the photo stays empty. */
const Picture = memo(function Picture({ source, field, size }: { source: HTMLCanvasElement; field?: Field; size?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const side = field?.size ?? SIDE;
  const { row = 0, col = 0 } = field ?? {};
  useEffect(() => {
    const cv = ref.current!;
    cv.width = cv.height = side;
    cv.getContext('2d')!.drawImage(source, -col, -row);
  }, [source, side, row, col]);
  return <canvas ref={ref} width={side} height={side} style={size ? { width: size, height: size } : undefined} aria-hidden="true" />;
});
/** The part of a patch that lies on the photo, in percent of the photo. */
function Patch({ row, col, size }: Field) {
  const [top, left] = [Math.max(0, row), Math.max(0, col)];
  const share = (v: number) => `${(v / SIDE) * 100}%`;
  return <span className="nx-window" style={{ left: share(left), top: share(top), width: share(Math.min(SIDE, col + size) - left), height: share(Math.min(SIDE, row + size) - top) }} />;
}
function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`vgg/${id}`);
  const source = useMemo(() => pack && toCanvas(pack.get('pixels').data), [pack]);
  return source ? <Picture source={source} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

/** What the pointer or an open card is looking at. Kept outside the board, so a moving window does not redraw the network. */
interface Seen {
  name: string;
  field: Field;
}
function makeEye() {
  let now: Seen | null = null;
  let tell: (s: Seen | null) => void = () => {};
  return {
    see: (s: Seen | null) => {
      now = s;
      tell(s);
    },
    listen: (f: (s: Seen | null) => void) => {
      tell = f;
      f(now);
      return () => {
        tell = () => {};
      };
    },
  };
}
type Eye = ReturnType<typeof makeEye>;

function PhotoEye({ eye, source, dim }: { eye: Eye; source: HTMLCanvasElement; dim: boolean }) {
  const [seen, setSeen] = useState<Seen | null>(null);
  useEffect(() => eye.listen(setSeen), [eye]);
  const n = seen?.field.size;
  return (
    <>
      <Label x={PHOTO_X + PHOTO / 2} y={PHOTO_Y - 38} w={PHOTO} name="photo" size="(224, 224, 3)" strong={!!seen} dim={dim} />
      <At x={PHOTO_X} y={PHOTO_Y} w={PHOTO} dim={dim}>
        <div className="vg-eye" role="img" aria-label="The photo">
          <Picture source={source} size={PHOTO} />
          {seen && <Patch {...seen.field} />}
        </div>
      </At>
      <At x={PHOTO_X} y={seen ? PATCH_Y : PHOTO_Y + PHOTO + 4} w={PHOTO} dim={dim}>
        {seen ? (
          <div className="vg-patch">
            <Picture source={source} field={seen.field} />
            <p className="vg-says">
              One cell of {seen.name} sees{' '}
              <b style={{ whiteSpace: 'nowrap' }}>
                {n} × {n}
              </b>{' '}
              pixels.
            </p>
          </div>
        ) : (
          <p className="vg-says">Point at any map to see which part of the photo that cell can see.</p>
        )}
      </At>
    </>
  );
}

/* ---------------------------------------------------------------- page */

const WHOLE: Cut = { layer: 5, level: 0 };

function Vgg({ model }: { model: Pack<ModelMeta> }) {
  const { photos, remove } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`vgg/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const source = useMemo(() => photo && toCanvas(photo.get('pixels').data), [photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [cut, setCut] = useState<Cut>(WHOLE);
  return (
    <NetPage
      title="VGG Explainer"
      tagline="See how small filters, stacked deep, take in a whole photo"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setCut((s !== null && TOUR[s].cut) || WHOLE);
      }}
      controls={
        <>
          <div className="vg-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="vg-status" role="status">
            {cut.level > 0 ? (
              <>
                <span>
                  The strongest <strong>{Math.round(remove[cut.level] * 100)}%</strong> of the maps in {CONVS[cut.layer].name} are gone
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut({ ...cut, level: 0 })}>
                  Put them back
                </button>
              </>
            ) : (
              <>
                <span className="xp-muted">Click any picture to see how it was made</span>
                <button type="button" className="xp-btn" onClick={() => setView({ at: 'remove' })}>
                  Take maps away
                </button>
              </>
            )}
          </div>
        </>
      }
      article={<Reading model={model} source={source} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {photo && net && source ? <Board model={model} photo={photo} net={net} source={source} view={view} setView={setView} cut={cut} setCut={setCut} /> : gate}
    </NetPage>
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
const PHOTO_MID = [PHOTO_Y + PHOTO / 2];

function Board({ model, photo, net, source, view, setView, cut, setCut }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; net: Net; source: HTMLCanvasElement; view: View; setView: (v: View) => void; cut: Cut; setCut: (c: Cut) => void }) {
  const [over, setOver] = useState<string | null>(null);
  const [eye] = useState(makeEye);
  const { names, channels, layers, remove, fields } = model.meta;
  const { classes, neurons } = photo.meta;
  const home = view.at === 'home';
  const back = () => setView({ at: 'home' });
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const open = (at: View['at'], layer: number) => ('layer' in view && view.at === at && view.layer === layer ? view.row : null);

  const look = useCallback<Look>((layer, pooled, c) => eye.see({ name: pooled ? `the pool after ${CONVS[layer].name}` : CONVS[layer].name, field: fieldOf(layer, pooled, c.row, c.col) }), [eye]);
  // A closed card leaves no box behind on the photo.
  useEffect(() => {
    if (view.at !== 'conv' && view.at !== 'relu' && view.at !== 'pool') eye.see(null);
  }, [view, eye]);

  const limits = useMemo(() => {
    const top = (maps: Float32Array[]) => Math.max(...maps.map(maxAbs)) * 0.7;
    return { conv: net.conv.map(top), relu: net.relu.map(top), full: net.full.map(maxAbs) };
  }, [net]);
  const units = useMemo(() => neurons.map((l) => l.map((u) => ({ index: u.index, value: Float32Array.of(u.score) }))), [neurons]);
  const unitMids = useMemo(() => neurons.map((l, i) => l.map((u) => unitY(i, u.index))), [neurons]);

  // What stays bright: the opened part and what feeds it.
  const lit = (col: string, row: number): boolean => {
    const before = (i: number) => `${CONVS[i].pooled ? 'pool' : 'relu'}${i}`;
    switch (view.at) {
      case 'home':
        return true;
      case 'conv':
        return col === 'photo' || (col === `conv${view.layer}` && row === view.row) || (view.layer > 0 && col === before(view.layer - 1));
      case 'relu':
        return col === 'photo' || (row === view.row && (col === `conv${view.layer}` || col === `relu${view.layer}`));
      case 'pool':
        return col === 'photo' || (row === view.row && (col === `relu${view.layer}` || col === `pool${view.layer}`));
      case 'full':
        return (col === `full${view.layer}` && (row === view.row || row === -1)) || col === (view.layer ? `full${view.layer - 1}` : 'pool7');
      case 'soft':
        return col === 'full2' || col === 'out';
      case 'stack':
        return col === 'sees';
      case 'weights':
        return col === 'weights';
      case 'remove':
        return col === 'out' || col === `conv${cut.layer}` || col === `relu${cut.layer}`;
    }
  };
  const some = (col: string) => ALL.some((r) => lit(col, r));
  const wire = (on: boolean) => (on ? 'on' : home ? 'idle' : 'off');

  const run = photo.meta.off[cut.layer].runs[cut.level];
  const probs = cut.level ? run.probs : photo.meta.probs;
  const [winner, won] = run.best;
  const best = names[classes[0]];
  const changed = cut.level > 0 && winner !== classes[0];
  const gone = Math.round(remove[cut.level] * CONVS[cut.layer].out);
  const verdict = !cut.level
    ? `With every map in place, VGG11 says ${best}, ${pct(photo.meta.probs[0])}.`
    : `Without ${gone} of the ${CONVS[cut.layer].out} maps of ${CONVS[cut.layer].name}, it ${
        changed ? `says ${names[winner]}, ${pct(won)}. The share of ${best} went from ${pct(photo.meta.probs[0])} to ${pct(probs[0])}.` : `still says ${best}. Its share went from ${pct(photo.meta.probs[0])} to ${pct(won)}.`
      }`;
  /** A card goes to the right of its column where it fits, else to the left of what feeds that column. */
  const cardX = (right: number, left: number, w: number) => (right + 22 + w < OUT_X - 10 ? right + 22 : left - 22 - w);
  const cardY = (row: number, h: number) => Math.max(108, Math.min(midY(row) - h / 2, H - 12 - h));
  /** Left edge of the maps that feed a convolution. */
  const from = (i: number) => (i ? COLS[i - 1].end - COLS[i - 1][CONVS[i - 1].pooled ? 'small' : 's'] : PHOTO_X + PHOTO);

  return (
    <Stage width={W} height={H} label="VGG11, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <Fan x1={PHOTO_X + PHOTO} x2={COLS[0].conv} from={PHOTO_MID} to={MIDS} row={open('conv', 0) ?? overRow('conv0')} off={!home} />
        {CONVS.map((l, i) => (
          <g key={l.name}>
            {i > 0 && <Fan x1={COLS[i - 1].end} x2={COLS[i].conv} from={MIDS} to={MIDS} row={open('conv', i) ?? overRow(`conv${i}`)} off={!home} />}
            {l.pooled && ALL.map((r) => <Wire key={r} d={`M${COLS[i].relu + COLS[i].s} ${midY(r)}H${COLS[i].pool}`} state={wire((open('pool', i) ?? overRow(`pool${i}`)) === r)} />)}
          </g>
        ))}
        {FULLS.map((l, i) => {
          const row = open('full', i) ?? overRow(`full${i}`);
          return (
            <g key={l.name}>
              <Fan x1={i ? FULL_X[i - 1] + DOT_X + DOT : COLS[7].end} x2={FULL_X[i]} from={MIDS} to={unitMids[i]} row={row} off={!home} />
              {ALL.map((r) => (
                <Wire key={r} d={curve(FULL_X[i] + STRIP, unitMids[i][r], FULL_X[i] + DOT_X, midY(r))} state={wire(row === r)} />
              ))}
            </g>
          );
        })}
        {ALL.map((r) => (
          <Wire key={r} d={`M${FULL_X[2] + DOT_X + DOT} ${midY(r)}H${OUT_X}`} state={wire((view.at === 'soft' && view.index === r) || overRow('out') === r)} />
        ))}
      </Wires>

      {/* Every weight, to scale. */}
      <At x={PHOTO_X} y={8} w={W - 2 * PHOTO_X} dim={!home && !lit('weights', 0)}>
        <button type="button" data-nav="" tabIndex={-1} className="vg-budget" onClick={() => setView({ at: 'weights' })} aria-label="Where the weights sit, to scale">
          {layers.map((l, i) => (
            <span key={i} data-conv={i < 8 || undefined} style={{ flex: `${l.weights} 0 0px` }}>
              {i >= 8 && `${FULLS[i - 8].name}${i === 8 ? `: ${count(l.weights)} of the ${Math.round(model.meta.total / 1e6)} million weights` : i === 9 ? `: ${count(l.weights)}` : ''}`}
            </span>
          ))}
        </button>
      </At>
      <At x={PHOTO_X} y={38} w={420} className="nx-note" dim={!home && !lit('weights', 0)}>
        <b>Every weight, to scale.</b> The dark part is all 8 convolutions together.
      </At>

      <PhotoEye eye={eye} source={source} dim={!lit('photo', 0)} />

      {CONVS.map((l, i) => {
        const c = COLS[i];
        const strong = ('layer' in view && view.at !== 'full' && view.layer === i) || (view.at === 'remove' && cut.layer === i);
        return (
          <div key={l.name}>
            <Label x={c.conv + c.s + 1} y={72} w={100} name={`${l.name} + relu`} size={`(${l.side}, ${l.side}, ${l.out})`} strong={strong} dim={!some(`conv${i}`) && !some(`relu${i}`)} />
            {l.pooled && <Label x={c.pool + c.small / 2} y={108} w={50} name="pool" strong={open('pool', i) !== null} dim={!some(`pool${i}`)} />}
            {(['conv', 'relu', 'pool'] as const).map((kind) =>
              net[kind][i]?.map((m, r) => {
                const pooled = kind === 'pool';
                const size = pooled ? c.small : c.s;
                const side = pooled ? l.pooled! : l.side;
                return (
                  <Neuron
                    key={`${kind}${r}`}
                    x={c[kind]}
                    y={midY(r) - size / 2}
                    size={size}
                    data={m}
                    rows={side}
                    cols={side}
                    limit={kind === 'conv' ? limits.conv[i] : limits.relu[i]}
                    label={`${kind === 'conv' ? l.name : `${l.name} after ${pooled ? 'max pooling' : 'ReLU'}`}, channel ${channels[i][r]}`}
                    dim={!lit(kind + i, r)}
                    active={open(kind, i) === r}
                    onOver={(on) => {
                      hover(`${kind}${i}:${r}`)(on);
                      if (home) {
                        if (on) look(i, pooled, { row: side >> 1, col: side >> 1 });
                        else eye.see(null);
                      }
                    }}
                    onCell={home ? (cell) => look(i, pooled, cell) : undefined}
                    onOpen={() => setView({ at: kind, layer: i, row: r })}
                  />
                );
              }),
            )}
            {cut.level > 0 &&
              cut.layer === i &&
              photo.meta.off[i].rank.map((rank, r) => rank < gone && <At key={r} x={c.relu} y={midY(r) - c.s / 2} w={c.s} h={c.s} className="vg-gone" dim={!home && view.at !== 'remove'} />)}
            <At x={c.conv + c.s - 39} y={H - 78} w={80} dim={!home && !lit('sees', 0)}>
              <button type="button" data-nav="" tabIndex={-1} className="vg-sees" onClick={() => setView({ at: 'stack' })} aria-label={`One cell of ${l.name} sees ${fieldOf(i, false, 0, 0).size} pixels a side`}>
                <span className="vg-eye">
                  <Picture source={source} />
                  <Patch {...fieldOf(i, false, fields[i][0], fields[i][0])} />
                </span>
                {fieldOf(i, false, 0, 0).size} px
              </button>
            </At>
          </div>
        );
      })}
      <At x={PHOTO_X} y={H - 74} w={170} className="nx-note" dim={!home && !lit('sees', 0)}>
        <b>What one cell sees.</b> The filters stay 3×3, but each layer sees more of the photo.
      </At>

      {FULLS.map((l, i) => (
        <div key={l.name}>
          <Label x={FULL_X[i] + (DOT_X + DOT) / 2} y={72} w={90} name={l.name} size={`(${l.out})`} strong={view.at === 'full' && view.layer === i} dim={!some(`full${i}`)} />
          <Neuron x={FULL_X[i]} y={TOP} size={STRIP} height={END - TOP} data={net.full[i]} rows={l.out / ACROSS[i]} cols={ACROSS[i]} limit={limits.full[i]} label={`All ${l.out.toLocaleString('en')} neurons of ${l.name}`} dim={!lit(`full${i}`, -1)} />
          {units[i].map((u, r) => (
            <Neuron
              key={r}
              x={FULL_X[i] + DOT_X}
              y={midY(r) - DOT / 2}
              size={DOT}
              data={u.value}
              rows={1}
              cols={1}
              limit={limits.full[i]}
              label={i === 2 ? `Score for ${names[u.index]}, ${num(u.value[0])}` : `${l.name}, neuron ${u.index}, ${num(u.value[0])}`}
              dim={!lit(`full${i}`, r)}
              active={open('full', i) === r}
              onOver={hover(`full${i}:${r}`)}
              onOpen={() => setView({ at: 'full', layer: i, row: r })}
            />
          ))}
        </div>
      ))}
      {home && !changed && (
        <Note x={FULL_X[0]} y={H - 74} w={250}>
          Each strip shows every neuron. The ten squares beside it are the strongest ones.
        </Note>
      )}

      <Label x={OUT_X + 50} y={72} w={100} name="softmax" size="(1000)" strong={view.at === 'soft'} dim={!lit('out', 0)} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 6} y={midY(j) - 15} w={W - OUT_X - 14} dim={!lit('out', j)}>
          <button type="button" data-nav="" tabIndex={-1} className="vg-out" data-on={(view.at === 'soft' && view.index === j) || undefined} onClick={() => setView({ at: 'soft', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} aria-label={`${names[c]}, ${pct(probs[j])}`}>
            <span>
              {names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 150, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {changed && lit('out', 0) && (
        <At x={OUT_X + 6} y={END + 10} w={W - OUT_X - 14}>
          <strong>
            Now it says {names[winner]}, {pct(won)}
          </strong>
        </At>
      )}

      {view.at === 'conv' && view.layer === 0 && <FirstCard x={COLS[0].conv + COLS[0].s + 22} y={cardY(view.row, 400)} net={net} row={view.row} channel={channels[0][view.row]} look={look} onClose={back} />}
      {view.at === 'conv' && view.layer > 0 && <MixCard x={cardX(COLS[view.layer].conv + COLS[view.layer].s, from(view.layer), 572)} y={112} w={572} net={net} photo={photo} layer={view.layer} row={view.row} channel={channels[view.layer][view.row]} look={look} onClose={back} />}
      {view.at === 'relu' && <ReluCard x={cardX(COLS[view.layer].relu + COLS[view.layer].s, COLS[view.layer].conv, 540)} y={cardY(view.row, 350)} net={net} layer={view.layer} row={view.row} look={look} onClose={back} />}
      {view.at === 'pool' && <PoolCard x={cardX(COLS[view.layer].end, COLS[view.layer].relu, 560)} y={cardY(view.row, 350)} net={net} layer={view.layer} row={view.row} look={look} onClose={back} />}
      {view.at === 'full' && <UnitCard x={(view.layer ? FULL_X[view.layer - 1] : COLS[7].pool) - 562} y={112} w={540} model={model} photo={photo} layer={view.layer} row={view.row} onClose={back} />}
      {view.at === 'soft' && <SoftmaxCard x={FULL_X[2] - 542} y={112} w={520} model={model} photo={photo} index={view.index} onClose={back} />}
      {view.at === 'stack' && <StackCard x={330} y={112} w={650} onClose={back} />}
      {view.at === 'weights' && <WeightsCard x={330} y={74} w={600} model={model} onClose={back} />}
      {view.at === 'remove' && <RemoveCard x={cut.layer < 4 ? 780 : 180} y={112} w={560} model={model} cut={cut} onCut={setCut} verdict={verdict} onClose={back} />}
    </Stage>
  );
}

/* ---------------------------------------------------------------- article */

function Reading({ model, source, credit }: { model: Pack<ModelMeta>; source: HTMLCanvasElement | null; credit: string }) {
  const { family } = model.meta;
  const vggs = family.filter((f) => f.convs.length);
  const million = (n: number) => `${(n / 1e6).toFixed(1)} million`;
  const [v11, v19] = [vggs[0], vggs[vggs.length - 1]];
  return (
    <>
      <div className="vg-lead">
        <h2>What is VGG?</h2>
        {source && (
          <div className="vg-photo-big">
            <Picture source={source} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          VGG is a network that names what is in a picture. Karen Simonyan and Andrew Zisserman made it in 2014 at the Visual Geometry Group in
          Oxford, which gave it its name. They asked one question: what happens if you keep every filter as small as possible and only make the
          network deeper?
        </p>
        <p>
          <a href="#/alexnet">AlexNet</a>, two years earlier, began with filters of 11 by 11. VGG11 uses 3 by 3 everywhere. One such filter sees very
          little, but the next layer looks at the results of the first, so it sees a bit further. After eight convolutions and the poolings between
          them, one cell depends on 134 by 134 pixels.
        </p>
        <p>
          In the 2014 ImageNet contest VGG came second at naming pictures, behind <a href="#/googlenet">GoogLeNet</a>, and first at finding where
          the object is. Its plain design made it easy to reuse, and many later systems were first built on it.
        </p>
      </div>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Point at a cell of any map and the photo shows what that cell can see. Click a map to see how it was made. Escape
        or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key /> and for filter weights <Key scale="weight" low="negative" high="positive" />
      </p>
      <h2>From VGG11 to VGG19</h2>
      <p>
        The number counts the layers with weights: convolutions plus three fully connected layers. All versions have five blocks with a pooling
        after each. The deeper ones only add more 3 by 3 layers inside the blocks.
      </p>
      <div className="vg-scroll">
        <table className="vg-table">
          <thead>
            <tr>
              <th scope="col">Network</th>
              <th scope="col">Convolutions per block</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiplications</th>
              <th scope="col">Right first time</th>
              <th scope="col">Right in five</th>
            </tr>
          </thead>
          <tbody>
            {vggs.map((s) => (
              <tr key={s.name}>
                <th scope="row">{s.name}</th>
                <td>{s.convs.join(', ')}</td>
                <td>{million(s.params)}</td>
                <td>{s.ops.toFixed(1)} billion</td>
                <td>{s.top1.toFixed(1)}%</td>
                <td>{s.top5.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        VGG19 does {(v19.ops / v11.ops).toFixed(1)} times the work of VGG11, but has only {Math.round((v19.params / v11.params - 1) * 100)}% more weights. The extra layers are small.
        Nearly all weights sit in the three fully connected layers, and those are the same in every version.
      </p>
      <h2>What came of the big layers</h2>
      <p>
        The first fully connected layer needs 25,088 × 4,096 weights, or 102.8 million. GoogLeNet left such layers out and averaged each of its last
        maps to one number instead. It reached a similar score with a small part of the weights.
      </p>
      <div className="vg-scroll">
        <table className="vg-table">
          <thead>
            <tr>
              <th scope="col">Network</th>
              <th scope="col">Year</th>
              <th scope="col">Weights</th>
              <th scope="col">In fully connected layers</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {['AlexNet', 'VGG11', 'GoogLeNet'].map((name) => {
              const s = family.find((f) => f.name === name)!;
              return (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td>{s.year}</td>
                  <td>{million(s.params)}</td>
                  <td>{Math.round((s.full / s.params) * 100)}%</td>
                  <td>{s.top1.toFixed(1)}%</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Sizes are counted from torchvision's models and include the biases. “Right first time” is the share of ImageNet validation photos where the
        best guess was correct, and “right in five” where the answer was among the five best guesses, as published with torchvision's weights.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's VGG11 with its ImageNet weights. Your browser calculates the first convolution, every ReLU, every pooling and
        which part of the photo a cell sees. The rest, and every run with maps removed, was saved from PyTorch, because the full model is a file of
        507 MB. So you can explore these five photos, but not add your own.
      </p>
      <p>
        The box shows every pixel that can change a cell. Pixels near its middle reach the cell along many more paths than pixels at its edge, so
        they usually matter more.
      </p>
      <p>
        VGG can be unsure or wrong about photos like these. The rocket, for example, gets “drilling platform” as its best guess. Its 1,000 answers
        have fixed names, and the page shows whatever it said.
      </p>
      <p>torchvision also has versions of VGG with batch norm after each convolution. The one here is without it, as in the 2014 paper.</p>
    </>
  );
}
