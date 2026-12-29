import { memo, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, colorOf, css, maxAbs, num, pct, usePack, useTheme } from '../../ui';
import { FirstCard, MixCard, PoolCard, ReluCard, SoftmaxCard, UnitCard, WeightsCard, count } from './Cards';
import { CONVS, FULLS, ROWS, buildNet, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import './alexnet.css';

type View =
  | { at: 'home' }
  | { at: 'conv'; layer: number; row: number; color: number }
  | { at: 'relu' | 'pool' | 'full'; layer: number; row: number }
  | { at: 'soft'; index: number }
  | { at: 'weights' };

/* Board geometry, in design pixels. */
const W = 1600;
const H = 764;
const S = 38;
const TOP = 84;
const GAP = 52;
const rowY = (r: number) => TOP + r * GAP;
const midY = (r: number) => rowY(r) + S / 2;
const END = rowY(ROWS - 1) + S;
const INPUT_X = 36;
const inputY = (c: number) => midY(1.5 + c * 3) - 24;
/** Left edge of each convolution, its ReLU and its pooling. */
const HOME = (() => {
  let x = 130;
  return CONVS.map((l) => {
    const at = { conv: x, relu: x + 54, pool: x + 108 };
    x += (l.pooled ? 108 : 54) + 92;
    return at;
  });
})();
/** Fully connected layers: a strip with every neuron, and ten of them drawn larger beside it. */
const FULL_X = [1030, 1146, 1262];
const STRIP = 32;
const DOT = 18;
const DOT_X = 48;
const OUT_X = 1380;
/** Neurons side by side in a strip: 16 × 256 for 4,096 and 8 × 125 for 1,000. */
const ACROSS = [16, 16, 8];
const unitY = (layer: number, n: number) => TOP + ((Math.floor(n / ACROSS[layer]) + 0.5) / (FULLS[layer].out / ACROSS[layer])) * (END - TOP);
/** Weight squares stand on one line and share one scale: area is the number of weights. */
const BASE = 742;
const squareOf = (weights: number) => Math.sqrt(weights / 37748736) * 92;

const TOUR: Array<TourStep & { view: View; cut?: Cut }> = [
  { view: { at: 'home' }, title: 'This is all of AlexNet', text: 'A photo goes in on the left. Five convolution layers look for patterns, three fully connected layers decide, and the answer comes out on the right. Blue is positive, red is negative.' },
  { view: { at: 'conv', layer: 0, row: 5, color: 0 }, title: 'Big filters look first', text: 'A square of 11 by 11 weights moves over each colour of the photo, 4 pixels at a time. At every stop it multiplies and adds. The three results and a bias make one map.' },
  { view: { at: 'relu', layer: 0, row: 5 }, title: 'ReLU drops what is below 0', text: 'Older networks mostly used smooth curves here. This simple cut is quick to work out, and it helped AlexNet learn several times faster.' },
  { view: { at: 'pool', layer: 0, row: 5 }, title: 'Pooling shrinks the map', text: 'Only the largest number of each small window is kept. The map goes from 55 to 27 cells a side but keeps what stood out.' },
  { view: { at: 'conv', layer: 2, row: 4, color: 0 }, title: 'Later filters mix many maps', text: 'A filter in the third convolution reads all 192 maps before it, each with its own small square of weights. Everything is added into one new map. That is how simple patterns become richer ones.' },
  { view: { at: 'full', layer: 0, row: 4 }, title: 'Every value meets every neuron', text: 'The last maps become one list of 9,216 numbers. Each of the 4,096 neurons in this layer has a weight for every one of them. Watch the sum grow, input by input.' },
  { view: { at: 'full', layer: 2, row: 0 }, left: true, title: 'One neuron per answer', text: 'The last layer has 1,000 neurons, one for each thing AlexNet can name. This is how the best answer got its score.' },
  { view: { at: 'soft', index: 0 }, left: true, title: 'From scores to shares', text: 'Softmax turns the 1,000 scores into shares that add up to 100%. Small differences in score become large differences in share.' },
  { view: { at: 'weights' }, left: true, title: 'Where are all the weights?', text: 'Look at the teal squares under the network. Their area is the number of weights. Of 61 million, 96% sit in the three fully connected layers. The convolutions, which do the looking, have only 4%.' },
  { view: { at: 'weights' }, cut: { group: 'full', level: 2 }, left: true, title: 'Now remove most of them', text: 'Three quarters of the fully connected weights are now 0: about 44 million. Watch the answers on the right. Then cut the convolutions the same way. That removes far fewer weights but hurts far more.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('alexnet/model');
  return model.pack ? <AlexNet model={model.pack} /> : <>{model.gate}</>;
}

function PhotoCanvas({ pixels, size = 224 }: { pixels: Float32Array; size?: number }) {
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
  const { pack } = usePack<PhotoMeta>(`alexnet/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

const WHOLE: Cut = { group: 'full', level: 0 };
const GROUP_NAME = { full: 'fully connected', conv: 'convolution' };

function AlexNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`alexnet/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [cut, setCut] = useState<Cut>(WHOLE);
  return (
    <NetPage
      title="AlexNet Explainer"
      tagline="See the network that started the deep learning boom"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setCut((s !== null && TOUR[s].cut) || WHOLE);
      }}
      controls={
        <>
          <div className="ax-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="ax-status" role="status">
            {cut.level > 0 ? (
              <>
                <span>
                  Only the largest <strong>{Math.round(model.meta.keep[cut.level] * 100)}%</strong> of {GROUP_NAME[cut.group]} weights are left
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut({ ...cut, level: 0 })}>
                  Put them back
                </button>
              </>
            ) : (
              <span className="xp-muted">Click any picture to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {photo && net ? <Board model={model} photo={photo} net={net} view={view} setView={setView} cut={cut} setCut={setCut} /> : gate}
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
const ALL = Array.from({ length: ROWS }, (_, r) => r);
const MIDS = ALL.map(midY);
const INPUT_MIDS = [0, 1, 2].map((c) => inputY(c) + 24);

function Scale({ x, w, limit }: { x: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={END + 12} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--soft)' }}>
        <span>{num(-limit, 1)}</span>
        <span>{num(limit, 1)}</span>
      </div>
    </At>
  );
}

function Board({ model, photo, net, view, setView, cut, setCut }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; net: Net; view: View; setView: (v: View) => void; cut: Cut; setCut: (c: Cut) => void }) {
  const [over, setOver] = useState<string | null>(null);
  const { names, channels, layers, keep, kept } = model.meta;
  const { classes, neurons } = photo.meta;
  const home = view.at === 'home';
  const first = view.at === 'conv' && view.layer === 0 ? view : null;
  const back = () => setView({ at: 'home' });
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);

  // Opening a first filter makes room for the three in-between results, and the rest of the network moves over.
  const shift = (x: number) => (first ? 356 + ((x - HOME[0].conv) * (OUT_X - 356)) / (OUT_X - HOME[0].conv) : x);
  const cx = HOME.map((c) => ({ conv: shift(c.conv), relu: shift(c.relu), pool: shift(c.pool) }));
  const fx = FULL_X.map(shift);
  /** The last column of a convolution group. */
  const lastX = (i: number) => (CONVS[i].pooled ? cx[i].pool : cx[i].relu);

  const limits = useMemo(() => {
    const top = (maps: Float32Array[]) => Math.max(...maps.map(maxAbs)) * 0.7;
    return { conv: net.conv.map(top), relu: net.relu.map(top), full: net.full.map(maxAbs) };
  }, [net]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);
  const units = useMemo(() => neurons.map((l) => l.map((u) => ({ index: u.index, value: Float32Array.of(u.score) }))), [neurons]);
  const unitMids = useMemo(() => neurons.map((l, i) => l.map((u) => unitY(i, u.index))), [neurons]);

  // What stays bright: the opened part and what feeds it.
  const lit = (col: string, row: number): boolean => {
    const before = (i: number) => `${CONVS[i].pooled ? 'pool' : 'relu'}${i}`;
    switch (view.at) {
      case 'home':
        return true;
      case 'conv':
        return (col === `conv${view.layer}` && row === view.row) || col === (view.layer ? before(view.layer - 1) : 'input');
      case 'relu':
        return row === view.row && (col === `conv${view.layer}` || col === `relu${view.layer}`);
      case 'pool':
        return row === view.row && (col === `relu${view.layer}` || col === `pool${view.layer}`);
      case 'full':
        return (col === `full${view.layer}` && (row === view.row || row === -1)) || col === (view.layer ? `full${view.layer - 1}` : 'pool4');
      case 'soft':
        return col === 'full2' || col === 'out';
      case 'weights':
        return col === 'out' || col === 'weights';
    }
  };
  const some = (col: string) => ALL.some((r) => lit(col, r));
  const wire = (on: boolean) => (on ? 'on' : home ? 'idle' : 'off');

  const run = photo.meta.cuts[cut.group][cut.level];
  const probs = cut.level ? run.probs : photo.meta.probs;
  const [winner, won] = run.best;
  const best = names[classes[0]];
  const changed = cut.level > 0 && winner !== classes[0];
  const verdict = !cut.level
    ? `With every weight in place, AlexNet says ${best}, ${pct(photo.meta.probs[0])}. Choose a smaller share to cut.`
    : changed
      ? `For this photo it now says ${names[winner]}, ${pct(won)}. The share of ${best} fell from ${pct(photo.meta.probs[0])} to ${pct(probs[0])}.`
      : `For this photo it still says ${best}. Its share went from ${pct(photo.meta.probs[0])} to ${pct(won)}.`;
  /** A card goes to the right of its column where it fits, else to the left of what feeds that column. */
  const cardX = (col: number, w: number, gap: number) => (col + S + 26 + w < OUT_X - 10 ? col + S + 26 : Math.max(10, col - w - gap));
  const cardY = (row: number, h: number) => Math.max(66, Math.min(midY(row) - h / 2, 596 - h));
  const size = (n: number, c: number) => `(${n}, ${n}, ${c})`;

  return (
    <Stage width={W} height={H} label="AlexNet, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        {!first && <Fan x1={INPUT_X + 48} x2={cx[0].conv} from={INPUT_MIDS} to={MIDS} row={overRow('conv0')} off={!home} />}
        {first && (
          <>
            {[0, 1, 2].map((c) => (
              <g key={c}>
                <Wire d={`M${INPUT_X + 48} ${INPUT_MIDS[c]}H176`} state="on" flow />
                <Wire d={curve(224, INPUT_MIDS[c], 288, midY(first.row))} state="on" flow />
              </g>
            ))}
            <Wire d={`M310 ${midY(first.row)}H${cx[0].conv}`} state="on" flow />
          </>
        )}
        {CONVS.map((l, i) => (
          <g key={l.name}>
            {i > 0 && <Fan x1={lastX(i - 1) + S} x2={cx[i].conv} from={MIDS} to={MIDS} row={view.at === 'conv' && view.layer === i ? view.row : overRow(`conv${i}`)} off={!home} />}
            {ALL.map((r) => (
              <g key={r}>
                <Wire d={`M${cx[i].conv + S} ${midY(r)}H${cx[i].relu}`} state={wire((view.at === 'relu' && view.layer === i && view.row === r) || overRow(`relu${i}`) === r)} />
                {l.pooled && <Wire d={`M${cx[i].relu + S} ${midY(r)}H${cx[i].pool}`} state={wire((view.at === 'pool' && view.layer === i && view.row === r) || overRow(`pool${i}`) === r)} />}
              </g>
            ))}
          </g>
        ))}
        {FULLS.map((l, i) => {
          const row = view.at === 'full' && view.layer === i ? view.row : overRow(`full${i}`);
          return (
            <g key={l.name}>
              <Fan x1={i ? fx[i - 1] + DOT_X + DOT : lastX(4) + S} x2={fx[i]} from={MIDS} to={unitMids[i]} row={row} off={!home} />
              {ALL.map((r) => (
                <Wire key={r} d={curve(fx[i] + STRIP, unitMids[i][r], fx[i] + DOT_X, midY(r))} state={wire(row === r)} />
              ))}
            </g>
          );
        })}
        {ALL.map((r) => (
          <Wire key={r} d={`M${fx[2] + DOT_X + DOT} ${midY(r)}H${OUT_X}`} state={wire((view.at === 'soft' && view.index === r) || overRow('out') === r)} />
        ))}
      </Wires>

      <Label x={(cx[0].conv + lastX(4) + S) / 2} y={4} w={360} name="5 convolution layers look for patterns" dim={!home} />
      <Label x={(fx[0] + fx[2] + DOT_X + DOT) / 2} y={4} w={300} name="3 fully connected layers decide" dim={!home} />

      <Label x={INPUT_X + 24} y={30} w={100} name="photo" size="(224, 224, 3)" strong={!!first} dim={!lit('input', 0)} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={48} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!lit('input', c)} active={first?.color === c} onOpen={first ? () => setView({ ...first, color: c }) : undefined} />
          <Label x={INPUT_X + 24} y={inputY(c) + 52} w={70} name={name} dim={!lit('input', c)} />
        </div>
      ))}
      {first && (
        <>
          <Label x={200} y={30} w={100} name="in between" size="(55, 55, 3)" strong />
          {net.parts[first.row].map((m, c) => (
            <Neuron key={c} x={176} y={inputY(c)} size={48} data={m} rows={55} cols={55} limit={Math.max(...net.parts[first.row].map(maxAbs))} label={`Result for ${['red', 'green', 'blue'][c]}`} active={first.color === c} onOpen={() => setView({ ...first, color: c })} />
          ))}
          <At x={288} y={midY(first.row) - 11}>
            <span className="ax-dot">+</span>
          </At>
          <Note x={120} y={END + 10} w={220} align="center">
            The three results and the bias, {num(net.bias[0][first.row], 3)}, add up to one map. Click one to see its sum.
          </Note>
        </>
      )}

      {CONVS.map((l, i) =>
        (
          [
            ['conv', l.name, net.conv[i], l.side, size(l.side, l.out), limits.conv[i]],
            ['relu', 'relu', net.relu[i], l.side, undefined, limits.relu[i]],
            ['pool', 'max_pool', net.pool[i], l.pooled, l.pooled && size(l.pooled, l.out), limits.relu[i]],
          ] as const
        ).map(
          ([kind, name, maps, side, shape, limit]) =>
            maps && (
              <div key={kind + i}>
                <Label x={cx[i][kind] + S / 2} y={kind === 'relu' ? 60 : 30} w={kind === 'relu' ? 50 : 96} name={name} size={shape || undefined} strong={view.at === kind && view.layer === i} dim={!some(kind + i)} />
                {maps.map((m, r) => (
                  <Neuron
                    key={r}
                    x={cx[i][kind]}
                    y={rowY(r)}
                    size={S}
                    data={m}
                    rows={side!}
                    cols={side!}
                    limit={limit}
                    label={`${kind === 'conv' ? l.name : `${l.name} after ${kind === 'relu' ? 'ReLU' : 'max pooling'}`}, channel ${channels[i][r]}`}
                    dim={!lit(kind + i, r)}
                    active={view.at === kind && view.layer === i && view.row === r}
                    onOver={hover(`${kind}${i}:${r}`)}
                    onOpen={() => setView(kind === 'conv' ? { at: 'conv', layer: i, row: r, color: 0 } : { at: kind, layer: i, row: r })}
                  />
                ))}
              </div>
            ),
        ),
      )}

      {FULLS.map((l, i) => (
        <div key={l.name}>
          <Label x={fx[i] + (DOT_X + DOT) / 2} y={30} w={90} name={l.name} size={`(${l.out})`} strong={view.at === 'full' && view.layer === i} dim={!some(`full${i}`)} />
          <Neuron x={fx[i]} y={TOP} size={STRIP} height={END - TOP} data={net.full[i]} rows={l.out / ACROSS[i]} cols={ACROSS[i]} limit={limits.full[i]} label={`All ${l.out.toLocaleString('en')} neurons of ${l.name}`} dim={!lit(`full${i}`, -1)} />
          {units[i].map((u, r) => (
            <Neuron
              key={r}
              x={fx[i] + DOT_X}
              y={midY(r) - DOT / 2}
              size={DOT}
              data={u.value}
              rows={1}
              cols={1}
              limit={limits.full[i]}
              label={i === 2 ? `Score for ${names[u.index]}, ${num(u.value[0])}` : `${l.name}, neuron ${u.index}, ${num(u.value[0])}`}
              dim={!lit(`full${i}`, r)}
              active={view.at === 'full' && view.layer === i && view.row === r}
              onOver={hover(`full${i}:${r}`)}
              onOpen={() => setView({ at: 'full', layer: i, row: r })}
            />
          ))}
        </div>
      ))}

      <Label x={OUT_X + 50} y={30} w={100} name="softmax" size="(1000)" strong={view.at === 'soft'} dim={!lit('out', 0)} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 6} y={rowY(j) + 4} w={W - OUT_X - 16} dim={!lit('out', j)}>
          <button type="button" data-nav="" tabIndex={-1} className="ax-out" data-on={(view.at === 'soft' && view.index === j) || undefined} onClick={() => setView({ at: 'soft', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} aria-label={`${names[c]}, ${pct(probs[j])}`}>
            <span>
              {names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 150, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {changed && (
        <At x={OUT_X + 6} y={END + 10} w={W - OUT_X - 16}>
          <strong>
            Now it says {names[winner]}, {pct(won)}
          </strong>
        </At>
      )}

      {home && (
        <>
          {CONVS.map((l, i) => (
            <Scale key={l.name} x={cx[i].conv} w={lastX(i) + S - cx[i].conv} limit={limits.conv[i]} />
          ))}
          {!changed && (
            <Note x={fx[0]} y={END + 8} w={350}>
              Each strip shows every neuron. The ten squares beside it are the strongest ones.
            </Note>
          )}
        </>
      )}

      {(home || view.at === 'weights') && (
        <Note x={898} y={BASE - 78} w={104} align="right">
          The area of a teal square is the number of <b>weights</b> in that layer.
        </Note>
      )}
      {layers.map((l, i) => {
        const conv = i < 5;
        const group = conv ? 'conv' : 'full';
        const s = squareOf(l.weights);
        const mid = conv ? cx[i].conv + S / 2 : fx[i - 5] + (DOT_X + DOT) / 2;
        const on = cut.level > 0 && cut.group === group;
        const left = on ? kept[group][cut.level] / layers.reduce((t, x, k) => t + (k < 5 === conv ? x.weights : 0), 0) : 1;
        const name = conv ? CONVS[i].name : FULLS[i - 5].name;
        return (
          <At key={name} x={mid - 52} y={BASE - 98} w={104} h={114} dim={!home && view.at !== 'weights'}>
            <button type="button" data-nav="" tabIndex={-1} className="ax-weight" onClick={() => setView({ at: 'weights' })} aria-label={`${name}, ${count(l.weights)} weights${on ? `, ${Math.round(keep[cut.level] * 100)}% kept` : ''}`}>
              <span style={{ width: s, height: s }} data-cut={on || undefined}>
                <i style={{ transform: `scale(${Math.sqrt(left)})` }} />
              </span>
              {count(l.weights * left)}
            </button>
          </At>
        );
      })}

      {first && <FirstCard x={cx[0].conv + S + 26} y={cardY(first.row, 330)} w={884} net={net} row={first.row} channel={channels[0][first.row]} color={first.color} onClose={back} />}
      {view.at === 'conv' && view.layer > 0 && <MixCard x={cardX(cx[view.layer].conv, 584, 130)} y={62} w={584} net={net} photo={photo} layer={view.layer} row={view.row} channel={channels[view.layer][view.row]} onClose={back} />}
      {view.at === 'relu' && <ReluCard x={cardX(cx[view.layer].relu, 560, 76)} y={cardY(view.row, 300)} net={net} layer={view.layer} row={view.row} onClose={back} />}
      {view.at === 'pool' && <PoolCard x={cardX(cx[view.layer].pool, 580, 76)} y={cardY(view.row, 320)} net={net} layer={view.layer} row={view.row} onClose={back} />}
      {view.at === 'full' && <UnitCard x={(view.layer ? fx[view.layer - 1] : lastX(4)) - 560} y={78} w={540} model={model} photo={photo} layer={view.layer} row={view.row} onClose={back} />}
      {view.at === 'soft' && <SoftmaxCard x={fx[2] - 540} y={78} w={520} model={model} photo={photo} index={view.index} onClose={back} />}
      {view.at === 'weights' && <WeightsCard x={770} y={110} w={584} model={model} cut={cut} onCut={setCut} verdict={verdict} onClose={back} />}
    </Stage>
  );
}

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { sizes, layers, total, top1, top5 } = model.meta;
  const million = (n: number) => `${(n / 1e6).toFixed(1)} million`;
  return (
    <>
      <div className="ax-lead">
        <h2>What is AlexNet?</h2>
        {photo && (
          <div className="ax-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          AlexNet is a network that names what is in a picture. It has eight layers with weights: five convolutions that look for patterns, and
          three fully connected layers that turn those patterns into one of 1,000 answers.
        </p>
        <p>
          It was made by Alex Krizhevsky, Ilya Sutskever and Geoffrey Hinton at the University of Toronto. In 2012 it won the ImageNet contest by a
          wide margin. The winning entry averaged several of these networks. The right answer was missing from its five best guesses for 15.3% of the
          pictures, against 26.2% for the next best entry. After that, most of the field moved to deep networks.
        </p>
        <p>
          Few of its parts were new. What was new was the size, and what made it possible: 1.2 million labelled pictures, two graphics cards that
          trained it for five to six days, ReLU to learn faster, and dropout, which switches off random neurons during training so the network does
          not learn its pictures by heart. Dropout is only used in training, so it is not in the picture above.
        </p>
      </div>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Point at a picture to see what feeds it, and click it to see how it was made. Escape or a click on empty space
        brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key /> and for filter weights <Key scale="weight" low="negative" high="positive" />
      </p>
      <h2>Where the weights are</h2>
      <div className="ax-scroll">
        <table className="ax-table">
          <thead>
            <tr>
              <th scope="col">Layer</th>
              <th scope="col">Filter</th>
              <th scope="col">Output</th>
              <th scope="col">Weights and biases</th>
              <th scope="col">Share</th>
            </tr>
          </thead>
          <tbody>
            {layers.map((l, i) => (
              <tr key={i}>
                <th scope="row">{i < 5 ? CONVS[i].name : FULLS[i - 5].name}</th>
                <td>{i < 5 ? `${CONVS[i].size}×${CONVS[i].size}` : 'none'}</td>
                <td>{i < 5 ? `${CONVS[i].side}×${CONVS[i].side}×${CONVS[i].out}` : FULLS[i - 5].out.toLocaleString('en')}</td>
                <td>{(l.weights + l.bias).toLocaleString('en')}</td>
                <td>{pct((l.weights + l.bias) / total)}</td>
              </tr>
            ))}
            <tr>
              <th scope="row">All</th>
              <td />
              <td />
              <td>{total.toLocaleString('en')}</td>
              <td>100%</td>
            </tr>
          </tbody>
        </table>
      </div>
      <h2>Why later networks dropped the big layers</h2>
      <p>
        A convolution uses the same small filter everywhere, so it needs few weights. A fully connected layer has a separate weight for every pair
        of input and neuron. The first one alone needs 9,216 × 4,096, or 37.7 million. That takes a lot of memory and makes it easy to learn the
        training pictures by heart.
      </p>
      <p>
        The experiment shows how much of that is spare. In 2015, Song Han and others removed about 89% of AlexNet's weights without losing
        accuracy. They trained the network again after each cut. This page does not, which is why its answers get weaker sooner.
      </p>
      <p>
        GoogLeNet and ResNet went further. They average each of the last maps to one number and use a single small fully connected layer.
      </p>
      <div className="ax-scroll">
        <table className="ax-table">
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
            {sizes.map((s) => (
              <tr key={s.name}>
                <th scope="row">{s.name}</th>
                <td>{s.year}</td>
                <td>{million(s.params)}</td>
                <td>{Math.round((s.full / s.params) * 100)}%</td>
                <td>{s.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Sizes are counted from torchvision's models. “Right first time” is the share of ImageNet validation photos where the best guess was correct, as
        published with torchvision's first weights for each model.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's AlexNet with its ImageNet weights. On ImageNet's validation photos, its best guess is right for {top1.toFixed(1)}% of photos, and
        the right answer is among its five best guesses for {top5.toFixed(1)}%. Your browser calculates the first convolution, every ReLU and every
        pooling. The rest, and every run with weights removed, was saved from PyTorch, because the full model is too big to load here. So you can
        explore these five photos, but not add your own.
      </p>
      <p>
        AlexNet can be unsure or wrong about photos like these. The rocket, for example, gets “drilling platform” as its best guess. Its 1,000
        answers have fixed names, and the page shows whatever it said.
      </p>
      <p>
        torchvision follows a slimmer version that Krizhevsky described in 2014. Its first layer has 64 filters, where the 2012 network had 96. The
        2012 network was also split over two graphics cards, and it had a step that evened out neighbouring channels. This version has neither.
      </p>
    </>
  );
}
