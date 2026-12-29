import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, NetPage, Neuron, Note, Pixels, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, usePack } from '../../ui';
import { mapOf } from '../unet/nn';
import { useLook, whole } from '../unet/parts';
import { CompareCard, PickCard, PictureLossCard, ShapeLossCard } from './Cards';
import { CARD, LayerCard, blockCols, liveliest } from './Layers';
import { COLORS, MapView } from './MapView';
import { decode, encode, pictureLoss, place, shapeLoss, type Meta, type Two, type Which } from './model';
import type { Done } from './seq';
import '../unet/unet.css';
import './vae.css';

type View = { at: 'home' } | { at: 'enc' | 'dec'; layer: number; map: number } | { at: 'pick' | 'picture' | 'shape' | 'compare' };
type Show = 'dots' | 'clothes';
interface Step extends TourStep {
  view: View;
  show?: Show;
  which?: Which;
  walk?: Two;
  look?: number;
}
const TOUR: Step[] = [
  { view: { at: 'home' }, look: 0, title: 'What is a VAE?', text: 'A network that squeezes a picture into very few numbers and rebuilds it from them. Here a picture of 784 pixels becomes a place on a map: just two numbers. It runs live in your browser.' },
  { view: { at: 'enc', layer: 0, map: 1 }, title: 'The encoder', text: 'The left half reads the picture with small filters. Each layer halves the size. This is the same kind of sum as in any picture network.' },
  { view: { at: 'pick' }, title: 'A cloud, not a point', text: 'The encoder does not give one place. It gives a middle and a spread for each direction. Then dice pick a place inside that cloud. That is the “variational” part.' },
  { view: { at: 'home' }, look: 556, title: 'The map', text: 'Every dot is a test picture, coloured by its kind. Nobody told the network the kinds. Trousers, bags and boots still found their own areas, because similar pictures need similar places.' },
  { view: { at: 'dec', layer: 0, map: 0 }, left: true, title: 'The decoder', text: 'The right half starts from nothing but the two numbers. Here you see its first sum in full: two products and a bias. Later layers unfold this into a picture.' },
  { view: { at: 'home' }, show: 'clothes', walk: [-1, 0.2], look: 556, title: 'Walk over the map', text: 'Now the map shows what the decoder draws at each place. Drag over it, or use the arrow keys. Shoes turn into boots and shirts into dresses, step by step. None of these pictures is in the data.' },
  { view: { at: 'picture' }, title: 'Loss 1: the picture', text: 'Training makes a loss small. The first part compares the rebuilt picture with the real one, pixel by pixel. With only two numbers the result stays blurry.' },
  { view: { at: 'shape' }, title: 'Loss 2: the map', text: 'The second part pulls every cloud towards the middle and keeps it from shrinking to a point. The two parts pull against each other.' },
  { view: { at: 'home' }, which: 'free', look: 480, title: 'Without the second loss', text: 'This is the same network, trained with loss 1 only. The spread shrank to almost nothing, and the dots stretch out in long arms, with a lot of empty land around them. Look at the numbers on the axes.' },
  { view: { at: 'compare' }, which: 'free', title: 'What that costs', text: 'Both rebuild test pictures about equally well. But pictures from random places are further from real clothes without the map loss. That is why a VAE can make new pictures and a plain squeezer is worse at it.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('vae/model');
  return pack ? <Vae pack={pack} /> : <>{gate}</>;
}
const roll = () => {
  const r = Math.sqrt(-2 * Math.log(1 - Math.random()));
  const a = 2 * Math.PI * Math.random();
  return [r * Math.cos(a), r * Math.sin(a)] as Two;
};
const FIRST = 9;
/** The same first throw for everyone. */
const DICE: Two = [0.8, -0.5];

function Vae({ pack }: { pack: Pack<Meta> }) {
  const m = pack.meta;
  const [which, setWhich] = useState<Which>('shaped');
  const [example, setExample] = useState(FIRST);
  const [dice, setDice] = useState<Two>(DICE);
  /** Set while walking: the place no longer comes from a picture. */
  const [walk, setWalk] = useState<Two | null>(null);
  const [show, setShow] = useState<Show>('dots');
  const [view, setView] = useState<View>({ at: 'home' });
  const [look, setLook] = useState<number | null>(null);
  useLook(look, W);
  const pictures = useMemo(() => m.names.map((_, i) => pack.get('x').data.slice(i * 784, i * 784 + 784).map((v) => v / 255)), [pack, m]);
  const real = pictures[example];
  const e = useMemo(() => encode(pack, which, real), [pack, which, real]);
  const z = walk ?? place(e, dice);
  const d = useMemo(() => decode(pack, which, z), [pack, which, z[0], z[1]]); // eslint-disable-line react-hooks/exhaustive-deps
  const pick = (i: number) => {
    setExample(i);
    setWalk(null);
  };
  return (
    <NetPage
      title="VAE Explainer"
      tagline="Squeeze clothes into two numbers and walk over the map"
      kind="live"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setWhich(t?.which ?? 'shaped');
        setShow(t?.show ?? 'dots');
        setWalk(t?.walk ?? null);
        setLook(t?.look ?? null);
      }}
      controls={
        <>
          <div className="un-thumbs">
            <Choice
              label="Picture"
              hideLabel
              value={walk ? -1 : example}
              onChange={pick}
              options={m.names.map((n, i) => ({ value: i, title: n, label: <span className="va-thumb"><Pixels data={pictures[i]} rows={28} cols={28} scale="gray" limit={1} /></span> }))}
            />
          </div>
          <button
            type="button"
            className="xp-btn"
            onClick={() => {
              setWalk(null);
              setDice(roll());
            }}
          >
            Roll the dice
          </button>
          <Choice label="Map shows" hideLabel value={show} onChange={setShow} options={[{ value: 'dots', label: 'Dots', title: 'The map shows test pictures as dots' }, { value: 'clothes', label: 'Drawings', title: 'The map shows what the decoder draws' }]} />
          <label className="un-switches">
            <input type="checkbox" checked={which === 'shaped'} onChange={(ev) => (setWhich(ev.target.checked ? 'shaped' : 'free'), setWalk(null))} />
            <span>Map loss</span>
          </label>
        </>
      }
      article={<Article m={m} />}
    >
      <Board {...{ pack, which, setWhich, e, d, z, dice, real, walk, setWalk, show, view, setView }} name={m.names[example]} onRoll={() => (setWalk(null), setDice(roll()))} />
    </NetPage>
  );
}

const W = 1560;
const H = 768;
const MAP = { x: 566, y: 84, s: 440 };
const MID = MAP.y + MAP.s / 2;
const T = 44;
const STACK = { w: 2 * T + 3, h: 4 * T + 9 };
const BLOCK = { w: 44, h: 176 };
const X = { in: 14, e1: 154, e2: 282, e3: 412, two: 482, d1: 1038, d2: 1112, d3: 1240, out: 1370, outW: 176 };
const LOSS_Y = 636;

function Board({ pack, which, setWhich, e, d, z, dice, real, walk, setWalk, show, view, setView, name, onRoll }: { pack: Pack<Meta>; which: Which; setWhich: (w: Which) => void; e: ReturnType<typeof encode>; d: Done[]; z: Two; dice: Two; real: Float32Array; walk: Two | null; setWalk: (z: Two | null) => void; show: Show; view: View; setView: (v: View) => void; name: string; onRoll: () => void }) {
  const home = view.at === 'home' || view.at === 'compare';
  const back = () => setView({ at: 'home' });
  const made = d[3].out.d;
  const cost = [pictureLoss(real, made), shapeLoss(e.mean.out.d[0], e.logvar.out.d[0]) + shapeLoss(e.mean.out.d[1], e.logvar.out.d[1])];
  // The maps to draw are chosen once per network, so that they stay in place while you walk.
  const drawn = useMemo(() => {
    const some = (n: Done) => liveliest(n.out, 8);
    const mid = decode(pack, which, [0.4, 0.4]);
    return { e0: some(e.layers[0]), e1: some(e.layers[1]), d1: some(mid[1]), d2: some(mid[2]) };
  }, [pack, which]); // eslint-disable-line react-hooks/exhaustive-deps
  const id = view.at === 'enc' || view.at === 'dec' ? `${view.at}${view.layer}` : view.at;
  const READS: Record<string, string[]> = {
    enc0: ['in'], enc1: ['enc0'], enc2: ['enc1'], dec0: ['two', 'map'], dec1: ['dec0'], dec2: ['dec1'], dec3: ['dec2'],
    pick: ['enc2', 'two', 'map'], picture: ['in', 'dec3', 'loss'], shape: ['two', 'map', 'loss'],
  };
  const off = (key: string) => !home && key !== id && !READS[id]?.includes(key);
  /** The encoder's picture is not what made this place. */
  const idle = (key: string) => off(key) || (!!walk && home && ['in', 'enc0', 'enc1', 'enc2', 'two', 'loss'].includes(key));
  const wire = (to: string) => (home ? 'idle' : to === id ? 'on' : 'off');
  const fan = (x1: number, x2: number, to: string, h1 = STACK.h, h2 = STACK.h) => {
    const at = (h: number, i: number) => MID - h / 2 + ((i + 0.5) * h) / 4;
    return [0, 1, 2, 3].flatMap((a) => [0, 1, 2, 3].map((b) => <Wire key={`${to}${a}${b}`} d={curve(x1, at(h1, a), x2, at(h2, b))} state={wire(to)} />));
  };
  const stack = (key: string, x: number, done: Done, maps: number[], title: string) => {
    const limit = maxAbs(done.out.d) * 0.8;
    const [side, layer] = [key.slice(0, 3) as 'enc' | 'dec', Number(key[3])];
    return (
      <div key={key}>
        <At x={x - 20} y={MID - STACK.h / 2 - 20} w={STACK.w + 40} className="un-name" dim={idle(key)}>
          <span data-on={key === id || undefined}>{title}</span>
        </At>
        {maps.map((map, i) => {
          const mine = key === id && 'map' in view && view.map === map;
          return <Neuron key={i} x={x + (i % 2) * (T + 3)} y={MID - STACK.h / 2 + Math.floor(i / 2) * (T + 3)} size={T} data={mapOf(done.out, map)} rows={done.out.h} cols={done.out.w} limit={limit} label={`${title}, map ${map} of ${done.out.c}`} dim={idle(key) || (key === id && !mine)} active={mine} onOpen={() => setView({ at: side, layer, map })} />;
        })}
        <At x={x - 20} y={MID + STACK.h / 2 + 3} w={STACK.w + 40} className="un-size" dim={idle(key)}>
          {done.out.h}×{done.out.w}, {done.out.c} maps
        </At>
      </div>
    );
  };
  const block = (key: string, x: number, done: Done, title: string) => (
    <div key={key}>
      <At x={x - 20} y={MID - BLOCK.h / 2 - 20} w={BLOCK.w + 40} className="un-name" dim={idle(key)}>
        <span data-on={key === id || undefined}>{title}</span>
      </At>
      <Neuron x={x} y={MID - BLOCK.h / 2} size={BLOCK.w} height={BLOCK.h} data={done.out.d} rows={16} cols={blockCols(64)} label={`${title}: ${done.out.c} numbers`} dim={idle(key)} active={key === id} onOpen={() => setView({ at: key.slice(0, 3) as 'enc' | 'dec', layer: Number(key[3]), map: done.out.d.indexOf(Math.max(...done.out.d)) })} />
      <At x={x - 20} y={MID + BLOCK.h / 2 + 3} w={BLOCK.w + 40} className="un-size" dim={idle(key)}>
        {done.out.c} numbers
      </At>
    </div>
  );
  const layer = view.at === 'enc' ? e.layers[view.layer] : view.at === 'dec' ? d[view.layer] : null;
  const cardX = { enc0: X.e2, enc1: X.e3, enc2: X.two, dec0: MAP.x - CARD + 60, dec1: X.d1 - CARD - 24, dec2: X.d2 - CARD - 24, dec3: X.d3 - CARD - 24 }[id] ?? 0;
  const enlargeName = view.at === 'dec' && view.layer === 0 ? (i: number) => ['across', 'up'][i] : undefined;
  const mean: Two = [e.mean.out.d[0], e.mean.out.d[1]];
  return (
    <Stage width={W} height={H} label="A variational autoencoder, from picture to map and back" onBack={back}>
      <Wires width={W} height={H}>
        {[0, 1, 2, 3].map((r) => (
          <Wire key={r} d={curve(X.in + 112, MID, X.e1, MID - STACK.h / 2 + ((r + 0.5) * STACK.h) / 4)} state={wire('enc0')} />
        ))}
        {fan(X.e1 + STACK.w, X.e2, 'enc1')}
        {fan(X.e2 + STACK.w, X.e3, 'enc2', STACK.h, BLOCK.h)}
        {[0, 1, 2, 3].flatMap((a) => [-48, 48].map((dy) => <Wire key={`${a}${dy}`} d={curve(X.e3 + BLOCK.w, MID - 66 + a * 44, X.two, MID + dy)} state={home ? 'idle' : view.at === 'pick' ? 'on' : 'off'} />))}
        <Wire d={curve(X.two + 70, MID - 48, MAP.x, MID)} state={home ? 'idle' : view.at === 'pick' ? 'on' : 'off'} width={3} />
        <Wire d={curve(X.two + 70, MID + 48, MAP.x, MID)} state={home ? 'idle' : view.at === 'pick' ? 'on' : 'off'} width={3} />
        {[0, 1, 2, 3].map((r) => (
          <Wire key={r} d={curve(MAP.x + MAP.s, MID, X.d1, MID - 66 + r * 44)} state={wire('dec0')} width={2} />
        ))}
        {fan(X.d1 + BLOCK.w, X.d2, 'dec1', BLOCK.h, STACK.h)}
        {fan(X.d2 + STACK.w, X.d3, 'dec2')}
        {[0, 1, 2, 3].map((r) => (
          <Wire key={r} d={curve(X.d3 + STACK.w, MID - STACK.h / 2 + ((r + 0.5) * STACK.h) / 4, X.out, MID)} state={wire('dec3')} />
        ))}
        <path d={`M${X.in + 56} ${MID + 80}V${LOSS_Y + 36}H410`} className="nx-wire" data-state={view.at === 'picture' ? 'on' : home && !walk ? 'idle' : 'off'} strokeDasharray="4 4" />
        <path d={`M${X.out + X.outW / 2} ${MID + 116}V590H484V${LOSS_Y}`} className="nx-wire" data-state={view.at === 'picture' ? 'on' : home && !walk ? 'idle' : 'off'} strokeDasharray="4 4" />
      </Wires>
      <At x={X.in} y={30} className="va-side" dim={!home}>
        Encoder: from a picture to a place
      </At>
      <At x={MAP.x} y={30} className="va-side" dim={!home}>
        The map: two numbers{which === 'free' && ', trained without the map loss'}
      </At>
      <At x={X.d1} y={30} className="va-side" dim={!home}>
        Decoder: from a place to a picture
      </At>

      <At x={X.in} y={MID - 78} w={112} className="un-name" dim={idle('in')}>
        {name}
      </At>
      <Neuron x={X.in} y={MID - 56} size={112} data={real} rows={28} cols={28} scale="gray" limit={1} label={`The picture: ${name}`} dim={idle('in')} />
      <At x={X.in} y={MID + 59} w={112} className="un-size" dim={idle('in')}>
        28×28
      </At>
      {stack('enc0', X.e1, e.layers[0], drawn.e0, 'filters')}
      {stack('enc1', X.e2, e.layers[1], drawn.e1, 'filters')}
      {block('enc2', X.e3, e.layers[2], 'mix')}
      {(['middle', 'spread'] as const).map((t, i) => (
        <At key={t} x={X.two} y={MID + (i ? 48 : -48) - 34} w={70} dim={idle('two')}>
          <button type="button" data-nav="" tabIndex={-1} className="va-pair" onClick={() => setView({ at: 'pick' })}>
            <b>{t}</b>
            <span>
              {i && e.spread[0] < 0.005 ? '≈ 0' : num(i ? e.spread[0] : mean[0])}
              <br />
              {i && e.spread[1] < 0.005 ? '≈ 0' : num(i ? e.spread[1] : mean[1])}
            </span>
          </button>
        </At>
      ))}

      <At x={MAP.x} y={MAP.y - 24} w={MAP.s} className="un-name" dim={off('map')}>
        {walk ? 'you walked to' : `middle + spread × dice (${num(dice[0])}, ${num(dice[1])}) =`} <b>{num(z[0])}</b>, <b>{num(z[1])}</b>
      </At>
      <At x={MAP.x} y={MAP.y} w={MAP.s} dim={off('map')}>
        <MapView pack={pack} which={which} size={MAP.s} show={show} z={z} mean={walk ? null : mean} spread={walk ? null : e.spread} onWalk={(p) => (setWalk(p), view.at !== 'home' && back())} />
      </At>
      <At x={MAP.x + 14} y={MAP.y + MAP.s + 6} w={MAP.s} dim={off('map')} className="va-legend">
        {pack.meta.names.map((n, i) => (
          <span key={n}>
            <i style={{ background: COLORS[i] }} />
            {n}
          </span>
        ))}
      </At>

      {block('dec0', X.d1, d[0], 'mix')}
      {stack('dec1', X.d2, d[1], drawn.d1, 'unfold')}
      {stack('dec2', X.d3, d[2], drawn.d2, 'enlarge')}
      <At x={X.out} y={MID - X.outW / 2 - 20} w={X.outW} className="un-name" dim={off('dec3')}>
        {walk ? 'made from your place' : 'rebuilt'}
      </At>
      <Neuron x={X.out} y={MID - X.outW / 2} size={X.outW} data={made} rows={28} cols={28} scale="gray" limit={1} label="The picture that the decoder made" dim={off('dec3')} active={id === 'dec3'} onOpen={() => setView({ at: 'dec', layer: 3, map: 0 })} />
      <At x={X.out} y={MID + X.outW / 2 + 3} w={X.outW} className="un-size" dim={off('dec3')}>
        28×28
      </At>

      <At x={410} y={LOSS_Y} dim={off('loss')} className="va-loss">
        {walk ? (
          <div>
            <b>No loss here</b>
            <small>A place you walk to has no real picture to compare with. Pick a picture to see its loss.</small>
          </div>
        ) : (
          <>
            <button type="button" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'picture' })}>
              <b>Loss 1: picture</b>
              <strong>{num(cost[0], 1)}</strong>
              <small>does it look the same?</small>
            </button>
            <span>+</span>
            <button type="button" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'shape' })}>
              <b>Loss 2: map</b>
              <strong>{num(cost[1], 1)}</strong>
              <small>{which === 'free' ? 'not used in this training' : 'near the middle, and wide?'}</small>
            </button>
            <span>=</span>
            <div>
              <b>What training makes small</b>
              <strong>{num(which === 'free' ? cost[0] : cost[0] + cost[1], 1)}</strong>
            </div>
            <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'compare' })}>
              Compare with and without loss 2
            </button>
          </>
        )}
      </At>
      <Note x={X.in} y={H - 58} w={250}>
        Eight maps per layer are drawn. Drag over the map to walk.
      </Note>

      {layer && 'layer' in view && (
        <LayerCard
          key={`card-${id}`}
          x={cardX}
          y={id === 'dec0' ? 40 : 64}
          pack={pack}
          done={layer}
          map={view.map}
          nameOf={enlargeName}
          title={{ enc0: 'Filters on the picture', enc1: 'Filters on the maps', enc2: 'Mix: 1,568 values become 64 numbers', dec0: 'The two numbers become 64', dec1: 'Unfold: 64 numbers become 32 small maps', dec2: 'Enlarge: 7×7 to 14×14', dec3: 'Enlarge again: the picture' }[id]!}
          onMap={(map) => setView({ ...view, map })}
          onClose={back}
        />
      )}
      {view.at === 'pick' && <PickCard x={MAP.x + MAP.s + 0 - 420} y={84} {...{ pack, which, e, dice, onRoll }} z={place(e, dice)} onClose={back} />}
      {view.at === 'picture' && <PictureLossCard x={490} y={150} real={real} made={made} total={cost[0]} onClose={back} />}
      {view.at === 'shape' && <ShapeLossCard x={966} y={90} e={e} which={which} total={cost[1]} onClose={back} />}
      {view.at === 'compare' && <CompareCard x={430} y={30} {...{ pack, which }} onWhich={(w) => (setWhich(w), setWalk(null))} onClose={back} />}
    </Stage>
  );
}

function Article({ m }: { m: Meta }) {
  const [a, b] = m.models;
  return (
    <>
      <h2>What is a VAE?</h2>
      <p>
        VAE stands for variational autoencoder. An autoencoder has two halves. The encoder squeezes something into a few numbers, and the decoder
        rebuilds it from them. “Variational” means that the encoder does not give one exact place, but a small cloud of places. Diederik Kingma and Max
        Welling described it in 2013.
      </p>
      <h2>Why a cloud?</h2>
      <p>
        If each picture had one exact point, the decoder could learn those points by heart. The places between them would mean nothing. With clouds, the
        decoder must cope with every place near a picture. Neighbouring clouds touch, so the map becomes smooth, and you can walk from one picture to
        another.
      </p>
      <h2>Why two losses?</h2>
      <p>
        Loss 1 asks for good copies. Alone, it makes the clouds shrink to points and spread out. Loss 2 asks that all clouds together look like one bell
        curve around 0. Then we know where to look for new pictures: throw dice from that bell curve and decode the place.
      </p>
      <h2>What happened without loss 2</h2>
      <p>
        We trained the same network twice. Without loss 2 the average spread fell from {num(a.spread, 3)} to {num(b.spread, 4)}, and test pictures lie up to{' '}
        {num(b.reach, 0)} away from 0 instead of {num(a.reach, 1)}. It rebuilds test pictures about as well: {num(b.picture, 1)} against {num(a.picture, 1)}. But pictures
        from random places were further from any training picture: {num(b.madeGap, 4)} against {num(a.madeGap, 4)} squared difference per pixel.
      </p>
      <h2>Why is it blurry?</h2>
      <p>
        Two numbers cannot hold every fold of a shirt. When the decoder is not sure, the safest answer is the average of what is possible, and an average
        looks blurry. Real uses keep many more numbers. <a href="/stable-diffusion/">Stable Diffusion</a> uses such an encoder and decoder to work on
        small hidden pictures. A <a href="/gan/">GAN</a> makes sharper pictures from the same data, but has no encoder.
      </p>
      <h2>What is real here</h2>
      <p>
        Your browser runs the whole network, and we checked its numbers against PyTorch. It was trained for this page on Fashion-MNIST:{' '}
        {whole(m.train)} pictures for training and {whole(m.test)} for testing, {m.epochs} rounds over the data, {a.seconds} seconds on a small graphics
        card. The pictures at the top and the dots on the map are test pictures. The first throw of the dice is the same for everyone.
      </p>
      <div className="un-scroll">
        <table className="un-read">
          <thead>
            <tr>
              <th scope="col">Layer</th>
              <th scope="col">Result</th>
              <th scope="col">Learned numbers</th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ['Encoder, filters 4×4', '16 maps of 14×14', 16 * 16 + 16],
                ['Encoder, filters 4×4', '32 maps of 7×7', 16 * 32 * 16 + 32],
                ['Encoder, mix', '64 numbers', 1568 * 64 + 64],
                ['Middle and spread', '2 + 2 numbers', 2 * (64 * 2 + 2)],
                ['Decoder, mix', '64 numbers', 2 * 64 + 64],
                ['Decoder, unfold', '32 maps of 7×7', 64 * 1568 + 1568],
                ['Decoder, enlarge', '16 maps of 14×14', 32 * 16 * 16 + 16],
                ['Decoder, enlarge', 'one picture, 28×28', 16 * 16 + 1],
              ] as const
            ).map(([n, r, c], i) => (
              <tr key={i}>
                <th scope="row">{n}</th>
                <td>{r}</td>
                <td>{whole(c)}</td>
              </tr>
            ))}
            <tr>
              <th scope="row">Together</th>
              <td />
              <td>{whole(m.params)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="xp-source">Data: Fashion-MNIST by Zalando Research, MIT licence.</p>
      <h2>How to use this page</h2>
      <p>
        Pick a picture, roll the dice, or drag over the map. Click any small picture to see its sum. Escape or a click on empty space goes back. With a
        keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, and for weights <Key scale="weight" low="negative" high="positive" />
      </p>
    </>
  );
}
