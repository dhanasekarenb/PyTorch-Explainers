import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, NetPage, Neuron, Note, Pixels, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, usePack } from '../../ui';
import { mapOf } from '../unet/nn';
import { useLook, whole } from '../unet/parts';
import { CARD, LayerCard, liveliest } from '../vae/Layers';
import type { Done } from '../vae/seq';
import { FreezeCard, GalleryCard, LossCard } from './Cards';
import { NAMES, NOISE, chance, cost, forge, judge, scoreOf, type Meta } from './model';
import '../unet/unet.css';
import '../vae/vae.css';
import './gan.css';

type Side = 'g' | 'd';
type View = { at: 'home' } | { at: Side; layer: number; map: number } | { at: 'loss' | 'gallery' | 'freeze' };
type Look = 'fake' | 'real';
interface Step extends TourStep {
  view: View;
  round?: string;
  eye?: Look;
  look?: number;
}
const LAST = 'r12000';
const TOUR: Step[] = [
  { view: { at: 'home' }, look: 0, title: 'What is a GAN?', text: 'Two networks in a contest. The forger makes pictures of clothes. The detective says whether a picture is real or forged. Each one gets better because the other does. Both run live in your browser.' },
  { view: { at: 'g', layer: 0, map: 3 }, title: 'It starts with noise', text: 'The forger never sees a real picture. It gets 16 random numbers and turns them into 64 small maps. Other random numbers give another picture.' },
  { view: { at: 'g', layer: 1, map: 5 }, title: 'From small to large', text: 'Each cell paints a small square with learned weights, and overlapping squares are added. The maps grow from 7×7 to 14×14.' },
  { view: { at: 'g', layer: 2, map: 0 }, left: true, title: 'The forgery', text: 'The last layer paints one picture of 28×28 pixels. It comes from the 16 random numbers and the learned weights alone.' },
  { view: { at: 'd', layer: 0, map: 2 }, eye: 'real', left: true, title: 'The detective', text: 'The detective is an ordinary picture network. In training it sees real pictures and forgeries, and slides its filters over both in the same way.' },
  { view: { at: 'd', layer: 2, map: 0 }, title: 'One score', text: 'All 2,352 values are multiplied by weights and added to one score. Sigmoid turns it into a chance: 1 means “surely real”, 0 means “surely forged”.' },
  { view: { at: 'loss' }, left: true, title: 'Two losses', text: 'The detective wants the real picture at 1 and the forgery at 0. The forger wants its forgery at 1. What is good for one is bad for the other.' },
  { view: { at: 'home' }, round: 'r100', look: 0, title: 'Replay the contest', text: 'This is round 100. The forger has learned only stripes, and the detective is not fooled. Click the pictures at the bottom to go through the rounds with the same noise.' },
  { view: { at: 'home' }, look: 930, left: true, title: 'Nobody wins', text: 'The graph shows the average scores in training. Both lines stay near one half: the detective can almost only guess. In a GAN, a flat line can hide pictures that still get better.' },
  { view: { at: 'gallery' }, title: 'Good ones and bad ones', text: 'Some forgeries look like clothes. Others are two things at once, or have holes. The lowest row shows the weakest eight of 1,000.' },
  { view: { at: 'freeze' }, title: 'Stop the detective', text: 'We stopped the detective after round 1,000 and let the forger go on. It found a pattern that always fools this detective, and it is not clothing at all. The contest needs both sides.' },
  { view: { at: 'home' }, look: 0, title: 'Your turn', text: 'Take new noise, go through the rounds, and click any part to see its sum.' },
];

const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

export default function Page() {
  const { pack, gate } = usePack<Meta>('gan/model');
  if (!pack) return gate;
  return <Gan pack={pack} />;
}

function Gan({ pack }: { pack: Pack<Meta> }) {
  const [round, setRound] = useState(LAST);
  const [sample, setSample] = useState(1);
  const [own, setOwn] = useState<Float32Array | null>(null);
  const [example, setExample] = useState(0);
  const [eye, setEye] = useState<Look>('fake');
  const [view, setView] = useState<View>({ at: 'home' });
  const [look, setLook] = useState<number | null>(null);
  useLook(look, W);
  const noise = useMemo(() => own ?? pack.get('noise').data.slice(sample * NOISE, (sample + 1) * NOISE), [pack, own, sample]);
  const reals = useMemo(() => NAMES.map((_, i) => pack.get('real').data.slice(i * 784, i * 784 + 784).map((v) => v / 255)), [pack]);
  const fresh = () => setOwn(Float32Array.from({ length: NOISE }, normal));
  return (
    <NetPage
      title="GAN Explainer"
      tagline="A forger and a detective teach each other"
      kind="live"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setRound(t?.round ?? LAST);
        setEye(t?.eye ?? 'fake');
        setLook(t?.look ?? null);
      }}
      controls={
        <>
          <button type="button" className="xp-btn" onClick={fresh}>
            New noise
          </button>
          <button type="button" className="xp-btn" onClick={() => setView({ at: 'gallery' })}>
            32 forgeries
          </button>
          <Choice label="Detective looks at" value={eye} onChange={setEye} options={[{ value: 'fake', label: 'the forgery' }, { value: 'real', label: 'the real one' }]} />
          <div className="un-thumbs">
            <Choice
              label="Real picture"
              hideLabel
              value={example}
              onChange={(i) => (setExample(i), setEye('real'))}
              options={NAMES.map((n, i) => ({ value: i, title: `Real picture: ${n}`, label: <span className="va-thumb"><Pixels data={reals[i]} rows={28} cols={28} scale="gray" limit={1} /></span> }))}
            />
          </div>
        </>
      }
      article={<Article m={pack.meta} />}
    >
      <Board {...{ pack, round, setRound, noise, eye, setEye, view, setView, fresh }} real={reals[example]} name={NAMES[example]} chosen={own ? -1 : sample} onSample={(i) => (setSample(i), setOwn(null))} />
    </NetPage>
  );
}

const W = 1560;
const H = 768;
const T = 44;
const STACK = { w: 2 * T + 3, h: 4 * T + 9 };
const PIC = 160;
/** Middle lines: forger and forgery, real picture, detective. */
const [FM, RM] = [152, 374];
const DM = (FM + RM) / 2;
const X = { noise: 14, g1: 158, g2: 310, pic: 462, d1: 742, d2: 894, score: 1052, verdict: 1190, loss: 1390 };
const FILM = 534;
const GRAPH = { x: 960, y: 548, w: 560, h: 150 };

interface BoardProps {
  pack: Pack<Meta>;
  round: string;
  setRound: (r: string) => void;
  noise: Float32Array;
  real: Float32Array;
  name: string;
  eye: Look;
  setEye: (l: Look) => void;
  view: View;
  setView: (v: View) => void;
  fresh: () => void;
  chosen: number;
  onSample: (i: number) => void;
}
function Board({ pack, round, setRound, noise, real, name, eye, setEye, view, setView, fresh, chosen, onSample }: BoardProps) {
  const m = pack.meta;
  const info = m.rounds.find((r) => r.name === round)!;
  const frozen = round[0] === 'f';
  const home = view.at === 'home';
  const back = () => setView({ at: 'home' });
  /** The same noise in every round. */
  const film = useMemo(() => m.rounds.map((r) => forge(pack, r.name, noise)), [pack, m, noise]);
  const g = film[m.rounds.indexOf(info)];
  const made = g[2].out.d;
  const onFake = useMemo(() => judge(pack, round, made), [pack, round, made]);
  const onReal = useMemo(() => judge(pack, round, real), [pack, round, real]);
  const d = eye === 'fake' ? onFake : onReal;
  const [fake, truth] = [scoreOf(onFake), scoreOf(onReal)];
  const many = useMemo(() => (view.at === 'gallery' ? Array.from({ length: 32 }, (_, i) => forge(pack, round, pack.get('noise').data.slice(i * NOISE, (i + 1) * NOISE))[2].out.d) : []), [pack, round, view.at]);
  // Maps to draw are chosen once per round, so that they stay in place when the noise changes.
  const drawn = useMemo(() => {
    const a = forge(pack, round, pack.get('noise').data.slice(0, NOISE));
    const b = judge(pack, round, pack.get('real').data.slice(0, 784).map((v) => v / 255));
    return { g0: liveliest(a[0].out, 8), g1: liveliest(a[1].out, 8), d0: liveliest(b[0].out, 8), d1: liveliest(b[1].out, 8) };
  }, [pack, round]);
  const id = 'layer' in view ? `${view.at}${view.layer}` : view.at;
  const seen = eye === 'fake' ? 'g2' : 'real';
  const READS: Record<string, string[]> = { g0: ['noise'], g1: ['g0'], g2: ['g1'], d0: [seen], d1: ['d0'], d2: ['d1', 'verdict'], loss: ['g2', 'real', 'verdict'], gallery: ['film', 'noise', 'g2'], freeze: ['film', 'verdict'] };
  const off = (key: string) => !home && key !== id && !READS[id]?.includes(key);
  const wire = (to: string) => (home ? 'idle' : to === id ? 'on' : 'off');
  const rows = [0, 1, 2, 3];
  const at = (mid: number, i: number) => mid - STACK.h / 2 + ((i + 0.5) * STACK.h) / 4;
  const stack = (key: 'g0' | 'g1' | 'd0' | 'd1', x: number, mid: number, done: Done, title: string) => {
    const limit = maxAbs(done.out.d) * 0.8;
    const [side, layer] = [key[0] as Side, Number(key[1])];
    return (
      <div key={key}>
        <At x={x - 20} y={mid - STACK.h / 2 - 20} w={STACK.w + 40} className="un-name" dim={off(key)}>
          <span data-on={key === id || undefined}>{title}</span>
        </At>
        {drawn[key].map((map, i) => {
          const mine = key === id && 'map' in view && view.map === map;
          return <Neuron key={i} x={x + (i % 2) * (T + 3)} y={mid - STACK.h / 2 + Math.floor(i / 2) * (T + 3)} size={T} data={mapOf(done.out, map)} rows={done.out.h} cols={done.out.w} limit={limit} label={`${title}, map ${map} of ${done.out.c}`} dim={off(key) || (key === id && !mine)} active={mine} onOpen={() => setView({ at: side, layer, map })} />;
        })}
        <At x={x - 20} y={mid + STACK.h / 2 + 3} w={STACK.w + 40} className="un-size" dim={off(key)}>
          {done.out.h}×{done.out.w}, {done.out.c} maps
        </At>
      </div>
    );
  };
  const verdict = (which: Look, mid: number, score: number) => (
    <At x={X.verdict} y={mid - 48} w={176} dim={off('verdict')}>
      <button type="button" data-nav="" tabIndex={-1} className="ga-verdict" onClick={() => (setEye(which), setView({ at: 'd', layer: 2, map: 0 }))}>
        <b>{which === 'fake' ? 'The forgery' : 'The real one'}</b>
        <strong>{pct(chance(score))}</strong>
        <span className="ga-bar">
          <i style={{ width: `${chance(score) * 100}%` }} />
        </span>
        <small>“real”, says the detective</small>
      </button>
    </At>
  );
  const layer = view.at === 'g' ? g[view.layer] : view.at === 'd' ? d[view.layer] : null;
  const cardX = { g0: X.g2 - 34, g1: X.pic - 34, g2: X.pic + PIC + 24, d0: X.d2 - 34, d1: X.d1 - CARD - 24, d2: X.d2 - CARD - 24 }[id] ?? 0;
  const last = m.history.length * 100;
  const gx = (step: number) => (step / last) * GRAPH.w;
  const gy = (v: number) => GRAPH.h * (1 - v);
  const line = (k: 0 | 1) => m.history.map((h, i) => `${i ? 'L' : 'M'}${gx((i + 1) * 100).toFixed(1)} ${gy(h[k]).toFixed(1)}`).join('');
  const show = (r: string) => (setRound(r), view.at !== 'gallery' && back());
  return (
    <Stage width={W} height={H} label="A forger network and a detective network" onBack={back}>
      <Wires width={W} height={H}>
        {rows.map((r) => (
          <Wire key={`a${r}`} d={curve(X.noise + 96, FM, X.g1, at(FM, r))} state={wire('g0')} />
        ))}
        {rows.flatMap((a) => rows.map((b) => <Wire key={`b${a}${b}`} d={curve(X.g1 + STACK.w, at(FM, a), X.g2, at(FM, b))} state={wire('g1')} />))}
        {rows.map((r) => (
          <Wire key={`c${r}`} d={curve(X.g2 + STACK.w, at(FM, r), X.pic, FM)} state={wire('g2')} />
        ))}
        {rows.map((r) => (
          <Wire key={`d${r}`} d={curve(X.pic + PIC, eye === 'fake' ? FM : RM, X.d1, at(DM, r))} state={wire('d0')} />
        ))}
        <path d={curve(X.pic + PIC, eye === 'fake' ? RM : FM, X.d1, DM)} className="nx-wire" data-state={home ? 'idle' : 'off'} strokeDasharray="4 5" />
        {rows.flatMap((a) => rows.map((b) => <Wire key={`e${a}${b}`} d={curve(X.d1 + STACK.w, at(DM, a), X.d2, at(DM, b))} state={wire('d1')} />))}
        {rows.map((r) => (
          <Wire key={`f${r}`} d={curve(X.d2 + STACK.w, at(DM, r), X.score, DM)} state={wire('d2')} />
        ))}
        {[FM, RM].map((y, i) => (
          <Wire key={`g${i}`} d={curve(X.score + 74, DM, X.verdict, y)} state={home ? 'idle' : id === 'd2' && (i === 0) === (eye === 'fake') ? 'on' : 'off'} width={3} />
        ))}
      </Wires>
      <At x={X.noise} y={6} className="va-side" dim={!home}>
        Forger: from noise to a picture
      </At>
      <At x={X.d1} y={118} className="va-side" dim={!home}>
        Detective: real or forged?
      </At>

      <At x={X.noise} y={FM - 68} w={96} className="un-name" dim={off('noise')}>
        noise
      </At>
      <Neuron x={X.noise} y={FM - 48} size={96} data={noise} rows={4} cols={4} limit={2.5} label="Sixteen random numbers. Enter takes new ones" dim={off('noise')} onOpen={fresh} />
      <At x={X.noise} y={FM + 51} w={96} className="un-size" dim={off('noise')}>
        16 numbers
      </At>
      {stack('g0', X.g1, FM, g[0], 'unfold')}
      {stack('g1', X.g2, FM, g[1], 'enlarge')}
      <At x={X.pic} y={FM - PIC / 2 - 20} w={PIC} className="un-name" dim={off('g2')}>
        <span data-on={id === 'g2' || undefined}>the forgery, round {whole(info.step)}</span>
      </At>
      <Neuron x={X.pic} y={FM - PIC / 2} size={PIC} data={made} rows={28} cols={28} scale="gray" limit={1} label="The forged picture" dim={off('g2')} active={id === 'g2'} onOpen={() => setView({ at: 'g', layer: 2, map: 0 })} />
      <At x={X.pic} y={RM - PIC / 2 - 20} w={PIC} className="un-name" dim={off('real')}>
        a real one: {name}
      </At>
      <Neuron x={X.pic} y={RM - PIC / 2} size={PIC} data={real} rows={28} cols={28} scale="gray" limit={1} label={`The real picture: ${name}. Enter shows it to the detective`} dim={off('real')} onOpen={() => setEye('real')} />
      <Note x={X.noise} y={RM - 40} w={400}>
        The forger never sees this picture. It learns only from what the detective says.
      </Note>

      {stack('d0', X.d1, DM, d[0], 'filters')}
      {stack('d1', X.d2, DM, d[1], 'filters')}
      <At x={X.score - 20} y={DM - 50} w={114} className="un-name" dim={off('d2')}>
        score
      </At>
      <Neuron x={X.score} y={DM - 30} size={74} height={60} data={d[2].out.d} rows={1} cols={1} limit={1} label={`Score ${num(scoreOf(d), 3)}`} dim={off('d2')} active={id === 'd2'} onOpen={() => setView({ at: 'd', layer: 2, map: 0 })} />
      <At x={X.score - 20} y={DM + 33} w={114} className="un-size" dim={off('d2')}>
        {num(scoreOf(d), 3)}
      </At>
      {verdict('fake', FM, fake)}
      {verdict('real', RM, truth)}
      <At x={X.loss} y={DM - 74} w={156} dim={off('verdict')}>
        <button type="button" data-nav="" tabIndex={-1} className="ga-verdict" onClick={() => setView({ at: 'loss' })}>
          <b>Detective’s loss</b>
          <strong>{num(cost(truth) + cost(-fake), 3)}</strong>
          <b>Forger’s loss</b>
          <strong>{num(cost(fake), 3)}</strong>
          <small>{frozen ? 'only the forger learns' : 'each one lowers its own'}</small>
        </button>
      </At>

      <At x={14} y={FILM - 24} className="va-side" dim={off('film')}>
        The same noise in every round
      </At>
      <At x={14} y={FILM + 4} className="ga-film" dim={off('film')}>
        {m.rounds.map((r, i) => (
          <button key={r.name} type="button" data-nav="" tabIndex={-1} aria-pressed={r.name === round} style={r.name[0] === 'f' ? { marginLeft: 22 } : undefined} onClick={() => show(r.name)}>
            <span className="ga-frame">
              <Pixels data={film[i][2].out.d} rows={28} cols={28} scale="gray" limit={1} />
            </span>
            {r.name[0] === 'f' ? 'frozen detective' : `round ${whole(r.step)}`}
          </button>
        ))}
      </At>
      <At x={14} y={FILM + 134} dim={off('film')}>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'freeze' })}>
          What if the detective stops learning?
        </button>
      </At>
      <At x={GRAPH.x - 30} y={GRAPH.y - 38} className="va-side" dim={!home}>
        “Real” score in training, average of a batch
      </At>
      <At x={GRAPH.x - 30} y={GRAPH.y - 8} dim={!home}>
        <svg className="ga-graph" width={GRAPH.w + 50} height={GRAPH.h + 40} viewBox={`-30 -8 ${GRAPH.w + 50} ${GRAPH.h + 40}`} role="img" aria-label="Average scores for real pictures and forgeries during training. Both stay near one half.">
          {[0, 0.5, 1].map((v) => (
            <g key={v}>
              <path className="ga-half" d={`M0 ${gy(v)}H${GRAPH.w}`} />
              <text x={-6} y={gy(v) + 4} textAnchor="end">
                {v}
              </text>
            </g>
          ))}
          {[0, 3000, 6000, 9000, 12000].map((s) => (
            <text key={s} x={gx(s)} y={GRAPH.h + 18} textAnchor={s ? (s === last ? 'end' : 'middle') : 'start'}>
              {whole(s)}
            </text>
          ))}
          <path className="ga-real" d={line(0)} />
          <path className="ga-fake" d={line(1)} />
          {!frozen && <path className="ga-now" d={`M${gx(info.step)} 0V${GRAPH.h}`} />}
          <text className="ga-key-real" x={GRAPH.w - 6} y={gy(0.5) - 24} textAnchor="end">
            real pictures
          </text>
          <text className="ga-key-fake" x={GRAPH.w - 6} y={gy(0.5) + 32} textAnchor="end">
            forgeries
          </text>
        </svg>
      </At>

      {layer && 'layer' in view && (
        <LayerCard
          key={`card-${id}`}
          x={cardX}
          y={id === 'g0' || id === 'g1' ? 30 : 40}
          pack={pack}
          done={layer}
          map={view.map}
          nameOf={id === 'g0' ? (i) => `noise ${i}` : undefined}
          title={{ g0: 'Unfold: 16 numbers become 64 small maps', g1: 'Enlarge: 7×7 to 14×14', g2: 'Enlarge again: the forgery', d0: `Filters on ${eye === 'fake' ? 'the forgery' : 'the real picture'}`, d1: 'Filters on the maps', d2: 'All values become one score' }[id]!}
          extra={
            id === 'd2' && (
              <p className="un-eq">
                sigmoid({num(scoreOf(d), 3)}) = <b>{num(chance(scoreOf(d)), 3)}</b>
              </p>
            )
          }
          onMap={(map) => setView({ ...view, map })}
          onClose={back}
        />
      )}
      {view.at === 'loss' && <LossCard x={X.d1 - 60} y={60} {...{ fake, made, frozen }} real={truth} photo={real} onClose={back} />}
      {view.at === 'gallery' && <GalleryCard x={X.pic + PIC + 30} y={20} pictures={many} chosen={chosen} round={info} onPick={onSample} onClose={back} />}
      {view.at === 'freeze' && <FreezeCard x={X.g2 - 60} y={14} pack={pack} frozen={frozen} pictures={[`r${m.freeze}`, `r${m.rounds[m.rounds.length - 1].step}`, m.rounds[m.rounds.length - 1].name].map((n) => film[m.rounds.findIndex((r) => r.name === n)][2].out.d) as [Float32Array, Float32Array, Float32Array]} onPut={setRound} onClose={back} />}
    </Stage>
  );
}

function Article({ m }: { m: Meta }) {
  const normalRounds = m.rounds.filter((r) => r.name[0] === 'r');
  const f = m.rounds[m.rounds.length - 1];
  return (
    <>
      <h2>What is a GAN?</h2>
      <p>
        GAN stands for generative adversarial network. “Generative” means that it makes new pictures. “Adversarial” means that two networks work
        against each other. The forger is usually called the generator, and the detective the discriminator. Ian Goodfellow and colleagues described the
        idea in 2014.
      </p>
      <h2>How do they learn?</h2>
      <p>
        In every round the detective sees {m.batch} real pictures and {m.batch} forgeries and changes its weights to tell them apart better. Then the forger makes {m.batch} new
        ones, asks the detective, and changes its own weights so that the scores go up. The real pictures never reach the forger.
      </p>
      <h2>Why is it hard to train?</h2>
      <p>
        Most networks have one loss that goes down. Here two losses pull against each other, so neither tells you how good the pictures are. The
        forger can also find one trick and repeat it, which is called mode collapse. In our experiment with the frozen detective, it did: two forgeries
        differ by only {num(f.variety, 3)}, while two real test pictures differ by {num(m.reality.variety, 3)}.
      </p>
      <h2>How good did it get?</h2>
      <p>We measured 1,000 forgeries after each saved round. “Fools” means a score above 50% from the detective of the same round.</p>
      <div className="un-scroll">
        <table className="un-read">
          <thead>
            <tr>
              <th scope="col">Round</th>
              <th scope="col">Real pictures score</th>
              <th scope="col">Forgeries score</th>
              <th scope="col">Forgeries that fool</th>
              <th scope="col">Distance to nearest training picture</th>
            </tr>
          </thead>
          <tbody>
            {normalRounds.map((r) => (
              <tr key={r.name}>
                <th scope="row">{whole(r.step)}</th>
                <td>{pct(r.real)}</td>
                <td>{pct(r.fake)}</td>
                <td>{pct(r.fooled)}</td>
                <td>{num(r.gap, 3)}</td>
              </tr>
            ))}
            <tr>
              <th scope="row">Real test pictures</th>
              <td />
              <td />
              <td />
              <td>{num(m.reality.gap, 3)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        At round 0 nobody has learned anything: every picture scores just above one half, so “100% fool” means nothing there. The distance goes down
        almost all the way, but the last forgeries are still about twice as far from the training pictures as real test pictures are.
      </p>
      <h2>And today?</h2>
      <p>
        A GAN makes a picture in one go, which is fast. Many newer picture makers, such as <a href="#/stable-diffusion">Stable Diffusion</a>, remove noise in many
        steps instead. A <a href="#/vae">VAE</a> trained on the same clothes gives blurrier pictures, but also a map you can walk on.
      </p>
      <h2>What is real here</h2>
      <p>
        Your browser runs both networks, and we checked the numbers against PyTorch. They were trained for this page on the {whole(m.train)} training
        pictures of Fashion-MNIST: {whole(normalRounds[normalRounds.length - 1].step)} rounds in {m.seconds} seconds on a small graphics card. While it learns, the detective also
        ignores a random 30% of its values (dropout). That is switched off here.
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
                ['Forger, unfold and rescale', '64 maps of 7×7', 16 * 3136 + 128],
                ['Forger, enlarge and rescale', '32 maps of 14×14', 64 * 32 * 16 + 64],
                ['Forger, enlarge', 'one picture, 28×28', 32 * 16 + 1],
                ['Forger together', '', m.forger],
                ['Detective, filters 4×4', '24 maps of 14×14', 24 * 16 + 24],
                ['Detective, filters 4×4', '48 maps of 7×7', 24 * 48 * 16 + 48],
                ['Detective, score', 'one number', 48 * 49 + 1],
                ['Detective together', '', m.detective],
              ] as const
            ).map(([n, r, c]) => (
              <tr key={n + r}>
                <th scope="row">{n}</th>
                <td>{r}</td>
                <td>{whole(c)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">Data: Fashion-MNIST by Zalando Research, MIT licence.</p>
      <h2>How to use this page</h2>
      <p>
        Take new noise, choose a round at the bottom, or show the detective another real picture. Click any small picture to see its sum. Escape or a
        click on empty space goes back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, and for weights <Key scale="weight" low="negative" high="positive" />
      </p>
    </>
  );
}
