import { useMemo, useState, type ReactNode } from 'react';
import { At, NetPage, Note, Stage, Wire, Wires, type TourStep } from '../../net';
import { usePack } from '../../ui';
import { useLook, whole } from '../unet/parts';
import { AttentionCard, Curve, DecoderCard, EncoderCard, GuidanceCard, LatentCard, PlainCard, ResCard, SchedulerCard, TextCard, TimeCard, pieceName } from './Cards';
import { plan, times, unetTiles, type Meta, type Tile } from './model';
import '../clip/clip.css';
import '../unet/unet.css';
import './sd.css';

type View = { at: 'home' | 'words' | 'encoder' | 'latent' | 'time' | 'plan' | 'guidance' } | { at: 'tile'; id: string } | { at: 'decoder'; i: number };
interface Step extends TourStep {
  view: View;
  look?: number;
}
const TOUR: Step[] = [
  { view: { at: 'home' }, look: 0, title: 'What is this?', text: 'Stable Diffusion turns a sentence into a picture. This page shows only how it is built. The model was not run here, so there are no pictures and no made-up values.' },
  { view: { at: 'words' }, title: 'Your words', text: 'The sentence is cut into pieces. Every piece has a number in a long list.' },
  { view: { at: 'encoder' }, title: 'Read the sentence', text: 'Twelve layers read it. They come from CLIP, and give 768 numbers for each of 77 pieces.' },
  { view: { at: 'latent' }, title: 'Start with noise', text: 'The picture starts as random noise. It is small: 4 maps of 64 × 64. That saves a lot of work.' },
  { view: { at: 'time' }, title: 'Which step?', text: 'The noise goes away in many steps. The network is told which step it is.' },
  { view: { at: 'tile', id: 'unet.down_blocks.1.attentions.0' }, title: 'The words come in', text: 'In 16 attention parts every place of the picture reads the words. This is how the text steers the picture.' },
  { view: { at: 'tile', id: 'unet.up_blocks.3.resnets.2' }, left: true, title: 'Bridges', text: 'On the way up, copies from the way down come over 12 bridges, so details are not lost.' },
  { view: { at: 'tile', id: 'unet.out' }, left: true, title: 'Guess the noise', text: 'The U-Net does not draw the picture. It guesses which part of its input is noise.' },
  { view: { at: 'plan' }, left: true, title: 'Remove a little, again', text: 'The scheduler takes some of the guessed noise away. Then the U-Net looks again. With 50 steps it is asked 51 times.' },
  { view: { at: 'guidance' }, left: true, title: 'Listen harder', text: 'Each time it guesses with and without your words. The difference is made stronger.' },
  { view: { at: 'decoder', i: 4 }, left: true, title: 'Make it big', text: 'At the end the decoder turns the small hidden picture into 512 × 512 pixels.' },
  { view: { at: 'home' }, look: 0, title: 'Your turn', text: 'Click any part to see its shapes and how many numbers it has learned.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('stable-diffusion/model');
  const [view, setView] = useState<View>({ at: 'home' });
  const [prompt, setPrompt] = useState('0');
  const [look, setLook] = useState<number | null>(null);
  useLook(look, W);
  if (!pack) return gate;
  const m = pack.meta;
  return (
    <NetPage
      title="Stable Diffusion Explainer"
      tagline="From words and noise to a picture"
      kind="structure"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setLook(t?.look ?? null);
      }}
      controls={
        <label className="cl-pick">
          Sentence{' '}
          <select value={prompt} onChange={(ev) => setPrompt(ev.target.value)}>
            {m.prompts.map((p, i) => (
              <option key={i} value={i}>
                {p.text}
              </option>
            ))}
          </select>
        </label>
      }
      article={<Article m={m} />}
    >
      <Board m={m} view={view} setView={setView} prompt={Number(prompt)} />
    </NetPage>
  );
}

const W = 1560;
const H = 768;
const T = 30;
const GAP = 34;
/** Height of a part by the size of its maps, and where each level of the U stands. */
const TALL: Record<number, number> = { 64: 96, 32: 72, 16: 54, 8: 40 };
const LEVEL: Record<number, number> = { 64: 150, 32: 288, 16: 402, 8: 498 };
const MID_Y = 600;
const DOWN_X = [464, 500, 560, 640];
const MID_X = 738;
const UP_X = [856, 846, 884, 922];
const DEC = { x: 1206, y: 352, tall: { 64: 40, 128: 62, 256: 92, 512: 132 } as Record<number, number> };
const BUS = 728;
const ICON: Record<string, string> = { conv: '·', out: '·', res: 'R', attn: 'A', down: '↓', up: '↑' };
const SAID: Record<string, string> = { conv: 'First filters', out: 'Last filters', res: 'Residual block', attn: 'Attention', down: 'Make smaller', up: 'Make bigger' };

interface Spot {
  t: Tile;
  x: number;
  y: number;
  h: number;
}
/** Where every part of the U-Net stands. */
function layout(m: Meta) {
  const spots = new Map<string, Spot>();
  const put = (t: Tile, x: number, y: number, size: number) => spots.set(t.id, { t, x, y: y - TALL[size] / 2, h: TALL[size] });
  put(m.unet.conv_in, DOWN_X[0] - GAP, LEVEL[64], 64);
  m.unet.down.forEach((b, i) => b.forEach((t, k) => put(t, DOWN_X[i] + k * GAP, LEVEL[t.in[1]], t.in[1])));
  m.unet.mid.forEach((t, k) => put(t, MID_X + k * GAP, MID_Y, 8));
  m.unet.up.forEach((b, i) => b.forEach((t, k) => put(t, UP_X[i] + k * GAP, LEVEL[t.in[1]], t.in[1])));
  put(m.unet.out, UP_X[3] + 6 * GAP, LEVEL[64], 64);
  return spots;
}

function Board({ m, view, setView, prompt }: { m: Meta; view: View; setView: (v: View) => void; prompt: number }) {
  const spots = useMemo(() => layout(m), [m]);
  const kept = useMemo(() => plan(m.scheduler), [m]);
  const home = view.at === 'home';
  const back = () => setView({ at: 'home' });
  const now = view.at === 'tile' ? spots.get(view.id)! : null;
  const chain = useMemo(() => unetTiles(m), [m]);
  const before = now ? chain[chain.findIndex((t) => t.id === now.t.id) - 1]?.id : undefined;
  const reads = new Set([now?.t.id, now?.t.skip, before]);
  const tileOff = (id: string) => !home && !(view.at === 'tile' ? reads.has(id) : view.at === 'time' ? spots.get(id)!.t.kind === 'res' : view.at === 'guidance' ? id === 'unet.out' : false);
  const isAttn = now?.t.kind === 'attn';
  const off = (...keys: string[]) => !home && !keys.includes(view.at);
  const wire = (on: boolean) => (on ? 'on' : home ? 'idle' : 'off');
  const p = m.prompts[prompt];
  const words = p.ids.indexOf(49407) + 1;
  const edge = (id: string) => spots.get(id)!;
  const bridge = (t: Tile, i: number) => {
    const a = edge(t.skip!);
    const b = edge(t.id);
    const [x1, x2] = [a.x + T / 2, b.x + T / 2];
    if (a.t.kind === 'down') return `M${x1} ${a.y + a.h}C${x1} ${a.y + a.h + 42} ${x2} ${b.y - 46} ${x2} ${b.y}`;
    const high = a.t.out[1] === 64 ? 40 + (i % 3) * 14 : 26 + (i % 3) * 8;
    return `M${x1} ${a.y}C${x1} ${a.y - high} ${x2} ${b.y - high} ${x2} ${b.y}`;
  };
  // From one level to the next.
  const turns = chain.slice(1).flatMap((t, i) => {
    const [a, b] = [edge(chain[i].id), edge(t.id)];
    if (Math.abs(b.x - a.x) === GAP && b.y === a.y) return [];
    const [x1, x2] = [a.x + T / 2, b.x + T / 2];
    const goesDown = b.y > a.y;
    const [y1, y2] = goesDown ? [a.y + a.h, b.y] : [a.y, b.y + b.h];
    return [{ id: t.id, d: `M${x1} ${y1}C${x1} ${(y1 + y2) / 2} ${x2} ${(y1 + y2) / 2} ${x2} ${y2}` }];
  });
  const decX = (i: number) => DEC.x + i * 38;
  const name = (id: string) => {
    const t = edge(id).t;
    return `${SAID[t.kind].toLowerCase()}, ${times(t.out)}`;
  };
  const button = (key: string, active: boolean, label: string, onClick: () => void, className: string, inner: ReactNode) => (
    <button key={key} type="button" className={className} data-nav="" tabIndex={-1} data-active={active || undefined} aria-label={label} title={label} onClick={onClick}>
      {inner}
    </button>
  );
  const card = { m, onClose: back };
  // Beside the part: to the right on the way down, to the left on the way up.
  const beside = (w: number) => {
    const s = now!;
    const x = s.x < 800 ? s.x + 60 : s.x - w - 30;
    return { x, y: Math.max(20, Math.min(isAttn ? 130 : 250, s.y - 40)) };
  };
  return (
    <Stage width={W} height={H} label="Stable Diffusion: text encoder, U-Net, scheduler and decoder" onBack={back}>
      <Wires width={W} height={H}>
        <Wire d="M118 460H146" state={wire(view.at === 'encoder')} width={2} />
        <Wire d="M214 460H246" state={wire(view.at === 'encoder')} width={2} />
        <Wire d={`M270 582V${BUS}H${now && isAttn ? Math.max(1090, now.x + T / 2) : 1090}`} state={wire(!!isAttn)} width={3} color="var(--share)" />
        {isAttn && <Wire d={`M${now!.x + T / 2} ${BUS}V${now!.y + now!.h}`} state="on" width={3} color="var(--share)" />}
        <Wire d={`M366 ${LEVEL[64]}H${DOWN_X[0] - GAP}`} state={wire(view.at === 'latent' || now?.t.id === 'unet.conv_in')} width={3} />
        {chain.slice(1).map((t, i) => {
          const [a, b] = [edge(chain[i].id), edge(t.id)];
          return b.y === a.y && b.x - a.x === GAP ? <Wire key={t.id} d={`M${a.x + T} ${a.y + a.h / 2}H${b.x}`} state={wire(now?.t.id === t.id)} width={2} /> : null;
        })}
        {turns.map((t) => (
          <Wire key={`t${t.id}`} d={t.d} state={wire(now?.t.id === t.id)} width={3} />
        ))}
        {chain.filter((t) => t.skip).map((t, i) => (
          <Wire key={`s${t.id}`} d={bridge(t, i)} state={wire(now?.t.id === t.id)} width={now?.t.id === t.id ? 3 : 1.5} />
        ))}
        <Wire d={`M${UP_X[3] + 6 * GAP + T} ${LEVEL[64]}H1192`} state={wire(now?.t.id === 'unet.out' || view.at === 'guidance')} width={3} />
        <Wire d={`M1274 ${LEVEL[64]}H1306`} state={wire(view.at === 'plan')} width={3} />
        <Wire d={`M1420 62V22H330V${LEVEL[64] - 40}`} state={wire(view.at === 'plan')} width={3} />
        <Wire d={`M1322 208V284H1184V${DEC.y}H${DEC.x}`} state={wire(view.at === 'decoder' && view.i === 0)} width={3} />
        {m.vae.tiles.slice(1).map((t, i) => (
          <Wire key={t.id} d={`M${decX(i) + T} ${DEC.y}H${decX(i + 1)}`} state={wire(view.at === 'decoder' && view.i === i + 1)} width={2} />
        ))}
        <Wire d={`M${decX(7) + T / 2} ${DEC.y + 66}V474`} state={wire(view.at === 'decoder' && view.i === 7)} width={3} />
      </Wires>

      <At x={14} y={300} w={260} className="un-side" dim={off('words', 'encoder') && !isAttn}>
        Text encoder
      </At>
      <At x={14} y={330} w={104} dim={off('words', 'encoder')}>
        {button(
          'words',
          view.at === 'words',
          'The pieces of the sentence',
          () => setView({ at: 'words' }),
          'st-pieces',
          <>
            {p.pieces.slice(0, words).map((w, i) => (
              <span key={i} data-mark={i === 0 || i === words - 1 || undefined}>
                {pieceName(w)}
              </span>
            ))}
            <span data-mark="">… up to 77</span>
          </>,
        )}
      </At>
      <At x={146} y={340} w={68} h={240} dim={off('encoder')}>
        {button('encoder', view.at === 'encoder', 'The 12 layers of the text encoder', () => setView({ at: 'encoder' }), 'st-bars', Array.from({ length: m.text.layers }, (_, i) => <i key={i} />))}
      </At>
      <At x={136} y={586} w={88} className="un-size" dim={off('encoder')}>
        12 layers
      </At>
      <At x={246} y={340} w={48} h={240} dim={off('encoder') && !isAttn}>
        {button('states', false, 'The text as 77 lists of 768 numbers', () => setView({ at: 'encoder' }), 'st-tile', <span style={{ writingMode: 'vertical-rl' }}>77 × 768</span>)}
      </At>
      <At x={300} y={BUS - 24} w={560} className="un-size" dim={!home && !isAttn} style={{ textAlign: 'left' }}>
        the text goes to all 16 attention parts (A)
      </At>

      <At x={270} y={LEVEL[64] - 68} w={130} className="un-name" dim={off('latent', 'plan')}>
        noisy picture
      </At>
      <At x={290} y={LEVEL[64] - 38} w={78} h={78} dim={off('latent', 'plan') && now?.t.id !== 'unet.conv_in'}>
        {button('latent', view.at === 'latent', 'The noisy hidden picture, 4 × 64 × 64', () => setView({ at: 'latent' }), 'st-stack', [0, 1, 2, 3].map((i) => <i key={i} style={{ left: i * 5, top: i * 5 }} />))}
      </At>
      <At x={270} y={LEVEL[64] + 42} w={130} className="un-size" dim={off('latent', 'plan')}>
        4 × 64 × 64
      </At>
      <At x={284} y={240} w={92} h={30} dim={off('time')}>
        {button('time', view.at === 'time', 'The step number', () => setView({ at: 'time' }), 'st-tile', 'step t')}
      </At>
      <At x={270} y={273} w={122} className="un-size" dim={off('time')}>
        goes to every R
      </At>

      <At x={DOWN_X[0] - GAP} y={34} w={200} className="un-side" dim={!home && view.at !== 'tile'}>
        U-Net
      </At>
      {[...spots.values()].map(({ t, x, y, h }) => (
        <At key={t.id} x={x} y={y} w={T} h={h} dim={tileOff(t.id)}>
          <button type="button" className="st-tile" data-kind={t.kind} data-nav="" tabIndex={-1} data-active={now?.t.id === t.id || undefined} aria-label={`${SAID[t.kind]}, ${times(t.in)} to ${times(t.out)}`} title={`${SAID[t.kind]}, ${times(t.out)}`} onClick={() => setView({ at: 'tile', id: t.id })}>
            {ICON[t.kind]}
          </button>
        </At>
      ))}
      {[64, 32, 16, 8].map((s, i) => (
        <At key={s} x={[336, 394, 452, 532][i]} y={LEVEL[s] + (i ? -9 : 54)} w={i ? 100 : 230} className="un-size" dim={!home} style={{ textAlign: 'right' }}>
          {[320, 640, 1280, 1280][i].toLocaleString('en')} × {s} × {s}
        </At>
      ))}
      <At x={430} y={640} w={400} className="st-legend" dim={!home}>
        {(['res', 'attn'] as const).map((k) => (
          <Legend key={k} kind={k}>
            {k === 'res' ? 'Residual block: filters look at neighbours, and hear the step number' : 'Attention: places look at each other, then at the text'}
          </Legend>
        ))}
      </At>

      <At x={1170} y={LEVEL[64] - 68} w={130} className="un-name" dim={off('guidance', 'plan') && now?.t.id !== 'unet.out'}>
        guessed noise
      </At>
      <At x={1194} y={LEVEL[64] - 38} w={78} h={78} dim={off('guidance', 'plan') && now?.t.id !== 'unet.out'}>
        {button('guess', view.at === 'guidance', 'The guessed noise, 4 × 64 × 64', () => setView({ at: 'guidance' }), 'st-stack', [0, 1, 2, 3].map((i) => <i key={i} style={{ left: i * 5, top: i * 5 }} />))}
      </At>
      <At x={1170} y={LEVEL[64] + 42} w={130} className="un-size" dim={off('guidance', 'plan')}>
        4 × 64 × 64
      </At>
      <At x={1150} y={226} w={150} dim={off('guidance')}>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'guidance' })}>
          Why guess twice?
        </button>
      </At>
      <At x={1306} y={62} w={240} dim={off('plan')}>
        {button(
          'plan',
          view.at === 'plan',
          'The scheduler and its noise plan',
          () => setView({ at: 'plan' }),
          'st-plan',
          <>
            <b>Scheduler</b>: takes a little noise away
            <span style={{ display: 'block', margin: '10px 0 6px' }}>
              <Curve kept={kept} w={216} h={62} />
            </span>
            picture (line), noise (dashes), over 1,000 steps
          </>,
        )}
      </At>
      <At x={560} y={2} w={620} className="un-size" dim={off('plan')}>
        back to the start: 50 steps, the U-Net is asked {m.scheduler.steps.length} times
      </At>

      <At x={1316} y={248} w={230} className="un-side" dim={off('decoder')} style={{ textAlign: 'right' }}>
        Decoder, runs once
      </At>
      {m.vae.tiles.map((t, i) => (
        <At key={t.id} x={decX(i)} y={DEC.y - DEC.tall[t.out[1]] / 2} w={T} h={DEC.tall[t.out[1]]} dim={off('decoder') || (view.at === 'decoder' && Math.abs(view.i - i) > 1)}>
          <button type="button" className="st-tile" data-kind={i > 1 && i < 7 ? 'res' : 'plain'} data-nav="" tabIndex={-1} data-active={(view.at === 'decoder' && view.i === i) || undefined} aria-label={`Decoder, ${times(t.in)} to ${times(t.out)}`} title={times(t.out)} onClick={() => setView({ at: 'decoder', i })}>
            <span style={{ writingMode: 'vertical-rl', fontSize: 11 }}>{t.out[0]}</span>
          </button>
        </At>
      ))}
      <At x={1190} y={DEC.y + 70} w={270} className="un-size" dim={off('decoder')} style={{ textAlign: 'left' }}>
        the numbers count the maps; 64×64 grows to 512×512
      </At>
      <At x={1306} y={476} w={230} h={230} className="st-empty" dim={off('decoder')}>
        <span>
          <b>3 × 512 × 512</b>
          <br />
          Here the picture would appear. This model was not run on this page, so we show none.
        </span>
      </At>
      <Note x={14} y={690} w={240}>
        Structure only: every shape and count is real, and there are no values.
      </Note>

      {view.at === 'words' && <TextCard x={330} y={300} {...card} prompt={p} />}
      {view.at === 'encoder' && <EncoderCard x={330} y={262} {...card} />}
      {view.at === 'latent' && <LatentCard x={420} y={90} {...card} />}
      {view.at === 'time' && <TimeCard x={420} y={330} {...card} />}
      {view.at === 'plan' && <SchedulerCard x={650} y={70} {...card} />}
      {view.at === 'guidance' && <GuidanceCard x={590} y={230} {...card} />}
      {view.at === 'decoder' && <DecoderCard x={620} y={220} {...card} i={view.i} />}
      {now?.t.kind === 'res' && <ResCard {...beside(640)} {...card} t={now.t} from={now.t.skip && name(now.t.skip)} />}
      {now && isAttn && <AttentionCard key={now.t.id} {...beside(680)} {...card} t={now.t} />}
      {now && now.t.kind !== 'res' && !isAttn && <PlainCard {...beside(560)} {...card} t={now.t} />}
    </Stage>
  );
}
function Legend({ kind, children }: { kind: 'res' | 'attn'; children: ReactNode }) {
  return (
    <>
      <span className="st-tile" data-kind={kind}>
        {ICON[kind]}
      </span>
      <span>{children}</span>
    </>
  );
}

function Article({ m }: { m: Meta }) {
  const all = m.unet.count + m.vae.count + m.text.count;
  return (
    <>
      <h2>What is Stable Diffusion?</h2>
      <p>
        Stable Diffusion makes a picture from a sentence. It came out in 2022, from researchers at LMU Munich and Runway together with Stability AI. This page shows version 1. It is a latent diffusion
        model: it removes noise step by step, and it does that on a small hidden picture and not on pixels.
      </p>
      <h2>This page is different</h2>
      <p>
        Other explainers here run their model or show recorded values. This one does not. We did not download the weights and did not run the model. You see how it is
        built: every part, every shape, and how many numbers each part has learned. Where a picture would appear, there is an empty frame.
      </p>
      <h2>Four parts work together</h2>
      <p>
        The <a href="/clip/">CLIP</a> text encoder reads the sentence. The <a href="/unet/">U-Net</a> guesses the noise. The scheduler decides how much of it to remove. The decoder of a{' '}
        <a href="/vae/">VAE</a> turns the hidden picture into pixels. The words reach the picture through attention, as in the <a href="/transformer/">Transformer</a>.
      </p>
      <h2>How did it learn?</h2>
      <p>
        In training, a clean picture was made small, and noise was mixed in. The U-Net saw the mix, the step number and the text of the picture, and had to guess the noise. The error between the guess
        and the real noise changed its weights. To make a new picture, we start with noise only and use these guesses many times.
      </p>
      <div className="un-scroll">
        <table className="un-read">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Runs</th>
              <th scope="col">Learned numbers</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Text encoder</th>
              <td>once per sentence</td>
              <td>{whole(m.text.count)}</td>
            </tr>
            <tr>
              <th scope="row">U-Net</th>
              <td>{m.scheduler.steps.length} times for 50 steps, with two guesses each time</td>
              <td>{whole(m.unet.count)}</td>
            </tr>
            <tr>
              <th scope="row">VAE decoder</th>
              <td>once, at the end</td>
              <td>{whole(m.vae.decoder)}</td>
            </tr>
            <tr>
              <th scope="row">VAE encoder</th>
              <td>not needed to make a picture from words</td>
              <td>{whole(m.vae.count - m.vae.decoder)}</td>
            </tr>
            <tr>
              <th scope="row">Together</th>
              <td />
              <td>{whole(all)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>With 4 bytes for each number, that is about {(all * 4e-9).toFixed(1)} GB.</p>
      <h2>What is real here</h2>
      <p>
        We built the parts in PyTorch from the model’s own config files, without any weights, and read all shapes and counts from there. The word pieces come from its real word list, and
        the noise plan follows from its config. The text about how it behaves is general knowledge and was not tested here.
      </p>
      <h2>What you should know</h2>
      <p>
        The model learned from pictures found on the web, with their texts. So it also learned their mistakes and prejudices. Its licence, CreativeML OpenRAIL-M, allows wide use but
        forbids some harmful uses.
      </p>
      <p className="xp-source">Structure: Stable Diffusion v1 config files, licence CreativeML OpenRAIL-M. Built with the diffusers and transformers libraries.</p>
      <h2>How to use this page</h2>
      <p>
        Click any part to see its layers. A taller part has bigger maps. Escape or a click on empty space goes back. With a keyboard, use Tab to enter the network, then the arrow keys and
        Enter.
      </p>
    </>
  );
}
