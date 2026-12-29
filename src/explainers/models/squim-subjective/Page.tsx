import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { At, NetPage, Neuron, Pixels, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, num, pct, reducedMotion, usePack } from '../../ui';
import { PlayButton, TimeAxis, Volume, Wave, position, stop, usePlaying, useSounds, useStopOn, type Clip } from '../tacotron2/sound';
import { Article } from './Article';
import { CARD, PartCard, type Part, type Spot } from './Cards';
import { DRAWN, LAYERS, PROJ, buildSide, compare, type Compared, type ModelMeta, type RefId, type Side, type TestId } from './data';
import './squims.css';

/* Board, in design pixels */
const W = 1440;
const H = 772;
const ROWS = [64, 352];
const HEIGHT = 211;
const IN = { x: 18, w: 132, h: 96 };
const STRIP = { h: 22, pitch: 27 };
const CONV = { x: 178, pitch: 50, w: 44 };
const TR = { x: 542, pitch: 35, w: 29 };
const PRO = { x: 986, w: 84 };
const RIGHT = { x: 1130, w: 292, weigh: 66, five: 218, score: 400 };
const BARS = { x: 400, y: 604, w: 100, h: 74 };
const colX = (l: string) => (l[0] === 'c' ? CONV.x + Number(l[1]) * CONV.pitch : TR.x + Number(l.slice(1)) * TR.pitch);

export const TESTS: Record<TestId, { name: string; how: string }> = {
  clean: { name: 'Clean', how: 'Nothing was changed.' },
  hiss: { name: 'A little hiss', how: 'Hiss was added. The voice has 100 times more energy than the hiss.' },
  loud: { name: 'Loud hiss', how: 'Hiss was added. It has as much energy as the voice.' },
  phone: { name: 'Telephone', how: 'Only the pitches from 300 to 3,000 Hz are left, as on an old telephone line.' },
  muffled: { name: 'Muffled', how: 'Pitches above 1,000 Hz were taken away, as if the voice came through a wall.' },
  echo: { name: 'Echo', how: 'Every sound is followed by half a second of echo that fades out.' },
  coarse: { name: 'Coarse steps', how: 'Every sample was rounded to one of a few levels.' },
  noise: { name: 'Only hiss', how: 'There is no voice at all, only hiss.' },
};
export const REFS: Record<RefId, { name: string; how: string }> = {
  other: { name: 'Another person', how: 'a clean recording of another person, with other words' },
  clean: { name: 'The same recording', how: 'the same sentence before the damage' },
  noisy: { name: 'A noisy one', how: 'the other person again, but with loud hiss' },
};

const TOUR: Array<TourStep & { part: Part | null; test?: TestId; reference?: RefId; side?: 0 | 1 }> = [
  { part: null, title: 'What would a listener say?', text: 'People can rate a recording from 1, bad, to 5, excellent. This model guesses such a rating. It does so by comparing the recording with a clean one.' },
  { part: 'sound', title: 'Two recordings', text: 'The upper sound is the one to judge. The lower one is the clean reference. It may be another person with other words. We damaged the upper one ourselves.' },
  { part: 'filter', side: 0, title: 'From sound to moments', text: 'Seven layers of filters make the sound shorter and shorter. 54,400 samples become 169 moments, each one a fiftieth of a second.' },
  { part: 'listen', side: 0, title: 'Twelve layers of attention', text: 'Then every moment looks at all others, twelve times in a row. This large part is a wav2vec 2.0 network. It learned from speech without any labels.' },
  { part: 'project', side: 0, title: 'Down to 32 numbers', text: 'For each moment, 768 numbers become 32. The reference goes through exactly the same network, so both sides can be compared.' },
  { part: 'weigh', title: 'Side by side', text: 'Now each moment has 32 numbers from the reference and 32 from the sound. One small layer decides how much each moment counts. Here, all of them count almost the same.' },
  { part: 'five', title: 'How far below the reference?', text: 'The weighted average becomes five shares, for 0 to 4 points of difference. Their average is taken off 5. The rest is the score.' },
  { part: 'compare', left: true, title: 'Eight sounds', text: 'With a clean voice as the reference, the undamaged sentence gets 4.14. Echo and coarse steps get 2.14. So far, this makes sense.' },
  { part: 'compare', left: true, test: 'loud', title: 'But loud hiss scores better?', text: 'With loud hiss, the score is 3.51. With only a little hiss, it was 2.32. That is the wrong way round. A guess is not a listener.' },
  { part: 'compare', left: true, reference: 'noisy', title: 'The reference matters', text: 'Now the reference is noisy itself. Every sound gets a better score, although not one of them has changed. So the reference must be clean.' },
];

export default function Page() {
  const { pack, gate } = usePack<ModelMeta>('squim-subjective/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<ModelMeta> }) {
  const m = model.meta;
  const [test, setTest] = useState<TestId>('hiss');
  const [reference, setReference] = useState<RefId>('other');
  const [part, setPart] = useState<Part | null>(null);
  const [frame, setFrame] = useState(45);
  const [spot, setSpot] = useState<Spot>({ side: 0, layer: m.look[2] });
  const a = usePack(`squim-subjective/${test}`);
  const b = usePack(`squim-subjective/${reference}`);
  const { sounds, failed, retry } = useSounds([test, reference].map((f) => `squim-subjective/${f}.wav`));
  const ready = useMemo(() => {
    if (!a.pack || !b.pack || !sounds) return null;
    const sides = [buildSide(model, a.pack, sounds[0].channels[0]), buildSide(model, b.pack, sounds[1].channels[0])] as [Side, Side];
    // The two sounds have their own names even when they are the same recording, so only one button lights up.
    return { test, reference, sides, result: compare(model, sides[0], sides[1]), clips: sounds.map((sound, i): Clip => ({ id: `${i ? 'reference' : 'test'}-${[test, reference][i]}`, timeline: i ? 'reference' : 'test', sound })) };
  }, [a.pack, b.pack, sounds]); // eslint-disable-line react-hooks/exhaustive-deps
  const last = useRef<typeof ready>(null);
  if (ready) last.current = ready;
  const shown = last.current;
  useStopOn(`${test}-${reference}`);

  // While a sound plays, the board shows the moment that is heard.
  const playing = usePlaying();
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => {
      const p = position();
      if (p !== null) setFrame(Math.floor((p * m.rate) / 320));
    }, reducedMotion() ? 250 : 60);
    return () => clearInterval(t);
  }, [playing, m]);

  const pick = (s: Partial<Spot>) => setSpot((o) => ({ ...o, ...s }));
  const controls = (
    <>
      <PlayButton plain clip={shown?.clips[0] ?? null} name="the sound to judge">
        Play
      </PlayButton>
      <Volume />
      <Choice label="Compare with" value={reference} onChange={setReference} options={m.refs.map((r) => ({ value: r, label: REFS[r].name }))} />
      {failed && (
        <button type="button" className="xp-btn" onClick={retry}>
          The sound did not load. Try again
        </button>
      )}
    </>
  );
  return (
    <NetPage
      title="SQUIM Subjective Explainer"
      tagline="Watch a network guess a listener’s rating"
      kind="recorded"
      controls={controls}
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setPart(step?.part ?? null);
        setTest(step?.test ?? 'hiss');
        setReference(step?.reference ?? 'other');
        if (step?.side !== undefined) pick({ side: step.side });
        stop();
      }}
      article={<Article meta={m} />}
    >
      {shown ? <Board model={model} {...shown} setTest={setTest} part={part} setPart={setPart} spot={spot} pick={pick} t={Math.max(0, Math.min(m.frames - 1, frame))} setFrame={setFrame} /> : (a.gate ?? b.gate ?? <p className="xp-message">Loading the sounds…</p>)}
    </NetPage>
  );
}

type Zone = 'in' | 'conv' | 'attention' | 'numbers' | 'weigh' | 'five' | 'score' | 'bars';
const LIT: Record<Part, Zone[]> = {
  sound: ['in', 'bars'],
  filter: ['in', 'conv'],
  listen: ['attention'],
  project: ['attention', 'numbers'],
  weigh: ['numbers', 'weigh'],
  five: ['weigh', 'five', 'score'],
  compare: ['in', 'score', 'bars'],
};
/** These cards are about one of the two sounds. */
const ONE: Part[] = ['filter', 'listen', 'project'];

export interface Shown {
  test: TestId;
  reference: RefId;
  sides: [Side, Side];
  result: Compared;
  clips: Clip[];
}
function Board({ model, test, reference, sides, result, clips, setTest, part, setPart, spot, pick, t, setFrame }: Shown & { model: Pack<ModelMeta>; setTest: (t: TestId) => void; part: Part | null; setPart: (p: Part | null) => void; spot: Spot; pick: (s: Partial<Spot>) => void; t: number; setFrame: (t: number) => void }) {
  const m = model.meta;
  const T = m.frames;
  const lit = (z: Zone, side?: number) => !part || (LIT[part].includes(z) && (side === undefined || !ONE.includes(part) || spot.side === side));
  const wire = (side: number, ...z: Zone[]) => (part ? (z.every((v) => lit(v, side)) ? 'on' : 'off') : 'idle');
  const both = (...z: Zone[]) => (part ? (z.every((v) => lit(v)) ? 'on' : 'off') : 'idle');
  const open = (p: Part, s: Partial<Spot> = {}) => {
    pick(s);
    setPart(p);
  };
  const seconds = m.samples / m.rate;
  const now = (t * 320 + 200) / m.rate;
  const mark = [{ from: now - 0.012, to: now + 0.012 }];
  const toTime = (share: number | null) => {
    if (share === null) return;
    stop();
    setFrame(Math.max(0, Math.min(T - 1, Math.floor(share * T))));
  };
  const pictures = useMemo(
    () =>
      sides.map((s) => {
        const layers = LAYERS.map((l) => {
          const { data, shape } = s.map(l);
          const cols = shape[1];
          return { limit: strong(data), rows: Array.from({ length: DRAWN }, (_, c) => ({ data: data.subarray(c * cols, c * cols + cols), rows: 1, cols })) };
        });
        // 32 rows, one column for each moment.
        const numbers = Float32Array.from({ length: PROJ * T }, (_, i) => s.proj[(i % T) * PROJ + Math.floor(i / T)]);
        return { layers, numbers, limit: strong(numbers) };
      }),
    [sides, T],
  );
  const loud = useMemo(() => Math.max(...sides.map((s) => s.sound.reduce((a, v) => Math.max(a, Math.abs(v)), 0))), [sides]);

  // On a narrow screen the board scrolls: when the tour goes home, go back to the start.
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!part) root.current?.querySelector('.nx-stage')?.scrollTo({ left: 0, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [part]);

  const mid = (row: number) => ROWS[row] + HEIGHT / 2;
  const refIndex = m.refs.indexOf(reference);
  return (
    <div className="sqs" ref={root}>
      <Stage width={W} height={H} label="SQUIM Subjective, from two recordings to one rating" onBack={() => setPart(null)}>
        <Wires width={W} height={H}>
          {[0, 1].map((r) => (
            <g key={r}>
              <Wire d={`M${IN.x + IN.w} ${mid(r)}H${CONV.x}`} state={wire(r, 'in', 'conv')} width={2.5} />
              <Wire d={`M${CONV.x} ${mid(r)}H${colX('c6') + CONV.w}`} state={wire(r, 'conv')} width={2.5} />
              <Wire d={`M${colX('c6') + CONV.w} ${mid(r)}H${TR.x}`} state={wire(r, 'conv', 'attention')} width={2.5} />
              <Wire d={`M${TR.x} ${mid(r)}H${colX('t11') + TR.w}`} state={wire(r, 'attention')} width={2.5} />
              <Wire d={`M${colX('t11') + TR.w} ${mid(r)}H${PRO.x}`} state={wire(r, 'attention', 'numbers')} width={2.5} />
              <Wire d={curve(PRO.x + PRO.w, mid(r), RIGHT.x, RIGHT.weigh + 56)} state={wire(r, 'numbers', 'weigh')} width={2.5} />
            </g>
          ))}
          <Wire d={`M${RIGHT.x + RIGHT.w / 2} ${RIGHT.weigh + 92}V${RIGHT.five}`} state={both('weigh', 'five')} width={2.5} />
          <Wire d={`M${RIGHT.x + RIGHT.w / 2} ${RIGHT.five + 148}V${RIGHT.score}`} state={both('five', 'score')} width={2.5} />
        </Wires>

        {ROWS.map((y, r) => {
          const p = pictures[r];
          const who = r ? 'Reference' : 'To judge';
          return (
            <div key={r}>
              <At x={IN.x} y={y + 8} w={IN.w} dim={!lit('in')} className="sqs-in">
                <span>
                  <b>{who}</b>
                  <small>{r ? REFS[reference].name : TESTS[test].name}</small>
                </span>
                <PlayButton clip={clips[r]} name={r ? 'the reference' : 'the sound to judge'} small />
              </At>
              <PicButton x={IN.x} y={mid(r) - IN.h / 2 + 6} w={IN.w} h={IN.h} label={`${who}: open what was done to the sound`} dim={!lit('in')} active={part === 'sound'} onClick={(s) => (toTime(s), open('sound'))}>
                <Wave data={sides[r].sound} rate={m.rate} w={IN.w} h={IN.h} top={loud} label={who} marks={mark} clip={clips[r]} />
              </PicButton>
              <Heading x={CONV.x} y={y - 50} w={350} name={r ? 'The same filters again' : '7 layers of filters'} say={r ? undefined : '512 channels, fewer and fewer moments'} dim={!lit('conv', r)} />
              <Heading x={TR.x} y={y - 50} w={420} name={r ? 'The same attention again' : '12 layers of attention'} say={r ? undefined : '768 channels, 169 moments'} dim={!lit('attention', r)} />
              {LAYERS.map((l, i) => {
                const conv = l[0] === 'c';
                const zone = conv ? 'conv' : 'attention';
                const n = Number(l.slice(1));
                return (
                  <div key={l}>
                    <At x={colX(l) - 4} y={y - 22} w={(conv ? CONV.w : TR.w) + 8} dim={!lit(zone, r)} className="sqs-count">
                      {conv ? m.sizes[i][1].toLocaleString('en') : n + 1}
                    </At>
                    {p.layers[i].rows.map((q, c) => (
                      <Neuron key={c} x={colX(l)} y={y + c * STRIP.pitch} size={conv ? CONV.w : TR.w} height={STRIP.h} {...q} limit={p.layers[i].limit} label={`${who}, ${conv ? 'filter' : 'attention'} layer ${n + 1}, channel ${m.pick[l][c] + 1} of ${m.sizes[i][0]}. Open the maths`} dim={!lit(zone, r)} active={(spot.side === r && (part === 'filter' ? l === 'c0' && m.pick.c0[c] === m.filter : part === 'listen' ? l === `t${spot.layer}` : false)) || undefined} onOpen={() => (conv ? open('filter', { side: r as 0 | 1 }) : open('listen', { side: r as 0 | 1, layer: near(m.look, n) }))} />
                    ))}
                  </div>
                );
              })}
              <At x={PRO.x - 10} y={y - 44} w={PRO.w + 20} dim={!lit('numbers', r)} className="sqs-top">
                <b>32 numbers</b>
                <span>169 moments</span>
              </At>
              <PicButton x={PRO.x} y={y} w={PRO.w} h={HEIGHT} label={`${who}: 32 numbers for every moment. Open the sum`} dim={!lit('numbers', r)} active={part === 'project' && spot.side === r} onClick={(s) => (toTime(s), open('project', { side: r as 0 | 1 }))}>
                <Pixels data={p.numbers} rows={PROJ} cols={T} limit={p.limit} />
              </PicButton>
            </div>
          );
        })}

        {/* Compared */}
        <Heading x={RIGHT.x} y={RIGHT.weigh - 50} w={RIGHT.w} name="Which moments count?" dim={!lit('weigh')} />
        <PicButton x={RIGHT.x} y={RIGHT.weigh - 22} w={RIGHT.w} h={112} label="The weight of every moment. Open the maths" dim={!lit('weigh')} active={part === 'weigh'} onClick={(s) => (toTime(s), open('weigh'))}>
          <Shares shares={result.shares} at={t} w={RIGHT.w} h={112} />
        </PicButton>
        <Heading x={RIGHT.x} y={RIGHT.five - 26} w={RIGHT.w} name="Points below the reference" dim={!lit('five')} back />
        <At x={RIGHT.x} y={RIGHT.five} dim={!lit('five')}>
          <button type="button" data-nav="" tabIndex={-1} className="sqs-five" style={{ width: RIGHT.w }} data-active={part === 'five' || undefined} aria-label="The five shares. Open how they become a score" onClick={() => open('five')}>
            {result.steps.map((v, i) => (
              <span key={i}>
                <b>{i}</b>
                <i>
                  <u style={{ width: `${v * 100}%` }} />
                </i>
                <em>{pct(v)}</em>
              </span>
            ))}
          </button>
        </At>
        <At x={RIGHT.x} y={RIGHT.score} dim={!lit('score')}>
          <button type="button" data-nav="" tabIndex={-1} className="sqs-score" style={{ width: RIGHT.w }} data-active={part === 'compare' || undefined} aria-label={`The guessed rating is ${num(result.score)} of 5. Open the comparison`} onClick={() => open('compare')}>
            <small>Guessed rating</small>
            <strong>
              {num(result.score)} <span>of 5</span>
            </strong>
            <span className="sqs-gauge">
              <i style={{ width: `${((result.score - 1) / 4) * 100}%` }} />
            </span>
            <span className="sqs-words">
              {['1 bad', '2 poor', '3 fair', '4 good', '5 excellent'].map((w) => (
                <em key={w}>{w}</em>
              ))}
            </span>
            <small>5 − {num(result.gap)}. No real listener rated this sound.</small>
          </button>
        </At>

        {/* Eight sounds to choose from */}
        <Heading x={BARS.x} y={BARS.y - 6} w={860} name="Choose a sound to judge" say={`its guessed rating, compared with: ${REFS[reference].how}`} dim={!lit('bars')} />
        {m.tests.map((id, i) => {
          const v = m.table[id][refIndex];
          return (
            <At key={id} x={BARS.x + i * (BARS.w + 6)} y={BARS.y + 18} dim={!lit('bars')}>
              <button type="button" data-nav="" tabIndex={-1} className="sqs-bar" style={{ width: BARS.w }} aria-pressed={id === test} aria-label={`${TESTS[id].name}: ${num(v)}. Judge this sound`} onClick={() => setTest(id)}>
                <span style={{ height: BARS.h }}>
                  <b>{num(v)}</b>
                  <i style={{ height: ((v - 1) / 4) * (BARS.h - 18) }} />
                </span>
                {TESTS[id].name}
              </button>
            </At>
          );
        })}

        {/* Bottom left */}
        <At x={IN.x} y={600} w={330} className="sqs-say">
          <p>
            Moment <b>{t + 1}</b> of {T}, at {now.toFixed(2)} s
          </p>
          <input type="range" min={0} max={T - 1} value={t} aria-label="Moment" aria-valuetext={`${now.toFixed(2)} seconds`} onChange={(ev) => (stop(), setFrame(Number(ev.target.value)))} />
          <TimeAxis to={seconds} w={330} ticks={4} />
          <div className="sqs-keys">
            <span>
              Numbers <Key />
            </span>
            <span>
              Shares <i className="sqs-swatch" />
            </span>
          </div>
        </At>

        {part && <PartCard part={part} model={model} shown={{ test, reference, sides, result, clips }} t={t} setFrame={(f) => (stop(), setFrame(f))} spot={spot} pick={pick} onClose={() => setPart(null)} at={CARD[part]} />}
      </Stage>
    </div>
  );
}
const near = (list: number[], n: number) => list.reduce((a, v) => (Math.abs(v - n) < Math.abs(a - n) ? v : a));

/** The share of every moment, as a filled shape with the chosen moment marked. */
function Shares({ shares, at, w, h }: { shares: number[]; at: number; w: number; h: number }) {
  const top = Math.max(...shares);
  const x = (i: number) => (i / shares.length) * w;
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="sqs-shares" role="img" aria-label="Share of every moment">
      <rect x={x(at) - 1} y={0} width={x(1) + 2} height={h} />
      {shares.map((v, i) => (
        <path key={i} d={`M${x(i + 0.5)} ${h}v${-(v / top) * (h - 16)}`} />
      ))}
      <text x={6} y={12}>
        highest: {pct(top)}
      </text>
    </svg>
  );
}

/** The size that nearly all values stay under. */
const strong = (a: ArrayLike<number>) => Float32Array.from(a, Math.abs).sort()[Math.floor((a.length - 1) * 0.98)] || 1e-6;

/** A picture that opens a card. `onClick` gets the place of the pointer as a share, or null from the keyboard. */
function PicButton({ x, y, w, h, label, dim, active, onClick, children }: { x: number; y: number; w: number; h: number; label: string; dim: boolean; active: boolean; onClick: (sx: number | null) => void; children: ReactNode }) {
  const click = (ev: MouseEvent<HTMLButtonElement>) => {
    const b = ev.currentTarget.getBoundingClientRect();
    onClick(ev.detail ? (ev.clientX - b.left) / b.width : null);
  };
  return (
    <At x={x} y={y} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="sqs-pic" data-active={active || undefined} style={{ width: w, height: h }} aria-label={label} title={label} onClick={click}>
        {children}
      </button>
    </At>
  );
}

function Heading({ x, y, w, name, say, dim, back }: { x: number; y: number; w: number; name: string; say?: string; dim: boolean; back?: boolean }) {
  return (
    <At x={x} y={y} w={w} dim={dim} className={`sqs-heading${back ? ' sqs-back' : ''}`}>
      <b>{name}</b>
      {say && <span>{say}</span>}
    </At>
  );
}
