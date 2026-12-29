import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { Choice, Key, maxAbs, pct, reducedMotion, usePack } from '../../ui';
import { PlayButton, Spectrogram, TimeAxis, Volume, Wave, position, stop, usePlaying, useSounds, useStopOn, type Clip, type Picture } from '../tacotron2/sound';
import { Chart } from '../tacotron2/sound/kit';
import { Article } from './Article';
import { CARD, PartCard, type Part, type Spot } from './Cards';
import { BANDS, LEVELS, UNITS, buildMoment, type ModelMeta, type Moment, type RunId } from './data';
import './wavernn.css';

/* Board, in design pixels */
const W = 1440;
const H = 772;
const LEFT = { x: 18, w: 300 };
const SPEC = { y: 46, h: 110 };
const BLOCK = { y: 196, h: 15, pitch: 17 };
const HELP = { y: 424, h: 22, pitch: 26 };
const COL = { y: 130, h: 220, w: 24 };
const MID = COL.y + COL.h / 2;
const X = { last: 372, mel: 414, fc: 486, h1: 556, r1: 612, h2: 676, r2: 732, f1: 796, f2: 860 };
const MINI = { y: 378, h: 40, w: 18 };
const FAN = { y: 46, h: 384 };
const SCORE = { x: 932, w: 14 };
const BAR = { x: 952, w: 96 };
const MAP = { x: 1080, w: 340 };
const NEAR = { y: 462, h: 74 };
const ALL = { x: 372, w: 1048, y: 616, h: 58, open: 684, openH: 34, axis: 722 };

const RUNS: Array<{ value: RunId; label: string }> = [
  { value: 'dice', label: 'Roll the dice' },
  { value: 'sure', label: 'Always the most likely' },
];
export const MOMENTS = ['The start', 'The loudest', 'The most open', 'The end'];

const TOUR: Array<TourStep & { part: Part | null; run?: RunId; q?: number }> = [
  { part: null, title: 'A voice, one number at a time', text: 'A sound wave is a long row of numbers, here 22,050 for every second. WaveRNN writes them one after the other. The middle of the board shows the work for a single number. Then the whole loop runs again.' },
  { part: 'block', title: 'First, read the picture', text: 'Tacotron2 made the spectrogram on the left. Eleven layers look at it once, two frames to each side, and prepare 128 helper numbers for every frame.' },
  { part: 'stretch', title: 'From slow to fast', text: 'The picture has 80 frames per second, but the wave needs 22,050 numbers. So every frame is stretched to 275 steps, with soft changes in between.' },
  { part: 'input', title: 'Three things go in', text: 'The last sample, one column of the stretched picture, and a quarter of the helpers. The first layer mixes them into 512 numbers. Ten are drawn.' },
  { part: 'g1', title: 'Two memories', left: true, text: 'Two GRU layers carry what matters from one step to the next. A wave swings up and down, and only a memory can know where in the swing it is.' },
  { part: 'score', title: 'A score for 256 levels', left: true, text: 'The network does not answer with one number. It gives a score to each of 256 loudness levels, from far below zero to far above.' },
  { part: 'pick', title: 'Then it rolls the dice', left: true, text: 'Softmax turns the scores into chances. The next sample is drawn by chance, so a level with 20% wins one time in five. The line across the bars shows the level that won.' },
  { part: 'pick', q: 2, title: 'Sure or unsure', left: true, text: 'In hissing sounds nobody can know the next sample. The chances are spread over many levels, and the dice make the noise. In silence nearly all of the chance sits on a few levels.' },
  { part: 'level', title: 'Fine steps for quiet sounds', left: true, text: 'The levels are not evenly spaced. Near silence they are very close together, and for loud sounds they are far apart. Ears work in a similar way.' },
  { part: 'input', title: 'And back to the start', text: 'The level that won is the first input of the next step. Choose Run the loop at the bottom left to watch it go round.' },
  { part: 'wave', run: 'sure', q: 3, title: 'What if we take away the dice?', left: true, text: 'Here the most likely level always wins. The spectrogram of the sound stays almost the same, but in quiet places the wave gets stuck on one level. Compare both sounds with the switch above.' },
];

export default function Page() {
  const { pack, gate } = usePack<ModelMeta>('wavernn/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<ModelMeta> }) {
  const m = model.meta;
  const [id, setId] = useState(m.sentences[0].id);
  const [runId, setRunId] = useState<RunId>('dice');
  const [part, setPart] = useState<Part | null>(null);
  const [q, setQ] = useState(1);
  const [step, setStep] = useState(40);
  const key = `${id}-${runId}`;
  const base = usePack(`wavernn/${id}`);
  const run = usePack(`wavernn/${key}`);
  const { sounds, failed, retry } = useSounds([`wavernn/${key}.wav`]);
  const ready = useMemo(() => (base.pack && run.pack ? { base: base.pack, run: run.pack, id, runId } : null), [base.pack, run.pack]); // eslint-disable-line react-hooks/exhaustive-deps
  // Keep the last picture until the next one is there, so the board does not jump.
  const last = useRef<typeof ready>(null);
  if (ready) last.current = ready;
  const shown = last.current;
  const clip: Clip | null = useMemo(() => (sounds ? { id: key, sound: sounds[0] } : null), [sounds]); // eslint-disable-line react-hooks/exhaustive-deps
  useStopOn(key);

  const controls = (
    <>
      <label className="wv-field">
        Sentence
        <select value={id} onChange={(ev) => setId(ev.target.value)}>
          {m.sentences.map((s) => (
            <option key={s.id} value={s.id}>
              {s.text}
            </option>
          ))}
        </select>
      </label>
      <PlayButton plain clip={clip} name="the sentence">
        Play
      </PlayButton>
      <Volume />
      <Choice label="Next sample" value={runId} onChange={setRunId} options={RUNS} />
      {failed && (
        <button type="button" className="xp-btn" onClick={retry}>
          The sound did not load. Try again
        </button>
      )}
    </>
  );
  return (
    <NetPage
      title="WaveRNN Explainer"
      tagline="Watch a network write a voice, one sample at a time"
      kind="recorded"
      controls={controls}
      tour={TOUR}
      onTour={(s) => {
        const now = s === null ? null : TOUR[s];
        setPart(now?.part ?? null);
        setRunId(now?.run ?? 'dice');
        setQ(now?.q ?? 1);
        stop();
      }}
      article={<Article meta={m} />}
    >
      {shown ? <Board model={model} base={shown.base} pack={shown.run} id={shown.id} runId={shown.runId} clip={clip} part={part} setPart={setPart} q={q} setQ={setQ} step={step} setStep={setStep} /> : (base.gate ?? run.gate)}
    </NetPage>
  );
}

/** What stays bright with each card open. */
type Zone = 'spec' | 'block' | 'help' | 'last' | 'mel' | 'a1' | 'fc' | 'h1' | 'r1' | 'a2' | 'h2' | 'r2' | 'a3' | 'f1' | 'a4' | 'f2' | 'score' | 'bars' | 'map' | 'near' | 'all';
const LIT: Record<Part, Zone[]> = {
  block: ['spec', 'block', 'help'],
  stretch: ['spec', 'mel'],
  input: ['last', 'mel', 'a1', 'fc', 'help'],
  g1: ['fc', 'h1', 'r1'],
  g2: ['r1', 'a2', 'h2', 'r2'],
  f1: ['r2', 'a3', 'f1'],
  f2: ['f1', 'a4', 'f2'],
  score: ['f2', 'score', 'bars'],
  pick: ['score', 'bars', 'map'],
  level: ['map', 'near'],
  wave: ['all', 'near'],
};

function Board({ model, base, pack, id, runId, clip, part, setPart, q, setQ, step, setStep }: { model: Pack<ModelMeta>; base: Pack<unknown>; pack: Pack<unknown>; id: string; runId: RunId; clip: Clip | null; part: Part | null; setPart: (p: Part | null) => void; q: number; setQ: (q: number) => void; step: number; setStep: (s: number | ((s: number) => number)) => void }) {
  const m = model.meta;
  const sentence = m.sentences.find((s) => s.id === id)!;
  const info = m.runs.find((r) => r.id === id && r.run === runId)!;
  const other = m.runs.find((r) => r.id === id && r.run !== runId)!;
  const T = sentence.frames;
  const frame = sentence.moments[q];
  const x: Moment = useMemo(() => buildMoment(model, pack, q), [model, pack, q]);
  const t = Math.min(step, x.S - 1);
  const level = x.levels[t];
  const [spot, setSpot] = useState<Spot>({ unit: 5, level: null, row: 0, band: 20, layer: 1 });
  const hover = useRef<Cell>({ row: 0, col: 0 });
  const pick = (s: Partial<Spot>) => setSpot((o) => ({ ...o, ...s }));
  const lit = (z: Zone) => !part || LIT[part].includes(z);
  const wire = (...z: Zone[]) => (part ? (z.every(lit) ? 'on' : 'off') : 'idle');
  const open = (p: Part, s: Partial<Spot> = {}) => {
    pick(s);
    setPart(p);
  };

  // Runs the loop slowly, step by step.
  const [going, setGoing] = useState(false);
  useEffect(() => {
    if (!going) return;
    const i = setInterval(() => setStep((s) => (s + 1) % m.steps), reducedMotion() ? 700 : 220);
    return () => clearInterval(i);
  }, [going, m, setStep]);
  const playing = usePlaying();
  const heardFrame = useHeardFrame(!!playing, m);
  const now = heardFrame ?? frame;

  const mel = base.get('mel').data;
  const streams = base.get('streams').data;
  const helpers = base.get('helpers').data;
  const unsure = base.get(`unsure.${runId}`).data;
  const look = useMemo(
    () => ({
      spec: { data: mel, rows: BANDS, cols: T } as Picture,
      blocks: Array.from({ length: 11 }, (_, i): Picture => ({ data: streams.slice(i * 10 * T, (i + 1) * 10 * T), rows: 10, cols: T })),
      blockTop: Array.from({ length: 11 }, (_, i) => usual(streams.subarray(i * 10 * T, (i + 1) * 10 * T))),
      help: Array.from({ length: 4 }, (_, i): Picture => ({ data: helpers.slice(i * 5 * T, (i + 1) * 5 * T), rows: 5, cols: T })),
      helpTop: usual(helpers),
    }),
    [mel, streams, helpers, T],
  );
  const tops = useMemo(() => Object.fromEntries(Object.entries(x.shown).map(([k, v]) => [k, maxAbs(v) || 1])) as Record<keyof Moment['shown'], number>, [x]);
  const map = useMemo(() => {
    const data = new Float32Array(LEVELS * x.S);
    for (let s = 0; s < x.S; s++) for (let l = 0; l < LEVELS; l++) data[l * x.S + s] = x.chances[s * LEVELS + l];
    return { data, rows: LEVELS, cols: x.S } as Picture;
  }, [x]);
  const scores = useMemo(() => Float32Array.from({ length: LEVELS }, (_, i) => x.logits[t * LEVELS + LEVELS - 1 - i]), [x, t]);
  const scoreTop = useMemo(() => maxAbs(x.logits) * 0.8, [x]);
  const row = x.chances.subarray(t * LEVELS, t * LEVELS + LEVELS);
  const best = Math.max(...row);
  const column = useMemo(() => Float32Array.from({ length: BANDS }, (_, b) => x.up[t * BANDS + BANDS - 1 - b]), [x, t]);

  const rate = m.rate;
  const seconds = (T * m.hop) / rate;
  const from = (frame * m.hop) / rate;
  const to = from + x.S / rate;
  const inPic = { w: LEFT.w, to: seconds };
  const frameMark = [{ from: (now * m.hop) / rate, to: ((now + 1) * m.hop) / rate }];
  const levelY = (l: number) => FAN.y + FAN.h - ((l + 0.5) / LEVELS) * FAN.h;
  const stepX = (s: number) => MAP.x + ((s + 0.5) / x.S) * MAP.w;
  const allX = (sec: number) => ALL.x + (sec / seconds) * ALL.w;

  // On a narrow screen the board scrolls: when the tour goes home, go back to the start.
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!part) root.current?.querySelector('.nx-stage')?.scrollTo({ left: 0, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [part]);

  const unitsAt = (k: keyof Moment['shown']) => x.shown[k].subarray(t * UNITS, t * UNITS + UNITS);
  const layer = (k: keyof Moment['shown'], name: string, p: Part) => (
    <Neuron
      x={X[k]}
      y={COL.y}
      size={COL.w}
      height={COL.h}
      data={unitsAt(k)}
      rows={UNITS}
      cols={1}
      limit={tops[k]}
      label={`${name}: ten of its numbers. Open the maths`}
      dim={!lit(k)}
      active={part === p && k === LAYER[p]}
      window={part === p && k === LAYER[p] ? { row: spot.unit, col: 0 } : undefined}
      onCell={(c) => (hover.current = c)}
      onOpen={() => open(p, { unit: hover.current.row })}
    />
  );
  const mini = (i: number, z: Zone, cx: number) => (
    <Neuron x={cx - MINI.w / 2} y={MINI.y} size={MINI.w} height={MINI.h} data={x.a.subarray(i * 5, i * 5 + 5)} rows={5} cols={1} limit={look.helpTop} label={`Helpers, part ${i + 1}, for this frame: 5 of 32 numbers`} dim={!lit(z)} />
  );
  const feeds: Array<[Zone, number]> = [
    ['a1', X.mel + 9],
    ['a2', X.h2 + 12],
    ['a3', X.f1 + 12],
    ['a4', X.f2 + 12],
  ];
  const over = 104;
  return (
    <div className="wv" ref={root}>
      <Stage width={W} height={H} label="WaveRNN, from a spectrogram to a sound wave" onBack={() => setPart(null)}>
        <Wires width={W} height={H}>
          <Wire d={`M${LEFT.x + LEFT.w - 8} ${SPEC.y + SPEC.h}V${BLOCK.y}`} state={wire('spec', 'block')} width={2.5} />
          <Wire d={`M${LEFT.x + LEFT.w - 8} ${BLOCK.y + 11 * BLOCK.pitch}V${HELP.y}`} state={wire('block', 'help')} width={2.5} />
          <Wire d={curve(LEFT.x + LEFT.w, SPEC.y + SPEC.h / 2, X.mel, MID - 40)} state={wire('spec', 'mel')} width={2.5} />
          {/* Each part of the helpers has its own way in */}
          {feeds.map(([z, fx], i) => {
            const y = HELP.y + i * HELP.pitch + HELP.h / 2;
            const bottom = MINI.y + MINI.h;
            return <Wire key={z} d={y - bottom < 24 ? curve(LEFT.x + LEFT.w, y, fx, bottom) : `M${LEFT.x + LEFT.w} ${y}H${fx - 10}q10 0 10 -10V${bottom}`} state={wire('help', z)} width={2} />;
          })}
          {feeds.map(([z, fx], i) => (
            <Wire key={z} d={i ? `M${fx} ${MINI.y}V${COL.y + COL.h}` : curve(fx + 9, MINI.y + MINI.h / 2, X.fc, MID + 40)} state={wire(z, (['fc', 'h2', 'f1', 'f2'] as const)[i])} width={2} />
          ))}
          <Wire d={curve(X.last + 24, MID - 12 - 80, X.fc, MID - 40)} state={wire('last', 'fc')} width={2.5} />
          <Wire d={`M${X.mel + 18} ${MID}H${X.fc}`} state={wire('mel', 'fc')} width={2.5} />
          {(
            [
              ['fc', 'h1'],
              ['h1', 'r1'],
              ['r1', 'h2'],
              ['h2', 'r2'],
              ['r2', 'f1'],
              ['f1', 'f2'],
            ] as Array<['fc', 'h1']>
          ).map(([a, b]) => (
            <Wire key={a} d={`M${X[a] + COL.w} ${MID}H${X[b]}`} state={wire(a, b)} width={2.5} />
          ))}
          {/* The shortcuts go over the memories */}
          {(
            [
              ['fc', 'r1', 'h1'],
              ['r1', 'r2', 'h2'],
            ] as Array<['fc', 'r1', 'h1']>
          ).map(([a, b, c]) => (
            <Wire key={c} d={`M${X[a] + 14} ${COL.y}V${over + 10}q0 -10 10 -10H${X[b] + (b === 'r1' ? 0 : 2)}q10 0 10 10V${COL.y}`} state={wire(a, c, b)} width={2} />
          ))}
          {[0.02, 0.25, 0.5, 0.75, 0.98].map((s) => (
            <Wire key={s} d={curve(X.f2 + COL.w, MID + (s - 0.5) * 120, SCORE.x, FAN.y + s * FAN.h)} state={wire('f2', 'score')} />
          ))}
          <path className="wv-loop" data-state={part ? (part === 'input' || part === 'pick' ? 'on' : 'off') : 'idle'} d={`M${BAR.x + BAR.w / 2} ${FAN.y - 6}V24q0 -10 -10 -10H${X.last + 22}q-10 0 -10 10V${COL.y - 30 - 8}`} />
          {/* From the whole wave to the short piece above it */}
          <path className="wv-zoom" data-off={!lit('near') || undefined} d={`M${allX(from)} ${ALL.y}L${MAP.x} ${NEAR.y + NEAR.h}H${MAP.x + MAP.w}L${allX(to)} ${ALL.y}Z`} />
        </Wires>

        {/* Once per sentence */}
        <Heading x={LEFT.x} y={SPEC.y - 20} w={LEFT.w} dim={!lit('spec')} name="Picture from Tacotron2" say={`80 bands, ${T} frames`} />
        <TimeButton x={LEFT.x} y={SPEC.y} w={LEFT.w} h={SPEC.h} label="The spectrogram from Tacotron2. Open how it is stretched" dim={!lit('spec')} active={part === 'stretch'} onClick={(_, sy) => open('stretch', sy === null ? {} : { band: Math.round((1 - sy) * (BANDS - 1)) })}>
          <Spectrogram picture={look.spec} h={SPEC.h} label="Spectrogram" marks={frameMark} clip={clip ?? undefined} {...inPic} />
        </TimeButton>
        <Heading x={LEFT.x} y={BLOCK.y - 20} w={LEFT.w} dim={!lit('block')} name="Helper network" say="11 layers, 10 of 128 rows each" />
        {look.blocks.map((p, i) => (
          <TimeButton key={i} x={LEFT.x} y={BLOCK.y + i * BLOCK.pitch} w={LEFT.w} h={BLOCK.h} label={`Helper network, layer ${i + 1}. Open the maths`} dim={!lit('block')} active={part === 'block' && spot.layer === i} onClick={(_, sy) => open('block', { layer: i, row: sy === null ? 0 : Math.min(9, Math.floor((1 - sy) * 10)) })}>
            <Spectrogram picture={p} h={BLOCK.h} limit={look.blockTop[i]} label={`Layer ${i + 1}`} {...inPic} />
          </TimeButton>
        ))}
        <Heading x={LEFT.x} y={HELP.y - 20} w={LEFT.w} dim={!lit('help')} name="Four parts of the helpers" say="5 of 32 rows each" />
        {look.help.map((p, i) => (
          <At key={i} x={LEFT.x} y={HELP.y + i * HELP.pitch} dim={!lit('help')}>
            <Spectrogram picture={p} h={HELP.h} limit={look.helpTop} label={`Helpers, part ${i + 1}, over time`} marks={frameMark} {...inPic} />
          </At>
        ))}

        {/* Once per sample */}
        <Label x={X.last + 12} y={COL.y - 34} w={50} name="last sample" dim={!lit('last')} />
        <Neuron x={X.last} y={COL.y} size={24} data={[x.before[t]]} rows={1} cols={1} limit={0.6} label={`The last sample: ${x.before[t].toFixed(2)}. Open the maths`} dim={!lit('last')} active={part === 'input'} onOpen={() => open('input')} />
        <Label x={X.mel + 9} y={COL.y - 34} w={56} name="picture" size="80" dim={!lit('mel')} />
        <Neuron x={X.mel} y={COL.y} size={18} height={COL.h} data={column} rows={BANDS} cols={1} limit={1} label="One stretched column of the picture: 80 bands. Open the maths" dim={!lit('mel')} active={part === 'stretch'} window={part === 'stretch' ? { row: BANDS - 1 - spot.band, col: 0 } : undefined} onCell={(c) => (hover.current = c)} onOpen={() => open('stretch', { band: BANDS - 1 - hover.current.row })} />
        <Label x={X.fc + 12} y={62} w={60} name="mix" size="10 of 512" dim={!lit('fc')} />
        {layer('fc', 'The first mix', 'input')}
        <Label x={X.h1 + 12} y={62} w={64} name="GRU 1" size="10 of 512" dim={!lit('h1')} />
        {layer('h1', 'The first memory', 'g1')}
        <Label x={X.r1 + 12} y={62} w={56} name="+ shortcut" dim={!lit('r1')} />
        {layer('r1', 'Memory plus shortcut', 'g1')}
        <Label x={X.h2 + 12} y={62} w={64} name="GRU 2" size="10 of 512" dim={!lit('h2')} />
        {layer('h2', 'The second memory', 'g2')}
        <Label x={X.r2 + 12} y={62} w={56} name="+ shortcut" dim={!lit('r2')} />
        {layer('r2', 'Second memory plus shortcut', 'g2')}
        <Label x={X.f1 + 12} y={62} w={60} name="layer 1" size="10 of 512" dim={!lit('f1')} />
        {layer('f1', 'The first of two last layers', 'f1')}
        <Label x={X.f2 + 12} y={62} w={60} name="layer 2" size="10 of 512" dim={!lit('f2')} />
        {layer('f2', 'The second of two last layers', 'f2')}
        {mini(0, 'a1', X.mel + 9)}
        {mini(1, 'a2', X.h2 + 12)}
        {mini(2, 'a3', X.f1 + 12)}
        {mini(3, 'a4', X.f2 + 12)}
        <At x={X.fc - 6} y={MINI.y + 12} w={160} className="wv-side" dim={!!part && part !== 'input'}>
          helpers for this frame
        </At>

        {/* 256 levels */}
        <At x={SCORE.x - 10} y={FAN.y + FAN.h + 6} w={150} className="wv-side" dim={!lit('bars')}>
          scores, then chances
        </At>
        <Neuron x={SCORE.x} y={FAN.y} size={SCORE.w} height={FAN.h} data={scores} rows={LEVELS} cols={1} limit={scoreTop} label="Scores of all 256 levels, the highest on top. Open the maths" dim={!lit('score')} active={part === 'score'} window={part === 'score' ? { row: LEVELS - 3 - (spot.level ?? level), col: 0, h: 5 } : undefined} onCell={(c) => (hover.current = c)} onOpen={() => open('score', { level: null })} />
        <At x={BAR.x} y={FAN.y} dim={!lit('bars')}>
          <button type="button" data-nav="" tabIndex={-1} className="wv-bars" data-active={part === 'pick' || undefined} style={{ width: BAR.w, height: FAN.h }} aria-label={`The chance of each level. Level ${level} won with ${pct(row[level])}. Open the maths`} title="The chance of each level" onClick={() => open('pick', { level: null })}>
            <svg width={BAR.w} height={FAN.h} aria-hidden="true">
              <path className="wv-share" d={Array.from(row, (p, l) => (p < 0.002 ? '' : `M0 ${levelY(l) - FAN.y - 0.75}h${Math.max(0.5, (p / best) * (BAR.w - 10)).toFixed(1)}v1.5H0Z`)).join('')} />
              <path className="wv-won" d={`M0 ${levelY(level) - FAN.y}h${BAR.w}`} />
            </svg>
          </button>
        </At>
        <Heading x={MAP.x} y={MAP_HEAD} w={MAP.w} dim={!lit('map')} name={`${x.S} samples in a row`} say={`${((x.S / rate) * 1000).toFixed(1)} thousandths of a second`} />
        <TimeButton x={MAP.x} y={FAN.y} w={MAP.w} h={FAN.h} label="Chances of all 256 levels over time, with the level that won. Open this step" dim={!lit('map')} active={part === 'pick'} onClick={(sx) => (sx !== null && (setGoing(false), setStep(Math.min(x.S - 1, Math.floor(sx * x.S)))), open('pick', { level: null }))}>
          <Spectrogram picture={map} w={MAP.w} h={FAN.h} scale="share" limit={0.3} to={1} label="Chances over time" />
          <svg className="wv-dots" width={MAP.w} height={FAN.h} aria-hidden="true">
            <path className="wv-here" d={`M${stepX(t) - MAP.x} 0V${FAN.h}`} />
            {Array.from(x.levels, (l, s) => (
              <circle key={s} cx={stepX(s) - MAP.x} cy={levelY(l) - FAN.y} r={s === t ? 4 : 1.6} data-now={s === t || undefined} data-later={s > t || undefined} />
            ))}
          </svg>
        </TimeButton>
        <Heading x={MAP.x} y={NEAR.y - 19} w={MAP.w} dim={!lit('near')} name="The wave they make" />
        <TimeButton x={MAP.x} y={NEAR.y} w={MAP.w} h={NEAR.h} label="The same samples as a sound wave. Open how a level becomes loudness" dim={!lit('near')} active={part === 'level'} onClick={(sx) => (sx !== null && (setGoing(false), setStep(Math.min(x.S - 1, Math.floor(sx * x.S)))), open('level'))}>
          {clip && clip.id === `${id}-${runId}` && <Wave data={clip.sound.channels[0]} rate={rate} from={from} to={to} w={MAP.w} h={NEAR.h} label="These samples as a wave" marks={[{ from: from + t / rate, to: from + (t + 1) / rate }]} />}
        </TimeButton>

        {/* The whole sentence */}
        <Heading x={ALL.x} y={ALL.y - 24} w={330} dim={!lit('all')} name="The whole sentence" say={`${(T * m.hop).toLocaleString('en')} samples`} />
        <At x={ALL.x + 290} y={ALL.y - 32} dim={!lit('all')} className="wv-moments">
          <div role="group" aria-label="Which moment to look at">
            {MOMENTS.map((n, i) => (
              <button key={n} type="button" data-nav="" tabIndex={-1} aria-pressed={q === i} onClick={() => setQ(i)}>
                {n}
              </button>
            ))}
          </div>
        </At>
        <At x={ALL.x - 40} y={ALL.y + 16} dim={!lit('all')}>
          <PlayButton clip={clip} name="the sentence" small />
        </At>
        <TimeButton x={ALL.x} y={ALL.y} w={ALL.w} h={ALL.h} label="The whole sound wave. Open what the dice do" dim={!lit('all')} active={part === 'wave'} onClick={() => open('wave')}>
          {clip && <Wave data={clip.sound.channels[0]} rate={rate} w={ALL.w} h={ALL.h} label="The whole sound wave" clip={clip} />}
          {sentence.moments.map((f, i) => (
            <span key={i} className="wv-flag" data-on={i === q || undefined} style={{ left: `${(f / T) * 100}%` }} />
          ))}
        </TimeButton>
        <At x={ALL.x} y={ALL.open} dim={!lit('all')} className="wv-open">
          <Chart series={[{ data: unsure, color: 'var(--share)' }]} w={ALL.w} h={ALL.openH} low={0} high={8} at={now} label="How open the choice is in each frame, from 0 to 8 bits" />
        </At>
        <At x={ALL.x - 64} y={ALL.open + 2} w={58} dim={!lit('all')} className="wv-side wv-side--right">
          how open
        </At>
        <At x={ALL.x} y={ALL.axis} dim={!lit('all')}>
          <TimeAxis to={seconds} w={ALL.w} />
        </At>

        {/* Bottom left */}
        <At x={LEFT.x} y={552} w={LEFT.w - 12} className="wv-say">
          <p>
            Step <b>{t + 1}</b> of {x.S}: level <b>{level}</b> won with a chance of <b>{pct(row[level])}</b>.
          </p>
          <div className="wv-loop-row">
            <button type="button" className="wv-run" data-nav="" tabIndex={-1} aria-pressed={going} onClick={() => setGoing(!going)}>
              {going ? 'Pause' : 'Run the loop'}
            </button>
            <input type="range" min={0} max={x.S - 1} value={t} aria-label="Step" aria-valuetext={`Step ${t + 1} of ${x.S}`} onChange={(ev) => (setGoing(false), setStep(Number(ev.target.value)))} />
          </div>
          <p className="wv-verdict">
            {runId === 'dice'
              ? `On average the winner had a chance of ${pct(info.chance)}. The wave never stayed on one level for more than ${info.longest} steps.`
              : `Without dice the wave once stayed on one level for ${info.longest.toLocaleString('en')} steps (${(info.longest / rate).toFixed(2)} s). With dice: ${other.longest}.`}
          </p>
          <div className="wv-keys">
            <span>
              Numbers <Key />
            </span>
            <span>
              Chances <Key scale="share" high="30%" />
            </span>
          </div>
        </At>

        {part && <PartCard part={part} model={model} base={base} x={x} t={t} setStep={(s) => (setGoing(false), setStep(s))} q={q} frame={frame} frames={T} spot={spot} pick={pick} clip={clip} info={info} other={other} onClose={() => setPart(null)} at={CARD[part]} />}
      </Stage>
    </div>
  );
}
const MAP_HEAD = FAN.y - 20;
/** The column that shows a card's answer. */
const LAYER: Partial<Record<Part, keyof Moment['shown']>> = { input: 'fc', g1: 'h1', g2: 'h2', f1: 'f1', f2: 'f2' };

/** The size that nearly all values stay under. The edges of the picture hold a few far larger ones. */
const usual = (a: Float32Array) => Float32Array.from(a, Math.abs).sort()[Math.floor(a.length * 0.96)] || 1;

/** The frame that is heard now, or null in silence. */
function useHeardFrame(playing: boolean, m: ModelMeta) {
  const [frame, setFrame] = useState<number | null>(null);
  useEffect(() => {
    if (!playing) return setFrame(null);
    const i = setInterval(() => {
      const p = position();
      if (p !== null) setFrame(Math.floor((p * m.rate) / m.hop));
    }, reducedMotion() ? 250 : 60);
    return () => clearInterval(i);
  }, [playing, m]);
  return frame;
}

/** A picture that opens a card. `onClick` gets the place of the pointer as shares, or null from the keyboard. */
function TimeButton({ x, y, w, h, label, dim, active, onClick, children }: { x: number; y: number; w: number; h: number; label: string; dim: boolean; active: boolean; onClick: (sx: number | null, sy: number | null) => void; children: ReactNode }) {
  const click = (ev: MouseEvent<HTMLButtonElement>) => {
    const b = ev.currentTarget.getBoundingClientRect();
    if (ev.detail) onClick((ev.clientX - b.left) / b.width, (ev.clientY - b.top) / b.height);
    else onClick(null, null);
  };
  return (
    <At x={x} y={y} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="wv-time" data-active={active || undefined} style={{ width: w, height: h }} aria-label={label} title={label} onClick={click}>
        {children}
      </button>
    </At>
  );
}

function Heading({ x, y, w, name, say, dim }: { x: number; y: number; w: number; name: string; say?: string; dim: boolean }) {
  return (
    <At x={x} y={y} w={w} dim={dim} className="wv-heading">
      <b>{name}</b>
      {say && <span>{say}</span>}
    </At>
  );
}
