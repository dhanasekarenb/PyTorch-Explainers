import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Pixels, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, num, reducedMotion, usePack } from '../../ui';
import { PlayButton, TimeAxis, Volume, Wave, position, stop, usePlaying, useSounds, useStopOn, type Clip } from '../tacotron2/sound';
import { Article } from './Article';
import { CARD, PartCard, type Part, type Spot } from './Cards';
import { DRAWN, IN_BRANCH, STEPS, STRIDE, buildRun, runId, type ModelMeta, type Noise, type Run } from './data';
import './squim.css';

/* Board, in design pixels */
const W = 1440;
const H = 772;
const IN = { x: 18, w: 160, h: 74, ys: [66, 208, 350] };
const TOP = 66;
const PITCH = 50;
const ENC = { x: 224, w: 104, h: 28 };
const STEP = { x: 366, pitch: 84, w: 64, h: 42 };
const MERGED = { x: 720, w: 88, h: 28 };
const CENTER = TOP + (9 * PITCH + STEP.h) / 2;
const BR = { x: 862, w: 104, h: 24, pitch: 31, y: 66, step: 176 };
const GRID = 78;
const POOL_X = 1004;
const HID_X = 1112;
const OUT = { x: 1220, w: 204, h: 124 };
const CH = { x: 400, y: 610, w: 250, h: 104, pitch: 288 };

export const NOISE: Array<{ value: Noise; label: string }> = [
  { value: 'hiss', label: 'Hiss' },
  { value: 'rumble', label: 'Low rumble' },
  { value: 'voice', label: 'Another voice' },
];
export const SCORES = [
  { name: 'STOI', long: 'Can the words be understood?', low: 0, high: 1, digits: 2, unit: '' },
  { name: 'PESQ', long: 'How good does it sound?', low: 1, high: 4.64, digits: 2, unit: '' },
  { name: 'SI-SDR', long: 'How much stronger is the voice?', low: -15, high: 30, digits: 1, unit: ' dB' },
];
export const levelName = (l: number | null) => (l === null ? 'nothing added' : `${num(l, 0)} dB`);

const TOUR: Array<TourStep & { part: Part | null; noise?: Noise; level?: number | null; score?: number; step?: number }> = [
  { part: null, title: 'How good is this recording?', text: 'Scores for sound quality normally need the clean original, to compare with. This model hears only the noisy sound and guesses three such scores.' },
  { part: 'mix', title: 'We know the truth', text: 'We took a clean recording and added noise ourselves. So we know exactly how much noise there is. The model is never told.' },
  { part: 'filter', title: 'Listening in tiny steps', text: '256 learned filters slide over the sound. Each covers 64 samples, 4 thousandths of a second, and moves on by 32.' },
  { part: 'pieces', title: 'Cut into pieces', text: 'The sound is now 1,699 moments long. That is a lot for an LSTM, so the model cuts it into 50 pieces of 71 moments. Neighbours overlap by about half.' },
  { part: 'step', step: 0, title: 'First along each piece', text: 'In these pictures, each column is one piece. The first step reads every column from top to bottom and back. It finds out what happens within a seventh of a second.' },
  { part: 'step', step: 1, title: 'Then across the pieces', text: 'The second step reads every row from left to right and back. So news can travel through the whole sound in few steps. Then both happen once more.' },
  { part: 'pool', left: true, title: 'Three branches, one for each score', text: 'Each branch looks at all moments and boils them down to one list of 256 numbers. Moments with large values count for more.' },
  { part: 'score', left: true, score: 2, title: 'From numbers to a score', text: 'The last layer turns each list into one number. For 10 dB of hiss, the model says 10.2 dB. That is almost exactly right.' },
  { part: 'truth', left: true, score: 2, title: 'How good are the guesses?', text: 'We can calculate the real SI-SDR, because we have the clean recording. From 20 dB down to −10, the guesses follow it closely. For cleaner sound, they stop near 24.' },
  { part: 'truth', left: true, score: 2, noise: 'voice', level: -10, title: 'Fooled by a second voice', text: 'Here the noise is another person, louder than the first one. The real score is −9.7 dB, but the model says 6.2. It cannot know which voice we wanted, and seems to go by the louder one.' },
];

export default function Page() {
  const { pack, gate } = usePack<ModelMeta>('squim-objective/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<ModelMeta> }) {
  const m = model.meta;
  const [noise, setNoise] = useState<Noise>('hiss');
  const [level, setLevel] = useState<number | null>(10);
  const [part, setPart] = useState<Part | null>(null);
  const [frame, setFrame] = useState(607);
  const [spot, setSpot] = useState<Spot>({ filter: m.pick.enc.indexOf(m.mainEnc), step: 0, score: 2, channel: 0 });
  const id = runId(noise, level);
  const info = m.runs.find((r) => r.id === id)!;
  const { pack, gate } = usePack(`squim-objective/${id}`);
  const { sounds, failed, retry } = useSounds(['clean', `noise-${noise}`, id].map((f) => `squim-objective/${f}.wav`));
  const ready = useMemo(() => {
    if (!pack || !sounds) return null;
    // Every mix is as loud as the model makes it. Voice and noise are as loud as they are in the mix.
    return { run: buildRun(model, pack, info, sounds[2].channels[0]), noise, clips: sounds.map((sound, i): Clip => ({ id: ['clean', `noise-${noise}`, id][i], timeline: 'voice', sound, gain: [...info.gains, 1][i] })), waves: sounds.map((s) => s.channels[0]) };
  }, [pack, sounds]); // eslint-disable-line react-hooks/exhaustive-deps
  const last = useRef<typeof ready>(null);
  if (ready) last.current = ready;
  const shown = last.current;
  useStopOn(id);

  // While a sound plays, the board shows the moment that is heard.
  const playing = usePlaying();
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => {
      const p = position();
      if (p !== null) setFrame(Math.floor((p * m.rate) / STRIDE));
    }, reducedMotion() ? 250 : 60);
    return () => clearInterval(t);
  }, [playing, m]);

  const pick = (s: Partial<Spot>) => setSpot((o) => ({ ...o, ...s }));
  const controls = (
    <>
      <PlayButton plain clip={shown?.clips[2] ?? null} name="what the model hears">
        Play
      </PlayButton>
      <Volume />
      <Choice label="Noise" value={noise} onChange={setNoise} options={NOISE} />
      <Choice label="Voice over noise" value={String(level)} onChange={(v) => setLevel(v === 'null' ? null : Number(v))} options={m.levels.map((l) => ({ value: String(l), label: l === null ? 'No noise' : num(l, 0) }))} />
      {failed && (
        <button type="button" className="xp-btn" onClick={retry}>
          The sound did not load. Try again
        </button>
      )}
    </>
  );
  return (
    <NetPage
      title="SQUIM Objective Explainer"
      tagline="Watch a network score a recording it cannot compare"
      kind="recorded"
      controls={controls}
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setPart(step?.part ?? null);
        setNoise(step?.noise ?? 'hiss');
        setLevel(step?.level ?? 10);
        if (step?.score !== undefined) pick({ score: step.score });
        if (step?.step !== undefined) pick({ step: step.step });
        stop();
      }}
      article={<Article meta={m} />}
    >
      {shown ? <Board model={model} {...shown} part={part} setPart={setPart} spot={spot} pick={pick} t={Math.max(0, Math.min(m.frames - 1, frame))} setFrame={setFrame} /> : (gate ?? <p className="xp-message">Loading the sounds…</p>)}
    </NetPage>
  );
}

type Zone = 'mix' | 'heard' | 'enc' | 'steps' | 'merged' | 'branch' | 'score' | 'charts';
const LIT: Record<Part, Zone[]> = {
  mix: ['mix', 'heard'],
  filter: ['heard', 'enc'],
  pieces: ['enc', 'steps'],
  step: ['steps'],
  pool: ['merged', 'branch'],
  score: ['branch', 'score'],
  truth: ['mix', 'heard', 'score', 'charts'],
};

function Board({ model, run, noise, clips, waves, part, setPart, spot, pick, t, setFrame }: { model: Pack<ModelMeta>; run: Run; noise: Noise; clips: Clip[]; waves: Float32Array[]; part: Part | null; setPart: (p: Part | null) => void; spot: Spot; pick: (s: Partial<Spot>) => void; t: number; setFrame: (t: number) => void }) {
  const m = model.meta;
  const T = run.T;
  const lit = (z: Zone) => !part || LIT[part].includes(z);
  /** With one score's card open, the other two rows step back. */
  const row = (b: number, z: Zone) => lit(z) && (!(part === 'pool' || part === 'score') || spot.score === b);
  const wire = (...z: Zone[]) => (part ? (z.every(lit) ? 'on' : 'off') : 'idle');
  const wireRow = (b: number, ...z: Zone[]) => (part ? (z.every((v) => row(b, v)) ? 'on' : 'off') : 'idle');
  const open = (p: Part, s: Partial<Spot> = {}) => {
    pick(s);
    setPart(p);
  };
  const seconds = m.samples / m.rate;
  const now = (t * STRIDE + 32) / m.rate;
  const mark = [{ from: now - 0.012, to: now + 0.012 }];
  const toTime = (share: number | null) => {
    if (share === null) return;
    stop();
    setFrame(Math.max(0, Math.min(T - 1, Math.floor(share * T))));
  };
  const parts = useMemo(() => waves.map((w, i) => (i < 2 ? w.map((v) => v * run.info.gains[i]) : w)), [waves, run]);
  const peak = useMemo(() => Math.max(...parts.map((w) => w.reduce((a, v) => Math.max(a, Math.abs(v)), 0))), [parts]);
  const pictures = useMemo(() => {
    const strip = (name: string) => {
      const { data, shape } = run.map(name);
      const cols = shape[shape.length - 1];
      return Array.from({ length: shape[0] }, (_, c) => ({ data: data.subarray(c * cols, c * cols + cols), rows: 1, cols }));
    };
    const { data, shape } = run.map('steps');
    const [, , rows, cols] = shape;
    const size = rows * cols;
    const steps = Array.from({ length: STEPS }, (_, k) => Array.from({ length: DRAWN }, (_, c) => ({ data: data.subarray((k * DRAWN + c) * size, (k * DRAWN + c + 1) * size), rows, cols })));
    /** A long row made short: the strongest value of every cell. */
    const short = (a: Float32Array, cols = 100) =>
      Float32Array.from({ length: cols }, (_, i) => {
        let best = 0;
        for (let k = Math.floor((i * a.length) / cols); k < Math.floor(((i + 1) * a.length) / cols); k++) if (Math.abs(a[k]) > Math.abs(best)) best = a[k];
        return best;
      });
    const branches = [0, 1, 2].map((b) => ({
      strips: Array.from({ length: IN_BRANCH }, (_, c) => ({ data: short(run.get(`b${b}`).subarray(c * T, c * T + T)), rows: 1, cols: 100 })),
      pool: { data: run.get('pool').subarray(b * 256, b * 256 + 256), rows: 16, cols: 16 },
      hid: { data: run.get('hid').subarray(b * 256, b * 256 + 256), rows: 16, cols: 16 },
    }));
    return { enc: strip('enc'), merged: strip('merged'), steps, branches };
  }, [run, T]);
  const limits = useMemo(() => {
    const all = (list: Array<{ data: Float32Array }>) => strong(list.flatMap((p) => Array.from(p.data)));
    return { enc: all(pictures.enc), merged: all(pictures.merged), steps: pictures.steps.map(all), b: pictures.branches.map((b) => ({ strips: all(b.strips), pool: strong(b.pool.data), hid: strong(b.hid.data) })) };
  }, [pictures]);

  // On a narrow screen the board scrolls: when the tour goes home, go back to the start.
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!part) root.current?.querySelector('.nx-stage')?.scrollTo({ left: 0, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [part]);

  const names = ['Clean recording', NOISE.find((n) => n.value === noise)!.label, 'The model hears'];
  const says = ['the model never sees this', run.info.level === null ? 'not added now' : `voice over noise: ${levelName(run.info.level)}`, 'the two added'];
  return (
    <div className="sqo" ref={root}>
      <Stage width={W} height={H} label="SQUIM Objective, from a noisy sound to three scores" onBack={() => setPart(null)}>
        <Wires width={W} height={H}>
          <path className="sqo-into" data-state={wire('mix', 'heard')} d={`M${IN.x + 12} ${IN.ys[0] + IN.h / 2}H${IN.x - 9}V${IN.ys[2] + IN.h / 2}H${IN.x}`} />
          <Wire d={`M${IN.x + IN.w / 2} ${IN.ys[1] + IN.h}V${IN.ys[2] - 38}`} state={wire('mix', 'heard')} width={2} />
          {Array.from({ length: DRAWN }, (_, c) => (
            <Wire key={c} d={curve(IN.x + IN.w, IN.ys[2] + IN.h / 2, ENC.x, TOP + c * PITCH + 7 + ENC.h / 2)} state={wire('heard', 'enc')} />
          ))}
          <Wire d={`M${ENC.x + ENC.w} ${CENTER}H${STEP.x}`} state={wire('enc', 'steps')} width={3} />
          {[0, 1, 2].map((k) => (
            <Wire key={k} d={`M${STEP.x + k * STEP.pitch + STEP.w} ${CENTER}h${STEP.pitch - STEP.w}`} state={part === 'pieces' ? 'off' : wire('steps')} width={3} />
          ))}
          <Wire d={`M${STEP.x + 3 * STEP.pitch + STEP.w} ${CENTER}H${MERGED.x}`} state={wire('steps', 'merged')} width={3} />
          {[0, 1, 2].map((b) => {
            const y = BR.y + b * BR.step + 60;
            return (
              <g key={b}>
                <Wire d={curve(MERGED.x + MERGED.w, CENTER, BR.x, y)} state={wireRow(b, 'merged', 'branch')} width={3} />
                <Wire d={`M${BR.x + BR.w} ${y}H${POOL_X}`} state={wireRow(b, 'branch')} width={2} />
                <Wire d={`M${POOL_X + GRID} ${y}H${HID_X}`} state={wireRow(b, 'branch')} width={2} />
                <Wire d={`M${HID_X + GRID} ${y}H${OUT.x}`} state={wireRow(b, 'branch', 'score')} width={2} />
              </g>
            );
          })}
        </Wires>

        {/* Voice plus noise */}
        {IN.ys.map((y, i) => (
          <div key={i}>
            <At x={IN.x} y={y - 38} w={IN.w} dim={!lit(i === 2 ? 'heard' : 'mix')} className="sqo-in">
              <span>
                <b>{names[i]}</b>
                <small>{says[i]}</small>
              </span>
              <PlayButton clip={i === 1 && run.info.level === null ? null : clips[i]} name={names[i].toLowerCase()} small />
            </At>
            <PicButton x={IN.x} y={y} w={IN.w} h={IN.h} label={`${names[i]}. Open how voice and noise are added`} dim={!lit(i === 2 ? 'heard' : 'mix')} active={part === 'mix'} onClick={(s) => (toTime(s), open('mix'))}>
              <Wave data={parts[i]} rate={m.rate} w={IN.w} h={IN.h} top={peak} label={names[i]} marks={mark} clip={clips[i]} />
            </PicButton>
          </div>
        ))}

        {/* Filters */}
        <Label x={ENC.x + ENC.w / 2} y={18} w={150} name="256 filters" size="1,699 moments" dim={!lit('enc')} />
        {pictures.enc.map((p, c) => (
          <Neuron key={c} x={ENC.x} y={TOP + c * PITCH + 7} size={ENC.w} height={ENC.h} {...p} limit={limits.enc} label={`Filter ${m.pick.enc[c] + 1} of 256. Open the maths`} dim={!lit('enc')} active={(part === 'filter' && spot.filter === c) || undefined} onOpen={() => open('filter', { filter: c })} />
        ))}

        {/* Pieces */}
        {pictures.steps.map((list, k) => (
          <div key={k}>
            <Label x={STEP.x + k * STEP.pitch + STEP.w / 2} y={18} w={84} name={k % 2 ? 'Across' : 'Along'} size="71 × 50" dim={!lit('steps') || (part === 'step' && spot.step !== k)} />
            {list.map((p, c) => (
              <Neuron key={c} x={STEP.x + k * STEP.pitch} y={TOP + c * PITCH} size={STEP.w} height={STEP.h} {...p} limit={limits.steps[k]} label={`${k % 2 ? 'Across the pieces' : 'Along each piece'}, step ${k + 1}, channel ${m.pick.steps[c] + 1} of 256. Open the maths`} dim={!lit('steps') || (part === 'step' && spot.step !== k)} active={(part === 'step' && spot.step === k && m.pick.steps[c] === m.mainStep) || undefined} onOpen={() => open('step', { step: k })} />
            ))}
          </div>
        ))}
        <At x={STEP.x} y={TOP + 10 * PITCH - 2} w={330} dim={!lit('steps')} className="sqo-pieces">
          <button type="button" data-nav="" tabIndex={-1} className="sqo-chip" data-active={part === 'pieces' || undefined} onClick={() => open('pieces')}>
            50 pieces of 71 moments
          </button>
          <span>column: a piece, row: a place in it</span>
        </At>

        {/* Put together again */}
        <Label x={MERGED.x + MERGED.w / 2} y={18} w={130} name="256 channels" size="1,699 moments" dim={!lit('merged')} />
        {pictures.merged.map((p, c) => (
          <At key={c} x={MERGED.x} y={TOP + c * PITCH + 7} dim={!lit('merged')}>
            <div className="sqo-pix" style={{ width: MERGED.w, height: MERGED.h }}>
<Pixels {...p} limit={limits.merged} />
</div>
          </At>
        ))}

        {/* Three branches */}
        {SCORES.map((s, b) => {
          const y = BR.y + b * BR.step;
          const p = pictures.branches[b];
          const value = run.info.scores[b];
          return (
            <div key={s.name}>
              <Label x={BR.x + BR.w / 2} y={y - 36} w={130} name="Attention" size="256 × 1,699" dim={!row(b, 'branch')} />
              {p.strips.map((q, c) => (
                <Neuron key={c} x={BR.x} y={y + c * BR.pitch} size={BR.w} height={BR.h} {...q} limit={limits.b[b].strips} label={`${s.name} branch, channel ${m.pick[`b${b}`][c] + 1} of 256. Open the weighted average`} dim={!row(b, 'branch')} active={(part === 'pool' && spot.score === b && spot.channel === c) || undefined} onOpen={() => open('pool', { score: b, channel: c })} />
              ))}
              <Label x={POOL_X + GRID / 2} y={y - 18} w={110} name="average" size="256" dim={!row(b, 'branch')} />
              <At x={POOL_X} y={y + 21} dim={!row(b, 'branch')}>
                <div className="sqo-pix" style={{ width: GRID, height: GRID }}>
<Pixels {...p.pool} limit={limits.b[b].pool} />
</div>
              </At>
              <Label x={HID_X + GRID / 2} y={y - 18} w={110} name="mixed" size="256" dim={!row(b, 'branch')} />
              <At x={HID_X} y={y + 21} dim={!row(b, 'branch')}>
                <div className="sqo-pix" style={{ width: GRID, height: GRID }}>
<Pixels {...p.hid} limit={limits.b[b].hid} />
</div>
              </At>
              <At x={OUT.x} y={y - 2} dim={!row(b, 'score')}>
                <button type="button" data-nav="" tabIndex={-1} className="sqo-score" style={{ width: OUT.w, height: OUT.h }} data-active={(part === 'score' && spot.score === b) || undefined} aria-label={`${s.name}: the model guesses ${num(value, s.digits)}. Open the last sum`} onClick={() => open('score', { score: b })}>
                  <span>
                    <b>{s.name}</b>
                    <strong>
                      {num(value, s.digits)}
                      {s.unit}
                    </strong>
                  </span>
                  <small>{s.long}</small>
                  <Gauge score={b} value={value} truth={b === 2 ? run.info.true : null} />
                  <small>{b === 2 ? (run.info.true === null ? 'true: no noise, so no limit' : `true: ${num(run.info.true, 1)} dB`) : 'only a guess, we have no true score'}</small>
                </button>
              </At>
            </div>
          );
        })}

        {/* Guesses against the noise */}
        {SCORES.map((s, b) => (
          <At key={s.name} x={CH.x + b * CH.pitch} y={CH.y - 14} dim={!lit('charts')}>
            <button type="button" data-nav="" tabIndex={-1} className="sqo-chart" data-active={(part === 'truth' && spot.score === b) || undefined} aria-label={`${s.name} at every noise level. Open the comparison`} onClick={() => open('truth', { score: b })}>
              <span>
                <b>{s.name}</b> {b === 2 ? 'guess, and dashed the truth' : 'guess'}
              </span>
              <Levels meta={m} noise={noise} score={b} level={run.info.level} w={CH.w} h={CH.h} />
            </button>
          </At>
        ))}

        {/* Bottom left */}
        <At x={IN.x} y={606} w={330} className="sqo-say">
          <p>
            Moment <b>{(t + 1).toLocaleString('en')}</b> of {T.toLocaleString('en')}, at {now.toFixed(2)} s
          </p>
          <input type="range" min={0} max={T - 1} value={t} aria-label="Moment" aria-valuetext={`${now.toFixed(2)} seconds`} onChange={(ev) => (stop(), setFrame(Number(ev.target.value)))} />
          <TimeAxis to={seconds} w={330} ticks={4} />
          <div className="sqo-keys">
            <span>
              Numbers <Key />
            </span>
            <span>
              Voice: “I had that curiosity beside me at this moment”
            </span>
          </div>
        </At>

        {part && <PartCard part={part} model={model} run={run} noise={noise} t={t} setFrame={(f) => (stop(), setFrame(f))} spot={spot} pick={pick} waves={waves} clips={clips} onClose={() => setPart(null)} at={CARD[part]} />}
      </Stage>
    </div>
  );
}

/** Where a score stands in its range. */
function Gauge({ score, value, truth }: { score: number; value: number; truth: number | null }) {
  const s = SCORES[score];
  const at = (v: number) => `${Math.max(0, Math.min(1, (v - s.low) / (s.high - s.low))) * 100}%`;
  return (
    <span className="sqo-gauge">
      <span>
        <i style={{ width: at(value) }} />
        {truth !== null && <u style={{ left: at(truth) }} />}
      </span>
      <em>{num(s.low, 0)}</em>
      <em>{num(s.high, score === 1 ? 1 : 0)}</em>
    </span>
  );
}

/** One score for all noise levels, from no noise to very loud noise. */
export function Levels({ meta, noise, score, level, w, h, other }: { meta: ModelMeta; noise: Noise; score: number; level: number | null; w: number; h: number; other?: boolean }) {
  const s = SCORES[score];
  const runs = (other ? meta.other : meta.runs) as ModelMeta['other'];
  const list = meta.levels.map((l) => runs.find((r) => r.id === runId(noise, l))!);
  const pad = 26;
  const x = (i: number) => pad + 8 + (i / (list.length - 1)) * (w - pad - 22);
  const y = (v: number) => h - 18 - ((v - s.low) / (s.high - s.low)) * (h - 26);
  const guess = list.map((r, i) => `${x(i)},${y(r.scores[score])}`).join(' ');
  const now = meta.levels.indexOf(level);
  return (
    <svg className="sqo-levels" width={w} height={h} viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`${s.name} from no noise to very loud noise: ${list.map((r) => num(r.scores[score], s.digits)).join(', ')}`}>
      {[s.low, s.high].map((v) => (
        <g key={v}>
          <path d={`M${pad} ${y(v)}H${w}`} />
          <text x={pad - 4} y={y(v) + 4} textAnchor="end">
            {num(v, score === 1 && v > 1 ? 1 : 0)}
          </text>
        </g>
      ))}
      <rect x={x(now) - 9} y={4} width={18} height={h - 20} />
      {score === 2 && <polyline className="sqo-true" points={list.flatMap((r, i) => (r.true === null ? [] : [`${x(i)},${y(r.true)}`])).join(' ')} />}
      <polyline points={guess} />
      {list.map((r, i) => (
        <circle key={r.id} cx={x(i)} cy={y(r.scores[score])} r={3.5} />
      ))}
      {meta.levels.map((l, i) => (
        <text key={i} x={x(i)} y={h - 4} textAnchor="middle">
          {l === null ? 'none' : num(l, 0)}
        </text>
      ))}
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
      <button type="button" data-nav="" tabIndex={-1} className="sqo-pic" data-active={active || undefined} style={{ width: w, height: h }} aria-label={label} title={label} onClick={click}>
        {children}
      </button>
    </At>
  );
}
