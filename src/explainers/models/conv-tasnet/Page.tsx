import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, num, reducedMotion, usePack } from '../../ui';
import { PlayButton, Spectrogram, TimeAxis, Volume, Wave, position, sharedGain, stop, usePlaying, useSounds, useStopOn, type Clip, type Picture } from '../tacotron2/sound';
import { Chart } from '../tacotron2/sound/kit';
import { Article } from './Article';
import { CARD, PartCard, type Part, type Spot } from './Cards';
import { BLOCKS, DRAWN, buildMix, type Mix, type MixId, type MixInfo, type ModelMeta } from './data';
import './tasnet.css';

/* Board, in design pixels */
const W = 1440;
const H = 772;
const MIXED = { x: 18, y: 62, w: 226, h: 62 };
const FILT = { x: 18, y: 186, w: 226, pitch: 26, h: 22 };
const FEAT = { x: 296, y: 186, w: 190, h: 256 };
const NET = { x: 540, y: 62, w: 270, h: 13, pitch: 15, gap: 10 };
const SUM = { x: 846, y: 236, w: 22, h: 60 };
const MASK = { x: 912, w: 190, h: 150, y: [62, 262] };
const OUT = { x: 1178, w: 244, h: 58, y: [62, 262] };
const NEAR = { x: 296, w: 296, gap: 24, y: 530, h: 120 };
const SCORE = { x: 960, y: 494, w: 462 };
/** Frames on each side of now, in the strips of the 24 blocks. */
const AROUND = 200;

export const MIXES: Array<{ value: MixId; label: string; voices: [string, string]; say: string }> = [
  { value: 'two', label: 'Two people', voices: ['Lower voice', 'Higher voice'], say: 'Two different people, equally loud. The model tells them apart well.' },
  { value: 'quiet', label: 'One far quieter', voices: ['Lower voice, quiet', 'Higher voice'], say: 'The lower voice is 10 dB quieter. It still comes out, but with more left over from the other one.' },
  { value: 'same', label: 'One person twice', voices: ['First sentence', 'Second sentence'], say: 'Two sentences by the same person. The model cannot tell them apart, and both outputs hold a mix.' },
];

const TOUR: Array<TourStep & { part: Part | null; mix?: MixId }> = [
  { part: null, title: 'Two voices, one recording', text: 'We added two recordings of speech together, so we know the true voices. Conv-TasNet gets only the mix on the left and must give both voices back on the right.' },
  { part: 'mix', title: 'Adding is easy', text: 'To mix two sounds, you add their numbers, sample by sample. Going back is hard: many pairs of numbers have the same sum.' },
  { part: 'filter', title: 'Its own kind of picture', text: 'Most sound networks start from a spectrogram. This one learned its own 512 short filters instead. Each is 16 samples long and answers when the sound has its shape.' },
  { part: 'block', title: 'Listening with gaps', left: true, text: 'Every block looks at only three moments. But the gap between them doubles: 1, 2, 4, up to 128 thousandths of a second. After 24 blocks, each moment knows about 1.5 seconds of sound.' },
  { part: 'skip', title: 'Every block has a say', left: true, text: 'Each block adds its own opinion to a running sum. The sum of all 24 decides what belongs to which voice.' },
  { part: 'mask', title: 'Two masks', left: true, text: 'A mask says how far each filter is opened for one voice. Zero is shut. Dark places in the upper mask let the first voice through, and the lower mask does the same for the second.' },
  { part: 'join', title: 'Back to sound', left: true, text: 'The mask is multiplied with the filter answers. Then every answer draws a short piece of wave, and the overlapping pieces are added up.' },
  { part: 'score', title: 'How good is it?', left: true, text: 'SI-SDR compares the energy of the true voice with everything else, in decibels. In the mix it is about 0 dB, half and half. Here it rises to more than 11 dB for both voices.' },
  { part: null, mix: 'quiet', title: 'One voice far away', left: true, text: 'Now the lower voice is 10 dB quieter. In the mix it is almost lost. The model brings it up by more than 13 dB, yet it stays the harder one.' },
  { part: 'score', mix: 'same', title: 'The same person twice', left: true, text: 'Here one person says two sentences at once. The scores hardly move. The model was trained on pairs of different people, and one voice gives it little to hold on to. Listen to both outputs.' },
];

export default function Page() {
  const { pack, gate } = usePack<ModelMeta>('conv-tasnet/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

const FILES = ['mix', 'out1', 'out2', 'true1', 'true2'];
function Explainer({ model }: { model: Pack<ModelMeta> }) {
  const m = model.meta;
  const [id, setId] = useState<MixId>('two');
  const [part, setPart] = useState<Part | null>(null);
  const [frame, setFrame] = useState(1400);
  const { pack, gate } = usePack(`conv-tasnet/${id}`);
  const { sounds, failed, retry } = useSounds(FILES.map((f) => `conv-tasnet/${id}-${f}.wav`));
  const ready = useMemo(() => {
    if (!pack || !sounds) return null;
    const info = m.mixes.find((x) => x.id === id)!;
    const waves = sounds.map((s) => s.channels[0]);
    const gain = sharedGain(sounds);
    return { id, info, waves, mix: buildMix(model, pack, info, waves[0], [waves[1], waves[2]]), clips: sounds.map((sound, i): Clip => ({ id: `${id}-${FILES[i]}`, timeline: id, sound, gain })) };
  }, [pack, sounds]); // eslint-disable-line react-hooks/exhaustive-deps
  // Keep the last picture until the next one is there, so the board does not jump.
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
      if (p !== null) setFrame(Math.round((p * m.rate) / m.stride));
    }, reducedMotion() ? 250 : 80);
    return () => clearInterval(t);
  }, [playing, m]);

  const controls = (
    <>
      <Choice label="Mix" value={id} onChange={setId} options={MIXES} />
      <Volume />
      {failed && (
        <button type="button" className="xp-btn" onClick={retry}>
          The sound did not load. Try again
        </button>
      )}
    </>
  );
  return (
    <NetPage
      title="Conv-TasNet Explainer"
      tagline="Watch a network pull two voices apart"
      kind="recorded"
      controls={controls}
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setPart(step?.part ?? null);
        setId(step?.mix ?? 'two');
        stop();
      }}
      article={<Article meta={m} />}
    >
      {shown ? <Board model={model} {...shown} part={part} setPart={setPart} setId={setId} t={Math.max(0, Math.min(m.frames - 1, frame))} setFrame={setFrame} /> : (gate ?? <p className="xp-message">Loading the sounds…</p>)}
    </NetPage>
  );
}

/** What stays bright with each card open. */
type Zone = 'mix' | 'filt' | 'feat' | 'net' | 'sum' | 'mask' | 'out' | 'near' | 'score';
const LIT: Record<Part, Zone[]> = {
  mix: ['mix', 'near'],
  filter: ['mix', 'filt', 'feat'],
  block: ['feat', 'net'],
  skip: ['net', 'sum'],
  mask: ['sum', 'mask', 'feat'],
  join: ['mask', 'out', 'near'],
  score: ['out', 'score'],
};

function Board({ model, id, info, waves, mix: x, clips, part, setPart, setId, t, setFrame }: { model: Pack<ModelMeta>; id: MixId; info: MixInfo; waves: Float32Array[]; mix: Mix; clips: Clip[]; part: Part | null; setPart: (p: Part | null) => void; setId: (id: MixId) => void; t: number; setFrame: (t: number) => void }) {
  const m = model.meta;
  const T = x.T;
  const names = MIXES.find((v) => v.value === id)!;
  const [spot, setSpot] = useState<Spot>({ filter: 3, voice: 0, block: 6 });
  const pick = (s: Partial<Spot>) => setSpot((o) => ({ ...o, ...s }));
  const lit = (z: Zone) => !part || LIT[part].includes(z);
  const wire = (...z: Zone[]) => (part ? (z.every(lit) ? 'on' : 'off') : 'idle');
  const open = (p: Part, s: Partial<Spot> = {}) => {
    pick(s);
    setPart(p);
  };
  const seconds = m.length / m.rate;
  const now = (t * m.stride) / m.rate;
  const mark = [{ from: now - 0.004, to: now + 0.004 }];
  const cols = Math.floor(T / m.pool);
  const look = useMemo(() => {
    // Weak answers would vanish beside the strongest ones, so the pictures show square roots.
    const top = high(x.feats);
    return {
      feats: { data: x.feats.map((v) => Math.sqrt(v / top)), rows: 256, cols } as Picture,
      masks: x.masks.map((a, i): Picture => ({ data: a.map((v) => v / info.top[i]), rows: 256, cols })),
      state: Array.from({ length: BLOCKS }, (_, b) => high(x.state.subarray(b * DRAWN * cols, (b + 1) * DRAWN * cols).map(Math.abs))),
      sum: Array.from({ length: DRAWN }, (_, r) => high(x.sum.subarray(r * T, (r + 1) * T).map(Math.abs))),
    };
  }, [x, info, cols, T]);
  const strips = useMemo(() => {
    const wide = (2 * AROUND) / m.pool;
    const from = Math.round(t / m.pool) - AROUND / m.pool;
    return Array.from({ length: BLOCKS }, (_, b) =>
      Float32Array.from({ length: DRAWN * wide }, (_, i) => {
        const c = from + (i % wide);
        return c >= 0 && c < cols ? x.state[(b * DRAWN + Math.floor(i / wide)) * cols + c] : 0;
      }),
    );
  }, [x, t, m.pool, cols]);
  const sums = useMemo(() => Float32Array.from({ length: DRAWN }, (_, r) => x.sum[r * T + t] / look.sum[r]), [x, t, T, look]);

  // On a narrow screen the board scrolls: when the tour goes home, go back to the start.
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!part) root.current?.querySelector('.nx-stage')?.scrollTo({ left: 0, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [part]);

  const toTime = (share: number | null) => {
    if (share === null) return;
    stop();
    setFrame(Math.round(share * (T - 1)));
  };
  const blockY = (b: number) => NET.y + b * NET.pitch + Math.floor(b / 8) * NET.gap;
  const netEnd = blockY(BLOCKS - 1) + NET.h;
  const filterY = (d: number) => FILT.y + (DRAWN - 1 - d) * FILT.pitch;
  const place = (d: number) => FEAT.y + (1 - (m.place[d] + 0.5) / 512) * FEAT.h;
  const tapX = (frames: number) => NET.x + NET.w / 2 + (frames / (2 * AROUND)) * NET.w;
  const sy = SUM.y + SUM.h / 2;
  const near = { from: Math.max(0, Math.min(seconds - 0.04, now - 0.02)), len: 0.04 };
  const pieceOf = (i: number) => waves[i].subarray(Math.round(near.from * m.rate), Math.round((near.from + near.len) * m.rate));
  const nearTop = useMemo(() => Math.max(...waves.slice(1).map((w) => w.reduce((a, v) => Math.max(a, Math.abs(v)), 0))) * 0.75, [waves]);
  const inTime = { to: seconds };
  return (
    <div className="ct" ref={root}>
      <Stage width={W} height={H} label="Conv-TasNet, from one mix to two voices" onBack={() => setPart(null)}>
        <Wires width={W} height={H}>
          {Array.from({ length: DRAWN }, (_, d) => (
            <g key={d}>
              <Wire d={`M${MIXED.x + 6} ${MIXED.y + MIXED.h}V${filterY(d) + 11}H${FILT.x + 10}`} state={wire('mix', 'filt')} />
              <Wire d={curve(FILT.x + FILT.w, filterY(d) + 11, FEAT.x, place(d))} state={wire('filt', 'feat')} />
            </g>
          ))}
          {/* The picture goes through 24 blocks. Each one adds to the sum. */}
          <Wire d={`M${FEAT.x + FEAT.w} ${FEAT.y + 90}q10 0 10 -10V${NET.y - 6}q0 -10 10 -10H${NET.x + NET.w / 2 - 8}q8 0 8 8V${NET.y}`} state={wire('feat', 'net')} width={2.5} />
          {Array.from({ length: BLOCKS }, (_, b) => (
            <Wire key={b} d={curve(NET.x + NET.w, blockY(b) + NET.h / 2, SUM.x, sy + (b - 11.5) * 1.6)} state={wire('net', 'sum')} />
          ))}
          {[0, 1].map((v) => (
            <g key={v}>
              <Wire d={curve(SUM.x + SUM.w, sy, MASK.x, MASK.y[v] + MASK.h / 2)} state={wire('sum', 'mask')} width={2.5} />
              <Wire d={`M${MASK.x + MASK.w} ${MASK.y[v] + 75}H${OUT.x}`} state={wire('mask', 'out')} width={2.5} />
              {/* The filter answers themselves go round the network */}
              <Wire d={v ? `M${TIMES.x} ${netEnd + 34}V${MASK.y[1] + 87}` : `M${FEAT.x + FEAT.w / 2} ${FEAT.y + FEAT.h}V${netEnd + 24}q0 10 10 10H${TIMES.x + 14}q10 0 10 -10V${MASK.y[0] + 85}q0 -10 -10 -10H${TIMES.x + 11}`} state={part === 'mask' || part === 'join' ? 'on' : wire('feat', 'mask')} width={2} />
            </g>
          ))}
        </Wires>

        {/* The mix */}
        <Heading x={MIXED.x} y={MIXED.y - 22} w={MIXED.w} dim={!lit('mix')} name="The mix" say={`${m.rate.toLocaleString('en')} samples a second`} />
        <PicButton x={MIXED.x} y={MIXED.y} w={MIXED.w} h={MIXED.h} label="The mix of two voices. Open how it was made" dim={!lit('mix')} active={part === 'mix'} onClick={(s) => (toTime(s), open('mix'))}>
          <Wave data={waves[0]} rate={m.rate} w={MIXED.w} h={MIXED.h} label="The mix as a wave" marks={mark} clip={clips[0]} />
        </PicButton>
        <At x={MIXED.x + 20} y={MIXED.y + MIXED.h + 6} dim={!lit('mix')}>
          <PlayButton clip={clips[0]} name="the mix">
            Play the mix
          </PlayButton>
        </At>

        {/* Learned filters */}
        <Heading x={FILT.x + 20} y={FILT.y - 20} w={FILT.w} dim={!lit('filt')} name="Learned filters" say="10 of 512" />
        {Array.from({ length: DRAWN }, (_, d) => (
          <At key={d} x={FILT.x + 10} y={filterY(d)} dim={!lit('filt')}>
            <button type="button" data-nav="" tabIndex={-1} className="ct-filter" data-active={(part === 'filter' && spot.filter === d) || undefined} style={{ width: FILT.w - 10, height: FILT.h }} aria-label={`Filter ${d + 1}, ${hzName(m.hz[d])}. Open the maths`} title={`Filter ${d + 1}`} onClick={() => open('filter', { filter: d })}>
              <Shape data={model.get('enc').data.subarray(d * 16, d * 16 + 16)} w={92} h={FILT.h} />
              <span>{hzName(m.hz[d])}</span>
              <b>{num(x.f[d * T + t], 2)}</b>
            </button>
          </At>
        ))}
        <Heading x={FEAT.x} y={FEAT.y - 20} w={FEAT.w} dim={!lit('feat')} name="How they answer" say="all 512" />
        <PicButton x={FEAT.x} y={FEAT.y} w={FEAT.w} h={FEAT.h} label="How strongly all 512 filters answer over time. Open the maths" dim={!lit('feat')} active={part === 'filter'} onClick={(s, up) => (toTime(s), open('filter', up === null ? {} : { filter: nearest(m.place, (1 - up) * 512) }))}>
          <Spectrogram picture={look.feats} w={FEAT.w} h={FEAT.h} label="Answers of all filters, low pitch at the bottom" marks={mark} {...inTime} />
        </PicButton>

        {/* 24 blocks */}
        <Heading x={NET.x} y={NET.y - 42} w={NET.w} dim={!lit('net')} name="24 blocks find the voices" say="0.2 s each way" />
        {strips.map((s, b) => (
          <Neuron key={b} x={NET.x} y={blockY(b)} size={NET.w} height={NET.h} data={s} rows={DRAWN} cols={(2 * AROUND) / m.pool} limit={look.state[b]} label={`Block ${b + 1}, gap ${m.gaps[b]}. Open the maths`} dim={!lit('net')} active={part === 'block' && spot.block === b} onOpen={() => open('block', { block: b })} />
        ))}
        {[0, 1, 2].map((s) => (
          <At key={s} x={NET.x - 26} y={blockY(s * 8)} w={20} dim={!lit('net')} className="ct-stack">
            <span style={{ height: 8 * NET.pitch - 2 }}>round {s + 1}</span>
          </At>
        ))}
        <Wires width={W} height={H} over>
          <g className="ct-taps" data-dim={!lit('net') || undefined}>
            {m.gaps.map((g, b) => (
              <g key={b} data-on={(part === 'block' && spot.block === b) || undefined}>
                {b % 8 < 7 && [-1, 0, 1].map((k) => <path key={k} d={`M${tapX(k * g)} ${blockY(b) + NET.h / 2}L${tapX(0)} ${blockY(b + 1) + NET.h / 2}`} />)}
                {[-1, 0, 1].map((k) => (
                  <circle key={k} cx={tapX(k * g)} cy={blockY(b) + NET.h / 2} r={3} />
                ))}
              </g>
            ))}
          </g>
        </Wires>

        <Label x={SUM.x + SUM.w / 2} y={SUM.y - 38} w={64} name="sum" size="10 of 128" dim={!lit('sum')} />
        <Neuron x={SUM.x} y={SUM.y} size={SUM.w} height={SUM.h} data={sums} rows={DRAWN} cols={1} limit={1} label="The sum of all 24 blocks: 10 of 128 numbers. Open the maths" dim={!lit('sum')} active={part === 'skip'} window={part === 'skip' ? { row: m.one, col: 0 } : undefined} onOpen={() => open('skip')} />

        {/* Masks and voices */}
        {[0, 1].map((v) => (
          <div key={v}>
            <Heading x={MASK.x} y={MASK.y[v] - 20} w={MASK.w} dim={!lit('mask')} name={`Mask ${v + 1}`} say="512 filters over time" />
            <PicButton x={MASK.x} y={MASK.y[v]} w={MASK.w} h={MASK.h} label={`Mask ${v + 1}: how far each filter is opened. Open the maths`} dim={!lit('mask')} active={part === 'mask' && spot.voice === v} onClick={(s, up) => (toTime(s), open('mask', { voice: v, ...(up === null ? {} : { filter: nearest(m.place, (1 - up) * 512) }) }))}>
              <Spectrogram picture={look.masks[v]} w={MASK.w} h={MASK.h} scale="share" label={`Mask ${v + 1}`} marks={mark} {...inTime} />
            </PicButton>
            <At x={TIMES.x - 11} y={MASK.y[v] + 64} dim={!lit('mask') && !lit('out')} className="ct-times">
              ×
            </At>
            <Heading x={OUT.x} y={OUT.y[v] - 20} w={OUT.w} dim={!lit('out')} name={names.voices[v]} say="made by the model" />
            <PicButton x={OUT.x} y={OUT.y[v]} w={OUT.w} h={OUT.h} label={`${names.voices[v]}, as the model gives it back. Open the maths`} dim={!lit('out')} active={part === 'join' && spot.voice === v} onClick={(s) => (toTime(s), open('join', { voice: v }))}>
              <Wave data={waves[1 + v]} rate={m.rate} w={OUT.w} h={OUT.h} label="The output" marks={mark} clip={clips[1 + v]} />
            </PicButton>
            <At x={OUT.x} y={OUT.y[v] + OUT.h + 6} w={OUT.w} dim={!lit('out')} className="ct-under">
              <PlayButton clip={clips[1 + v]} name={`${names.voices[v]}, from the model`}>
                Model
              </PlayButton>
              <PlayButton clip={clips[3 + v]} name={`${names.voices[v]}, the true recording`}>
                True voice
              </PlayButton>
            </At>
            <At x={OUT.x} y={OUT.y[v] + OUT.h + 42} dim={!lit('out')}>
              <Wave data={waves[3 + v]} rate={m.rate} w={OUT.w} h={44} label={`${names.voices[v]}: the true recording`} marks={mark} clip={clips[3 + v]} />
            </At>
          </div>
        ))}

        {/* A closer look */}
        {[0, 1].map((v) => (
          <div key={v}>
            <Heading x={NEAR.x + v * (NEAR.w + NEAR.gap)} y={NEAR.y - 20} w={NEAR.w} dim={!lit('near')} name={names.voices[v]} say="40 thousandths of a second" />
            <At x={NEAR.x + v * (NEAR.w + NEAR.gap)} y={NEAR.y} dim={!lit('near')} className="ct-near">
              <Chart
                series={[
                  { data: pieceOf(0), color: 'var(--line)' },
                  { data: pieceOf(3 + v), color: 'var(--ink)' },
                  { data: pieceOf(1 + v), color: 'var(--share)' },
                ]}
                w={NEAR.w}
                h={NEAR.h}
                low={-nearTop}
                high={nearTop}
                label={`${names.voices[v]}: the mix, the true voice and the model's output, close up`}
              />
            </At>
          </div>
        ))}
        <At x={NEAR.x} y={NEAR.y + NEAR.h + 8} w={2 * NEAR.w + NEAR.gap} dim={!lit('near')} className="ct-legend">
          <span data-c="mix">the mix</span>
          <span data-c="true">true voice</span>
          <span data-c="out">from the model</span>
        </At>

        {/* Scores of all mixes */}
        <Heading x={SCORE.x} y={SCORE.y - 8} w={SCORE.w} dim={!lit('score')} name="How clean is each voice?" say="SI-SDR in dB, higher is better" />
        <Scores mixes={m.mixes} id={id} dim={!lit('score')} active={part === 'score'} onOpen={(mixId, voice) => (setId(mixId), open('score', { voice }))} />

        {/* Bottom left */}
        <At x={MIXED.x} y={486} w={240} className="ct-say">
          <p>
            Moment <b>{now.toFixed(3)} s</b> of {seconds.toFixed(1)} s
          </p>
          <input type="range" min={0} max={T - 1} value={t} aria-label="Moment" aria-valuetext={`${now.toFixed(3)} seconds`} onChange={(ev) => (stop(), setFrame(Number(ev.target.value)))} />
          <TimeAxis to={seconds} w={240} ticks={4} />
          <p className="ct-verdict">{names.say}</p>
          <div className="ct-keys">
            <span>
              Numbers <Key />
            </span>
            <span>
              Masks <Key scale="share" low="shut" high="open" />
            </span>
            <span>Filter answers: a deeper blue is stronger</span>
          </div>
        </At>

        {part && <PartCard part={part} model={model} x={x} t={t} setFrame={(f) => (stop(), setFrame(f))} spot={spot} pick={pick} waves={waves} clips={clips} names={names.voices} id={id} onClose={() => setPart(null)} at={CARD[part]} />}
      </Stage>
    </div>
  );
}
const TIMES = { x: 1140 };

const high = (a: Float32Array) => Float32Array.from(a).sort()[Math.floor(a.length * 0.985)] || 1;
export const hzName = (hz: number) => (hz < 100 ? 'below 100 Hz' : `${(Math.round(hz / 10) * 10).toLocaleString('en')} Hz`);
const nearest = (places: number[], at: number) => places.reduce((b, p, i) => (Math.abs(p - at) < Math.abs(places[b] - at) ? i : b), 0);

/** The shape of one filter. */
export function Shape({ data, w, h }: { data: ArrayLike<number>; w: number; h: number }) {
  const top = Math.max(...Array.from(data, Math.abs));
  const pts = Array.from(data, (v, i) => `${((i + 0.5) / data.length) * w},${h / 2 - (v / top) * (h / 2 - 2)}`).join(' ');
  return (
    <svg className="ct-shape" width={w} height={h} aria-hidden="true">
      <path d={`M0 ${h / 2}H${w}`} />
      <polyline points={pts} />
    </svg>
  );
}

/** Before and after for both voices of every mix. */
function Scores({ mixes, id, dim, active, onOpen }: { mixes: MixInfo[]; id: MixId; dim: boolean; active: boolean; onOpen: (id: MixId, voice: number) => void }) {
  const [low, top] = [-13, 17];
  const w = 250;
  const px = (v: number) => ((v - low) / (top - low)) * w;
  return (
    <At x={SCORE.x} y={SCORE.y + 18} w={SCORE.w} dim={dim} className="ct-scores">
      {mixes.map((mix) => {
        const names = MIXES.find((v) => v.value === mix.id)!;
        return (
          <div key={mix.id} data-on={mix.id === id || undefined}>
            <b>{names.label}</b>
            {[0, 1].map((v) => (
              <button key={v} type="button" data-nav="" tabIndex={-1} data-active={(active && mix.id === id) || undefined} aria-label={`${names.label}, ${names.voices[v]}: ${num(mix.before[v], 1)} dB in the mix, ${num(mix.after[v], 1)} dB after. Open the maths`} onClick={() => onOpen(mix.id, v)}>
                <span>{names.voices[v]}</span>
                <svg width={w} height={20} aria-hidden="true">
                  <path className="ct-zero" d={`M${px(0)} 0V20`} />
                  <path className="ct-gain" d={`M${px(mix.before[v])} 10H${px(mix.after[v])}`} />
                  <circle className="ct-before" cx={px(mix.before[v])} cy={10} r={4} />
                  <circle className="ct-after" cx={px(mix.after[v])} cy={10} r={5} />
                </svg>
                <span className="ct-num">
                  {num(mix.before[v], 1)} → {num(mix.after[v], 1)}
                </span>
              </button>
            ))}
          </div>
        );
      })}
    </At>
  );
}

/** A picture that opens a card. `onClick` gets the place of the pointer as shares, or null from the keyboard. */
function PicButton({ x, y, w, h, label, dim, active, onClick, children }: { x: number; y: number; w: number; h: number; label: string; dim: boolean; active: boolean; onClick: (sx: number | null, sy: number | null) => void; children: ReactNode }) {
  const click = (ev: MouseEvent<HTMLButtonElement>) => {
    const b = ev.currentTarget.getBoundingClientRect();
    if (ev.detail) onClick((ev.clientX - b.left) / b.width, (ev.clientY - b.top) / b.height);
    else onClick(null, null);
  };
  return (
    <At x={x} y={y} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="ct-pic" data-active={active || undefined} style={{ width: w, height: h }} aria-label={label} title={label} onClick={click}>
        {children}
      </button>
    </At>
  );
}

function Heading({ x, y, w, name, say, dim }: { x: number; y: number; w: number; name: string; say?: string; dim: boolean }) {
  return (
    <At x={x} y={y} w={w} dim={dim} className="ct-heading">
      <b>{name}</b>
      {say && <span>{say}</span>}
    </At>
  );
}
