import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, num, pct, reducedMotion, usePack } from '../../ui';
import { PlayButton, Spectrogram, TimeAxis, Volume, Wave, position, sharedGain, stop, usePlaying, useSounds, useStopOn, type Clip, type Picture } from '../tacotron2/sound';
import { Article } from './Article';
import { CARD, PartCard, type Part, type Spot } from './Cards';
import { DRAWN, buildRun, type ModelMeta, type Run, type RunId } from './data';
import './hdemucs.css';

/* Board, in design pixels */
const W = 1440;
const H = 772;
const IN = { x: 18, w: 128, spec: 130, specH: 200, wave: 474, waveH: 76 };
const SIZE = 54;
/** Where each layer stands. */
const COLS: Record<string, number> = { f0: 176, f1: 250, f2: 324, f3: 398, f4: 478, f5: 552, F5: 626, F4: 706, F3: 780, F2: 854, F1: 928, w0: 176, w1: 250, w2: 324, w3: 398, W4: 706, W3: 780, W2: 854, W1: 928 };
const SPEC = { y: 76, h: 29, pitch: 33 };
const WAVE = { y: 446, h: 12, pitch: 15 };
const MID = { y: 264, h: 12, pitch: 15 };
const SPEC_END = SPEC.y + 9 * SPEC.pitch + SPEC.h;
const WAVE_END = WAVE.y + 9 * WAVE.pitch + WAVE.h;
const MID_END = MID.y + 9 * MID.pitch + MID.h;
const MID_C = (MID.y + MID_END) / 2;
const OUT = { x: 1020, y: 44, pitch: 142, part: 128, partH: 34, sum: 1188, sumW: 234, sumH: 62 };
const TABLE = { x: 400, y: 636, w: 830 };

const RUNS: Array<{ value: RunId; label: string }> = [
  { value: 'normal', label: 'Normal' },
  { value: 'nowave', label: 'Wave branch in silence' },
  { value: 'nospec', label: 'Spectrogram branch in silence' },
];
export const STEMS = ['Drums', 'Bass', 'Other', 'Vocals'];

const TOUR: Array<TourStep & { part: Part | null; run?: RunId; layer?: string }> = [
  { part: null, title: 'One song in, four parts out', text: 'Hybrid Demucs takes a finished song and gives back the drums, the bass, the vocals and everything else. Two branches do the work: the upper one sees a spectrogram, the lower one sees the wave itself.' },
  { part: 'spec', title: 'A picture of the song', text: 'The upper branch starts from a spectrogram. It shows how strong each pitch is over time. Low pitch is at the bottom.' },
  { part: 'layer', layer: 'f1', title: 'Down the spectrogram branch', text: 'Each layer puts a filter over 8 neighbouring pitch rows and moves on by 4. So 2,048 rows become 512, 128, 32 and 8, while the number of channels grows.' },
  { part: 'layer', layer: 'w1', title: 'Down the wave branch', text: 'The lower branch does the same along time. 176,128 samples become 44,032, then 11,008, and so on. After five layers, both branches have one step for the same stretch of time.' },
  { part: 'join', title: 'The meeting point', text: 'Now one side has a single pitch row left and the other side has the same number of time steps. So the two can simply be added.' },
  { part: 'listen', title: 'Listening around', text: 'In the middle, attention lets every moment look at all other moments of the piece. A beat now can be compared with the beats before and after.' },
  { part: 'up', layer: 'F3', title: 'Up again, with help', text: 'On the way up, the layers grow back to full size. The curved lines bring back what was saved on the way down, so fine details are not lost.' },
  { part: 'add', title: 'Two answers, one sound', left: true, text: 'Each branch gives its own version of every part. The upper one is turned from a spectrogram into a wave, and the two are added.' },
  { part: 'share', title: 'Who does what?', left: true, text: 'Nobody told the branches to share the work, but they do. In these four seconds, 99% of the drums and 91% of the bass come from the wave branch, and 99% of the vocals from the spectrogram branch.' },
  { part: 'share', run: 'nowave', title: 'Silence for the wave branch', left: true, text: 'Here the wave branch hears nothing. The vocals stay close to normal, but the drums and the bass are lost. Play the drums and compare.' },
  { part: 'share', run: 'nospec', title: 'And the other way round', left: true, text: 'Now the spectrogram branch hears nothing. The drums stay close to normal and most of the bass is still there, but the vocals almost disappear. Both branches are needed.' },
  { part: 'total', title: 'Do the parts add up?', left: true, text: 'The model is never forced to make four parts that add up to the song. They still do, almost exactly.' },
];

export default function Page() {
  const { pack, gate } = usePack<ModelMeta>('hdemucs/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<ModelMeta> }) {
  const m = model.meta;
  const [id, setId] = useState<RunId>('normal');
  const [part, setPart] = useState<Part | null>(null);
  const [frame, setFrame] = useState(60);
  const [spot, setSpot] = useState<Spot>({ layer: 'f1', up: 'F3', stem: 1, channel: 0, head: 0, bin: 4 });
  const { pack, gate } = usePack(`hdemucs/${id}`);
  const files = ['song', ...m.stems.map((s) => `${id}-${s}`), ...m.stems.map((s) => `spec-${s}`)];
  const { sounds, failed, retry } = useSounds(files.map((f) => `hdemucs/${f}.wav`));
  const ready = useMemo(() => {
    if (!pack || !sounds) return null;
    const gain = sharedGain(sounds);
    return { run: buildRun(model, pack, id), clips: sounds.map((sound, i): Clip => ({ id: files[i], timeline: 'song', sound, gain })), waves: sounds.map((s) => s.channels[0]) };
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
      if (p !== null) setFrame(Math.floor((p * m.rate) / m.hop));
    }, reducedMotion() ? 250 : 60);
    return () => clearInterval(t);
  }, [playing, m]);

  const pick = (s: Partial<Spot>) => setSpot((o) => ({ ...o, ...s }));
  const controls = (
    <>
      <PlayButton plain clip={shown?.clips[0] ?? null} name="the song">
        Play the song
      </PlayButton>
      <Volume />
      <Choice label="Run" value={id} onChange={setId} options={RUNS} />
      {failed && (
        <button type="button" className="xp-btn" onClick={retry}>
          The sound did not load. Try again
        </button>
      )}
    </>
  );
  return (
    <NetPage
      title="Hybrid Demucs Explainer"
      tagline="Watch a network take a song apart"
      kind="recorded"
      controls={controls}
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setPart(step?.part ?? null);
        setId(step?.run ?? 'normal');
        if (step?.layer) pick(step.part === 'up' ? { up: step.layer } : { layer: step.layer });
        stop();
      }}
      article={<Article meta={m} />}
    >
      {shown ? <Board model={model} {...shown} part={part} setPart={setPart} spot={spot} pick={pick} t={Math.max(0, Math.min(m.frames - 1, frame))} setFrame={setFrame} /> : (gate ?? <p className="xp-message">Loading the sounds…</p>)}
    </NetPage>
  );
}

type Zone = 'song' | 'spec' | 'out' | 'table' | 'say' | string;
/** What stays bright with each card open. Layers are named one by one. */
function litZones(part: Part, s: Spot): Zone[] {
  const before = (n: string) => (n === 'f0' ? 'spec' : n === 'w0' ? 'song' : `${n[0]}${Number(n[1]) - 1}`);
  switch (part) {
    case 'spec':
      return ['song', 'spec'];
    case 'layer':
      return [before(s.layer), s.layer];
    case 'join':
      return ['f3', 'w3', 'f4'];
    case 'listen':
      return ['f4'];
    case 'up':
      return s.up === 'F5' ? ['f5', 'F5'] : [`${s.up[0]}${Number(s.up[1]) + 1}`, s.up.toLowerCase(), s.up];
    case 'add':
      return ['F1', 'W1', 'out'];
    case 'share':
      return ['out', 'table'];
    case 'total':
      return ['song', 'out'];
  }
}

function Board({ model, run, clips, waves, part, setPart, spot, pick, t, setFrame }: { model: Pack<ModelMeta>; run: Run; clips: Clip[]; waves: Float32Array[]; part: Part | null; setPart: (p: Part | null) => void; spot: Spot; pick: (s: Partial<Spot>) => void; t: number; setFrame: (t: number) => void }) {
  const m = model.meta;
  const T = run.T;
  const zones = part ? litZones(part, spot) : null;
  const lit = (z: Zone) => !zones || zones.includes(z);
  const wire = (...z: Zone[]) => (zones ? (z.every(lit) ? 'on' : 'off') : 'idle');
  const open = (p: Part, s: Partial<Spot> = {}) => {
    pick(s);
    setPart(p);
  };
  const seconds = (T * m.hop) / m.rate;
  const now = ((t + 0.5) * m.hop) / m.rate;
  const mark = [{ from: (t * m.hop) / m.rate, to: ((t + 1) * m.hop) / m.rate }];
  const inTime = { to: seconds };
  const toTime = (share: number | null) => {
    if (share === null) return;
    stop();
    setFrame(Math.min(T - 1, Math.floor(share * T)));
  };
  const spectrogram = useMemo(() => {
    const { data, shape } = model.get('bands');
    let top = 0;
    for (const v of data) top = Math.max(top, v);
    // Loudness in decibels, over a range of 70.
    return { data: data.map((v) => Math.max(0, 1 + (20 * Math.log10(v / top + 1e-9)) / 70)), rows: shape[0], cols: shape[1] } as Picture;
  }, [model]);
  const layers = useMemo(
    () =>
      Object.fromEntries(
        Object.keys(COLS).map((name) => {
          const { data, shape } = run.map(name);
          const [, rows, cols] = shape.length === 3 ? shape : [shape[0], 1, shape[1]];
          const size = rows * cols;
          return [
            name,
            Array.from({ length: DRAWN }, (_, c) => {
              // Low pitch belongs at the bottom.
              const one = new Float32Array(size);
              for (let r = 0; r < rows; r++) for (let i = 0; i < cols; i++) one[(rows - 1 - r) * cols + i] = data[c * size + r * cols + i];
              return { data: one, rows, cols, limit: strong(one) };
            }),
          ];
        }),
      ),
    [run],
  );
  const loudest = useMemo(() => waves.slice(1, 5).map((w) => w.reduce((a, v) => Math.max(a, Math.abs(v)), 0)), [waves]);
  const top = Math.max(...loudest, 0.05);
  const parts = useMemo(() => (run.id === 'normal' ? m.stems.map((_, s) => ({ spec: waves[5 + s], wave: waves[1 + s].map((v, i) => v - waves[5 + s][i]) })) : null), [run, waves, m]);

  // On a narrow screen the board scrolls: when the tour goes home, go back to the start.
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!part) root.current?.querySelector('.nx-stage')?.scrollTo({ left: 0, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [part]);

  const column = (name: string) => {
    const middle = ['f4', 'f5', 'F5'].includes(name);
    const box = middle ? MID : 'fF'.includes(name[0]) ? SPEC : WAVE;
    const up = name[0] === name[0].toUpperCase();
    const shape = m.shapes[name];
    // This card shows how a layer's input is put together, and that input stands one column to the left.
    const card: Part = up ? 'up' : name === 'f4' ? 'join' : 'layer';
    const target = name === 'W4' ? { up: 'W3' } : up ? { up: name } : { layer: name };
    const active = (part === 'layer' && spot.layer === name) || (part === 'up' && spot.up === name) || (['join', 'listen'].includes(part ?? '') && name === 'f4');
    return (
      <div key={name}>
        <Label x={COLS[name] + SIZE / 2} y={box.y - 34} w={74} name={shape[0].toLocaleString('en')} size={shape.length === 3 ? `${shape[1]} × ${shape[2]}` : shape[1].toLocaleString('en')} dim={!lit(name)} />
        {layers[name].map((p, c) => (
          <Neuron key={c} x={COLS[name]} y={box.y + c * box.pitch} size={SIZE} height={box.h} {...p} label={`${nameOf(name)}, channel ${m.pick[name][c] + 1} of ${shape[0]}. Open the maths`} dim={!lit(name)} active={active} onOpen={() => open(card, { ...target, ...(name === 'f4' ? { channel: c } : {}) })} />
        ))}
      </div>
    );
  };
  const right = (name: string) => COLS[name] + SIZE;
  const mid = (box: { y: number }, end: number) => (box.y + end) / 2;
  const sc = mid(SPEC, SPEC_END);
  const wc = mid(WAVE, WAVE_END);
  const chain = (names: string[], y: number) => names.slice(1).map((n, i) => <Wire key={n} d={`M${right(names[i])} ${y}H${COLS[n]}`} state={wire(names[i], n)} width={2.5} />);
  /** What is saved on the way down comes back on the way up. */
  const arcs: Array<[string, string]> = [
    ['f0', 'F1'],
    ['f1', 'F2'],
    ['f2', 'F3'],
    ['f3', 'F4'],
  ];
  const saved = (a: string, b: string, i: number, wave: boolean) => {
    const y = wave ? WAVE_END + 32 - i * 7 : 8 + i * 8;
    const edge = wave ? WAVE_END + 2 : SPEC.y - 36;
    const s = wave ? -1 : 1;
    const x1 = COLS[a] + SIZE / 2;
    const x2 = COLS[b] + SIZE / 2;
    const on = part === 'up' && spot.up.toLowerCase() === a;
    return <path key={a} className="hd-saved" data-state={zones ? (on ? 'on' : 'off') : 'idle'} d={`M${x1} ${edge}V${y + s * 6}q0 ${-s * 6} 6 ${-s * 6}H${x2 - 6}q6 0 6 ${s * 6}V${edge}`} />;
  };
  return (
    <div className="hd" ref={root}>
      <Stage width={W} height={H} label="Hybrid Demucs, from a song to four parts" onBack={() => setPart(null)}>
        <Wires width={W} height={H}>
          <Wire d={`M${IN.x + IN.w} ${sc}H${COLS.f0}`} state={wire('spec', 'f0')} width={2.5} />
          <Wire d={`M${IN.x + IN.w} ${wc}H${COLS.w0}`} state={wire('song', 'w0')} width={2.5} />
          <Wire d={`M${IN.x + IN.w / 2} ${IN.wave - 24}V${IN.spec + IN.specH}`} state={wire('song', 'spec')} width={2.5} />
          {chain(['f0', 'f1', 'f2', 'f3'], sc)}
          {chain(['w0', 'w1', 'w2', 'w3'], wc)}
          <Wire d={curve(right('f3'), sc, COLS.f4, MID_C - 30)} state={wire('f3', 'f4')} width={2.5} />
          <Wire d={curve(right('w3'), wc, COLS.f4, MID_C + 30)} state={wire('w3', 'f4')} width={2.5} />
          {chain(['f4', 'f5', 'F5'], MID_C)}
          <Wire d={curve(right('F5'), MID_C - 30, COLS.F4, sc)} state={wire('F5', 'F4')} width={2.5} />
          <Wire d={curve(right('F5'), MID_C + 30, COLS.W4, wc)} state={wire('F5', 'W4')} width={2.5} />
          {chain(['F4', 'F3', 'F2', 'F1'], sc)}
          {chain(['W4', 'W3', 'W2', 'W1'], wc)}
          {arcs.map(([a, b], i) => saved(a, b, i, false))}
          {arcs.map(([a, b], i) => saved(a.replace('f', 'w'), b.replace('F', 'W'), i, true))}
          <path className="hd-saved" data-state={zones ? (part === 'up' && spot.up === 'F4' ? 'on' : 'off') : 'idle'} d={`M${COLS.f4 + 27} ${MID_END + 2}v8q0 6 6 6H${COLS.F5 + 21}q6 0 6 -6v-8`} />
          {STEMS.map((_, s) => {
            const y = OUT.y + s * OUT.pitch;
            return (
              <g key={s}>
                <Wire d={curve(right('F1'), sc, OUT.x, y + 22 + OUT.partH / 2)} state={wire('F1', 'out')} />
                <Wire d={curve(right('W1'), wc, OUT.x, y + 74 + OUT.partH / 2)} state={wire('W1', 'out')} />
                <Wire d={curve(OUT.x + OUT.part, y + 39, OUT.sum - 27, y + 60)} state={wire('out')} width={2} />
                <Wire d={curve(OUT.x + OUT.part, y + 91, OUT.sum - 27, y + 68)} state={wire('out')} width={2} />
                <Wire d={`M${OUT.sum - 8} ${y + 64}h8`} state={wire('out')} width={2} />
              </g>
            );
          })}
        </Wires>

        {/* The song */}
        <Heading x={IN.x} y={IN.spec - 38} w={IN.w} dim={!lit('spec')} name="Spectrogram" say="2,048 pitch rows" stack />
        <PicButton x={IN.x} y={IN.spec} w={IN.w} h={IN.specH} label="The spectrogram of the song. Open how it is made" dim={!lit('spec')} active={part === 'spec'} onClick={(s) => (toTime(s), open('spec'))}>
          <Spectrogram picture={spectrogram} w={IN.w} h={IN.specH} label="Spectrogram, low pitch at the bottom" marks={mark} {...inTime} />
        </PicButton>
        <At x={IN.x} y={IN.wave - 24} w={IN.w} dim={!lit('song')} className="hd-song">
          <b>The song</b>
          <PlayButton clip={clips[0]} name="the song" small />
        </At>
        <PicButton x={IN.x} y={IN.wave + 4} w={IN.w} h={IN.waveH} label="The song as a wave. Open how the parts add up" dim={!lit('song')} active={part === 'total'} onClick={(s) => (toTime(s), open('total'))}>
          <Wave data={waves[0]} rate={m.play} w={IN.w} h={IN.waveH} label="The song" marks={mark} clip={clips[0]} />
        </PicButton>

        {/* The two branches */}
        <At x={IN.x} y={SPEC.y - 58} w={150} dim={!!part} className="hd-branch">
          Spectrogram branch
        </At>
        <At x={IN.x} y={WAVE_END + 4} w={150} dim={!!part} className="hd-branch">
          Wave branch
        </At>
        {Object.keys(COLS).map(column)}
        <At x={COLS.f4 - 4} y={MID.y - 62} w={64} dim={!lit('f4')} className="hd-meet">
          they meet
        </At>
        <At x={COLS.f4 - 6} y={MID_END + 24} dim={!lit('f4')}>
          <button type="button" data-nav="" tabIndex={-1} className="hd-chip" data-active={part === 'listen' || undefined} onClick={() => open('listen')}>
            Attention
          </button>
        </At>

        {/* Four parts */}
        {STEMS.map((name, s) => {
          const y = OUT.y + s * OUT.pitch;
          const share = run.info.share[s];
          return (
            <div key={name}>
              <Heading x={OUT.sum} y={y - 2} w={OUT.sumW} dim={!lit('out')} name={name} />
              {(['spec', 'wave'] as const).map((from, i) => (
                <At key={from} x={OUT.x} y={y + i * 52} w={OUT.part} dim={!lit('out')} className="hd-part">
                  <span>{i ? 'from the wave branch' : 'from the spectrogram'}</span>
                  {parts ? <Wave data={parts[s][from]} rate={m.play} w={OUT.part} h={OUT.partH} top={top} label={`${name}: ${i ? 'wave' : 'spectrogram'} branch`} marks={mark} /> : <b style={{ height: OUT.partH }}>{pct(i ? share : 1 - share)}</b>}
                </At>
              ))}
              <At x={OUT.sum - 28} y={y + 54} dim={!lit('out')} className="hd-plus">
                +
              </At>
              <PicButton x={OUT.sum} y={y + 33} w={OUT.sumW} h={OUT.sumH} label={`${name}, as the model gives it. Open the sum`} dim={!lit('out')} active={part === 'add' && spot.stem === s} onClick={(p) => (toTime(p), open('add', { stem: s }))}>
                <Wave data={waves[1 + s]} rate={m.play} w={OUT.sumW} h={OUT.sumH} top={top} label={name} marks={mark} clip={clips[1 + s]} />
              </PicButton>
              <At x={OUT.sum + 80} y={y - 6} dim={!lit('out')}>
                <PlayButton clip={clips[1 + s]} name={name.toLowerCase()} small />
              </At>
            </div>
          );
        })}

        {/* Who does what */}
        <Heading x={TABLE.x} y={TABLE.y - 4} w={TABLE.w} dim={!lit('table')} name="Who does what?" say="the share of each part, and how close it stays to normal when one branch gets silence (dB, higher is closer)" />
        <At x={TABLE.x} y={TABLE.y + 18} w={TABLE.w} dim={!lit('table')}>
          <button type="button" data-nav="" tabIndex={-1} className="hd-table" data-active={part === 'share' || undefined} aria-label="Who does what: the share of each branch. Open the numbers" onClick={() => open('share')}>
            <span />
            <span className="hd-ends">
              <i>spectrogram branch</i>
              <i>wave branch</i>
            </span>
            <span data-on={run.id === 'nowave' || undefined}>wave branch in silence</span>
            <span data-on={run.id === 'nospec' || undefined}>spectrogram branch in silence</span>
            {STEMS.map((name, s) => (
              <Row key={name} name={name} share={m.runs[0].share[s]} a={m.runs.find((r) => r.id === 'nowave')!.like[s]!} b={m.runs.find((r) => r.id === 'nospec')!.like[s]!} id={run.id} />
            ))}
          </button>
        </At>

        {/* Bottom left */}
        <At x={IN.x} y={636} w={340} className="hd-say">
          <p>
            Moment <b>{now.toFixed(2)} s</b> of {seconds.toFixed(1)} s
          </p>
          <input type="range" min={0} max={T - 1} value={t} aria-label="Moment" aria-valuetext={`${now.toFixed(2)} seconds`} onChange={(ev) => (stop(), setFrame(Number(ev.target.value)))} />
          <TimeAxis to={seconds} w={340} ticks={5} />
          <div className="hd-keys">
            <span>
              Numbers <Key />
            </span>
            <span>Spectrogram: a deeper blue is louder</span>
          </div>
        </At>

        {part && <PartCard part={part} model={model} run={run} t={t} setFrame={(f) => (stop(), setFrame(f))} spot={spot} pick={pick} waves={waves} clips={clips} parts={parts} onClose={() => setPart(null)} at={cardAt(part, spot)} />}
      </Stage>
    </div>
  );
}
/** Cards for single layers move with the layer. */
function cardAt(part: Part, s: Spot) {
  if (part === 'layer') return { x: Math.min(820, COLS[s.layer] + SIZE + 24), y: s.layer[0] === 'w' ? 150 : 90 };
  if (part === 'up') return { x: COLS[s.up] + SIZE + 24, y: 90 };
  return CARD[part];
}

function Row({ name, share, a, b, id }: { name: string; share: number; a: number; b: number; id: RunId }) {
  return (
    <>
      <b>{name}</b>
      <span className="hd-share" title={`${pct(share)} from the wave branch`}>
        <i style={{ width: `${(1 - share) * 100}%` }} />
        <em>{pct(1 - share)}</em>
        <em>{pct(share)}</em>
      </span>
      {[a, b].map((v, i) => (
        <span key={i} className="hd-like" data-on={id === (i ? 'nospec' : 'nowave') || undefined} data-low={v < 5 || undefined}>
          {num(v, 1)} dB <small>{v < 0 ? 'lost' : v < 5 ? 'badly hurt' : 'still close'}</small>
        </span>
      ))}
    </>
  );
}

/** The size that nearly all values stay under. */
const strong = (a: Float32Array) => Float32Array.from(a, Math.abs).sort()[Math.floor((a.length - 1) * 0.97)] || 1e-6;
export function nameOf(n: string) {
  const branch = ['f4', 'f5', 'F5'].includes(n) ? 'Both branches' : n.toLowerCase()[0] === 'f' ? 'Spectrogram branch' : 'Wave branch';
  return n[0] === n[0].toLowerCase() ? `${branch}, layer ${Number(n[1]) + 1} down` : `${branch}, layer ${6 - Number(n[1])} up`;
}

/** A picture that opens a card. `onClick` gets the place of the pointer as a share, or null from the keyboard. */
function PicButton({ x, y, w, h, label, dim, active, onClick, children }: { x: number; y: number; w: number; h: number; label: string; dim: boolean; active: boolean; onClick: (sx: number | null) => void; children: ReactNode }) {
  const click = (ev: MouseEvent<HTMLButtonElement>) => {
    const b = ev.currentTarget.getBoundingClientRect();
    onClick(ev.detail ? (ev.clientX - b.left) / b.width : null);
  };
  return (
    <At x={x} y={y} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="hd-pic" data-active={active || undefined} style={{ width: w, height: h }} aria-label={label} title={label} onClick={click}>
        {children}
      </button>
    </At>
  );
}

function Heading({ x, y, w, name, say, dim, stack }: { x: number; y: number; w: number; name: string; say?: string; dim: boolean; stack?: boolean }) {
  return (
    <At x={x} y={y} w={w} dim={dim} className="hd-heading" style={stack ? { display: 'grid', gap: 0 } : undefined}>
      <b>{name}</b>
      {say && <span>{say}</span>}
    </At>
  );
}
