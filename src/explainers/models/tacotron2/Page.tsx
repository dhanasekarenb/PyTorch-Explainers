import { useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, ribbon, type Cell, type TourStep } from '../../net';
import { Choice, Key, maxAbs, pct, reducedMotion, usePack } from '../../ui';
import { Article } from './Article';
import { CARD, PartCard, type Part, type Spot } from './Cards';
import { BANDS, buildRun, loud, reading, turned, type ModelMeta, type Run, type RunId } from './data';
import { PlayButton, Spectrogram, TimeAxis, Volume, Wave, Pieces, position, stop, usePlaying, useSounds, useStopOn, type Clip, type Picture } from './sound';
import { Chart } from './sound/kit';
import './taco.css';

/* Board, in design pixels */
const W = 1440;
const H = 772;
const TOP = 74;
const TALL = 400;
const PANEL = { first: 64, pitch: 73, w: 58 };
const NAMES = ['letter code', 'conv 1', 'conv 2', 'conv 3', 'LSTM both ways'];
const ATT = { x: 478, w: 116 };
const CTX = { x: 654, y: 160, w: 24, h: 230 };
const MEM = { x: 724, y: 160, w: 24, h: 230 };
const FRAME = { x: 800, y: 318, w: 18, h: 120 };
const PIC = { x: 880, w: 540 };
const ROW = { walk: 46, walkH: 160, stop: 232, stopH: 30, draft: 290, draftH: 100, fix: 414, fixH: 15, final: 502, finalH: 100, wave: 618, waveH: 50, axis: 671, read: 695 };
const LOOP = { y: 566, h: 104, last: 418, pre: 470, ask: 612 };

export const showLetter = (c: string) => (c === ' ' ? '␣' : c);
export const letterName = (c: string) => (c === ' ' ? 'space' : c === '.' ? 'full stop' : c === '?' ? 'question mark' : c);

const RUNS: Array<{ value: RunId; label: string }> = [
  { value: 'normal', label: 'Normal' },
  { value: 'again', label: 'Same text, new dice' },
  { value: 'lost', label: 'Forgets what it has read' },
];

const TOUR: Array<TourStep & { part: Part | null; run?: RunId }> = [
  { part: null, title: 'Letters in, a picture of sound out', text: 'Tacotron2 reads the sentence on the left and draws a spectrogram on the right. It draws one thin frame at a time: 80 numbers for about 12 thousandths of a second. The marked column is the frame being made now.' },
  { part: 'conv', title: 'Each letter hears its neighbours', text: 'Every letter starts as 512 learned numbers. Three layers mix in the letters beside it, because an “a” does not sound the same in every word. Ten of the 512 numbers are drawn.' },
  { part: 'codes', title: 'Reading both ways', text: 'An LSTM then reads the sentence forwards and another reads it backwards. Now the code of each letter knows about the whole sentence.' },
  { part: 'attention', title: 'Which letter now?', left: true, text: 'For every frame, the model shares 100% of its attention over the letters. Purple bars show the shares. Press Play in the strip above and watch the bars walk down the sentence.' },
  { part: 'context', title: 'What it takes along', text: 'The letter codes are mixed by those shares. A letter with 80% of the attention gives 80% of the mix.' },
  { part: 'dh', title: 'A memory of the speech so far', left: true, text: 'A large LSTM combines the mix with what it has already said. It is what keeps the voice smooth from one frame to the next.' },
  { part: 'frame', title: 'One new frame', left: true, text: 'The memory and the mix become 80 numbers, one per pitch band. That is the new column of the picture. A deeper blue is louder.' },
  { part: 'stop', title: 'Am I done?', left: true, text: 'With every frame the model also gives a chance that the sentence is over. It stays near 0 while it speaks. The first time it passes one half, the model stops.' },
  { part: 'prenet', title: 'The frame goes back in', text: 'The new frame is the start of the next one. On its way back, half of the helper numbers are switched off by chance. This stops the model from only copying its last frame, and it makes every reading a little different.' },
  { part: 'final', title: 'A second look', left: true, text: 'When all frames are there, five more layers look at the whole picture and correct the first draft. Then WaveRNN turns the picture into a wave you can hear.' },
  { part: 'attention', run: 'lost', title: 'Now break it', left: true, text: 'Here the attention is no longer told which letters it has already read. It keeps going back to the first letters and never finishes. This run was stopped by us.' },
];

export default function Page() {
  const { pack, gate } = usePack<ModelMeta>('tacotron2/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<ModelMeta> }) {
  const m = model.meta;
  const [id, setId] = useState(m.sentences[0].id);
  const [runId, setRunId] = useState<RunId>('normal');
  const [part, setPart] = useState<Part | null>(null);
  const [frame, setFrame] = useState(44);
  const sentence = m.sentences.find((s) => s.id === id)!;
  const { pack, gate } = usePack<{ frames: number; total: number }>(`tacotron2/${id}-${runId}`);
  const { sounds, failed, retry } = useSounds([`tacotron2/${id}-${runId}.wav`]);
  const built = useMemo(() => pack && { run: buildRun(model, pack, runId === 'lost'), key: `${id}-${runId}`, sentence, runId }, [pack]); // eslint-disable-line react-hooks/exhaustive-deps
  // Keep the last picture until the next one is there, so the board does not jump.
  const last = useRef<typeof built>(null);
  if (built) last.current = built;
  const shown = last.current;
  const clip: Clip | null = useMemo(() => (sounds ? { id: `${id}-${runId}`, sound: sounds[0] } : null), [sounds]); // eslint-disable-line react-hooks/exhaustive-deps
  useStopOn(`${id}-${runId}`);

  // While the sound plays, the board shows the frame that is heard.
  const playing = usePlaying();
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => {
      const p = position();
      if (p !== null) setFrame(Math.floor((p * m.rate) / m.hop));
    }, reducedMotion() ? 250 : 60);
    return () => clearInterval(t);
  }, [playing, m]);

  const controls = (
    <>
      <label className="tc-field">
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
      <Choice label="Reading" value={runId} onChange={setRunId} options={RUNS} />
      {failed && (
        <button type="button" className="xp-btn" onClick={retry}>
          The sound did not load. Try again
        </button>
      )}
    </>
  );
  return (
    <NetPage
      title="Tacotron2 Explainer"
      tagline="Watch a network read letters and draw speech"
      kind="recorded"
      controls={controls}
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setPart(step?.part ?? null);
        setRunId(step?.run ?? 'normal');
        stop();
      }}
      article={<Article meta={m} />}
    >
      {shown ? <Board model={model} run={shown.run} sentence={shown.sentence} runId={shown.runId} clip={clip} part={part} setPart={setPart} frame={Math.max(0, Math.min(shown.run.T - 1, frame))} setFrame={setFrame} /> : gate}
    </NetPage>
  );
}

/** A picture over time. A click picks the frame under the pointer and opens the card. */
function TimeButton({ y, h, label, dim, active, onFrame, children }: { y: number; h: number; label: string; dim: boolean; active: boolean; onFrame: (share: number | null) => void; children: ReactNode }) {
  const click = (ev: MouseEvent<HTMLButtonElement>) => {
    const b = ev.currentTarget.getBoundingClientRect();
    // A key press has no place on the picture.
    onFrame(ev.detail ? (ev.clientX - b.left) / b.width : null);
  };
  return (
    <At x={PIC.x} y={y} dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} className="tc-time" data-active={active || undefined} style={{ width: PIC.w, height: h }} aria-label={label} title={label} onClick={click}>
        {children}
      </button>
    </At>
  );
}

/** What stays bright with each card open. */
type Zone = 'letters' | 'l0' | 'l1' | 'l2' | 'l3' | 'l4' | 'att' | 'ctx' | 'mem' | 'frame' | 'last' | 'pre' | 'ask' | 'walk' | 'stop' | 'draft' | 'fix' | 'final' | 'wave';
const LIT: Record<Part, Zone[]> = {
  letter: ['letters', 'l0'],
  conv: ['letters', 'l0', 'l1', 'l2', 'l3'],
  codes: ['letters', 'l3', 'l4'],
  attention: ['letters', 'l4', 'att', 'ask', 'walk'],
  context: ['letters', 'l4', 'att', 'ctx'],
  dh: ['ctx', 'mem', 'ask'],
  ah: ['ctx', 'pre', 'ask'],
  frame: ['ctx', 'mem', 'frame', 'draft'],
  stop: ['ctx', 'mem', 'stop'],
  prenet: ['frame', 'last', 'pre', 'draft'],
  fix: ['draft', 'fix', 'final'],
  final: ['draft', 'fix', 'final'],
  wave: ['final', 'wave'],
};

function Board({ model, run, sentence, runId, clip, part, setPart, frame: t, setFrame }: { model: Pack<ModelMeta>; run: Run; sentence: { letters: string[]; text: string; runs: Array<{ id: RunId; total: number; stopped: boolean }> }; runId: RunId; clip: Clip | null; part: Part | null; setPart: (p: Part | null) => void; frame: number; setFrame: (t: number) => void }) {
  const m = model.meta;
  const { T, L } = run;
  const seconds = (T * m.hop) / m.rate;
  const rp = Math.min(20, TALL / L);
  const rowY = (j: number) => TOP + (j + 0.5) * rp;
  const [spot, setSpot] = useState<Spot>({ letter: null, layer: 1, channel: 0, unit: 0, band: 20, fix: 4 });
  const [over, setOver] = useState<number | null>(null);
  const hover = useRef<Cell>({ row: 0, col: 0 });
  const pick = (s: Partial<Spot>) => setSpot((o) => ({ ...o, ...s }));
  const now = Array.from(run.alpha.subarray(t * L, t * L + L));
  const letter = Math.min(L - 1, spot.letter ?? run.top[t]);
  const lit = (z: Zone) => !part || LIT[part].includes(z);
  const wire = (...z: Zone[]) => (part ? (z.every(lit) ? 'on' : 'off') : 'idle');
  const open = (p: Part, s: Partial<Spot> = {}) => {
    pick(s);
    setPart(p);
  };
  const row = runInfo(sentence.runs, runId);

  const look = useMemo(() => {
    const image = (a: Float32Array): Picture => ({ data: turned(a.map(loud), T, BANDS), rows: BANDS, cols: T });
    // The first letter belongs on top, so the rows are turned upside down for a picture that starts at the bottom.
    const walk = new Float32Array(T * L);
    for (let f = 0; f < T; f++) for (let j = 0; j < L; j++) walk[(L - 1 - j) * T + f] = run.alpha[f * L + j];
    return {
      draft: image(run.draft),
      final: image(run.final),
      walk: { data: walk, rows: L, cols: T } as Picture,
      panels: [run.emb, ...run.enc.map((e) => e.out)].map((a) => turned(a, 10, L)),
      read: reading(run).map((r) => ({ text: showLetter(sentence.letters[r.letter]), name: letterName(sentence.letters[r.letter]), from: (r.from * m.hop) / m.rate, to: (r.to * m.hop) / m.rate })),
    };
  }, [run]); // eslint-disable-line react-hooks/exhaustive-deps
  const limits = useMemo(() => [...look.panels, run.shownCodes].map((a) => maxAbs(a) * 0.8), [look, run]);
  const units = useMemo(() => {
    const of = (which: 'ah' | 'dh') => Float32Array.from(run.cells[which].c, Math.tanh);
    return { ah: of('ah'), dh: of('dh') };
  }, [run]);
  const strip = useMemo(() => ({ now: Float32Array.from({ length: BANDS }, (_, b) => loud(run.draft[t * BANDS + BANDS - 1 - b])), last: Float32Array.from({ length: BANDS }, (_, b) => (t ? loud(run.draft[(t - 1) * BANDS + BANDS - 1 - b]) : 0)) }), [run, t]);
  const helpers = useMemo(() => Float32Array.from({ length: 256 }, (_, i) => (run.heads(t, i) ? run.pre[t * 256 + i] * 2 : 0)), [run, t]);
  const helperTop = useMemo(() => maxAbs(run.pre) * 1.2, [run]);
  const mark = [{ from: (t * m.hop) / m.rate, to: ((t + 1) * m.hop) / m.rate }];
  const xNow = PIC.x + ((t + 0.5) / T) * PIC.w;
  const inTime = { w: PIC.w, to: seconds };
  const toFrame = (p: Part) => (share: number | null) => {
    if (share !== null) {
      stop();
      setFrame(Math.min(T - 1, Math.floor(share * T)));
    }
    setPart(p);
  };
  const cy = (box: { y: number; h: number }) => box.y + box.h / 2;

  // On a narrow screen the board scrolls: when the tour goes home, go back to the start.
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!part) root.current?.querySelector('.nx-stage')?.scrollTo({ left: 0, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [part]);

  const column = (key: 'ctx' | 'mem' | 'ask', box: { x: number; y: number; w: number; h: number }, data: Float32Array, limit: number, name: string, p: Part, on: (r: number) => Partial<Spot>, selected: number) => (
    <Neuron
      x={box.x}
      y={box.y}
      size={box.w}
      height={box.h}
      data={data}
      rows={10}
      cols={1}
      limit={limit}
      label={`${name}. Open the maths`}
      dim={!lit(key)}
      active={part === p}
      window={part === p ? { row: selected, col: 0 } : undefined}
      onCell={(c) => (hover.current = c)}
      onOpen={() => open(p, on(hover.current.row))}
    />
  );
  return (
    <div className="tc" ref={root}>
      <Stage width={W} height={H} label="Tacotron2, from letters to sound" onBack={() => setPart(null)}>
        <Wires width={W} height={H}>
          {sentence.letters.map((_, j) => (
            <g key={j}>
              {[0, 1, 2, 3, 4].map((i) => (
                <Wire key={i} d={`M${i ? PANEL.first + (i - 1) * PANEL.pitch + PANEL.w : 44} ${rowY(j)}H${PANEL.first + i * PANEL.pitch}`} state={wire(i ? (`l${i - 1}` as Zone) : 'letters', `l${i}` as Zone)} />
              ))}
              <Wire d={`M${PANEL.first + 4 * PANEL.pitch + PANEL.w} ${rowY(j)}H${ATT.x}`} state={wire('l4', 'att')} />
              {/* The width of each band is the real share */}
              <path className="tc-flow" data-off={!(lit('att') && lit('ctx')) || undefined} d={ribbon(ATT.x + ATT.w + 4, rowY(j) - (now[j] * 20) / 2, Math.max(0.4, now[j] * 20), CTX.x, cy(CTX) - 10 + now.slice(0, j).reduce((a, v) => a + v * 20, 0), Math.max(0.3, now[j] * 20))} />
            </g>
          ))}
          <Wire d={`M${CTX.x + CTX.w} ${cy(CTX)}H${MEM.x}`} state={wire('ctx', 'mem')} width={2.5} />
          <Wire d={curve(MEM.x + MEM.w, cy(MEM), FRAME.x, cy(FRAME))} state={wire('mem', 'frame')} width={2.5} />
          <Wire d={curve(MEM.x + MEM.w, cy(MEM), PIC.x, ROW.stop + ROW.stopH / 2)} state={wire('mem', 'stop')} width={2.5} />
          <Wire d={curve(FRAME.x + FRAME.w, cy(FRAME), PIC.x, ROW.draft + ROW.draftH / 2)} state={wire('frame', 'draft')} width={2.5} />
          {/* The loop: the new frame goes back in */}
          <Wire d={`M${FRAME.x + FRAME.w / 2} ${FRAME.y + FRAME.h + 22}V${LOOP.y + LOOP.h + 14}q0 12 -12 12H${LOOP.last + 21}q-12 0 -12 -12V${LOOP.y + LOOP.h}`} state={part === 'prenet' || !part ? 'on' : wire('frame', 'last')} width={2.5} flow />
          <Wire d={`M${LOOP.last + 18} ${LOOP.y + LOOP.h / 2}H${LOOP.pre}`} state={wire('last', 'pre')} width={2.5} />
          <Wire d={`M${LOOP.pre + LOOP.h} ${LOOP.y + LOOP.h / 2}H${LOOP.ask}`} state={wire('pre', 'ask')} width={2.5} />
          <Wire d={`M${LOOP.ask + 12} ${LOOP.y}V${TOP + TALL + 30}q0 -12 -12 -12H${ATT.x + ATT.w / 2 + 12}q-12 0 -12 -12V${TOP + L * rp + 4}`} state={wire('ask', 'att')} width={2.5} />
          <Wire d={curve(LOOP.ask + 24, LOOP.y + 30, MEM.x + 12, MEM.y + MEM.h + 20)} state={wire('ask', 'mem')} width={2.5} />
          {[
            [ROW.draft + ROW.draftH, ROW.fix, 'draft', 'fix'],
            [ROW.fix + 4 * 17 - 2, ROW.final, 'fix', 'final'],
            [ROW.final + ROW.finalH, ROW.wave, 'final', 'wave'],
          ].map(([a, b, p, q]) => (
            <Wire key={String(p)} d={`M${PIC.x + PIC.w / 2} ${a}V${b}`} state={wire(p as Zone, q as Zone)} width={2.5} />
          ))}
        </Wires>

        {/* Letters */}
        <Label x={32} y={28} w={64} name="letters" size={`${L}`} dim={!lit('letters')} />
        {sentence.letters.map((c, j) => (
          <At key={j} x={18} y={TOP + j * rp} w={28} h={rp} dim={!lit('letters')} className="tc-letter">
            <button type="button" data-nav="" tabIndex={-1} data-on={run.top[t] === j || undefined} data-open={(part === 'letter' && letter === j) || undefined} style={{ height: rp }} aria-label={`Letter ${j + 1}, ${letterName(c)}, has ${pct(now[j])} of the attention`} onClick={() => open('letter', { letter: j, channel: 0 })} onPointerEnter={() => setOver(j)} onPointerLeave={() => setOver(null)}>
              {showLetter(c)}
            </button>
          </At>
        ))}
        {[...look.panels, run.shownCodes].map((data, i) => (
          <div key={i}>
            <Label x={PANEL.first + i * PANEL.pitch + PANEL.w / 2} y={28} w={76} name={NAMES[i]} size={i === 4 ? undefined : `10 of 512`} dim={!lit(`l${i}` as Zone)} />
            <Neuron
              x={PANEL.first + i * PANEL.pitch}
              y={TOP}
              size={PANEL.w}
              height={L * rp}
              data={data}
              rows={L}
              cols={10}
              limit={limits[i]}
              label={`${NAMES[i]}: one row per letter. Open the maths`}
              dim={!lit(`l${i}` as Zone)}
              active={part === 'conv' ? spot.layer === i : part === 'codes' ? i === 4 : part === 'letter' && i === 0}
              window={part === 'conv' && spot.layer === i ? { row: letter, col: spot.channel } : part === 'letter' && i === 0 ? { row: letter, col: 0, w: 10 } : part === 'codes' && i === 4 ? { row: letter, col: spot.channel } : undefined}
              onCell={(c) => (hover.current = c)}
              onOpen={() => open(i === 0 ? 'letter' : i === 4 ? 'codes' : 'conv', { letter: hover.current.row, channel: hover.current.col, layer: i })}
            />
          </div>
        ))}

        {/* Attention now */}
        <Label x={ATT.x + ATT.w / 2} y={28} w={130} name="attention now" size="shares of 100%" dim={!lit('att')} />
        {now.map((v, j) => (
          <At key={j} x={ATT.x} y={TOP + j * rp} w={ATT.w} h={rp} dim={!lit('att')} className="tc-share">
            <button type="button" data-nav="" tabIndex={-1} data-open={(part === 'attention' && letter === j) || undefined} data-over={over === j || undefined} style={{ height: rp }} aria-label={`${letterName(sentence.letters[j])}: ${pct(v)}. Open the maths`} onClick={() => open('attention', { letter: j })}>
              <i style={{ transform: `scaleX(${v})` }} />
              {v >= 0.03 && <span>{Math.round(v * 100)}%</span>}
            </button>
          </At>
        ))}

        <Label x={CTX.x + 12} y={116} w={70} name="mix" size="10 of 512" dim={!lit('ctx')} />
        {column('ctx', CTX, run.contexts.subarray(t * 10, t * 10 + 10), limits[4], 'The mix of letter codes', 'context', (r) => ({ channel: r }), spot.channel)}
        <Label x={MEM.x + 12} y={116} w={84} name="speech LSTM" size="10 of 1024" dim={!lit('mem')} />
        {column('mem', MEM, units.dh.subarray(t * 10, t * 10 + 10), 1, 'The memory of the speech so far', 'dh', (r) => ({ unit: r }), spot.unit)}
        <Label x={FRAME.x + 9} y={284} w={70} name="new frame" size="80" dim={!lit('frame')} />
        <Neuron x={FRAME.x} y={FRAME.y} size={FRAME.w} height={FRAME.h} data={strip.now} rows={BANDS} cols={1} limit={1} label="The new frame: 80 pitch bands. Open the maths" dim={!lit('frame')} active={part === 'frame'} window={part === 'frame' ? { row: BANDS - 1 - spot.band, col: 0 } : undefined} onCell={(c) => (hover.current = c)} onOpen={() => open('frame', { band: BANDS - 1 - hover.current.row })} />

        {/* The way back */}
        <Label x={LOOP.last + 9} y={LOOP.y - 36} w={76} name="last frame" size={t ? undefined : 'none yet'} dim={!lit('last')} />
        <Neuron x={LOOP.last} y={LOOP.y} size={18} height={LOOP.h} data={strip.last} rows={BANDS} cols={1} limit={1} label="The last frame, on its way back in" dim={!lit('last')} />
        <Label x={LOOP.pre + 52} y={LOOP.y - 36} w={130} name="helper layers" size="256, half switched off" dim={!lit('pre')} />
        <Neuron x={LOOP.pre} y={LOOP.y} size={LOOP.h} data={helpers} rows={16} cols={16} limit={helperTop} label="256 helper numbers, about half switched off by chance. Open the maths" dim={!lit('pre')} active={part === 'prenet'} onOpen={() => open('prenet')} />
        <Label x={LOOP.ask + 62} y={LOOP.y + 36} w={70} name="question LSTM" size="10 of 1024" dim={!lit('ask')} />
        {column('ask', { x: LOOP.ask, y: LOOP.y, w: 24, h: LOOP.h }, units.ah.subarray(t * 10, t * 10 + 10), 1, 'The memory that asks for a letter', 'ah', (r) => ({ unit: r }), spot.unit)}

        {/* Pictures over time */}
        <Heading y={ROW.walk - 20} dim={!lit('walk')} name="Attention over time" say="Each column is one frame. Each row is a letter, the first on top." />
        <TimeButton y={ROW.walk} h={ROW.walkH} label="Attention over time. Open this frame" dim={!lit('walk')} active={part === 'attention'} onFrame={(s) => (pick({ letter: null }), toFrame('attention')(s))}>
          <Spectrogram picture={look.walk} h={ROW.walkH} scale="share" label="Attention over time" marks={mark} {...inTime} />
        </TimeButton>
        <Heading y={ROW.stop - 20} dim={!lit('stop')} name="Chance to stop" />
        <TimeButton y={ROW.stop} h={ROW.stopH} label={`Chance to stop: ${pct(run.stop[t])}. Open the maths`} dim={!lit('stop')} active={part === 'stop'} onFrame={toFrame('stop')}>
          <Chart series={[{ data: run.stop, color: 'var(--share)' }]} w={PIC.w} h={ROW.stopH} low={0} high={1} at={t} label="Chance to stop at each frame" />
        </TimeButton>
        <Heading y={ROW.draft - 20} dim={!lit('draft')} name="First draft" />
        <TimeButton y={ROW.draft} h={ROW.draftH} label="First draft of the spectrogram. Open this frame" dim={!lit('draft')} active={part === 'frame'} onFrame={toFrame('frame')}>
          <Spectrogram picture={look.draft} h={ROW.draftH} label="First draft" marks={mark} {...inTime} />
          <span className="tc-later" style={{ left: `${((t + 1) / T) * 100}%` }} />
        </TimeButton>
        <Heading y={ROW.fix - 19} dim={!lit('fix')} name="Four layers look for corrections, a fifth writes them" />
        {run.post.slice(0, 4).map((p, i) => (
          <TimeButton key={i} y={ROW.fix + i * 17} h={ROW.fixH} label={`Correcting layer ${i + 1}: ten of its 512 rows. Open the maths`} dim={!lit('fix')} active={part === 'fix' && spot.fix === i} onFrame={(s) => (pick({ fix: i, channel: 0 }), toFrame('fix')(s))}>
            <Spectrogram picture={{ data: p.out, rows: 10, cols: T }} h={ROW.fixH} label={`Layer ${i + 1}`} {...inTime} />
          </TimeButton>
        ))}
        <Heading y={ROW.final - 19} dim={!lit('final')} name="Final spectrogram" />
        <TimeButton y={ROW.final} h={ROW.finalH} label="Final spectrogram. Open the correction" dim={!lit('final')} active={part === 'final'} onFrame={toFrame('final')}>
          <Spectrogram picture={look.final} h={ROW.finalH} label="Final spectrogram" marks={mark} {...inTime} />
        </TimeButton>
        <At x={PIC.x - 58} y={ROW.wave + 6} w={52} className="tc-side" dim={!lit('wave')}>
          <PlayButton clip={clip} name="the sentence" small />
        </At>
        <TimeButton y={ROW.wave} h={ROW.waveH} label="The sound wave, made by WaveRNN. Open" dim={!lit('wave')} active={part === 'wave'} onFrame={toFrame('wave')}>
          {clip && <Wave data={clip.sound.channels[0]} rate={m.rate} h={ROW.waveH} label="Sound wave" marks={mark} {...inTime} />}
        </TimeButton>
        <At x={PIC.x} y={ROW.axis} dim={!!part && !lit('wave')}>
          <TimeAxis {...inTime} />
        </At>
        <At x={PIC.x} y={ROW.read} dim={!!part && !lit('walk') && !lit('wave')}>
          <Pieces label="The letter with the most attention, over time" pieces={look.read} clip={clip} h={22} atLeast={0.2} {...inTime} />
        </At>
        <At x={PIC.x - 58} y={ROW.read + 3} w={52} className="tc-side" dim={!!part && !lit('walk') && !lit('wave')}>
          letter
        </At>

        {/* Bottom left */}
        <At x={18} y={512} w={372} className="tc-say" dim={!!part && !['attention', 'stop', 'prenet'].includes(part)}>
          <p>
            Frame <b>{t + 1}</b> of {T}, reading “<b>{showLetter(sentence.letters[run.top[t]])}</b>” most ({pct(now[run.top[t]])}).
          </p>
          <label>
            <span>Frame</span>
            <input
              type="range"
              min={0}
              max={T - 1}
              value={t}
              aria-label="Frame"
              aria-valuetext={`Frame ${t + 1} of ${T}`}
              onChange={(ev) => {
                stop();
                pick({ letter: null });
                setFrame(Number(ev.target.value));
              }}
            />
          </label>
          <p className="tc-verdict">{verdict(runId, row, sentence.runs, m.limit, T)}</p>
          <div className="tc-keys">
            <span>
              Numbers <Key />
            </span>
            <span>
              Shares <Key scale="share" />
            </span>
            <span>
              Loudness: a deeper blue is louder
            </span>
          </div>
        </At>
        {!part && (
          <Note x={PIC.x - 78} y={ROW.draft + 156} w={64} align="right">
            {t === 0 ? 'the first frame' : 'back into the loop'}
          </Note>
        )}
        {lit('walk') && !part && (
          <Wires width={W} height={H} over>
            <path className="tc-now" d={`M${xNow} ${ROW.walk - 4}V${ROW.wave + ROW.waveH + 2}`} />
          </Wires>
        )}

        {part && <PartCard part={part} model={model} run={run} letters={sentence.letters} t={t} spot={{ ...spot, letter }} pick={pick} clip={clip} setFrame={setFrame} onClose={() => setPart(null)} at={CARD[part]} />}
      </Stage>
    </div>
  );
}

function Heading({ y, name, say, dim }: { y: number; name: string; say?: string; dim: boolean }) {
  return (
    <At x={PIC.x} y={y} w={PIC.w} dim={dim} className="tc-heading">
      <b>{name}</b>
      {say && <span>{say}</span>}
    </At>
  );
}

const runInfo = <R extends { id: RunId }>(runs: R[], id: RunId) => runs.find((r) => r.id === id)!;
function verdict(id: RunId, row: { total: number; stopped: boolean }, runs: Array<{ id: RunId; total: number }>, limit: number, shown: number) {
  const normal = runInfo(runs, 'normal').total;
  if (id === 'normal') return `It stopped by itself after ${row.total} frames.`;
  if (id === 'again') return `Other helper numbers were switched off, so it took ${row.total} frames instead of ${normal}. Listen: the reading is a little different.`;
  return row.stopped ? `It stopped after ${row.total} frames instead of ${normal}.` : `The normal reading takes ${normal} frames. This one had not stopped after ${limit}, so we stopped it. The first ${shown} are shown.`;
}
