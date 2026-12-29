import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Pixels, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, pct, usePack } from '../../ui';
import { PlayButton, Spectrogram, TimeAxis, Volume, Wave, useSounds, useStopOn, type Clip } from '../tacotron2/sound';
import { CtcCard, Now, Pager, StepRow, Strips, TimeMatrix, bringIn, toMatrix, usual } from '../wav2vec2/kit';
import { ctcText, readScores, turn } from '../wav2vec2/ctc';
import { Thin } from '../wav2vec2/Page';
import { rowsOf } from '../rnnt/data';
import { CLIP_NAMES, LearnCard, Said, clipTitle } from '../wav2letter/digits';
import { letterSign } from '../wav2letter/data';
import { LetterCard, WayCard, clock } from '../deepspeech/Cards';
import { Article } from './Article';
import { BlockCard, FarCard, NearCard, WAYS } from './Cards';
import { ROWS, attention, silu, type Meta } from './data';
import './cf.css';

type View = { at: 'home' } | { at: 'block'; row: number } | { at: 'far' } | { at: 'near'; row: number } | { at: 'letter' } | { at: 'ctc' } | { at: 'way' } | { at: 'learn' } | { at: 'reach' };

/* Board, in design pixels */
const W = 1440;
const H = 776;
const TOP = 134;
const PITCH = 29;
const SH = 22;
const TALL = PITCH * 9 + SH;
const midY = (r: number) => TOP + r * PITCH + SH / 2;
const PIC = { x: 20, w: 118 };
const START = { x: 172, w: 40 };
const FIRST = 240;
const THIN = 24;
const PANEL = 806;
const CW = 56;
const FAR = 244;
const NEARW = 130;
/** Places inside the open block. */
const IN = { ff1: 16, att: 108, conv: 414, ff2: 596, out: 734 };
const SCORE = { x: 1206, w: 214, pitch: TALL / 17 };
const LANE = { x: 24, w: 1392 };

const TOUR: Array<TourStep & { view: View; way?: string; block?: number }> = [
  { view: { at: 'home' }, title: 'Near and far', text: 'In speech, some clues are close together and some are far apart. A Conformer has one tool for each, side by side in every block.' },
  { view: { at: 'block', row: 2 }, title: 'One block, four parts', text: 'Half an MLP, attention, convolution, half an MLP. Each part adds its change to what came in. The model has four such blocks.' },
  { view: { at: 'far' }, title: 'Far: attention', text: 'A step looks at the whole recording and gives every other step a share. Change the head to see that they look at different things.' },
  { view: { at: 'near', row: 2 }, title: 'Near: convolution', text: 'A small window slides along the time and always sees 15 steps. It is good at the shape of a single sound, and it knows what comes first.' },
  { view: { at: 'reach' }, title: 'Both for the same step', text: 'Purple shows where attention looks for the chosen step. The yellow box is all the convolution can see. Click another step in the row of letters.' },
  { view: { at: 'letter' }, title: 'One answer every 20 ms', text: 'After four blocks, a plain layer gives every letter a score. Softmax turns the scores into shares.' },
  { view: { at: 'ctc' }, title: 'Join and drop', text: 'Repeated letters are joined and blanks are dropped. What is left is the text.' },
  { view: { at: 'way' }, way: 'noconv', title: 'Take a part away', text: 'We switched one part off in all blocks. Without convolution no word is left. Without attention the digits stay: such short words need no clues from far away.' },
  { view: { at: 'learn' }, title: 'What it learned from', text: 'We trained it here on spoken digits, so it knows only ten words. It does better with voices it knows than with a new one. Try “A mistake” at the top.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('conformer/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<Meta> }) {
  const m = model.meta;
  const [id, setId] = useState(m.clips[0].id);
  const { pack, gate } = usePack<unknown>(`conformer/${id}`);
  const { sounds, failed, retry } = useSounds([`conformer/${id}.wav`]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [way, setWay] = useState('noconv');
  useStopOn(id);
  const clip = useMemo<Clip | null>(() => (sounds ? { id, sound: sounds[0] } : null), [sounds, id]);
  return (
    <NetPage
      title="Conformer Explainer"
      tagline="Learn how a block hears near and far at the same time"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setView(step ? step.view : { at: 'home' });
        if (step?.way) setWay(step.way);
      }}
      controls={
        <span className="w2-field">
          <Choice label="Recording" value={id} onChange={setId} options={m.clips.map((c) => ({ value: c.id, label: CLIP_NAMES[c.id], title: clipTitle(c) }))} />
          <PlayButton plain clip={clip} name="the recording">
            Play
          </PlayButton>
          <Volume />
          <button type="button" className="w2-open" data-on={view.at === 'way' || undefined} onClick={() => setView(view.at === 'way' ? { at: 'home' } : { at: 'way' })}>
            Take a part away
          </button>
          <button type="button" className="w2-open" data-on={view.at === 'learn' || undefined} onClick={() => setView(view.at === 'learn' ? { at: 'home' } : { at: 'learn' })}>
            How it learned
          </button>
        </span>
      }
      article={<Article meta={m} />}
    >
      {pack && clip ? (
        <Board key={id} model={model} pack={pack} clip={clip} view={view} setView={setView} way={way} setWay={setWay} />
      ) : failed ? (
        <div className="xp-message" role="alert">
          <p>The recording did not load. Check your connection.</p>
          <button type="button" className="xp-btn" onClick={retry}>
            Try again
          </button>
        </div>
      ) : (
        (gate ?? <p className="xp-message">Loading the recording…</p>)
      )}
    </NetPage>
  );
}

function Board({ model, pack, clip, view, setView, way, setWay }: { model: Pack<Meta>; pack: Pack<unknown>; clip: Clip; view: View; setView: (v: View) => void; way: string; setWay: (w: string) => void }) {
  const m = model.meta;
  const k = m.clips.find((c) => c.id === clip.id)!;
  const L = m.chars.length;
  const T = k.steps;
  const shownWay = view.at === 'way' && way !== 'all' ? way : null;
  const read = useMemo(() => readScores(pack.get(shownWay ? `scores.${shownWay}` : 'scores').data, L), [pack, L, shownWay]);
  const table = useMemo(() => turn(read.shares, T, L), [read, T, L]);
  const names = useMemo(() => read.best.map((b) => letterSign(m.chars[b])), [read, m]);
  const [t, setT] = useState(() => {
    const letters = read.best.map((b, i) => (b > 1 ? i : -1)).filter((i) => i >= 0);
    return letters.reduce((a, i) => (Math.abs(i - T * 0.45) < Math.abs(a - T * 0.45) ? i : a), letters[0] ?? Math.floor(T / 2));
  });
  const [block, setBlock] = useState(1);
  const [head, setHead] = useState(0);
  const [col, setCol] = useState(t);

  const d = useMemo(() => {
    const mel = pack.get('mel');
    const blocks = (n: string) => Array.from({ length: m.layers }, (_, i) => rowsOf(pack.get(n), i));
    return { mel: { data: turn(mel.data, T, m.mels), rows: m.mels, cols: T }, start: rowsOf(pack.get('start')), ff1: blocks('ff1'), conv: blocks('conv'), ff2: blocks('ff2'), out: blocks('out'), deep: blocks('even').map((b) => b.map((r) => r.map(silu))) };
  }, [pack, m, T]);
  const limits = useMemo(() => ({ start: usual(d.start), ff1: d.ff1.map((b) => usual(b)), deep: d.deep.map((b) => usual(b)), ff2: d.ff2.map((b) => usual(b)), out: d.out.map((b) => usual(b)) }), [d]);
  const map = useMemo(() => attention(m, pack, block, head), [m, pack, block, head]);
  const limit = useMemo(() => usual([map.shares], 0.985), [map]);
  const shares = map.shares.subarray(t * T, (t + 1) * T);
  useEffect(() => {
    let best = 0;
    for (let j = 1; j < T; j++) if (map.shares[t * T + j] > map.shares[t * T + best]) best = j;
    setCol(best);
  }, [map, t, T]);
  useEffect(() => {
    if (view.at === 'reach') bringIn('.w2-matrix', 40);
  }, [view]);

  const home = view.at === 'home';
  const near: Record<string, string[]> = { block: ['panel', 'ff1', 'att', 'conv', 'ff2', 'out'], far: ['panel', 'att', 'far'], near: ['panel', 'conv', 'near'], reach: ['panel', 'att', 'conv', 'far', 'near', 'steps', 'lane'], letter: ['scores', 'steps'], ctc: ['scores', 'steps'], way: ['scores', 'steps', 'lane'], learn: [] };
  const lit = (p: string) => home || near[view.at].includes(p);
  const dim = (p: string) => !lit(p);
  const wire = (...p: string[]) => (home ? 'idle' : p.every(lit) ? 'on' : 'off') as 'idle' | 'on' | 'off';
  const back = () => setView({ at: 'home' });
  const px = FIRST + block * THIN;
  const thinX = (i: number) => (i < block ? FIRST + i * THIN : px + PANEL + 10 + (i - block - 1) * THIN);
  const at = (p: keyof typeof IN) => px + IN[p];
  const half = (m.kernel - 1) / 2;
  const window = [Math.max(0, t - half) / T, Math.min(T, t + half + 1) / T];
  const within = shares.reduce((a, v, i) => a + (Math.abs(i - t) <= half ? v : 0), 0);
  const text = ctcText(read.best, m.chars, 0, ' ').trim();
  const endX = px + PANEL + 10 + (m.layers - 1 - block) * THIN;
  const part = (p: keyof typeof IN, w: number, name: string, small: string) => (
    <At x={at(p) - 14} y={TOP - 40} w={w + 28} className="cf-part" dim={dim(p)}>
      {name}
      <small>{small}</small>
    </At>
  );

  return (
    <Stage width={W} height={H} label="Conformer: attention for far, convolution for near" onBack={back}>
      <Wires width={W} height={H}>
        {Array.from({ length: ROWS }, (_, r) => (
          <g key={r}>
            <Wire d={curve(PIC.x + PIC.w, TOP + TALL / 2, START.x, midY(r))} state={wire('net')} />
            <Wire d={`M${START.x + START.w} ${midY(r)}H${FIRST}`} state={wire('net')} />
            <Wire d={curve(endX - 4, midY(r), SCORE.x - 20, TOP + TALL / 2)} state={wire('net', 'scores')} />
          </g>
        ))}
      </Wires>

      {/* Sound */}
      <Label x={PIC.x + PIC.w / 2} y={90} w={140} name="Sound in 40 pitches" size={`${T} frames`} dim={dim('net')} />
      <At x={PIC.x} y={TOP} dim={dim('net')}>
        <Spectrogram picture={d.mel} w={PIC.w} h={TALL} to={k.seconds} limit={2.5} label="Loudness in 40 pitch bands, low at the bottom" clip={clip} />
      </At>
      <Label x={START.x + START.w / 2} y={90} w={60} name="Steps" size={`${m.hidden}`} dim={dim('net')} />
      <Strips x={START.x} y={TOP} w={START.w} h={SH} pitch={PITCH} rows={d.start} limit={limits.start} names={(r) => `Before block 1, number ${m.dims[r]}`} dim={dim('net')} />

      {/* Blocks */}
      {d.out.map((rows, i) => (i === block ? null : <Thin key={i} x={thinX(i)} y={TOP} w={THIN - 8} h={TALL} rows={rows} limit={limits.out[i]} n={i + 1} dim={dim('net')} onOpen={() => { setBlock(i); toMatrix(); }} />))}
      <At x={px} y={TOP - 104} w={PANEL} h={TALL + 134} className="w2-sheet" dim={dim('panel')} />
      <Wires width={W} height={H}>
        {Array.from({ length: ROWS }, (_, r) => (
          <g key={r}>
            <Wire d={curve(at('ff1') + CW, midY(r), at('att') - 2, TOP + FAR / 2)} state={wire('ff1', 'att')} />
            <Wire d={curve(at('att') + FAR + 2, TOP + FAR / 2, at('conv'), midY(r))} state={wire('att', 'conv')} />
            {[r - 1, r, r + 1].filter((s) => s >= 0 && s < ROWS).map((s) => (
              <g key={s}>
                <Wire d={curve(at('conv') + NEARW, midY(s), at('ff2'), midY(r))} state={wire('conv', 'ff2')} />
                <Wire d={curve(at('ff2') + CW, midY(s), at('out'), midY(r))} state={wire('ff2', 'out')} />
              </g>
            ))}
          </g>
        ))}
        {/* The way around every part: changes are added to it. */}
        <Wire d={`M${px + 6} ${TOP + TALL + 16}H${px + PANEL - 8}`} state={wire('ff1')} color="var(--soft)" width={2} />
        {(['ff1', 'att', 'conv', 'ff2'] as const).map((p) => {
          const c = at(p) + { ff1: CW, att: FAR, conv: NEARW, ff2: CW }[p] / 2;
          return <Wire key={p} d={`M${c} ${TOP + TALL + 1}V${TOP + TALL + 16}`} state={wire(p)} color="var(--soft)" width={2} />;
        })}
      </Wires>
      <At x={px + 16} y={TOP - 96} w={260} className="w2-group" style={{ textAlign: 'left' }} dim={dim('panel')}>
        Block {block + 1} of {m.layers}
        <small>four parts, each adds its change</small>
      </At>
      {part('ff1', CW, '½ MLP', 'one step')}
      <Strips x={at('ff1')} y={TOP} w={CW} h={SH} pitch={PITCH} rows={d.ff1[block]} limit={limits.ff1[block]} names={(r) => `What the first MLP adds to number ${m.dims[r]}`} dim={dim('ff1')} onOpen={(row) => setView({ at: 'block', row })} />
      <At x={at('att')} y={TOP - 40} w={FAR} className="cf-part" dim={dim('att')}>
        Far: attention
        <small>each row is a step, it looks at all steps</small>
      </At>
      <At x={at('att') + 56} y={TOP + FAR + 6} dim={dim('att')}>
        <Pager name="Head" value={head} count={m.heads} onChange={setHead} />
      </At>
      <At x={at('att')} y={TOP} w={FAR} h={FAR} dim={dim('att')}>
        <TimeMatrix nav data={map.shares} rows={T} size={FAR} row={t} col={col} limit={limit} label={`Who listens to whom in block ${block + 1}, head ${head + 1}. ${clock(t)} gives ${pct(shares[col])} to ${clock(col)}. Arrow keys move, Enter opens the sum.`} onPick={(r, c) => { setT(r); setTimeout(() => setCol(c)); }} onEnter={() => setView({ at: 'far' })} />
      </At>
      {part('conv', NEARW, 'Near: convolution', `window of ${m.kernel} steps`)}
      <Strips x={at('conv')} y={TOP} w={NEARW} h={SH} pitch={PITCH} rows={d.deep[block]} limit={limits.deep[block]} names={(r) => `Convolution, channel ${m.chans[block][r]}`} dim={dim('conv')} active={view.at === 'near' ? view.row : null} onOpen={(row) => setView({ at: 'near', row })} />
      <At x={at('conv') + window[0] * NEARW} y={TOP} w={(window[1] - window[0]) * NEARW} h={TALL} className="cf-near" dim={dim('conv')} />
      {part('ff2', CW, '½ MLP', 'one step')}
      <Strips x={at('ff2')} y={TOP} w={CW} h={SH} pitch={PITCH} rows={d.ff2[block]} limit={limits.ff2[block]} names={(r) => `What the second MLP adds to number ${m.dims[r]}`} dim={dim('ff2')} onOpen={(row) => setView({ at: 'block', row })} />
      {part('out', CW, 'Goes on', 'layer norm')}
      <Strips x={at('out')} y={TOP} w={CW} h={SH} pitch={PITCH} rows={d.out[block]} limit={limits.out[block]} names={(r) => `After block ${block + 1}, number ${m.dims[r]}`} dim={dim('out')} active={view.at === 'block' ? view.row : null} onOpen={(row) => setView({ at: 'block', row })} />
      <Now x={at('out')} y={TOP} w={CW} h={TALL} at={(t + 0.5) / T} seconds={k.seconds} dim={dim('out')} />

      {/* Letters */}
      <Label x={SCORE.x + SCORE.w / 2} y={90} w={220} name="Letters" size={`${L} answers × ${T} steps`} dim={dim('scores')} />
      {m.chars.map((c, i) => (
        <At key={c} x={SCORE.x - 18} y={TOP + i * SCORE.pitch} w={14} className="w2-side" style={{ fontSize: 11.5, lineHeight: `${SCORE.pitch}px`, textAlign: 'center' }} dim={dim('scores')}>
          {read.best[t] === i ? <b>{letterSign(c)}</b> : letterSign(c)}
        </At>
      ))}
      <Neuron x={SCORE.x} y={TOP} size={SCORE.w} height={TALL} data={table} rows={L} cols={T} scale="share" limit={1} label="The share of every letter at every step. Open the sum" active={view.at === 'letter'} dim={dim('scores')} onOpen={() => setView({ at: 'letter' })} />
      <Now x={SCORE.x} y={TOP} w={SCORE.w} h={TALL} at={(t + 0.5) / T} seconds={k.seconds} dim={dim('scores')} />

      {/* The time line */}
      <At x={LANE.x} y={466} className="w2-side" dim={dim('steps')}>
        {shownWay ? <b>{WAYS.find((w) => w.id === shownWay)?.name}</b> : `Click a step. ${clock(t)} is chosen`}
      </At>
      <StepRow x={LANE.x} y={488} w={LANE.w} names={names} share={read.share} faint={(i) => read.best[i] === 0} step={t} onStep={setT} onEnter={() => setView({ at: 'letter' })} label="The best answer every 20 ms" dim={dim('steps')} />
      <At x={LANE.x} y={526} w={LANE.w} dim={dim('far')}>
        <span className="cf-key">
          <i /> Far: block {block + 1}, head {head + 1} shares its attention over all steps. {pct(within)} of it stays inside the window of the convolution
        </span>
      </At>
      <At x={LANE.x} y={548} w={LANE.w} h={24} className="cf-far" dim={dim('far')}>
        <Pixels data={shares} rows={1} cols={T} scale="share" limit={Math.max(...shares)} />
      </At>
      <At x={LANE.x} y={580} dim={dim('lane')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={LANE.w} h={50} label="The recording, wide" clip={clip} />
      </At>
      <At x={LANE.x + window[0] * LANE.w} y={544} w={(window[1] - window[0]) * LANE.w} h={88} className="cf-near" dim={dim('near')} />
      <At x={LANE.x} y={636} dim={dim('lane')}>
        <Said clip={k} w={LANE.w} text={text} />
        <TimeAxis to={k.seconds} w={LANE.w} />
      </At>
      <At x={LANE.x} y={688} className="w2-text" dim={dim('steps')}>
        {text || 'nothing'}
        {text !== k.said && <span style={{ marginLeft: 16, fontSize: 14, fontWeight: 500 }}>but the voice says: {k.said}</span>}
      </At>
      <At x={LANE.x} y={728} dim={!home && view.at !== 'ctc'}>
        <span className="w2-field" style={{ flexWrap: 'nowrap', gap: 10 }}>
          <PlayButton clip={clip} name="the recording">
            Play
          </PlayButton>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'far' })}>
            Attention sum
          </button>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'near', row: 2 })}>
            Convolution sum
          </button>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'ctc' })}>
            Play the CTC rule
          </button>
        </span>
      </At>
      {home && (
        <>
          <Note x={LANE.x + 520} y={726} w={330}>
            The box is the window of the convolution at the chosen step. It never sees more than that at once.
          </Note>
          <At x={LANE.x + 880} y={736} className="w2-side">
            <Key scale="share" low="0%" high="more" />
          </At>
        </>
      )}

      {view.at === 'block' && <BlockCard x={at('att') + 30} y={70} m={m} model={model} clip={pack} block={block} t={t} r={view.row} onRow={(row) => setView({ at: 'block', row })} onClose={back} />}
      {view.at === 'far' && <FarCard x={at('conv') - 30} y={80} m={m} clip={pack} block={block} t={t} head={head} col={col} map={map} onHead={setHead} onT={setT} onCol={setCol} onClose={back} />}
      {view.at === 'near' && <NearCard x={at('ff2') - 30} y={40} m={m} model={model} clip={pack} block={block} t={t} r={view.row} onRow={(row) => setView({ at: 'near', row })} onClose={back} />}
      {view.at === 'letter' && <LetterCard key={t} x={560} y={90} m={m} model={model} clip={pack} t={t} onT={setT} onClose={back} />}
      {view.at === 'ctc' && <CtcCard x={560} y={90} best={read.best} share={read.share} labels={m.chars} space=" " onStep={setT} onClose={back} stepMs={20} start={Math.max(0, read.best.findIndex((b) => b > 0) - 3)} foot="The blank also keeps double letters apart: e, blank, e is written as ee. An e that only goes on is written once." />}
      {view.at === 'way' && <WayCard x={440} y={70} title="Take a part away" foot="We ran the trained model again in PyTorch with that part changed in all four blocks. It was not trained for this, so it shows what this model leans on." said={k.said} texts={{ all: k.text, ...k.ways }} ways={WAYS.map((w) => ({ ...w, why: `${w.why} On ${m.tested} other strings each: ${pct(1 - m.tests[w.id][0])} of words right for known voices, ${pct(1 - m.tests[w.id][1])} for the new voice.` }))} way={way} onWay={setWay} onClose={back} />}
      {view.at === 'learn' && <LearnCard x={440} y={70} r={m.report} params={m.params} name="A small Conformer" onClose={back} />}
    </Stage>
  );
}
