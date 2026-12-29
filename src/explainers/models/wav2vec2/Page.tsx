import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, pct, usePack } from '../../ui';
import { Pieces, PlayButton, TimeAxis, Volume, Wave, useSounds, useStopOn, type Clip } from '../tacotron2/sound';
import { Article } from './Article';
import { AttentionCard, BlockCard, ConvCard, HideCard, LetterCard, StartCard, seconds } from './Cards';
import { ctcText, readScores, stretches, turn } from './ctc';
import { ROWS, buildFront, headShares, type Meta } from './data';
import { CtcCard, Now, Pager, StepRow, Strips, TimeMatrix, squeeze, toMatrix, usual } from './kit';

type View = { at: 'home' } | { at: 'conv'; layer: number; row: number } | { at: 'start'; row: number } | { at: 'attention' } | { at: 'block'; row: number } | { at: 'letters' } | { at: 'ctc' } | { at: 'hide' };

/* Board, in design pixels */
const W = 1440;
const H = 776;
const TOP = 104;
const PITCH = 41;
const SH = 28;
const TALL = PITCH * 9 + SH;
const midY = (r: number) => TOP + r * PITCH + SH / 2;
const SOUND = { x: 20, y: 252, w: 112, h: 74 };
const convX = (i: number) => 172 + i * 58;
const CW = 42;
const START = 598;
const BLOCKS = 664;
const PANEL = 326;
const THIN = 22;
const SCORE = { x: 1282, w: 138, pitch: 13.7 };
const LANE = { x: 24, w: 1392 };

const TOUR: Array<TourStep & { view: View; block?: number }> = [
  { view: { at: 'home' }, title: 'From sound to letters', text: 'A recording goes in on the left and letters come out on the right. Every strip is the whole recording, with time from left to right. Press the play button and a marker moves over all of them.' },
  { view: { at: 'conv', layer: 0, row: 4 }, title: 'It reads the raw sound', text: 'Many speech models get a picture of the pitches. This one gets the plain wave: 16,000 numbers a second. A window of 10 samples slides along, multiplies by learned weights and adds up.' },
  { view: { at: 'conv', layer: 3, row: 2 }, left: true, title: 'Seven layers, shorter and shorter', text: 'Every layer makes the rows shorter. After seven layers one step stands for 20 ms, and has heard 25 ms of sound. There are 169 steps left of 54,400 samples.' },
  { view: { at: 'start', row: 3 }, title: 'What and where', text: 'Each step becomes a list of 768 numbers. Something is added that says where the step is, worked out from the steps around it.' },
  { view: { at: 'attention' }, title: 'Moments look at each other', text: 'One step is too short to know a word. In attention, each moment takes news from others. The bright line shows a head that looks close by. Use the arrows to see other heads.' },
  { view: { at: 'block', row: 2 }, title: 'Twelve blocks', text: 'A block adds the news from attention, then the work of an MLP. Twelve blocks do this one after the other. Click a thin column to open that block.' },
  { view: { at: 'letters' }, title: 'A letter every 20 ms', text: 'At every step the model gives a share to 26 letters, the apostrophe, the space and the blank. The blank means: nothing new.' },
  { view: { at: 'ctc' }, title: 'Join and drop', text: 'Fifty answers a second are far too many letters. So letters that repeat are joined, and blanks are dropped. What is left is the text.' },
  { view: { at: 'home' }, title: 'How it learned', text: 'First it heard 960 hours of speech without any text. Parts were hidden, and it had to pick the right sound for each gap out of several. Only then did it learn letters, from recordings with text.' },
  { view: { at: 'hide' }, title: 'Hide a part yourself', text: 'Move the silence along. Often the model still writes the right word, because the sound around the gap is enough. Sometimes it guesses another word.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('wav2vec2/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<Meta> }) {
  const m = model.meta;
  const [id, setId] = useState(m.clips[0].id);
  const { pack, gate } = usePack<{ best: number[] }>(`wav2vec2/${id}`);
  const { sounds, failed, retry } = useSounds([`wav2vec2/${id}.wav`]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [block, setBlock] = useState(m.open);
  useStopOn(id);
  const clip = useMemo<Clip | null>(() => (sounds ? { id, sound: sounds[0] } : null), [sounds, id]);
  return (
    <NetPage
      title="Wav2Vec2 Explainer"
      tagline="Learn how raw sound becomes letters"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setBlock(m.open);
      }}
      controls={
        <span className="w2-field">
          <Choice label="Recording" value={id} onChange={setId} options={m.clips.map((c, i) => ({ value: c.id, label: ['I had that curiosity', 'I really was afraid'][i], title: c.words }))} />
          <PlayButton plain clip={clip} name="the recording">
            Play
          </PlayButton>
          <Volume />
          <button type="button" className="w2-open" data-on={view.at === 'hide' || undefined} onClick={() => setView(view.at === 'hide' ? { at: 'home' } : { at: 'hide' })}>
            Silence a moment
          </button>
        </span>
      }
      article={<Article meta={m} />}
    >
      {pack && clip ? (
        <Board key={id} model={model} pack={pack} clip={clip} view={view} setView={setView} block={block} setBlock={setBlock} />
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

function Board({ model, pack, clip, view, setView, block, setBlock }: { model: Pack<Meta>; pack: Pack<{ best: number[] }>; clip: Clip; view: View; setView: (v: View) => void; block: number; setBlock: (b: number) => void }) {
  const m = model.meta;
  const sound = clip.sound.channels[0];
  const f = useMemo(() => buildFront(model, pack), [model, pack]);
  const T = f.steps;
  const L = m.labels.length;
  const read = useMemo(() => readScores(pack.get('logits').data, L), [pack, L]);
  const letters = useMemo(() => read.best.map((b) => (b === 0 ? '·' : m.labels[b] === '|' ? '␣' : m.labels[b])), [read, m.labels]);
  const text = ctcText(read.best, m.labels);
  const pieces = useMemo(() => stretches(read.best).map((s) => ({ text: m.labels[s.label] === '|' ? '␣' : m.labels[s.label], name: m.labels[s.label] === '|' ? 'space' : undefined, from: (s.from * m.hop) / m.rate, to: (s.to * m.hop) / m.rate, dim: m.labels[s.label] === '|' })), [read, m]);
  const [step, setStep] = useState(() => read.best.findIndex((b, i) => i > 60 && b > 1));
  const [head, setHead] = useState(2);
  const [col, setCol] = useState(step);
  const [quiet, setQuiet] = useState(clip.id === 'voices' ? 18 : 28);
  const detailed = block === m.open;
  const heads = useMemo(() => headShares(pack, head, T), [pack, head, T]);
  const shares = detailed ? heads.shares : pack.get(`b${block}.share`).data;
  const table = useMemo(() => turn(read.shares, T, L), [read, T, L]);
  // The best place this moment looks at, until another is picked.
  useEffect(() => {
    let k = 0;
    for (let j = 1; j < T; j++) if (shares[step * T + j] > shares[step * T + k]) k = j;
    setCol(k);
  }, [step, shares, T]);
  const limits = useMemo(() => ({ conv: f.conv.map((c) => usual(c)), start: usual(f.start), blocks: f.blocks.map((b) => usual(b.out)), share: usual([shares], 0.995) }), [f, shares]);

  const home = view.at === 'home';
  const near: Record<string, string[]> = { conv: ['sound'], start: ['conv6'], attention: ['panel'], block: ['panel'], letters: ['scores', 'lane'], ctc: ['lane'], hide: ['sound', 'lane'] };
  const lit = (part: string) => home || near[view.at]?.includes(part) || (view.at === 'conv' && (part === `conv${view.layer}` || (view.layer > 0 && part === `conv${view.layer - 1}`))) || (view.at === 'start' && part === 'start');
  const dim = (part: string) => !lit(part);
  const back = () => setView({ at: 'home' });
  const blockX = (b: number) => BLOCKS + b * THIN + (b > block ? PANEL - THIN + 6 : 0);
  const panelX = blockX(block);
  const outX = panelX + PANEL - 52;
  const share = (step + 0.5) / T;
  const now = (x: number, w: number, part: string, y = TOP, h = TALL) => <Now x={x} y={y} w={w} h={h} at={share} timeline={clip.id} seconds={m.seconds} dim={dim(part)} />;
  const width = (n: number) => n.toLocaleString('en');
  const time = seconds((step * m.hop) / m.rate);
  const state = (part: string) => (home ? 'idle' : lit(part) ? 'on' : 'off');

  return (
    <Stage width={W} height={H} label="Wav2Vec2, from raw sound to letters" onBack={back}>
      <Wires width={W} height={H}>
        {Array.from({ length: ROWS }, (_, r) => (
          <g key={r}>
            <Wire d={curve(SOUND.x + SOUND.w, SOUND.y + SOUND.h / 2, convX(0), midY(r))} state={view.at === 'conv' && view.layer === 0 ? (view.row === r ? 'on' : 'off') : home ? 'idle' : 'off'} flow={view.at === 'conv' && view.layer === 0 && view.row === r} />
            {[1, 2, 3, 4, 5, 6].map((i) =>
              Array.from({ length: ROWS }, (_, q) => <Wire key={`${i}-${q}`} d={curve(convX(i - 1) + CW, midY(q), convX(i), midY(r))} state={view.at === 'conv' && view.layer === i ? (view.row === r ? 'on' : 'off') : home ? 'idle' : 'off'} />),
            )}
            {Array.from({ length: ROWS }, (_, q) => (
              <Wire key={q} d={curve(convX(6) + CW, midY(q), START, midY(r))} state={view.at === 'start' ? (view.row === r ? 'on' : 'off') : home ? 'idle' : 'off'} />
            ))}
            <Wire d={`M${START + CW} ${midY(r)}H${BLOCKS}`} state={home ? 'idle' : 'off'} width={2} />
            <Wire d={curve(blockX(11) + (block === 11 ? PANEL : THIN - 4), midY(r), SCORE.x - 18, TOP + 14 + r * 41)} state={state('scores') === 'on' ? 'on' : home ? 'idle' : 'off'} />
          </g>
        ))}
        {/* The picked moment falls from the scores into the lane below. */}
        <Wire d={`M${SCORE.x + SCORE.w * share} ${TOP + L * SCORE.pitch}C${SCORE.x + SCORE.w * share} ${TOP + 470} ${LANE.x + LANE.w * share} 520 ${LANE.x + LANE.w * share} 612`} state={home || view.at === 'letters' ? 'on' : 'off'} color="color-mix(in srgb, var(--share) 55%, transparent)" />
      </Wires>

      {/* Headings */}
      <Label x={SOUND.x + SOUND.w / 2} y={SOUND.y - 44} w={130} name="Raw sound" size={`${width(sound.length)} samples`} dim={dim('sound')} />
      <At x={convX(0)} y={18} w={convX(6) + CW - convX(0)} className="w2-group" dim={!home && view.at !== 'conv'}>
        Seven convolutions
        <small>10 of {m.width} channels each, shorter every time</small>
      </At>
      {m.lengths.map((n, i) => (
        <Label key={i} x={convX(i) + CW / 2} y={66} w={58} name={`${i + 1}`} size={width(n)} strong={view.at === 'conv' && view.layer === i} dim={dim(`conv${i}`)} />
      ))}
      <Label x={START + CW / 2} y={48} w={78} name="What and where" size="768" dim={dim('start')} />
      <At x={BLOCKS} y={18} w={PANEL + 11 * THIN + 6} className="w2-group" dim={!home && !lit('panel')}>
        Twelve Transformer blocks
        <small>768 numbers for each of {T} steps. Click a column to open it.</small>
      </At>
      <At x={SCORE.x - 26} y={18} w={170} className="w2-group" dim={dim('scores')}>
        Letter shares
        <small>29 answers at every step</small>
      </At>

      {/* Sound and convolutions */}
      <At x={SOUND.x} y={SOUND.y} dim={dim('sound')}>
        <Wave data={sound} rate={m.rate} w={SOUND.w} h={SOUND.h} label={`The recording: ${m.clips.find((c) => c.id === clip.id)!.words}`} clip={clip} />
      </At>
      <At x={SOUND.x + 24} y={SOUND.y + SOUND.h + 10} dim={dim('sound')}>
        <PlayButton clip={clip} name="the recording">
          Play
        </PlayButton>
      </At>
      {f.conv.map((rows, i) => (
        <div key={i}>
          <Strips x={convX(i)} y={TOP} w={CW} h={SH} pitch={PITCH} rows={rows} limit={limits.conv[i]} names={(r) => `Convolution ${i + 1}, channel ${m.channels[i][r]}`} dim={dim(`conv${i}`)} only={view.at === 'conv' && view.layer === i ? view.row : null} active={view.at === 'conv' && view.layer === i ? view.row : null} onOpen={(r) => setView({ at: 'conv', layer: i, row: r })} />
          {now(convX(i), CW, `conv${i}`)}
        </div>
      ))}
      <Strips x={START} y={TOP} w={CW} h={SH} pitch={PITCH} rows={f.start} limit={limits.start} names={(r) => `Before block 1, number ${m.dims[r]}`} dim={dim('start')} active={view.at === 'start' ? view.row : null} onOpen={(r) => setView({ at: 'start', row: r })} />
      {now(START, CW, 'start')}

      {/* Blocks */}
      {f.blocks.map((b, i) =>
        i === block ? null : (
          <div key={i}>
            <Thin x={blockX(i)} rows={b.out} limit={limits.blocks[i]} n={i + 1} dim={!home} onOpen={() => { setBlock(i); toMatrix(); }} />
          </div>
        ),
      )}
      <At x={panelX} y={82} w={PANEL} h={TALL + 40} className="w2-sheet" dim={dim('panel')} />
      <Label x={panelX + 44} y={90} w={80} name={`Block ${block + 1}`} strong dim={dim('panel')} />
      <At x={panelX + 104} y={87} dim={dim('panel')} className="w2-side">
        {detailed ? <Pager name="Head" value={head} count={12} onChange={setHead} /> : 'average of its 12 heads'}
      </At>
      <At x={panelX + 14} y={122} dim={dim('panel')}>
        <TimeMatrix
          nav
          data={shares}
          rows={T}
          size={238}
          row={step}
          col={col}
          limit={limits.share}
          label={`Who listens to which moment in block ${block + 1}. ${time} takes ${pct(shares[step * T + col])} from ${seconds((col * m.hop) / m.rate)}. Arrow keys move, Enter ${detailed ? 'opens the sum' : `opens block ${m.open + 1}, where the sum was saved`}.`}
          onPick={(r, c) => {
            setStep(r);
            setTimeout(() => setCol(c));
          }}
          onEnter={() => {
            setBlock(m.open);
            setView({ at: 'attention' });
          }}
        />
      </At>
      <At x={panelX + 14} y={366} w={242} className="w2-side" dim={dim('panel')}>
        Rows listen, columns are heard. <b>{time}</b> takes <b>{pct(shares[step * T + col])}</b> from <b>{seconds((col * m.hop) / m.rate)}</b>.{!detailed && ` The heads one by one are saved for block ${m.open + 1}.`}
      </At>
      <At x={panelX + 14} y={440} dim={dim('panel')}>
        <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => { setBlock(m.open); setView({ at: 'attention' }); }}>
          Attention sum
        </button>
      </At>
      <At x={panelX + 132} y={440} dim={dim('panel')}>
        <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'block', row: 2 })}>
          Add and MLP
        </button>
      </At>
      <Strips x={outX} y={TOP} w={CW} h={SH} pitch={PITCH} rows={f.blocks[block].out} limit={limits.blocks[block]} names={(r) => `After block ${block + 1}, number ${m.dims[r]}`} dim={dim('panel')} active={view.at === 'block' ? view.row : null} onOpen={(r) => setView({ at: 'block', row: r })} />
      {now(outX, CW, 'panel')}

      {/* Letter shares */}
      {m.labels.map((l, i) => (
        <At key={l} x={SCORE.x - 18} y={TOP + i * SCORE.pitch} w={14} className="w2-side" style={{ fontSize: 11, lineHeight: `${SCORE.pitch}px`, textAlign: 'center' }} dim={dim('scores')}>
          {read.best[step] === i ? <b>{i ? (l === '|' ? '␣' : l) : '·'}</b> : i ? (l === '|' ? '␣' : l) : '·'}
        </At>
      ))}
      <Neuron x={SCORE.x} y={TOP} size={SCORE.w} height={L * SCORE.pitch} data={table} rows={L} cols={T} scale="share" limit={1} label="The share of every letter at every step. Open the sum" active={view.at === 'letters'} dim={dim('scores')} onOpen={() => setView({ at: 'letters' })} />
      {now(SCORE.x, SCORE.w, 'scores', TOP, L * SCORE.pitch)}

      {/* The recording again, wide, with what was read under it */}
      <At x={LANE.x} y={536} dim={dim('lane')}>
        <Wave data={sound} rate={m.rate} w={LANE.w} h={48} label="The recording, wide" clip={clip} />
        <TimeAxis to={m.seconds} w={LANE.w} />
      </At>
      <Now x={LANE.x} y={536} w={LANE.w} h={48} at={share} seconds={m.seconds} dim={dim('lane')} />
      <StepRow x={LANE.x} y={612} w={LANE.w} names={letters} share={read.share} faint={(i) => read.best[i] === 0} step={step} onStep={setStep} onEnter={() => setView({ at: 'letters' })} label="The best answer every 20 ms" dim={dim('lane')} />
      <At x={LANE.x} y={644} dim={dim('lane')}>
        <Pieces pieces={pieces} clip={clip} to={m.seconds} w={LANE.w} h={26} label="Letters after joining and dropping. A click plays the moment" />
      </At>
      <At x={LANE.x} y={684} className="w2-text" dim={dim('lane')}>
        {text}
      </At>
      <At x={LANE.x} y={724} dim={!home && view.at !== 'ctc'}>
        <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'ctc' })}>
          Play the CTC rule
        </button>
      </At>
      {home && (
        <Note x={LANE.x + 158} y={722} w={600}>
          Top row: the best answer every 20 ms, a dot is a blank. Below it: repeats joined and blanks dropped. Click a letter to hear it.
        </Note>
      )}
      <At x={LANE.x + 790} y={728} className="w2-side" dim={!home}>
        <Key /> <Key scale="share" low="0%" high="100%" />
      </At>

      {view.at === 'conv' && <ConvCard x={view.layer < 4 ? convX(view.layer) + 70 : convX(view.layer - 1) - 590} y={64} model={model} clip={pack} front={f} sound={sound} layer={view.layer} row={view.row} step={step} onRow={(row) => setView({ ...view, row })} onClose={back} />}
      {view.at === 'start' && <StartCard x={START + 66} y={110} model={model} front={f} row={view.row} step={step} onRow={(row) => setView({ at: 'start', row })} onClose={back} />}
      {view.at === 'attention' && <AttentionCard x={panelX - 590} y={76} clip={pack} meta={m} head={head} onHead={setHead} map={heads} step={step} col={col} onPick={(q, k) => { setStep(q); setTimeout(() => setCol(k)); }} letters={letters} onClose={back} />}
      {view.at === 'block' && <BlockCard x={panelX - 540} y={110} model={model} front={f} block={block} row={view.row} step={step} onRow={(row) => setView({ at: 'block', row })} onClose={back} />}
      {view.at === 'letters' && <LetterCard key={step} x={670} y={100} model={model} clip={pack} step={step} onStep={setStep} onClose={back} />}
      {view.at === 'ctc' && <CtcCard x={430} y={120} best={read.best} share={read.share} labels={m.labels} onStep={setStep} onClose={back} stepMs={20} start={24} />}
      {view.at === 'hide' && <HideCard x={170} y={110} meta={m} clip={clip} at={quiet} onAt={setQuiet} normal={text} onClose={back} />}
    </Stage>
  );
}

/** A closed block: ten of its numbers, thin. */
export function Thin({ x, rows, limit, n, dim, onOpen, y = TOP, w = THIN - 5, h = TALL }: { x: number; rows: Float32Array[]; limit: number; n: number; dim?: boolean; onOpen: () => void; y?: number; w?: number; h?: number }) {
  const small = useMemo(() => {
    const cols = 40;
    const out = new Float32Array(rows.length * cols);
    rows.forEach((r, i) => out.set(squeeze(r, cols), i * cols));
    return out;
  }, [rows]);
  return (
    <>
      <Label x={x + w / 2} y={y - 20} w={22} name={`${n}`} dim={dim} />
      <Neuron x={x} y={y} size={w} height={h} data={small} rows={rows.length} cols={40} limit={limit} label={`Block ${n}. Open it`} dim={dim} onOpen={onOpen} />
    </>
  );
}
