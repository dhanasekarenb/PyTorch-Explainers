import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { topK } from '../../engine/math';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, reducedMotion, usePack } from '../../ui';
import { PlayButton, Spectrogram, TimeAxis, Volume, Wave, useSounds, useStopOn, type Clip } from '../tacotron2/sound';
import { CtcCard, Now, StepRow, Strips, bringIn, usual } from '../wav2vec2/kit';
import { ctcText, readScores, turn } from '../wav2vec2/ctc';
import { CLIP_NAMES, LearnCard, Said, clipTitle } from '../wav2letter/digits';
import { letterSign } from '../wav2letter/data';
import { Article } from './Article';
import { DenseCard, FirstCard, LetterCard, RnnCard, SumCard, WAYS, WayCard, clock } from './Cards';
import { at, track, type Dense, type Direction, type Meta, type Way } from './data';
import './ds.css';

type View = { at: 'home' } | { at: 'dense'; name: Dense; row: number } | { at: 'rnn'; way: Direction; row: number } | { at: 'sum'; row: number } | { at: 'letter' } | { at: 'ctc' } | { at: 'way' } | { at: 'learn' } | { at: 'read' };

/* Board, in design pixels */
const W = 1440;
const H = 776;
const TOP = 112;
const PITCH = 29;
const SH = 22;
const TALL = PITCH * 9 + SH;
const midY = (r: number) => TOP + r * PITCH + SH / 2;
const PIC = { x: 20, w: 130 };
const CW = 54;
const FC: Record<Dense, number> = { fc1: 196, fc2: 276, fc3: 356, fc4: 1092 };
const RNN = { w: 236, forward: 474, backward: 740 };
const SUM = 1010;
const SCORE = { x: 1190, w: 230, pitch: TALL / 17 };
const LANE = { x: 24, w: 1392 };

/** The tour opens the number that answers most at the chosen step. */
const STRONGEST = -1;

const TOUR: Array<TourStep & { view: View; way?: Way; read?: boolean; at?: number }> = [
  { view: { at: 'home' }, title: 'Sound to letters, in one network', text: 'DeepSpeech gets a picture of the sound and gives one letter every 20 ms. Its special part is in the middle: it reads the sound in both directions.' },
  { view: { at: 'dense', name: 'fc1', row: STRONGEST }, title: 'Nine frames at once', text: 'The first layer sees the chosen moment with four frames on each side. It multiplies, adds up, and cuts the result to stay between 0 and 20.' },
  { view: { at: 'read' }, read: true, title: 'Two readers', text: 'One reader walks from the start to the end. The other walks from the end to the start. Each carries a memory along.' },
  { view: { at: 'rnn', way: 'forward', row: 2 }, title: 'A step forward', text: 'The new value comes from the new sound and from the memory of the step before. Press play and watch the memory change.' },
  { view: { at: 'rnn', way: 'backward', row: 2 }, title: 'A step backward', text: 'The other reader has its own weights. Its memory comes from the step after. So it already knows how the word ends.' },
  { view: { at: 'sum', row: 2 }, title: 'They meet', text: 'At every step the two are added. Now each step knows the past and the future of the recording.' },
  { view: { at: 'letter' }, title: 'One answer every 20 ms', text: 'The last layer gives every letter a score. Softmax turns the scores into shares. Most steps say blank: nothing new.' },
  { view: { at: 'ctc' }, title: 'Join and drop', text: 'Repeated letters are joined and blanks are dropped. What is left is the text.' },
  { view: { at: 'way' }, way: 'forward', title: 'Without one reader', text: 'We switched one direction off in the trained model. Click through the rows and see what is left of the words.' },
  { view: { at: 'learn' }, title: 'What it learned from', text: 'We trained it here on spoken digits, so it knows only ten words. It does better with voices it knows than with a new one. Try “A mistake” at the top.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('deepspeech/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<Meta> }) {
  const m = model.meta;
  const [id, setId] = useState(m.clips[0].id);
  const { pack, gate } = usePack<unknown>(`deepspeech/${id}`);
  const { sounds, failed, retry } = useSounds([`deepspeech/${id}.wav`]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [way, setWay] = useState<Way | 'both'>('forward');
  const [cue, setCue] = useState<{ n: number; read?: boolean }>({ n: 0 });
  useStopOn(id);
  const clip = useMemo<Clip | null>(() => (sounds ? { id, sound: sounds[0] } : null), [sounds, id]);
  return (
    <NetPage
      title="DeepSpeech Explainer"
      tagline="Learn how a network reads sound in both directions"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setView(step ? step.view : { at: 'home' });
        if (step?.way) setWay(step.way);
        setCue((c) => ({ n: c.n + 1, read: step?.read }));
      }}
      controls={
        <span className="w2-field">
          <Choice label="Recording" value={id} onChange={setId} options={m.clips.map((c) => ({ value: c.id, label: CLIP_NAMES[c.id], title: clipTitle(c) }))} />
          <PlayButton plain clip={clip} name="the recording">
            Play
          </PlayButton>
          <Volume />
          <button type="button" className="w2-open" data-on={view.at === 'way' || undefined} onClick={() => setView(view.at === 'way' ? { at: 'home' } : { at: 'way' })}>
            Switch a direction off
          </button>
          <button type="button" className="w2-open" data-on={view.at === 'learn' || undefined} onClick={() => setView(view.at === 'learn' ? { at: 'home' } : { at: 'learn' })}>
            How it learned
          </button>
        </span>
      }
      article={<Article meta={m} />}
    >
      {pack && clip ? (
        <Board key={id} model={model} pack={pack} clip={clip} view={view} setView={setView} way={way} setWay={setWay} cue={cue} />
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

function Board({ model, pack, clip, view: asked, setView, way, setWay, cue }: { model: Pack<Meta>; pack: Pack<unknown>; clip: Clip; view: View; setView: (v: View) => void; way: Way | 'both'; setWay: (w: Way | 'both') => void; cue: { n: number; read?: boolean } }) {
  const m = model.meta;
  const k = m.clips.find((c) => c.id === clip.id)!;
  const L = m.chars.length;
  const T = k.steps;
  const shownWay = asked.at === 'way' && way !== 'both' ? way : null;
  const read = useMemo(() => readScores(pack.get(shownWay ? `scores.${shownWay}` : 'scores').data, L), [pack, L, shownWay]);
  const table = useMemo(() => turn(read.shares, T, L), [read, T, L]);
  const names = useMemo(() => read.best.map((b) => letterSign(m.chars[b])), [read, m]);
  // Start on a letter in the middle part where the drawn numbers of layer 1 have the most to show.
  const [t, setT] = useState(() => {
    const busy = (i: number) => m.keep.fc1.reduce((a, u) => a + at(pack, 'fc1', i)[u], 0);
    const letters = read.best.map((b, i) => (b > 1 && i > T * 0.3 && i < T * 0.7 ? i : -1)).filter((i) => i >= 0);
    return letters.reduce((a, i) => (busy(i) > busy(a) ? i : a), letters[0] ?? Math.floor(T / 2));
  });
  // How many steps both readers have done; null when they are not walking.
  const [walked, setWalked] = useState<number | null>(null);
  const walk = () => setWalked(reducedMotion() ? null : 0);
  useEffect(() => {
    if (walked === null) return;
    const id = setTimeout(() => setWalked((w) => (w === null || w + 1 >= T ? null : w + 1)), 30);
    return () => clearTimeout(id);
  }, [walked, T]);
  useEffect(() => {
    if (!cue.n) return;
    if (cue.read) walk();
    else setWalked(null);
  }, [cue.n]);
  useEffect(() => {
    if (asked.at === 'read') bringIn('.ds-panel', 20);
  }, [asked]);

  const d = useMemo(() => {
    const rows = (name: string, units: number[]) => units.map((u) => track(pack, name, u));
    const f = rows('forward', m.keep.rnn);
    const b = rows('backward', m.keep.rnn);
    const mel = pack.get('mel');
    return {
      mel: { data: turn(mel.data, T, m.mels), rows: m.mels, cols: T },
      fc1: rows('fc1', m.keep.fc1),
      fc2: rows('fc2', m.keep.fc2),
      fc3: rows('fc3', m.keep.fc3),
      fc4: rows('fc4', m.keep.fc4),
      forward: f,
      backward: b,
      sum: f.map((r, i) => r.map((v, j) => v + b[i][j])),
    };
  }, [pack, m, T]);
  const limits = useMemo(() => Object.fromEntries((['fc1', 'fc2', 'fc3', 'fc4', 'forward', 'backward', 'sum'] as const).map((n) => [n, usual(d[n])])), [d]);

  const view: View = asked.at === 'dense' && asked.row === STRONGEST ? { ...asked, row: topK(m.keep.fc1.map((u) => at(pack, 'fc1', t)[u]), 1)[0].index } : asked;
  const home = view.at === 'home';
  const lit = (p: string) => {
    if (home) return true;
    if (view.at === 'dense') return p === view.name || p === { fc1: 'pic', fc2: 'fc1', fc3: 'fc2', fc4: 'sum' }[view.name];
    if (view.at === 'rnn') return p === view.way || p === 'fc3' || p === `lane-${view.way}` || p === 'panel';
    if (view.at === 'read') return ['forward', 'backward', 'panel', 'lane-forward', 'lane-backward', 'lane'].includes(p);
    if (view.at === 'sum') return ['forward', 'backward', 'panel', 'sum', 'lane-forward', 'lane-backward', 'lane'].includes(p);
    if (view.at === 'letter') return p === 'scores' || p === 'fc4' || p === 'steps';
    if (view.at === 'ctc') return p === 'scores' || p === 'steps';
    if (view.at === 'way') return ['scores', 'steps', 'lane', ...(way === 'both' ? ['forward', 'backward'] : way === 'none' ? [] : [way]), 'panel'].includes(p);
    return false;
  };
  const dim = (p: string) => !lit(p);
  const wire = (a: string, b: string) => (home ? 'idle' : lit(a) && lit(b) ? 'on' : 'off') as 'idle' | 'on' | 'off';
  const back = () => setView({ at: 'home' });
  const dense = (name: Dense, n: number) => (
    <>
      <Label x={FC[name] + CW / 2} y={68} w={78} name={`Layer ${n}`} size="256" dim={dim(name)} />
      <Strips x={FC[name]} y={TOP} w={CW} h={SH} pitch={PITCH} rows={d[name]} limit={limits[name]} names={(r) => `Layer ${n}, number ${m.keep[name][r]}`} dim={dim(name)} active={view.at === 'dense' && view.name === name ? view.row : null} onOpen={(row) => setView({ at: 'dense', name, row })} />
      <Now x={FC[name]} y={TOP} w={CW} h={TALL} at={(t + 0.5) / T} seconds={k.seconds} dim={dim(name)} />
    </>
  );
  // What each reader has seen: up to the chosen step, or as far as it has walked.
  const done = walked === null ? { forward: (t + 1) / T, backward: (T - t) / T } : { forward: walked / T, backward: walked / T };
  const reader = (name: Direction) => {
    const x = RNN[name];
    const seen = done[name] * RNN.w;
    const f = name === 'forward';
    return (
      <>
        <At x={x} y={TOP - 30} w={RNN.w} dim={dim(name)}>
          <div className="ds-dir" data-way={name}>
            {f ? 'Forward →' : '← Backward'}
          </div>
        </At>
        <Strips x={x} y={TOP} w={RNN.w} h={SH} pitch={PITCH} rows={d[name]} limit={limits[name]} names={(r) => `Reading ${name}, number ${m.keep.rnn[r]}`} dim={dim(name)} active={view.at === 'rnn' && view.way === name ? view.row : null} onOpen={(row) => setView({ at: 'rnn', way: name, row })} />
        {seen < RNN.w && <At x={f ? x + seen : x} y={TOP} w={RNN.w - seen} h={TALL} className="ds-cover" />}
        <Now x={x} y={TOP} w={RNN.w} h={TALL} at={f ? done.forward - 0.5 / T : 1 - done.backward + 0.5 / T} seconds={k.seconds} dim={dim(name)} />
      </>
    );
  };
  const text = ctcText(read.best, m.chars, 0, ' ').trim();

  return (
    <Stage width={W} height={H} label="DeepSpeech: a network that reads sound in both directions" onBack={back}>
      <Wires width={W} height={H}>
        {Array.from({ length: 10 }, (_, r) => (
          <g key={r}>
            <Wire d={curve(PIC.x + PIC.w, TOP + TALL / 2, FC.fc1, midY(r))} state={wire('pic', 'fc1')} />
            {[r - 1, r, r + 1].filter((s) => s >= 0 && s < 10).map((s) => (
              <g key={s}>
                <Wire d={curve(FC.fc1 + CW, midY(s), FC.fc2, midY(r))} state={wire('fc1', 'fc2')} />
                <Wire d={curve(FC.fc2 + CW, midY(s), FC.fc3, midY(r))} state={wire('fc2', 'fc3')} />
                <Wire d={curve(FC.fc3 + CW, midY(s), RNN.forward, midY(r))} state={view.at === 'rnn' ? 'on' : wire('fc3', 'panel')} />
                <Wire d={curve(SUM + CW, midY(s), FC.fc4, midY(r))} state={wire('sum', 'fc4')} />
              </g>
            ))}
            <Wire d={`M${RNN.backward + RNN.w} ${midY(r)}H${SUM}`} state={wire('backward', 'sum')} />
            <Wire d={curve(FC.fc4 + CW, midY(r), SCORE.x - 20, TOP + TALL / 2)} state={wire('fc4', 'scores')} />
          </g>
        ))}
        {/* The forward half goes round below to meet the backward half. */}
        <Wire d={`M${RNN.forward + RNN.w / 2} ${TOP + TALL + 4}V${TOP + TALL + 16}H${SUM + CW / 2}V${TOP + TALL + 4}`} state={wire('forward', 'sum')} />
      </Wires>

      {/* Sound */}
      <Label x={PIC.x + PIC.w / 2} y={68} w={140} name="Sound in 40 pitches" size={`${T} frames`} dim={dim('pic')} />
      <At x={PIC.x} y={TOP} dim={dim('pic')}>
        <Spectrogram picture={d.mel} w={PIC.w} h={TALL} to={k.seconds} limit={2.5} label="Loudness in 40 pitch bands, low at the bottom" clip={clip} marks={[{ from: Math.max(0, t - m.side) * 0.02, to: Math.min(T, t + m.side + 1) * 0.02 }]} />
      </At>
      <At x={FC.fc1 - 20} y={14} w={FC.fc3 + CW + 40 - FC.fc1} className="w2-group" dim={!home}>
        One step at a time
        <small>every number looks at all before</small>
      </At>
      {dense('fc1', 1)}
      {dense('fc2', 2)}
      {dense('fc3', 3)}

      {/* Two readers */}
      <At x={RNN.forward - 18} y={TOP - 98} w={RNN.backward + RNN.w - RNN.forward + 36} h={TALL + 106} className="w2-sheet ds-panel" dim={dim('panel')} />
      <At x={RNN.forward} y={22} w={RNN.backward + RNN.w - RNN.forward} className="w2-group" dim={dim('panel')}>
        Layer 4 reads in both directions
        <small>256 numbers of memory each. Faint: not heard yet by this reader</small>
      </At>
      {reader('forward')}
      {reader('backward')}
      <Label x={SUM + CW / 2} y={68} w={78} name="Added" size="256" dim={dim('sum')} />
      <Strips x={SUM} y={TOP} w={CW} h={SH} pitch={PITCH} rows={d.sum} limit={limits.sum} names={(r) => `Both directions added, number ${m.keep.rnn[r]}`} dim={dim('sum')} active={view.at === 'sum' ? view.row : null} onOpen={(row) => setView({ at: 'sum', row })} />
      <Now x={SUM} y={TOP} w={CW} h={TALL} at={(t + 0.5) / T} seconds={k.seconds} dim={dim('sum')} />
      {dense('fc4', 5)}

      {/* Letters */}
      <Label x={SCORE.x + SCORE.w / 2} y={68} w={240} name="Letters" size={`${L} answers × ${T} steps`} dim={dim('scores')} />
      {m.chars.map((c, i) => (
        <At key={c} x={SCORE.x - 18} y={TOP + i * SCORE.pitch} w={14} className="w2-side" style={{ fontSize: 11.5, lineHeight: `${SCORE.pitch}px`, textAlign: 'center' }} dim={dim('scores')}>
          {read.best[t] === i ? <b>{letterSign(c)}</b> : letterSign(c)}
        </At>
      ))}
      <Neuron x={SCORE.x} y={TOP} size={SCORE.w} height={TALL} data={table} rows={L} cols={T} scale="share" limit={1} label="The share of every letter at every step. Open the sum" active={view.at === 'letter'} dim={dim('scores')} onOpen={() => setView({ at: 'letter' })} />
      <Now x={SCORE.x} y={TOP} w={SCORE.w} h={TALL} at={(t + 0.5) / T} seconds={k.seconds} dim={dim('scores')} />

      {/* The time line */}
      <At x={LANE.x} y={450} className="w2-side" dim={dim('steps')}>
        {shownWay ? <b>{WAYS.find((w) => w.id === shownWay)?.name}</b> : `Click a step. ${clock(t)} is chosen`}
      </At>
      <StepRow x={LANE.x} y={472} w={LANE.w} names={names} share={read.share} faint={(i) => read.best[i] === 0} step={t} onStep={(s) => { setWalked(null); setT(s); }} onEnter={() => setView({ at: 'letter' })} label="The best answer every 20 ms" dim={dim('steps')} />
      <At x={LANE.x} y={508} dim={dim('lane-forward')}>
        <div className="ds-dir" data-way="forward" style={{ width: Math.max(4, done.forward * LANE.w), padding: done.forward < 0.2 ? 0 : undefined }}>
          {done.forward > 0.2 && 'the forward reader has heard this →'}
        </div>
      </At>
      <At x={LANE.x + (1 - done.backward) * LANE.w} y={534} dim={dim('lane-backward')}>
        <div className="ds-dir" data-way="backward" style={{ width: Math.max(4, done.backward * LANE.w), padding: done.backward < 0.2 ? 0 : undefined }}>
          {done.backward > 0.2 && '← the backward reader has heard this'}
        </div>
      </At>
      <At x={LANE.x} y={566} dim={dim('lane')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={LANE.w} h={54} label="The recording, wide" clip={clip} />
      </At>
      <Now x={LANE.x} y={566} w={LANE.w} h={54} at={(t + 0.5) / T} seconds={k.seconds} dim={dim('lane')} />
      <At x={LANE.x} y={626} dim={dim('lane')}>
        <Said clip={k} w={LANE.w} text={text} />
        <TimeAxis to={k.seconds} w={LANE.w} />
      </At>
      <At x={LANE.x} y={680} className="w2-text" dim={dim('steps')}>
        {text || 'nothing'}
        {text !== k.said && <span style={{ marginLeft: 16, fontSize: 14, fontWeight: 500 }}>but the voice says: {k.said}</span>}
      </At>
      <At x={LANE.x} y={724} dim={!home && view.at !== 'ctc' && view.at !== 'read'}>
        <span className="w2-field" style={{ flexWrap: 'nowrap', gap: 10 }}>
          <PlayButton clip={clip} name="the recording">
            Play
          </PlayButton>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={walk}>
            Watch both read
          </button>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'ctc' })}>
            Play the CTC rule
          </button>
        </span>
      </At>
      {home && (
        <>
          <Note x={LANE.x + 420} y={720} w={400}>
            At the chosen step the two readers meet. Together they have heard the whole recording.
          </Note>
          <At x={LANE.x + 850} y={730} className="w2-side">
            <Key scale="share" low="0%" high="100%" />
          </At>
        </>
      )}

      {view.at === 'dense' && view.name === 'fc1' && <FirstCard x={FC.fc1 + CW + 20} y={60} m={m} model={model} clip={pack} t={t} row={view.row} onRow={(row) => setView({ ...view, row })} onClose={back} />}
      {view.at === 'dense' && view.name !== 'fc1' && <DenseCard x={view.name === 'fc4' ? FC.fc4 - 620 : FC[view.name] + CW + 20} y={90} m={m} model={model} clip={pack} t={t} name={view.name} row={view.row} onRow={(row) => setView({ ...view, row })} onClose={back} />}
      {view.at === 'rnn' && <RnnCard x={view.way === 'forward' ? RNN.backward - 10 : RNN.backward - 586} y={40} m={m} model={model} clip={pack} t={t} way={view.way} row={view.row} onRow={(row) => setView({ ...view, row })} onWay={(w) => setView({ ...view, way: w })} onT={setT} onClose={back} />}
      {view.at === 'sum' && <SumCard x={SUM + CW + 8} y={150} m={m} clip={pack} t={t} row={view.row} onRow={(row) => setView({ at: 'sum', row })} onClose={back} />}
      {view.at === 'letter' && <LetterCard key={t} x={500} y={90} m={m} model={model} clip={pack} t={t} onT={setT} onClose={back} />}
      {view.at === 'ctc' && <CtcCard x={500} y={90} best={read.best} share={read.share} labels={m.chars} space=" " onStep={setT} onClose={back} stepMs={20} start={Math.max(0, read.best.findIndex((b) => b > 0) - 3)} foot="The blank also keeps double letters apart: e, blank, e is written as ee. An e that only goes on is written once." />}
      {view.at === 'way' && <WayCard x={20} y={90} title="Switch a direction off" foot="We ran the trained model again in PyTorch with that part changed. It was not trained for this. A model trained to read in one direction would do better than this one with a half missing." said={k.said} texts={{ both: k.text, ...k.ways }} ways={WAYS} way={way} onWay={(w) => setWay(w as Way | 'both')} onClose={back} />}
      {view.at === 'learn' && <LearnCard x={440} y={70} r={m.report} params={m.params} name="A small DeepSpeech" onClose={back} />}
    </Stage>
  );
}
