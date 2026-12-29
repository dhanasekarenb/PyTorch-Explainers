import { Fragment, useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, usePack } from '../../ui';
import { PlayButton, TimeAxis, Volume, Wave, useSounds, useStopOn, type Clip } from '../tacotron2/sound';
import { CtcCard, StepRow, Strips, bringIn, usual } from '../wav2vec2/kit';
import { ctcText, readScores, turn } from '../wav2vec2/ctc';
import { Article } from './Article';
import { ConvCard, LetterCard, NearCard, ViewCard } from './Cards';
import { CLIP_NAMES, LearnCard, Said, clipTitle } from './digits';
import { LAST, ROWS, cut, letterSign, level, raw, reach, type Meta } from './data';

type View = { at: 'home' } | { at: 'conv'; layer: number; row: number } | { at: 'view'; layer: number } | { at: 'letter' } | { at: 'ctc' } | { at: 'near' } | { at: 'learn' } | { at: 'cone' };

/* Board, in design pixels */
const W = 1440;
const H = 776;
const TOP = 104;
const PITCH = 29;
const SH = 22;
const TALL = PITCH * 9 + SH;
const midY = (r: number) => TOP + r * PITCH + SH / 2;
const CW = 58;
const colX = (l: number) => 132 + l * 80;
const SCORE = { x: 1046, w: 374, pitch: TALL / 17 };
const LANE = { x: 24, w: 1392 };
const CONE = 468;
const BAR = 11;

const TOUR: Array<TourStep & { view: View; near?: number }> = [
  { view: { at: 'home' }, title: 'Only windows', text: 'This model turns sound into letters with convolutions only. Each layer slides small windows over the layer before. There is no memory and no attention.' },
  { view: { at: 'conv', layer: 0, row: 3 }, title: 'The first window', text: 'It covers 250 samples of raw sound, about 16 ms. Multiply by the weights, add up, and drop what is below 0. Then the window moves on.' },
  { view: { at: 'conv', layer: 4, row: 2 }, title: 'Windows on windows', text: 'Layer 5 does not see the sound. It sees 7 moments of layer 4, and each of those has already heard a longer stretch.' },
  { view: { at: 'cone' }, title: 'So the view grows', text: 'Follow one letter back. The yellow part in every layer is what it depends on. It gets wider towards the sound, like a funnel.' },
  { view: { at: 'view', layer: 11 }, title: 'Almost two seconds', text: 'Every layer adds to the view. Click through the layers to see the sum. In the end one letter has heard 1.95 seconds.' },
  { view: { at: 'letter' }, title: 'One answer every 20 ms', text: 'At each step all letters get a score, and softmax turns the scores into shares. Most steps say blank: nothing new.' },
  { view: { at: 'ctc' }, title: 'Join and drop', text: 'Repeated letters are joined and blanks are dropped. What is left is the text.' },
  { view: { at: 'near' }, near: 1, title: 'Does it use its view?', text: 'We let every step hear only a short piece around it. Click through the lengths and see when the words come back.' },
  { view: { at: 'learn' }, title: 'What it learned from', text: 'We trained it here on spoken digits, so it knows only ten words. It does better with voices it knows than with a new one. Try “A mistake” at the top.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('wav2letter/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<Meta> }) {
  const m = model.meta;
  const [id, setId] = useState(m.clips[0].id);
  const { pack, gate } = usePack<unknown>(`wav2letter/${id}`);
  const { sounds, failed, retry } = useSounds([`wav2letter/${id}.wav`]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [near, setNear] = useState(1);
  useStopOn(id);
  const clip = useMemo<Clip | null>(() => (sounds ? { id, sound: sounds[0] } : null), [sounds, id]);
  return (
    <NetPage
      title="Wav2Letter Explainer"
      tagline="Learn how stacked windows turn sound into letters"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setView(step ? step.view : { at: 'home' });
        if (step?.near !== undefined) setNear(step.near);
      }}
      controls={
        <span className="w2-field">
          <Choice label="Recording" value={id} onChange={setId} options={m.clips.map((c) => ({ value: c.id, label: CLIP_NAMES[c.id], title: clipTitle(c) }))} />
          <PlayButton plain clip={clip} name="the recording">
            Play
          </PlayButton>
          <Volume />
          <button type="button" className="w2-open" data-on={view.at === 'near' || undefined} onClick={() => setView(view.at === 'near' ? { at: 'home' } : { at: 'near' })}>
            Hear less
          </button>
          <button type="button" className="w2-open" data-on={view.at === 'learn' || undefined} onClick={() => setView(view.at === 'learn' ? { at: 'home' } : { at: 'learn' })}>
            How it learned
          </button>
        </span>
      }
      article={<Article meta={m} />}
    >
      {pack && clip ? (
        <Board key={id} model={model} pack={pack} clip={clip} view={view} setView={setView} near={near} setNear={setNear} />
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

function Board({ model, pack, clip, view, setView, near, setNear }: { model: Pack<Meta>; pack: Pack<unknown>; clip: Clip; view: View; setView: (v: View) => void; near: number; setNear: (n: number) => void }) {
  const m = model.meta;
  const k = m.clips.find((c) => c.id === clip.id)!;
  const L = m.chars.length;
  const sound = useMemo(() => level(clip.sound.channels[0], k), [clip, k]);
  const read = useMemo(() => readScores(pack.get('last').data.map((v) => Math.max(0, v)), L), [pack, L]);
  const T = read.best.length;
  const table = useMemo(() => turn(read.shares, T, L), [read, T, L]);
  const names = useMemo(() => read.best.map((b) => letterSign(m.chars[b])), [read, m]);
  // Start on a letter near the middle.
  const [step, setStep] = useState(() => {
    const letters = read.best.map((b, i) => (b > 1 ? i : -1)).filter((i) => i >= 0);
    return letters.reduce((a, i) => (Math.abs(i - T * 0.5) < Math.abs(a - T * 0.5) ? i : a), letters[0] ?? Math.floor(T / 2));
  });
  const layers = useMemo(() => Array.from({ length: LAST }, (_, l) => Array.from({ length: ROWS }, (_, r) => raw(pack, l, r).map((v) => Math.max(0, v)))), [pack]);
  const limits = useMemo(() => layers.map((l) => usual(l)), [layers]);
  // The part of every layer that this step depends on, as shares of the whole recording. Place 0 is the sound.
  const spans = useMemo(
    () =>
      Array.from({ length: LAST + 2 }, (_, i) => {
        const n = i ? k.lengths[i - 1] : sound.length;
        const [a, b] = cut(reach(m, i - 1, step), n);
        return [a / n, b / n];
      }),
    [m, k, sound, step],
  );
  const counts = useMemo(
    () =>
      Array.from({ length: LAST + 1 }, (_, l) => {
        const [a, b] = cut(reach(m, l, step), k.lengths[l]);
        return b - a === 1 ? '1 step' : `${b - a} steps can reach this letter`;
      }),
    [m, k, step],
  );
  useEffect(() => {
    if (view.at === 'cone') bringIn('.wl-view', 40);
  }, [view]);

  const home = view.at === 'home';
  const lit = (p: string) => {
    if (home) return true;
    if (view.at === 'conv') return p === `l${view.layer}` || p === `l${view.layer - 1}` || (view.layer === 0 && p === 'sound') || p === 'lane';
    if (view.at === 'view' || view.at === 'cone') return p !== 'scores' || view.at === 'cone';
    if (view.at === 'letter') return p === 'scores' || p === 'steps' || p === `l${LAST - 1}`;
    if (view.at === 'ctc') return p === 'steps' || p === 'scores';
    if (view.at === 'near') return p === 'lane' || p === 'steps';
    return false;
  };
  const dim = (p: string) => !lit(p);
  const wire = (a: string, b: string) => (home ? 'idle' : lit(a) && lit(b) ? 'on' : 'off') as 'idle' | 'on' | 'off';
  const back = () => setView({ at: 'home' });
  const box = (x: number, w: number, span: number[], p: string, y = TOP, h = TALL) => <At x={x + span[0] * w} y={y} w={Math.max(3, (span[1] - span[0]) * w)} h={h} className="wl-view" dim={dim(p)} />;
  const text = ctcText(read.best, m.chars, 0, ' ');
  const active = view.at === 'conv' || view.at === 'view' ? view.layer : null;

  return (
    <Stage width={W} height={H} label="Wav2Letter: twelve convolutions from sound to letters" onBack={back}>
      <Wires width={W} height={H}>
        {Array.from({ length: ROWS }, (_, r) => (
          <g key={r}>
            <Wire d={curve(108, TOP + TALL / 2, colX(0), midY(r))} state={wire('sound', 'l0')} />
            {Array.from({ length: LAST - 1 }, (_, l) => [r - 1, r, r + 1].filter((s) => s >= 0 && s < ROWS).map((s) => <Wire key={`${l}-${s}`} d={curve(colX(l) + CW, midY(s), colX(l + 1), midY(r))} state={wire(`l${l}`, `l${l + 1}`)} />))}
            <Wire d={curve(colX(LAST - 1) + CW, midY(r), SCORE.x - 20, TOP + TALL / 2)} state={wire(`l${LAST - 1}`, 'scores')} />
          </g>
        ))}
      </Wires>

      {/* The network */}
      <Label x={66} y={60} w={100} name="Sound" size={`${sound.length.toLocaleString('en')}`} dim={dim('sound')} />
      <At x={24} y={TOP + TALL / 2 - 45} dim={dim('sound')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={84} h={90} label={`The recording: ${k.said}`} clip={clip} />
      </At>
      {box(24, 84, spans[0], 'sound', TOP + TALL / 2 - 45, 90)}
      <At x={colX(0)} y={14} w={colX(8) + CW - colX(0)} className="w2-group" dim={!home && view.at !== 'cone'}>
        Windows that slide over the layer before
        <small>250 channels each, ten drawn. Yellow: what the chosen letter depends on</small>
      </At>
      <At x={colX(9) - 24} y={14} w={colX(10) + CW + 48 - colX(9)} className="w2-group" dim={!home && view.at !== 'cone'}>
        Wide layers
        <small>2,000 channels each</small>
      </At>
      {layers.map((_, l) => (
        <Label key={`n${l}`} x={colX(l) + CW / 2} y={64} w={76} name={`${l + 1}`} size={`window ${m.kernels[l]}`} dim={dim(`l${l}`)} strong={active === l} />
      ))}
      {layers.map((rows, l) => (
        <Strips key={l} x={colX(l)} y={TOP} w={CW} h={SH} pitch={PITCH} rows={rows} limit={limits[l]} names={(r) => `Layer ${l + 1}, channel ${m.keep[l][r]}`} dim={dim(`l${l}`)} active={view.at === 'conv' && view.layer === l ? view.row : null} onOpen={(row) => setView({ at: 'conv', layer: l, row })} />
      ))}
      {layers.map((_, l) => (
        <Fragment key={`s${l}`}>{box(colX(l), CW, spans[l + 1], `l${l}`)}</Fragment>
      ))}

      {/* Letters */}
      <Label x={SCORE.x + SCORE.w / 2} y={60} w={300} name="12: letters, one answer every 20 ms" size={`${L} answers × ${T} steps`} dim={dim('scores')} />
      {m.chars.map((c, i) => (
        <At key={c} x={SCORE.x - 18} y={TOP + i * SCORE.pitch} w={14} className="w2-side" style={{ fontSize: 11.5, lineHeight: `${SCORE.pitch}px`, textAlign: 'center' }} dim={dim('scores')}>
          {read.best[step] === i ? <b>{letterSign(c)}</b> : letterSign(c)}
        </At>
      ))}
      <Neuron x={SCORE.x} y={TOP} size={SCORE.w} height={TALL} data={table} rows={L} cols={T} scale="share" limit={1} label="The share of every letter at every step. Open the sum" active={view.at === 'letter'} dim={dim('scores')} onOpen={() => setView({ at: 'letter' })} />
      {box(SCORE.x, SCORE.w, spans[LAST + 1], 'scores')}

      {/* The funnel, on the time line of the sound */}
      <At x={LANE.x} y={410} dim={dim('steps')} className="w2-side">
        Click a step to see what it depends on
      </At>
      <StepRow x={LANE.x} y={432} w={LANE.w} names={names} share={read.share} faint={(i) => read.best[i] === 0} step={step} onStep={setStep} onEnter={() => setView({ at: 'letter' })} label="The best answer every 20 ms" dim={dim('steps')} />
      <At x={LANE.x} y={CONE - 6} w={LANE.w} h={BAR * 12} className="wl-cone" dim={dim('lane')}>
        {Array.from({ length: 12 }, (_, i) => {
          const layer = LAST - i; // the letter layer on top, the first layer just above the sound
          const s = spans[layer + 1];
          const left = s[0] * LANE.w;
          const right = s[1] * LANE.w;
          const onLeft = right > LANE.w - 210;
          return (
            <button key={layer} type="button" data-nav="" tabIndex={-1} data-on={active === layer || undefined} aria-label={`Layer ${layer + 1}: ${counts[layer]}. Show how the view grows`} style={{ top: i * BAR }} onClick={() => setView({ at: 'view', layer })}>
              <i style={{ left, width: Math.max(4, right - left) }} />
              <span style={onLeft ? { right: LANE.w - left } : { left: right }}>
                layer {layer + 1}: {counts[layer]}
              </span>
            </button>
          );
        })}
      </At>
      <At x={LANE.x} y={598} dim={dim('lane')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={LANE.w} h={48} label="The recording, wide" clip={clip} />
      </At>
      {box(LANE.x, LANE.w, spans[0], 'lane', 598, 48)}
      <At x={LANE.x} y={650} dim={dim('lane')}>
        <Said clip={k} w={LANE.w} />
        <TimeAxis to={k.seconds} w={LANE.w} />
      </At>
      <At x={LANE.x} y={696} className="w2-text" dim={dim('steps') && view.at !== 'cone'}>
        {text}
        {k.text !== k.said && <span style={{ marginLeft: 16, fontSize: 14, fontWeight: 500 }}>but the voice says: {k.said}</span>}
      </At>
      <At x={LANE.x} y={732} dim={!home && view.at !== 'ctc' && view.at !== 'view'}>
        <span className="w2-field" style={{ flexWrap: 'nowrap', gap: 10 }}>
          <PlayButton clip={clip} name="the recording">
            Play
          </PlayButton>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'view', layer: LAST })}>
            How the view grows
          </button>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'ctc' })}>
            Play the CTC rule
          </button>
        </span>
      </At>
      {home && (
        <>
          <Note x={LANE.x + 440} y={730} w={400}>
            The bars show how the view gets wider from the letter down to the sound. Under the sound: the words that were really said.
          </Note>
          <At x={LANE.x + 870} y={738} className="w2-side">
            <Key scale="share" low="0%" high="100%" />
          </At>
        </>
      )}

      {view.at === 'conv' && <ConvCard x={view.layer < 5 ? colX(view.layer) + CW + 16 : colX(view.layer - 1) - 576} y={34} m={m} model={model} clip={pack} sound={sound} layer={view.layer} row={view.row} step={step} onRow={(row) => setView({ ...view, row })} onClose={back} />}
      {view.at === 'view' && <ViewCard x={440} y={34} m={m} layer={view.layer} onLayer={(layer) => setView({ at: 'view', layer })} onClose={back} />}
      {view.at === 'letter' && <LetterCard key={step} x={440} y={90} m={m} clip={pack} step={step} onStep={setStep} onClose={back} />}
      {view.at === 'ctc' && <CtcCard x={440} y={90} best={read.best} share={read.share} labels={m.chars} space=" " onStep={setStep} onClose={back} stepMs={20} start={Math.max(0, read.best.findIndex((b) => b > 0) - 3)} foot="The blank also keeps double letters apart: e, blank, e is written as ee. An e that only goes on is written once." />}
      {view.at === 'near' && <NearCard x={440} y={30} m={m} id={k.id} near={near} onNear={setNear} onClose={back} />}
      {view.at === 'learn' && <LearnCard x={440} y={60} r={m.report} params={m.params} name="The full Wav2Letter" onClose={back} />}
    </Stage>
  );
}
