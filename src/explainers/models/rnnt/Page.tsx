import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, pct, reducedMotion, usePack } from '../../ui';
import { PlayButton, Spectrogram, TimeAxis, Volume, Wave, useSounds, useStopOn, type Clip } from '../tacotron2/sound';
import { Now, Strips, bringIn, usual } from '../wav2vec2/kit';
import { Article } from './Article';
import { ROWS, WIDE, best, pieceName, rowsOf, spell, type Meta } from './data';
import { DeafCard, JoinCard, MemoryCard, StepCard, Way, clock } from './parts';

type View = { at: 'home' } | { at: 'step'; row: number } | { at: 'memory'; layer: number; row: number } | { at: 'join' } | { at: 'deaf' } | { at: 'listen' } | { at: 'write' } | { at: 'way' };

/* Board, in design pixels */
const W = 1440;
const H = 776;
const EAR = 112; // top of the listening branch
const PEN = 424; // top of the writing branch
const PITCH = 19;
const SH = 14;
const TALL = PITCH * 9 + SH;
const rowY = (top: number, r: number) => top + r * PITCH + SH / 2;
const PIC = { x: 20, w: 132 };
const STEP = 184;
const layerX = (i: number) => 240 + i * 14;
const SRC = { x: 546, w: 64 };
const EMB = 184;
const lstmX = (i: number) => 262 + i * 92;
const PW = 56;
const JOIN = { x: 664, y: 268 };
const GRID = { x: 850, y: 92, w: 566, h: 330 };

const TOUR: Array<TourStep & { view: View; from?: number; play?: boolean }> = [
  { view: { at: 'home' }, title: 'Writing while listening', text: 'This model writes text while the sound is still coming in. It has three parts: one listens, one remembers what was written, and one decides.' },
  { view: { at: 'step', row: 3 }, title: 'Sound becomes steps', text: 'The sound is measured in 80 pitch bands, every 10 ms. Four of these frames make one step, so each step stands for 40 ms.' },
  { view: { at: 'listen' }, title: 'The listener', text: 'Twenty layers turn each step into 1,024 numbers about what is heard. This part is an Emformer. It has its own explainer.' },
  { view: { at: 'memory', layer: 0, row: 2 }, title: 'The writer', text: 'The second part never hears anything. It only knows the pieces written so far. For each one, three memory layers make 1,024 numbers too.' },
  { view: { at: 'join' }, from: 0.28, title: 'The joiner decides', text: 'Both lists are added. The result gives a score to 4,096 word pieces and to one more answer: write nothing and listen on.' },
  { view: { at: 'way' }, play: true, title: 'A path through the grid', text: 'Listening on is a step to the right. Writing is a step down. Watch the path the model really took. Purple cells are places where it wants to write.' },
  { view: { at: 'way' }, from: 0.6, title: 'Only one path counts', text: 'The grid shows every moment with every number of written pieces. The model only walks along its path. Click any other place to see what it would do there.' },
  { view: { at: 'way' }, title: 'Learning without marks', text: 'In training, nobody says when each word was spoken. All paths that write the right text are made more likely together.' },
  { view: { at: 'deaf' }, title: 'Cut off the writer', text: 'What if the joiner does not know what was written? We tried it. It repeats each word for as long as it hears it.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('rnnt/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<Meta> }) {
  const m = model.meta;
  const [id, setId] = useState(m.clips[0].id);
  const { pack, gate } = usePack<unknown>(`rnnt/${id}`);
  const { sounds, failed, retry } = useSounds([`rnnt/${id}.wav`]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [cue, setCue] = useState<{ n: number; from?: number; play?: boolean }>({ n: 0 });
  useStopOn(id);
  const clip = useMemo<Clip | null>(() => (sounds ? { id, sound: sounds[0] } : null), [sounds, id]);
  return (
    <NetPage
      title="RNN-T Explainer"
      tagline="Learn how a model decides when to write and when to listen"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setCue((c) => ({ n: c.n + 1, from: s === null ? undefined : TOUR[s].from, play: s !== null && TOUR[s].play }));
      }}
      controls={
        <span className="w2-field">
          <Choice label="Recording" value={id} onChange={setId} options={m.clips.map((c, i) => ({ value: c.id, label: ['I had that curiosity', 'I really was afraid'][i], title: c.words }))} />
          <PlayButton plain clip={clip} name="the recording">
            Play
          </PlayButton>
          <Volume />
          <button type="button" className="w2-open" data-on={view.at === 'deaf' || undefined} onClick={() => setView(view.at === 'deaf' ? { at: 'home' } : { at: 'deaf' })}>
            Cut off the writer
          </button>
        </span>
      }
      article={<Article meta={m} />}
    >
      {pack && clip ? (
        <Board key={id} model={model} pack={pack} clip={clip} view={view} setView={setView} cue={cue} />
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

function Board({ model, pack, clip, view, setView, cue }: { model: Pack<Meta>; pack: Pack<unknown>; clip: Clip; view: View; setView: (v: View) => void; cue: { n: number; from?: number; play?: boolean } }) {
  const m = model.meta;
  const k = m.clips.find((c) => c.id === clip.id)!;
  const T = k.steps;
  const U = k.tokens.length + 1;
  const rh = GRID.h / U;
  // Start where the second word is about to be written.
  const second = k.path.findIndex((p) => p[1] === 1 && p[2] !== m.blank);
  const [place, setPlace] = useState<[number, number]>([k.path[second][0], k.path[second][1]]);
  const [walking, setWalking] = useState(false);
  const [t, u] = place;
  const on = k.path.findIndex((p) => p[0] === t && p[1] === u);
  // How far along the path the thick line goes: up to this moment.
  const upTo = on >= 0 ? on : Math.max(0, k.path.filter((p) => p[0] <= t && p[1] <= u).length - 1);
  const go = (i: number) => setPlace([k.path[i][0], k.path[i][1]]);
  useEffect(() => {
    if (!walking) return;
    const id = setTimeout(() => (upTo + 1 < k.path.length ? go(upTo + 1) : setWalking(false)), k.path[upTo][2] === m.blank ? 110 : 700);
    return () => clearTimeout(id);
  });
  useEffect(() => {
    if (!cue.n) return;
    const still = reducedMotion();
    if (cue.play) go(still ? k.path.length - 1 : 0);
    else if (cue.from) {
      const near = k.path.findIndex((p, i) => i >= cue.from! * k.path.length && p[2] !== m.blank);
      go(Math.max(0, near));
    }
    setWalking(!!cue.play && !still);
  }, [cue.n]);
  // Where the board is wider than the screen, bring the grid into view for the steps about it.
  useEffect(() => {
    if (view.at === 'way') bringIn('.rt2-grid', 60);
  }, [view, cue.n]);

  const mel = useMemo(() => {
    const a = pack.get('mel');
    const [rows, cols] = [a.shape[1], a.shape[0]];
    return { data: Float32Array.from({ length: rows * cols }, (_, i) => a.data[(i % cols) * rows + Math.floor(i / cols)]), rows, cols };
  }, [pack]);
  const d = useMemo(() => {
    const enc = pack.get('enc').data;
    const target = pack.get('target').data;
    return {
      step: rowsOf(pack.get('step')),
      layers: Array.from({ length: 20 }, (_, i) => rowsOf(pack.get('layers'), i)),
      source: m.dims.enc.map((n) => Float32Array.from({ length: T }, (_, i) => enc[i * WIDE + n])),
      target: m.dims.target.map((n) => Float32Array.from({ length: U }, (_, i) => target[i * WIDE + n])),
      embed: rowsOf(pack.get('embed')),
      lstm: [0, 1, 2].map((i) => rowsOf(pack.get('lstm.h'), i)),
    };
  }, [pack, m, T, U]);
  const limits = useMemo(() => ({ step: usual(d.step), layers: d.layers.map((l) => usual(l)), source: usual(d.source), target: usual(d.target), embed: usual(d.embed), lstm: d.lstm.map((l) => usual(l)) }), [d]);

  const home = view.at === 'home';
  const near: Record<string, string[]> = { step: ['pic', 'step'], listen: ['pic', 'step', 'layers', 'source'], memory: ['text', 'memory'], write: ['text', 'memory', 'target'], join: ['source', 'target', 'join', 'way'], way: ['way', 'join'], deaf: [] };
  const lit = (p: string) => home || near[view.at].includes(p);
  const dim = (p: string) => !lit(p);
  const state = (p: string) => (home ? 'idle' : lit(p) ? 'on' : 'off') as 'idle' | 'on' | 'off';
  const back = () => setView({ at: 'home' });
  const top = best(pack, t, u);
  const src = d.source.map((r) => r[t]);
  const tgt = d.target.map((r) => r[u]);
  const sum = src.map((v, i) => Math.max(0, v + tgt[i]));
  const jl = Math.max(maxAbs(src), maxAbs(tgt), maxAbs(sum));
  const column = (x: number, data: number[], name: string, open = false) => <Neuron x={x} y={JOIN.y} size={26} height={200} data={data} rows={ROWS} cols={1} limit={jl} label={name} dim={dim('join')} active={open && view.at === 'join'} onOpen={open ? () => setView({ at: 'join' }) : undefined} />;
  const now = (x: number, w: number, part: string) => <Now x={x} y={EAR} w={w} h={TALL} at={(t + 0.5) / T} timeline={clip.id} seconds={k.seconds} dim={dim(part)} />;
  const piece = (x: number, w: number, part: string) => <Now x={x} y={PEN} w={w} h={TALL} at={(u + 0.5) / U} seconds={k.seconds} dim={dim(part)} />;
  const pick = (a: number, b: number) => {
    setWalking(false);
    setPlace([a, b]);
  };
  const lineH = TALL / U;

  return (
    <Stage width={W} height={H} label="RNN-T: listener, writer and joiner" onBack={back}>
      <Wires width={W} height={H}>
        {Array.from({ length: ROWS }, (_, r) => (
          <g key={r}>
            <Wire d={curve(PIC.x + PIC.w, EAR + 122, STEP, rowY(EAR, r))} state={state('step')} />
            <Wire d={`M${STEP + 34} ${rowY(EAR, r)}H${layerX(0)}`} state={state('layers')} />
            <Wire d={`M${layerX(19) + 11} ${rowY(EAR, r)}H${SRC.x}`} state={state('layers')} />
            <Wire d={curve(SRC.x + SRC.w, rowY(EAR, r), JOIN.x, JOIN.y + r * 20 + 10)} state={state('join')} />
            <Wire d={curve(PIC.x + 110, PEN + TALL / 2, EMB, rowY(PEN, r))} state={state('text')} />
            <Wire d={`M${EMB + 48} ${rowY(PEN, r)}H${lstmX(0)}`} state={state('memory')} />
            {[0, 1].map((i) => (
              <Wire key={i} d={`M${lstmX(i) + PW} ${rowY(PEN, r)}H${lstmX(i + 1)}`} state={state('memory')} />
            ))}
            <Wire d={`M${lstmX(2) + PW} ${rowY(PEN, r)}H${SRC.x}`} state={state('memory')} />
            <Wire d={curve(SRC.x + SRC.w, rowY(PEN, r), JOIN.x + 34, JOIN.y + r * 20 + 10)} state={state('join')} />
          </g>
        ))}
        {/* The decision goes to the grid. A written piece goes back to the writer. */}
        <Wire d={`M${JOIN.x + 104} ${JOIN.y + 100}H${JOIN.x + 112}V${GRID.y + (u + 0.5) * rh}H${JOIN.x + 122}`} state={home || lit('way') ? 'on' : 'off'} color="color-mix(in srgb, var(--share) 60%, transparent)" width={2} />
        <Wire d={`M${JOIN.x + 90} ${JOIN.y + 206}V${PEN + TALL + 42}H${PIC.x + 56}V${PEN + TALL + 8}`} state={home || view.at === 'memory' ? 'on' : 'off'} color="color-mix(in srgb, var(--share) 60%, transparent)" width={2} />
      </Wires>

      {/* Listening */}
      <At x={PIC.x} y={16} w={SRC.x + SRC.w - PIC.x} className="w2-group" dim={!home && !['step', 'listen'].includes(view.at)}>
        The listener (encoder)
        <small>Hears the sound. {(m.params.encoder / 1e6).toFixed(0)} million learned numbers</small>
      </At>
      <Label x={PIC.x + PIC.w / 2} y={68} w={140} name="Sound in 80 pitches" size={`${mel.cols} frames`} dim={dim('pic')} />
      <At x={PIC.x} y={EAR} dim={dim('pic')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={PIC.w} h={44} label={`The recording: ${k.words}`} clip={clip} />
      </At>
      <At x={PIC.x} y={EAR + 50} dim={dim('pic')}>
        <Spectrogram picture={mel} w={PIC.w} h={135} to={k.seconds} limit={2.5} label="Loudness in 80 pitch bands, low at the bottom" clip={clip} />
      </At>
      <Label x={STEP + 17} y={68} w={60} name="Steps" size="512" dim={dim('step')} />
      <Strips x={STEP} y={EAR} w={34} h={SH} pitch={PITCH} rows={d.step} limit={limits.step} names={(r) => `Steps, number ${m.dims.step[r]}`} dim={dim('step')} active={view.at === 'step' ? view.row : null} onOpen={(row) => setView({ at: 'step', row })} />
      {now(STEP, 34, 'step')}
      <Label x={layerX(10)} y={68} w={200} name="20 Emformer layers" size={`512 numbers for each of ${T} steps`} dim={dim('layers')} />
      {d.layers.map((l, i) => (
        <Slim key={i} x={layerX(i)} rows={l} limit={limits.layers[i]} n={i + 1} dim={dim('layers')} />
      ))}
      <Label x={SRC.x + SRC.w / 2} y={68} w={90} name="Heard" size={WIDE.toLocaleString('en')} dim={dim('source')} />
      <Strips x={SRC.x} y={EAR} w={SRC.w} h={SH} pitch={PITCH} rows={d.source} limit={limits.source} names={(r) => `Heard, number ${m.dims.enc[r]}`} dim={dim('source')} />
      {now(SRC.x, SRC.w, 'source')}

      {/* Writing */}
      <At x={PIC.x} y={330} w={SRC.x + SRC.w - PIC.x} className="w2-group" dim={!home && view.at !== 'memory'}>
        The writer (predictor)
        <small>Never hears the sound. {(m.params.predictor / 1e6).toFixed(0)} million learned numbers</small>
      </At>
      <Label x={PIC.x + 55} y={398} w={120} name="Written so far" dim={dim('text')} />
      {['start', ...k.tokens.map((a) => pieceName(m, a))].map((s, i) => (
        <At key={i} x={PIC.x} y={PEN + i * lineH} w={110} dim={dim('text')}>
          <button type="button" className="rt2-pick" data-nav="" tabIndex={-1} style={{ height: lineH - 1, lineHeight: `${lineH - 3}px` }} data-on={i === u || undefined} data-later={i > u || undefined} aria-label={`Written pieces up to ${s}`} onClick={() => pick(k.path.find((p) => p[1] === i)![0], i)}>
            {s}
          </button>
        </At>
      ))}
      <Label x={EMB + 24} y={381} w={80} name="Piece" size="512" dim={dim('memory')} />
      <Strips x={EMB} y={PEN} w={48} h={SH} pitch={PITCH} rows={d.embed} limit={limits.embed} names={(r) => `The piece as numbers, number ${m.dims.embed[r]}`} dim={dim('memory')} />
      {piece(EMB, 48, 'memory')}
      {d.lstm.map((l, i) => (
        <div key={i}>
          <Label x={lstmX(i) + PW / 2} y={381} w={90} name={`Memory ${i + 1}`} size="512" dim={dim('memory')} />
          <Strips x={lstmX(i)} y={PEN} w={PW} h={SH} pitch={PITCH} rows={l} limit={limits.lstm[i]} names={(r) => `Memory layer ${i + 1}, number ${m.dims.lstm[i][r]}`} dim={dim('memory')} active={view.at === 'memory' && view.layer === i ? view.row : null} onOpen={(row) => setView({ at: 'memory', layer: i, row })} />
          {piece(lstmX(i), PW, 'memory')}
        </div>
      ))}
      <Label x={SRC.x + SRC.w / 2} y={381} w={90} name="Known" size={WIDE.toLocaleString('en')} dim={dim('target')} />
      <Strips x={SRC.x} y={PEN} w={SRC.w} h={SH} pitch={PITCH} rows={d.target} limit={limits.target} names={(r) => `Known, number ${m.dims.target[r]}`} dim={dim('target')} />
      {piece(SRC.x, SRC.w, 'target')}

      {/* Joining */}
      <Label x={JOIN.x + 50} y={JOIN.y - 58} w={130} name="The joiner" size="heard + known" dim={dim('join')} strong />
      {column(JOIN.x, src, 'Heard at this moment')}
      {column(JOIN.x + 34, tgt, 'Known from the text')}
      {column(JOIN.x + 76, sum, 'Added, and nothing below zero. Open the sum', true)}

      {/* The grid */}
      <At x={GRID.x} y={16} w={GRID.w} className="w2-group" dim={dim('way')}>
        Listen on goes right, write goes down
        <small>
          Colour: the wish to write, for {T} moments and 0 to {U - 1} written pieces. Click a place
        </small>
      </At>
      {['start', ...k.tokens.map((a) => pieceName(m, a))].map((s, i) => (
        <At key={i} x={GRID.x - 76} y={GRID.y + i * rh} w={70} dim={dim('way')} style={{ pointerEvents: 'none' }}>
          <div className="rt2-row" data-on={i === u || undefined} style={{ lineHeight: `${rh}px` }}>
            {s}
          </div>
        </At>
      ))}
      <Way x={GRID.x} y={GRID.y} w={GRID.w} rh={rh} clip={pack} meta={k} t={t} u={u} upTo={upTo} dim={dim('way')} onPick={pick} onEnter={() => setView({ at: 'join' })} />
      <At x={GRID.x} y={GRID.y + GRID.h + 8} dim={dim('way')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={GRID.w} h={44} label="The recording under the grid" clip={clip} />
        <TimeAxis to={k.seconds} w={GRID.w} />
      </At>
      <Now x={GRID.x} y={GRID.y + GRID.h + 8} w={GRID.w} h={44} at={(t + 0.5) / T} seconds={k.seconds} dim={dim('way')} />

      {/* The decision */}
      <At x={GRID.x} y={512} w={GRID.w} dim={dim('way')}>
        <p className="rt2-say" style={{ whiteSpace: 'nowrap' }}>
          At {clock(t)}: {top[0].id === m.blank ? <mark>listen on</mark> : <>write <mark>{pieceName(m, top[0].id)}</mark></>} with {pct(top[0].share)}
          {on < 0 && ' (not on its path)'}
        </p>
        <p className="w2-side">
          Next best: {top.slice(1, 4).map((b) => `${pieceName(m, b.id)} ${pct(b.share)}`).join(', ')}
        </p>
      </At>
      <At x={GRID.x} y={568} dim={dim('way')}>
        <span className="w2-field" style={{ flexWrap: 'nowrap', gap: 8 }}>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => { if (!walking && upTo >= k.path.length - 1) go(0); setWalking(!walking); }}>
            {walking ? 'Pause' : 'Walk the path'}
          </button>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => { setWalking(false); go(0); }}>
            From the start
          </button>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'join' })}>
            See the sum
          </button>
        </span>
      </At>
      <At x={PIC.x} y={690} w={W - 40} className="w2-text" dim={!home && !lit('way')}>
        {spell(m, k.tokens.slice(0, u)) || '…'}
        <span style={{ opacity: 0.3 }}> {spell(m, k.tokens.slice(0, U)).slice(spell(m, k.tokens.slice(0, u)).length)}</span>
      </At>
      {home && (
        <Note x={PIC.x} y={732} w={700}>
          The written piece goes back to the writer, so the next decision knows about it. The strips on top are the whole recording, those below are the pieces.
        </Note>
      )}
      <At x={GRID.x - 90} y={738} className="w2-side" dim={!home}>
        <Key /> <Key scale="share" low="0%" high="100%" />
      </At>

      {view.at === 'step' && <StepCard x={250} y={70} model={model} clip={pack} row={view.row} t={t} onRow={(row) => setView({ at: 'step', row })} onClose={back} />}
      {view.at === 'memory' && <MemoryCard x={lstmX(view.layer) + 84} y={60} model={model} clip={pack} k={k} layer={view.layer} row={view.row} u={u} onRow={(row) => setView({ ...view, row })} onU={(v) => pick(k.path.find((p) => p[1] === v)![0], v)} onClose={back} />}
      {view.at === 'join' && <JoinCard x={60} y={210} model={model} clip={pack} k={k} t={t} u={u} onT={(v) => pick(v, u)} onClose={back} />}
      {view.at === 'deaf' && <DeafCard x={200} y={90} model={model} k={k} onClose={back} />}
    </Stage>
  );
}

/** One encoder layer, very thin. */
function Slim({ x, rows, limit, n, dim }: { x: number; rows: Float32Array[]; limit: number; n: number; dim?: boolean }) {
  const data = useMemo(() => {
    const out = new Float32Array(rows.length * 11);
    rows.forEach((r, i) => {
      for (let c = 0; c < 11; c++) out[i * 11 + c] = r[Math.floor(((c + 0.5) * r.length) / 11)];
    });
    return out;
  }, [rows]);
  return <Neuron x={x} y={EAR} size={11} height={TALL} data={data} rows={rows.length} cols={11} limit={limit} label={`Emformer layer ${n}`} dim={dim} />;
}
