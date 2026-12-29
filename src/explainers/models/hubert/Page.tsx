import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, num, usePack } from '../../ui';
import { Pieces, PlayButton, TimeAxis, Volume, Wave, useSounds, useStopOn, type Clip } from '../tacotron2/sound';
import { BlockCard, ConvCard, StartCard } from '../wav2vec2/Cards';
import { stretches } from '../wav2vec2/ctc';
import { ROWS, buildFront } from '../wav2vec2/data';
import { Now, Strips, TimeMatrix, bringIn, usual } from '../wav2vec2/kit';
import { Thin } from '../wav2vec2/Page';
import { Article } from './Article';
import { groupSound, type Meta } from './data';
import { AlikeCard, GroupCard, HideCard, Lane, MapCard } from './parts';

type View = { at: 'home' } | { at: 'conv'; layer: number; row: number } | { at: 'start'; row: number } | { at: 'block'; row: number } | { at: 'alike' } | { at: 'group' } | { at: 'map' } | { at: 'hide' };

/* Board, in design pixels */
const W = 1440;
const H = 776;
const TOP = 104;
const PITCH = 34;
const SH = 24;
const TALL = PITCH * 9 + SH;
const midY = (r: number) => TOP + r * PITCH + SH / 2;
const SOUND = { x: 20, y: 226, w: 88, h: 64 };
const convX = (i: number) => 140 + i * 36;
const CW = 28;
const START = 400;
const blockX = (b: number) => 452 + b * 21;
const SQ = { x: 762, y: 84, size: 360 };
const GR = { x: 1166, w: 254 };
const LANE = { x: 24, w: 1392 };
const laneY = (n: number) => 486 + n * 112;

const TOUR: Array<TourStep & { view: View; layer?: number }> = [
  { view: { at: 'home' }, title: 'Listening without text', text: 'HuBERT never saw a written word. It hears raw sound and describes every 20 ms with 768 numbers. It gives no text. What can such numbers be good for?' },
  { view: { at: 'conv', layer: 1, row: 4 }, title: 'From waves to steps', text: 'Seven convolutions make the recording shorter and shorter. In the end 54,400 samples have become 169 steps, each with 512 numbers.' },
  { view: { at: 'block', row: 3 }, title: 'Twelve blocks', text: 'Then 12 Transformer blocks let the steps listen to each other. These are the same layers as in Wav2Vec2, but no layer for letters follows.' },
  { view: { at: 'alike' }, title: 'Which moments are alike?', text: 'We can compare any two moments by their numbers. The big square does it for all of them, inside each recording and across both. Listen to the two moments.' },
  { view: { at: 'home' }, layer: 0, title: 'Before the blocks', text: 'This square uses the numbers straight after the convolutions. Moments next to each other are only a bit alike. Click later blocks and watch whole stretches grow together.' },
  { view: { at: 'map' }, title: 'Making groups', text: 'Moments that are alike are put in one group. Every dot is a moment. Dots join the nearest centre, centres move to their dots, until nothing changes.' },
  { view: { at: 'group' }, title: 'A number for every moment', text: 'Now the sound is a row of group numbers. We made these 12 groups here, from two recordings. The real training used far more sound and more groups.' },
  { view: { at: 'home' }, title: 'The guessing game', text: 'This is how HuBERT learned: hide parts of the sound, and guess the group numbers there from the rest. The answers were made from the sound itself, so nobody had to write anything.' },
  { view: { at: 'hide' }, title: 'Hide a part yourself', text: 'Move the silence. Blue moments still land in the same group. It is hard: most hidden moments change, but it beats a blind guess.' },
];

export default function Page() {
  const model = usePack<Meta>('hubert/model');
  const alike = usePack<unknown>('hubert/alike');
  return model.pack && alike.pack ? <Explainer model={model.pack} alike={alike.pack} /> : <>{model.gate ?? alike.gate}</>;
}

function Explainer({ model, alike }: { model: Pack<Meta>; alike: Pack<unknown> }) {
  const m = model.meta;
  const [id, setId] = useState(m.clips[0].id);
  const { pack, gate } = usePack<unknown>(`hubert/${id}`);
  const { sounds, failed, retry } = useSounds(m.clips.map((c) => `hubert/${c.id}.wav`));
  const [view, setView] = useState<View>({ at: 'home' });
  const [layer, setLayer] = useState(m.layer);
  useStopOn(id);
  const clips = useMemo<Clip[] | null>(() => sounds && sounds.map((sound, i) => ({ id: m.clips[i].id, sound })), [sounds, m]);
  const names = ['I had that curiosity', 'I really was afraid'];
  return (
    <NetPage
      title="HuBERT Explainer"
      tagline="Learn how a model finds sound groups without any text"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setLayer((s === null ? undefined : TOUR[s].layer) ?? m.layer);
      }}
      controls={
        <span className="w2-field">
          <Choice label="Shown in the network" value={id} onChange={setId} options={m.clips.map((c, i) => ({ value: c.id, label: names[i], title: c.words }))} />
          <Volume />
          <button type="button" className="w2-open" data-on={view.at === 'hide' || undefined} onClick={() => setView(view.at === 'hide' ? { at: 'home' } : { at: 'hide' })}>
            Hide a part
          </button>
        </span>
      }
      article={<Article meta={m} />}
    >
      {pack && clips ? (
        <Board model={model} alike={alike} pack={pack} clips={clips} n={m.clips.findIndex((c) => c.id === id)} view={view} setView={setView} layer={layer} setLayer={setLayer} />
      ) : failed ? (
        <div className="xp-message" role="alert">
          <p>The recordings did not load. Check your connection.</p>
          <button type="button" className="xp-btn" onClick={retry}>
            Try again
          </button>
        </div>
      ) : (
        (gate ?? <p className="xp-message">Loading the recordings…</p>)
      )}
    </NetPage>
  );
}

function Board({ model, alike, pack, clips, n, view, setView, layer, setLayer }: { model: Pack<Meta>; alike: Pack<unknown>; pack: Pack<unknown>; clips: Clip[]; n: number; view: View; setView: (v: View) => void; layer: number; setLayer: (l: number) => void }) {
  const m = model.meta;
  const clip = clips[n];
  const f = useMemo(() => buildFront(model, pack), [model, pack]);
  const T = f.steps;
  const N = T * 2;
  const [a, setA] = useState(() => m.group.indexOf(m.group[60], 45));
  const square = alike.get(`alike${layer}`).data;
  // The most alike moment of the other recording, until another is picked.
  const mate = useMemo(() => {
    const from = a < T ? T : 0;
    let k = from;
    for (let j = from; j < from + T; j++) if (square[a * N + j] > square[a * N + k]) k = j;
    return k;
  }, [a, square, T, N]);
  const [picked, setPicked] = useState<{ a: number; b: number } | null>(null);
  const b = picked?.a === a ? picked.b : mate;
  const [quiet, setQuiet] = useState(11);
  const group = m.group[a];
  const sizes = useMemo(() => Array.from({ length: m.groups }, (_, g) => [0, 1].map((s) => m.group.slice(s * T, (s + 1) * T).filter((v) => v === g).length)), [m, T]);
  const most = Math.max(...sizes.map(([p, q]) => p + q));
  const near = useMemo(() => {
    let s = 0;
    for (let i = 0; i < N - 1; i++) if (i !== T - 1) s += square[i * N + i + 1];
    return s / (N - 2);
  }, [square, N, T]);
  const together = useMemo<Clip>(() => {
    const data = groupSound(m, clips.map((c) => c.sound.channels[0]), group);
    return { id: `group-${group}`, sound: { ...clips[0].sound, channels: [data], seconds: data.length / m.rate } };
  }, [m, clips, group]);
  const pieces = useMemo(
    () =>
      m.clips.map((c) =>
        stretches(m.letters[c.id])
          .filter((s) => m.labels[s.label] !== '|')
          .map((s) => ({ text: m.labels[s.label], from: (s.from * m.hop) / m.rate, to: (s.to * m.hop) / m.rate })),
      ),
    [m],
  );
  const limits = useMemo(() => ({ conv: f.conv.map((c) => usual(c)), start: usual(f.start), blocks: f.blocks.map((x) => usual(x.out)) }), [f]);

  const home = view.at === 'home';
  // On a small screen, show the square when the layer changes.
  useEffect(() => {
    if (home && layer !== m.layer) bringIn('.w2-matrix', 30);
  }, [home, layer, m.layer]);
  const near2: Record<string, string[]> = { conv: ['sound'], start: ['conv6'], block: ['blocks'], alike: ['square', 'lanes'], group: ['groups', 'lanes'], map: ['groups'], hide: ['lanes'] };
  const lit = (part: string) => home || near2[view.at]?.includes(part) || (view.at === 'conv' && (part === `conv${view.layer}` || (view.layer > 0 && part === `conv${view.layer - 1}`))) || (view.at === 'start' && part === 'start');
  const dim = (part: string) => !lit(part);
  const back = () => setView({ at: 'home' });
  const local = a % T;
  const mine = a < T === (n === 0);
  const now = (x: number, w: number, part: string) => <Now x={x} y={TOP} w={w} h={TALL} at={mine ? (local + 0.5) / T : null} timeline={clip.id} seconds={m.seconds} dim={dim(part)} />;
  const after = layer ? `after block ${layer}` : 'after the convolutions';
  const sq = (v: number) => (v / N) * SQ.size;
  const pick = (t: number) => {
    setA(t);
    setPicked(null);
  };

  return (
    <Stage width={W} height={H} label="HuBERT, from raw sound to sound groups" onBack={back}>
      <Wires width={W} height={H}>
        {Array.from({ length: ROWS }, (_, r) => (
          <g key={r}>
            <Wire d={curve(SOUND.x + SOUND.w, SOUND.y + SOUND.h / 2, convX(0), midY(r))} state={view.at === 'conv' && view.layer === 0 ? (view.row === r ? 'on' : 'off') : home ? 'idle' : 'off'} />
            {[1, 2, 3, 4, 5, 6].map((i) => (
              <Wire key={i} d={`M${convX(i - 1) + CW} ${midY(r)}H${convX(i)}`} state={home ? 'idle' : 'off'} />
            ))}
            {Array.from({ length: ROWS }, (_, q) => (
              <Wire key={q} d={curve(convX(6) + CW, midY(q), START, midY(r))} state={view.at === 'start' ? (view.row === r ? 'on' : 'off') : home ? 'idle' : 'off'} />
            ))}
            <Wire d={`M${START + CW} ${midY(r)}H${blockX(0)}`} state={home ? 'idle' : 'off'} />
          </g>
        ))}
        {/* The chosen layer goes to the square, the square to the groups. */}
        <Wire d={`M${layer ? blockX(layer - 1) + 8 : convX(6) + CW / 2} ${TOP + TALL + 2}V${TOP + TALL + 18}H${SQ.x - 22}V${SQ.y + SQ.size / 2}H${SQ.x}`} state={home || view.at === 'alike' ? 'on' : 'off'} color="color-mix(in srgb, var(--share) 60%, transparent)" width={2} />
        <Wire d={`M${SQ.x + SQ.size} ${SQ.y + SQ.size / 2}H${GR.x - 8}`} state={home ? 'on' : 'off'} color="color-mix(in srgb, var(--share) 60%, transparent)" width={2} />
      </Wires>

      <Label x={SOUND.x + SOUND.w / 2} y={SOUND.y - 42} w={110} name="Raw sound" size="54,400 samples" dim={dim('sound')} />
      <At x={SOUND.x} y={SOUND.y} dim={dim('sound')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={SOUND.w} h={SOUND.h} label={`The recording: ${m.clips[n].words}`} clip={clip} />
      </At>
      <At x={SOUND.x + 12} y={SOUND.y + SOUND.h + 10} dim={dim('sound')}>
        <PlayButton clip={clip} name="the recording">
          Play
        </PlayButton>
      </At>

      <At x={convX(0) - 10} y={18} w={convX(6) + CW - convX(0) + 20} className="w2-group" dim={!home && view.at !== 'conv'}>
        Seven convolutions
        <small>10 of {m.width} channels each</small>
      </At>
      {f.conv.map((rows, i) => (
        <div key={i}>
          <Label x={convX(i) + CW / 2} y={82} w={36} name={`${i + 1}`} strong={view.at === 'conv' && view.layer === i} dim={dim(`conv${i}`)} />
          <Strips x={convX(i)} y={TOP} w={CW} h={SH} pitch={PITCH} rows={rows} limit={limits.conv[i]} names={(r) => `Convolution ${i + 1}, channel ${m.channels[i][r]}`} dim={dim(`conv${i}`)} only={view.at === 'conv' && view.layer === i ? view.row : null} active={view.at === 'conv' && view.layer === i ? view.row : null} onOpen={(r) => setView({ at: 'conv', layer: i, row: r })} />
          {now(convX(i), CW, `conv${i}`)}
        </div>
      ))}
      <Label x={START + CW / 2} y={64} w={58} name="What and where" dim={dim('start')} />
      <Strips x={START} y={TOP} w={CW} h={SH} pitch={PITCH} rows={f.start} limit={limits.start} names={(r) => `Before block 1, number ${m.dims[r]}`} dim={dim('start')} active={view.at === 'start' ? view.row : null} onOpen={(r) => setView({ at: 'start', row: r })} />
      {now(START, CW, 'start')}

      <At x={blockX(0) - 4} y={18} w={blockX(12) - blockX(0) + 4} className="w2-group" dim={!home && view.at !== 'block'}>
        Twelve Transformer blocks
        <small>768 numbers per step. Click one</small>
      </At>
      {f.blocks.map((x, i) => (
        <Thin key={i} x={blockX(i)} rows={x.out} limit={limits.blocks[i]} n={i + 1} dim={dim('blocks')} onOpen={() => setLayer(i + 1)} y={TOP} w={16} h={TALL} />
      ))}
      {layer > 0 && <At x={blockX(layer - 1) - 3} y={TOP - 3} w={22} h={TALL + 6} className="w2-sheet" style={{ background: 'none', border: '2px solid var(--ink)', pointerEvents: 'none' }} dim={dim('blocks')} />}
      <At x={blockX(0)} y={TOP + TALL + 24} dim={!home && view.at !== 'block'}>
        <span className="w2-field" style={{ gap: 8, whiteSpace: 'nowrap', flexWrap: 'nowrap' }}>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'block', row: 3 })}>
            Sum in block {layer || 1}
          </button>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} data-on={layer === 0 || undefined} onClick={() => setLayer(0)}>
            Before the blocks
          </button>
        </span>
      </At>

      {/* The square */}
      <At x={SQ.x - 30} y={18} w={SQ.size + 60} className="w2-group" dim={dim('square')}>
        How alike are two moments, {after}?
        <small>All {N} moments of both recordings. Neighbours: {num(near)} on average</small>
      </At>
      {['first recording', 'second recording'].map((t, i) => (
        <At key={t} x={SQ.x + (i * SQ.size) / 2} y={SQ.y - 18} w={SQ.size / 2} className="w2-side" style={{ textAlign: 'center' }} dim={dim('square')}>
          {t}
        </At>
      ))}
      <At x={SQ.x} y={SQ.y} w={SQ.size} h={SQ.size} dim={dim('square')}>
        <TimeMatrix
          nav
          data={square}
          rows={N}
          size={SQ.size}
          row={a}
          col={b}
          scale="signed"
          limit={0.9}
          label={`How alike any two moments are, ${after}. The picked two: ${num(square[a * N + b])}. Arrow keys move, Enter opens the sum.`}
          onPick={(r, c) => {
            setA(r);
            setPicked({ a: r, b: c });
          }}
          onEnter={() => {
            setLayer(m.layer);
            setView({ at: 'alike' });
          }}
        />
        <i className="hb-half" style={{ left: sq(T) - 0.75, top: 0, width: 1.5, height: '100%' }} />
        <i className="hb-half" style={{ top: sq(T) - 0.75, left: 0, height: 1.5, width: '100%' }} />
      </At>

      {/* Groups */}
      <At x={GR.x} y={18} w={GR.w} className="w2-group" dim={dim('groups')}>
        Twelve sound groups
        <small>Made here. Moments in first + second recording</small>
      </At>
      {sizes.map(([p, q], g) => (
        <At key={g} x={GR.x} y={72 + g * 26.5} w={GR.w} dim={dim('groups')}>
          <button type="button" className="hb-group" data-nav="" tabIndex={-1} aria-pressed={g === group} aria-label={`Group ${g + 1}: ${p} moments in the first recording, ${q} in the second`} onClick={() => pick(m.group.indexOf(g))}>
            <b>{g + 1}</b>
            <span aria-hidden="true">
              <i style={{ width: `${(p / most) * 96}%` }} />
              <i style={{ width: `${(q / most) * 96}%` }} />
            </span>
            <small>
              {p} + {q}
            </small>
          </button>
        </At>
      ))}
      <At x={GR.x} y={402} dim={dim('groups')}>
        <span className="w2-field" style={{ gap: 8, flexWrap: 'nowrap' }}>
          <PlayButton clip={together} name={`all moments of group ${group + 1}, one after the other`}>
            Group {group + 1}
          </PlayButton>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'map' })}>
            How groups are made
          </button>
        </span>
      </At>

      {/* Both recordings with their group numbers */}
      {clips.map((c, i) => (
        <div key={c.id}>
          <At x={LANE.x} y={laneY(i)} dim={dim('lanes')}>
            <Wave data={c.sound.channels[0]} rate={m.rate} w={LANE.w} h={38} label={`The ${['first', 'second'][i]} recording: ${m.clips[i].words}`} clip={c} />
          </At>
          <Lane x={LANE.x} y={laneY(i) + 42} w={LANE.w} alike={square.subarray(a * N + i * T, a * N + (i + 1) * T)} groups={m.group} base={i * T} picked={a} other={b} name={`Sound groups of the ${['first', 'second'][i]} recording`} dim={dim('lanes')} onPick={pick} onEnter={() => setView({ at: 'group' })} />
          <At x={LANE.x} y={laneY(i) + 72} dim={dim('lanes')}>
            <Pieces pieces={pieces[i]} clip={c} to={m.seconds} w={LANE.w} h={22} label="Letters that Wav2Vec2 read there. A click plays the moment" />
          </At>
        </div>
      ))}
      <At x={LANE.x} y={laneY(1) + 98} dim={dim('lanes')}>
        <TimeAxis to={m.seconds} w={LANE.w} />
      </At>
      {home && (
        <Note x={LANE.x} y={736} w={760}>
          Numbers are groups. Colour: how alike a moment is to the picked one. Yellow line: the same group. Small letters: read by Wav2Vec2, not by HuBERT.
        </Note>
      )}
      <At x={LANE.x + 800} y={738} className="w2-side" dim={!home}>
        <Key low="unlike" high="alike" />
      </At>

      {view.at === 'conv' && <ConvCard x={convX(view.layer) + 62} y={64} model={model} clip={pack} front={f} sound={clip.sound.channels[0]} layer={view.layer} row={view.row} step={local} onRow={(row) => setView({ ...view, row })} onClose={back} />}
      {view.at === 'start' && <StartCard x={START + 60} y={110} model={model} front={f} row={view.row} step={local} onRow={(row) => setView({ at: 'start', row })} onClose={back} />}
      {view.at === 'block' && <BlockCard x={740} y={90} model={model} front={f} block={Math.max(0, layer - 1)} row={view.row} step={local} onRow={(row) => setView({ at: 'block', row })} onClose={back} />}
      {view.at === 'alike' && <AlikeCard x={SQ.x - 570} y={70} model={model} clips={clips} a={a} b={b} onClose={back} />}
      {view.at === 'group' && <GroupCard x={GR.x - 530} y={70} model={model} clips={clips} t={a} onT={pick} onClose={back} />}
      {view.at === 'map' && <MapCard x={GR.x - 570} y={50} model={model} group={group} onGroup={(g) => pick(m.group.indexOf(g))} onClose={back} />}
      {view.at === 'hide' && <HideCard x={200} y={60} model={model} clip={clip} at={quiet} onAt={setQuiet} onClose={back} />}
    </Stage>
  );
}
