import { useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, pct, reducedMotion, usePack } from '../../ui';
import { PlayButton, Spectrogram, TimeAxis, Volume, Wave, position, useSounds, usePlaying, useStopOn, type Clip } from '../tacotron2/sound';
import { Pager, Strips, TimeMatrix, bringIn, toMatrix, usual } from '../wav2vec2/kit';
import { rowsOf } from '../rnnt/data';
import { Article } from './Article';
import { sameWords, square, view as look, type Meta } from './data';
import { LayerCard, LiveCard, LookCard, WayCard, clock, wayName } from './parts';

type View = { at: 'home' } | { at: 'look' } | { at: 'layer'; row: number } | { at: 'way' } | { at: 'live' } | { at: 'window' } | { at: 'panel' };

/* Board, in design pixels */
const W = 1440;
const H = 776;
const TOP = 112;
const PITCH = 31;
const SH = 24;
const TALL = PITCH * 9 + SH;
const midY = (r: number) => TOP + r * PITCH + SH / 2;
const PIC = { x: 20, w: 126 };
const STEP = 172;
const FIRST = 224;
const THIN = 13;
const PANEL = 306;
const SQ = 272;
const WAY = { x: 962, w: 458 };
const LANE = { x: 24, w: 1392, y: 532 };

const TOUR: Array<TourStep & { view: View; at?: number; go?: boolean; way?: string; layer?: number }> = [
  { view: { at: 'home' }, title: 'Hearing in short pieces', text: 'A normal Transformer needs the whole recording before it starts. This one listens live. It takes 160 ms of sound at a time and works on it right away.' },
  { view: { at: 'window' }, at: 0.5, title: 'The window', text: 'Yellow is the new piece. It may also use the last 1.2 seconds, which are stored, and 40 ms of the future. That is all it can hear.' },
  { view: { at: 'window' }, go: true, title: 'The window moves on', text: 'With every new piece the window slides along. Watch the words appear. Nothing older is worked out again.' },
  { view: { at: 'panel' }, at: 1, title: 'A staircase', text: 'Each row is a step, and shows which steps it listens to. The empty parts are not allowed: too old, or not heard yet. So the picture is a staircase.' },
  { view: { at: 'look' }, at: 0.6, title: 'One row, up close', text: 'Here is one step with all the places it may use. Some heads look at the far past, some only at their own piece, some at the step ahead. Try the arrows.' },
  { view: { at: 'layer', row: 2 }, title: 'Twenty layers', text: 'Each layer adds the news from its window and then the work of an MLP. Every layer looks back 1.2 seconds again, so news can travel on from much earlier.' },
  { view: { at: 'live' }, title: 'Live costs nothing', text: 'We ran it both ways: the whole recording in one go, and piece by piece. The results are the same, because the window is the same.' },
  { view: { at: 'way' }, way: '0', title: 'Take away the past', text: 'How much past does it need? With none it writes nothing. Click through the lengths and see the text come back.' },
  { view: { at: 'way' }, way: 'all', title: 'More is not better', text: 'What if it hears everything at once? It fails. The model only learned to work with its small window.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('emformer/model');
  return pack ? <Explainer model={pack} /> : <>{gate}</>;
}

function Explainer({ model }: { model: Pack<Meta> }) {
  const m = model.meta;
  const [id, setId] = useState(m.clips[0].id);
  const { pack, gate } = usePack<unknown>(`emformer/${id}`);
  const { sounds, failed, retry } = useSounds([`emformer/${id}.wav`]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [way, setWay] = useState('0');
  const [cue, setCue] = useState<{ n: number; at?: number; go?: boolean }>({ n: 0 });
  useStopOn(id);
  const clip = useMemo<Clip | null>(() => (sounds ? { id, sound: sounds[0] } : null), [sounds, id]);
  return (
    <NetPage
      title="Emformer Explainer"
      tagline="Learn how a Transformer listens live, in short pieces"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const step = s === null ? null : TOUR[s];
        setView(step ? step.view : { at: 'home' });
        if (step?.way) setWay(step.way);
        setCue((c) => ({ n: c.n + 1, at: step?.at, go: step?.go }));
      }}
      controls={
        <span className="w2-field">
          <Choice label="Recording" value={id} onChange={setId} options={m.clips.map((c, i) => ({ value: c.id, label: ['I had that curiosity', 'I really was afraid'][i], title: c.words }))} />
          <PlayButton plain clip={clip} name="the recording, and the window moves along">
            Listen live
          </PlayButton>
          <Volume />
          <button type="button" className="w2-open" data-on={view.at === 'way' || undefined} onClick={() => setView(view.at === 'way' ? { at: 'home' } : { at: 'way' })}>
            Change the window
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

function Board({ model, pack, clip, view, setView, way, setWay, cue }: { model: Pack<Meta>; pack: Pack<unknown>; clip: Clip; view: View; setView: (v: View) => void; way: string; setWay: (w: string) => void; cue: { n: number; at?: number; go?: boolean } }) {
  const m = model.meta;
  const k = m.clips.find((c) => c.id === clip.id)!;
  const T = k.steps;
  const S = T / m.segment;
  const start = Math.floor(S * 0.6) * m.segment + m.segment - 1;
  const [t, setT] = useState(start);
  const [col, setCol] = useState(0);
  const [layer, setLayer] = useState(m.open);
  const [head, setHead] = useState(0);
  const [going, setGoing] = useState(false);
  const shown = useRef(cue.n);
  shown.current = cue.n;
  const v = look(m, t);
  const heard = v.ahead; // steps heard so far
  const place = (s: number) => setT(Math.min(S - 1, Math.max(0, s)) * m.segment + m.segment - 1);

  // The window follows the sound while it plays.
  const playing = usePlaying();
  const live = playing?.timeline === clip.id;
  useEffect(() => {
    if (!live) return;
    setGoing(false);
    const id = setInterval(() => {
      const p = position();
      // A piece can be worked on once it and 40 ms more have been heard.
      if (p !== null) place(Math.floor((p - 0.04) / 0.16) - 1);
    }, 60);
    return () => clearInterval(id);
  }, [live]);
  useEffect(() => {
    if (!going) return;
    const id = setTimeout(() => {
      // A tour step may have moved the window while this was waiting.
      if (shown.current !== cue.n) return;
      if (v.s + 1 < S) place(v.s + 1);
      else setGoing(false);
    }, 320);
    return () => clearTimeout(id);
  });
  useEffect(() => {
    if (!cue.n) return;
    const still = reducedMotion();
    if (cue.go) place(still ? S - 1 : 0);
    else place(cue.at === undefined ? Math.floor(S * 0.6) : Math.round(cue.at * (S - 1)));
    setGoing(!!cue.go && !still);
    setLayer(m.open);
  }, [cue.n]);
  useEffect(() => {
    if (view.at === 'window' || view.at === 'panel') bringIn('.w2-matrix', 40);
  }, [view, cue.n]);

  const d = useMemo(
    () => ({
      mel: { data: pack.get('mel').data, rows: 80, cols: pack.get('mel').shape[1] },
      first: rowsOf(pack.get('first')),
      out: Array.from({ length: m.layers }, (_, i) => rowsOf(pack.get('out'), i)),
      enc: rowsOf(pack.get('enc')),
    }),
    [pack, m],
  );
  const limits = useMemo(() => ({ first: usual(d.first), out: d.out.map((l) => usual(l)), enc: usual(d.enc) }), [d]);
  const map = useMemo(() => square(m, pack, layer, head, heard), [m, pack, layer, head, heard]);
  const whole = useMemo(() => square(m, pack, layer, head, T), [m, pack, layer, head, T]);
  const limit = useMemo(() => usual([whole.filter((x) => x > 0)], 0.985), [whole]);
  useEffect(() => {
    let best = 0;
    for (let j = 1; j < T; j++) if (whole[t * T + j] > whole[t * T + best]) best = j;
    setCol(best);
  }, [t, whole, T]);

  const home = view.at === 'home';
  const near: Record<string, string[]> = { window: ['lane', 'panel', 'layers'], panel: ['panel', 'lane'], look: ['panel', 'lane'], layer: ['panel', 'layers'], way: ['ways'], live: ['lane'] };
  const lit = (p: string) => home || near[view.at].includes(p);
  const dim = (p: string) => !lit(p);
  const state = (p: string) => (home ? 'idle' : lit(p) ? 'on' : 'off') as 'idle' | 'on' | 'off';
  const back = () => setView({ at: 'home' });
  const layerX = (i: number) => FIRST + i * THIN + (i > layer ? PANEL - THIN + 10 : 0);
  const panelX = layerX(layer);
  const outX = layerX(m.layers - 1) + (layer === m.layers - 1 ? PANEL : THIN) + 24;
  const cover = (x: number, w: number, y = TOP, h = TALL) => (heard < T ? <At x={x + (heard / T) * w} y={y} w={w - (heard / T) * w} h={h} className="em-cover" /> : null);
  const written = k.said.filter(([s]) => s < heard).map((s) => s[1]).join('').replaceAll('▁', ' ').trim();
  const px = (s: number) => (s / T) * LANE.w;
  const words = k.text.split(' ').length;
  const stairs = useMemo(() => {
    const f = SQ / T;
    let left = `M0 0`;
    let right = `M${m.segment * f + m.ahead * f} 0`;
    for (let s = 0; s < S; s++) {
      const y1 = (s + 1) * m.segment * f;
      left += `H${Math.max(0, s * m.segment - m.left) * f}V${y1}`;
      right += `H${Math.min(T, (s + 1) * m.segment + m.ahead) * f}V${y1}`;
    }
    return [left, right];
  }, [T, S, m]);

  return (
    <Stage width={W} height={H} label="Emformer: a Transformer that hears in short pieces" onBack={back}>
      <Wires width={W} height={H}>
        {Array.from({ length: 10 }, (_, r) => (
          <g key={r}>
            <Wire d={curve(PIC.x + PIC.w, TOP + TALL / 2, STEP, midY(r))} state={state('layers')} />
            <Wire d={`M${STEP + 34} ${midY(r)}H${FIRST}`} state={state('layers')} />
            <Wire d={`M${outX - 18} ${midY(r)}H${outX}`} state={state('layers')} />
            <Wire d={curve(outX + 50, midY(r), WAY.x - 16, TOP + TALL / 2)} state={state('out')} />
          </g>
        ))}
        <Wire d={`M${WAY.x - 16} ${TOP + TALL / 2}V488H${LANE.x + px(v.own + 2)}V${LANE.y - 24}`} state={home ? 'on' : 'off'} color="color-mix(in srgb, var(--share) 45%, transparent)" width={2} />
      </Wires>

      {/* Sound */}
      <Label x={PIC.x + PIC.w / 2} y={68} w={136} name="Sound in 80 pitches" size={`${d.mel.cols} frames`} dim={dim('pic')} />
      <At x={PIC.x} y={TOP} dim={dim('pic')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={PIC.w} h={56} label={`The recording: ${k.words}`} clip={clip} />
      </At>
      <At x={PIC.x} y={TOP + 66} dim={dim('pic')}>
        <Spectrogram picture={d.mel} w={PIC.w} h={TALL - 66} to={k.seconds} limit={2.5} label="Loudness in 80 pitch bands, low at the bottom" clip={clip} />
      </At>
      {cover(PIC.x, PIC.w)}
      <Label x={STEP + 17} y={68} w={60} name="Steps" size={`${T}`} dim={dim('layers')} />
      <Strips x={STEP} y={TOP} w={34} h={SH} pitch={PITCH} rows={d.first} limit={limits.first} names={(r) => `Before layer 1, number ${m.dims[r]}`} dim={dim('layers')} />
      {cover(STEP, 34)}

      {/* Layers */}
      <At x={FIRST} y={18} w={outX - FIRST - 20} className="w2-group" dim={!home && !lit('panel')}>
        Twenty Transformer layers
        <small>512 numbers for every 40 ms. Click a column to open it</small>
      </At>
      {d.out.map((rows, i) =>
        i === layer ? null : <Column key={i} x={layerX(i)} rows={rows} limit={limits.out[i]} n={i + 1} upTo={heard / T} dim={dim('layers')} onOpen={() => { setLayer(i); toMatrix(); }} />,
      )}
      <At x={panelX} y={TOP - 34} w={PANEL} h={TALL + 88} className="w2-sheet" dim={dim('panel')} />
      <Label x={panelX + 44} y={TOP - 26} w={80} name={`Layer ${layer + 1}`} strong dim={dim('panel')} />
      <At x={panelX + 128} y={TOP - 29} dim={dim('panel')}>
        <Pager name="Head" value={head} count={m.heads} onChange={setHead} />
      </At>
      <At x={panelX + 17} y={TOP + 8} w={SQ} h={SQ} dim={dim('panel')}>
        <TimeMatrix
          nav
          data={map}
          rows={T}
          size={SQ}
          row={t}
          col={col}
          limit={limit}
          label={`Who listens to which step in layer ${layer + 1}, head ${head + 1}. ${clock(t)} takes ${pct(whole[t * T + col])} from ${clock(col)}. Arrow keys move, Enter opens layer ${m.open + 1} up close.`}
          onPick={(r, c) => {
            setT(r);
            setTimeout(() => setCol(c));
          }}
          onEnter={() => {
            setLayer(m.open);
            setView({ at: 'look' });
          }}
        />
        <svg className="em-stairs" width={SQ} height={SQ} aria-hidden="true">
          <path d={stairs[0]} />
          <path d={stairs[1]} />
        </svg>
      </At>
      <At x={panelX + 17} y={TOP + SQ + 14} w={SQ} className="w2-side" dim={dim('panel')}>
        Rows listen, columns are heard. <b>{clock(t)}</b> takes <b>{pct(whole[t * T + col])}</b> from <b>{clock(col)}</b>.
      </At>
      <At x={panelX + 17} y={TOP + TALL + 18} dim={dim('panel')}>
        <span className="w2-field" style={{ gap: 8, flexWrap: 'nowrap' }}>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => { setLayer(m.open); setView({ at: 'look' }); }}>
            One row up close
          </button>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'layer', row: 2 })}>
            Add and MLP
          </button>
        </span>
      </At>
      <Label x={outX + 25} y={68} w={70} name="Heard" size="1,024" dim={dim('out')} />
      <Strips x={outX} y={TOP} w={50} h={SH} pitch={PITCH} rows={d.enc} limit={limits.enc} names={(r) => `Heard, number ${m.outs[r]}`} dim={dim('out')} />
      {cover(outX, 50)}

      {/* Other windows */}
      <At x={WAY.x} y={18} w={WAY.w} className="w2-group" dim={dim('ways')}>
        How much past does it need?
        <small>Words as in the normal text, when we change the window. Click one</small>
      </At>
      {[...m.back.map(String), 'late', 'all'].map((w, i) => {
        const n = sameWords(k.ways[w], k.text);
        return (
          <At key={w} x={WAY.x} y={76 + i * 32 + (i >= m.back.length ? 12 : 0)} w={WAY.w} dim={dim('ways')}>
            <button type="button" className="em-ways" data-nav="" tabIndex={-1} data-on={(view.at === 'way' ? w === way : Number(w) === m.left) || undefined} aria-label={`${wayName(w)}: ${n} of ${words} words`} onClick={() => { setWay(w); setView({ at: 'way' }); }}>
              <b>{wayName(w)}</b>
              <span aria-hidden="true">
                <i style={{ width: `${(n / words) * 100}%` }} />
              </span>
              <small>{Number(w) === m.left ? 'normal' : `${n} of ${words}`}</small>
            </button>
          </At>
        );
      })}

      {/* The window over the sound */}
      <At x={LANE.x} y={LANE.y} w={LANE.w} h={64} dim={dim('lane')}>
        <Wave data={clip.sound.channels[0]} rate={m.rate} w={LANE.w} h={64} label="The recording, wide" clip={clip} />
        {v.own > 0 && (
          <i className="em-zone" data-zone="past" style={{ left: px(v.first), width: px(v.own - v.first) }}>
            {px(v.own - v.first) > 170 && <span style={{ left: 0 }}>Stored: the last {(m.left * 0.04).toFixed(1)} s</span>}
          </i>
        )}
        <i className="em-zone" data-zone="own" style={{ left: px(v.own), width: px(m.segment) }} />
        {v.ahead < T && (
          <i className="em-zone" data-zone="ahead" style={{ left: px(v.ahead), width: px(m.ahead) }}>
            <span style={{ [v.s > S * 0.75 ? 'right' : 'left']: 0 }}>New: 160 ms, ahead: 40 ms</span>
          </i>
        )}
      </At>
      <At x={LANE.x} y={LANE.y + 68} dim={dim('lane')}>
        <TimeAxis to={k.seconds} w={LANE.w} />
      </At>
      {k.said.map(([s, w], i) => (
        <At key={i} x={LANE.x + px(s)} y={LANE.y + 92 + (i % 2) * 17} dim={dim('lane')}>
          <span className="em-word" data-later={s >= heard || undefined}>
            {w.replace('▁', '')}
          </span>
        </At>
      ))}
      <At x={LANE.x} y={674} w={LANE.w} className="w2-text" dim={dim('lane')}>
        {written || '…'}
      </At>
      <At x={LANE.x} y={722} dim={dim('lane')}>
        <span className="w2-field" style={{ flexWrap: 'nowrap', gap: 12 }}>
          <PlayButton clip={clip} name="the recording, and the window moves along">
            Listen live
          </PlayButton>
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => { if (!going && v.s === S - 1) place(0); setGoing(!going); }}>
            {going ? 'Pause' : 'Go on without sound'}
          </button>
          <Pager name="Piece" value={v.s} count={S} onChange={(s) => { setGoing(false); place(s); }} />
          <button type="button" className="w2-open" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'live' })}>
            Live or at once?
          </button>
        </span>
      </At>
      {home && (
        <>
          <Note x={LANE.x + 610} y={716} w={330}>
            Words stand where the model writes them. That can be a little after they are said.
          </Note>
          <At x={LANE.x + 965} y={728} className="w2-side">
            <Key scale="share" low="0%" high="more" />
          </At>
        </>
      )}

      {view.at === 'look' && <LookCard x={panelX + PANEL + 20} y={64} m={m} clip={pack} head={head} t={t} onHead={setHead} onT={setT} onClose={back} />}
      {view.at === 'layer' && <LayerCard x={panelX + PANEL + 20} y={90} m={m} model={model} clip={pack} layer={layer} row={view.row} t={t} onRow={(row) => setView({ at: 'layer', row })} onClose={back} />}
      {view.at === 'way' && <WayCard x={340} y={60} m={m} k={k} clip={pack} way={way} onWay={setWay} onClose={back} />}
      {view.at === 'live' && <LiveCard x={300} y={90} m={m} k={k} onClose={back} />}
    </Stage>
  );
}

/** A closed layer. What has not been heard yet stays empty. */
function Column({ x, rows, limit, n, upTo, dim, onOpen }: { x: number; rows: Float32Array[]; limit: number; n: number; upTo: number; dim?: boolean; onOpen: () => void }) {
  const data = useMemo(() => {
    const out = new Float32Array(rows.length * 10);
    rows.forEach((r, i) => {
      for (let c = 0; c < 10; c++) if ((c + 0.5) / 10 <= upTo) out[i * 10 + c] = r[Math.floor(((c + 0.5) * r.length) / 10)];
    });
    return out;
  }, [rows, upTo]);
  return (
    <>
      <Label x={x + 5} y={92} w={14} name={n % 2 || n === 20 ? <span style={{ fontSize: 9.5 }}>{n}</span> : ''} dim={dim} />
      <Neuron x={x} y={TOP} size={10} height={TALL} data={data} rows={rows.length} cols={10} limit={limit} label={`Layer ${n}. Open it`} dim={dim} onOpen={onOpen} />
    </>
  );
}
