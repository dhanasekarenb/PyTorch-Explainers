import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Key, maxAbs, num, pct, reducedMotion, usePack } from '../../ui';
import { Answers, WhyCard } from '../video-resnet/parts';
import { ClipPicker, Credits, PlayButton, Shot, Strip, useFilm, type Film } from '../video-resnet/video';
import { LengthCard, MODULE_CARD, ModuleCard, MomentCard, PATH_NAMES, POOLS, PoolCard, RunChoice, StemCard, type Tab } from './Cards';
import { FILM, LANE, MODULE_DEPTH, PATHS, ROWS, RUNS, SIDE, at as shown, buildNet, filmOf, frameOf, framesSeen, lanes, stepOf, type ClipMeta, type ModelMeta, type Net, type StemKey, type Step } from './data';
import './s3d.css';

type View = { at: 'home' } | { at: 'stem'; id: StemKey; row: number } | { at: 'pool'; index: number } | { at: 'module'; index: number; row: number; tab: Tab } | { at: 'moments' } | { at: 'length' } | { at: 'why'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; clip?: number; run?: string; film?: number }> = [
  { view: { at: 'home' }, open: 0, title: 'This is all of S3D', text: 'A clip of 64 frames goes in on the left. The name of an action comes out on the right. In between are nine modules, from 3b to 5c. One is drawn wide, the others thin.' },
  { view: { at: 'stem', id: 'space1', row: 3 }, open: 0, title: 'Look at space', text: 'The first filter covers 7×7 pixels of one frame. It finds edges and spots of light. It works on every frame in the same way.' },
  { view: { at: 'stem', id: 'time1', row: 3 }, open: 0, title: 'Look at time', text: 'The next filter stays on one spot and covers 7 frames. It moves two frames at a time, so 32 steps are left of the 64.' },
  { view: { at: 'home' }, open: 2, title: 'Four paths side by side', text: 'A module sends its input through four paths at once, as in GoogLeNet. Each path looks at it in its own way. The module does not choose one: it keeps all results.' },
  { view: { at: 'module', index: 2, row: 3, tab: 'one' }, open: 2, title: 'First make it small', text: 'The long paths start with a 1×1 filter. It turns 480 maps into 96, so the next filter has much less to do.' },
  { view: { at: 'module', index: 2, row: 3, tab: 'space' }, open: 2, title: 'Then space', text: 'A 3×3 filter looks at nine cells inside one step in time.' },
  { view: { at: 'module', index: 2, row: 3, tab: 'time' }, open: 2, title: 'Then time', text: 'A filter of three steps looks at one spot before, now and after. Together the two cover space and time.' },
  { view: { at: 'module', index: 2, row: 3, tab: 'count' }, open: 2, title: 'Fewer weights', text: 'This split saves weights. Compare the two columns. At the end the four results are put in one pile.' },
  { view: { at: 'moments' }, open: 8, clip: 2, film: 6, left: true, title: 'A score for every moment', text: 'S3D gives scores to seven moments and takes the mean. This clip shows waves and no person. The middle moments look like “making bed”, so the answer is unsure.' },
  { view: { at: 'length' }, open: 8, clip: 0, run: 'every4', left: true, title: 'Give it fewer frames', text: 'The network accepts clips of other lengths. With every fourth frame, the horse seems to move four times as fast, and the answer becomes sled dog racing. Try the other choices.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('s3d/model');
  return model.pack ? <S3D model={model.pack} /> : <>{model.gate}</>;
}
function S3D({ model }: { model: Pack<ModelMeta> }) {
  const { clips } = model.meta;
  const [id, setId] = useState(clips[0].id);
  const { pack, gate } = usePack<ClipMeta>(`s3d/${id}`);
  const last = useRef<Pack<ClipMeta> | null>(null);
  if (pack) last.current = pack;
  const clip = last.current;
  const net = useMemo(() => clip && buildNet(model, clip), [model, clip]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(0);
  const [run, setRun] = useState('all');
  const film = useFilm(FILM, 7, 260);
  const thumbs = model.get('thumbs').data;
  return (
    <NetPage
      title="S3D Explainer"
      tagline="See four paths look at space and at time"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setRun(t?.run ?? 'all');
        if (!t) return;
        setOpen(t.open);
        if (t.film !== undefined) film.set(t.film);
        setId(clips[t.clip ?? 0].id);
      }}
      controls={
        <>
          <ClipPicker clips={clips} value={id} onChange={setId} thumb={(k) => <Shot pixels={thumbs} side={56} at={clips.findIndex((c) => c.id === k)} />} />
          <PlayButton film={film} />
          <RunChoice
            run={run}
            onRun={(r) => {
              setRun(r);
              if (r !== 'all') setView({ at: 'length' });
            }}
          />
        </>
      }
      article={<Reading model={model} clip={clip} />}
    >
      {clip && net ? <Board {...{ model, clip, net, view, setView, open, setOpen, film, run, setRun }} /> : gate}
    </NetPage>
  );
}

/* ---------------------------------------------------------------- geometry */
const W = 1600;
const H = 846;
const S = 40;
const S1 = 34;
const TOP = 112;
const rowY = (r: number) => TOP + r * 45 + LANE[r] * 27;
const midY = (r: number) => rowY(r) + S / 2;
const BOTTOM = rowY(ROWS - 1) + S;
const evenMid = (r: number) => TOP + S / 2 + (r * (BOTTOM - TOP - S)) / (ROWS - 1);
const CENTER = (TOP + BOTTOM) / 2;
const INPUT = { x: 18, s: 92 };
const STEM: Array<{ id: StemKey; x: number; name: string; kind: string; size: string; maps: number; side: number; steps: number }> = [
  { id: 'space1', x: 152, name: 'space', kind: 'space', size: '1×7×7', maps: 64, side: 112, steps: 64 },
  { id: 'time1', x: 208, name: 'time', kind: 'time', size: '7×1×1', maps: 64, side: 112, steps: 32 },
  { id: 'one', x: 296, name: '1×1', kind: 'one', size: '1×1×1', maps: 64, side: 56, steps: 32 },
  { id: 'space2', x: 352, name: 'space', kind: 'space', size: '1×3×3', maps: 192, side: 56, steps: 32 },
  { id: 'time2', x: 408, name: 'time', kind: 'time', size: '3×1×1', maps: 192, side: 56, steps: 32 },
];
const FROM = 486;
const TO = 1376;
const WIDE = 300;
const GAP = 34;
const AVG_X = 1394;
const OUT_X = 1440;
const thinW = (TO - FROM - WIDE - 2 * GAP) / 8;
const COLS: Record<Step, number> = { one: 0, space: 1, time: 2, pool: 1 };
const PILE = 0.17;
function layout(open: number) {
  let x = FROM;
  return Array.from({ length: 9 }, (_, i) => {
    const wide = i === open;
    const w = wide ? WIDE : thinW;
    const g = { wide, x0: x, x1: x + w, s: wide ? S : 32, cols: [x + 38, x + 116, x + 194], out: wide ? x + 194 : x + (w - 32) / 2 - 3 };
    x += w + (i === 1 || i === 6 ? GAP : 0);
    return g;
  });
}
/** The column of a step: the last one of a path always stands at the end. */
const colOf = (lane: number, step: Step) => (step === PATHS[lane].at(-1) ? 2 : COLS[step]);
const strong = (maps: ArrayLike<number>[]) => {
  const some: number[] = [];
  for (const m of maps) for (let i = 0; i < m.length; i += 13) if (m[i]) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.98)] || 1;
};
function Time({ film, steps, w }: { film: number; steps: number; w: number }) {
  return (
    <span className="s3-time" style={{ width: w }} role="img" aria-label={`${steps} steps in time, step ${stepOf(film, steps) + 1} is shown`}>
      <i style={{ left: `${(stepOf(film, steps) / steps) * 100}%`, width: `${100 / steps}%` }} />
    </span>
  );
}

interface BoardProps {
  model: Pack<ModelMeta>;
  clip: Pack<ClipMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (i: number) => void;
  film: Film;
  run: string;
  setRun: (r: string) => void;
}
const ALL = Array.from({ length: ROWS }, (_, r) => r);
function Board({ model, clip, net, view, setView, open, setOpen, film, run, setRun }: BoardProps) {
  const m = model.meta;
  const { classes } = clip.meta;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const at = useMemo(() => layout(open), [open]);
  const t = film.at;
  const mod = view.at === 'module' ? view : null;
  const stem = view.at === 'stem' ? view : null;
  const end = view.at === 'why' || view.at === 'moments';
  const pixels = clip.get('pixels').data;
  const moment = Math.min(6, t >> 1);
  const average = clip.get('average').data;
  const limits = useMemo(
    () => ({
      stem: Object.fromEntries(STEM.map((c) => [c.id, strong(net.stem[c.id].data)])),
      modules: net.modules.map((rows) => {
        const all = (s: Step) => rows.flatMap((r) => (r[s] ? [r[s]!.data] : []));
        return { one: strong(all('one')), space: strong(all('space')), time: strong(all('time')), pool: strong(all('pool')), out: strong(rows.map((r, i) => r[PATHS[LANE[i]].at(-1)!]!.data)) };
      }),
      average: maxAbs(average),
    }),
    [net, average],
  );

  // A card is about one moment: show that moment everywhere.
  useEffect(() => {
    if (stem) film.set(filmOf(net.stem[stem.id].sums[stem.row].t, STEM.find((c) => c.id === stem.id)!.steps));
    if (mod && mod.tab !== 'count') {
      const cell = net.modules[mod.index][mod.row][mod.tab];
      const s = cell?.sum ?? cell?.peak;
      if (s) film.set(filmOf(s.t, m.modules[mod.index].steps));
    }
  }, [view, net]); // eslint-disable-line react-hooks/exhaustive-deps

  const board = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: open === 0 ? 0 : ((at[open].x0 - 60) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const openModule = (i: number) => {
    setOpen(i);
    setView({ at: 'home' });
  };
  const openCard = (index: number, row: number, tab: Tab) => {
    setOpen(index);
    setView({ at: 'module', index, row, tab });
  };
  const ORDER = STEM.map((c) => c.id);
  const stemOn = (id: StemKey, r: number) => home || (!!stem && ((stem.id === id && stem.row === r) || (ORDER.indexOf(id) === ORDER.indexOf(stem.id) - 1 && (stem.id === 'one' || stem.row === r))));
  const own = (k: number) => home || mod?.index === k || (end && k === 8);
  const bright = (k: number, r: number, step?: Step) => {
    if (home || (end && k === 8)) return true;
    if (!mod || mod.index !== k) return false;
    if (mod.tab === 'count') return true;
    if (LANE[r] !== LANE[mod.row]) return false;
    return !step || r === mod.row;
  };
  const poolOn = (j: number) => home || (view.at === 'pool' && view.index === j);
  const upto = stem ? { space1: 0, time1: 1, one: 1, space2: 1, time2: 2 }[stem.id] : MODULE_DEPTH[open];
  const seenSteps = stem ? STEM.find((c) => c.id === stem.id)!.steps : m.modules[open].steps;
  const range = framesSeen(upto, stepOf(t, seenSteps));
  const seen: [number, number] | null = end || view.at === 'length' || view.at === 'pool' ? null : [Math.floor(range[0] / 4), Math.floor(range[1] / 4)];
  const now = clip.meta.runs.find((r) => r.id === run)!;
  const changed = now.best[0][0] !== classes[0] ? { name: m.names[now.best[0][0]], prob: now.best[0][1] } : null;
  const inUse = new Set(m.runs[run]);
  const pools = [
    { x: 250, y: CENTER, size: 'space ½' },
    { x: 450, y: CENTER, size: 'space ½' },
    { x: at[1].x1 + 8, y: CENTER, size: 'space and time ½' },
    { x: at[6].x1 + 8, y: CENTER, size: 'space and time ½' },
  ];
  const state = home ? 'idle' : 'off';
  const pileOf = (k: number) => m.modules[k].out * PILE;
  const cardX = mod ? (at[mod.index].x1 + 20 + MODULE_CARD < W - 8 ? at[mod.index].x1 + 20 : at[mod.index].x0 - MODULE_CARD - 16) : 0;

  return (
    <Stage width={W} height={H} label="S3D, from 64 frames to an action" onBack={back}>
      <div className="s3-board" ref={board}>
        <Wires width={W} height={H}>
          {ALL.map((r) => (
            <g key={r}>
              <Wire d={curve(INPUT.x + INPUT.s + 14, CENTER, 152, evenMid(r))} state={stem?.id === 'space1' && stem.row === r ? 'on' : state} />
              {ALL.map((q) => (
                <g key={q}>
                  <Wire d={curve(152 + S1, evenMid(q), 208, evenMid(r))} state={stem?.id === 'time1' && stem.row === r ? 'on' : state} />
                  <Wire d={curve(270, CENTER + (q - 4.5) * 9, 296, evenMid(r))} state={stem?.id === 'one' && stem.row === r ? 'on' : state} />
                  <Wire d={curve(296 + S1, evenMid(q), 352, evenMid(r))} state={stem?.id === 'space2' && stem.row === r ? 'on' : state} />
                  <Wire d={curve(352 + S1, evenMid(q), 408, evenMid(r))} state={stem?.id === 'time2' && stem.row === r ? 'on' : state} />
                </g>
              ))}
              <Wire d={curve(208 + S1, evenMid(r), 250, CENTER + (r - 4.5) * 9)} state={stem?.id === 'one' ? 'idle' : state} />
              <Wire d={curve(408 + S1, evenMid(r), 450, CENTER + (r - 4.5) * 9)} state={state} />
            </g>
          ))}
          <Wire d={`M470 ${CENTER}H${FROM}`} state={home ? 'on' : 'off'} />
          {m.modules.map((_, k) => {
            const g = at[k];
            const from = CENTER;
            return (
              <g key={k}>
                {ALL.map((r) => {
                  const lane = LANE[r];
                  const path = PATHS[lane];
                  const s = bright(k, r) ? (home || end || mod?.tab === 'count' ? 'idle' : mod?.row === r ? 'on' : 'idle') : 'off';
                  return (
                    <g key={r}>
                      <Wire d={curve(g.x0, from, g.wide ? g.cols[colOf(lane, path[0])] : g.out, midY(r))} state={s} />
                      {g.wide &&
                        path.slice(1).flatMap((step, i) =>
                          (step === 'space' && path[i] === 'pool' ? [r] : lanes(lane)).map((q) => <Wire key={`${step}${q}`} d={curve(g.cols[colOf(lane, path[i])] + S, midY(q), g.cols[colOf(lane, step)], midY(r))} state={mod?.index === k && mod.tab === step && mod.row === r ? 'on' : s === 'off' ? 'off' : 'idle'} />),
                        )}
                      <Wire d={curve(g.out + g.s, midY(r), g.x1 - 6, CENTER + ((r - 4.5) / 10) * pileOf(k))} state={s} />
                    </g>
                  );
                })}
                {(k === 1 || k === 6) && <Wire d={`M${g.x1} ${CENTER}H${g.x1 + GAP}`} state={home ? 'on' : 'off'} />}
              </g>
            );
          })}
          {ALL.map((r) => (
            <g key={r}>
              <Wire d={curve(TO, CENTER + ((r - 4.5) / 10) * pileOf(8), AVG_X, evenMid(r))} state={home || end ? 'idle' : 'off'} />
              {classes.map((_, j) => (
                <Wire key={j} d={curve(AVG_X + 16, evenMid(r), OUT_X - 4, ansY(j))} state={view.at === 'why' && view.index === j ? 'on' : home || end ? 'idle' : 'off'} />
              ))}
            </g>
          ))}
        </Wires>

        <Label x={INPUT.x + INPUT.s / 2 + 5} y={CENTER - INPUT.s / 2 - 62} w={124} name="clip" size="(64, 224, 224, 3)" strong dim={!home && stem?.id !== 'space1'} />
        {[2, 1, 0].map((k) => (
          <At key={k} x={INPUT.x + k * 6} y={CENTER - INPUT.s / 2 - k * 6} w={INPUT.s} h={INPUT.s} className="s3-frame" dim={!home && stem?.id !== 'space1'}>
            <Shot pixels={pixels} side={SIDE} at={Math.min(FILM - 1, t + k)} />
          </At>
        ))}
        <Label x={INPUT.x + INPUT.s / 2} y={CENTER + INPUT.s / 2 + 8} w={120} name={`frame ${frameOf(t) + 1} of 64`} dim={!home && stem?.id !== 'space1'} />

        {STEM.map((c, i) => {
          const on = home || stem?.id === c.id;
          return (
            <div key={c.id}>
              <Label x={c.x + S1 / 2} y={TOP - 46} w={60} name={<span className="s3-kind" data-kind={c.kind}>{c.name}</span>} size={c.kind === 'one' ? undefined : c.size} dim={!on} />
              {net.stem[c.id].data.map((map, r) => (
                <Neuron key={r} x={c.x} y={evenMid(r) - S1 / 2} size={S1} data={shown(map, 28, t)} rows={28} cols={28} limit={limits.stem[c.id]} label={`${['First space', 'First time', 'First 1×1', 'Second space', 'Second time'][i]} filter ${net.stem[c.id].maps[r]}, step in time ${stepOf(t, c.steps) + 1} of ${c.steps}`} dim={!stemOn(c.id, r)} active={stem?.id === c.id && stem.row === r} onOpen={() => setView({ at: 'stem', id: c.id, row: r })} />
              ))}
              <At x={c.x - 11} y={BOTTOM + 8} w={56} className="s3-foot" dim={!on}>
                <span>{c.maps} maps</span>
                <span>
                  {c.side} × {c.side}
                </span>
                <Time film={t} steps={c.steps} w={48} />
                <span>{c.steps} steps</span>
              </At>
            </div>
          );
        })}
        {pools.map((p, j) => (
          <At key={j} x={p.x} y={p.y - 66} w={20} h={132} dim={!poolOn(j)}>
            <button type="button" data-nav="" tabIndex={-1} className="s3-pool" data-on={(view.at === 'pool' && view.index === j) || undefined} aria-label={`Max pooling ${POOLS[j].name}, ${p.size}`} title={POOLS[j].text} onClick={() => setView({ at: 'pool', index: j })}>
              <span>pool, {p.size}</span>
            </button>
          </At>
        ))}

        {m.modules.map((q, k) => {
          const g = at[k];
          const cx = (g.x0 + g.x1) / 2;
          return (
            <div key={k}>
              <Label x={cx} y={14} w={g.wide ? 300 : 58} name={g.wide ? `Module ${q.name}` : q.name} size={g.wide ? `${q.in} maps in, ${q.out.toLocaleString('en')} out` : undefined} strong={g.wide} dim={!own(k)} onClick={() => openModule(k)} />
              {g.wide &&
                [0, 1, 2, 3].map((lane) => (
                  <div key={lane}>
                    <At x={g.cols[0] - (lane === 0 || lane === 3 ? -10 : 33)} y={rowY(lanes(lane)[0]) + (lane === 0 || lane === 3 ? 33 : lane === 1 ? 78 : 33)} dim={!bright(k, lanes(lane)[0])}>
                      <span className="s3-lane" title={`Path ${lane + 1}: ${PATH_NAMES[lane]}`}>
                        {lane + 1}
                      </span>
                    </At>
                    {PATHS[lane].map((step) => (
                      <At key={step} x={g.cols[colOf(lane, step)] - 14} y={rowY(lanes(lane)[0]) - 19} w={S + 28} className="s3-over" dim={!bright(k, lanes(lane)[0])}>
                        <span className="s3-kind" data-kind={step}>
                          {{ one: '1×1', space: 'space', time: 'time', pool: 'pool' }[step]}
                        </span>
                      </At>
                    ))}
                  </div>
                ))}
              {net.modules[k].map((cell, r) => {
                const lane = LANE[r];
                return PATHS[lane].map((step) => {
                  const last = step === PATHS[lane].at(-1);
                  if (!g.wide && !last) return null;
                  const c = cell[step]!;
                  return (
                    <Neuron
                      key={`${r}${step}`}
                      x={g.wide ? g.cols[colOf(lane, step)] : g.out}
                      y={rowY(r) + (S - g.s) / 2}
                      size={g.s}
                      data={shown(c.data, q.side, t)}
                      rows={q.side}
                      cols={q.side}
                      limit={g.wide ? limits.modules[k][step] : limits.modules[k].out}
                      label={g.wide ? `Module ${q.name}, path ${lane + 1}, ${{ one: '1×1', space: 'space', time: 'time', pool: 'pooling' }[step]}, map ${c.map}` : `Module ${q.name}, path ${lane + 1}, map ${c.map}. Open this module`}
                      dim={!bright(k, r, step)}
                      active={mod?.index === k && mod.row === r && mod.tab === step}
                      onOpen={() => (g.wide ? openCard(k, r, step) : openModule(k))}
                    />
                  );
                });
              })}
              <At x={g.x1 - 6} y={CENTER - pileOf(k) / 2} w={6} h={pileOf(k)} dim={!own(k)}>
                <button type="button" data-nav="" tabIndex={-1} className="s3-pile" aria-label={`Module ${q.name}: the four paths together, ${q.out} maps`} title={`${q.out} maps`} onClick={() => openCard(k, 2, 'count')} />
              </At>
              <At x={cx - (g.wide ? 60 : 30)} y={BOTTOM + 8} w={g.wide ? 120 : 60} className="s3-foot" dim={!own(k)}>
                <span>{q.out.toLocaleString('en')} maps</span>
                <span>
                  {q.side} × {q.side}
                </span>
                <Time film={t} steps={q.steps} w={g.wide ? 110 : 52} />
                <span>{q.steps} steps</span>
              </At>
            </div>
          );
        })}

        <Label x={AVG_X + 8} y={BOTTOM + 8} w={66} name="average" size="(1,024)" dim={!home && !end} />
        {ALL.map((r) => {
          const v = average[r * 7 + moment];
          return <Neuron key={r} x={AVG_X} y={evenMid(r) - 8} size={16} data={Float32Array.of(v)} rows={1} cols={1} limit={limits.average} label={`Average of map ${clip.meta.last[r]} at moment ${moment + 1} of 7: ${num(v, 3)}`} dim={!home && !end} active={view.at === 'moments'} onOpen={() => setView({ at: 'moments' })} />;
        })}
        <Answers x={OUT_X} w={152} top={TOP - 60} ys={classes.map((_, j) => ansY(j))} names={m.names} classes={classes} probs={now.probs} now={changed} dim={!home && !end && view.at !== 'length'} active={view.at === 'why' ? view.index : null} onOpen={(index) => setView({ at: 'why', index })} />

        <At x={18} y={732}>
          <Strip pixels={pixels} side={SIDE} count={FILM} film={film} size={58} seen={seen} label="16 of the 64 frames" />
        </At>
        <At x={18} y={800} w={1000} className="s3-strip">
          {run !== 'all'
            ? `The answers are for ${RUNS.find((q) => q.id === run)!.text}. The maps still show the run with all 64.`
            : `Every fourth of the 64 frames, ${m.rate} a second.${seen ? ` The bracket shows the frames ${stem ? 'this layer' : `module ${m.modules[open].name}`} has seen for this step.` : ''}`}
        </At>
        {run !== 'all' && (
          <At x={18} y={722} w={988} h={5} className="s3-inuse">
            <svg width="988" height="5" aria-hidden="true">
              {Array.from({ length: 64 }, (_, i) => (
                <rect key={i} x={i * 15.5} y="0" width="12" height="5" fill={inUse.has(i) ? 'var(--ink)' : 'var(--wire)'} />
              ))}
            </svg>
          </At>
        )}
        {home && (
          <Note x={1036} y={748} w={150}>
            click a frame, or press Play
          </Note>
        )}

        {stem && <StemCard {...{ net, clip }} id={stem.id} row={stem.row} x={STEM.find((c) => c.id === stem.id)!.x + S1 + 24} y={110} onClose={back} />}
        {view.at === 'pool' && <PoolCard net={net} index={view.index} x={pools[view.index].x + 40 + 560 < W ? pools[view.index].x + 40 : pools[view.index].x - 580} y={210} onClose={back} />}
        {mod && <ModuleCard {...{ model, net }} index={mod.index} row={mod.row} tab={mod.tab} x={cardX} y={100} onTab={(tab) => setView({ ...mod, tab })} onClose={back} />}
        {view.at === 'moments' && <MomentCard {...{ model, clip, film }} x={at[8].x0 - 796} y={96} onClose={back} />}
        {view.at === 'length' && <LengthCard {...{ model, clip, run }} x={790} y={96} onRun={setRun} onClose={back} />}
        {view.at === 'why' && (
          <WhyCard x={at[8].x0 - 520} y={110} name={m.names[classes[view.index]]} why={clip.meta.why[view.index]} all={1024} expSum={clip.meta.expSum} prob={clip.meta.probs[view.index]} onClose={back} foot={`Each of the 1,024 maps is averaged over 7 × 7 places and all seven moments.${run === 'all' ? '' : ' This is the sum for all 64 frames.'} Click a small square beside the answers to see every moment.`} />
        )}
      </div>
    </Stage>
  );
}
const ansY = (j: number) => TOP + 26 + (j * (BOTTOM - TOP - 60)) / 7;

function Reading({ model, clip }: { model: Pack<ModelMeta>; clip: Pack<ClipMeta> | null }) {
  const { compare, clips, names, split, whole, params } = model.meta;
  const million = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  return (
    <>
      <h2>What is S3D?</h2>
      <p>
        S3D names what happens in a video. It is built like <a href="/googlenet/">GoogLeNet</a>, the network for photos with four paths side by side. The filters here also look at time.
      </p>
      <p>
        Saining Xie and colleagues at Google and the University of California San Diego described it in “Rethinking Spatiotemporal Feature Learning”. The S stands for separable: one filter for space and time is
        separated into two smaller ones.
      </p>
      <h2>What does the split save?</h2>
      <p>
        In this network, the filters that look at space and time have {million(split)} weights. With whole filters in their place it would be {million(whole)}. The whole model has {million(params)}, which is few for a video network.
      </p>
      <p>
        <a href="/video-resnet/">Video ResNet</a> splits its filters too, but uses the saved weights for more maps in the middle. S3D simply stays small.
      </p>
      <h2>Next to other video models</h2>
      <div className="vd-scroll">
        <table className="vd-facts">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Billion multiplications</th>
              <th scope="col">Clip</th>
              <th scope="col">Right first time</th>
              <th scope="col">Right in five</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.page === 's3d' ? c.name : <a href={`/${c.page}/`}>{c.name}</a>}</th>
                <td>{million(c.params)}</td>
                <td>{c.ops.toFixed(1)}</td>
                <td>
                  {c.frames} frames, {c.side} px
                </td>
                <td>{c.top1.toFixed(1)}%</td>
                <td>{c.top5.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Measured on Kinetics-400, videos with 400 kinds of action, as published with torchvision's weights. S3D was measured with one long clip per video, the others with several short ones, so this is not a strict contest.
      </p>
      <h2>How many frames does it need?</h2>
      <p>
        Nothing in S3D depends on the length of the clip. So we gave it fewer frames. The first horse is still found in the middle 16 frames. With every fourth frame it is not: the same movement then looks four times as fast. The second horse is found every time.
      </p>
      <p>
        The clip with the waves surprised us. With all 64 frames the model is unsure, and with only the middle 32 or 16 it is much surer of surfing water. More frames did not help there. These are three clips, so take them as examples and not as a rule.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a clip at the top. Choose a frame in the strip or press Play: all pictures follow. Click the name of a thin module to open it, and click a picture to see how it was made. Escape or a click on empty space brings
        you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open. The strip is its own stop: there the arrow keys choose the frame.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" />.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's S3D with its Kinetics-400 weights. All maps, sums and answers were saved from PyTorch, for these three clips. The board shows 16 moments of the 64 frames and ten maps of each layer. In the first five columns the maps are drawn smaller than they are.
      </p>
      <p>
        The published score used 128 frames. Our clips are too short for that, so the network gets 64 here, about 4.3 seconds. We did not choose the moments by hand: the frames are always from the middle of the clip.
      </p>
      <h2>The clips</h2>
      <Credits clips={clips} />
      {clip && (
        <p className="xp-source">
          Best answer for the chosen clip: {names[clip.meta.classes[0]]}, {pct(clip.meta.probs[0])}.
        </p>
      )}
    </>
  );
}
