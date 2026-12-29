import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Key, maxAbs, num, pct, reducedMotion, usePack } from '../../ui';
import { BLOCK_CARD, BlockCard, ModeChoice, OrderCard, StemSpaceCard, StemTimeCard, type Tab } from './Cards';
import { FRAMES, HALF, ROWS, SIDE, buildNet, framesSeen, orderOf, runOf, slice, stepOf, whole, type ClipMeta, type Mode, type ModelMeta, type Net } from './data';
import { Answers, WhyCard } from './parts';
import { ClipPicker, Credits, PlayButton, Shot, Steps, Strip, useFilm, type Film } from './video';
import './vr.css';

type View = { at: 'home' } | { at: 'space'; row: number } | { at: 'time'; row: number } | { at: 'block'; index: number; row: number; tab: Tab } | { at: 'order' } | { at: 'why'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; frame?: number; mode?: Mode }> = [
  { view: { at: 'home' }, open: 0, title: 'This is all of Video ResNet', text: 'Sixteen frames go in on the left. The name of an action comes out on the right. Every picture on the board belongs to the frame marked in the strip below. Choose another frame, or press Play.' },
  { view: { at: 'space', row: 1 }, open: 0, frame: 8, title: 'First look at space', text: 'A 7×7 filter slides over one frame, as in a network for photos. It finds edges and shapes. It cannot see that anything moves.' },
  { view: { at: 'time', row: 1 }, open: 0, frame: 8, title: 'Then look at time', text: 'A second filter stays on one spot and compares three frames. If its three weights differ, it reacts to change. That is the big idea of this model: space first, then time, again and again.' },
  { view: { at: 'block', index: 0, row: 0, tab: 'weights' }, open: 0, title: 'Why not one filter for both?', text: 'A filter over space and time together is a cube of 27 weights. This model splits it into a flat 3×3 one and a line of 3. The total number of weights is kept about the same.' },
  { view: { at: 'block', index: 1, row: 1, tab: 'time1' }, open: 1, title: 'Two pairs in every block', text: 'Each of the eight blocks does space, time, space, time. These are the real numbers of one time step: three moments, times three weights, over all maps.' },
  { view: { at: 'block', index: 1, row: 1, tab: 'add' }, open: 1, title: 'The shortcut', text: 'As in ResNet, the input skips the block and is added at the end. So a block only has to learn what to change.' },
  { view: { at: 'home' }, open: 4, frame: 8, title: 'Time gets shorter too', text: 'Stages 2, 3 and 4 halve the width, the height and the number of steps in time. The small bars under each block show it: 16, 8, 4, 2. Later blocks have seen more frames. The bracket over the strip marks them for the open block.' },
  { view: { at: 'why', index: 0 }, open: 7, left: true, title: 'From maps to an action', text: 'Each of the last 512 maps is averaged over space and time to one number. Every action weighs these numbers in its own way. Softmax turns the scores into shares.' },
  { view: { at: 'order' }, open: 0, frame: 11, mode: 'freeze', left: true, title: 'Take the motion away', text: 'What if one frame is repeated 16 times? For the first horse the answer changes for most frames. A frozen jump looks like capoeira to this model. Try other frames in the strip.' },
  { view: { at: 'order' }, open: 0, mode: 'reverse', left: true, title: 'Play it backwards', text: 'Backwards, both horses are still found. Shuffled, the first one is lost in all five mixes. Three clips are few, so take this as an example and not as a rule.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('video-resnet/model');
  return model.pack ? <VideoResNet model={model.pack} /> : <>{model.gate}</>;
}

function VideoResNet({ model }: { model: Pack<ModelMeta> }) {
  const { clips } = model.meta;
  const [id, setId] = useState(clips[0].id);
  const { pack, gate } = usePack<ClipMeta>(`video-resnet/${id}`);
  const last = useRef<Pack<ClipMeta> | null>(null);
  if (pack) last.current = pack;
  const clip = last.current;
  const net = useMemo(() => clip && buildNet(model, clip), [model, clip]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(0);
  const [mode, setMode] = useState<Mode>('normal');
  const [mix, setMix] = useState(0);
  const film = useFilm(FRAMES, 8);
  const thumbs = model.get('thumbs').data;
  return (
    <NetPage
      title="Video ResNet Explainer"
      tagline="See how filters look at space, then at time"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setMode(t?.mode ?? 'normal');
        if (t) setOpen(t.open);
        if (t?.frame !== undefined) film.set(t.frame);
        if (t?.mode) setId(clips[0].id);
      }}
      controls={
        <>
          <ClipPicker clips={clips} value={id} onChange={setId} thumb={(k) => <Shot pixels={thumbs} side={56} at={clips.findIndex((c) => c.id === k)} />} />
          <PlayButton film={film} />
          <ModeChoice
            mode={mode}
            onMode={(m) => {
              setMode(m);
              if (m !== 'normal') setView({ at: 'order' });
            }}
          />
        </>
      }
      article={<Reading model={model} clip={clip} />}
    >
      {clip && net ? <Board {...{ model, clip, net, view, setView, open, setOpen, film, mode, setMode, mix, setMix }} /> : gate}
    </NetPage>
  );
}

/* ---------------------------------------------------------------- geometry */
const W = 1600;
const H = 846;
const TOP = 108;
const PITCH = 63;
const S = 46;
const rowY = (r: number) => TOP + r * PITCH;
const midY = (r: number) => rowY(r) + S / 2;
const BOTTOM = rowY(ROWS - 1) + S;
const CENTER = (TOP + BOTTOM) / 2;
const INPUT = { x: 18, s: 92 };
const SPACE_X = 152;
const TIME_X = 226;
const FROM = 292;
const TO = 1374;
const WIDE = 436;
const AVG_X = 1392;
const OUT_X = 1438;
const STRIP = { x: 18, y: 728, s: 58 };
const thinW = (TO - FROM - WIDE) / 7;
function layout(open: number) {
  let x = FROM;
  return Array.from({ length: 8 }, (_, i) => {
    const wide = i === open;
    const w = wide ? WIDE : thinW;
    const s = wide ? S : 40;
    const g = { wide, x0: x, x1: x + w, s, cols: [x + 38, x + 114, x + 190, x + 266], plus: x + 330, out: wide ? x + 366 : x + (w - s) / 2 };
    x += w;
    return g;
  });
}
const strong = (maps: ArrayLike<number>[]) => {
  const some: number[] = [];
  for (const m of maps) for (let i = 0; i < m.length; i += 7) if (m[i]) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.98)] || 1;
};
const HALVES: Array<{ tab: Tab; name: string; half: 0 | 1; time: boolean }> = [
  { tab: 'space0', name: 'space', half: 0, time: false },
  { tab: 'time0', name: 'time', half: 0, time: true },
  { tab: 'space1', name: 'space', half: 1, time: false },
  { tab: 'time1', name: 'time', half: 1, time: true },
];

interface BoardProps {
  model: Pack<ModelMeta>;
  clip: Pack<ClipMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (i: number) => void;
  film: Film;
  mode: Mode;
  setMode: (m: Mode) => void;
  mix: number;
  setMix: (i: number) => void;
}
function Board({ model, clip, net, view, setView, open, setOpen, film, mode, setMode, mix, setMix }: BoardProps) {
  const m = model.meta;
  const { classes } = clip.meta;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const at = useMemo(() => layout(open), [open]);
  const t = film.at;
  const block = view.at === 'block' ? view : null;
  const pixels = clip.get('pixels').data;
  const cells = HALF * HALF;
  const spaceMaps = m.stemMid.map((f) => net.space(t).subarray(f * cells, (f + 1) * cells) as Float32Array);
  const timeMaps = useMemo(() => m.stem.map((c) => net.time(c, t)), [net, t]); // eslint-disable-line react-hooks/exhaustive-deps
  const limits = useMemo(() => ({ space: strong(m.stemMid.map((f) => net.space(8).subarray(f * cells, (f + 1) * cells))), time: strong(m.stem.map((c) => net.time(c, 8))), blocks: net.blocks.map((b) => ({ cols: HALVES.map((h) => strong(h.time ? b.halves[h.half].time : b.halves[h.half].space)), out: strong(b.out) })) }), [net]); // eslint-disable-line react-hooks/exhaustive-deps
  const average = clip.get('average').data;

  // A card about one spot belongs to one moment: show that moment everywhere.
  const b = block && m.blocks[block.index];
  useEffect(() => {
    if (!block || !b || block.tab === 'weights') return;
    const h = net.blocks[block.index].halves[block.tab.endsWith('0') ? 0 : 1];
    const space = block.tab.startsWith('space');
    const step = (space ? h.spaceSum : h.timeSum)[block.row].t;
    const steps = space && block.tab === 'space0' ? b.inSteps : b.steps;
    film.set(Math.floor((step * FRAMES) / steps));
  }, [block?.index, block?.row, block?.tab, net]); // eslint-disable-line react-hooks/exhaustive-deps

  // On a screen that shows only part of the board, bring the open block into view.
  const board = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: open === 0 ? 0 : ((at[open].x0 - 60) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const seenDepth = view.at === 'space' ? 0 : view.at === 'time' ? 1 : 1 + 2 * (open + 1);
  const seen = mode !== 'normal' || view.at === 'why' ? null : seenDepth === 0 ? ([t, t] as [number, number]) : framesSeen(m.blocks, seenDepth, seenDepth === 1 ? t : stepOf(t, m.blocks[open].steps));
  const run = runOf(clip.meta, mode, t, mix);
  const order = orderOf(clip.meta, mode, t, mix);
  const now = mode !== 'normal' && run.best[0][0] !== classes[0] ? { name: m.names[run.best[0][0]], prob: run.best[0][1] } : null;

  const openBlock = (i: number) => {
    setOpen(i);
    setView({ at: 'home' });
  };
  const openCard = (index: number, row: number, tab: Tab) => {
    setOpen(index);
    setView({ at: 'block', index, row, tab });
  };
  const bright = (i: number) => home || (!!block && block.index === i) || (view.at === 'why' && i === 7);
  const col = (i: number, tab: Tab | 'out', row: number) => {
    if (!block || block.index !== i) return bright(i);
    if (block.tab === 'weights') return true;
    if (tab === 'out') return block.tab === 'add' && row === block.row;
    if (row !== block.row) return false;
    return block.tab === 'add' ? tab === 'time1' : tab === block.tab || (tab === 'space0' && block.tab === 'time0') || (tab === 'space1' && block.tab === 'time1');
  };
  const cardX = block ? (at[block.index].x1 + 20 + BLOCK_CARD < W - 8 ? at[block.index].x1 + 20 : at[block.index].x0 - BLOCK_CARD - 20) : 0;
  const stemOn = (k: 'space' | 'time', row: number) => home || (view.at === k && view.row === row) || (view.at === 'time' && k === 'space' && view.row === row);

  return (
    <Stage width={W} height={H} label="Video ResNet, from sixteen frames to an action" onBack={back}>
      <div className="vr-board" ref={board}>
        <Wires width={W} height={H}>
          {m.stem.map((_, r) => (
            <g key={r}>
              <Wire d={curve(INPUT.x + INPUT.s + 14, CENTER, SPACE_X, midY(r))} state={home ? 'idle' : view.at === 'space' && view.row === r ? 'on' : 'off'} />
              {m.stem.map((__, q) => (
                <Wire key={q} d={curve(SPACE_X + S, midY(q), TIME_X, midY(r))} state={home ? 'idle' : view.at === 'time' && view.row === r ? 'on' : 'off'} />
              ))}
              {m.stem.map((__, q) => (
                <Wire key={`b${q}`} d={curve(TIME_X + S, midY(q), at[0].wide ? at[0].cols[0] : at[0].out, midY(r))} state={home ? 'idle' : 'off'} />
              ))}
            </g>
          ))}
          {at.map((g, i) => {
            const from = i ? at[i - 1].out + at[i - 1].s : 0;
            const state = home ? 'idle' : block?.index === i ? 'idle' : 'off';
            const rows = m.stem.map((_, r) => r);
            return (
              <g key={i}>
                {i > 0 && rows.flatMap((r) => (g.wide ? rows : [r]).map((q) => <Wire key={`${r}${q}`} d={curve(from, midY(q), g.wide ? g.cols[0] : g.out, midY(r))} state={state} />))}
                {g.wide &&
                  rows.map((r) => (
                    <g key={r} data-faint={!col(i, 'out', r) && !home ? '' : undefined}>
                      <Wire d={`M${g.cols[0] + S} ${midY(r)}H${g.cols[1]}`} state={home ? 'on' : state} />
                      {rows.map((q) => (
                        <Wire key={q} d={curve(g.cols[1] + S, midY(q), g.cols[2], midY(r))} state={state} />
                      ))}
                      <Wire d={`M${g.cols[2] + S} ${midY(r)}H${g.cols[3]}`} state={home ? 'on' : state} />
                      <Wire d={`M${g.cols[3] + S} ${midY(r)}H${g.out}`} state={home ? 'on' : state} />
                    </g>
                  ))}
                {g.wide && <path className="vr-skip" data-faint={!bright(i) || undefined} d={`M${g.x0 + 14} ${TOP - 4}V${TOP - 20}H${g.plus + 9}V${BOTTOM - S / 2 - 10}`} />}
              </g>
            );
          })}
          {classes.map((_, r) => (
            <g key={r}>
              <Wire d={`M${at[7].out + at[7].s} ${midY(r)}H${AVG_X}`} state={home || view.at === 'why' ? 'idle' : 'off'} />
              {classes.map((__, q) => (
                <Wire key={q} d={curve(AVG_X + 16, midY(q), OUT_X - 4, midY(r))} state={view.at === 'why' && view.index === r ? 'on' : home ? 'idle' : 'off'} />
              ))}
            </g>
          ))}
        </Wires>

        <Label x={INPUT.x + INPUT.s / 2 + 5} y={CENTER - INPUT.s / 2 - 62} w={120} name="clip" size={`(${FRAMES}, ${SIDE}, ${SIDE}, 3)`} strong dim={!home && view.at !== 'space' && view.at !== 'time'} />
        {[2, 1, 0].map((k) => (
          <At key={k} x={INPUT.x + k * 6} y={CENTER - INPUT.s / 2 - k * 6} w={INPUT.s} h={INPUT.s} className="vr-frame" dim={!home && view.at !== 'space' && view.at !== 'time'}>
            <Shot pixels={pixels} side={SIDE} at={Math.min(FRAMES - 1, t + k)} />
          </At>
        ))}
        <Label x={INPUT.x + INPUT.s / 2} y={CENTER + INPUT.s / 2 + 8} w={120} name={`frame ${t + 1} of ${FRAMES}`} dim={!home && view.at !== 'space' && view.at !== 'time'} />

        {(['space', 'time'] as const).map((k) => {
          const x = k === 'space' ? SPACE_X : TIME_X;
          return (
            <div key={k}>
              <Label x={x + S / 2} y={TOP - 48} w={76} name={<span className={`vr-kind vr-kind--${k}`}>{k}</span>} size={k === 'space' ? '1×7×7' : '3×1×1'} dim={!home && view.at !== k && !(view.at === 'time' && k === 'space')} />
              {(k === 'space' ? spaceMaps : timeMaps).map((map, r) => (
                <Neuron key={r} x={x} y={rowY(r)} size={S} data={map} rows={HALF} cols={HALF} limit={limits[k]} label={k === 'space' ? `First space filter ${m.stemMid[r]}, frame ${t + 1}` : `First time filter ${m.stem[r]}, frame ${t + 1}`} dim={!stemOn(k, r)} active={view.at === k && view.row === r} onOpen={() => setView({ at: k, row: r })} />
              ))}
              <Label x={x + S / 2} y={BOTTOM + 8} w={76} name={k === 'space' ? '45 maps' : '64 maps'} size="56 × 56" dim={!home && view.at !== k} />
            </div>
          );
        })}

        {at.map((g, i) => {
          const q = m.blocks[i];
          const data = net.blocks[i];
          const step = stepOf(t, q.steps);
          const inStep = stepOf(t, q.inSteps);
          const cx = (g.x0 + g.x1) / 2;
          const own = home || block?.index === i || (view.at === 'why' && i === 7);
          return (
            <div key={i}>
              <Label x={cx} y={14} w={g.wide ? 320 : 74} name={g.wide ? `Block ${q.name}` : q.name} size={g.wide ? `stage ${q.stage}: ${q.out} maps, ${q.steps} steps in time, ${q.side} × ${q.side}` : undefined} strong={g.wide} dim={!own} onClick={() => openBlock(i)} />
              {g.wide &&
                HALVES.map((h, k) => {
                  const maps = h.time ? data.halves[h.half].time : data.halves[h.half].space;
                  const st = h.tab === 'space0' ? inStep : step;
                  return (
                    <div key={h.tab}>
                      <At x={g.cols[k] - 8} y={BOTTOM + 6} w={S + 16} className="vr-foot" dim={!own}>
                        <span className={`vr-kind vr-kind--${h.name}`}>{h.name}</span>
                        <small>{h.time ? '3×1×1' : '1×3×3'}</small>
                        <small>{h.time ? q.out : h.half ? q.mid2 : q.mid} maps</small>
                      </At>
                      {maps.map((map, r) => (
                        <Neuron
                          key={r}
                          x={g.cols[k]}
                          y={rowY(r)}
                          size={S}
                          data={slice(map, data.drawn, st)}
                          rows={data.drawn}
                          cols={data.drawn}
                          limit={limits.blocks[i].cols[k]}
                          label={`Block ${q.name}, ${h.name} step ${k + 1}, map ${h.time ? (h.half ? m.stage[q.stage - 1][r] : m.first[i][r]) : data.halves[h.half].timeSum[r].parts[0].map}, step in time ${st + 1}`}
                          dim={!col(i, h.tab, r)}
                          active={block?.index === i && block.row === r && block.tab === h.tab}
                          onOpen={() => openCard(i, r, h.tab)}
                        />
                      ))}
                    </div>
                  );
                })}
              {g.wide &&
                data.out.map((_, r) => (
                  <At key={r} x={g.plus} y={midY(r) - 9} dim={!col(i, 'out', r)}>
                    <span className="vr-plus" aria-hidden="true">
                      +
                    </span>
                  </At>
                ))}
              {data.out.map((map, r) => (
                <Neuron
                  key={r}
                  x={g.out}
                  y={rowY(r) + (S - g.s) / 2}
                  size={g.s}
                  data={slice(map, data.drawn, step)}
                  rows={data.drawn}
                  cols={data.drawn}
                  limit={limits.blocks[i].out}
                  label={g.wide ? `Block ${q.name}, result, map ${m.stage[q.stage - 1][r]}` : `Block ${q.name}, map ${m.stage[q.stage - 1][r]}. Open this block`}
                  dim={!(g.wide ? col(i, 'out', r) : bright(i))}
                  active={block?.index === i && block.tab === 'add' && block.row === r}
                  onOpen={() => (g.wide ? openCard(i, r, 'add') : openBlock(i))}
                />
              ))}
              {!g.wide && <Label x={cx} y={BOTTOM + 6} w={thinW} name={`${q.out} maps`} size={`${q.side} × ${q.side}`} dim={!own} />}
              <At x={cx - (g.wide ? 60 : 37)} y={BOTTOM + 60} dim={!own}>
                <Steps count={q.steps} at={step} w={g.wide ? 120 : 74} />
                <span className="vr-steps">{q.steps} steps in time</span>
              </At>
            </div>
          );
        })}
        <At x={at[open].x0 + 118} y={TOP - 46} w={200} className="vr-short" dim={!bright(open)}>
          shortcut: the input is added
        </At>

        <Label x={AVG_X + 8} y={BOTTOM + 8} w={66} name="average" size="(512)" dim={!home && view.at !== 'why'} />
        {[...average].map((v, r) => (
          <Neuron key={r} x={AVG_X} y={midY(r) - 8} size={16} data={Float32Array.of(v)} rows={1} cols={1} limit={maxAbs(average)} label={`Average of map ${m.stage[3][r]}: ${num(v, 3)}`} dim={!home && view.at !== 'why'} onOpen={() => setView({ at: 'why', index: 0 })} />
        ))}
        <Answers x={OUT_X} w={154} top={TOP - 56} ys={classes.map((_, r) => midY(r))} names={m.names} classes={classes} probs={run.probs} now={now} dim={!home && view.at !== 'why' && view.at !== 'order'} active={view.at === 'why' ? view.index : null} onOpen={(index) => setView({ at: 'why', index })} />

        <At x={STRIP.x} y={STRIP.y}>
          <Strip pixels={pixels} side={SIDE} count={FRAMES} film={film} size={STRIP.s} order={mode === 'normal' ? undefined : order} seen={seen} label="The 16 frames the network gets" />
        </At>
        <At x={STRIP.x} y={STRIP.y + STRIP.s + 10} w={990} className="vr-strip">
          {mode === 'normal'
            ? `The ${FRAMES} frames, ${m.rate} a second. The bracket shows the frames ${view.at === 'space' ? 'this filter sees' : view.at === 'time' ? 'this time filter sees' : `block ${m.blocks[open].name} has seen for the step that is shown`}.`
            : `What the network gets now: ${{ freeze: 'one frame, 16 times', reverse: 'the frames from last to first', shuffle: 'the frames in a mixed order' }[mode]}. The maps still show the clip as it was filmed.`}
        </At>
        {home && (
          <Note x={1040} y={STRIP.y + 16} w={150}>
            click a frame, or press Play
          </Note>
        )}

        {view.at === 'space' && <StemSpaceCard {...{ model, clip, net, film }} row={view.row} x={SPACE_X + S + 22} y={120} onClose={back} />}
        {view.at === 'time' && <StemTimeCard key={view.row} {...{ model, clip, net, film }} row={view.row} x={TIME_X + S + 22} y={110} onClose={back} />}
        {block && <BlockCard {...{ model, clip, net, film }} index={block.index} row={block.row} tab={block.tab} x={cardX} y={92} onTab={(tab) => setView({ ...block, tab })} onClose={back} />}
        {view.at === 'order' && (
          <OrderCard
            {...{ model, clip, net, film, mode, mix }}
            x={770}
            y={110}
            onMode={setMode}
            onMix={setMix}
            onClose={back}
          />
        )}
        {view.at === 'why' && <WhyCard x={at[7].x0 - 540} y={110} name={m.names[classes[view.index]]} why={clip.meta.why[view.index]} all={512} expSum={clip.meta.expSum} prob={clip.meta.probs[view.index]} onClose={back} foot={`Each of the last 512 maps is averaged over its 2 steps in time and 7 × 7 places.${mode === 'normal' ? '' : ' This is the sum for the clip as filmed.'}`} />}
      </div>
    </Stage>
  );
}

function Reading({ model, clip }: { model: Pack<ModelMeta>; clip: Pack<ClipMeta> | null }) {
  const { compare, blocks, clips, names } = model.meta;
  const million = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  const [split, full] = [blocks.reduce((t, b) => t + b.split, 0), blocks.reduce((t, b) => t + whole(b), 0)];
  const notes: Record<string, string> = { 'R(2+1)D': 'space, then time', R3D: 'whole 3×3×3 filters', MC3: '3D filters only in the first stage' };
  return (
    <>
      <h2>What is Video ResNet?</h2>
      <p>
        It is a network that names what happens in a short video. It takes a <a href="#/resnet">ResNet</a>, the well-known network for photos, and gives its
        filters a third direction: time.
      </p>
      <p>
        Du Tran and colleagues at Facebook compared several ways to do this in the paper “A Closer Look at Spatiotemporal Convolutions for Action Recognition”. The
        version on this page is called R(2+1)D: two directions of space, plus one of time.
      </p>
      <h2>Why split the filter?</h2>
      <p>
        A filter over space and time at once is a small cube. R(2+1)D uses a flat filter for space and then a thin one for time. The authors chose the number
        of maps in between so that the size of the model stays about the same. In the eight blocks here it is {million(split)} weights, against {million(full)} with whole
        filters.
      </p>
      <p>
        So nothing is really saved. The gain is a different one: there is a ReLU between the two halves, which lets the model learn more complicated patterns, and the paper found
        that the split version is easier to train.
      </p>
      <h2>Three versions</h2>
      <div className="vd-scroll">
        <table className="vd-facts">
          <thead>
            <tr>
              <th scope="col">Model, 18 layers</th>
              <th scope="col">Weights</th>
              <th scope="col">Billion multiplications</th>
              <th scope="col">Right first time</th>
              <th scope="col">Right in five</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((c) => (
              <tr key={c.name}>
                <th scope="row">
                  {c.name}
                  <small>{notes[c.name]}</small>
                </th>
                <td>{million(c.params)}</td>
                <td>{c.ops.toFixed(1)}</td>
                <td>{c.top1.toFixed(1)}%</td>
                <td>{c.top5.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Measured on Kinetics-400, a set of videos with 400 kinds of action, as published with torchvision's weights. There, the answers for five parts of each video are combined. This page shows one part of each clip.
      </p>
      <h2>Is it looking at motion?</h2>
      <p>
        Repeat one frame 16 times and nothing moves any more. For the first horse, most frozen frames are called capoeira, a dance and martial art with kicks and jumps. With motion the horse is found. For the second
        horse many frozen frames are enough. So motion helps, but a lot of the answer comes from what a single frame looks like.
      </p>
      <h2>A hard clip</h2>
      <p>
        The third clip was filmed by a swimmer in the waves. There is no person and no board in the picture. The model's best
        guess, snowkiting, is wrong. The right answer, surfing water, comes second. We keep this clip because real videos are often like that.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a clip at the top. Choose a frame in the strip or press Play: all pictures follow. Click the name of a thin block to open it, and click a picture to see how it was made. Escape or a click on empty
        space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open. The strip is its own stop: there the arrow keys choose the frame.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" />.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's R(2+1)D with its Kinetics-400 weights. Your browser calculates the first layer, both halves, from the pixels of the clip. The other maps, the sums in the cards and all runs with
        another order of frames were saved from PyTorch. The maps of stage 1 are drawn at half their width. You can explore these three clips, but not add your own.
      </p>
      <p>
        We did not choose the moments by hand. From each clip we took the {FRAMES} frames in the middle, at {model.meta.rate} frames a second, the speed used to measure this model.
      </p>
      <p>
        More to explore: <a href="#/s3d">S3D</a> splits its filters too, and <a href="#/resnet">ResNet</a> explains the shortcuts.
      </p>
      <h2>The clips</h2>
      <Credits clips={clips} />
      <p className="xp-source">Best answer for the chosen clip: {clip ? `${names[clip.meta.classes[0]]}, ${pct(clip.meta.probs[0])}` : 'loading'}.</p>
    </>
  );
}
