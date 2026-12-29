import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, reducedMotion, usePack } from '../../ui';
import { Answers, WhyCard } from '../video-resnet/parts';
import { ClipPicker, Credits, PlayButton, Shot, Strip, useFilm, type Film } from '../video-resnet/video';
import { BLOCK_CARD, BlockCard, Grid, InWindow, MergeCard, PatchCard, ShiftCard, TimeLine, type Tab } from './Cards';
import { FRAMES, PLACES, ROWS, SIDE, STEP, STEPS, buildNet, cuts, drawnSide, reach, shareOf, slice, token, windowOf, type ClipMeta, type Mode, type ModelMeta, type Net } from './data';
import './swin3d.css';

type View = { at: 'home' } | { at: 'patch' } | { at: 'block'; index: number; tab: Tab } | { at: 'merge'; index: number } | { at: 'shift' } | { at: 'why'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; clip?: number; mode?: Mode }> = [
  { view: { at: 'home' }, open: 0, title: 'This is all of Video Swin', text: 'Thirty-two frames go in on the left. The name of an action comes out on the right. In between are 12 Transformer blocks. One is drawn wide, the others thin.' },
  { view: { at: 'patch' }, open: 0, title: 'Cut into tokens', text: 'The clip is cut into 16 steps of 56 × 56 small pieces. That makes 50,176 tokens, each a list of 96 numbers.' },
  { view: { at: 'block', index: 0, tab: 'cost' }, open: 0, title: 'Too many to compare', text: 'If every token looked at every other one, the first block alone would need 2.5 billion comparisons. Video Swin makes 128 times fewer.' },
  { view: { at: 'block', index: 0, tab: 'look' }, open: 0, title: 'Small windows', text: 'It cuts the clip into boxes: 7 × 7 tokens wide and 8 steps long. A token looks only at its own box. This token stands at the edge. It cannot see its neighbour to the left, or the step before.' },
  { view: { at: 'block', index: 1, tab: 'look' }, open: 1, title: 'Then the windows move', text: 'In the next block all boxes move by 3 places and by 4 steps in time. Now the same token stands inside its box. It sees its left neighbour and the past.' },
  { view: { at: 'block', index: 1, tab: 'match' }, open: 1, title: 'Attention as usual', text: 'Inside a box all is as in every Transformer. A query is compared with 392 keys. Softmax turns the scores into shares.' },
  { view: { at: 'merge', index: 0 }, open: 1, title: 'Merge the neighbours', text: 'After blocks 2, 4 and 10, four tokens become one. The next boxes are still 7 × 7 tokens, but each token now covers more of the picture.' },
  { view: { at: 'home' }, open: 4, title: 'News travels', text: 'Look at the top row. Purple shows how far the marked token can be felt. It grows with each shift and each merge. After block 5 it is the whole clip.' },
  { view: { at: 'shift' }, open: 11, left: true, clip: 1, mode: 'none', title: 'Without the shift', text: 'If the boxes never move, the two halves of the clip never meet inside the blocks. We ran it. Here the right answer falls from 95% to 82%. Try the other clips: they are less clear.' },
  { view: { at: 'why', index: 0 }, open: 11, left: true, title: 'The answer', text: 'At the end the network takes the average of all 784 tokens. These 768 numbers are weighed for each of the 400 actions.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('swin3d/model');
  return model.pack ? <Swin model={model.pack} /> : <>{model.gate}</>;
}
const SHIFTS: Array<{ value: Mode; label: string }> = [
  { value: 'on', label: 'Windows shift' },
  { value: 'none', label: 'No shift' },
];
function Swin({ model }: { model: Pack<ModelMeta> }) {
  const { clips } = model.meta;
  const [id, setId] = useState(clips[0].id);
  const { pack, gate } = usePack<ClipMeta>(`swin3d/${id}`);
  const last = useRef<Pack<ClipMeta> | null>(null);
  if (pack) last.current = pack;
  const clip = last.current;
  const net = useMemo(() => clip && buildNet(model, clip), [model, clip]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(1);
  const [who, setWho] = useState(4);
  const [mode, setMode] = useState<Mode>('on');
  const film = useFilm(FRAMES, STEP * 2, 130);
  const thumbs = model.get('thumbs').data;
  return (
    <NetPage
      title="Video Swin Explainer"
      tagline="See small windows that move, in space and in time"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setMode(t?.mode ?? 'on');
        if (!t) return;
        setOpen(t.open);
        film.set(STEP * 2);
        setWho(4);
        setId(clips[t.clip ?? 0].id);
      }}
      controls={
        <>
          <ClipPicker clips={clips} value={id} onChange={setId} thumb={(k) => <Shot pixels={thumbs} side={56} at={clips.findIndex((c) => c.id === k)} />} />
          <PlayButton film={film} />
          <Choice
            label="Windows"
            hideLabel
            value={mode}
            onChange={(m) => {
              setMode(m);
              if (m !== 'on') setView({ at: 'shift' });
            }}
            options={SHIFTS}
          />
        </>
      }
      article={<Reading model={model} clip={clip} />}
    >
      {clip && net ? <Board {...{ model, clip, net, view, setView, open, setOpen, film, who, setWho, mode, setMode }} /> : gate}
    </NetPage>
  );
}

/* ---------------------------------------------------------------- geometry */
const W = 1600;
const H = 846;
const S = 40;
const TOP = 176;
const PITCH = 51;
const rowY = (r: number) => TOP + r * PITCH;
const midY = (r: number) => rowY(r) + S / 2;
const BOTTOM = rowY(ROWS - 1) + S;
const CENTER = (TOP + BOTTOM) / 2;
const REACH_Y = 84;
const REACH_S = 40;
const INPUT = { x: 18, s: 92 };
const PATCH_X = 142;
const FROM = 194;
const TO = 1376;
const WIDE = 400;
const MERGE = 40;
const thinW = (TO - FROM - WIDE - 3 * MERGE) / 11;
const AVG_X = 1394;
const OUT_X = 1440;
function layout(open: number, stages: number[]) {
  let x = FROM;
  return stages.map((stage, i) => {
    const merged = i > 0 && stages[i - 1] !== stage;
    if (merged) x += MERGE;
    const wide = i === open;
    const w = wide ? WIDE : thinW;
    const g = { wide, merged, x0: x, x1: x + w, s: S, cut: x + 14, panel: x + 122, mlp: x + 304, out: wide ? x + 356 : x + (w - S) / 2 };
    x += w;
    return g;
  });
}
const strong = (m: ArrayLike<number>) => {
  const some: number[] = [];
  for (let i = 0; i < m.length; i += 7) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.98)] || 1;
};
const ALL = Array.from({ length: ROWS }, (_, r) => r);

interface BoardProps {
  model: Pack<ModelMeta>;
  clip: Pack<ClipMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (i: number) => void;
  film: Film;
  who: number;
  setWho: (w: number) => void;
  mode: Mode;
  setMode: (m: Mode) => void;
}
function Board({ model, clip, net, view, setView, open, setOpen, film, who, setWho, mode, setMode }: BoardProps) {
  const m = model.meta;
  const { classes, why } = clip.meta;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const at = useMemo(() => layout(open, m.blocks.map((b) => b.stage)), [open, m]);
  const step = film.at >> 1;
  const block = view.at === 'block' ? view : null;
  const end = view.at === 'why';
  const pixels = clip.get('pixels').data;
  const limits = useMemo(() => ({ patch: net.patch.map(strong), out: net.out.map((b) => b.map(strong)) }), [net]);
  const felt = useMemo(() => reach(m.blocks, who, step, mode), [m, who, step, mode]);

  const wideB = m.blocks[open];
  const me = token(who, step, wideB.side);
  const origin = windowOf(me, wideB.shift);
  const shares = net.look(open, who, step);
  const peak = Math.max(...shares);

  // The sums of a card are about one token: show its step everywhere.
  useEffect(() => {
    if ((block && block.tab !== 'look' && block.tab !== 'cost') || view.at === 'patch' || view.at === 'merge') {
      film.set(STEP * 2);
      setWho(4);
    }
  }, [view.at, block?.index, block?.tab, clip]); // eslint-disable-line react-hooks/exhaustive-deps

  const board = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: open === 0 ? 0 : ((at[open].x0 - 20) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const openBlock = (i: number) => {
    setOpen(i);
    setView({ at: 'home' });
  };
  const openCard = (index: number, tab: Tab) => {
    setOpen(index);
    setView({ at: 'block', index, tab });
  };
  const merge = view.at === 'merge' ? view.index : null;
  const own = (i: number) => home || block?.index === i || (end && i === 11) || (merge !== null && (m.blocks[i].stage === merge + 1 ? at[i].merged : m.blocks[i].stage === merge && at[i + 1].merged));
  const part = (i: number, tabs: Tab[]) => home || (end && i === 11) || (merge !== null && own(i) && tabs.includes('mlp') && !tabs.includes('mix')) || (block?.index === i && (block.tab === 'cost' || tabs.includes(block.tab)));
  const run = clip.meta.runs[mode];
  const now = run.best[0][0] !== classes[0] ? { name: m.names[run.best[0][0]], prob: run.best[0][1] } : null;
  const state = home ? 'idle' : 'off';
  const early = home || view.at === 'patch';
  const right = block ? Math.min(at[block.index].x1 + 16, W - 8 - BLOCK_CARD) : 0;
  const cardX = block ? (right >= at[block.index].x1 - 60 ? right : Math.max(8, at[block.index].x0 - BLOCK_CARD - 16)) : 0;
  const seen: [number, number] = [Math.max(0, origin[0]) * 2, Math.min(STEPS, origin[0] + 8) * 2 - 1];
  const showReach = home || view.at === 'shift';

  return (
    <Stage width={W} height={H} label="Video Swin, from 32 frames to an action" onBack={back}>
      <div className="s4-board" ref={board}>
        <Wires width={W} height={H}>
          {ALL.map((r) => (
            <Wire key={r} d={curve(INPUT.x + INPUT.s + 14, CENTER, PATCH_X, midY(r))} state={early ? 'idle' : 'off'} />
          ))}
          {at.map((g, i) => {
            const from = i ? at[i - 1].out + S : PATCH_X + 36;
            const mine = own(i) ? 'idle' : 'off';
            const box = g.x0 - MERGE / 2;
            const near = home || merge === m.blocks[i].stage - 1;
            const inX = g.merged ? box + 13 : from;
            return (
              <g key={i}>
                {g.merged && ALL.map((r) => <Wire key={r} d={`M${from} ${midY(r)}H${box - 13}`} state={near ? 'idle' : 'off'} />)}
                {!g.wide && ALL.map((r) => <Wire key={r} d={`M${inX} ${midY(r)}H${g.out}`} state={g.merged && near ? 'idle' : state} />)}
                {g.wide && (
                  <>
                    {ALL.map((r) => (
                      <Wire key={r} d={curve(inX, midY(r), g.cut, CENTER - 20)} state={part(i, ['look']) ? mine : 'off'} />
                    ))}
                    <Wire d={`M${g.cut + 88} ${CENTER - 20}H${g.panel - 4}`} state={part(i, ['look', 'match', 'mix']) ? 'on' : 'off'} />
                    <Wire d={`M${g.panel + 160} ${CENTER - 20}H${g.mlp}`} state={part(i, ['mix', 'mlp']) ? 'on' : 'off'} />
                    {ALL.map((r) => (
                      <Wire key={r} d={curve(g.mlp + 34, CENTER - 20, g.out, midY(r))} state={part(i, ['mlp']) ? mine : 'off'} />
                    ))}
                    <path className="s4-skip" data-faint={!part(i, ['mix']) || undefined} d={`M${g.x0 + 6} ${TOP + 8}V${TOP - 16}H${g.panel + 172}V${CENTER - 30}`} />
                    <path className="s4-skip" data-faint={!part(i, ['mlp']) || undefined} d={`M${g.panel + 172} ${CENTER - 10}V${CENTER + 48}H${g.mlp + 43}V${CENTER - 10}`} />
                  </>
                )}
              </g>
            );
          })}
          {classes.map((_, r) => (
            <g key={r}>
              <Wire d={curve(at[11].out + S, midY(r), AVG_X, midY(r))} state={home || end ? 'idle' : 'off'} />
              {classes.map((__, q) => (
                <Wire key={q} d={curve(AVG_X + 16, midY(q), OUT_X - 4, midY(r))} state={end && view.index === r ? 'on' : home || end ? 'idle' : 'off'} />
              ))}
            </g>
          ))}
        </Wires>

        <At x={18} y={REACH_Y - 6} w={164} className="s4-side" dim={!showReach}>
          <b>how far it is felt</b>
          tokens the marked one can change, step {step + 1}
        </At>
        <Label x={INPUT.x + INPUT.s / 2 + 5} y={CENTER - INPUT.s / 2 - 62} w={120} name="clip" size="(32, 224, 224, 3)" strong dim={!early} />
        {[2, 1, 0].map((k) => (
          <At key={k} x={INPUT.x + k * 6} y={CENTER - INPUT.s / 2 - k * 6} w={INPUT.s} h={INPUT.s} className="s4-frame" dim={!early && block?.tab !== 'look'}>
            <Shot pixels={pixels} side={SIDE} at={Math.min(FRAMES - 1, film.at + k)} />
            {k === 0 && <i className="s4-mark" style={{ left: `${(((who % PLACES) + 0.5) * 100) / PLACES}%`, top: `${((Math.floor(who / PLACES) + 0.5) * 100) / PLACES}%` }} />}
          </At>
        ))}
        <Label x={INPUT.x + INPUT.s / 2} y={CENTER + INPUT.s / 2 + 8} w={120} name={`frame ${film.at + 1} of ${FRAMES}`} dim={!early} />

        <Label x={PATCH_X + 18} y={TOP - 24} w={60} name="tokens" dim={!early} />
        {net.patch.map((map, r) => (
          <Neuron key={r} x={PATCH_X} y={rowY(r) + 2} size={36} data={slice(map, 28, step)} rows={28} cols={28} limit={limits.patch[r]} label={`Number ${m.patch[r]} of all tokens, step ${step + 1}`} dim={!early} active={view.at === 'patch'} onOpen={() => setView({ at: 'patch' })} />
        ))}
        <At x={PATCH_X - 12} y={BOTTOM + 8} w={60} className="s4-small" dim={!early}>
          56 × 56
          <br />
          96 long
        </At>

        {m.blocks.map((b, i) => {
          const g = at[i];
          const cx = (g.x0 + g.x1) / 2;
          const side = drawnSide(b.side);
          return (
            <div key={i}>
              <Label x={cx} y={14} w={g.wide ? 320 : 50} name={g.wide ? `Block ${i + 1}${i % 2 ? ', windows moved' : ''}` : i + 1} size={g.wide ? `${b.heads} heads, ${b.dim} numbers per token` : undefined} strong={g.wide} dim={!own(i)} onClick={() => openBlock(i)} />
              {i % 2 === 1 && !g.wide && (
                <At x={cx - 30} y={44} w={60} className="s4-small" dim={!own(i)}>
                  moved
                </At>
              )}
              <At x={(g.wide ? g.x0 + 200 : cx) - REACH_S / 2} y={REACH_Y} w={REACH_S} h={REACH_S} className="s4-ring" dim={!showReach}>
                {null}
              </At>
              <Neuron x={(g.wide ? g.x0 + 200 : cx) - REACH_S / 2} y={REACH_Y} size={REACH_S} data={slice(felt[i], b.side, step)} rows={b.side} cols={b.side} scale="share" limit={1} label={`After block ${i + 1} the marked token is felt in ${pct(shareOf(felt[i]))} of the clip`} dim={!showReach} active={view.at === 'shift'} onOpen={() => setView({ at: 'shift' })} />
              <At x={(g.wide ? g.x0 + 200 : cx) - 30} y={REACH_Y + REACH_S + 2} w={60} className="s4-small" dim={!showReach}>
                <b>{pct(shareOf(felt[i]))}</b>
              </At>
              {g.merged && (
                <At x={g.x0 - MERGE / 2 - 13} y={TOP} w={26} h={BOTTOM - TOP} dim={!home && merge !== b.stage - 1}>
                  <button type="button" data-nav="" tabIndex={-1} className="s4-box s4-box--merge" data-on={merge === b.stage - 1 || undefined} onClick={() => setView({ at: 'merge', index: b.stage - 1 })}>
                    merge 2 × 2 tokens
                  </button>
                </At>
              )}
              {g.wide && (
                <>
                  <At x={g.cut - 6} y={CENTER - 104} w={100} className="s4-small" dim={!part(i, ['look'])}>
                    <b>cut in windows</b>
                    <br />
                    {b.side > 7 ? `${cuts(b.side, 1, b.shift[1]).length + 1} × ${cuts(b.side, 1, b.shift[1]).length + 1}` : 'one'} in space
                  </At>
                  <At x={g.cut} y={CENTER - 64} w={88} dim={!part(i, ['look'])}>
                    <button type="button" data-nav="" tabIndex={-1} className="s4-open" aria-label={`Block ${i + 1}: the picture cut into windows`} onClick={() => openCard(i, 'look')}>
                      <Grid pixels={pixels} side={b.side} shift={b.shift} frame={film.at} at={me} origin={origin} />
                    </button>
                  </At>
                  <At x={g.cut} y={CENTER + 34} w={88} dim={!part(i, ['look'])}>
                    <TimeLine shift={b.shift} at={me} origin={origin} />
                  </At>
                  <At x={g.cut - 6} y={CENTER + 52} w={100} className="s4-small" dim={!part(i, ['look'])}>
                    {i % 2 ? '3 pieces in time' : '2 pieces in time'}
                  </At>
                  <At x={g.panel - 4} y={CENTER - 142} w={164} className="s4-small" dim={!part(i, ['look', 'match', 'mix'])}>
                    <b>who looks where</b>
                    <br />
                    the marked token, 16 steps
                  </At>
                  <At x={g.panel} y={CENTER - 104} w={156} dim={!part(i, ['look', 'match', 'mix'])}>
                    <button type="button" data-nav="" tabIndex={-1} className="s4-open s4-panel" data-on={(block?.index === i && (block.tab === 'look' || block.tab === 'match')) || undefined} aria-label={`Block ${i + 1}: the window of the marked token in all 16 steps`} onClick={() => openCard(i, 'look')}>
                      {Array.from({ length: STEPS }, (_, t) => (
                        <InWindow key={t} pixels={pixels} step={t} side={b.side} origin={origin} shares={shares} peak={peak} at={me} now={t === step} />
                      ))}
                    </button>
                  </At>
                  <At x={g.panel + 163} y={CENTER - 29} dim={!part(i, ['mix'])}>
                    <button type="button" data-nav="" tabIndex={-1} className="s4-plus" aria-label={`Block ${i + 1}: mix the values`} onClick={() => openCard(i, 'mix')}>
                      +
                    </button>
                  </At>
                  <At x={g.mlp} y={CENTER - 54} w={34} h={68} dim={!part(i, ['mlp'])}>
                    <button type="button" data-nav="" tabIndex={-1} className="s4-box" data-on={(block?.index === i && block.tab === 'mlp') || undefined} onClick={() => openCard(i, 'mlp')}>
                      MLP
                    </button>
                  </At>
                  <At x={g.mlp + 34} y={CENTER - 29} dim={!part(i, ['mlp'])}>
                    <span className="s4-plus" aria-hidden="true">
                      +
                    </span>
                  </At>
                  <At x={g.x0 + 20} y={TOP - 34} w={70} className="s4-small" dim={!part(i, ['mix'])}>
                    shortcut
                  </At>
                </>
              )}
              {net.out[i].map((map, r) => (
                <Neuron key={r} x={g.out} y={rowY(r)} size={S} data={slice(map, side, step)} rows={side} cols={side} limit={limits.out[i][r]} label={`Block ${i + 1}, number ${m.stage[b.stage][r]} of all tokens${g.wide ? '' : '. Open this block'}`} dim={!part(i, ['mlp'])} onOpen={() => (g.wide ? openCard(i, 'mlp') : openBlock(i))} />
              ))}
              <At x={g.out + S / 2 - 30} y={BOTTOM + 8} w={60} className="s4-small" dim={!own(i)}>
                {g.merged || i === 0 || g.wide ? <b>{b.side} × {b.side}</b> : `${b.side} × ${b.side}`}
                <br />
                {b.dim} long
              </At>
            </div>
          );
        })}

        <Label x={AVG_X + 8} y={BOTTOM + 8} w={66} name="average" size="(768)" dim={!home && !end} />
        {why[0].average.map((v, r) => (
          <Neuron key={r} x={AVG_X} y={midY(r) - 8} size={16} data={Float32Array.of(v)} rows={1} cols={1} limit={maxAbs(why[0].average)} label={`Average of number ${why[0].channels[r]}: ${num(v, 3)}`} dim={!home && !end} onOpen={() => setView({ at: 'why', index: 0 })} />
        ))}
        <Answers x={OUT_X} w={152} top={TOP - 56} ys={classes.map((_, r) => midY(r))} names={m.names} classes={classes} probs={run.probs} now={now} dim={!home && !end && view.at !== 'shift'} active={view.at === 'why' ? view.index : null} onOpen={(index) => setView({ at: 'why', index })} />

        <At x={18} y={676}>
          <Strip pixels={pixels} side={SIDE} count={FRAMES} every={2} film={film} size={58} seen={home || block ? seen : null} label="16 of the 32 frames" />
        </At>
        <At x={18} y={744} w={1000} className="s4-strip">
          {mode === 'on' ? `Every second of the 32 frames, ${m.rate} a second. Two frames make one step in time.${home || block ? ` The bracket shows the window of the marked token in block ${open + 1}.` : ''}` : 'The top row and the answers are for the changed windows. The other pictures still show the real network.'}
        </At>
        {home && (
          <Note x={1036} y={692} w={150}>
            click a frame, or press Play
          </Note>
        )}

        {view.at === 'patch' && <PatchCard {...{ model, clip, net, film }} x={PATCH_X + 58} y={110} onClose={back} />}
        {block && <BlockCard {...{ model, clip, net, film, who }} index={block.index} tab={block.tab} x={cardX} y={92} onTab={(tab) => setView({ ...block, tab })} onWho={setWho} onClose={back} />}
        {merge !== null && <MergeCard {...{ model, clip, net, film }} index={merge} {...mergeAt(at.findIndex((g, i) => g.merged && m.blocks[i].stage === merge + 1), at)} onClose={back} />}
        {view.at === 'shift' && <ShiftCard {...{ model, clip, net, film, who, mode }} x={650} y={150} onMode={setMode} onClose={back} />}
        {view.at === 'why' && <WhyCard x={at[11].x0 - 520} y={110} name={m.names[classes[view.index]]} why={why[view.index]} all={768} kind="numbers" expSum={clip.meta.expSum} prob={clip.meta.probs[view.index]} onClose={back} foot={`The average is over all 16 × 7 × 7 = 784 tokens, after one more layer norm.${mode === 'on' ? '' : ' This is the sum for windows that shift.'}`} />}
      </div>
    </Stage>
  );
}
/** Next to the merge box, on the side with more space. */
function mergeAt(i: number, at: ReturnType<typeof layout>) {
  const x = at[i].out + S + 16;
  return { x: x + 520 < W - 170 ? x : at[i - 1].out - 536, y: 150 };
}

function Reading({ model, clip }: { model: Pack<ModelMeta>; clip: Pack<ClipMeta> | null }) {
  const { compare, clips, names } = model.meta;
  const million = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  return (
    <>
      <h2>What is Video Swin?</h2>
      <p>
        Video Swin is a Transformer that names the action in a video. It takes the idea of <a href="#/swin">Swin</a>, small windows that move, and adds time to it. Ze Liu and colleagues described it in “Video Swin Transformer”.
      </p>
      <h2>Boxes in space and time</h2>
      <p>
        A <a href="#/vit">Vision Transformer</a> lets every token look at every other one. For a clip of 50,176 tokens that is far too much work. Video Swin cuts the clip into boxes of 8 steps, 7 rows and 7 columns. Each token compares itself only with the 392 tokens of its own box.
      </p>
      <h2>Why the boxes move</h2>
      <p>
        Two neighbours in different boxes cannot see each other, even if they touch. So in every second block the boxes move: 4 steps in time, 3 rows and 3 columns. What was an edge is now inside. The top row of the board shows the result. The middle token is felt in 1% of the clip after the first block, and in all of it after the fifth.
      </p>
      <p>
        In the last two blocks the picture has only 7 × 7 places. One window covers it, so there the boxes move only in time.
      </p>
      <h2>Next to other models</h2>
      <div className="vd-scroll">
        <table className="vd-facts">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Billion multiplications</th>
              <th scope="col">Frames</th>
              <th scope="col">Right first time</th>
              <th scope="col">Right in five</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.page && c.page !== 'swin3d' ? <a href={`#/${c.page}`}>{c.name}</a> : c.name}</th>
                <td>{million(c.params)}</td>
                <td>{c.ops.toFixed(1)}</td>
                <td>{c.frames}</td>
                <td>{c.top1.toFixed(1)}%</td>
                <td>{c.top5.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">Measured on Kinetics-400, videos with 400 kinds of action, as published with torchvision's weights. There, the answers for several parts of each video are combined. This page shows one part of each clip. The multiplications are for one part.</p>
      <h2>What happens without the shift?</h2>
      <p>
        We kept all weights and only stopped the boxes from moving. Then the middle token is never felt in more than half of the clip, because the first 8 steps and the last 8 never meet before the average at the end.
      </p>
      <p>
        The answers change less than you might think. The first horse stays at 99%. The second falls from 95% to 82%. The waves even rise, from 33% to 61%. Three clips cannot show whether the shift helps in general. And this model learned with shifts, so the test does not tell how a model trained without them would do.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a clip at the top. Choose a frame in the strip or press Play: all pictures follow. Click the number of a thin block to open it, and click any part to see its sums. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open. The strip is its own stop: there the arrow keys choose the frame.
      </p>
      <p>
        Colours: <Key />, for shares <Key scale="share" low="0%" high="largest" />, for filter weights <Key scale="weight" low="negative" high="positive" />.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's Swin3D T with its Kinetics-400 weights. All pictures, sums and answers were saved from PyTorch, for these three clips. Of each block the board shows 8 of its 96 to 768 numbers, for all places. Each picture has its own colour scale. In the token column and the first two blocks the pictures are drawn at half their width. The sums in the cards are for one token, the middle of the picture in step 9, in the head with its largest share.
      </p>
      <p>
        The top row is worked out from the rule of the windows. For the middle token it was checked in PyTorch, token by token.
      </p>
      <p>
        We did not choose the moments by hand: from each clip we took the {FRAMES} frames in the middle, at {model.meta.rate} frames a second.
      </p>
      <p>
        More to explore: <a href="#/mvit">MViT</a> saves work in another way, by pooling. The <a href="#/transformer">Transformer</a> page explains attention with words.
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
