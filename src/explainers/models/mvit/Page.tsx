import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Pixels, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Key, maxAbs, num, pct, reducedMotion, usePack } from '../../ui';
import { Answers, WhyCard } from '../video-resnet/parts';
import { ClipPicker, Credits, PlayButton, Shot, Strip, useFilm, type Film } from '../video-resnet/video';
import { BLOCK_CARD, BlockCard, CoverCard, CoverChoice, PatchCard, type Tab } from './Cards';
import { FRAMES, KEY, PLACES, ROWS, SIDE, STEPS, buildNet, cost, drawnSide, runOf, slice, type ClipMeta, type Cover, type ModelMeta, type Net, type Who } from './data';
import './mvit.css';

type View = { at: 'home' } | { at: 'patch' } | { at: 'block'; index: number; tab: Tab } | { at: 'cover' } | { at: 'why'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; who?: Who; clip?: number; cover?: Cover; amount?: number }> = [
  { view: { at: 'home' }, open: 0, title: 'This is all of MViT', text: 'Sixteen frames go in on the left. The name of an action comes out on the right. In between are 16 Transformer blocks. One is drawn wide, the others thin.' },
  { view: { at: 'patch' }, open: 0, title: 'Cut into tokens', text: 'The clip is cut into 8 steps of 56 × 56 small pieces. That makes 25,088 tokens. Each one is a list of 96 numbers.' },
  { view: { at: 'block', index: 0, tab: 'cost' }, open: 0, title: 'Far too many pairs', text: 'In a Transformer every token looks at every other one. With this many tokens, that would be 629 million comparisons in the first block alone.' },
  { view: { at: 'block', index: 0, tab: 'pool' }, open: 0, title: 'So pool the keys', text: 'MViT first gathers neighbours. Keys and values shrink from 56 × 56 to 7 × 7 places in each step. This is the big idea of the model.' },
  { view: { at: 'block', index: 0, tab: 'match' }, open: 0, title: 'Match a query and a key', text: 'As in every Transformer, a query is compared with each key. Softmax turns the scores into shares.' },
  { view: { at: 'block', index: 9, tab: 'look' }, open: 9, who: 12, title: 'Who looks where', text: 'Here the middle of the picture asks. The purple places are what it looks at, in all eight steps. So space and time are read together. Click other places.' },
  { view: { at: 'home' }, open: 3, title: 'From many small to few rich', text: 'Blocks 2, 4 and 15 pool the queries too. Then fewer tokens go on, with longer lists. Look at the bars below: the purple one is the numbers per token, the other one the tokens.' },
  { view: { at: 'block', index: 15, tab: 'look' }, open: 15, who: 'class', left: true, title: 'The class token', text: 'One extra token belongs to no place. It is the top row of the board. In each block it collects what it needs for the answer.' },
  { view: { at: 'why', index: 0 }, open: 15, left: true, title: 'The answer', text: 'Only the class token is read at the end. Its 768 numbers are weighed for each of the 400 actions.' },
  { view: { at: 'cover' }, open: 15, left: true, clip: 2, cover: 'most', amount: 1, title: 'Cover what it looks at', text: 'We hid the quarter of the clip that the class token looks at most. The waves are no longer called surfing. Hiding the least seen quarter leaves 24% for surfing water. Now try a horse.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('mvit/model');
  return model.pack ? <MViT model={model.pack} /> : <>{model.gate}</>;
}
function MViT({ model }: { model: Pack<ModelMeta> }) {
  const { clips } = model.meta;
  const [id, setId] = useState(clips[0].id);
  const { pack, gate } = usePack<ClipMeta>(`mvit/${id}`);
  const last = useRef<Pack<ClipMeta> | null>(null);
  if (pack) last.current = pack;
  const clip = last.current;
  const net = useMemo(() => clip && buildNet(model, clip), [model, clip]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(0);
  const [who, setWho] = useState<Who>(12);
  const [cover, setCover] = useState<Cover>('none');
  const [amount, setAmount] = useState(1);
  const film = useFilm(FRAMES, 8, 260);
  const thumbs = model.get('thumbs').data;
  return (
    <NetPage
      title="MViT Explainer"
      tagline="See many small tokens become few rich ones"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setCover(t?.cover ?? 'none');
        if (!t) return;
        setOpen(t.open);
        film.set(8);
        setWho(t.who ?? 12);
        if (t.amount !== undefined) setAmount(t.amount);
        setId(clips[t.clip ?? 0].id);
      }}
      controls={
        <>
          <ClipPicker clips={clips} value={id} onChange={setId} thumb={(k) => <Shot pixels={thumbs} side={56} at={clips.findIndex((c) => c.id === k)} />} />
          <PlayButton film={film} />
          <CoverChoice
            cover={cover}
            onCover={(c) => {
              setCover(c);
              if (c !== 'none') setView({ at: 'cover' });
            }}
          />
        </>
      }
      article={<Reading model={model} clip={clip} />}
    >
      {clip && net ? <Board {...{ model, clip, net, view, setView, open, setOpen, film, who, setWho, cover, setCover, amount, setAmount }} /> : gate}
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
const CLASS_Y = 92;
const CLASS_S = 34;
const CLASS_MID = CLASS_Y + CLASS_S / 2;
const INPUT = { x: 18, s: 92 };
const PATCH_X = 142;
const FROM = 194;
const TO = 1376;
const WIDE = 352;
const thinW = (TO - FROM - WIDE) / 15;
const AVG_X = 1394;
const OUT_X = 1440;
const BAR_Y = 622;
const BAR_H = 66;
/** Queries, keys and values stand in rows 0-1, 3-4 and 6-7. */
const QKV = [
  { id: 'q' as const, name: 'Q', word: 'queries', rows: [0, 1] },
  { id: 'k' as const, name: 'K', word: 'keys', rows: [3, 4] },
  { id: 'v' as const, name: 'V', word: 'values', rows: [6, 7] },
];
function layout(open: number) {
  let x = FROM;
  return Array.from({ length: 16 }, (_, i) => {
    const wide = i === open;
    const w = wide ? WIDE : thinW;
    const g = { wide, x0: x, x1: x + w, s: wide ? S : 36, qkv: x + 40, panel: x + 112, mlp: x + 248, out: wide ? x + 306 : x + (w - 36) / 2 };
    x += w;
    return g;
  });
}
const strong = (maps: ArrayLike<number>[]) => {
  const some: number[] = [];
  for (const m of maps) for (let i = 0; i < m.length; i += 7) some.push(Math.abs(m[i]));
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
  who: Who;
  setWho: (w: Who) => void;
  cover: Cover;
  setCover: (c: Cover) => void;
  amount: number;
  setAmount: (a: number) => void;
}
function Board({ model, clip, net, view, setView, open, setOpen, film, who, setWho, cover, setCover, amount, setAmount }: BoardProps) {
  const m = model.meta;
  const { classes, why } = clip.meta;
  const [head, setHead] = useState<number | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const at = useMemo(() => layout(open), [open]);
  const step = film.at >> 1;
  const block = view.at === 'block' ? view : null;
  const end = view.at === 'why';
  const pixels = clip.get('pixels').data;
  const limits = useMemo(() => ({ patch: net.patch.map((a) => strong([a])), blocks: net.blocks.map((b) => ({ out: b.out.map((a) => strong([a])), q: b.q.map((a) => strong([a])), k: b.k.map((a) => strong([a])), v: b.v.map((a) => strong([a])) })) }), [net]);
  const looks = useMemo(() => m.blocks.map((_, i) => net.look(i, 'class', 0)), [net]); // eslint-disable-line react-hooks/exhaustive-deps
  const heads = m.blocks[open].heads;
  useEffect(() => setHead(null), [open]);
  const panel = net.look(open, who, step, head !== null && head < heads ? head : null);
  const peak = Math.max(...panel);

  // The sums of a card are about one token: show its step everywhere.
  useEffect(() => {
    if (block && block.tab !== 'look' && block.tab !== 'cost') film.set(clip.meta.place[0] * 2);
  }, [block?.index, block?.tab, clip]); // eslint-disable-line react-hooks/exhaustive-deps

  const board = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: open === 0 ? 0 : ((at[open].x0 - 40) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const openBlock = (i: number) => {
    setOpen(i);
    setView({ at: 'home' });
  };
  const openCard = (index: number, tab: Tab) => {
    setOpen(index);
    setView({ at: 'block', index, tab });
  };
  const own = (i: number) => home || block?.index === i || (end && i === 15);
  const part = (i: number, tabs: Tab[]) => home || (end && i === 15) || (block?.index === i && (block.tab === 'cost' || tabs.includes(block.tab)));
  const run = runOf(clip.meta, cover, amount);
  const now = run.best[0][0] !== classes[0] ? { name: m.names[run.best[0][0]], prob: run.best[0][1] } : null;
  const state = home ? 'idle' : 'off';
  const early = home || view.at === 'patch';
  const tokensMax = cost(m.blocks[0]).before;
  const cardX = block ? (at[block.index].x1 + 16 + BLOCK_CARD < W - 8 ? at[block.index].x1 + 16 : at[block.index].x0 - BLOCK_CARD - 16) : 0;

  return (
    <Stage width={W} height={H} label="MViT, from sixteen frames to an action" onBack={back}>
      <div className="mv-board" ref={board}>
        <Wires width={W} height={H}>
          {ALL.map((r) => (
            <Wire key={r} d={curve(INPUT.x + INPUT.s + 14, CENTER, PATCH_X, midY(r))} state={early ? 'idle' : 'off'} />
          ))}
          <Wire d={`M${PATCH_X + 36} ${CLASS_MID}H${at[15].x1}`} state={home || end ? 'on' : 'off'} />
          {at.map((g, i) => {
            const from = i ? at[i - 1].out + at[i - 1].s : PATCH_X + 36;
            const mine = own(i) ? 'idle' : 'off';
            return (
              <g key={i}>
                {!g.wide && ALL.map((r) => <Wire key={r} d={`M${from} ${midY(r)}H${g.out}`} state={state} />)}
                {g.wide && (
                  <>
                    {ALL.flatMap((r) => QKV.flatMap((q) => q.rows.map((y) => <Wire key={`${r}${y}`} d={curve(from, midY(r), g.qkv, midY(y))} state={part(i, ['pool']) ? mine : 'off'} />)))}
                    {QKV.flatMap((q) => q.rows.map((y) => <Wire key={y} d={curve(g.qkv + S, midY(y), g.panel - 6, q.id === 'v' ? CENTER + 70 : CENTER - 40)} state={part(i, ['match', 'mix', 'look']) ? (home ? 'idle' : 'on') : 'off'} />))}
                    <Wire d={`M${g.panel + 112} ${CENTER}H${g.mlp}`} state={part(i, ['mix', 'mlp']) ? 'on' : 'off'} />
                    {ALL.map((r) => (
                      <Wire key={r} d={curve(g.mlp + 36, CENTER, g.out, midY(r))} state={part(i, ['mlp']) ? mine : 'off'} />
                    ))}
                    <path className="mv-skip" data-faint={!part(i, ['mix']) || undefined} d={`M${g.x0 + 8} ${TOP + 8}V${TOP - 22}H${g.panel + 124}V${CENTER - 10}`} />
                    <path className="mv-skip" data-faint={!part(i, ['mlp']) || undefined} d={`M${g.panel + 124} ${CENTER + 10}V${CENTER + 74}H${g.mlp + 46}V${CENTER + 10}`} />
                  </>
                )}
              </g>
            );
          })}
          {classes.map((_, r) => (
            <g key={r}>
              <Wire d={curve(at[15].x1, CLASS_MID, AVG_X, midY(r))} state={home || end ? 'idle' : 'off'} />
              {classes.map((__, q) => (
                <Wire key={q} d={curve(AVG_X + 16, midY(q), OUT_X - 4, midY(r))} state={end && view.index === r ? 'on' : home || end ? 'idle' : 'off'} />
              ))}
            </g>
          ))}
        </Wires>

        <At x={18} y={CLASS_Y - 4} w={122} className="mv-side" dim={!home && !end && block?.tab !== 'look'}>
          <b>class token</b>
          and where it looks in step {step + 1}
        </At>
        <Label x={INPUT.x + INPUT.s / 2 + 5} y={CENTER - INPUT.s / 2 - 62} w={120} name="clip" size="(16, 224, 224, 3)" strong dim={!early} />
        {[2, 1, 0].map((k) => (
          <At key={k} x={INPUT.x + k * 6} y={CENTER - INPUT.s / 2 - k * 6} w={INPUT.s} h={INPUT.s} className="mv-frame" dim={!early && block?.tab !== 'look'}>
            <Shot pixels={pixels} side={SIDE} at={Math.min(FRAMES - 1, film.at + k)} />
            {k === 0 && who !== 'class' && <i className="mv-mark" style={{ left: `${((who % PLACES) + 0.5) * 20}%`, top: `${(Math.floor(who / PLACES) + 0.5) * 20}%` }} />}
          </At>
        ))}
        <Label x={INPUT.x + INPUT.s / 2} y={CENTER + INPUT.s / 2 + 8} w={120} name={`frame ${film.at + 1} of ${FRAMES}`} dim={!early} />

        <Label x={PATCH_X + 18} y={TOP - 24} w={60} name="tokens" dim={!early} />
        {net.patch.map((map, r) => (
          <Neuron key={r} x={PATCH_X} y={rowY(r) + 2} size={36} data={slice(map, 28, step)} rows={28} cols={28} limit={limits.patch[r]} label={`Number ${m.patch[r]} of all tokens, step ${step + 1}`} dim={!early} active={view.at === 'patch'} onOpen={() => setView({ at: 'patch' })} />
        ))}
        <At x={PATCH_X - 12} y={BOTTOM + 8} w={60} className="mv-small" dim={!early}>
          56 × 56
          <br />
          96 long
        </At>

        {m.blocks.map((b, i) => {
          const g = at[i];
          const cx = (g.x0 + g.x1) / 2;
          const d = net.blocks[i];
          const side = drawnSide(b.side);
          const c = cost(b);
          const shrinks = b.strideQ > 1;
          return (
            <div key={i}>
              <Label x={cx} y={14} w={g.wide ? 320 : 50} name={g.wide ? `Block ${i + 1}` : i + 1} size={g.wide ? `${b.heads} ${b.heads > 1 ? 'heads' : 'head'}, ${b.dim} numbers per token` : undefined} strong={g.wide} dim={!own(i)} onClick={() => openBlock(i)} />
              <Neuron x={g.wide ? g.panel + 36 : cx - CLASS_S / 2} y={CLASS_Y} size={CLASS_S} data={slice(looks[i], KEY, step)} rows={KEY} cols={KEY} scale="share" limit={maxAbs(looks[i])} label={`Where the class token looks in block ${i + 1}, step ${step + 1}`} dim={!own(i) && !end} active={block?.index === i && block.tab === 'look' && who === 'class'} onOpen={() => { setWho('class'); openCard(i, 'look'); }} />
              {g.wide && (
                <>
                  {QKV.map((q, j) => {
                    const s = q.id === 'q' ? side : b.keySide;
                    return (
                      <div key={q.id}>
                        <At x={g.qkv - 24} y={midY(q.rows[0]) + PITCH / 2 - 10} dim={!part(i, ['pool', 'match', 'mix'])}>
                          <span className="mv-letter" title={q.word}>
                            {q.name}
                          </span>
                        </At>
                        <At x={g.qkv - 16} y={rowY(q.rows[1]) + S + 2} w={S + 32} className="mv-small" dim={!part(i, ['pool', 'match', 'mix'])}>
                          <b>{q.word}</b>
                          <br />
                          {q.id === 'q' ? b.side : b.keySide} × {q.id === 'q' ? b.side : b.keySide}
                        </At>
                        {d[q.id].map((map, k) => (
                          <Neuron key={k} x={g.qkv} y={rowY(q.rows[k])} size={S} data={slice(map, s, step)} rows={s} cols={s} limit={limits.blocks[i][q.id][k]} label={`Block ${i + 1}, ${q.word}, number ${m.head[i][j][k]}`} dim={!part(i, ['pool', 'match', 'mix'])} active={block?.index === i && block.tab === 'pool'} onOpen={() => openCard(i, 'pool')} />
                        ))}
                      </div>
                    );
                  })}
                  <At x={g.panel - 8} y={CENTER - 146} w={122} className="mv-small" dim={!part(i, ['look', 'match', 'mix'])}>
                    <b>who looks where</b>
                    <br />
                    {who === 'class' ? 'the class token asks' : 'the marked place asks'}
                  </At>
                  <At x={g.panel} y={CENTER - 108} w={105} dim={!part(i, ['look', 'match', 'mix'])}>
                    <button type="button" data-nav="" tabIndex={-1} className="mv-panel" data-on={(block?.index === i && block.tab === 'look') || undefined} aria-label={`Block ${i + 1}: shares over all eight steps, for ${who === 'class' ? 'the class token' : 'the marked place'}`} onClick={() => openCard(i, 'look')}>
                      {Array.from({ length: STEPS }, (_, t) => (
                        <span key={t} data-now={t === step || undefined}>
                          <Pixels data={slice(panel, KEY, t)} rows={KEY} cols={KEY} scale="share" limit={peak} />
                        </span>
                      ))}
                    </button>
                  </At>
                  <At x={g.panel + 115} y={CENTER - 9} dim={!part(i, ['mix'])}>
                    <button type="button" data-nav="" tabIndex={-1} className="mv-plus" aria-label={`Block ${i + 1}: mix the values`} onClick={() => openCard(i, 'mix')}>
                      +
                    </button>
                  </At>
                  <At x={g.mlp} y={CENTER - 34} w={36} h={68} dim={!part(i, ['mlp'])}>
                    <button type="button" data-nav="" tabIndex={-1} className="mv-box" data-on={(block?.index === i && block.tab === 'mlp') || undefined} onClick={() => openCard(i, 'mlp')}>
                      MLP
                    </button>
                  </At>
                  <At x={g.mlp + 37} y={CENTER - 9} dim={!part(i, ['mlp'])}>
                    <span className="mv-plus" aria-hidden="true">
                      +
                    </span>
                  </At>
                  <At x={g.x0 + 60} y={TOP - 40} w={130} className="mv-small" dim={!part(i, ['mix'])}>
                    shortcut
                  </At>
                </>
              )}
              {d.out.map((map, r) => (
                <Neuron key={r} x={g.out} y={rowY(r) + (S - g.s) / 2} size={g.s} data={slice(map, side, step)} rows={side} cols={side} limit={limits.blocks[i].out[r]} label={`Block ${i + 1}, number ${m.stage[b.stage][r]} of all tokens${g.wide ? '' : '. Open this block'}`} dim={!part(i, ['mlp'])} onOpen={() => (g.wide ? openCard(i, 'mlp') : openBlock(i))} />
              ))}
              <At x={(g.wide ? g.out + S / 2 : cx) - 30} y={BOTTOM + 8} w={60} className="mv-small" dim={!own(i)}>
                {shrinks || i === 0 || g.wide ? <b>{b.side} × {b.side}</b> : `${b.side} × ${b.side}`}
                <br />
                {b.dim} long
              </At>
              <At x={(g.wide ? g.out + S / 2 : cx) - 25} y={BAR_Y} w={50} h={BAR_H} dim={!home && block?.tab !== 'cost'}>
                <div className="mv-bars" role="img" aria-label={`Block ${i + 1} gives ${c.queries.toLocaleString('en')} tokens of ${b.dim} numbers`}>
                  <i style={{ height: `${(c.queries / tokensMax) * 100}%` }} />
                  <i style={{ height: `${(b.dim / 768) * 100}%` }} />
                </div>
              </At>
              {(i === 0 || shrinks) && (
                <At x={(g.wide ? g.out + S / 2 : cx) - 32} y={BAR_Y + BAR_H + 2} w={64} className="mv-small" dim={!home && block?.tab !== 'cost'}>
                  {c.queries.toLocaleString('en')}
                </At>
              )}
            </div>
          );
        })}
        <At x={18} y={BAR_Y + 14} w={150} dim={!home && block?.tab !== 'cost'}>
          <span className="mv-key">tokens</span>
          <span className="mv-key">numbers per token</span>
        </At>

        <Label x={AVG_X + 8} y={BOTTOM + 8} w={66} name="class" size="(768)" dim={!home && !end} />
        {why[0].average.map((v, r) => (
          <Neuron key={r} x={AVG_X} y={midY(r) - 8} size={16} data={Float32Array.of(v)} rows={1} cols={1} limit={maxAbs(why[0].average)} label={`Number ${why[0].channels[r]} of the class token: ${num(v, 3)}`} dim={!home && !end} onOpen={() => setView({ at: 'why', index: 0 })} />
        ))}
        <Answers x={OUT_X} w={152} top={TOP - 56} ys={classes.map((_, r) => midY(r))} names={m.names} classes={classes} probs={run.probs} now={now} dim={!home && !end && view.at !== 'cover'} active={view.at === 'why' ? view.index : null} onOpen={(index) => setView({ at: 'why', index })} />

        <At x={18} y={732}>
          <Strip pixels={pixels} side={SIDE} count={FRAMES} film={film} size={58} seen={view.at === 'patch' ? [Math.max(0, step * 2 - 1), step * 2 + 1] : null} label="The 16 frames the network gets" />
        </At>
        <At x={18} y={800} w={1000} className="mv-strip">
          {cover === 'none' ? `The ${FRAMES} frames, ${m.rate} a second. Two frames make one step in time.${view.at === 'patch' ? ' The bracket shows the frames under the filter.' : ''}` : 'The answers are for the covered clip. The maps still show the whole clip.'}
        </At>
        {home && (
          <Note x={1036} y={748} w={150}>
            click a frame, or press Play
          </Note>
        )}

        {view.at === 'patch' && <PatchCard {...{ model, clip, net, film }} x={PATCH_X + 58} y={110} onClose={back} />}
        {block && <BlockCard {...{ model, clip, net, film, who, head }} index={block.index} tab={block.tab} x={cardX} y={92} onTab={(tab) => setView({ ...block, tab })} onWho={setWho} onHead={setHead} onClose={back} />}
        {view.at === 'cover' && <CoverCard {...{ model, clip, net, film, cover, amount }} x={770} y={92} onCover={setCover} onAmount={setAmount} onClose={back} />}
        {view.at === 'why' && <WhyCard x={at[15].x0 - 520} y={110} name={m.names[classes[view.index]]} why={why[view.index]} all={768} kind="numbers" average="Class token" expSum={clip.meta.expSum} prob={clip.meta.probs[view.index]} onClose={back} foot={`After block 16 and one more layer norm, only the class token is read.${cover === 'none' ? '' : ' This is the sum for the whole clip.'}`} />}
      </div>
    </Stage>
  );
}

function Reading({ model, clip }: { model: Pack<ModelMeta>; clip: Pack<ClipMeta> | null }) {
  const { compare, clips, names } = model.meta;
  const million = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  return (
    <>
      <h2>What is MViT?</h2>
      <p>
        MViT stands for Multiscale Vision Transformer. It names the action in a video. Like the <a href="/vit/">Vision Transformer</a> it cuts the picture into tokens and lets them look at each other. New is that the number of tokens changes on the way.
      </p>
      <p>
        Haoqi Fan and colleagues at Facebook AI Research and UC Berkeley described the first version in “Multiscale Vision Transformers”. This page shows the second version, in its small size, from “MViTv2: Improved Multiscale Vision Transformers for Classification and Detection”.
      </p>
      <h2>Many small, few rich</h2>
      <p>
        At the start there are 25,088 tokens with 96 numbers each. They know tiny parts of the picture. At the end there are 392 tokens with 768 numbers each. Networks with filters, such as <a href="/resnet/">ResNet</a>, work in this way too: large maps with simple features first, small maps with rich ones last.
      </p>
      <h2>Pooling inside attention</h2>
      <p>
        Every block pools the keys and values. A query then compares itself with a few hundred or a few thousand keys, not with 25,000. Blocks 2, 4 and 15 pool the queries as well. As each query gives one new token, this is what makes the picture smaller.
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
                <th scope="row">{c.page && c.page !== 'mvit' ? <a href={`/${c.page}/`}>{c.name}</a> : c.name}</th>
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
      <h2>Does it need what it looks at?</h2>
      <p>
        We covered the places that the class token looks at most, and ran the network again. Then we did the same with the places it looks at least. For the waves the difference is large: with the most seen quarter covered, surfing water falls from 36% to under 1%. With the least seen quarter covered it keeps 24%, though ice fishing then comes first.
      </p>
      <p>
        The horses are a surprise. The first one keeps about 70% or more in all six tests, whichever places are covered. The second one falls further: with half of the clip covered it keeps 25% without the most seen places, and 51% without the least seen ones. So shares show where the model looks, but not everything it looks at is needed for the answer.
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
        The model is torchvision's MViT V2 S with its Kinetics-400 weights. All pictures, sums and answers were saved from PyTorch, for these three clips. Of each block the board shows 8 of its 96 to 768 numbers, for all places. Each picture has its own colour scale. In the first block and the token column they are drawn at half their width. The sums in the cards are for one token, the middle of the picture in step 5, in the head with its largest share.
      </p>
      <p>
        We did not choose the moments by hand: from each clip we took the {FRAMES} frames in the middle, at {model.meta.rate} frames a second, the speed used to measure this model.
      </p>
      <p>
        More to explore: <a href="/swin3d/">Video Swin</a> saves work in another way, with small windows. The <a href="/transformer/">Transformer</a> page explains attention with words.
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
