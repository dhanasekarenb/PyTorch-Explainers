import { memo, useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Pixels, Stage, Wire, Wires, type TourStep } from '../../net';
import { maxAbs, num, usePack } from '../../ui';
import { Answers, Column, Fan, Heading, Input, Photos, Rows, Scale, strong, useFocusInto, useFollow, useSmall } from '../mobilenet-v3/shared/board';
import { ClassCard, ConvCard, DepthCard, OneCard, SumCard, million, whole } from '../mobilenet-v3/shared/cards';
import { Reading } from './Article';
import { PatternCard, cutText, type Tab } from './Cards';
import { BLOCKS, EVERY, ROWS, buildNet, recipes, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG_X, BARS, BOTTOM, CELL, CONV_X, H, INPUT_X, LAST_X, OUT_X, RECIPE, S, THIN, TOP, W, layout, midY, rowY } from './layout';
import './mnas.css';

/** Widen, depth, narrow and sum are about the block that is open. */
type View = { at: 'home' } | { at: 'conv' | 'widen' | 'depth' | 'narrow' | 'sum' | 'last' | 'class'; row: number } | { at: 'pattern'; tab: Tab };

const TOUR: Array<TourStep & { view: View; open: number; cut?: Cut }> = [
  { view: { at: 'home' }, open: 5, title: 'This is all of MNASNet', text: 'A photo goes in on the left and the answer comes out on the right. In between are 17 blocks in seven groups. One block is open, the others are thin. Blue is positive, red is negative.' },
  { view: { at: 'home' }, open: 8, title: 'A program chose this design', text: 'Each box at the top is the recipe of one group. The dark choices are the ones this group uses. People set the rules, then an automatic search tried many networks and timed them on a phone.' },
  { view: { at: 'pattern', tab: 'recipe' }, open: 8, title: 'An uneven pattern', text: 'By hand, people usually repeat one block. The search did not: filter size, widening and the number of blocks change from group to group, and not in a simple order.' },
  { view: { at: 'depth', row: 3 }, open: 5, title: 'A 5×5 filter at work', text: 'Block 6 has large filters. Each map gets its own filter, which reads 25 spots for every new value. On the board, the small brown and teal squares are these filters. Larger squares are 5×5.' },
  { view: { at: 'pattern', tab: 'reach' }, open: 5, title: 'Why 5×5 pays off', text: 'Two 3×3 blocks in a row see just as far as one 5×5 block. But they do all the widening and narrowing twice, so they need far more multiplications and more time.' },
  { view: { at: 'narrow', row: 2 }, open: 8, title: 'Most work is in the mixing', text: 'In block 9, every new map is a mix of all 240 maps at one spot. The two 1×1 layers, widen and narrow, take about three quarters of the multiplications here. The 5×5 filters take the rest.' },
  { view: { at: 'pattern', tab: 'clock' }, open: 16, left: true, title: 'Time it, do not count it', text: 'Block 17 multiplies about twice as much as block 1, but does not take longer. Counting would mislead a search. That is why this one used a stopwatch on a phone.' },
  { view: { at: 'pattern', tab: 'cut' }, open: 14, cut: { block: 14, mode: 'ring' }, title: 'What if the ring is cut off?', left: true, text: 'Here a trained 5×5 filter layer loses its outer ring. Each bar is a real run with the cut in another block. Crosses mark runs where the answer changed.' },
  { view: { at: 'class', row: 0 }, open: 16, left: true, title: 'From maps to an answer', text: 'The last 1,280 maps are averaged. Every class weighs these numbers in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('mnasnet/model');
  return model.pack ? <MNASNet model={model.pack} /> : <>{model.gate}</>;
}

function MNASNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`mnasnet/${id}`);
  // The old photo stays on the board until the new one is here.
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const photo = last.current?.pack ?? null;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(5);
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="MNASNet Explainer"
      tagline="See the network an automatic search found with a stopwatch"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(t.open);
        setCut(t?.cut ?? null);
      }}
      controls={
        <>
          <Photos folder="mnasnet" ids={photos.map((p) => p.id)} value={id} onChange={setId} />
          <div className="m3-status" role="status">
            {cut ? (
              <>
                <strong>{cutText(cut)}</strong>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                  Undo
                </button>
              </>
            ) : (
              <span className="xp-muted">Click a recipe or a thin block to open it. Click a picture to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === last.current?.id)?.credit ?? ''} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, cut, setCut }} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
/** The first group makes only 8 maps. They stand in the middle of the ten rows. */
const lift = (n: number) => (ROWS - n) / 2;
const mids = (n: number) => Array.from({ length: n }, (_, r) => midY(r + lift(n)));
const MIDS = mids(ROWS);

/** One row of a thin block: one of its filters and one of the maps it makes. */
const ThinRow = memo(function ThinRow({ block, row, x, filter, k, map, side, limit, dimMap, dimFilter, onOpen }: { block: number; row: number; x: number; filter: Float32Array; k: number; map: Float32Array | null; side: number; limit: number; dimMap: boolean; dimFilter: boolean; onOpen: (block: number, row: number) => void }) {
  const small = useSmall(map ?? filter, map ? side : k);
  const n = Math.min(side, 28);
  const f = k * THIN.cell;
  const off = (THIN.filter - f) / 2;
  return (
    <At x={x} y={rowY(row) + (S - THIN.map) / 2}>
      <button type="button" data-nav="" tabIndex={-1} className="mn-thin" style={{ width: THIN.w, height: THIN.map }} title={`Open block ${block + 1}`} aria-label={`Open block ${block + 1}, row ${row + 1}. ${k}×${k} filters`} onClick={() => onOpen(block, row)}>
        <span data-faint={dimFilter || undefined} style={{ left: off, top: (THIN.map - f) / 2, width: f, height: f }}>
          <Pixels data={filter} rows={k} cols={k} limit={maxAbs(filter)} scale="weight" />
        </span>
        {map && (
          <span data-faint={dimMap || undefined} style={{ left: THIN.filter + 2, top: 0, width: THIN.map, height: THIN.map }}>
            <Pixels data={small} rows={n} cols={n} limit={limit} />
          </span>
        )}
      </button>
    </At>
  );
});

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  cut: Cut;
  setCut: (c: Cut) => void;
}
type Col = 'recipe' | 'input' | 'conv' | 'before' | 'widen' | 'filter' | 'depth' | 'change' | 'out' | 'last' | 'class' | 'bars';
function Board({ model, photo, net, view, setView, open, setOpen, cut, setCut }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const places = useMemo(() => layout(m.blocks, open), [m, open]);
  const groups = useMemo(() => recipes(m), [m]);
  const b = net.blocks[open];
  const here = places[open];
  const at = here.parts!;
  const before = open === 0 ? { x: CONV_X, w: S } : { x: places[open - 1].outX, w: places[open - 1].outW };
  const make: 'change' | 'out' = b.shortcut ? 'change' : 'out';
  const plusX = b.shortcut ? (at.change! + S + at.out!) / 2 : 0;
  const names = { in: open === 0 ? m.inner[0] : m.outs[m.blocks[open - 1].group], inner: m.inner[open], out: m.outs[b.group] };
  const [inMids, outMids] = [mids(names.in.length), mids(names.out.length)];
  const outY = (r: number) => rowY(r + lift(names.out.length));

  const focusInto = useFocusInto(open);
  const openBlock = useCallback(
    (k: number, row?: number) => {
      if (row !== undefined) focusInto(`[data-col="${m.blocks[k].widen ? 'widen' : 'depth'}"] > :nth-child(${row + 1}) button`);
      if (cut && cut.block < EVERY && cut.block !== k) setCut(null);
      setOpen(k);
      setView({ at: 'home' });
    },
    [setOpen, setView, cut, setCut, m], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const anchor = useFollow(open, home, here.x, W);

  const limits = useMemo(() => ({ conv: strong(net.first.maps), outs: m.outs.map((_, g) => strong(net.blocks.filter((q) => q.group === g).flatMap((q) => q.result))), last: strong(net.last.maps), average: Math.max(...net.last.averages.map(Math.abs)) }), [net, m]);
  const inside = useMemo(() => strong([...b.read, ...b.dw]), [b]);
  const mults = useMemo(() => m.blocks.map((q) => Object.values(q.cost).reduce((t, c) => t + c.mults, 0)), [m]);

  const hover = (key: string) => (r: number) => (on: boolean) => setOver((o) => (on ? `${key}:${r}` : o === `${key}:${r}` ? null : o));
  const row = 'row' in view ? view.row : -1;
  /** Which parts stay bright while a card is open: what goes in, and what comes out. */
  const bright = (col: Col, r = 0): boolean => {
    if (home) return true;
    const mine = r === row;
    switch (view.at) {
      case 'conv':
        return col === 'input' || (col === 'conv' && mine);
      case 'widen':
        return col === 'before' || (col === 'widen' && mine);
      case 'depth':
        return mine && (col === 'depth' || col === 'filter' || col === (b.widen ? 'widen' : 'before'));
      case 'narrow':
        return col === 'depth' || (mine && col === make);
      case 'sum':
        return mine && (col === 'before' || col === 'change' || col === 'out');
      case 'last':
        return (col === 'last' && mine) || (col === 'out' && open === BLOCKS - 1);
      case 'class':
        return col === 'class' || col === 'last';
      default:
        return view.at === 'pattern' && { recipe: col === 'recipe' || col === 'filter', reach: col === 'filter' || col === 'bars', clock: col === 'bars', cut: col === 'filter' || col === 'class' }[view.tab];
    }
  };
  const some = (col: Col) => ALL.some((r) => bright(col, r));
  /** The row whose lines are lit: the opened one, or the one under the pointer. */
  const lit = (col: string, when: View['at']) => (view.at === when && row >= 0 ? row : home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const dimCol = (col: Col) => (r: number) => !bright(col, r);
  const active = (when: View['at']) => (r: number) => view.at === when && row === r;
  const go = (kind: 'conv' | 'widen' | 'depth' | 'narrow' | 'sum' | 'last' | 'class') => (r: number) => setView({ at: kind, row: r });
  const heading = (x: number, name: string, size: string, col: Col) => <Heading x={x + S / 2} y={BOTTOM + 4} w={74} name={name} size={size} on={some(col)} home={home} />;
  /** Beside its part: on the right where it fits, else on the left of what feeds it. */
  const beside = (x: number, w: number, source: number) => {
    const limit = W - 8 - w;
    if (x + S + 4 <= limit) return Math.min(x + S + 18, limit);
    return source - w >= 8 ? Math.max(4, source - 18 - w) : Math.max(8, x - 18 - w);
  };
  const run = cut ? photo.meta.off[cut.mode][cut.block] : null;
  const cardY = TOP - 40;
  const block = `Block ${open + 1}`;
  const topMults = Math.max(...mults);
  const topMs = Math.max(...m.ms.slice(1, -1));

  return (
    <Stage width={W} height={H} label="MNASNet 0.5, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <Fan x1={INPUT_X + 40} x2={CONV_X} from={INPUT_MIDS} to={MIDS} row={lit('conv', 'conv')} off={!home} />
        {b.widen && <Fan x1={before.x + before.w} x2={at.widen!} from={inMids} to={MIDS} row={lit('widen', 'widen')} off={!home} />}
        <Rows x1={b.widen ? at.widen! + S : before.x + before.w} x2={at.filter!} ys={MIDS} row={lit('depth', 'depth')} off={!home} strong />
        <Rows x1={at.filter! + S} x2={at.depth!} ys={MIDS} row={lit('depth', 'depth')} off={!home} strong />
        <Fan x1={at.depth! + S} x2={at[make]!} from={MIDS} to={outMids} row={lit(make, 'narrow')} off={!home} />
        {b.shortcut && (
          <>
            <Rows x1={at.change! + S} x2={at.out!} ys={outMids} row={lit('out', 'sum')} off={!home} />
            <path className="m3-skip" data-faint={(!home && view.at !== 'sum') || undefined} d={`M${before.x + before.w / 2} ${TOP + 5}V${TOP - 10}Q${before.x + before.w / 2} ${TOP - 18} ${before.x + before.w / 2 + 10} ${TOP - 18}H${plusX}V${midY(9)}`} />
          </>
        )}
        {places.map((p, i) => {
          if (i === open || !m.blocks[i].shortcut) return null;
          const [a, z] = [places[i - 1].outX + places[i - 1].outW / 2, p.outX + p.outW / 2];
          return <path key={i} className="m3-skip" data-faint={!home || undefined} d={`M${a + 3} ${TOP + 5}C${a + 3} ${TOP - 16} ${z - 3} ${TOP - 16} ${z - 3} ${TOP + 5}`} />;
        })}
        {groups.map(({ g, ks }) => {
          const [l, r] = [places[ks[0]].x, places[ks.at(-1)!].x + places[ks.at(-1)!].w];
          const from = Math.max(RECIPE.x(g) + 14, Math.min(RECIPE.x(g) + RECIPE.w - 14, (l + r) / 2));
          const y = RECIPE.y + RECIPE.h;
          return <path key={g} className="mn-tie" data-open={b.group === g || undefined} d={`M${from} ${y}C${from} ${y + 14} ${(l + r) / 2} ${y + 4} ${(l + r) / 2} ${y + 18}M${l} ${y + 24}V${y + 18}H${r}V${y + 24}`} />;
        })}
        {open !== BLOCKS - 1 && home && MIDS.map((y) => <Wire key={y} d={`M${places[BLOCKS - 1].outX + THIN.map} ${y}H${LAST_X}`} />)}
        {open === BLOCKS - 1 && <Fan x1={at.out! + S} x2={LAST_X} from={MIDS} to={MIDS} row={lit('last', 'last')} off={!home} />}
        <Rows x1={LAST_X + S} x2={AVG_X} ys={MIDS} row={null} off={!home} />
        <Fan x1={AVG_X + CELL} x2={OUT_X - 4} from={MIDS} to={MIDS} row={lit('class', 'class')} off={!home} />
      </Wires>
      <span ref={anchor} hidden />

      {/* The recipe of each group. */}
      {groups.map(({ g, ks, kernel, widen, repeats, out, side }) => (
        <At key={g} x={RECIPE.x(g)} y={RECIPE.y} w={RECIPE.w} h={RECIPE.h} dim={!bright('recipe') && b.group !== g}>
          <button type="button" data-nav="" tabIndex={-1} className="mn-recipe" data-open={b.group === g || undefined} aria-label={`Group ${g + 1}: ${kernel}×${kernel} filters, ${widen ? `widens ${widen} times` : 'does not widen'}, ${repeats} ${repeats === 1 ? 'block' : 'blocks'}, ${out} maps. Open block ${ks[0] + 1}`} onClick={() => openBlock(ks[0])}>
            <span>
              <b>Group {g + 1}</b> {out} maps, {side} × {side}
            </span>
            <span>
              filter
              <span className="mn-pick">
                {[3, 5].map((k) => (
                  <i key={k} data-on={k === kernel || undefined}>
                    {k}×{k}
                  </i>
                ))}
              </span>
              <span className="mn-squares">
                {ks.map((k) => (
                  <i key={k} />
                ))}
              </span>
            </span>
            <span>
              widen
              <span className="mn-pick">
                {[0, 3, 6].map((k) => (
                  <i key={k} data-on={k === widen || undefined}>
                    {k ? `×${k}` : 'no'}
                  </i>
                ))}
              </span>
              <span>
                {repeats} {repeats === 1 ? 'block' : 'blocks'}
              </span>
            </span>
          </button>
        </At>
      ))}
      <At x={INPUT_X} y={112} w={138} dim={!home}>
        <button type="button" data-nav="" tabIndex={-1} className="mn-ask" onClick={() => setView({ at: 'pattern', tab: 'recipe' })}>
          What was searched?
        </button>
      </At>

      <Label x={INPUT_X + 20} y={INPUT_Y - 42} w={92} name="photo" size="(224, 224, 3)" dim={!bright('input')} />
      <Input x={INPUT_X} y={INPUT_Y} gap={INPUT_GAP} pixels={photo.get('pixels').data} dim={!bright('input')} />
      <Heading x={CONV_X + S / 2} y={BOTTOM + 4} w={92} name="first layer" size="16 maps" on={some('conv')} home={home} />
      <Column x={CONV_X} ys={rowY} size={S} maps={net.first.maps} side={112} limit={limits.conv} name={(r) => `First layer, map ${m.inner[0][r]}`} dim={(r) => !bright('conv', r) && !(open === 0 && bright('before', r))} active={active('conv')} onOver={hover('conv')} onOpen={go('conv')} />

      {net.blocks.map((q, i) => {
        if (i === open) return null;
        const up = lift(q.result.length);
        return (
          <div key={i}>
            {ALL.map((r) => (
              <ThinRow key={r} block={i} row={r} x={places[i].x} filter={q.depth.weight(r)} k={q.kernel} map={q.result[r - up] ?? null} side={q.side} limit={limits.outs[q.group]} dimFilter={!(home || (view.at === 'pattern' && bright('filter')))} dimMap={!home && !(i === open - 1 && bright('before', r - up))} onOpen={openBlock} />
            ))}
            <At x={places[i].x} y={BOTTOM + 5} w={THIN.w} className="mn-count" dim={!home && view.at !== 'pattern'}>
              {i + 1}
            </At>
          </div>
        );
      })}

      {/* The open block. */}
      <At x={here.x - 24} y={RECIPE.h + 28} w={here.w + 48} className="mn-title" dim={!home && ['conv', 'class'].includes(view.at)}>
        <b>{block}</b>: {b.in} → {whole(b.wide)} → {b.out} maps
      </At>
      {b.widen && <Column col="widen" x={at.widen!} ys={rowY} size={S} maps={b.read} side={b.from} limit={inside} name={(r) => `${block}, widened map ${names.inner[r]}`} dim={dimCol('widen')} active={active('widen')} onOver={hover('widen')} onOpen={go('widen')} />}
      {ALL.map((r) => {
        const w = b.depth.weight(r);
        const f = b.kernel === 5 ? S : 22;
        return <Neuron key={`${open}-${r}`} x={at.filter! + (S - f) / 2} y={rowY(r) + (S - f) / 2} size={f} data={w} rows={b.kernel} cols={b.kernel} scale="weight" limit={maxAbs(w)} label={`${block}, ${b.kernel}×${b.kernel} filter of map ${names.inner[r]}`} dim={!bright('filter', r)} active={active('depth')(r)} onOver={hover('depth')(r)} onOpen={() => go('depth')(r)} />;
      })}
      <Column col="depth" x={at.depth!} ys={rowY} size={S} maps={b.dw} side={b.side} limit={inside} name={(r) => `${block}, filtered map ${names.inner[r]}`} dim={dimCol('depth')} active={active('depth')} onOver={hover('depth')} onOpen={go('depth')} />
      {b.shortcut && <Column x={at.change!} ys={outY} size={S} maps={b.change} side={b.side} limit={limits.outs[b.group]} name={(r) => `${block}, narrowed map ${names.out[r]}`} dim={dimCol('change')} active={active('narrow')} onOver={hover('change')} onOpen={go('narrow')} />}
      <Column x={at.out!} ys={outY} size={S} maps={b.result} side={b.side} limit={limits.outs[b.group]} name={(r) => `${block}, result ${names.out[r]}`} dim={dimCol('out')} active={active(b.shortcut ? 'sum' : 'narrow')} onOver={hover('out')} onOpen={go(b.shortcut ? 'sum' : 'narrow')} />
      {b.shortcut && (
        <At x={plusX - 10} y={TOP - 28} dim={!home && view.at !== 'sum'}>
          <span className="m3-plus">+</span>
        </At>
      )}
      {b.widen && heading(at.widen!, 'widen', `${b.wide} maps`, 'widen')}
      {heading(at.filter!, 'filter', `${b.kernel}×${b.kernel}`, 'filter')}
      {heading(at.depth!, 'filtered', 'one by one', 'depth')}
      {b.shortcut && heading(at.change!, 'narrow', `${b.out} maps`, 'change')}
      {heading(at.out!, b.shortcut ? 'add input' : 'narrow', `${b.out} maps`, 'out')}

      {/* What each block costs, counted and timed. */}
      {(
        [
          ['Multiplications (M)', BARS.counts, mults.map((v) => [v / topMults, (v / 1e6).toFixed(1), `${million(v)} million`]), false],
          ['Time (ms)', BARS.times, m.ms.slice(1, -1).map((v) => [v / topMs, num(v), `${num(v)} milliseconds`]), true],
        ] as Array<[string, number, Array<[number, string, string]>, boolean]>
      ).map(([name, y, bars, time]) => (
        <div key={name}>
          <At x={INPUT_X} y={y + 8} w={138} dim={!bright('bars')}>
            <button type="button" data-nav="" tabIndex={-1} className="mn-ask" onClick={() => setView({ at: 'pattern', tab: 'clock' })}>
              {name}
            </button>
          </At>
          <At x={0} y={y} w={W} h={BARS.h + 14} className="mn-bars">
            <svg className="mn-chart" width={W} height={BARS.h + 14} viewBox={`0 0 ${W} ${BARS.h + 14}`} role="img" aria-label={`${name} of each block: ${bars.map((v, i) => `${i + 1}: ${v[2]}`).join(', ')}`}>
              {bars.map(([v, text, long], i) => {
                const mid = places[i].x + places[i].w / 2;
                return (
                  <g key={i} data-faint={!bright('bars') || undefined}>
                    <rect data-time={time || undefined} x={mid - 17} y={12 + BARS.h * (1 - v)} width={34} height={BARS.h * v} />
                    <text data-open={i === open || undefined} x={mid} y={8 + BARS.h * (1 - v)} textAnchor="middle">
                      {i === open ? long : text}
                    </text>
                  </g>
                );
              })}
            </svg>
          </At>
        </div>
      ))}

      {heading(LAST_X, 'widen', '1,280 maps', 'last')}
      <Column x={LAST_X} ys={rowY} size={S} maps={net.last.maps} side={7} limit={limits.last} name={(r) => `Last maps, map ${m.last[r]}`} dim={dimCol('last')} active={active('last')} onOver={hover('last')} onOpen={(r) => (setOpen(BLOCKS - 1), setView({ at: 'last', row: r }))} />
      <Heading x={AVG_X + CELL / 2} y={BOTTOM + 4} w={56} name="average" size="(1280)" on={some('last')} home={home} />
      {ALL.map((r) => (
        <Neuron key={r} x={AVG_X} y={midY(r) - 9} size={CELL} height={18} data={net.last.averages.slice(r, r + 1)} rows={1} cols={1} limit={limits.average} label={`Average of map ${m.last[r]}: ${num(net.last.averages[r], 3)}`} dim={!bright('last', r)} />
      ))}
      <Label x={OUT_X + 54} y={TOP - 46} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!bright('class')} />
      <Answers x={OUT_X} w={W - OUT_X - 6} bar={108} ys={(r) => rowY(r) + 1} photo={photo.meta} names={m.names} run={run} foot={BOTTOM + 8} dim={!bright('class')} now={view.at === 'class' ? row : null} onOver={hover('class')} onOpen={go('class')} />

      {home && (
        <>
          <Scale x={at.widen ?? at.filter!} y={BOTTOM + 38} w={S * 2 + 24} limit={inside} />
          <Scale x={at[make]!} y={BOTTOM + 38} w={S + 56} limit={limits.outs[b.group]} />
        </>
      )}

      {view.at === 'conv' && <ConvCard x={beside(CONV_X, 690, 0)} y={cardY} first={net.first} side={224} row={row} channel={m.inner[0][row]} onClose={back} foot="In each cell the top number is the pixel and the bottom number is the weight. The filter moves 2 pixels at a time. It has 16 filters, half as many as in the full-width design." />}
      {view.at === 'widen' && b.widenLine && (
        <OneCard x={beside(at.widen!, 690, before.x)} y={cardY} title={`${block}: widen, map ${names.inner[row]}`} sources={b.input} side={b.from} channels={names.in} of={b.in} line={b.widenLine} row={row} after={b.raw![row]} curve={b.curve} onClose={back} foot={`A 1×1 layer looks at one spot and mixes all ${b.in} maps. The block makes ${b.wide} maps this way. ${b.wide === b.in * 3 ? 'Three times as many is the cheap choice. MobileNet V2 uses six almost everywhere.' : 'Six times as many is what MobileNet V2 uses almost everywhere. Here, groups 2 and 3 get by with three.'}`} />
      )}
      {view.at === 'depth' && (
        <DepthCard
          x={beside(at.depth!, 690, at.widen ?? before.x)}
          y={cardY}
          b={b}
          row={row}
          channel={names.inner[row]}
          onClose={back}
          foot={
            <>
              Each of the {whole(b.wide)} maps has its own {b.kernel}×{b.kernel} filter. All filters of this block together have {whole(b.cost.depth.weights)} weights, and the block has {whole(Object.values(b.cost).reduce((t, c) => t + c.weights, 0))}. {b.kernel === 5 ? `With 3×3 filters it would be ${whole(9 * b.wide)}.` : `With 5×5 filters it would be ${whole(25 * b.wide)}.`}
              {b.stride === 2 && ' The filter moves 2 cells at a time, so the map gets half as wide.'}
            </>
          }
        />
      )}
      {view.at === 'narrow' && (
        <OneCard x={beside(at[make]!, 690, at.depth!)} y={cardY} title={`${block}: narrow, map ${names.out[row]}`} sources={b.dw} side={b.side} channels={names.inner} of={b.wide} line={b.narrow} row={row} after={b.change[row]} curve={null} onClose={back} foot={`Another 1×1 layer mixes the ${b.wide} filtered maps into ${b.out}. This step takes ${whole((b.cost.narrow.mults / mults[open]) * 100)}% of the block's multiplications${b.widen ? `, widening ${whole((b.cost.widen.mults / mults[open]) * 100)}%` : ''} and the filters ${whole((b.cost.depth.mults / mults[open]) * 100)}%. No curve follows. ${b.shortcut ? 'Next, the input of the block is added.' : `This block has no shortcut, because ${b.stride === 2 ? 'it makes the maps smaller' : `it changes the number of maps from ${b.in} to ${b.out}`}.`}`} />
      )}
      {view.at === 'sum' && b.shortcut && <SumCard x={beside(at.out!, 620, before.x)} y={cardY} title={`${block}: the shortcut, map ${names.out[row]}`} maps={[b.input[row], b.change[row], b.result[row]]} side={b.side} onClose={back} foot="What came into the block is added to what the block made, so the block only has to learn a change. A block has a shortcut only when its maps keep their size and their number. Ten of the 17 blocks do: the later blocks of a group." />}
      {view.at === 'last' && <OneCard x={LAST_X - 690 - (open === BLOCKS - 1 ? 80 : 18)} y={cardY} title={`Last 1×1 layer, map ${m.last[row]}`} sources={net.blocks[BLOCKS - 1].result} side={7} channels={m.outs[6]} of={160} line={net.last.line} row={row} after={net.last.raw[row]} curve="relu" onClose={back} foot={`The 160 maps of the last block become 1,280. This one layer takes ${million(m.ends[1].mults)} million multiplications, more than any block. Next, each map is averaged to one number.`} />}
      {view.at === 'class' && <ClassCard x={LAST_X - 500 - 18} y={cardY} name={m.names[photo.meta.classes[row]]} w={photo.meta.why[row]} prob={photo.meta.probs[row]} expSum={photo.meta.expSum} of={1280} maps={photo.get(`why${row}`).data} side={7} unit="Map" value="Average" onClose={back} foot={`Every class has its own weight for each of the 1,280 averages. These are the ten that add most to this class, so they differ from the ten on the board.${cut ? ' This is the sum of the untouched network. The bars on the right are for the changed one.' : ''}`} />}
      {view.at === 'pattern' && <PatternCard x={view.tab === 'cut' ? 560 : 440} y={view.tab === 'recipe' || view.tab === 'cut' ? 112 : 96} tab={view.tab} onTab={(tab) => setView({ at: 'pattern', tab })} model={model} photo={photo} index={open} cut={cut} onCut={setCut} onClose={back} />}
    </Stage>
  );
}
const INPUT_Y = midY(1.7) - 20;
const INPUT_GAP = midY(4.5) - midY(1.7);
const INPUT_MIDS = [0, 1, 2].map((c) => INPUT_Y + c * INPUT_GAP + 20);
