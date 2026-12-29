import { memo, useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Pixels, Stage, Wire, Wires, type TourStep } from '../../net';
import { num, usePack } from '../../ui';
import { Answers, Column, Fan, Heading, Input, Photos, Rows, Scale, strong, useFocusInto, useFollow, useSmall } from '../mobilenet-v3/shared/board';
import { ClassCard, DepthCard, Dial, OneCard, SumCard, whole } from '../mobilenet-v3/shared/cards';
import { Reading } from './Article';
import { DialCard, FirstCard, FusedCard, KindCard, changeText, type Tab } from './Cards';
import { BLOCKS, EVERY, FUSED, ROWS, SMALL, SPOTS, buildNet, countOf, resultOf, type Change, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG_X, BARS, BOTTOM, CELL, CONV_X, H, INPUT_X, KIND, LAST_X, OUT_X, S, SIZE_Y, THIN, TOP, W, layout, midY, rowY } from './layout';
import './v2.css';

/** All views from fused to sum are about the block that is open. */
type View = { at: 'home' } | { at: 'conv' | 'fused' | 'widen' | 'depth' | 'dial' | 'narrow' | 'sum' | 'last' | 'class'; row: number } | { at: 'kinds'; tab: Tab };

const TOUR: Array<TourStep & { view: View; open: number; change?: Change }> = [
  { view: { at: 'home' }, open: 4, title: 'This is all of EfficientNetV2', text: 'A photo goes in on the left and the answer comes out on the right. In between are 40 blocks. One is open, the others are thin. Blue is positive, red is negative.' },
  { view: { at: 'home' }, open: 17, title: 'Two kinds of block', text: 'The dashed line marks a switch. The 10 blocks before it are fused. The 30 blocks after it are split, as in V1, and have dials: the purple bars and rings.' },
  { view: { at: 'fused', row: 1 }, open: 3, title: 'Fused: one normal filter', text: 'Here a new value comes from 3 × 3 cells of all 48 maps at once. Making more maps and looking at neighbours happen in one step. That is a lot of multiplying.' },
  { view: { at: 'depth', row: 1 }, open: 17, title: 'Split: a cheap filter', text: 'In a split block, a 1×1 layer makes the maps first. Then each small filter reads only one map. This saves most of the multiplications.' },
  { view: { at: 'kinds', tab: 'kinds' }, open: 3, title: 'More work, less time', text: 'Block 4 is fused. It multiplies more than four times as much as a split block would. But look at the last line: a training step is shorter.' },
  { view: { at: 'kinds', tab: 'clock' }, open: 11, title: 'When does fusing pay off?', text: 'Each pair is one shape of block, built both ways and timed. On the left, fused wins every time. On the right, split usually wins, because there are many more maps.' },
  { view: { at: 'kinds', tab: 'mix' }, open: 11, title: 'So the network mixes them', text: 'The mix trains faster than either kind alone in our measurement, and it stays nearly as small as the all-split network. The bars under the blocks show the same for each block.' },
  { view: { at: 'kinds', tab: 'out' }, open: 20, change: { block: 20, mode: 'skip' }, left: true, title: 'Leave a block out', text: 'Without block 21 the answer usually survives. In training, blocks were left out at random, so the network learned to live with that. Compare the first bar and the last.' },
  { view: { at: 'class', row: 0 }, open: 39, left: true, title: 'From maps to an answer', text: 'The last 1,280 maps are averaged. Every class weighs these numbers in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('efficientnetv2/model');
  return model.pack ? <EfficientNetV2 model={model.pack} /> : <>{model.gate}</>;
}

function EfficientNetV2({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`efficientnetv2/${id}`);
  // The old photo stays on the board until the new one is here.
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const photo = last.current?.pack ?? null;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(4);
  const [change, setChange] = useState<Change>(null);
  return (
    <NetPage
      title="EfficientNetV2 Explainer"
      tagline="See why early blocks do more work and still train faster"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(t.open);
        setChange(t?.change ?? null);
      }}
      controls={
        <>
          <Photos folder="efficientnetv2" ids={photos.map((p) => p.id)} value={id} onChange={setId} />
          <div className="m3-status" role="status">
            {change ? (
              <>
                <strong>{changeText(change)}</strong>
                <button type="button" className="xp-btn" onClick={() => setChange(null)}>
                  Undo
                </button>
              </>
            ) : (
              <span className="xp-muted">Click a thin block to open it. Click a picture or a dial to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === last.current?.id)?.credit ?? ''} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, change, setChange }} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
const MIDS = ALL.map(midY);

/** One row of a thin block: a bar for a dial in a split block, and one of the maps it makes. */
const ThinRow = memo(function ThinRow({ block, row, x, map, side, limit, dial, dimMap, dimBar, onOpen }: { block: number; row: number; x: number; map: Float32Array; side: number; limit: number; dial: number | null; dimMap: boolean; dimBar: boolean; onOpen: (block: number, row: number) => void }) {
  const n = side === SMALL ? 16 : 12;
  const small = useSmall(map, side, n);
  return (
    <At x={x} y={rowY(row) + (S - 22) / 2}>
      <button type="button" data-nav="" tabIndex={-1} className="e2-thin" style={{ width: THIN.w, height: 22 }} title={`Open block ${block + 1}`} aria-label={`Open block ${block + 1}, row ${row + 1}${dial === null ? ', fused' : `, split. Dial ${num(dial)}`}`} onClick={() => onOpen(block, row)}>
        {dial !== null && (
          <span className="e2-thin-dial" data-faint={dimBar || undefined} style={{ left: 0, top: 4, width: THIN.bar, height: THIN.map }}>
            <i style={{ transform: `scaleY(${dial})` }} />
          </span>
        )}
        <span data-faint={dimMap || undefined} style={{ left: THIN.bar + 1, top: 4, width: THIN.map, height: THIN.map }}>
          <Pixels data={small} rows={n} cols={n} limit={limit} />
        </span>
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
  change: Change;
  setChange: (c: Change) => void;
}
type Col = 'input' | 'conv' | 'before' | 'wide' | 'depth' | 'dial' | 'turned' | 'change' | 'out' | 'last' | 'class' | 'bars' | 'kind';
function Board({ model, photo, net, view, setView, open, setOpen, change, setChange }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const places = useMemo(() => layout(m.blocks, open), [m, open]);
  const b = net.blocks[open];
  const here = places[open];
  const at = here.parts!;
  const before = open === 0 ? { x: CONV_X, w: S } : { x: places[open - 1].outX, w: places[open - 1].outW };
  /** The column that the 1×1 layer fills. In blocks 1 and 2 it is the fused 3×3, because they do not widen. */
  const make: 'change' | 'out' = b.shortcut ? 'change' : 'out';
  const made = b.fused ? 'wide' : 'turned';
  const plusX = b.shortcut ? (at.change! + S + at.out!) / 2 : 0;
  const names = { in: open === 0 ? m.outs[0] : m.outs[m.blocks[open - 1].group], inner: m.inner[open], out: m.outs[b.group] };
  const pics = b.fused ? { wide: b.widePics, change: b.changePics, out: b.pics, side: SMALL } : { wide: b.read, change: b.change, out: b.result, side: b.side };

  const focusInto = useFocusInto(open);
  const openBlock = useCallback(
    (k: number, row?: number) => {
      if (row !== undefined) focusInto(`[data-col="start"] > :nth-child(${row + 1}) button`);
      if (change && change.block < EVERY && change.block !== k) setChange(null);
      setOpen(k);
      setView({ at: 'home' });
    },
    [setOpen, setView, change, setChange], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const anchor = useFollow(open, home, here.x, W);

  const limits = useMemo(() => ({ conv: strong(net.first.pics), outs: m.outs.map((_, g) => strong(net.blocks.filter((q) => q.group === g).flatMap((q) => resultOf(q).maps))), last: strong(net.last.maps), average: Math.max(...net.last.averages.map(Math.abs)) }), [net, m]);
  const inside = useMemo(() => strong(b.fused ? b.widePics : [...b.read, ...b.dw]), [b]);

  const hover = (key: string) => (r: number) => (on: boolean) => setOver((o) => (on ? `${key}:${r}` : o === `${key}:${r}` ? null : o));
  const row = 'row' in view ? view.row : -1;
  /** Which parts stay bright while a card is open: what goes in, and what comes out. */
  const bright = (col: Col, r = 0): boolean => {
    if (home) return true;
    const mine = r === row;
    switch (view.at) {
      case 'conv':
        return col === 'input' || (col === 'conv' && mine);
      case 'fused':
        return col === 'before' || (mine && col === (b.widen ? 'wide' : 'change'));
      case 'widen':
        return col === 'before' || (col === 'wide' && mine);
      case 'depth':
        return mine && (col === 'depth' || col === 'wide');
      case 'dial':
        return col === 'depth' || (mine && (col === 'dial' || col === 'turned'));
      case 'narrow':
        return col === made || (mine && col === make);
      case 'sum':
        return mine && (col === 'before' || col === 'change' || col === 'out');
      case 'last':
        return (col === 'last' && mine) || (col === 'out' && open === BLOCKS - 1);
      case 'class':
        return col === 'class' || col === 'last';
      default:
        return col === 'kind' || (view.at === 'kinds' && view.tab === 'out' ? col === 'class' : col === 'bars');
    }
  };
  const some = (col: Col) => ALL.some((r) => bright(col, r));
  /** The row whose lines are lit: the opened one, or the one under the pointer. */
  const lit = (col: string, when: View['at']) => (view.at === when && row >= 0 ? row : home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const dimCol = (col: Col) => (r: number) => !bright(col, r);
  const active = (when: View['at']) => (r: number) => view.at === when && row === r;
  const go = (kind: 'conv' | 'fused' | 'widen' | 'depth' | 'dial' | 'narrow' | 'sum' | 'last' | 'class') => (r: number) => setView({ at: kind, row: r });
  const heading = (x: number, name: string, size: string, col: Col, w = 66) => <Heading x={x + S / 2} y={BOTTOM + 4} w={w} name={name} size={size} on={some(col)} home={home} />;
  /** Beside its part: on the right where it fits, else on the left of what feeds it. */
  const beside = (x: number, w: number, source: number) => {
    const limit = W - 8 - w;
    if (x + S + 4 <= limit) return Math.min(x + S + 18, limit);
    return source - w >= 8 ? Math.max(4, source - 18 - w) : Math.max(8, x - 18 - w);
  };
  const run = change ? photo.meta.off[change.mode][change.block] : null;
  const opened = (k: number) => change?.mode === 'open' && (change.block === k || change.block === EVERY);
  const cardY = TOP - 46;
  const block = `Block ${open + 1}`;
  const groups = m.outs.map((_, g) => {
    const ks = m.blocks.flatMap((q, i) => (q.group === g ? [i] : []));
    const [l, r] = [places[ks[0]], places[ks.at(-1)!]];
    return { g, ks, x: l.x, w: r.x + r.w - l.x };
  });
  const switchX = (places[FUSED - 1].x + places[FUSED - 1].w + places[FUSED].x) / 2;
  const kindOf = (q: (typeof m.blocks)[number]) => (q.fused ? 'fused' : 'split');
  const otherOf = (q: (typeof m.blocks)[number]) => (q.fused ? 'split' : 'fused');
  const charts: Array<[string, Array<[number, number]>, (v: number) => string]> = [
    ['Weights', m.blocks.map((q) => [countOf(q, kindOf(q)).weights, countOf(q, otherOf(q)).weights]), (v) => (v < 1e5 ? whole(v) : `${(v / 1e6).toFixed(2)} million`)],
    ['Multiplications', m.blocks.map((q) => [countOf(q, kindOf(q)).mults, countOf(q, otherOf(q)).mults]), (v) => `${whole(v / 1e6)} million`],
    ['Training time', m.blocks.map((q, i) => (q.fused ? m.steps[i] : [m.steps[i][1], m.steps[i][0]])), (v) => `${num(v, 1)} ms`],
  ];
  const first = b.fused && !b.widen;
  const small = b.fused ? { side: SMALL, real: b.side } : null;

  return (
    <Stage width={W} height={H} label="EfficientNetV2 small, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <Fan x1={INPUT_X + 40} x2={CONV_X} from={INPUT_MIDS} to={MIDS} row={lit('conv', 'conv')} off={!home} />
        <Fan x1={before.x + before.w} x2={first ? at.change! : at.wide!} from={MIDS} to={MIDS} row={lit(first ? 'change' : 'wide', b.fused ? 'fused' : 'widen')} off={!home} />
        {!b.fused && (
          <>
            <Rows x1={at.wide! + S} x2={at.depth!} ys={MIDS} row={lit('depth', 'depth')} off={!home} strong />
            <Fan x1={at.depth! + S} x2={at.dial!} from={MIDS} to={MIDS} row={lit('dial', 'dial')} off={!home} color="var(--share)" />
            <Rows x1={at.dial! + S} x2={at.turned!} ys={MIDS} row={lit('dial', 'dial')} off={!home} color="var(--share)" />
          </>
        )}
        {!first && <Fan x1={at[made]! + S} x2={at[make]!} from={MIDS} to={MIDS} row={lit(make, 'narrow')} off={!home} />}
        {b.shortcut && (
          <>
            <Rows x1={at.change! + S} x2={at.out!} ys={MIDS} row={lit('out', 'sum')} off={!home} />
            <path className="m3-skip" data-faint={(!home && view.at !== 'sum') || undefined} d={`M${before.x + before.w / 2} ${TOP + 11}V${TOP - 10}Q${before.x + before.w / 2} ${TOP - 18} ${before.x + before.w / 2 + 10} ${TOP - 18}H${plusX}V${midY(ROWS - 1)}`} />
          </>
        )}
        {places.map((p, i) => {
          if (i === open || i === 0 || !m.blocks[i].shortcut) return null;
          const [a, z] = [places[i - 1].outX + places[i - 1].outW / 2, p.outX + p.outW / 2];
          return <path key={i} className="m3-skip" data-faint={!home || undefined} d={`M${a + 1.5} ${TOP + (i - 1 === open ? 0 : 11)}C${a + 1.5} ${TOP - 6} ${z - 1.5} ${TOP - 6} ${z - 1.5} ${TOP + 11}`} />;
        })}
        <path className="e2-switch" data-faint={(!home && view.at !== 'kinds') || undefined} d={`M${switchX} ${KIND.y}V${H - 8}`} />
        {open !== BLOCKS - 1 && home && MIDS.map((y) => <Wire key={y} d={`M${places[BLOCKS - 1].outX + THIN.map} ${y}H${LAST_X}`} />)}
        {open === BLOCKS - 1 && <Fan x1={at.out! + S} x2={LAST_X} from={MIDS} to={MIDS} row={lit('last', 'last')} off={!home} />}
        <Rows x1={LAST_X + S} x2={AVG_X} ys={MIDS} row={null} off={!home} />
        <Fan x1={AVG_X + CELL} x2={OUT_X - 4} from={MIDS} to={MIDS} row={lit('class', 'class')} off={!home} />
      </Wires>
      <span ref={anchor} hidden />

      {/* The two kinds, with the maps of each group under them. */}
      {(
        [
          ['fused', places[0].x, switchX - 7, 'Fused, blocks 1 to 10', 'one normal 3×3 does it all'],
          ['split', switchX + 7, places[BLOCKS - 1].x + places[BLOCKS - 1].w, 'Split, blocks 11 to 40', 'widen, filter each map alone, set dials, narrow'],
        ] as const
      ).map(([kind, l, r, name, note]) => (
        <At key={kind} x={l} y={KIND.y} w={r - l} h={KIND.h} dim={!bright('kind') && b.fused !== (kind === 'fused')}>
          <button
            type="button"
            data-nav=""
            tabIndex={-1}
            className="e2-kind"
            data-split={kind === 'split' || undefined}
            onClick={() => {
              if (b.fused !== (kind === 'fused')) setOpen(kind === 'fused' ? 3 : 17);
              setView({ at: 'kinds', tab: 'kinds' });
            }}
          >
            <b>{name}</b>
            {note}
          </button>
        </At>
      ))}
      <At x={INPUT_X} y={KIND.y + 6} w={132} dim={!bright('kind')}>
        <button type="button" data-nav="" tabIndex={-1} className="e2-ask" onClick={() => setView({ at: 'kinds', tab: 'mix' })}>
          Why two kinds?
        </button>
      </At>
      <At x={INPUT_X} y={SIZE_Y} w={148} className="e2-side" dim={!home}>
        maps each block makes,
        <br />
        and cells per side
      </At>
      {groups.map(({ g, ks, x, w }) => (
        <At key={g} x={x} y={SIZE_Y} w={w} dim={!home && b.group !== g} className="e2-size">
          <button type="button" data-nav="" tabIndex={-1} data-open={b.group === g || undefined} aria-label={`Blocks ${ks[0] + 1} to ${ks.at(-1)! + 1}: ${m.blocks[ks[0]].out} maps, ${m.blocks[ks[0]].side} by ${m.blocks[ks[0]].side}. Open block ${ks[0] + 1}`} onClick={() => openBlock(ks[0])}>
            <b>{m.blocks[ks[0]].out}</b>
            {m.blocks[ks[0]].side}
          </button>
        </At>
      ))}

      <Label x={INPUT_X + 20} y={INPUT_Y - 42} w={92} name="photo" size="(384, 384, 3)" dim={!bright('input')} />
      <Input x={INPUT_X} y={INPUT_Y} gap={INPUT_GAP} pixels={photo.get('pixels').data} dim={!bright('input')} />
      <Heading x={CONV_X + S / 2} y={BOTTOM + 4} w={92} name="first layer" size="24 maps" on={some('conv')} home={home} />
      <Column x={CONV_X} ys={rowY} size={S} maps={net.first.pics} side={SMALL} limit={limits.conv} name={(r) => `First layer, map ${m.outs[0][r]}`} dim={(r) => !bright('conv', r) && !(open === 0 && bright('before', r))} active={active('conv')} onOver={hover('conv')} onOpen={go('conv')} />

      {net.blocks.map((q, i) => {
        if (i === open) return null;
        const { maps, side } = resultOf(q);
        return (
          <div key={i}>
            {ALL.map((r) => (
              <ThinRow key={r} block={i} row={r} x={places[i].x} map={maps[r]} side={side} limit={limits.outs[q.group]} dial={q.fused ? null : opened(i) ? 1 : q.dials!.each[r].dial} dimBar={!home} dimMap={!home && !(i === open - 1 && bright('before', r))} onOpen={openBlock} />
            ))}
            <At x={places[i].x - 1} y={BOTTOM + 4} w={THIN.w + 2} className="e2-count" dim={!home && !bright('bars')}>
              {i + 1}
            </At>
          </div>
        );
      })}

      {/* The open block. */}
      <At x={here.x - 10} y={SIZE_Y + 42} w={here.w + 20} className="e2-title" dim={!home && ['conv', 'class'].includes(view.at)}>
        <b>{block}</b>, {kindOf(b)}: {b.widen ? `${b.in} → ${whole(b.wide)} → ${b.out}` : `${b.in} → ${b.out}`} maps
      </At>
      {!first && <Column col="start" x={at.wide!} ys={rowY} size={S} maps={pics.wide} side={b.fused ? SMALL : b.from} limit={inside} name={(r) => `${block}, ${b.fused ? 'fused 3×3' : 'widened'} map ${names.inner[r]}`} dim={dimCol('wide')} active={active(b.fused ? 'fused' : 'widen')} onOver={hover('wide')} onOpen={go(b.fused ? 'fused' : 'widen')} />}
      {!b.fused && (
        <>
          <Column x={at.depth!} ys={rowY} size={S} maps={b.dw} side={b.side} limit={inside} name={(r) => `${block}, filtered map ${names.inner[r]}`} dim={dimCol('depth')} active={active('depth')} onOver={hover('depth')} onOpen={go('depth')} />
          {b.dials!.each.map((d, r) => {
            const value = opened(open) ? 1 : d.dial;
            return (
              <At key={r} x={at.dial!} y={rowY(r)} dim={!bright('dial', r)}>
                <button type="button" data-nav="" tabIndex={-1} className="m3-dial-button" data-active={(view.at === 'dial' && row === r) || undefined} title={`Dial of map ${names.inner[r]}`} aria-label={`Dial of map ${names.inner[r]}: ${num(value)}`} onClick={() => go('dial')(r)} onPointerEnter={() => hover('dial')(r)(true)} onPointerLeave={() => hover('dial')(r)(false)} onFocus={() => hover('dial')(r)(true)} onBlur={() => hover('dial')(r)(false)}>
                  <Dial value={value} />
                </button>
              </At>
            );
          })}
          <Column x={at.turned!} ys={rowY} size={S} maps={b.turned} side={b.side} limit={inside} name={(r) => `${block}, map ${names.inner[r]} times its dial`} dim={dimCol('turned')} active={active('dial')} onOver={hover('dial')} onOpen={go('dial')} />
        </>
      )}
      {b.shortcut && <Column col={first ? 'start' : undefined} x={at.change!} ys={rowY} size={S} maps={pics.change} side={pics.side} limit={limits.outs[b.group]} name={(r) => `${block}, ${first ? 'fused 3×3' : 'narrowed'} map ${names.out[r]}`} dim={dimCol('change')} active={active(first ? 'fused' : 'narrow')} onOver={hover('change')} onOpen={go(first ? 'fused' : 'narrow')} />}
      <Column x={at.out!} ys={rowY} size={S} maps={pics.out} side={pics.side} limit={limits.outs[b.group]} name={(r) => `${block}, result ${names.out[r]}`} dim={dimCol('out')} active={active(b.shortcut ? 'sum' : 'narrow')} onOver={hover('out')} onOpen={go(b.shortcut ? 'sum' : 'narrow')} />
      {b.shortcut && (
        <At x={plusX - 10} y={TOP - 28} dim={!home && view.at !== 'sum'}>
          <span className="m3-plus">+</span>
        </At>
      )}
      {!first && heading(at.wide!, b.fused ? 'fused 3×3' : 'widen', `${whole(b.wide)} maps`, 'wide', b.fused ? 100 : 66)}
      {!b.fused && heading(at.depth!, 'filter', 'one by one', 'depth')}
      {!b.fused && heading(at.dial!, 'dials', '0 to 1', 'dial')}
      {!b.fused && heading(at.turned!, 'turned', 'map × dial', 'turned')}
      {b.shortcut && heading(at.change!, first ? 'fused 3×3' : 'narrow', `${b.out} maps`, 'change', first ? 100 : 66)}
      {heading(at.out!, b.shortcut ? 'add input' : 'narrow', `${b.out} maps`, 'out')}

      {/* What each block costs, and what it would cost as the other kind. */}
      {charts.map(([name, pairs, text], c) => {
        const top = Math.max(...pairs.flat());
        return (
          <div key={name}>
            <At x={INPUT_X} y={BARS.y[c] + 10} w={132} dim={!bright('bars')}>
              <button type="button" data-nav="" tabIndex={-1} className="e2-ask" onClick={() => setView({ at: 'kinds', tab: c === 2 ? 'clock' : 'mix' })}>
                {name}
              </button>
            </At>
            <At x={0} y={BARS.y[c]} w={W} h={BARS.h + 14} className="e2-bars">
              <svg className="e2-chart" width={W} height={BARS.h + 14} viewBox={`0 0 ${W} ${BARS.h + 14}`} role="img" aria-label={`${name} of each block, and as the other kind: ${pairs.map(([a, z], i) => `${i + 1}: ${text(a)}, ${text(z)}`).join('; ')}`}>
                {pairs.map(([real, other], i) => {
                  const mid = places[i].x + places[i].w / 2;
                  const bar = (v: number) => ({ y: 13 + BARS.h * (1 - v / top), height: BARS.h * (v / top) });
                  return (
                    <g key={i} data-faint={!bright('bars') || undefined}>
                      <rect {...bar(real)} x={mid - 5} width={10} />
                      <rect {...bar(other)} data-other="" x={mid - 7} width={14} />
                      {i === open && (
                        <>
                          <text x={mid - 16} y={36} textAnchor="end">
                            {text(real)}
                          </text>
                          <text x={mid + 16} y={36}>
                            <tspan>as {otherOf(m.blocks[i])}: {text(other)}</tspan>
                          </text>
                        </>
                      )}
                    </g>
                  );
                })}
              </svg>
            </At>
          </div>
        );
      })}
      <At x={LAST_X} y={BARS.y[0] + 4} w={230} className="e2-side" dim={!bright('bars')}>
        <svg width={230} height={42} aria-hidden="true" className="e2-chart">
          <rect x={2} y={2} width={10} height={14} />
          <text x={20} y={14}>
            <tspan>as the block is built</tspan>
          </text>
          <rect data-other="" x={1} y={24} width={12} height={14} />
          <text x={20} y={36}>
            <tspan>if it were the other kind</tspan>
          </text>
        </svg>
      </At>

      {heading(LAST_X, 'widen', '1,280 maps', 'last', 74)}
      <Column x={LAST_X} ys={rowY} size={S} maps={net.last.maps} side={12} limit={limits.last} name={(r) => `Last maps, map ${m.last[r]}`} dim={dimCol('last')} active={active('last')} onOver={hover('last')} onOpen={(r) => (setOpen(BLOCKS - 1), setView({ at: 'last', row: r }))} />
      <Heading x={AVG_X + CELL / 2} y={BOTTOM + 4} w={56} name="average" size="(1280)" on={some('last')} home={home} />
      {ALL.map((r) => (
        <Neuron key={r} x={AVG_X} y={midY(r) - 9} size={CELL} height={18} data={net.last.averages.slice(r, r + 1)} rows={1} cols={1} limit={limits.average} label={`Average of map ${m.last[r]}: ${num(net.last.averages[r], 3)}`} dim={!bright('last', r)} />
      ))}
      <Label x={OUT_X + 54} y={TOP - 46} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!bright('class')} />
      <Answers x={OUT_X} w={W - OUT_X - 6} bar={108} ys={(r) => rowY(r) + 2} photo={photo.meta} names={m.names} run={run} foot={BOTTOM + 8} dim={!bright('class')} now={view.at === 'class' ? row : null} onOver={hover('class')} onOpen={go('class')} />

      {home && (
        <>
          {!first && <Scale x={at.wide!} y={BOTTOM + 38} w={S * 2 + 20} limit={inside} />}
          <Scale x={at[make]!} y={BOTTOM + 38} w={S + 56} limit={limits.outs[b.group]} />
        </>
      )}

      {view.at === 'conv' && <FirstCard x={beside(CONV_X, 690, 0)} y={cardY} first={net.first} pixels={photo.get('pixels').data} row={row} channel={m.outs[0][row]} onClose={back} />}
      {view.at === 'fused' && b.fused && <FusedCard x={beside(first ? at.change! : at.wide!, 740, before.x)} y={cardY} b={b} row={row} channel={names.inner[row]} channels={names.in} onClose={back} />}
      {view.at === 'widen' && !b.fused && b.widenLine && (
        <OneCard x={beside(at.wide!, 690, before.x)} y={cardY} title={`${block}: widen, map ${names.inner[row]}`} sources={b.input} side={b.from} channels={names.in} of={b.in} line={b.widenLine} row={row} after={b.raw![row]} curve="silu" onClose={back} foot={`A 1×1 layer looks at one spot and mixes all ${b.in} maps. The block makes ${whole(b.wide)} maps this way. In the fused blocks, a 3×3 layer does this and the filtering together.`} />
      )}
      {view.at === 'depth' && !b.fused && (
        <DepthCard x={beside(at.depth!, 690, at.wide!)} y={cardY} b={b} row={row} channel={names.inner[row]} onClose={back} foot={`Each of the ${whole(b.wide)} maps has its own 3×3 filter and never looks at the others. All these filters together have ${whole(b.cost.depth.weights)} weights. V1 also uses 5×5 filters. V2 uses 3×3 everywhere.${b.stride === 2 ? ' This one moves 2 cells at a time, so the map gets half as wide.' : ''}`} />
      )}
      {view.at === 'dial' && !b.fused && <DialCard x={beside(at.turned!, 715, at.depth!)} y={cardY} b={b} row={row} channel={names.inner[row]} onClose={back} />}
      {view.at === 'narrow' && (b.fused ? b.narrow : true) && (
        <OneCard
          x={beside(at[make]!, 690, at[made]!)}
          y={cardY}
          title={`${block}: narrow, map ${names.out[row]}`}
          sources={b.fused ? b.made : b.turned}
          side={b.fused ? SPOTS : b.side}
          channels={names.inner}
          of={b.wide}
          line={b.narrow!}
          row={row}
          after={b.change[row]}
          curve={null}
          overview={b.fused ? { maps: b.widePics, out: b.changePics[row], side: SMALL, real: b.side } : undefined}
          onClose={back}
          foot={`A 1×1 layer mixes all maps at one spot and makes only ${b.out}. Both kinds of block end this way. No curve follows. ${b.shortcut ? 'Next, the input of the block is added.' : `This block has no shortcut, because ${b.stride === 2 ? 'it makes the maps smaller' : 'it changes the number of maps'}.`}`}
        />
      )}
      {view.at === 'sum' && b.shortcut && (
        <SumCard x={beside(at.out!, 620, before.x)} y={cardY} title={`${block}: the shortcut, map ${names.out[row]}`} maps={b.fused ? [b.came![row], b.change[row], b.sent[row]] : [b.input[row], b.change[row], b.result[row]]} side={small ? SPOTS : b.side} overview={small ? { maps: [resultBefore(net, open)[row], pics.change[row], pics.out[row]], ...small } : undefined} onClose={back} foot="What came into the block is added to what the block made, so the block only has to learn a change. A block has a shortcut only when its maps keep their size and their number. 35 of the 40 blocks do." />
      )}
      {view.at === 'last' && <OneCard x={LAST_X - 690 - (open === BLOCKS - 1 ? 84 : 18)} y={cardY} title={`Last 1×1 layer, map ${m.last[row]}`} sources={net.split.at(-1)!.result} side={12} channels={m.outs[5]} of={256} line={net.last.line} row={row} after={net.last.raw[row]} curve="silu" onClose={back} foot="The 256 maps of the last block become 1,280. Next, each map is averaged to one number." />}
      {view.at === 'class' && <ClassCard x={LAST_X - 500 - 18} y={cardY} name={m.names[photo.meta.classes[row]]} w={photo.meta.why[row]} prob={photo.meta.probs[row]} expSum={photo.meta.expSum} of={1280} maps={photo.get(`why${row}`).data} side={12} unit="Map" value="Average" onClose={back} foot={`Every class has its own weight for each of the 1,280 averages. These are the eight that add most to this class, so they differ from the eight on the board.${change ? ' This is the sum of the untouched network. The bars on the right are for the changed one.' : ''}`} />}
      {view.at === 'kinds' && <KindCard x={view.tab === 'out' ? 560 : 440} y={view.tab === 'out' ? 106 : 66} tab={view.tab} onTab={(tab) => setView({ at: 'kinds', tab })} model={model} photo={photo} index={open} change={change} onChange={setChange} onClose={back} />}
    </Stage>
  );
}
const resultBefore = (net: Net, open: number) => (open === 0 ? net.first.pics : resultOf(net.blocks[open - 1]).maps);
const INPUT_Y = midY(1) - 20;
const INPUT_GAP = midY(3.5) - midY(1);
const INPUT_MIDS = [0, 1, 2].map((c) => INPUT_Y + c * INPUT_GAP + 20);
