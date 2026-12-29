import { memo, useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Pixels, Stage, Wire, Wires, type TourStep } from '../../net';
import { num, usePack } from '../../ui';
import { Reading } from './Article';
import { CurveCard, DIAL_CARD, DialCard, TailCard, swapText, type CurveTab, type DialTab } from './Cards';
import { ROWS, buildNet, type ModelMeta, type Net, type PhotoMeta, type Swap } from './data';
import { AVG_X, BOTTOM, CELL, CONV_X, H, INPUT_X, LAST_X, OUT_X, S, TABLE, TAIL_X, THIN, TOP, W, layout, midY, rowY } from './layout';
import { Answers, Column, Fan, Heading, Input, Photos, Rows, Scale, strong, useFocusInto, useFollow, useSmall } from './shared/board';
import { ClassCard, ConvCard, DepthCard, Dial, OneCard, SumCard, whole } from './shared/cards';
import { CURVES, CURVE_NAMES, mean, type CurveName } from './shared/maths';
import './v3.css';

/** Widen, depth, dial, narrow and sum are about the block that is open. */
type View =
  | { at: 'home' }
  | { at: 'conv' | 'widen' | 'depth' | 'narrow' | 'sum' | 'last' | 'tail' | 'class'; row: number }
  | { at: 'dial'; row: number; tab: DialTab }
  | { at: 'curves'; tab: CurveTab };

const TOUR: Array<TourStep & { view: View; open: number; swap?: Swap }> = [
  { view: { at: 'home' }, open: 5, title: 'This is all of MobileNet V3', text: 'A photo goes in on the left and the answer comes out on the right. In between are 11 blocks. One block is open, the others are thin. Blue is positive, red is negative.' },
  { view: { at: 'home' }, open: 10, title: 'Every block has its own mix', text: 'Look at the table under the blocks. Each block has its own filter size, its own curve, and dials or no dials. A search and careful tuning by people chose this mix, with the speed on a phone in mind.' },
  { view: { at: 'widen', row: 1 }, open: 5, title: 'The block of V2 is still here', text: 'Block 6 makes 240 maps from 40, as MobileNet V2 does. Each new map mixes all 40 at one spot. Then each map gets its own small filter, and at the end the block makes 40 maps again.' },
  { view: { at: 'curves', tab: 'shape' }, open: 5, title: 'New: curves made of lines', text: 'The solid curves are the hard versions, the dashed ones are the smooth originals. They nearly agree, but the hard ones need no slow maths. Move over a curve to compare.' },
  { view: { at: 'curves', tab: 'where' }, open: 5, title: 'Hardswish only where it is cheap', text: 'Each number in each map goes through the curve. Early maps are large, so the first blocks keep the simpler ReLU. The later blocks have small maps and use Hardswish.' },
  { view: { at: 'dial', row: 2, tab: 'how' }, open: 5, title: 'New: dials for whole maps', text: 'Each map is averaged. Two small layers read all averages and set a dial from 0 to 1 for every map. Then the map is multiplied by its dial. Nine of the 11 blocks have dials.' },
  { view: { at: 'dial', row: 2, tab: 'cost' }, open: 5, title: 'Why the dials were cheap to add', text: 'They run once per photo, not at every spot. In block 6 they need under 1% of the multiplications. But they do hold more than half of its weights.' },
  { view: { at: 'curves', tab: 'swap' }, open: 9, swap: { block: 11, mode: 'smooth' }, title: 'Small errors add up', left: true, text: 'Here every hard curve is replaced by its smooth twin. One block at a time, the answer often survives. All at once, it does not: the network was trained with the hard curves.' },
  { view: { at: 'tail', row: 0 }, open: 10, left: true, title: 'New: a lean end', text: 'The last maps are averaged first. The widest layer comes after that and runs only once. In front of the average it would take about half as many multiplications as the whole network.' },
  { view: { at: 'class', row: 0 }, open: 10, left: true, title: 'From numbers to an answer', text: 'Every class weighs the 1,024 numbers in its own way. Softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('mobilenet-v3/model');
  return model.pack ? <MobileNetV3 model={model.pack} /> : <>{model.gate}</>;
}

function MobileNetV3({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`mobilenet-v3/${id}`);
  // The old photo stays on the board until the new one is here.
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const photo = last.current?.pack ?? null;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(5);
  const [swap, setSwap] = useState<Swap>(null);
  return (
    <NetPage
      title="MobileNet V3 Explainer"
      tagline="See how each block got its own mix of cheap parts"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(t.open);
        setSwap(t?.swap ?? null);
      }}
      controls={
        <>
          <Photos folder="mobilenet-v3" ids={photos.map((p) => p.id)} value={id} onChange={setId} />
          <div className="m3-status" role="status">
            {swap ? (
              <>
                <strong>{swapText(swap)}</strong>
                <button type="button" className="xp-btn" onClick={() => setSwap(null)}>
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
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, swap, setSwap }} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
const MIDS = ALL.map(midY);

/** One row of a thin block: a bar for a dial, if the block has dials, and one of the maps it makes. */
const ThinRow = memo(function ThinRow({ block, row, x, map, side, limit, dial, dimMap, dimBar, onOpen }: { block: number; row: number; x: number; map: Float32Array; side: number; limit: number; dial: number | null; dimMap: boolean; dimBar: boolean; onOpen: (block: number, row: number) => void }) {
  const small = useSmall(map, side);
  const n = Math.min(side, 28);
  return (
    <At x={x} y={rowY(row) + (S - THIN.map) / 2}>
      <button type="button" data-nav="" tabIndex={-1} className="m3-thin" style={{ width: THIN.w, height: THIN.map }} title={`Open block ${block + 1}`} aria-label={`Open block ${block + 1}, row ${row + 1}${dial === null ? '' : `. Dial ${num(dial)}`}`} onClick={() => onOpen(block, row)}>
        {dial !== null && (
          <span className="m3-thin-dial" data-faint={dimBar || undefined}>
            <i style={{ transform: `scaleY(${dial})` }} />
          </span>
        )}
        <span className="m3-thin-map" data-faint={dimMap || undefined}>
          <Pixels data={small} rows={n} cols={n} limit={limit} />
        </span>
      </button>
    </At>
  );
});

/** A curve as a small sign. */
function CurveSign({ kind }: { kind: CurveName }) {
  const f = CURVES[kind];
  const d = Array.from({ length: 31 }, (_, i) => -4 + i * 0.25).map((v, i) => `${i ? 'L' : 'M'}${(2 + ((v + 4) / 7.5) * 26).toFixed(1)} ${(14 - f(v) * 3.6).toFixed(1)}`).join('');
  return (
    <svg width={30} height={18} viewBox="0 0 30 18" className={kind === 'relu' ? 'm3-sign m3-sign--relu' : 'm3-sign'} role="img" aria-label={CURVE_NAMES[kind]}>
      <path d={d} />
    </svg>
  );
}

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  swap: Swap;
  setSwap: (s: Swap) => void;
}
type Col = 'input' | 'conv' | 'before' | 'widen' | 'depth' | 'dial' | 'turned' | 'change' | 'out' | 'last' | 'average' | 'tail' | 'class' | 'table';
function Board({ model, photo, net, view, setView, open, setOpen, swap, setSwap }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const places = useMemo(() => layout(m.blocks, open), [m, open]);
  const b = net.blocks[open];
  const here = places[open];
  const at = here.parts!;
  const before = open === 0 ? { x: CONV_X, w: S } : { x: places[open - 1].outX, w: places[open - 1].outW };
  const make: 'change' | 'out' = b.shortcut ? 'change' : 'out';
  const made = b.squeeze ? 'turned' : 'depth';
  const plusX = b.shortcut ? (at.change! + S + at.out!) / 2 : 0;
  const names = { in: open === 0 ? m.inner[0] : m.outs[m.blocks[open - 1].group], inner: m.inner[open], out: m.outs[b.group] };

  const focusInto = useFocusInto(open);
  const openBlock = useCallback(
    (k: number, row?: number) => {
      if (row !== undefined) focusInto(`[data-col="${m.blocks[k].widen ? 'widen' : 'depth'}"] > :nth-child(${row + 1}) button`);
      if (swap && swap.block < 11 && swap.block !== k) setSwap(null);
      setOpen(k);
      setView({ at: 'home' });
    },
    [setOpen, setView, swap, setSwap, m], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const anchor = useFollow(open, home, here.x, W);

  const limits = useMemo(
    () => ({ conv: strong(net.first.maps), outs: m.outs.map((_, g) => strong(net.blocks.filter((q) => q.group === g).flatMap((q) => q.result))), last: strong(net.last.maps), average: Math.max(...net.last.averages.map(Math.abs)), tail: Math.max(...net.tail.map(Math.abs)) }),
    [net, m],
  );
  const inside = useMemo(() => strong([...b.read, ...b.dw]), [b]);

  const hover = (key: string) => (r: number) => (on: boolean) => setOver((o) => (on ? `${key}:${r}` : o === `${key}:${r}` ? null : o));
  const row = 'row' in view ? view.row : -1;
  const dialTab = view.at === 'dial' ? view.tab : null;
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
        return mine && (col === 'depth' || col === (b.widen ? 'widen' : 'before'));
      case 'dial':
        return dialTab === 'open' ? col === 'dial' || col === 'class' || col === 'table' : dialTab === 'cost' ? col === 'dial' || col === 'table' : col === 'depth' || (mine && (col === 'dial' || col === 'turned'));
      case 'narrow':
        return col === made || (mine && col === make);
      case 'sum':
        return mine && (col === 'before' || col === 'change' || col === 'out');
      case 'last':
        return (col === 'last' && mine) || (col === 'out' && open === 10);
      case 'tail':
        return col === 'average' || (col === 'tail' && mine);
      case 'class':
        return col === 'class' || col === 'tail';
      default:
        return col === 'table' || (view.at === 'curves' && view.tab === 'swap' && col === 'class');
    }
  };
  const some = (col: Col) => ALL.some((r) => bright(col, r));
  /** The row whose lines are lit: the opened one, or the one under the pointer. */
  const lit = (col: string, when: View['at']) => (view.at === when && row >= 0 ? row : home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  const dimCol = (col: Col) => (r: number) => !bright(col, r);
  const active = (when: View['at']) => (r: number) => view.at === when && row === r;
  const go = (kind: 'conv' | 'widen' | 'depth' | 'narrow' | 'sum' | 'last' | 'tail' | 'class') => (r: number) => setView({ at: kind, row: r });
  const heading = (x: number, name: string, size: string, col: Col, w = 78) => <Heading x={x} y={BOTTOM + 4} w={w} name={name} size={size} on={some(col)} home={home} />;

  const run = swap ? photo.meta.off[swap.mode][swap.block] : null;
  /** Beside its part: on the right where it fits, else on the left of what feeds it. */
  const beside = (x: number, w: number, source: number, clearAnswers = false) => {
    const limit = (clearAnswers ? OUT_X - 10 : W - 8) - w;
    if (x + S + 4 <= limit) return Math.min(x + S + 18, limit);
    return source - w >= 8 ? Math.max(4, source - 18 - w) : Math.max(8, x - 18 - w);
  };
  const cardY = TOP - 34;
  const groups = m.outs.map((_, g) => {
    const ks = m.blocks.flatMap((q, i) => (q.group === g ? [i] : []));
    const [l, r] = [places[ks[0]], places[ks.at(-1)!]];
    return { g, ks, x: (l.x + r.x + r.w) / 2, w: Math.max(66, r.x + r.w - l.x) };
  });
  const block = `Block ${open + 1}`;

  return (
    <Stage width={W} height={H} label="MobileNet V3 small, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <Fan x1={INPUT_X + 40} x2={CONV_X} from={INPUT_MIDS} to={MIDS} row={lit('conv', 'conv')} off={!home} />
        {b.widen && <Fan x1={before.x + before.w} x2={at.widen!} from={MIDS} to={MIDS} row={lit('widen', 'widen')} off={!home} />}
        <Rows x1={b.widen ? at.widen! + S : before.x + before.w} x2={at.depth!} ys={MIDS} row={lit('depth', 'depth')} off={!home} strong />
        {b.squeeze > 0 && (
          <>
            <Fan x1={at.depth! + S} x2={at.dial!} from={MIDS} to={MIDS} row={dialTab && dialTab !== 'how' ? null : lit('dial', 'dial')} off={!home} color="var(--share)" />
            <Rows x1={at.dial! + S} x2={at.turned!} ys={MIDS} row={dialTab && dialTab !== 'how' ? null : lit('dial', 'dial')} off={!home} color="var(--share)" />
          </>
        )}
        <Fan x1={at[made]! + S} x2={at[make]!} from={MIDS} to={MIDS} row={lit(make, 'narrow')} off={!home} />
        {b.shortcut && (
          <>
            <Rows x1={at.change! + S} x2={at.out!} ys={MIDS} row={lit('out', 'sum')} off={!home} />
            <path className="m3-skip" data-faint={(!home && view.at !== 'sum') || undefined} d={`M${before.x + before.w / 2} ${TOP + 1}V${TOP - 12}Q${before.x + before.w / 2} ${TOP - 22} ${before.x + before.w / 2 + 10} ${TOP - 22}H${plusX}V${midY(9)}`} />
          </>
        )}
        {places.map((p, i) => {
          if (i === open || !m.blocks[i].shortcut) return null;
          const [a, z] = [places[i - 1].outX + places[i - 1].outW / 2, p.outX + p.outW / 2];
          return <path key={i} className="m3-skip" data-faint={!home || undefined} d={`M${a + 3} ${TOP + 1}C${a + 3} ${TOP - 18} ${z - 3} ${TOP - 18} ${z - 3} ${TOP + 1}`} />;
        })}
        {open !== 10 && home && MIDS.map((y) => <Wire key={y} d={`M${places[10].outX + THIN.map} ${y}H${LAST_X}`} />)}
        {open === 10 && <Fan x1={at.out! + S} x2={LAST_X} from={MIDS} to={MIDS} row={lit('last', 'last')} off={!home} />}
        <Rows x1={LAST_X + S} x2={AVG_X} ys={MIDS} row={null} off={!home} />
        <Fan x1={AVG_X + CELL} x2={TAIL_X} from={MIDS} to={MIDS} row={lit('tail', 'tail')} off={!home} />
        <Fan x1={TAIL_X + CELL} x2={OUT_X - 4} from={MIDS} to={MIDS} row={lit('class', 'class')} off={!home} />
      </Wires>
      <span ref={anchor} hidden />

      <Label x={INPUT_X + 20} y={INPUT_Y - 42} w={92} name="photo" size="(224, 224, 3)" dim={!bright('input')} />
      <Input x={INPUT_X} y={INPUT_Y} gap={INPUT_GAP} pixels={photo.get('pixels').data} dim={!bright('input')} />
      <Heading x={CONV_X + S / 2} y={BOTTOM + 4} w={92} name="first layer" size="16 maps" on={some('conv')} home={home} />
      <Column x={CONV_X} ys={rowY} size={S} maps={net.first.maps} side={112} limit={limits.conv} name={(r) => `First layer, map ${m.inner[0][r]}`} dim={(r) => !bright('conv', r) && !(open === 0 && bright('before', r))} active={active('conv')} onOver={hover('conv')} onOpen={go('conv')} />

      {groups.map(({ g, ks, x, w }) => (
        <At key={g} x={x - w / 2} y={6} w={w} dim={!home && b.group !== g} className="nx-label m3-group">
          <button type="button" data-nav="" tabIndex={-1} data-open={ks.includes(open) || undefined} aria-label={`Blocks ${ks[0] + 1} to ${ks.at(-1)! + 1}, ${m.blocks[ks[0]].out} maps. Open block ${ks[0] + 1}`} onClick={() => openBlock(ks[0])}>
            <b>{m.blocks[ks[0]].out} maps</b>
            <small>
              {m.blocks[ks[0]].side} × {m.blocks[ks[0]].side}
            </small>
          </button>
        </At>
      ))}
      {net.blocks.map((q, i) =>
        i === open ? null : (
          <div key={i}>
            {ALL.map((r) => (
              <ThinRow key={r} block={i} row={r} x={places[i].x} map={q.result[r]} side={q.side} limit={limits.outs[q.group]} dial={swap?.mode === 'open' && (swap.block === i || swap.block === 11) && q.dials ? 1 : (q.dials?.each[r].dial ?? null)} dimBar={!home && !(view.at === 'dial' && view.tab === 'open')} dimMap={!home && !(i === open - 1 && bright('before', r))} onOpen={openBlock} />
            ))}
            <At x={places[i].x} y={BOTTOM + 5} w={THIN.w} className="m3-count" dim={!home && !bright('table')}>
              {i + 1}
            </At>
          </div>
        ),
      )}

      {/* The open block. */}
      <At x={here.x - 24} y={50} w={here.w + 48} className="m3-title" dim={!home && ['conv', 'curves', 'class', 'tail'].includes(view.at)}>
        <b>{block}</b>: {b.in} → {whole(b.wide)} → {b.out} maps
      </At>
      {b.widen && <Column col="widen" x={at.widen!} ys={rowY} size={S} maps={b.read} side={b.from} limit={inside} name={(r) => `${block}, widened map ${names.inner[r]}`} dim={dimCol('widen')} active={active('widen')} onOver={hover('widen')} onOpen={go('widen')} />}
      <Column col="depth" x={at.depth!} ys={rowY} size={S} maps={b.dw} side={b.side} limit={inside} name={(r) => `${block}, filtered map ${names.inner[r]}`} dim={dimCol('depth')} active={active('depth')} onOver={hover('depth')} onOpen={go('depth')} />
      {b.dials && (
        <>
          {b.dials.each.map((d, r) => {
            const value = swap?.mode === 'open' && (swap.block === open || swap.block === 11) ? 1 : d.dial;
            return (
              <At key={r} x={at.dial!} y={rowY(r)} dim={!bright('dial', r)}>
                <button type="button" data-nav="" tabIndex={-1} className="m3-dial-button" data-active={(dialTab === 'how' && row === r) || undefined} title={`Dial of map ${names.inner[r]}`} aria-label={`Dial of map ${names.inner[r]}: ${num(value)}`} onClick={() => setView({ at: 'dial', row: r, tab: dialTab ?? 'how' })} onPointerEnter={() => hover('dial')(r)(true)} onPointerLeave={() => hover('dial')(r)(false)} onFocus={() => hover('dial')(r)(true)} onBlur={() => hover('dial')(r)(false)}>
                  <Dial value={value} />
                </button>
              </At>
            );
          })}
          <Column x={at.turned!} ys={rowY} size={S} maps={b.turned} side={b.side} limit={inside} name={(r) => `${block}, map ${names.inner[r]} times its dial`} dim={dimCol('turned')} active={(r) => dialTab === 'how' && row === r} onOver={hover('dial')} onOpen={(r) => setView({ at: 'dial', row: r, tab: 'how' })} />
        </>
      )}
      {b.shortcut && <Column x={at.change!} ys={rowY} size={S} maps={b.change} side={b.side} limit={limits.outs[b.group]} name={(r) => `${block}, narrowed map ${names.out[r]}`} dim={dimCol('change')} active={active('narrow')} onOver={hover('change')} onOpen={go('narrow')} />}
      <Column x={at.out!} ys={rowY} size={S} maps={b.result} side={b.side} limit={limits.outs[b.group]} name={(r) => `${block}, result ${names.out[r]}`} dim={dimCol('out')} active={active(b.shortcut ? 'sum' : 'narrow')} onOver={hover('out')} onOpen={go(b.shortcut ? 'sum' : 'narrow')} />
      {b.shortcut && (
        <At x={plusX - 10} y={TOP - 32} dim={!home && view.at !== 'sum'}>
          <span className="m3-plus">+</span>
        </At>
      )}
      {b.widen && heading(at.widen! + S / 2, 'widen', `${b.wide} maps`, 'widen')}
      {heading(at.depth! + S / 2, 'filter', 'one per map', 'depth')}
      {b.dials && heading(at.dial! + S / 2, 'dials', '0 to 1', 'dial')}
      {b.dials && heading(at.turned! + S / 2, 'turned', 'map × dial', 'turned')}
      {b.shortcut && heading(at.change! + S / 2, 'narrow', `${b.out} maps`, 'change')}
      {heading(at.out! + S / 2, b.shortcut ? 'add input' : 'narrow', `${b.out} maps`, 'out')}

      {/* What each block is made of. */}
      <At x={here.x - 4} y={TABLE.y - 5} w={here.w + 8} h={TABLE.row * 4 + 8} className="m3-column" dim={!bright('table')} />
      {(
        [
          ['Filter', null, (q: Net['blocks'][number]) => <span data-big={q.kernel === 5 || undefined}>{q.kernel}×{q.kernel}</span>, (q: Net['blocks'][number]) => `${q.kernel}×${q.kernel}, one per map`],
          ['Curve', { at: 'curves', tab: 'shape' } as View, (q: Net['blocks'][number]) => <CurveSign kind={q.curve} />, (q: Net['blocks'][number]) => (<><CurveSign kind={q.curve} /> {CURVE_NAMES[q.curve]}</>)],
          ['Dials', { at: 'dial', row: 0, tab: 'cost' } as View, (q: Net['blocks'][number]) => (q.squeeze ? <span className="m3-has" role="img" aria-label="has dials" /> : '–'), (q: Net['blocks'][number]) => (q.dials ? `yes, on average ${num(mean(q.dials.all))} for this photo` : 'none')],
          ['Shortcut', null, (q: Net['blocks'][number]) => (q.shortcut ? <b>+</b> : '–'), (q: Net['blocks'][number]) => (q.shortcut ? 'yes, the input is added' : q.stride === 2 ? 'none, the maps get smaller' : 'none, the number of maps changes')],
        ] as const
      ).map(([name, card, cell, full], k) => (
        <div key={name}>
          <At x={INPUT_X} y={TABLE.y + k * TABLE.row} w={134} h={TABLE.row - 3} className="m3-part" dim={!bright('table')}>
            {card ? (
              <button
                type="button"
                data-nav=""
                tabIndex={-1}
                onClick={() => {
                  // Without dials in the open block, show the nearest one that has them.
                  if (name === 'Dials' && !b.squeeze) setOpen(3);
                  setView(card);
                }}
              >
                {name}: what and why
              </button>
            ) : (
              name
            )}
          </At>
          {net.blocks.map((q, i) => (
            <At key={i} x={places[i].x} y={TABLE.y + k * TABLE.row} w={places[i].w} h={TABLE.row - 3} className="m3-part m3-part--cell" dim={!bright('table')}>
              {i === open ? full(q) : cell(q)}
            </At>
          ))}
        </div>
      ))}

      {heading(LAST_X + S / 2, 'widen', '576 maps', 'last', 66)}
      <Column x={LAST_X} ys={rowY} size={S} maps={net.last.maps} side={7} limit={limits.last} name={(r) => `Last maps, map ${m.last[r]}`} dim={dimCol('last')} active={active('last')} onOver={hover('last')} onOpen={(r) => (setOpen(10), setView({ at: 'last', row: r }))} />
      <Heading x={AVG_X + CELL / 2} y={BOTTOM + 4} w={56} name="average" size="(576)" on={some('average')} home={home} />
      <Heading x={TAIL_X + CELL / 2 + 2} y={BOTTOM + 4} w={56} name="mix" size="(1024)" on={some('tail')} home={home} />
      {ALL.map((r) => (
        <div key={r}>
          <Neuron x={AVG_X} y={midY(r) - 9} size={CELL} height={18} data={net.last.averages.slice(r, r + 1)} rows={1} cols={1} limit={limits.average} label={`Average of map ${m.last[r]}: ${num(net.last.averages[r], 3)}`} dim={!bright('average', r)} />
          <Neuron x={TAIL_X} y={midY(r) - 9} size={CELL} height={18} data={net.tail.slice(r, r + 1)} rows={1} cols={1} limit={limits.tail} label={`Number ${m.tail[r]} of 1,024: ${num(net.tail[r], 3)}`} dim={!bright('tail', r)} active={active('tail')(r)} onOver={hover('tail')(r)} onOpen={() => go('tail')(r)} />
        </div>
      ))}
      <Label x={OUT_X + 54} y={TOP - 46} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!bright('class')} />
      <Answers x={OUT_X} w={W - OUT_X - 6} bar={108} ys={(r) => rowY(r) + 1} photo={photo.meta} names={m.names} run={run} foot={BOTTOM + 12} dim={!bright('class')} now={view.at === 'class' ? row : null} onOver={hover('class')} onOpen={go('class')} />

      {home && (
        <>
          <Scale x={at.widen ?? at.depth!} y={BOTTOM + 38} w={S * 2 + 24} limit={inside} />
          <Scale x={at[make]!} y={BOTTOM + 38} w={S + 60} limit={limits.outs[b.group]} />
        </>
      )}

      {view.at === 'conv' && <ConvCard x={beside(CONV_X, 690, 0)} y={cardY} first={net.first} side={224} row={row} channel={m.inner[0][row]} onClose={back} foot="In each cell the top number is the pixel and the bottom number is the weight. The filter moves 2 pixels at a time. This network has only 16 of these filters. MobileNet V2 has 32. The better curve helps to do more with fewer maps." />}
      {view.at === 'widen' && b.widenLine && (
        <OneCard x={beside(at.widen!, 690, before.x)} y={cardY} title={`${block}: widen, map ${names.inner[row]}`} sources={b.input} side={b.from} channels={names.in} of={b.in} line={b.widenLine} row={row} after={b.raw![row]} curve={b.curve} onClose={back} foot={`A 1×1 layer looks at one spot and mixes all ${b.in} maps. The block makes ${b.wide} maps this way. In V3 this number was chosen for each block, so it grows by ${num(b.wide / b.in, 1)} times here and by other amounts elsewhere. MobileNet V2 uses 6 almost everywhere.`} />
      )}
      {view.at === 'depth' && <DepthCard x={beside(at.depth!, 690, at.widen ?? before.x)} y={cardY} b={b} row={row} channel={names.inner[row]} onClose={back} />}
      {view.at === 'dial' && b.dials && <DialCard x={beside(view.tab === 'how' ? at.turned! : at.dial!, DIAL_CARD, view.tab === 'how' ? at.depth! : at.dial!, view.tab === 'open')} y={cardY} b={b} row={row} channel={names.inner[row]} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} model={model} photo={photo} index={open} swap={swap} onSwap={setSwap} onClose={back} />}
      {view.at === 'narrow' && (
        <OneCard x={beside(at[make]!, 690, at[made]!)} y={cardY} title={`${block}: narrow, map ${names.out[row]}`} sources={b.turned} side={b.side} channels={names.inner} of={b.wide} line={b.narrow} row={row} after={b.change[row]} curve={null} onClose={back} foot={`A second 1×1 layer mixes the ${b.wide} maps back into ${b.out}. As in MobileNet V2, no curve follows, so nothing is cut off. ${b.shortcut ? 'Next, the input of the block is added.' : `This block has no shortcut, because ${b.stride === 2 ? 'it makes the maps smaller' : `it changes the number of maps from ${b.in} to ${b.out}`}.`}`} />
      )}
      {view.at === 'sum' && b.shortcut && <SumCard x={beside(at.out!, 620, before.x)} y={cardY} title={`${block}: the shortcut, map ${names.out[row]}`} maps={[b.input[row], b.change[row], b.result[row]]} side={b.side} onClose={back} foot="What came into the block is added to what the block made, so the block only has to learn a change. A block has a shortcut only when its maps keep their size and their number. Six of the 11 blocks do." />}
      {view.at === 'last' && <OneCard x={LAST_X - 690 - (open === 10 ? 90 : 18)} y={cardY} title={`Last 1×1 layer, map ${m.last[row]}`} sources={net.blocks[10].result} side={7} channels={m.outs[4]} of={96} line={net.last.line} row={row} after={net.last.raw[row]} curve="hardswish" onClose={back} foot="The 96 maps of the last block become 576. Next, each of these is averaged to one number." />}
      {view.at === 'tail' && <TailCard x={AVG_X - 690 - 18} y={cardY} model={model} photo={photo} net={net} row={row} onClose={back} />}
      {view.at === 'class' && <ClassCard x={TAIL_X - 500 - 18} y={cardY} name={m.names[photo.meta.classes[row]]} w={photo.meta.why[row]} prob={photo.meta.probs[row]} expSum={photo.meta.expSum} of={1024} unit="Number" value="Value" onClose={back} foot={`Every class has its own weight for each of the 1,024 numbers. These are the ten that add most to this class, so they differ from the ten on the board.${swap ? ' This is the sum of the untouched network. The bars on the right are for the changed one.' : ''}`} />}
      {view.at === 'curves' && <CurveCard x={420} y={view.tab === 'swap' ? 84 : 96} tab={view.tab} onTab={(tab) => setView({ at: 'curves', tab })} model={model} photo={photo} index={open} swap={swap} onSwap={setSwap} onClose={back} />}
    </Stage>
  );
}
const INPUT_Y = midY(1.7) - 20;
const INPUT_GAP = midY(4.5) - midY(1.7);
const INPUT_MIDS = [0, 1, 2].map((c) => INPUT_Y + c * INPUT_GAP + 20);
