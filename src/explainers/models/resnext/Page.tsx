import { useCallback, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, type TourStep } from '../../net';
import { Key, maxAbs, num, usePack } from '../../ui';
import { CostCard, GROUPS_CARD, GroupStrip, GroupsCard, Reads, cutText, type Tab } from './Cards';
import { EACH, EVERY, LANES, MEMBERS, ROWS, buildNet, groupsOff, memberAt, runOf, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG, BOTTOM, CONV_X, H, INPUT_X, OUT_X, POOL_X, S, THIN, TOP, W, layout, midY, outY, rowY } from './layout';
import { Answers, AverageCard, ClassCard, ColorScale, CostBars, FILTER_CARD, Fan, FilterCard, Intro, OneCard, PhotoPicker, PoolCard, StemCard, SumCard, Thin, useFollow, useKeepFocus, usePhoto } from './parts';
import { count, strong } from './shared';
import './resnext.css';

/** Everything except the ends is about the block that is open. */
type View =
  | { at: 'home' }
  | { at: 'conv' | 'pool' | 'reduce' | 'group' | 'mix' | 'sum' | 'average'; row: number }
  | { at: 'groups'; tab: Tab }
  | { at: 'cost' }
  | { at: 'class'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; cut?: Cut; photo?: string }> = [
  { view: { at: 'home' }, open: 1, title: 'This is all of ResNeXt-50', text: 'A photo goes in on the left and the answer comes out on the right. In between are 16 blocks. One block is open and shows its inside, the others are thin. Blue is positive, red is negative.' },
  { view: { at: 'conv', row: 0 }, open: 1, title: 'It starts like ResNet', text: 'A 7×7 filter slides over the red, green and blue parts of the photo. At each stop it multiplies, adds up, and gives one new value. Pooling then makes the maps smaller.' },
  { view: { at: 'reduce', row: 0 }, open: 1, title: 'A block first mixes all maps', text: 'Block 2 gets 256 maps. A 1×1 layer looks at one spot and makes 128 new maps from them. Every new map may read every old one.' },
  { view: { at: 'home' }, open: 1, title: 'The big idea: lanes', text: 'Now the 128 maps are split into 32 groups of 4. Each grey lane is one group. Lines stay inside their lane: a group never reads the maps of another. Four of the 32 lanes are drawn.' },
  { view: { at: 'group', row: 2 }, open: 1, title: 'One grouped filter', text: 'This 3×3 filter reads only the 4 maps of its own group, so it has 36 weights. A normal filter would read all 128 maps and need 1,152. These are the real numbers behind one value.' },
  { view: { at: 'mix', row: 0 }, open: 1, title: 'Then the groups are mixed', text: 'Groups that never meet could not work together. So a second 1×1 layer reads the maps of all 32 groups at once and mixes them into 256.' },
  { view: { at: 'sum', row: 0 }, open: 1, title: 'Add the input', text: 'The shortcut works as in ResNet: the input of the block is added to what the lanes made. The block only has to learn a change.' },
  { view: { at: 'cost' }, open: 1, title: 'More maps for the same price', text: 'The 3×3 layer of ResNet-50 is its most expensive part here. Groups make it cheap. ResNeXt spends the savings on twice as many maps, and the totals are nearly equal.' },
  { view: { at: 'home' }, open: 13, title: 'Always 32 groups', text: 'Later blocks have more maps, but still 32 groups. In block 14 each group has 32 maps. The two drawn maps of a lane are only a small part of it.' },
  { view: { at: 'groups', tab: 'one' }, cut: { kind: 'one', block: 0, group: 3 }, photo: 'coffee', open: 0, left: true, title: 'Switch a group off', text: 'Here group 4 of block 1 is off, and the espresso is gone. Try the other groups: nearly all can be missed. PyTorch really ran each case.' },
  { view: { at: 'groups', tab: 'many' }, cut: { kind: 'many', block: 13, order: 'weak', n: 16 }, photo: 'coffee', open: 13, left: true, title: 'Switch many off', text: 'Now 16 of the 32 groups of block 14 are off. Move the slider, change the order, or do it in all 16 blocks at once. That is much harder on the network.' },
  { view: { at: 'class', index: 0 }, open: 15, left: true, title: 'From maps to an answer', text: 'The last 2,048 maps are averaged. Each class weighs the averages in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('resnext/model');
  return model.pack ? <ResNeXt model={model.pack} /> : <>{model.gate}</>;
}

function ResNeXt({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { photo, shown, gate } = usePhoto<PhotoMeta>('resnext', id);
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(1);
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="ResNeXt Explainer"
      tagline="See how a network splits its work into lanes that never meet"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(t.open);
        if (t?.photo) setId(t.photo);
        setCut(t?.cut ?? null);
      }}
      controls={
        <>
          <PhotoPicker folder="resnext" photos={photos} value={id} onChange={setId} />
          <div className="rx-status" role="status">
            {cut && !(cut.kind === 'many' && !cut.n) ? (
              <>
                <span>
                  Switched off: <strong>{cutText(cut)}</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                  Switch back on
                </button>
              </>
            ) : (
              <span className="xp-muted">Click a thin block to open it. Click a picture to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === shown)!.credit} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, cut, setCut }} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
const MIDS = ALL.map(midY);
const laneOf = (r: number) => Math.floor(r / EACH);
const inputY = (c: number) => (TOP + BOTTOM) / 2 - 122 + c * 88;
type Col = 'input' | 'conv' | 'pool' | 'before' | 'a' | 'b' | 'change' | 'out' | 'average' | 'class';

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
function Board({ model, photo, net, view, setView, open, setOpen, cut, setCut }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const { places, parts: at } = useMemo(() => layout(m.blocks, open), [m, open]);
  const b = net.blocks[open];
  const here = places[open];
  const before = open === 0 ? { x: POOL_X, w: S } : { x: places[open - 1].outX, w: THIN };
  const plusX = (at.change + S + at.out) / 2;
  const outs = m.outs[b.stage];
  const inputs = open === 0 ? m.filters : m.outs[m.blocks[open - 1].stage];
  const drawnOuts = b.lanes.flatMap((l) => l.outs);
  const drawnMembers = b.lanes.flatMap((l) => l.members);
  const follow = useFollow(open, here.x, W, home);
  const focusRow = useKeepFocus(open);
  const openBlock = useCallback(
    (k: number, row?: number) => {
      if (row !== undefined) focusRow.current = row;
      // Groups that are off in one block are switched from that block's card.
      if (cut && cut.block !== EVERY && cut.block !== k) setCut(null);
      setOpen(k);
      setView({ at: 'home' });
    },
    [cut, setCut, setOpen, setView, focusRow],
  );

  const limits = useMemo(() => ({ first: strong(net.first), outs: [0, 1, 2, 3].map((s) => strong(net.blocks.filter((q) => q.stage === s).flatMap((q) => q.result))), average: maxAbs(net.averages) }), [net]);
  const inside = useMemo(() => ({ a: strong(ALL.map((r) => b.members[memberAt(r)])), b: strong(b.grouped) }), [b]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);

  const row = 'row' in view ? view.row : -1;
  const off = groupsOff(photo, cut, open);
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  /** Which parts stay bright while a card is open: what goes in, and what comes out. */
  const bright = (col: Col, r = 0): boolean => {
    const mine = r === row;
    switch (view.at) {
      case 'home':
        return true;
      case 'conv':
        return col === 'input' || (col === 'conv' && mine);
      case 'pool':
        return mine && (col === 'conv' || col === 'pool');
      case 'reduce':
        return col === 'before' || (col === 'a' && mine);
      case 'group':
        return laneOf(r) === laneOf(row) && (col === 'a' || (col === 'b' && mine));
      case 'mix':
        return col === 'b' || (col === 'change' && mine);
      case 'sum':
        return mine && (col === 'before' || col === 'change' || col === 'out');
      case 'average':
        return mine && (col === 'average' || (col === 'out' && open === 15));
      case 'class':
        return col === 'class' || col === 'average';
      case 'groups':
        return col === 'a' || col === 'b' || col === 'class';
      case 'cost':
        return col === 'a' || col === 'b' || col === 'change' || col === 'before';
    }
  };
  const any = (col: Col) => ALL.some((r) => bright(col, r));
  const lit = (col: string, viewAt: View['at']) => (view.at === viewAt && 'row' in view ? view.row : overRow(col));
  const straight = (col: string, viewAt: View['at'], r: number) => (lit(col, viewAt) === r ? 'on' : home ? 'idle' : 'off');
  const inLane = (l: number) => home || view.at === 'groups' || view.at === 'cost' || (view.at === 'group' && laneOf(row) === l);
  const { classes } = photo.meta;
  const run = runOf(photo, cut);
  const cardY = TOP - 40;
  /** Beside its part: on the right where it fits, else on the left of what feeds it. */
  const beside = (x: number, w: number, source: number) => {
    const limit = W - 8 - w;
    if (x + S + 4 <= limit) return Math.min(x + S + 20, limit);
    return source - w >= 8 ? Math.max(4, source - 18 - w) : Math.max(8, x - 18 - w);
  };
  /** Keeps the answers in view, and the lanes where there is room. */
  const besideAnswers = (w: number) => (at.b + S + 24 + w <= OUT_X - 10 ? at.b + S + 24 : at.a - 24 - w >= 8 ? at.a - 24 - w : 8);
  const stages = [0, 1, 2, 3].map((s) => {
    const ks = m.blocks.flatMap((q, i) => (q.stage === s ? [i] : []));
    const [l, r] = [places[ks[0]], places[ks.at(-1)!]];
    return { s, ks, x: (l.x + r.x + r.w) / 2, w: Math.max(r.x + r.w - l.x, 84), open: ks.includes(open) };
  });
  const column = (key: Col, x: number, maps: Float32Array[], side: number, limit: number, name: (r: number) => string, active: 'reduce' | 'group' | 'mix' | 'sum') =>
    maps.map((map, r) => (
      <div key={`${key}${r}`} data-row={key === 'a' ? r : undefined}>
        <Neuron x={x} y={rowY(r)} size={S} data={map} rows={side} cols={side} limit={limit} label={name(r)} dim={!bright(key, r)} active={view.at === active && row === r} onOver={hover(`${key}:${r}`)} onOpen={() => setView({ at: active, row: r })} />
      </div>
    ));
  const laneTop = (l: number) => rowY(l * EACH) - 5;

  return (
    <Stage width={W} height={H} label="ResNeXt-50, from photo to answer" onBack={back}>
      {ALL.slice(0, LANES).map((l) => (
        <div key={l}>
          <At x={at.a - 9} y={laneTop(l)} w={at.b + S + 18 - at.a} h={rowY(l * EACH + 1) + S + 10 - rowY(l * EACH)} dim={!inLane(l)}>
            <div className="rx-lane" data-off={off.includes(b.lanes[l].group) || undefined} style={{ height: '100%' }} />
          </At>
          <At x={at.a - 9} y={laneTop(l) - 16} w={at.b + S + 18 - at.a} className="rx-lane-name" dim={!inLane(l)}>
            <b>group {b.lanes[l].group + 1}</b> {off.includes(b.lanes[l].group) ? 'is off' : `${b.each} maps`}
          </At>
        </div>
      ))}
      <Wires width={W} height={H}>
        <Fan x1={INPUT_X + 46} x2={CONV_X} from={[0, 1, 2].map((c) => inputY(c) + 23)} to={MIDS} row={lit('conv', 'conv')} off={!home} />
        <Fan x1={before.x + before.w} x2={at.a} from={MIDS} to={MIDS} row={lit('a', 'reduce')} off={!home} />
        <Fan x1={at.b + S} x2={at.change} from={MIDS} to={MIDS} row={lit('change', 'mix')} off={!home} />
        {ALL.map((r) => (
          <g key={r}>
            <Wire d={`M${CONV_X + S} ${MIDS[r]}H${POOL_X}`} state={straight('pool', 'pool', r)} />
            <Wire d={`M${at.change + S} ${MIDS[r]}H${at.out}`} state={straight('out', 'sum', r)} />
            <Wire d={`M${places[15].outX + places[15].outW} ${MIDS[r]}H${AVG.x}`} state={straight('average', 'average', r)} />
          </g>
        ))}
        {/* The short lines that never leave their lane. */}
        {ALL.slice(0, LANES).map((l) => (
          <Fan key={l} x1={at.a + S} x2={at.b} from={MIDS.slice(l * 2, l * 2 + 2)} to={MIDS.slice(l * 2, l * 2 + 2)} row={lit('b', 'group') === null ? null : lit('b', 'group')! - l * 2} off={!inLane(l)} />
        ))}
        <path className="rx-skip" data-faint={(!home && view.at !== 'sum') || undefined} d={`M${before.x + before.w / 2} ${TOP - 3}V${TOP - 18}Q${before.x + before.w / 2} ${TOP - 28} ${before.x + before.w / 2 + 10} ${TOP - 28}H${plusX}V${MIDS[7]}`} />
        {places.map((p, i) => {
          if (i === open) return null;
          const q = i ? places[i - 1] : { outX: POOL_X, outW: S };
          const [a, z] = [q.outX + q.outW / 2, p.outX + p.outW / 2];
          return <path key={i} className="rx-skip" data-faint={!home || undefined} d={`M${a + 3} ${TOP + 4}C${a + 3} ${TOP - 15} ${z - 3} ${TOP - 15} ${z - 3} ${TOP + 4}`} />;
        })}
        <Fan x1={AVG.x + AVG.w} x2={OUT_X} from={MIDS} to={classes.map((_, j) => outY(j) + 14)} row={view.at === 'class' ? view.index : overRow('class')} off={!home} />
      </Wires>
      {follow}

      <Label x={INPUT_X + 23} y={inputY(0) - 42} w={92} name="photo" size="(224, 224, 3)" dim={!bright('input')} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={46} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!bright('input')} />
          <Label x={INPUT_X + 23} y={inputY(c) + 48} w={60} name={name} dim={!bright('input')} />
        </div>
      ))}
      <Label x={CONV_X + S / 2} y={BOTTOM + 6} w={84} name="7×7 conv" size="64 maps" strong={view.at === 'conv'} dim={!any('conv')} />
      <Label x={POOL_X + S / 2} y={BOTTOM + 6} w={66} name="pool" size="64 maps" strong={view.at === 'pool'} dim={!any('pool') && !(open === 0 && any('before'))} />
      {net.first.map((map, r) => (
        <Neuron key={r} x={CONV_X} y={rowY(r)} size={S} data={map} rows={112} cols={112} limit={limits.first} label={`First layer, filter ${m.filters[r]}`} dim={!bright('conv', r)} active={view.at === 'conv' && row === r} onOver={hover(`conv:${r}`)} onOpen={() => setView({ at: 'conv', row: r })} />
      ))}
      {net.pool.map((map, r) => (
        <Neuron key={r} x={POOL_X} y={rowY(r)} size={S} data={map} rows={56} cols={56} limit={limits.first} label={`Max pooling, map ${m.filters[r]}`} dim={!bright('pool', r) && !(open === 0 && bright('before', r))} active={view.at === 'pool' && row === r} onOver={hover(`pool:${r}`)} onOpen={() => setView({ at: 'pool', row: r })} />
      ))}

      {stages.map(({ s, ks, x, w, open: wide }) => (
        <At key={s} x={x - w / 2} y={6} w={w} dim={!home && !wide} className="nx-label rx-stage">
          <button type="button" data-nav="" tabIndex={-1} data-open={wide || undefined} aria-label={`Stage ${s + 1}, ${ks.length} blocks. Open its first block`} onClick={() => openBlock(ks[0])}>
            <b>Stage {s + 1}</b>
            <small>{count(m.blocks[ks[0]].out)} maps</small>
          </button>
        </At>
      ))}
      {net.blocks.map((q, i) => {
        if (i === open) return null;
        const p = places[i];
        return (
          <div key={i}>
            {ALL.map((r) => (
              <Thin key={r} x={p.x} y={rowY(r) + (S - THIN) / 2} size={THIN} map={q.result[r]} side={q.side} limit={limits.outs[q.stage]} label={`Block ${i + 1}, map ${m.outs[q.stage][r]}. Open block ${i + 1}`} dim={!home && !(i === open - 1 && bright('before', r)) && !(i === 15 && view.at === 'average' && r === row)} onOpen={() => openBlock(i, r)} />
            ))}
            <At x={p.x} y={BOTTOM + 6} w={p.w} className="rx-count" dim={!home}>
              {i + 1}
            </At>
          </div>
        );
      })}

      <At x={here.x} y={50} w={here.w} className="rx-title" dim={!home && ['conv', 'pool', 'class', 'average'].includes(view.at)}>
        <b>Block {open + 1}</b>: {count(b.in)} → {count(b.mid)} in 32 groups → {count(b.out)} maps, each {b.side} × {b.side}
      </At>
      {column('a', at.a, ALL.map((r) => b.members[memberAt(r)]), b.from, inside.a, (r) => `Block ${open + 1}, map ${drawnMembers[memberAt(r)]} of group ${b.lanes[laneOf(r)].group + 1}`, 'reduce')}
      {column('b', at.b, b.grouped, b.side, inside.b, (r) => `Block ${open + 1}, grouped filter ${drawnOuts[r]} of group ${b.lanes[laneOf(r)].group + 1}`, 'group')}
      {column('change', at.change, b.change, b.side, limits.outs[b.stage], (r) => `Block ${open + 1}, mixed map ${outs[r]}`, 'mix')}
      {column('out', at.out, b.result, b.side, limits.outs[b.stage], (r) => `Block ${open + 1}, result ${outs[r]}`, 'sum')}
      <At x={plusX - 10} y={TOP - 38} dim={!home && view.at !== 'sum'}>
        <span className="rx-plus">+</span>
      </At>
      {(
        [
          ['a', '1×1', `${count(b.mid)} maps`],
          ['b', '3×3 in groups', `${count(b.mid)} maps`],
          ['change', '1×1 mix', `${count(b.out)} maps`],
          ['out', 'add input', `${count(b.out)} maps`],
        ] as const
      ).map(([col, name, size]) => (
        <Label key={col} x={at[col] + S / 2} y={BOTTOM + 6} w={100} name={name} size={size} strong={!home && any(col)} dim={!any(col)} />
      ))}

      <At x={at.a - 9} y={BOTTOM + 46} w={at.b + S + 18 - at.a} dim={!home && view.at !== 'groups'}>
        <button type="button" data-nav="" tabIndex={-1} className="rx-strip-button" data-on={view.at === 'groups' || undefined} aria-label={`All 32 groups of block ${open + 1}. Switch groups off`} onClick={() => setView({ at: 'groups', tab: cut?.kind ?? 'one' })}>
          <span>
            <b>Switch groups off</b>
          </span>
          <GroupStrip photo={photo} block={open} drawn={b.lanes.map((l) => l.group)} cut={cut} />
        </button>
      </At>
      <At x={at.a - INPUT_X > 500 ? INPUT_X : at.b + S + 40} y={BOTTOM + 46} w={500} dim={!home && view.at !== 'cost'}>
        <button type="button" data-nav="" tabIndex={-1} className="rx-cost-button" data-on={view.at === 'cost' || undefined} aria-label={`What block ${open + 1} costs, next to ResNet-50`} onClick={() => setView({ at: 'cost' })}>
          <span>
            <b>Weights of block {open + 1}</b>, light 1×1, dark 3×3
          </span>
          <CostBars width={250} height={15} rows={[{ name: 'ResNeXt-50', cost: b }, { name: 'ResNet-50', cost: b.plain }]} />
        </button>
      </At>

      <Label x={AVG.x + AVG.w / 2} y={BOTTOM + 6} w={60} name="average" size="(2048)" strong={view.at === 'average'} dim={!any('average')} />
      {ALL.map((r) => (
        <Neuron key={r} x={AVG.x} y={MIDS[r] - 9} size={AVG.w} height={18} data={Float32Array.of(net.averages[r])} rows={1} cols={1} limit={limits.average} label={`Average of map ${m.outs[3][r]}: ${num(net.averages[r], 3)}`} dim={!bright('average', r)} active={view.at === 'average' && row === r} onOver={hover(`average:${r}`)} onOpen={() => setView({ at: 'average', row: r })} />
      ))}
      <Label x={OUT_X + 54} y={TOP - 44} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!bright('class')} />
      <Answers names={m.names} classes={classes} probs={run ? run.probs : photo.meta.probs} run={run} x={OUT_X + 5} y={outY} w={W - OUT_X - 9} last={BOTTOM + 12} dim={!bright('class')} active={view.at === 'class' ? view.index : null} onOpen={(index) => setView({ at: 'class', index })} onOver={(j) => setOver(j === null ? null : `class:${j}`)} />

      {home && <ColorScale x={at.a - 9} y={BOTTOM + 104} w={at.b + S + 18 - at.a} limit={limits.outs[b.stage]} />}

      {view.at === 'conv' && <StemCard x={beside(CONV_X, 720, 0)} y={cardY} stem={net.stem} filter={m.filters[row]} onClose={back} />}
      {view.at === 'pool' && <PoolCard x={beside(POOL_X, 580, 0)} y={cardY} map={net.first[row]} out={net.pool[row]} filter={m.filters[row]} onClose={back} />}
      {view.at === 'reduce' && (
        <OneCard x={beside(at.a, 690, before.x)} y={cardY} title={`Block ${open + 1}: 1×1 layer, map ${drawnMembers[memberAt(row)]}`} sources={b.input} side={b.from} channels={inputs} total={b.in} line={b.reduce} row={memberAt(row)} after={b.raw[memberAt(row)]} curved onClose={back} foot={`A 1×1 convolution looks at one spot and reads all ${count(b.in)} maps. The block makes ${count(b.mid)} new maps this way. The first ${b.each} of them are group 1, the next ${b.each} are group 2, and so on.`} />
      )}
      {view.at === 'group' && (
        <FilterCard x={beside(at.b, FILTER_CARD, at.a)} y={cardY} title={`Block ${open + 1}: grouped filter, group ${b.lanes[laneOf(row)].group + 1}`} sources={b.members.slice(laneOf(row) * MEMBERS, (laneOf(row) + 1) * MEMBERS)} channels={b.lanes[laneOf(row)].members} from={b.from} side={b.side} stride={b.stride} line={b.group} row={row} raw={b.rawGrouped[row]} rest={b.each > MEMBERS ? `the other ${b.each - MEMBERS} of the group` : null} onClose={back} foot={`In each cell the top number is a value of the map and the bottom number is the weight.${b.stride === 2 ? ' This filter moves 2 cells at a time, so the map gets half as wide.' : ''}`}>
          <Reads b={b} group={b.lanes[laneOf(row)].group} />
        </FilterCard>
      )}
      {view.at === 'mix' && (
        <OneCard x={beside(at.change, 690, at.b)} y={cardY} title={`Block ${open + 1}: mixing 1×1, map ${outs[row]}`} sources={b.grouped} side={b.side} channels={drawnOuts} total={b.mid} line={b.widen} row={row} after={b.change[row]} curved={false} onClose={back} foot={`This layer reads the maps of all 32 groups. It is the only place in the block where what the groups found comes together. The eight drawn maps, from four groups, are a small part of the sum. ReLU comes after the shortcut is added.`} />
      )}
      {view.at === 'sum' && (
        <SumCard x={beside(at.out, 620, before.x)} y={cardY} title={`Block ${open + 1}: the shortcut, map ${outs[row]}`} parts={[b.skip[row], b.change[row], b.result[row]]} side={b.side} resized={b.projection ? `This block changes ${b.in !== b.out ? 'the number' : ''}${b.stride === 2 ? ' and the size' : ''} of the maps, so a 1×1 layer in the shortcut makes the input fit before the sum.` : null} onClose={back} />
      )}
      {view.at === 'groups' && (
        <GroupsCard
          x={besideAnswers(GROUPS_CARD)}
          y={cardY}
          {...{ model, photo, cut }}
          block={open}
          tab={view.tab}
          onTab={(tab) => {
            setView({ at: 'groups', tab });
            setCut(tab === 'many' ? { kind: 'many', block: open, order: 'weak', n: 8 } : null);
          }}
          onCut={setCut}
          onClose={back}
        />
      )}
      {view.at === 'cost' && <CostCard x={beside(at.out, 700, at.a)} y={cardY} b={m.blocks[open]} index={open} sizes={m.sizes} onClose={back} />}
      {view.at === 'average' && <AverageCard x={AVG.x - 430 - (open === 15 ? 130 : 70)} y={cardY} map={net.blocks[15].result[row]} channel={m.outs[3][row]} total={2048} onClose={back} />}
      {view.at === 'class' && <ClassCard x={AVG.x - 500 - 18} y={cardY} model={model} photo={photo} index={view.index} total={2048} changed={!!run} onClose={back} />}
    </Stage>
  );
}

/* ---------------------------------------------------------------- article */

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { sizes, stay, blocks, photos } = model.meta;
  const [plain, next] = sizes;
  const kept = stay.reduce((a, b) => a + b, 0);
  const runs = blocks.length * 32 * photos.length;
  const millions = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  return (
    <>
      <h2>What is ResNeXt?</h2>
      <Intro photo={photo} credit={credit}>
        <p>
          ResNeXt is a network that names what is in a picture. Saining Xie and colleagues presented it in the paper “Aggregated Residual
          Transformations for Deep Neural Networks”, published in 2017. It keeps the plan of <a href="#/resnet">ResNet</a>, with its blocks and shortcuts,
          and changes one thing: the 3×3 layer in the middle of each block works in groups.
        </p>
        <p>
          You can make a network stronger with more layers or with more maps per layer. The authors added a third choice, the number of groups. They call
          it cardinality.
        </p>
      </Intro>
      <h2>Why groups?</h2>
      <p>
        In a normal 3×3 layer every filter reads every map. With twice as many maps, there are twice as many filters and each one is twice as
        large, so the layer has four times the weights. A grouped layer breaks this. With 32 groups, a filter reads only one part in 32 of the maps.
      </p>
      <p>
        So ResNeXt-50 can have twice as many maps in the middle of its blocks and still have {millions(next.params)} weights. ResNet-50 has {millions(plain.params)}.
        The name “32×4d” means 32 groups with 4 maps each in the first stage. Later stages have 8, 16 and 32 maps per group.
      </p>
      <h2>The same idea in other networks</h2>
      <p>
        AlexNet, as first published in 2012, used two groups to split its work over two graphics cards. <a href="#/googlenet">GoogLeNet</a> also has
        branches side by side, but each kind of branch was designed by hand. In ResNeXt all branches have the same shape. If every map is a group of its own, you get
        the depthwise filters of <a href="#/mobilenet-v2">MobileNet V2</a>. <a href="#/shufflenet-v2">ShuffleNet</a> mixes groups by swapping maps instead of using a
        1×1 layer. <a href="#/regnet">RegNet</a> uses grouped blocks too.
      </p>
      <h2>Can it miss a group?</h2>
      <p>
        We switched off each of the 32 groups in each of the 16 blocks, one at a time, for all five photos. In {count(kept)} of {count(runs)} runs the best answer
        stayed the same. So in this network a single group is rarely needed on its own.
      </p>
      <p>
        There is a clear exception. Without group 4 of block 1 the network fails on four of the five photos, and calls three of them a Polaroid camera with nearly
        100%. {photo && photo.meta.holds.weak[EVERY] < 32 && `When groups are switched off in every block at once, the chosen photo keeps its answer only up to ${photo.meta.holds.weak[EVERY]} of 32, even in the kindest order.`}
      </p>
      <p>
        Five photos are few. The runs show what this trained network relies on. They do not show how good a network would be that was trained with fewer
        groups.
      </p>
      <h2>Sizes</h2>
      <div className="rx-scroll">
        <table className="rx-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Groups</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiplications</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s.name}>
                <th scope="row">{s.name}</th>
                <td>{s.groups === 1 ? 'none' : s.groups}</td>
                <td>{millions(s.params)}</td>
                <td>{s.ops.toFixed(1)} billion</td>
                <td>{s.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        “Right first time” is the share of ImageNet validation photos where the best guess was correct, as published with torchvision's newest weights for
        each model. ResNeXt-101 64×4d was trained with a different recipe than the others, so small differences say little about the design.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a thin block to open it, and click a picture to see how it was made. Point at a picture to see what feeds it. Click
        “Switch groups off” under the lanes to break the network. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the
        network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's ResNeXt-50 32×4d with its ImageNet weights. Your browser calculates the first layer, the pooling, all of block 1, the grouped
        filters of stage 1 and every shortcut sum. The other maps and all runs with groups off were saved from PyTorch, because the full model is too big
        to load here. So you can explore these five photos, but not add your own. Eight maps per layer are drawn. The real layers have 64 to 2,048.
        The drawn groups are lively ones, not typical ones. The model is not always right: its best guess for the flower is a honeycomb,
        and for the rocket a drilling platform.
      </p>
    </>
  );
}
