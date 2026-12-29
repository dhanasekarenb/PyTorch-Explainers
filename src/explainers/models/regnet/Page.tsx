import { useCallback, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, type TourStep } from '../../net';
import { Key, maxAbs, num, usePack } from '../../ui';
import { Answers, AverageCard, ClassCard, ColorScale, FILTER_CARD, Fan, FilterCard, Intro, OneCard, PhotoPicker, StemCard, SumCard, Thin, useFollow, useKeepFocus, usePhoto } from '../resnext/parts';
import { count, strong } from '../resnext/shared';
import { DIAL_CARD, Dial, DialCard, RuleCard, RuleChart, SWAP_CARD, SwapCard, changeText } from './Cards';
import { EACH, GROUP, LANES, ROWS, buildNet, laneOf, memberAt, placed, runOf, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG, BOTTOM, CONV_X, DIAL, H, INPUT_X, OUT_X, S, THIN, TOP, W, layout, midY, outY, rowY } from './layout';
import { draw, fromList, type Rule } from './rule';
import './regnet.css';

/** Everything except the ends and the rule is about the block that is open. */
type View =
  | { at: 'home' | 'rule' }
  | { at: 'conv' | 'reduce' | 'group' | 'dial' | 'mix' | 'sum' | 'average'; row: number }
  | { at: 'swap'; stage: number }
  | { at: 'class'; index: number };

/** This page's own model, and a larger member for the tour. */
const OWN = 'RegNetY-400MF';
const TOUR: Array<TourStep & { view: View; open: number; member?: string; swap?: [number, number]; photo?: string }> = [
  { view: { at: 'home' }, open: 1, title: 'This is all of RegNetY-400MF', text: 'A photo goes in on the left and the answer comes out on the right. In between are 16 blocks. One block is open and shows its inside, the others are thin. Blue is positive, red is negative.' },
  { view: { at: 'rule' }, open: 1, title: 'The big idea: one simple rule', text: 'Nobody chose the width of each block by hand. A straight line says how wide a block should be, and the rule rounds it to a few steps. Each step is a stage. Watch the sums for one block after another.' },
  { view: { at: 'rule' }, member: 'RegNetY-1.6GF', open: 1, title: 'Other numbers, another model', text: 'The same rule with other numbers gives RegNetY-1.6GF, a larger member of the family. Move a slider yourself: most shapes you find were never trained, and the card says so.' },
  { view: { at: 'conv', row: 0 }, open: 0, title: 'A small start', text: 'Now into the network. A 3×3 filter slides over the red, green and blue parts of the photo. There are 32 such filters, and no pooling after them.' },
  { view: { at: 'reduce', row: 0 }, open: 1, title: 'First a 1×1 layer', text: 'Every block has the same plan. A 1×1 layer looks at one spot and mixes all 48 maps that come in. It makes 104, the width that the rule gave to stage 2.' },
  { view: { at: 'group', row: 2 }, open: 2, left: true, title: 'Then filters in groups of 8', text: 'A 3×3 filter reads only the 8 maps of its own group, never the maps of another. Wider stages have more groups, but a group always has 8 maps. All 72 weights of this filter are here.' },
  { view: { at: 'dial', row: 2 }, open: 2, title: 'A dial for every map', text: 'Next the block looks at the average of every map and sets a dial from 0 to 1 for each. The map is multiplied by its dial. The Y in the name stands for these dials. RegNetX has none.' },
  { view: { at: 'mix', row: 0 }, open: 2, title: 'Mix the groups', text: 'A second 1×1 layer reads the turned maps of all groups. The middle of this block is as wide as its ends, so there is no squeeze as in ResNet.' },
  { view: { at: 'sum', row: 0 }, open: 2, title: 'Add the input', text: 'The shortcut works as in ResNet: the input of the block is added to what the block made. The block only has to learn a change.' },
  { view: { at: 'swap', stage: 3 }, swap: [11, 12], photo: 'coffee', open: 11, title: 'Same shape, same job?', text: 'Blocks of one stage have the same shape, so they fit in each other’s place. Here blocks 12 and 13 are swapped. Click the other squares: PyTorch really ran each network.' },
  { view: { at: 'class', index: 0 }, open: 15, left: true, title: 'From maps to an answer', text: 'The last 440 maps are averaged. Each class weighs the averages in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('regnet/model');
  return model.pack ? <RegNet model={model.pack} /> : <>{model.gate}</>;
}

function RegNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { photo, shown, gate } = usePhoto<PhotoMeta>('regnet', id);
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(1);
  const own = useMemo(() => fromList(model.meta.family.find((m) => m.name === OWN)!.rule), [model]);
  const [rule, setRule] = useState<Rule>(own);
  /** The changed network that is on: its place in the list of runs. */
  const [change, setChange] = useState<number | null>(null);
  return (
    <NetPage
      title="RegNet Explainer"
      tagline="See how one simple rule draws a whole family of networks"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(t.open);
        if (t?.photo) setId(t.photo);
        const [a, b] = t?.swap ?? [];
        setChange(t?.swap ? model.meta.runs.findIndex((r) => r.swap?.[0] === a && r.swap?.[1] === b) : null);
        setRule(t?.member ? fromList(model.meta.family.find((m) => m.name === t.member)!.rule) : own);
      }}
      controls={
        <>
          <PhotoPicker folder="regnet" photos={photos} value={id} onChange={setId} />
          <div className="rx-status" role="status">
            {change !== null ? (
              <>
                <span>
                  Changed: <strong>{changeText(model.meta.runs[change])}</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setChange(null)}>
                  Put back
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
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, change, setChange, rule, setRule, own }} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
const MIDS = ALL.map(midY);
const inputY = (c: number) => (TOP + BOTTOM) / 2 - 122 + c * 88;
type Col = 'input' | 'conv' | 'before' | 'a' | 'b' | 'turned' | 'change' | 'out' | 'average' | 'class';

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  change: number | null;
  setChange: (c: number | null) => void;
  rule: Rule;
  setRule: (r: Rule) => void;
  own: Rule;
}
function Board({ model, photo, net, view, setView, open, setOpen, change, setChange, rule, setRule, own }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const { places, parts: at } = useMemo(() => layout(m.blocks, open), [m, open]);
  const shape = useMemo(() => draw(own), [own]);
  const b = net.blocks[open];
  const here = places[open];
  const before = open === 0 ? { x: CONV_X, w: S } : { x: places[open - 1].outX, w: THIN };
  const plusX = (at.change + S + at.out) / 2;
  const outs = m.outs[b.stage];
  const inputs = open === 0 ? m.filters : m.outs[m.blocks[open - 1].stage];
  const follow = useFollow(open, here.x, W, home);
  const focusRow = useKeepFocus(open);
  const openBlock = useCallback(
    (k: number, row?: number) => {
      if (row !== undefined) focusRow.current = row;
      setOpen(k);
      setView({ at: 'home' });
    },
    [setOpen, setView, focusRow],
  );

  const limits = useMemo(() => ({ first: strong(net.first), outs: [0, 1, 2, 3].map((s) => strong(net.blocks.filter((q) => q.stage === s).flatMap((q) => q.result))), average: maxAbs(net.averages) }), [net]);
  // The turned maps share the scale of the maps before their dials, so that turning down shows.
  const inside = useMemo(() => ({ a: strong(ALL.map((r) => b.members[memberAt(b, r)])), b: strong(b.grouped) }), [b]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);

  const row = 'row' in view ? view.row : -1;
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  /** Which parts stay bright while a card is open: what goes in, and what comes out. */
  const bright = (col: Col, r = 0): boolean => {
    const mine = r === row;
    switch (view.at) {
      case 'home':
        return true;
      case 'rule':
        return false;
      case 'conv':
        return col === 'input' || (col === 'conv' && mine);
      case 'reduce':
        return col === 'before' || (col === 'a' && mine);
      case 'group':
        return laneOf(r) === laneOf(row) && (col === 'a' || (col === 'b' && mine));
      case 'dial':
        return col === 'b' || (col === 'turned' && mine);
      case 'mix':
        return col === 'turned' || (col === 'change' && mine);
      case 'sum':
        return mine && (col === 'before' || col === 'change' || col === 'out');
      case 'average':
        return mine && (col === 'average' || (col === 'out' && open === 15));
      case 'class':
        return col === 'class' || col === 'average';
      case 'swap':
        return col === 'class';
    }
  };
  const any = (col: Col) => ALL.some((r) => bright(col, r));
  const lit = (col: string, viewAt: View['at']) => (view.at === viewAt && 'row' in view ? view.row : overRow(col));
  const straight = (col: string, viewAt: View['at'], r: number) => (lit(col, viewAt) === r ? 'on' : home ? 'idle' : 'off');
  const inLane = (l: number) => home || (view.at === 'group' && laneOf(row) === l);
  const { classes } = photo.meta;
  const run = runOf(photo, change);
  const changed = change === null ? null : m.runs[change];
  const cardY = TOP - 40;
  /** Beside its part: on the right where it fits, else on the left of what feeds it. */
  const beside = (x: number, w: number, source: number) => {
    const limit = W - 8 - w;
    if (x + S + 4 <= limit) return Math.min(x + S + 20, limit);
    return source - w >= 8 ? Math.max(4, source - 18 - w) : Math.max(8, x - 18 - w);
  };
  const stages = [0, 1, 2, 3].map((s) => {
    const ks = m.blocks.flatMap((q, i) => (q.stage === s ? [i] : []));
    const [l, r] = [places[ks[0]], places[ks.at(-1)!]];
    // The first stage is one thin block, narrower than its name.
    return { s, ks, x: (l.x + r.x + r.w) / 2, w: Math.max(r.x + r.w - l.x, 52), open: ks.includes(open) };
  });
  /** On the side of the stage with room, so that its blocks stay in view. */
  const besideStage = (s: number) => {
    const { ks } = stages[s];
    const last = places[ks.at(-1)!];
    return places[ks[0]].x >= 600 ? 8 : Math.min(last.x + last.w + 24, AVG.x - 40 - SWAP_CARD);
  };
  const column = (key: 'a' | 'b' | 'turned' | 'change' | 'out', maps: Float32Array[], side: number, limit: number, name: (r: number) => string, active: 'reduce' | 'group' | 'dial' | 'mix' | 'sum') =>
    maps.map((map, r) => (
      <div key={`${key}${r}`} data-row={key === 'a' ? r : undefined}>
        <Neuron x={at[key]} y={rowY(r)} size={S} data={map} rows={side} cols={side} limit={limit} label={name(r)} dim={!bright(key, r)} active={view.at === active && row === r} onOver={hover(`${key}:${r}`)} onOpen={() => setView({ at: active, row: r })} />
      </div>
    ));

  return (
    <Stage width={W} height={H} label="RegNetY-400MF, from photo to answer" onBack={back}>
      {ALL.slice(0, LANES).map((l) => (
        <div key={l}>
          <At x={at.a - 7} y={rowY(l * EACH) - 3} w={at.b + S + 14 - at.a} h={82} dim={!inLane(l)}>
            <div className="rg-lane" />
          </At>
          <At x={at.a - 7} y={rowY(l * EACH) - 17} w={at.b + S + 14 - at.a} className="rg-lane-name" dim={!inLane(l)}>
            <b>group {b.lanes[l].group + 1}</b> of {b.groups}
          </At>
        </div>
      ))}
      <Wires width={W} height={H}>
        <Fan x1={INPUT_X + 46} x2={CONV_X} from={[0, 1, 2].map((c) => inputY(c) + 23)} to={MIDS} row={lit('conv', 'conv')} off={!home} />
        <Fan x1={before.x + before.w} x2={at.a} from={MIDS} to={MIDS} row={lit('a', 'reduce')} off={!home} />
        <Fan x1={at.b + S} x2={at.dial} from={MIDS} to={MIDS} row={lit('turned', 'dial')} off={!home} />
        <Fan x1={at.turned + S} x2={at.change} from={MIDS} to={MIDS} row={lit('change', 'mix')} off={!home} />
        {ALL.map((r) => (
          <g key={r}>
            <Wire d={`M${at.dial + DIAL} ${MIDS[r]}H${at.turned}`} state={straight('turned', 'dial', r)} />
            <Wire d={`M${at.change + S} ${MIDS[r]}H${at.out}`} state={straight('out', 'sum', r)} />
            <Wire d={`M${places[15].outX + places[15].outW} ${MIDS[r]}H${AVG.x}`} state={straight('average', 'average', r)} />
          </g>
        ))}
        {/* The short lines that never leave their lane. */}
        {ALL.slice(0, LANES).map((l) => (
          <Fan key={l} x1={at.a + S} x2={at.b} from={MIDS.slice(l * 2, l * 2 + 2)} to={MIDS.slice(l * 2, l * 2 + 2)} row={lit('b', 'group') === null ? null : lit('b', 'group')! - l * 2} off={!inLane(l)} />
        ))}
        <path className="rx-skip" data-faint={(!home && view.at !== 'sum') || undefined} d={`M${before.x + before.w / 2} ${TOP - 3}V${TOP - 22}Q${before.x + before.w / 2} ${TOP - 32} ${before.x + before.w / 2 + 10} ${TOP - 32}H${plusX}V${MIDS[9]}`} />
        {places.map((p, i) => {
          if (i === open) return null;
          const q = i ? places[i - 1] : { outX: CONV_X, outW: S };
          const [a, z] = [q.outX + q.outW / 2, p.outX + p.outW / 2];
          return <path key={i} className="rx-skip" data-faint={!home || undefined} d={`M${a + 3} ${TOP}C${a + 3} ${TOP - 19} ${z - 3} ${TOP - 19} ${z - 3} ${TOP}`} />;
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
      <Label x={CONV_X + S / 2} y={BOTTOM + 6} w={76} name="3×3 conv" size="32 maps" strong={view.at === 'conv'} dim={!any('conv') && !(open === 0 && any('before'))} />
      {net.first.map((map, r) => (
        <Neuron key={r} x={CONV_X} y={rowY(r)} size={S} data={map} rows={112} cols={112} limit={limits.first} label={`First layer, filter ${m.filters[r]}`} dim={!bright('conv', r) && !(open === 0 && bright('before', r))} active={view.at === 'conv' && row === r} onOver={hover(`conv:${r}`)} onOpen={() => setView({ at: 'conv', row: r })} />
      ))}

      {stages.map(({ s, ks, x, w, open: wide }) => (
        <At key={s} x={x - w / 2} y={6} w={w} dim={!home && !wide && !(view.at === 'swap' && view.stage === s)} className="nx-label rx-stage">
          <button type="button" data-nav="" tabIndex={-1} data-open={wide || undefined} aria-label={`Stage ${s + 1}, ${ks.length} ${ks.length === 1 ? 'block' : 'blocks'}. Open its first block`} onClick={() => openBlock(ks[0])}>
            <b>Stage {s + 1}</b>
            <small>{count(m.blocks[ks[0]].out)} maps</small>
          </button>
        </At>
      ))}
      {net.blocks.map((q, i) => {
        const p = places[i];
        const now = placed(changed, i);
        const inSwap = view.at === 'swap' && view.stage === q.stage;
        return (
          <div key={i}>
            {i !== open &&
              ALL.map((r) => (
                <Thin key={r} x={p.x} y={rowY(r) + (S - THIN) / 2} size={THIN} map={q.result[r]} side={q.side} limit={limits.outs[q.stage]} label={`Block ${i + 1}, map ${m.outs[q.stage][r]}. Open block ${i + 1}`} dim={!home && !inSwap && !(i === open - 1 && bright('before', r)) && !(i === 15 && view.at === 'average' && r === row)} onOpen={() => openBlock(i, r)} />
              ))}
            {(i !== open || now !== i) && (
              <At x={i === open ? p.x + p.w / 2 - 60 : p.x - 3} y={i === open ? BOTTOM + 34 : BOTTOM + 6} w={i === open ? 120 : p.w + 6} className="rx-count" dim={!home && !inSwap}>
                {now === i ? i + 1 : <div className="rg-moved">{i === open ? (now === null ? `block ${i + 1} left out` : `now block ${now + 1}`) : now === null ? 'out' : now + 1}</div>}
              </At>
            )}
          </div>
        );
      })}

      <At x={here.x} y={50} w={here.w} className="rx-title" dim={!home && ['conv', 'class', 'average', 'rule', 'swap'].includes(view.at)}>
        <b>Block {open + 1}</b>: {b.in} → {b.mid} in {b.groups} groups → {b.out} maps, each {b.side} × {b.side}
      </At>
      {column('a', ALL.map((r) => b.members[memberAt(b, r)]), b.from, inside.a, (r) => `Block ${open + 1}, 1×1 layer, map ${b.channels[memberAt(b, r)]}`, 'reduce')}
      {column('b', b.grouped, b.side, inside.b, (r) => `Block ${open + 1}, grouped filter ${b.outs[r]}`, 'group')}
      {ALL.map((r) => (
        <At key={`d${r}`} x={at.dial} y={MIDS[r] - DIAL / 2} dim={!home && !(view.at === 'dial' && r === row) && view.at !== 'mix'}>
          <button type="button" data-nav="" tabIndex={-1} className="rg-dial-button" data-on={(view.at === 'dial' && r === row) || undefined} aria-label={`Dial of map ${b.outs[r]}: ${num(b.own[r])}`} onClick={() => setView({ at: 'dial', row: r })} onPointerEnter={() => setOver(`turned:${r}`)} onPointerLeave={() => setOver(null)}>
            <Dial value={b.own[r]} size={DIAL} />
          </button>
        </At>
      ))}
      {column('turned', b.turned, b.side, inside.b, (r) => `Block ${open + 1}, map ${b.outs[r]} after its dial`, 'dial')}
      {column('change', b.change, b.side, limits.outs[b.stage], (r) => `Block ${open + 1}, mixed map ${outs[r]}`, 'mix')}
      {column('out', b.result, b.side, limits.outs[b.stage], (r) => `Block ${open + 1}, result ${outs[r]}`, 'sum')}
      <At x={plusX - 10} y={TOP - 42} dim={!home && view.at !== 'sum'}>
        <span className="rx-plus">+</span>
      </At>
      {(
        [
          ['a', at.a, '1×1', `${b.mid} maps`],
          ['b', at.b, '3×3 in groups', `${b.mid} maps`],
          ['turned', at.dial + 16, 'dials', `${b.mid} of them`],
          ['change', at.change, '1×1 mix', `${b.out} maps`],
          ['out', at.out, 'add input', `${b.out} maps`],
        ] as const
      ).map(([col, x, name, size]) => (
        <Label key={col} x={x + S / 2} y={BOTTOM + 6} w={92} name={name} size={size} strong={!home && any(col)} dim={!any(col)} />
      ))}

      <At x={INPUT_X} y={BOTTOM + 56} w={560} dim={!home && view.at !== 'rule'}>
        <button type="button" data-nav="" tabIndex={-1} className="rg-button" data-on={view.at === 'rule' || undefined} aria-label="The rule that sets the width of every block. Change its numbers" onClick={() => setView({ at: 'rule' })}>
          <span>
            <b>The rule: a straight line, rounded to stages.</b> Width of all 16 blocks. Change its numbers
          </span>
          <RuleChart shape={shape} w={540} h={78} now={open} labels={false} />
        </button>
      </At>
      <At x={INPUT_X + 584} y={BOTTOM + 56} w={300} dim={!home && view.at !== 'swap'}>
        <button type="button" data-nav="" tabIndex={-1} className="rg-button" data-on={view.at === 'swap' || undefined} aria-label="Swap two blocks or leave one out" onClick={() => setView({ at: 'swap', stage: changed?.stage ?? Math.max(1, b.stage) })}>
          <b>Same shape, same job?</b>
          <span>Swap two blocks of a stage, or leave one out, and see if the answer stays.</span>
        </button>
      </At>

      <Label x={AVG.x + AVG.w / 2} y={BOTTOM + 6} w={60} name="average" size="(440)" strong={view.at === 'average'} dim={!any('average')} />
      {ALL.map((r) => (
        <Neuron key={r} x={AVG.x} y={MIDS[r] - 9} size={AVG.w} height={18} data={Float32Array.of(net.averages[r])} rows={1} cols={1} limit={limits.average} label={`Average of map ${m.outs[3][r]}: ${num(net.averages[r], 3)}`} dim={!bright('average', r)} active={view.at === 'average' && row === r} onOver={hover(`average:${r}`)} onOpen={() => setView({ at: 'average', row: r })} />
      ))}
      <Label x={OUT_X + 54} y={TOP - 44} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!bright('class')} />
      <Answers names={m.names} classes={classes} probs={run ? run.probs : photo.meta.probs} run={run} x={OUT_X + 5} y={outY} w={W - OUT_X - 9} last={BOTTOM + 12} dim={!bright('class')} active={view.at === 'class' ? view.index : null} onOpen={(index) => setView({ at: 'class', index })} onOver={(j) => setOver(j === null ? null : `class:${j}`)} />

      {home && <ColorScale x={INPUT_X + 918} y={BOTTOM + 66} w={220} limit={limits.outs[b.stage]} />}

      {view.at === 'rule' && <RuleCard x={200} y={14} family={m.family} rule={rule} onRule={setRule} onClose={back} />}
      {view.at === 'conv' && <StemCard x={beside(CONV_X, 720, 0)} y={cardY} stem={net.stem} filter={m.filters[row]} onClose={back} />}
      {view.at === 'reduce' && (
        <OneCard x={beside(at.a, 690, before.x)} y={cardY} title={`Block ${open + 1}: 1×1 layer, map ${b.channels[memberAt(b, row)]}`} sources={b.input} side={b.from} channels={inputs} total={b.in} line={b.reduce} row={memberAt(b, row)} after={b.raw[memberAt(b, row)]} curved onClose={back} foot={`A 1×1 convolution looks at one spot and reads all ${b.in} maps. The block makes ${b.mid} new maps this way, as many as the rule gives to stage ${b.stage + 1}.`} />
      )}
      {view.at === 'group' && (
        <FilterCard x={beside(at.b, FILTER_CARD, at.a)} y={cardY} title={`Block ${open + 1}: grouped filter ${b.outs[row]}, group ${b.lanes[laneOf(row)].group + 1} of ${b.groups}`} sources={b.members.slice(laneOf(row) * GROUP, (laneOf(row) + 1) * GROUP)} channels={b.channels.slice(laneOf(row) * GROUP, (laneOf(row) + 1) * GROUP)} from={b.from} side={b.side} stride={b.stride} line={b.group} row={row} raw={b.rawGrouped[row]} rest={null} onClose={back} foot={`These 8 maps are the whole group, so nothing is left out of the sum. The filter has 3 × 3 × 8 = 72 weights. A normal filter would read all ${b.mid} maps with ${count(9 * b.mid)}. In each cell the top number is a value of the map and the bottom number is the weight.${b.stride === 2 ? ' The filter moves 2 cells at a time, so the map gets half as wide.' : ''}`} />
      )}
      {view.at === 'dial' && <DialCard x={beside(at.turned, DIAL_CARD, at.b)} y={cardY} b={b} index={open} row={row} onClose={back} />}
      {view.at === 'mix' && (
        <OneCard x={beside(at.change, 690, at.dial)} y={cardY} title={`Block ${open + 1}: mixing 1×1, map ${outs[row]}`} sources={b.turned} side={b.side} channels={b.outs} total={b.mid} line={b.widen} row={row} after={b.change[row]} curved={false} onClose={back} foot={`This layer reads the maps of all ${b.groups} groups, after their dials. It goes from ${b.mid} maps to ${b.out}: the middle of a RegNet block is as wide as its ends. ReLU comes after the shortcut is added.`} />
      )}
      {view.at === 'sum' && (
        <SumCard x={beside(at.out, 620, before.x)} y={cardY} title={`Block ${open + 1}: the shortcut, map ${outs[row]}`} parts={[b.skip[row], b.change[row], b.result[row]]} side={b.side} resized={b.projection ? 'This block starts a new stage: it changes the number and the size of the maps. So a 1×1 layer in the shortcut makes the input fit before the sum.' : null} onClose={back} />
      )}
      {view.at === 'swap' && (
        <SwapCard
          x={besideStage(view.stage)}
          y={cardY}
          {...{ model, photo, change }}
          stage={view.stage}
          onStage={(stage) => {
            setChange(null);
            setView({ at: 'swap', stage });
          }}
          onChange={setChange}
          onClose={back}
        />
      )}
      {view.at === 'average' && <AverageCard x={AVG.x - 430 - (open === 15 ? 130 : 70)} y={cardY} map={net.blocks[15].result[row]} channel={m.outs[3][row]} total={440} onClose={back} />}
      {view.at === 'class' && <ClassCard x={AVG.x - 500 - 18} y={cardY} model={model} photo={photo} index={view.index} total={440} changed={!!run} onClose={back} />}
    </Stage>
  );
}

/* ---------------------------------------------------------------- article */

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { family, runs, stay, photos } = model.meta;
  const own = family.find((f) => f.name === OWN)!;
  const twin = family.find((f) => f.name === 'RegNetX-400MF')!;
  const left = runs.flatMap((r, i) => (r.swap ? [] : [stay[i]]));
  const last = runs.flatMap((r, i) => (r.swap && r.swap[1] === 15 ? [stay[i]] : []));
  const near = runs.flatMap((r, i) => (r.swap && r.swap[1] - r.swap[0] === 1 ? [stay[i]] : []));
  const total = (l: number[]) => l.reduce((a, b) => a + b, 0);
  const of = (l: number[]) => `${total(l)} of ${l.length * photos.length}`;
  const millions = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  return (
    <>
      <h2>What is RegNet?</h2>
      <Intro photo={photo} credit={credit}>
        <p>
          RegNet is a family of networks that name what is in a picture. Ilija Radosavovic and colleagues presented it in the paper “Designing Network
          Design Spaces” in 2020. They did not search for one best network. They trained a great many random ones for a short time and looked at what the good ones
          had in common.
        </p>
        <p>
          The answer was simple. In good networks the blocks get wider from start to end, and the widths follow a straight line quite well. So the authors turned the line into
          a rule. Every RegNet is drawn by that rule, from a few numbers.
        </p>
      </Intro>
      <h2>How the rule works</h2>
      <p>
        The line starts at the first width and climbs by the same amount for every block. Real networks work in stages: a few blocks of the same width, then a jump. So
        the rule moves each point of the line to the nearest step, where every step is a fixed number of times wider than the one before. “Nearest” is counted in steps, not in maps. Then it rounds to a
        multiple of 8, and makes the width fit the groups.
      </p>
      <p>
        For {own.name} the numbers are {own.rule[0]} blocks, a first width of {own.rule[1]}, a slope of {own.rule[2]}, steps of ×{own.rule[3]} and groups of {own.rule[4]} maps. What comes out is
        stages of {own.depths.join(', ')} blocks with {own.widths.join(', ')} maps. The 400MF stands for about 400 million multiplications per photo.
      </p>
      <h2>What is in a block?</h2>
      <p>
        A block is close to one of <a href="#/resnext">ResNeXt</a>: a 1×1 layer, a 3×3 layer in groups, another 1×1 layer, and a shortcut. But there is no squeeze in the middle. All
        three layers have the same width. RegNetY adds a dial for every map, known as squeeze and excitation. You also find it in <a href="#/efficientnet">EfficientNet</a>.
        In this library, RegNetY-400MF with dials scores {own.top1.toFixed(1)}% and RegNetX-400MF without them {twin.top1.toFixed(1)}%, at nearly the same number of multiplications. They also differ in
        shape, so the dials are not the only reason.
      </p>
      <h2>Can blocks change places?</h2>
      <p>
        The rule gives the blocks of a stage the same shape. So after the first one, any two of them fit in each other's place. We tried every such swap, and left out each block once, for all five photos: {runs.length} changed networks.
        Swapping two neighbours kept the answer in {of(near)} runs, and leaving one block out in {of(left)}. But swapping the very last block with another one of its stage kept it in {of(last)}.
      </p>
      <p>
        So blocks of the same shape have not learned the same job. Neighbours are often close enough, while the last block does something the others do not. Five photos
        are few, and this is one small network.
      </p>
      <h2>The family</h2>
      <div className="rx-scroll">
        <table className="rx-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Blocks per stage</th>
              <th scope="col">Widths</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiplications</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {family.map((f) => (
              <tr key={f.name}>
                <th scope="row">{f.name}</th>
                <td>{f.depths.join(', ')}</td>
                <td>{f.widths.join(', ')}</td>
                <td>{millions(f.params)}</td>
                <td>{f.ops.toFixed(1)} billion</td>
                <td>
                  {f.top1.toFixed(1)}%{f.swag && ' *'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        “Right first time” is the share of ImageNet validation photos where the best guess was correct, as published with torchvision's second set of weights for each model.
        * This one was first trained on another, much larger collection of photos, so its score does not compare with the others.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a thin block to open it, and click a picture or a dial to see how it was made. Click the chart at the bottom left to change
        the numbers of the rule, and “Same shape, same job?” to swap blocks. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the
        network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for weights <Key scale="weight" low="negative" high="positive" /> and for shares and dials <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's {own.name} with its ImageNet weights. Your browser calculates the first layer, block 1 except its dials, all grouped filters, all turned maps and every shortcut sum. The
        other maps, the dials and all runs with changed blocks were saved from PyTorch. So you can explore these five photos, but not add your own. Ten maps per layer are drawn. The real layers have
        32 to 440.
      </p>
      <p>
        The rule runs in your browser too, in the same way as in the library. Only {own.name} has its weights here. For the other real members you see the shape and the published facts. A shape you invent is only a shape: its
        weights and multiplications are counted, but it was never trained, so it has no score.
      </p>
    </>
  );
}
