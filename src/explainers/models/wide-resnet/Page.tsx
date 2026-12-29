import { useCallback, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, type TourStep } from '../../net';
import { Key, maxAbs, num, usePack } from '../../ui';
import { Answers, AverageCard, ClassCard, ColorScale, CostBars, FILTER_CARD, Fan, FilterCard, Intro, OneCard, PhotoPicker, PoolCard, StemCard, SumCard, Thin, useFollow, useKeepFocus, usePhoto } from '../resnext/parts';
import { count, strong } from '../resnext/shared';
import { CUT_CARD, CutCard, WIDTH_CARD, WidthCard, cutText } from './Cards';
import { EVERY, MID, ROWS, STEPS, buildNet, isOff, runOf, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG, BOTTOM, CENTRE, CONV_X, H, INPUT_X, OUT_X, PITCH_Y, POOL_X, S, THIN, TOP, W, innerY, layout, outY, rowY } from './layout';
import './wide.css';

/** Everything except the ends is about the block that is open. */
type View =
  | { at: 'home' }
  | { at: 'conv' | 'pool' | 'reduce' | 'filter' | 'widen' | 'sum' | 'average'; row: number }
  | { at: 'cut' | 'width' }
  | { at: 'class'; index: number };

const FIRST_CUT: Cut = { block: EVERY, order: 'random', n: 2 };
const TOUR: Array<TourStep & { view: View; open: number; cut?: Cut; photo?: string }> = [
  { view: { at: 'home' }, open: 1, title: 'This is all of Wide ResNet-50-2', text: 'A photo goes in on the left and the answer comes out on the right. In between are 16 blocks. One block is open and shows its inside, the others are thin. Blue is positive, red is negative.' },
  { view: { at: 'conv', row: 0 }, open: 1, title: 'It starts like ResNet', text: 'A 7×7 filter slides over the red, green and blue parts of the photo. At each stop it multiplies, adds up, and gives one new value. This layer is no wider than in ResNet.' },
  { view: { at: 'home' }, open: 1, title: 'The big idea: a wider middle', text: 'Every block squeezes its maps in the middle, like an hourglass. The grey shape is this network: 256 maps become 128. The dashed line is ResNet-50, which squeezes them to 64. Both are drawn to the same scale.' },
  { view: { at: 'reduce', row: 0 }, open: 1, left: true, title: 'Into the middle', text: 'A 1×1 layer looks at one spot and reads all 256 maps to make one new map. It does this 128 times. ResNet-50 does it only 64 times.' },
  { view: { at: 'filter', row: 2 }, open: 1, left: true, title: 'The 3×3 layer pays twice', text: 'There are twice as many filters, and each one has to read twice as many maps: 128 in place of 64. So this layer has four times the weights.' },
  { view: { at: 'width' }, open: 1, left: true, title: 'Twice as wide, three times the weights', text: 'The boxes show it. Where one side of a layer grows, its area doubles. Where both sides grow, it is four times as large. Together this block has about 3 times the weights.' },
  { view: { at: 'widen', row: 0 }, open: 1, title: 'And out again', text: 'The second 1×1 layer goes from 128 maps back to 256. Outside the middle, this network has exactly as many maps as ResNet-50.' },
  { view: { at: 'sum', row: 0 }, open: 1, title: 'Add the input', text: 'The shortcut works as in ResNet: the input of the block is added to what the block made. It needs the same number of maps, and that is why the ends can stay as they are.' },
  { view: { at: 'home' }, open: 14, title: 'The same shape 16 times', text: 'Later blocks have more maps, but the plan never changes. In block 15 the middle has 1,024 maps, and ResNet-50 has 512 there.' },
  { view: { at: 'cut' }, cut: FIRST_CUT, photo: 'coffee', open: 14, left: true, title: 'Take maps away', text: 'Now 2 of every 16 middle maps are gone in all blocks, picked at random. Move the slider and compare the two networks. PyTorch really ran each case.' },
  { view: { at: 'class', index: 0 }, open: 15, left: true, title: 'From maps to an answer', text: 'The last 2,048 maps are averaged. Each class weighs the averages in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('wide-resnet/model');
  return model.pack ? <WideResNet model={model.pack} /> : <>{model.gate}</>;
}

function WideResNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { photo, shown, gate } = usePhoto<PhotoMeta>('wide-resnet', id);
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(1);
  const [cut, setCut] = useState<Cut | null>(null);
  return (
    <NetPage
      title="Wide ResNet Explainer"
      tagline="See what happens when the same layers get twice as wide"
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
          <PhotoPicker folder="wide-resnet" photos={photos} value={id} onChange={setId} />
          <div className="rx-status" role="status">
            {cut?.n ? (
              <>
                <span>
                  Removed: <strong>{cutText(cut)}</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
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
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, cut, setCut }} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
const INNER = ALL.slice(0, MID);
const OUTER_Y = ALL.map((r) => rowY(r) + S / 2);
const INNER_Y = INNER.map((r) => innerY(r) + S / 2);
const inputY = (c: number) => CENTRE - 122 + c * 88;
type Col = 'input' | 'conv' | 'pool' | 'before' | 'a' | 'b' | 'change' | 'out' | 'average' | 'class';

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  cut: Cut | null;
  setCut: (c: Cut | null) => void;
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
  const follow = useFollow(open, here.x, W, home);
  const focusRow = useKeepFocus(open);
  const openBlock = useCallback(
    (k: number, row?: number) => {
      if (row !== undefined) focusRow.current = row;
      // Maps removed in one block belong to that block's card.
      if (cut && cut.block !== EVERY && cut.block !== k) setCut(null);
      setOpen(k);
      setView({ at: 'home' });
    },
    [cut, setCut, setOpen, setView, focusRow],
  );

  const limits = useMemo(() => ({ first: strong(net.first), outs: [0, 1, 2, 3].map((s) => strong(net.blocks.filter((q) => q.stage === s).flatMap((q) => q.result))), average: maxAbs(net.averages) }), [net]);
  const inside = useMemo(() => ({ a: strong(b.a), b: strong(b.b) }), [b]);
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
      case 'conv':
        return col === 'input' || (col === 'conv' && mine);
      case 'pool':
        return mine && (col === 'conv' || col === 'pool');
      case 'reduce':
        return col === 'before' || (col === 'a' && mine);
      case 'filter':
        return col === 'a' || (col === 'b' && mine);
      case 'widen':
        return col === 'b' || (col === 'change' && mine);
      case 'sum':
        return mine && (col === 'before' || col === 'change' || col === 'out');
      case 'average':
        return mine && (col === 'average' || (col === 'out' && open === 15));
      case 'class':
        return col === 'class' || col === 'average';
      case 'cut':
        return col === 'a' || col === 'b' || col === 'class';
      case 'width':
        return col === 'a' || col === 'b' || col === 'change' || col === 'before';
    }
  };
  const any = (col: Col) => ALL.some((r) => bright(col, r));
  const lit = (col: string, viewAt: View['at']) => (view.at === viewAt && 'row' in view ? view.row : overRow(col));
  const straight = (col: string, viewAt: View['at'], r: number) => (lit(col, viewAt) === r ? 'on' : home ? 'idle' : 'off');
  const shaped = home || view.at === 'width' || view.at === 'cut';
  const { classes } = photo.meta;
  const run = runOf(photo, cut);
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
    return { s, ks, x: (l.x + r.x + r.w) / 2, w: Math.max(r.x + r.w - l.x, 84), open: ks.includes(open) };
  });
  const column = (key: 'a' | 'b' | 'change' | 'out', maps: Float32Array[], side: number, limit: number, name: (r: number) => string, active: 'reduce' | 'filter' | 'widen' | 'sum') =>
    maps.map((map, r) => (
      <div key={`${key}${r}`} data-row={key === 'out' ? r : undefined}>
        <Neuron x={at[key]} y={maps.length === MID ? innerY(r) : rowY(r)} size={S} data={map} rows={side} cols={side} limit={limit} label={name(r)} dim={!bright(key, r)} active={view.at === active && row === r} onOver={hover(`${key}:${r}`)} onOpen={() => setView({ at: active, row: r })} />
      </div>
    ));
  /** The outline of a block whose middle has `half` rows above and below the centre. */
  const left = before.x + before.w + 5;
  const hourglass = (half: number) => {
    const [t, z] = [CENTRE - half * PITCH_Y, CENTRE + half * PITCH_Y];
    const [l, r] = [at.a - 7, at.b + S + 7];
    const bend = (a: number, y: number, c: number, y2: number) => `C${(a + c) / 2} ${y} ${(a + c) / 2} ${y2} ${c} ${y2}`;
    return `M${left} ${TOP - 4}${bend(left, TOP - 4, l, t)}H${r}${bend(r, t, at.change - 6, TOP - 4)}V${BOTTOM + 4}${bend(at.change - 6, BOTTOM + 4, r, z)}H${l}${bend(l, z, left, BOTTOM + 4)}Z`;
  };
  const midX = (at.a + at.b + S) / 2;

  return (
    <Stage width={W} height={H} label="Wide ResNet-50-2, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <path className="wr-shape" data-faint={!shaped || undefined} d={hourglass(3.05)} />
        <Fan x1={INPUT_X + 46} x2={CONV_X} from={[0, 1, 2].map((c) => inputY(c) + 23)} to={OUTER_Y} row={lit('conv', 'conv')} off={!home} />
        <Fan x1={before.x + before.w} x2={at.a} from={OUTER_Y} to={INNER_Y} row={lit('a', 'reduce')} off={!home} />
        <Fan x1={at.a + S} x2={at.b} from={INNER_Y} to={INNER_Y} row={lit('b', 'filter')} off={!home} />
        <Fan x1={at.b + S} x2={at.change} from={INNER_Y} to={OUTER_Y} row={lit('change', 'widen')} off={!home} />
        <path className="wr-shape" data-plain="" data-faint={!shaped || undefined} d={hourglass(1.5)} />
        {ALL.map((r) => (
          <g key={r}>
            <Wire d={`M${CONV_X + S} ${OUTER_Y[r]}H${POOL_X}`} state={straight('pool', 'pool', r)} />
            <Wire d={`M${at.change + S} ${OUTER_Y[r]}H${at.out}`} state={straight('out', 'sum', r)} />
            <Wire d={`M${places[15].outX + places[15].outW} ${OUTER_Y[r]}H${AVG.x}`} state={straight('average', 'average', r)} />
          </g>
        ))}
        <path className="rx-skip" data-faint={(!home && view.at !== 'sum') || undefined} d={`M${before.x + before.w / 2} ${TOP - 3}V${TOP - 18}Q${before.x + before.w / 2} ${TOP - 28} ${before.x + before.w / 2 + 10} ${TOP - 28}H${plusX}V${OUTER_Y[11]}`} />
        {places.map((p, i) => {
          if (i === open) return null;
          const q = i ? places[i - 1] : { outX: POOL_X, outW: S };
          const [a, z] = [q.outX + q.outW / 2, p.outX + p.outW / 2];
          return <path key={i} className="rx-skip" data-faint={!home || undefined} d={`M${a + 3} ${TOP}C${a + 3} ${TOP - 19} ${z - 3} ${TOP - 19} ${z - 3} ${TOP}`} />;
        })}
        <Fan x1={AVG.x + AVG.w} x2={OUT_X} from={OUTER_Y} to={classes.map((_, j) => outY(j) + 14)} row={view.at === 'class' ? view.index : overRow('class')} off={!home} />
      </Wires>
      {follow}

      <Label x={INPUT_X + 23} y={inputY(0) - 42} w={92} name="photo" size="(224, 224, 3)" dim={!bright('input')} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={46} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!bright('input')} />
          <Label x={INPUT_X + 23} y={inputY(c) + 48} w={60} name={name} dim={!bright('input')} />
        </div>
      ))}
      <Label x={CONV_X + S / 2} y={BOTTOM + 6} w={76} name="7×7 conv" size="64 maps" strong={view.at === 'conv'} dim={!any('conv')} />
      <Label x={POOL_X + S / 2} y={BOTTOM + 6} w={60} name="pool" size="64 maps" strong={view.at === 'pool'} dim={!any('pool') && !(open === 0 && any('before'))} />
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
        <b>Block {open + 1}</b>: {count(b.in)} → {count(b.mid)} → {count(b.out)} maps, each {b.side} × {b.side}
      </At>
      <At x={midX - 85} y={innerY(0) - 66} w={170} className="wr-mid" dim={!shaped}>
        <b>{count(b.mid)} maps</b>
        <br />
        twice as many as
        <br />
        ResNet-50
      </At>
      <At x={midX - 85} y={innerY(5) + S + 14} w={170} className="wr-mid" dim={!shaped}>
        <i /> <b>ResNet-50</b>
        <br />
        only {count(b.plain.mid)} maps
      </At>
      {column('a', b.a, b.from, inside.a, (r) => `Block ${open + 1}, 1×1 layer, map ${m.a[open][r]}`, 'reduce')}
      {column('b', b.b, b.side, inside.b, (r) => `Block ${open + 1}, 3×3 filter ${m.b[open][r]}${isOff(m, cut, open, r) ? ', removed' : ''}`, 'filter')}
      {column('change', b.change, b.side, limits.outs[b.stage], (r) => `Block ${open + 1}, widened map ${outs[r]}`, 'widen')}
      {column('out', b.result, b.side, limits.outs[b.stage], (r) => `Block ${open + 1}, result ${outs[r]}`, 'sum')}
      {INNER.filter((r) => isOff(m, cut, open, r)).map((r) => (
        <At key={r} x={at.b} y={innerY(r)} w={S} h={S} dim={!bright('b', r)} className="wr-gone">
          {null}
        </At>
      ))}
      <At x={plusX - 10} y={TOP - 38} dim={!home && view.at !== 'sum'}>
        <span className="rx-plus">+</span>
      </At>
      {(
        [
          ['a', '1×1 in', `${count(b.mid)} maps`],
          ['b', '3×3', `${count(b.mid)} maps`],
          ['change', '1×1 out', `${count(b.out)} maps`],
          ['out', 'add input', `${count(b.out)} maps`],
        ] as const
      ).map(([col, name, size]) => (
        <Label key={col} x={at[col] + S / 2} y={BOTTOM + 6} w={90} name={name} size={size} strong={!home && any(col)} dim={!any(col)} />
      ))}

      <At x={at.a - 30} y={BOTTOM + 48} w={240} dim={!home && view.at !== 'cut'}>
        <button type="button" data-nav="" tabIndex={-1} className="rx-strip-button" data-on={view.at === 'cut' || undefined} aria-label="Remove middle maps, here and in ResNet-50" onClick={() => {
          if (!cut) setCut(FIRST_CUT);
          setView({ at: 'cut' });
        }}>
          <span>
            <b>Remove middle maps</b>
          </span>
          <span className="wr-mini">
            <span><i style={{ width: `${(1 - (cut?.n ?? 0) / STEPS) * 100}%` }} /></span>
            <span>{num((1 - (cut?.n ?? 0) / STEPS) * 100, 0)}% left</span>
          </span>
        </button>
      </At>
      <At x={at.a - INPUT_X > 560 ? INPUT_X : at.a + 240} y={BOTTOM + 48} w={500} dim={!home && view.at !== 'width'}>
        <button type="button" data-nav="" tabIndex={-1} className="rx-cost-button" data-on={view.at === 'width' || undefined} aria-label={`What block ${open + 1} costs, next to ResNet-50`} onClick={() => setView({ at: 'width' })}>
          <span>
            <b>Weights of block {open + 1}</b>, light 1×1, dark 3×3
          </span>
          <CostBars width={250} height={15} rows={[{ name: 'Wide', cost: b }, { name: 'ResNet-50', cost: b.plain }]} />
        </button>
      </At>

      <Label x={AVG.x + AVG.w / 2} y={BOTTOM + 6} w={60} name="average" size="(2048)" strong={view.at === 'average'} dim={!any('average')} />
      {ALL.map((r) => (
        <Neuron key={r} x={AVG.x} y={OUTER_Y[r] - 9} size={AVG.w} height={18} data={Float32Array.of(net.averages[r])} rows={1} cols={1} limit={limits.average} label={`Average of map ${m.outs[3][r]}: ${num(net.averages[r], 3)}`} dim={!bright('average', r)} active={view.at === 'average' && row === r} onOver={hover(`average:${r}`)} onOpen={() => setView({ at: 'average', row: r })} />
      ))}
      <Label x={OUT_X + 54} y={TOP - 44} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!bright('class')} />
      <Answers names={m.names} classes={classes} probs={run ? run.probs : photo.meta.probs} run={run} x={OUT_X + 5} y={outY} w={W - OUT_X - 9} last={BOTTOM + 12} dim={!bright('class')} active={view.at === 'class' ? view.index : null} onOpen={(index) => setView({ at: 'class', index })} onOver={(j) => setOver(j === null ? null : `class:${j}`)} />

      {home && <ColorScale x={at.a - 30} y={BOTTOM + 112} w={240} limit={limits.outs[b.stage]} />}

      {view.at === 'conv' && <StemCard x={beside(CONV_X, 720, 0)} y={cardY} stem={net.stem} filter={row} name={m.filters[row]} onClose={back} />}
      {view.at === 'pool' && <PoolCard x={beside(POOL_X, 580, 0)} y={cardY} map={net.first[row]} out={net.pool[row]} filter={m.filters[row]} onClose={back} />}
      {view.at === 'reduce' && (
        <OneCard x={beside(at.a, 690, before.x)} y={cardY} title={`Block ${open + 1}: 1×1 in, map ${m.a[open][row]}`} sources={b.input} side={b.from} channels={inputs} total={b.in} line={b.reduce} row={row} after={b.rawA[row]} curved onClose={back} foot={`A 1×1 convolution looks at one spot and reads all ${count(b.in)} maps. Wide ResNet makes ${count(b.mid)} new maps this way, ResNet-50 makes ${count(b.plain.mid)}. Each new map costs the same ${count(b.in)} weights.`} />
      )}
      {view.at === 'filter' && (
        <FilterCard x={beside(at.b, FILTER_CARD, at.a)} y={cardY} title={`Block ${open + 1}: 3×3 filter ${m.b[open][row]}`} sources={b.a} channels={m.a[open]} from={b.from} side={b.side} stride={b.stride} line={b.filter} row={row} raw={b.rawB[row]} rest={`the other ${count(b.mid - MID)}`} onClose={back} foot={`This filter reads all ${count(b.mid)} maps, so it has 3 × 3 × ${count(b.mid)} = ${count(9 * b.mid)} weights. A filter here in ResNet-50 reads ${count(b.plain.mid)} maps and has ${count(9 * b.plain.mid)}. In each cell the top number is a value of the map and the bottom number is the weight.${b.stride === 2 ? ' The filter moves 2 cells at a time, so the map gets half as wide.' : ''}`} />
      )}
      {view.at === 'widen' && (
        <OneCard x={beside(at.change, 690, at.b)} y={cardY} title={`Block ${open + 1}: 1×1 out, map ${outs[row]}`} sources={b.b} side={b.side} channels={m.b[open]} total={b.mid} line={b.widen} row={row} after={b.change[row]} curved={false} onClose={back} foot={`This layer reads the ${count(b.mid)} middle maps and makes ${count(b.out)}, as many as in ResNet-50. ReLU comes after the shortcut is added.`} />
      )}
      {view.at === 'sum' && (
        <SumCard x={beside(at.out, 620, before.x)} y={cardY} title={`Block ${open + 1}: the shortcut, map ${outs[row]}`} parts={[b.skip[row], b.change[row], b.result[row]]} side={b.side} resized={b.projection ? `This block changes ${b.in !== b.out ? 'the number' : ''}${b.stride === 2 ? ' and the size' : ''} of the maps, so a 1×1 layer in the shortcut makes the input fit before the sum.` : null} onClose={back} />
      )}
      {view.at === 'cut' && <CutCard x={at.b + S + 24 + CUT_CARD <= OUT_X - 10 ? at.b + S + 24 : Math.max(8, at.a - 24 - CUT_CARD)} y={cardY} {...{ model, photo }} block={open} cut={cut ?? { ...FIRST_CUT, n: 0 }} onCut={setCut} onClose={back} />}
      {view.at === 'width' && <WidthCard x={beside(at.change, WIDTH_CARD, before.x)} y={cardY} b={m.blocks[open]} index={open} sizes={m.sizes} onClose={back} />}
      {view.at === 'average' && <AverageCard x={AVG.x - 430 - (open === 15 ? 130 : 70)} y={cardY} map={net.blocks[15].result[row]} channel={m.outs[3][row]} total={2048} onClose={back} />}
      {view.at === 'class' && <ClassCard x={AVG.x - 500 - 18} y={cardY} model={model} photo={photo} index={view.index} total={2048} changed={!!run} onClose={back} />}
    </Stage>
  );
}

/* ---------------------------------------------------------------- article */

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { sizes, paper, kept, single, photos, draws, blocks } = model.meta;
  const [plain, wide, deep] = sizes;
  const [thin, fat] = paper;
  const millions = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  const runs = photos.length * draws;
  const each = photos.length * blocks.length;
  return (
    <>
      <h2>What is Wide ResNet?</h2>
      <Intro photo={photo} credit={credit}>
        <p>
          Wide ResNet names what is in a picture. Sergey Zagoruyko and Nikos Komodakis presented the idea in the paper “Wide Residual Networks” in 2016.
          At that time people made <a href="/resnet/">ResNets</a> better by stacking more layers, up to a thousand. The authors asked what happens
          if you use fewer layers and give each one more maps.
        </p>
        <p>
          The network on this page has the same 50 layers as ResNet-50. Only the middle of every block is twice as wide. That is what the 2 at the end of
          Wide ResNet-50-2 means.
        </p>
      </Intro>
      <h2>Why does it cost so much?</h2>
      <p>
        The weights of a layer are the maps it reads times the maps it makes, times 9 for a 3×3 filter. The 1×1 layers of a block have one side in
        the middle, so they double. The 3×3 layer has both sides in the middle, so it becomes four times as large. In total the network has{' '}
        {millions(wide.params)} weights and ResNet-50 has {millions(plain.params)}: {num(wide.params / plain.params, 1)} times as many. <a href="/resnext/">ResNeXt</a> also doubles the
        middle, but splits it into groups to keep the cost down.
      </p>
      <h2>The networks of the paper are different</h2>
      <p>
        This page shows torchvision's version. It keeps the three-layer blocks of ResNet-50 and widens only their middle. Most networks in the paper were made
        for small pictures of 32 × 32 pixels. Their blocks have two 3×3 layers and no squeeze, and the whole block is widened, shortcut included. They
        are also much shallower than the deepest ResNets, with 16 to 40 layers.
      </p>
      <p>
        The best known one is {fat.name}: 28 layers, {fat.times} times as wide as usual. Its three stages have {fat.widths.join(', ')} maps, where the thin version has{' '}
        {thin.widths.join(', ')}. That makes {millions(fat.params)} weights in place of {millions(thin.params)}: {Math.round(fat.params / thin.params)} times as many for 10 times the width, because in nearly every layer both sides
        grow. The paper reports that even a wide network with 16 layers beat thin ones with a thousand.
      </p>
      <h2>Does it need all that width?</h2>
      <p>
        We removed middle maps from both networks at random, in all 16 blocks at once, {draws} times for each of the five photos. With 1 of every 8 gone, Wide ResNet kept
        its answer in {kept.wide.random[2]} of {runs} runs and ResNet-50 in {kept.plain.random[2]}. With 1 of every 4 gone it was {kept.wide.random[4]} against {kept.plain.random[4]}.
        With half gone, both failed on every photo.
      </p>
      <p>
        When only one block is cut, both are hard to break. With half of its middle maps gone, smallest filters first, the answer stayed in {single.wide[8]} of {each} runs for Wide ResNet and{' '}
        {single.plain[8]} of {each} for ResNet-50. With 15 of 16 gone it was {single.wide[15]} against {single.plain[15]}.
      </p>
      <p>
        So the wide network has some room to spare, but not as much as its size suggests. Five photos are few, and nothing was trained again after the cut.
        A network that is trained further after such a cut can recover much more.
      </p>
      <h2>Sizes</h2>
      <div className="rx-scroll">
        <table className="rx-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiplications</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s.name}>
                <th scope="row">{s.name}</th>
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
        each model.
      </p>
      <p>
        With these weights, going deeper gives more than going wider: ResNet-101 scores {deep.top1.toFixed(1)}% with {millions(deep.params)} weights, and Wide ResNet-50-2 scores {wide.top1.toFixed(1)}% with{' '}
        {millions(wide.params)}. The paper gives another reason for width. The layers of a network must wait for each other, but the maps of one layer can be calculated at the same
        time, and that suits graphics cards.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a thin block to open it, and click a picture to see how it was made. Point at a picture to see what feeds it. Click
        “Remove middle maps” under the hourglass to break the network. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter
        the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's Wide ResNet-50-2 with its ImageNet weights, and the comparison runs use torchvision's ResNet-50. Your browser calculates the
        first layer, the pooling and every shortcut sum. The other maps and all runs with maps removed were saved from PyTorch, because the full model is
        too big to load here. So you can explore these five photos, but not add your own. Twelve maps are drawn outside the middle and six inside it, for
        real layers of 64 to 2,048 maps. The model is not always right: its best guess for the flower is hen-of-the-woods, a mushroom, and for the rocket a drilling
        platform.
      </p>
    </>
  );
}
