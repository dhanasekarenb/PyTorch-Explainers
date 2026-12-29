import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, colorOf, css, maxAbs, num, pct, reducedMotion, usePack, useTheme } from '../../ui';
import { PoolCard } from '../resnet/Cards';
import type { Net as FirstNet } from '../resnet/data';
import '../resnet/resnet.css';
import { ClassCard, ConvCard, LastCard, UNIT_CARD, UnitCard, share, stageName, type Tab } from './Cards';
import { HALF, ROWS, buildNet, follow, rowAfter, rowBefore, type Cut, type ModelMeta, type Net, type Path, type PhotoMeta } from './data';
import { BOTTOM, GAP, H, INPUT_X, LAST_X, MEAN_X, OUT_X, S, TOP, W, answerY, cross, gap, layout, midY, rowY, type Col } from './layout';
import './shufflenet.css';

type Spot = [stage: number, unit: number, row: number];
type View =
  | { at: 'home'; show?: Spot }
  | { at: 'conv'; row: number; color: number }
  | { at: 'pool'; row: number }
  | { at: 'unit'; stage: number; unit: number; row: number; tab: Tab }
  | { at: 'last'; row: number }
  | { at: 'class'; index: number };

const TOUR: Array<TourStep & { view: View; open: number; cut?: Cut }> = [
  { view: { at: 'home' }, open: 1, title: 'This is all of ShuffleNet V2', text: 'A photo goes in on the left and the answer comes out on the right. In between are 16 units in three stages. One stage is drawn wide. Each small picture is one channel: the bluer, the stronger.' },
  { view: { at: 'conv', row: 0, color: 0 }, open: 1, title: 'It starts small', text: 'Filters of 3 by 3 slide over the photo and make 24 channels. Max pooling then halves the width and height. This network is built for phones, so everything stays small.' },
  { view: { at: 'unit', stage: 1, unit: 2, row: 1, tab: 'split' }, open: 1, title: 'Split: half of it rests', text: 'A unit cuts its channels in two halves. The first half passes untouched, along the grey lines. Only the second half, on the orange lines, is worked on. That saves a lot of sums.' },
  { view: { at: 'unit', stage: 1, unit: 2, row: 1, tab: 'work' }, open: 1, title: 'Work: three cheap layers', text: 'A 1×1 layer mixes channels at one spot. A 3×3 layer looks at the neighbours, but each channel on its own. Another 1×1 layer mixes again. The real sums run from left to right.' },
  { view: { at: 'unit', stage: 1, unit: 2, row: 1, tab: 'shuffle' }, open: 1, title: 'Join and shuffle', text: 'Both halves are put next to each other. Then they are shuffled like two half decks of cards: one from the left, one from the right. So the next working half gets some of both.' },
  { view: { at: 'home', show: [1, 1, 1] }, open: 1, title: 'Follow one channel', text: 'The bold line is one real channel. Unit 2 makes it, units 3 and 4 only move it, and unit 5 reads it. Its picture stays exactly the same on the way. Point at any picture to follow its channel.' },
  { view: { at: 'unit', stage: 1, unit: 0, row: 1, tab: 'split' }, open: 1, title: 'The first unit is different', text: 'At the start of a stage nothing rests. Two branches both read every channel, make the maps half as wide and high, and together give twice as many channels, or more.' },
  { view: { at: 'unit', stage: 1, unit: 2, row: 1, tab: 'reach' }, open: 1, title: 'Why shuffle at all?', text: 'Without it the two halves would never meet inside a stage. With it, news from one channel spreads to nearly all others in a few units. Move the slider to start from another channel.' },
  { view: { at: 'unit', stage: 1, unit: 2, row: 1, tab: 'skip' }, cut: { stage: 1, unit: 2 }, open: 1, left: true, title: 'Leave out one shuffle', text: 'PyTorch ran the trained network again without the shuffle of unit 3. No weight changed, only the order. The answer is lost, because every later layer now finds the wrong channel at almost every place.' },
  { view: { at: 'class', index: 0 }, open: 2, left: true, title: 'From channels to an answer', text: 'A last 1×1 layer makes 1,024 maps. Each is averaged to one number. Every class weighs these numbers, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('shufflenet-v2/model');
  return model.pack ? <ShuffleNet model={model.pack} /> : <>{model.gate}</>;
}

function PhotoCanvas({ pixels, size }: { pixels: Float32Array; size: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(224, 224);
    for (let i = 0; i < 224 * 224; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels]);
  return <canvas ref={ref} width={224} height={224} style={{ width: size }} aria-hidden="true" />;
}
function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`shufflenet-v2/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

function ShuffleNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`shufflenet-v2/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(1);
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="ShuffleNet V2 Explainer"
      tagline="See half of the channels rest, and all of them change places"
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
          <div className="sh-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="sh-cut" role="status">
            {cut ? (
              <>
                <span>
                  {stageName(cut.stage)} runs without {cut.unit === 'all' ? 'any shuffle' : <>the shuffle of unit {cut.unit + 1}</>}
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                  Shuffle again
                </button>
              </>
            ) : (
              <span className="xp-muted">Point at a picture to follow its channel. Click it to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, cut, setCut }} /> : gate}
    </NetPage>
  );
}

const ALL = Array.from({ length: ROWS }, (_, r) => r);
const KEPT = 'var(--sh-kept)';
const WORK = 'var(--sh-work)';

/** Lines from every place on the left to every place on the right. */
const Fan = memo(function Fan({ x1, x2, from, to, row, off }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});

/** The lines of one unit: the untouched half, the box where the other half is worked on, and the crossing after the join. */
const UnitWires = memo(function UnitWires({ from, to, unit, wide, faint, skip, path }: { from: Col; to: Col; unit: number; wide: boolean; faint: boolean; skip: boolean; path: Path | null }) {
  const g = gap(from, to);
  const first = unit === 0;
  const width = wide ? 1.8 : 1;
  const at = path ? unit - path.born : 0;
  /** Joined rows whose lines are part of the followed channel. */
  const made = path && at === 0 ? rowBefore(path.rows[0]) : null;
  const carried = path && at > 0 && at < path.rows.length ? path.rows[at - 1] : null;
  const read = path && path.read === unit ? path.rows.at(-1)! : null;
  const state = (on: boolean) => (on ? 'on' : path || faint ? 'off' : 'idle') as 'on' | 'off' | 'idle';
  const box = (top: number, bottom: number, on: boolean) => {
    const w = g.right - g.left;
    return (
      <g className="sh-box" data-off={(faint || (path && !on)) || undefined}>
        <rect x={g.left} y={rowY(top)} width={w} height={rowY(bottom) + S - rowY(top)} rx={wide ? 5 : 2} />
        {wide && [0, 1, 2].map((i) => (first && top === 0 && i === 0 ? null : <rect key={i} data-bar="" x={g.left + (w * (i * 2 + 1)) / 7} y={rowY(top) + 6} width={w / 7} height={rowY(bottom) + S - rowY(top) - 12} rx={1.5} />))}
      </g>
    );
  };
  const line = (d: string, color: string, on: boolean, key: string) => <Wire key={key} d={d} color={color} state={state(on)} width={on ? (wide ? 4 : 2.5) : width} />;
  const reads = read !== null;
  return (
    <g>
      {ALL.map((r) => {
        const works = first || r >= HALF;
        const color = works ? WORK : KEPT;
        const out = `${works ? `M${g.right} ${midY(r)}H${g.join}` : `M${g.a} ${midY(r)}H${g.join}`}${cross(g, r, skip).replace('M', 'L')}`;
        return (
          <g key={r}>
            {first
              ? [0, HALF].map((b) => line(curve(g.a, midY(r), g.left, midY(b + (r * (HALF - 1)) / (ROWS - 1))), WORK, false, `in${b}`))
              : r >= HALF && line(`M${g.a} ${midY(r)}H${g.left}`, WORK, read === r, 'in')}
            <g className={skip ? 'sh-skip' : undefined}>{line(out, color, made === r || carried === r, 'out')}</g>
          </g>
        );
      })}
      {first && box(0, HALF - 1, made !== null && made < HALF)}
      {box(HALF, ROWS - 1, reads || (made !== null && made >= HALF))}
    </g>
  );
});

/** Eight channels of one unit in one thin picture. It shows the middle strip of each map. */
const Strip = memo(function Strip({ maps, side, w, limit }: { maps: Float32Array[]; side: number; w: number; limit: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { dark } = useTheme();
  useEffect(() => {
    const cv = ref.current!;
    const k = 2;
    cv.width = Math.round(w * k);
    cv.height = (BOTTOM - TOP) * k;
    const g = cv.getContext('2d')!;
    g.imageSmoothingEnabled = false;
    const one = document.createElement('canvas');
    one.width = one.height = side;
    const og = one.getContext('2d')!;
    const im = og.createImageData(side, side);
    maps.forEach((m, r) => {
      for (let i = 0; i < m.length; i++) im.data.set([...colorOf(m[i] / limit, 'signed', dark), 255], i * 4);
      og.putImageData(im, 0, 0);
      const part = (side * w) / S;
      g.drawImage(one, (side - part) / 2, 0, part, side, 0, r * GAP * k, w * k, S * k);
    });
  }, [maps, side, w, limit, dark]);
  return <canvas ref={ref} style={{ position: 'absolute', inset: 0, width: w, height: BOTTOM - TOP }} aria-hidden="true" />;
});

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const step = Math.max(1, Math.floor(maps.reduce((t, m) => t + m.length, 0) / 20000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) if (m[i]) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.97)] || 1;
}

function Scale({ x, w, limit }: { x: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [0, 0.25, 0.5, 0.75, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={700} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="sh-scale">
        <span>0</span>
        <span>{num(limit, 1)}</span>
      </div>
    </At>
  );
}

/** What happens to the followed channel, in words. */
function story(m: ModelMeta, stage: number, path: Path) {
  const s = m.stages[stage];
  const places = path.rows.map((r, i) => m.places[stage][path.born + 1 + i][r]);
  const pass = path.rows.length - 1;
  const [a, b] = [path.born + 2, path.born + 1 + pass];
  const next = stage < 2 ? `the first unit of ${stageName(stage + 1)}` : 'conv5';
  return (
    <>
      <b>
        {stageName(stage)}, place {places.join(' → ')}
      </b>{' '}
      of {s.channels}. Unit {path.born + 1} makes this channel.{' '}
      {pass === 1 && `Unit ${a} moves it without a change. `}
      {pass > 1 && `Units ${a}${pass === 2 ? ' and ' : ' to '}${b} move it without a change. `}
      {path.read === null ? `At the end of the stage ${next} reads it.` : `Unit ${path.read + 1} reads it to make ${s.channels / 2} new channels.`}
    </>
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
  cut: Cut;
  setCut: (c: Cut) => void;
}
const inputY = (c: number) => midY(1 + c * 2.2) - 20;

function Board({ model, photo, net, view, setView, open, setOpen, cut, setCut }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const conv = view.at === 'conv' ? view : null;
  const unit = view.at === 'unit' ? view : null;
  const making = !!conv;
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const at = useMemo(() => layout(m.stages.map((s) => s.units), open, making), [m, open, making]);

  // Opening a stage with the keyboard keeps the focus on the same picture.
  const focusOn = useRef<string | null>(null);
  useEffect(() => {
    if (focusOn.current) document.querySelector<HTMLElement>(`[data-cell="${focusOn.current}"] button`)?.focus({ preventScroll: true });
    focusOn.current = null;
  }, [open]);
  const openStage = (k: number, u?: number, row = 0) => {
    if (u !== undefined) focusOn.current = `${k}.${u}.${row}`;
    setOver(null);
    setOpen(k);
    setView({ at: 'home' });
  };
  /** A unit's card. The work is only there for channels that were worked on, so that tab moves to the neighbour. */
  const openUnit = (stage: number, u: number, row: number, tab: Tab) => {
    // A card can only skip its own shuffle, so opening another one shuffles everywhere again.
    if (cut && (cut.stage !== stage || (cut.unit !== 'all' && cut.unit !== u))) setCut(null);
    setView({ at: 'unit', stage, unit: u, row: tab === 'work' && u > 0 && row % 2 === 0 ? row + 1 : row, tab });
  };

  const limits = useMemo(() => ({ conv: strong(net.conv), stages: net.stages.map((s) => strong(s.flatMap((u) => u.out))), last: strong(net.last.map((l) => l.map)), mean: maxAbs(net.last.map((l) => l.mean)), part: Math.max(...net.parts.flat().map(maxAbs)) * 0.7 }), [net]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);

  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  /** The followed channel: under the pointer, or shown by the tour. */
  const spot: Spot | null = home ? (over?.includes('.') ? (over.split('.').map(Number) as Spot) : over ? null : (view.show ?? null)) : null;
  const path = spot && follow(m.stages[spot[0]].units, spot[1], spot[2]);
  const onPath = (k: number, u: number, r: number) => !!path && spot![0] === k && path.rows[u - path.born] === r;
  const wholeStage = unit && (unit.tab === 'reach' || unit.tab === 'skip');

  const seen = (k: number, u: number) => home || (!!unit && (unit.stage === k ? wholeStage || u === unit.unit || u === unit.unit - 1 : unit.unit === 0 && k === unit.stage - 1 && u === m.stages[k].units - 1)) || (view.at === 'last' && k === 2 && u === m.stages[2].units - 1);
  const seenFirst = (col: 'input' | 'conv' | 'pool', row = 0) => {
    if (home) return true;
    if (conv) return col === 'input' || (col === 'conv' && row === conv.row);
    if (view.at === 'pool') return col !== 'input' && row === view.row;
    return col === 'pool' && !!unit && unit.stage === 0 && unit.unit === 0;
  };
  const seenLast = home || view.at === 'class' || view.at === 'last';
  const seenOut = home || view.at === 'class' || unit?.tab === 'skip';

  // On a screen that shows only part of the board, bring the open stage into view. Cards do this for themselves.
  const board = useRef<HTMLSpanElement>(null);
  const show = home ? view.show : undefined;
  const was = useRef(open);
  useEffect(() => {
    const stage = board.current?.closest('.nx-stage');
    const moved = was.current !== open || !!show;
    was.current = open;
    if (!home || !moved || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    const first = at.stages[open][show ? show[1] : 0];
    stage.scrollTo({ left: ((first.x - 60) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open, show]); // eslint-disable-line react-hooks/exhaustive-deps

  const { classes } = photo.meta;
  const run = cut ? (cut.unit === 'all' ? photo.meta.off.stage[cut.stage] : photo.meta.off.one[cut.stage][cut.unit]) : null;
  const probs = run ? run.probs : photo.meta.probs;
  const cardX = (k: number, u: number) => {
    const right = at.stages[k][u].x + at.stages[k][u].w + 20;
    const left = at.before(k, u).x - 20 - UNIT_CARD;
    // Without a shuffle the answers matter most, so that card never covers them.
    if (unit?.tab === 'skip') return Math.min(right, OUT_X - 6 - UNIT_CARD);
    return right + UNIT_CARD < OUT_X - 6 ? right : left >= 6 ? left : right + UNIT_CARD < W ? right : 6;
  };
  const lastOut = at.stages[2].at(-1)!;
  const meanY = (r: number) => midY(r) - 9;

  return (
    <Stage width={W} height={H} label="ShuffleNet V2, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        {!conv && <Fan x1={INPUT_X + 40} x2={at.conv} from={[0, 1, 2].map((c) => inputY(c) + 20)} to={ALL.map(midY)} row={overRow('conv')} off={!home || !!path} />}
        {conv &&
          [0, 1, 2].map((c) => (
            <g key={c}>
              <Wire d={`M${INPUT_X + 40} ${inputY(c) + 20}H170`} state="on" flow />
              <Wire d={curve(214, inputY(c) + 20, 296, midY(conv.row))} state="on" flow />
            </g>
          ))}
        {conv && <Wire d={`M318 ${midY(conv.row)}H${at.conv}`} state="on" flow />}
        {ALL.map((r) => (
          <Wire key={r} d={`M${at.conv + S} ${midY(r)}H${at.pool}`} state={(view.at === 'pool' && view.row === r) || overRow('pool') === r ? 'on' : home && !path ? 'idle' : 'off'} />
        ))}
        {m.stages.map((s, k) =>
          Array.from({ length: s.units }, (_, u) => (
            <UnitWires
              key={`${k}.${u}`}
              from={at.before(k, u)}
              to={at.stages[k][u]}
              unit={u}
              wide={k === open}
              faint={(!home && !(unit?.stage === k && (wholeStage || unit.unit === u))) || (!!path && spot![0] !== k)}
              skip={!!cut && cut.stage === k && (cut.unit === 'all' || cut.unit === u)}
              path={path && spot![0] === k ? path : null}
            />
          )),
        )}
        <Fan x1={lastOut.x + lastOut.w} x2={LAST_X} from={ALL.map(midY)} to={ALL.map(midY)} row={view.at === 'last' ? view.row : overRow('last')} off={!home || !!path} />
        {ALL.map((r) => (
          <Wire key={r} d={`M${LAST_X + 36} ${midY(r)}H${MEAN_X}`} state={view.at === 'last' && view.row === r ? 'on' : (home && !path) || view.at === 'class' ? 'idle' : 'off'} />
        ))}
        <Fan x1={MEAN_X + 18} x2={OUT_X} from={ALL.map(midY)} to={classes.map((_, j) => answerY(j) + 14)} row={view.at === 'class' ? view.index : overRow('out')} off={!home || !!path} />
      </Wires>

      <span ref={board} className="sh-mark" hidden />
      <Label x={INPUT_X + 24} y={inputY(0) - 44} w={90} name="photo" size="(224, 224, 3)" strong={!!conv} dim={!seenFirst('input')} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={40} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!seenFirst('input')} active={conv?.color === c} onOpen={conv ? () => setView({ ...conv, color: c }) : undefined} />
          <Label x={INPUT_X + 20} y={inputY(c) + 43} w={60} name={name} dim={!seenFirst('input')} />
        </div>
      ))}
      {conv && (
        <>
          <Label x={192} y={inputY(0) - 44} name="in between" size="(112, 112, 3)" strong />
          {net.parts[conv.row].map((map, c) => (
            <Neuron key={c} x={172} y={inputY(c)} size={40} data={map} rows={112} cols={112} limit={limits.part} label={`Result for ${['red', 'green', 'blue'][c]}`} active={conv.color === c} onOpen={() => setView({ ...conv, color: c })} />
          ))}
          <At x={296} y={midY(conv.row) - 11}>
            <span className="sh-dot">+</span>
          </At>
          <Note x={96} y={BOTTOM + 44} w={210} align="center">
            Add up the three results, then rescale and cut off below 0. Click one to see its sum.
          </Note>
        </>
      )}

      {(
        [
          ['conv', 'conv1', net.conv, 112, at.conv],
          ['pool', 'pool', net.pool, 56, at.pool],
        ] as const
      ).map(([col, name, maps, side, x]) => (
        <div key={col}>
          <Label x={x + S / 2} y={BOTTOM + 5} w={84} name={name} size={`(${side}, ${side}, 24)`} strong={view.at === col} dim={!ALL.some((r) => seenFirst(col, r))} />
          {maps.map((map, r) => (
            <Neuron
              key={r}
              x={x}
              y={rowY(r)}
              size={S}
              data={map}
              rows={side}
              cols={side}
              limit={limits.conv}
              label={`${name}, channel ${m.filters[r]}`}
              dim={!seenFirst(col, r)}
              active={view.at === col && view.row === r}
              onOver={hover(`${col}:${r}`)}
              onOpen={() => setView(col === 'conv' ? { at: 'conv', row: r, color: 0 } : { at: 'pool', row: r })}
            />
          ))}
        </div>
      ))}

      {m.stages.map((s, k) => {
        const cols = at.stages[k];
        const wide = k === open;
        const mine = unit?.stage === k;
        const left = at.before(k, 0);
        return (
          <div key={k}>
            <Label x={(left.x + left.w + cols.at(-1)!.x + cols.at(-1)!.w) / 2} y={6} w={wide ? 300 : 100} name={stageName(k)} size={wide ? `${s.units} units, ${s.channels} channels of ${s.side} × ${s.side}` : `${s.units} units`} strong={wide} dim={!home && !mine} onClick={() => openStage(k)} />
            {cols.map((c, u) => {
              const maps = net.stages[k][u].out;
              const name = `${stageName(k)}, unit ${u + 1}`;
              if (!wide)
                return (
                  <At key={u} x={c.x} y={TOP} w={c.w} h={BOTTOM - TOP} dim={!seen(k, u)}>
                    <Strip maps={maps} side={s.side} w={c.w} limit={limits.stages[k]} />
                    {/* A button per row too, so the arrow keys can walk through in a straight line. */}
                    {ALL.map((r) => (
                      <button
                        key={r}
                        type="button"
                        data-nav=""
                        data-path={onPath(k, u, r) || undefined}
                        tabIndex={-1}
                        className="sh-cell"
                        style={{ top: r * GAP, height: S }}
                        aria-label={`${name}, place ${m.places[k][u + 1][r]}. Open ${stageName(k)}`}
                        title={name}
                        onClick={() => openStage(k, u, r)}
                        onPointerEnter={() => setOver(`${k}.${u}.${r}`)}
                        onPointerLeave={() => setOver(null)}
                        onFocus={() => setOver(`${k}.${u}.${r}`)}
                        onBlur={() => setOver(null)}
                      />
                    ))}
                  </At>
                );
              const g = gap(at.before(k, u), c);
              return (
                <div key={u}>
                  {ALL.map((r) => (
                    <div key={r} data-cell={`${k}.${u}.${r}`} data-path={onPath(k, u, r) || undefined} className="sh-wide">
                      <Neuron
                        x={c.x}
                        y={rowY(r) + (S - c.w) / 2}
                        size={c.w}
                        data={maps[r]}
                        rows={s.side}
                        cols={s.side}
                        limit={limits.stages[k]}
                        label={`${name}, place ${m.places[k][u + 1][r]} of ${s.channels}${u > 0 && r % 2 === 0 ? ', untouched' : ', new'}`}
                        dim={!seen(k, u)}
                        active={!!unit && mine && unit.unit === u && unit.row === r && !wholeStage}
                        onOver={hover(`${k}.${u}.${r}`)}
                        onOpen={() => openUnit(k, u, r, u > 0 && r % 2 === 0 ? 'shuffle' : 'work')}
                      />
                    </div>
                  ))}
                  {(u === 0 ? [0, HALF] : [HALF]).map((b) => (
                    <At key={b} x={g.left} y={rowY(b)} w={g.right - g.left} h={(HALF - 1) * GAP + S}>
                      <button type="button" data-nav="" tabIndex={-1} className="sh-boxbtn" aria-label={`${name}: the work, ${b === 0 ? '3×3 and 1×1' : '1×1, 3×3 and 1×1'}`} title={b === 0 ? '3×3, 1×1' : '1×1, 3×3, 1×1'} onClick={() => openUnit(k, u, rowAfter(b), 'work')} />
                    </At>
                  ))}
                  <At x={g.a} y={BOTTOM + 5} w={c.x + c.w - g.a} dim={!seen(k, u) || (!!unit && !wholeStage && unit.unit !== u)} className="sh-unit">
                    <button type="button" data-nav="" tabIndex={-1} aria-label={`${name}: what it does`} onClick={() => openUnit(k, u, 1, 'split')}>
                      unit {u + 1}
                    </button>
                  </At>
                </div>
              );
            })}
          </div>
        );
      })}

      <Label x={LAST_X + 18} y={BOTTOM + 5} w={70} name="conv5" size="(7, 7, 1024)" strong={view.at === 'last'} dim={!seenLast} />
      <Label x={MEAN_X + 14} y={TOP - 40} w={60} name="average" size="(1024)" strong={view.at === 'class'} dim={!seenLast} />
      {net.last.map((l, r) => (
        <div key={r}>
          <Neuron x={LAST_X} y={rowY(r) + 3} size={36} data={l.map} rows={7} cols={7} limit={limits.last} label={`conv5, channel ${m.last[r]}`} dim={!seenLast || (view.at === 'last' && view.row !== r)} active={view.at === 'last' && view.row === r} onOver={hover(`last:${r}`)} onOpen={() => setView({ at: 'last', row: r })} />
          <Neuron x={MEAN_X} y={meanY(r)} size={18} data={[l.mean]} rows={1} cols={1} limit={limits.mean} label={`Average of channel ${m.last[r]}: ${num(l.mean)}`} dim={!seenLast || (view.at === 'last' && view.row !== r)} />
        </div>
      ))}

      <Label x={OUT_X + 54} y={TOP - 40} w={90} name="answer" size="(1000)" strong={view.at === 'class'} dim={!seenOut} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 5} y={answerY(j)} w={W - OUT_X - 9} dim={!seenOut}>
          <button type="button" data-nav="" tabIndex={-1} className="sh-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} aria-label={`${m.names[c]}, ${share(probs[j])}`}>
            <span>
              {m.names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{share(probs[j])}</span>}
            </span>
            <i style={{ width: 104, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== classes[0] && (
        <At x={OUT_X + 5} y={answerY(10)} w={W - OUT_X - 9} className="sh-now">
          Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}

      {home && (
        <>
          <Scale x={at.conv} w={100} limit={limits.conv} />
          <Scale x={1240} w={106} limit={limits.stages[open]} />
          <At x={250} y={BOTTOM + 40} w={880} className="sh-story">
            {path ? (
              <p>{story(m, spot![0], path)}</p>
            ) : (
              <p>
                <svg width="26" height="10" aria-hidden="true">
                  <path d="M0 5H26" stroke={KEPT} strokeWidth="3" />
                </svg>{' '}
                passes untouched{' '}
                <svg width="26" height="10" aria-hidden="true">
                  <path d="M0 5H26" stroke={WORK} strokeWidth="3" />
                </svg>{' '}
                is worked on. The boxes are the work: 1×1, 3×3, 1×1. After each unit the lines cross: that is the shuffle. Eight channels per column are drawn, chosen so that every line is a real path.
              </p>
            )}
          </At>
        </>
      )}

      {conv && <ConvCard x={at.pool + S + 24} y={Math.min(230, Math.max(90, midY(conv.row) - 160))} net={net} row={conv.row} filter={m.filters[conv.row]} color={conv.color} onClose={back} />}
      {view.at === 'pool' && <PoolCard x={at.pool + S + 24} y={Math.min(330, rowY(view.row))} net={{ relu: net.conv, pool: net.pool } as unknown as FirstNet} row={view.row} onClose={back} />}
      {unit && (
        <UnitCard
          x={cardX(unit.stage, unit.unit)}
          y={66}
          {...{ model, photo, net, cut }}
          stage={unit.stage}
          unit={unit.unit}
          row={unit.row}
          tab={unit.tab}
          onTab={(tab) => openUnit(unit.stage, unit.unit, unit.row, tab)}
          onCut={setCut}
          onClose={back}
        />
      )}
      {view.at === 'last' && <LastCard x={lastOut.x - 590} y={Math.min(270, Math.max(80, midY(view.row) - 180))} net={net} model={model} row={view.row} onClose={back} />}
      {view.at === 'class' && <ClassCard x={LAST_X - 530} y={70} model={model} photo={photo} index={view.index} cut={!!cut} onClose={back} />}
    </Stage>
  );
}

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { sizes, stages } = model.meta;
  return (
    <>
      <h2>What is ShuffleNet V2?</h2>
      {photo && (
        <div className="sh-photo-big">
          <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
          <p className="xp-source">Photo: {credit}</p>
        </div>
      )}
      <p>
        ShuffleNet V2 is a small network that names what is in a picture. It is made for phones and other devices with little power. Its trick is
        to work on only half of the channels at a time, and to change the order of the channels after every unit. Ningning Ma, Xiangyu Zhang,
        Hai-Tao Zheng and Jian Sun presented it in 2018.
      </p>
      <h2>What changed from version 1</h2>
      <p>
        The first ShuffleNet made its 1×1 layers cheap by cutting them into groups. Each group only read its own channels, and the shuffle came
        between the layers so that groups could exchange something. Version 2 drops the groups. It splits the channels once, lets one half
        pass, and gives the other half normal 1×1 layers. The halves are then joined, not added, and shuffled.
      </p>
      <p>
        The authors measured real speed, not only the number of sums. They found that many groups, many small branches and adding maps
        together all cost time that a count of sums does not show. The split avoids these costs.
      </p>
      <h2>Why cheap layers still need channels to meet</h2>
      <p>
        The 3×3 layers here are depthwise: every channel has its own filter and sees no other channel. The 1×1 layers do mix, but only inside the
        working half. If the order never changed, the same half would rest in every unit of a stage, and its channels would learn nothing from
        the others. The shuffle costs no weights and no sums. It only moves numbers in memory, and it makes the halves meet.
      </p>
      <p>
        One channel is an exception. The shuffle always sends place 0 back to place 0, so inside a stage that channel is never worked on. It
        meets the others in the next stage, where the first unit reads everything. The top row of the picture shows it.
      </p>
      <h2>Three stages</h2>
      <p>
        The stages have {stages.map((s) => s.units).join(', ').replace(/, (\d+)$/, ' and $1')} units and {stages.map((s) => s.channels).join(', ').replace(/, (\d+)$/, ' and $1')} channels. Their names start at 2, as in
        the paper, because conv1 and the pooling count as the first stage. The first unit of each stage halves the width and height of the maps.
      </p>
      <h2>Skipping a shuffle</h2>
      <p>
        On this page you can leave out a shuffle and see the real new answer. It nearly always breaks the network. That is no surprise: it was
        trained with shuffles, so every later weight expects its channel at a fixed place. The test shows that the network depends on the order.
        It does not show how good a network would be that was trained without shuffles from the start.
      </p>
      <h2>Four sizes</h2>
      <div className="sh-scroll">
        <table className="sh-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Channels per stage</th>
              <th scope="col">Weights</th>
              <th scope="col">Sums for one photo</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s.name}>
                <th scope="row">{s.name}×</th>
                <td>{s.channels.join(', ')}</td>
                <td>{(s.params / 1e6).toFixed(1)} million</td>
                <td>{Math.round(s.ops * 1000)} million</td>
                <td>{s.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        The size on this page is 1.0×. “Sums” counts one multiplication with its addition. “Right first time” is the share of ImageNet validation photos
        where the best guess was correct. Both are as published with torchvision's weights. The two larger sizes were trained with a newer recipe, so not all of their lead comes from size.
      </p>
      <h2>Related networks</h2>
      <p>
        <a href="/mobilenet-v2/">MobileNet V2</a> also builds on depthwise 3×3 layers, but it widens the channels inside each block and adds a
        shortcut. <a href="/resnet/">ResNet</a> adds its shortcut to all channels too. In ShuffleNet V2 the resting half is the shortcut: it is
        carried along and joined, not added.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Point at a picture to follow its channel through the units. Click a picture, a box or a unit name to see the sums.
        Click the name of a thin stage to open it wide. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter
        the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" />. In the full picture every channel has passed
        ReLU, so there is no red.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's ShuffleNet V2 1.0× with its ImageNet weights. Your browser calculates conv1 and the pooling. The units, the
        sums in the cards and every run without a shuffle were saved from PyTorch. So you can explore these five photos, but not add your own.
        The model is not always right: its best guess is wrong for the rocket and the flower.
      </p>
    </>
  );
}
