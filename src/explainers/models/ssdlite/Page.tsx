import { useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Card, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { pct, usePack } from '../../ui';
import { finish, place, type Candidate, type Limits } from '../ssd/boxes';
import { ColumnCard } from '../ssd/Cards';
import { Outputs } from '../ssd/levels';
import { CARD, COL_S, ColumnFan, Doubles, LimitControls, MapColumn, Photo, Photos, RESULT_X, ResultWires, Results, colMid, fitIn, rowsOf, strong, tileLeft, tileMiddle, whole, type CandidateTab, type Column } from '../ssd/parts';
import { Reading } from './Article';
import { AnswerCard, BillCard, MapCard, StepCard, type StepTab } from './Cards';
import { buildLite, middleOnly, type LiteMeta, type LitePhoto } from './data';
import './ssdlite.css';

type View =
  | { at: 'home' }
  | { at: 'col'; col: number; row: number }
  | { at: 'map'; level: number; row: number }
  | { at: 'step'; level: number; row: number; tab: StepTab }
  | { at: 'box'; anchor: number; label: number; tab: CandidateTab }
  | { at: 'best'; tab: CandidateTab }
  | { at: 'doubles'; label: number }
  | { at: 'bill' };

const TOUR: Array<TourStep & { view: View; alone?: boolean }> = [
  { view: { at: 'home' }, title: 'This is all of SSDlite', text: 'It does the same job as SSD: one look at a photo, six map sizes, preset boxes, and out come boxes with names. But it is built to run on a phone. This page is about how it gets so cheap.' },
  { view: { at: 'col', col: 2, row: 3 }, title: 'A phone network in front', text: 'SSD starts with VGG-16, which is slow. SSDlite starts with MobileNet V3, a small network made for phones. It already finds good patterns with far fewer multiplications.' },
  { view: { at: 'map', level: 2, row: 1 }, title: 'Six map sizes again', text: 'Just like SSD, it uses six maps from fine to coarse, from 20 × 20 cells down to a single cell. Even the extra maps at the end are made in small, cheap steps.' },
  { view: { at: 'step', level: 1, row: 1, tab: 'filter' }, title: 'Step 1: filter each map alone', text: 'SSD’s filters look around and mix all maps at once. SSDlite splits this. First, each map gets its own small filter. The lines run straight: nothing mixes yet.' },
  { view: { at: 'step', level: 1, row: 1, tab: 'mix' }, title: 'Step 2: mix at one spot', text: 'Then a 1×1 filter adds up all filtered maps at one cell, each with its own weight. The result is one class score or one box move. Now the lines do cross over.' },
  { view: { at: 'step', level: 1, row: 1, tab: 'cost' }, title: 'Count the saving', text: 'Two small steps instead of one big one: on this map that makes finding almost 9 times cheaper. The third row shows what SSD spends on its map with the same number.' },
  { view: { at: 'bill' }, left: true, title: 'The whole bill', text: 'All in all, SSD needs about 60 times as many multiplications and 10 times as many weights. SSDlite gives up some quality for this: 21.3 points instead of 25.1.' },
  { view: { at: 'best', tab: 'score' }, left: true, title: 'The rest is plain SSD', text: 'Scores become shares with softmax, with “background” as one of the classes. The box is moved and stretched with four numbers, and doubles are removed.' },
  { view: { at: 'step', level: 1, row: 1, tab: 'filter' }, alone: true, title: 'Take the neighbours away', text: 'PyTorch ran it again with only the middle weight of each step 1 filter. In the coffee photo the cup is still found, but with a lower score, and most weak guesses vanish. Try the other photos.' },
  { view: { at: 'home' }, left: true, title: 'Now try it', text: 'Point at an answer to see its map and cell. Pick the temple or the flower: neither is a thing SSDlite knows, and with a limit of 30% it rightly says nothing.' },
];

export default function Page() {
  const model = usePack<LiteMeta>('ssdlite/model');
  return model.pack ? <SsdLite model={model.pack} /> : <>{model.gate}</>;
}

function SsdLite({ model }: { model: Pack<LiteMeta> }) {
  const m = model.meta;
  // The page keeps boxes from 1% up. torchvision's own limit of 0.1% would let nearly every box through.
  const own: Limits = { score: m.limits.score, iou: m.limits.iou };
  const [id, setId] = useState(m.photos[0].id);
  const { pack, gate } = usePack<LitePhoto>(`ssdlite/${id}`);
  const last = useRef<{ pack: Pack<LitePhoto>; id: string } | null>(null);
  if (pack) last.current = { pack, id };
  const photo = last.current;
  const [limits, setLimits] = useState<Limits>({ score: 0.3, iou: own.iou });
  const [view, setView] = useState<View>({ at: 'home' });
  const [alone, setAlone] = useState(false);
  return (
    <NetPage
      title="SSDlite Explainer"
      tagline="See how two small steps let a phone find things"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setAlone(t?.alone ?? false);
      }}
      controls={
        <>
          <Photos
            photos={m.photos}
            value={id}
            onChange={(v) => {
              setId(v);
              setView((w) => (w.at === 'box' ? { at: 'home' } : w));
            }}
          />
          <LimitControls limits={limits} own={own} min={own.score} reset="Show all" onChange={setLimits} />
          <div className="sd-status" role="status">
            {alone && (
              <>
                <span>
                  Filters see <strong>no neighbours</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setAlone(false)}>
                  Give them back
                </button>
              </>
            )}
          </div>
        </>
      }
      article={<Reading model={model} info={m.photos.find((p) => p.id === id)!} />}
    >
      {photo ? <Board key={photo.id} {...{ model, photo: photo.pack, id: photo.id, limits, view, setView, alone, setAlone }} /> : gate}
    </NetPage>
  );
}

const [W, H] = [1600, 752];
const COLS_X = [200, 256, 312, 368];
const rowY = (k: number) => 138 + k * 105;
const LABEL_X = 446;
const IN_X = 557;
const FILTERED_X = 700;
const SIZES = [46, 36, 27, 20, 16, 11];
const OUT_X = [786, 878] as [number, number];
const OUT = 74;

interface BoardProps {
  model: Pack<LiteMeta>;
  photo: Pack<LitePhoto>;
  id: string;
  limits: Limits;
  view: View;
  setView: (v: View) => void;
  alone: boolean;
  setAlone: (on: boolean) => void;
}
type Part = 'photo' | 'col' | 'map' | 'filtered' | 'scores' | 'moves' | 'all' | 'doubles' | 'final' | 'bill';
function Board({ model, photo, id, limits, view: asked, setView, alone, setAlone }: BoardProps) {
  const m = model.meta;
  const s = useMemo(() => buildLite(model, photo, id), [model, photo, id]);
  const all = alone ? s.alone : s.all;
  const rule = { topk: m.limits.topk, most: m.limits.most, by: 'class' as const };
  const [normal, cut] = useMemo(() => [s.all, s.alone].map((a) => finish(a, limits, rule)), [s, limits]); // eslint-disable-line react-hooks/exhaustive-deps
  const done = alone ? cut : normal;
  const [hover, setHover] = useState<Candidate | null>(null);
  const top = done.kept[0] ?? all[0];
  const view: View = asked.at === 'best' ? { at: 'box', anchor: top.anchor, label: top.label, tab: asked.tab } : asked;
  const home = view.at === 'home';
  const calm = home && !hover;
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const columns = useMemo<Column[]>(
    () =>
      m.columns.map((c, k) => {
        const a = photo.get(`col${k}`);
        return { name: c.name, size: `${c.channels} maps`, drawn: c.drawn, maps: rowsOf(a), rows: a.shape[1], cols: a.shape[2], sums: photo.meta.sums.cols[k] };
      }),
    [m, photo],
  );
  const mapLimits = useMemo(() => s.maps.map(strong), [s]);
  const filteredLimits = useMemo(() => s.filtered.map(strong), [s]);
  const filtered = useMemo(() => (alone ? s.maps.map((ms, k) => ms.map((_, r) => middleOnly(s, k, r))) : s.filtered), [s, alone]);
  const cells = alone ? s.aloneCells : s.cells;
  const opened = view.at === 'box' ? (all.find((c) => c.anchor === view.anchor && c.label === view.label) ?? null) : null;
  const source = hover ? place(m.levels, hover.anchor) : view.at === 'box' ? place(m.levels, view.anchor) : null;
  const open = (c: Pick<Candidate, 'anchor' | 'label'>, tab: CandidateTab = 'score') => setView({ at: 'box', anchor: c.anchor, label: c.label, tab });
  /** The strongest candidate of one map size, or its strongest box if none is a candidate. */
  const bestOf = (k: number) => {
    const c = all.find((o) => o.level === k);
    const t = s.cells[k];
    const a = t.winner[t.score.indexOf(Math.max(...t.score))];
    return c ?? { anchor: a, label: s.bestLabel[a] };
  };
  const lit = (part: Part, k = -1, row = -1): boolean => {
    const row1 = part === 'map' || part === 'filtered' || part === 'scores' || part === 'moves';
    if (hover) return part === 'final' || part === 'all' || (row1 && (k < 0 || k === source!.level));
    const mine = (level: number) => k < 0 || k === level;
    switch (view.at) {
      case 'home':
        return true;
      case 'col':
        return (part === 'col' && (k === view.col || k === view.col - 1) && (k !== view.col || row < 0 || row === view.row)) || (part === 'photo' && view.col === 0);
      case 'map':
        return (part === 'map' && (mine(view.level) || (view.level > 1 && k === view.level - 1))) || (part === 'col' && view.level < 2 && k === 3);
      case 'step':
        return (mine(view.level) && ((part === 'map' && view.tab !== 'mix') || part === 'filtered' || (view.tab !== 'filter' && (part === 'scores' || part === 'moves')))) || (alone && (part === 'all' || part === 'final'));
      case 'box':
        return row1 && mine(source!.level) && (part !== 'scores' || view.tab === 'score') && (part !== 'moves' || view.tab === 'move');
      case 'doubles':
        return part === 'all' || part === 'doubles' || part === 'final';
      case 'bill':
        return part === 'bill' || part === 'map' || part === 'filtered' || part === 'scores' || part === 'moves';
      default:
        return true;
    }
  };
  const rowState = (k: number, stage: 'in' | 'filter' | 'mix' | 'out') => {
    if (hover) return source!.level === k ? 'on' : 'off';
    if (home || (view.at === 'bill' && stage !== 'out')) return 'idle';
    if (view.at === 'box') return source!.level === k ? 'on' : 'off';
    if (view.at === 'step' && view.level === k) return (stage === 'filter' && view.tab !== 'mix') || (stage === 'mix' && view.tab !== 'filter') ? 'on' : 'off';
    return 'off';
  };
  const say = (f: typeof done) => (f.kept.length ? f.kept.slice(0, 3).map((c) => `${m.names[c.label]} ${pct(c.score)}`).join(', ') + (f.kept.length > 3 ? ' and more' : '') : 'nothing');
  const change = `With neighbours: ${say(normal)}. Without: ${say(cut)}. Boxes above 1% go from ${whole(s.all.length)} to ${whole(s.alone.length)}.`;
  const p = fitIn(s.info, 150, 150);
  const spot = (centre: number, k: number, r: number) => ({ x: centre - (r % 2 ? -1 : SIZES[k] + 1), y: rowY(k) - (r < 2 ? SIZES[k] + 1 : -1) });
  const { lite, ssd } = m.cost.whole;
  const strip: Array<[string, number]> = [
    ['SSDlite', lite.backbone.mults + lite.head.mults],
    ['SSD', ssd.backbone.mults + ssd.head.mults],
  ];

  return (
    <Stage width={W} height={H} label="SSDlite, from photo to boxes" onBack={back}>
      <Wires width={W} height={H}>
        {COLS_X.slice(1).map((x, k) => (
          <ColumnFan key={x} x1={COLS_X[k] + COL_S} x2={x} off={!calm} row={view.at === 'col' && view.col === k + 1 ? view.row : null} />
        ))}
        {Array.from({ length: 10 }, (_, r) => (
          <Wire key={r} d={curve(144, 92 + p.h + 122, COLS_X[0], colMid(r))} state={view.at === 'col' && view.col === 0 && view.row === r ? 'on' : calm ? 'idle' : 'off'} />
        ))}
        {[0, 1].map((k) => (
          <Wire key={k} d={curve(COLS_X[3] + COL_S, colMid(4), LABEL_X - 4, rowY(k))} state={calm ? 'idle' : view.at === 'map' && view.level === k ? 'on' : 'off'} width={2} />
        ))}
        {[1, 2, 3, 4].map((k) => (
          <Wire key={k} d={`M${IN_X} ${rowY(k) + SIZES[k] + 3}V${rowY(k + 1) - SIZES[k + 1] - 4}`} state={calm ? 'idle' : view.at === 'map' && view.level === k + 1 ? 'on' : 'off'} width={2} />
        ))}
        {m.levels.map((_, k) => {
          const [a, b] = [IN_X + SIZES[k] + 1, FILTERED_X - SIZES[k] - 1];
          const ys = [0, 1, 2, 3].map((r) => rowY(k) + (r - 1.5) * Math.max(5, SIZES[k] * 0.42));
          return (
            <g key={k}>
              {ys.map((y, r) => (
                <Wire key={r} d={`M${a} ${y}H${b}`} state={rowState(k, 'filter')} width={1.5} />
              ))}
              {ys.flatMap((y, r) => [-24, -8, 8, 24].map((t) => <Wire key={`${r}${t}`} d={curve(FILTERED_X + SIZES[k] + 1, y, OUT_X[0], rowY(k) + t)} state={rowState(k, 'mix')} />))}
              <Wire d={`M${OUT_X[0] + OUT} ${rowY(k)}H${OUT_X[1]}`} state={rowState(k, 'out')} width={2} />
              <Wire d={curve(OUT_X[1] + OUT, rowY(k), tileLeft(s.info), tileMiddle(s.info))} state={rowState(k, 'out')} width={2} />
            </g>
          );
        })}
        <ResultWires info={s.info} on={home || !!hover || view.at === 'doubles'} />
      </Wires>

      <Label x={91} y={40} w={150} name="Photo" size={`${s.info.w} × ${s.info.h}`} dim={!lit('photo')} />
      <At x={16} y={92} dim={!lit('photo')}>
        <Photo info={s.info} w={p.w} h={p.h} label={`The ${id} photo`} />
      </At>
      <At x={16} y={92 + p.h + 14} w={150} className="nx-note" dim={!lit('photo')}>
        SSDlite always reads 320 × 320 pixels, so the photo is squashed to a square
      </At>
      <At x={38} y={92 + p.h + 72} dim={!lit('photo')}>
        <Photo info={s.info} w={106} h={106} label="The photo squashed to a square" />
      </At>

      <Label x={304} y={4} w={220} name="MobileNet V3, made for phones" strong={view.at === 'col'} dim={!home && view.at !== 'col'} />
      {columns.map((c, k) => (
        <MapColumn key={k} x={COLS_X[k]} column={c} dim={(r) => !lit('col', k, r)} active={view.at === 'col' && view.col === k ? view.row : undefined} onOpen={(row) => setView({ at: 'col', col: k, row })} />
      ))}

      <Label x={IN_X - 24} y={4} w={150} name="Six map sizes" size="four maps of each are drawn" strong dim={!lit('map')} />
      <Label x={FILTERED_X} y={4} w={130} name="1. Filter each map" size="one filter per map" strong dim={!lit('filtered')} />
      <Label x={(OUT_X[0] + OUT_X[1] + OUT) / 2} y={4} w={200} name="2. Mix all maps" size="class scores, box moves" strong dim={!lit('scores') && !lit('moves')} />
      {m.levels.map((l, k) => {
        const marked = source?.level === k ? { row: source.row, col: source.col } : undefined;
        return (
          <div key={k}>
            <At x={LABEL_X} y={rowY(k) - 22} w={60} className="sd-size" dim={!lit('map', k)}>
              <b>Map {k + 1}</b>
              {l.rows} × {l.cols}
              <br />
              {l.channels} maps
            </At>
            {s.maps[k].map((d, r) => (
              <Neuron key={r} {...spot(IN_X, k, r)} size={SIZES[k]} data={d} rows={l.rows} cols={l.cols} limit={mapLimits[k]} label={`Map size ${k + 1}, map ${m.used[k][r]}`} dim={!lit('map', k)} active={view.at === 'map' && view.level === k && view.row === r} window={marked} onOpen={() => setView({ at: 'map', level: k, row: r })} />
            ))}
            {filtered[k].map((d, r) => (
              <Neuron key={r} {...spot(FILTERED_X, k, r)} size={SIZES[k]} data={d} rows={l.rows} cols={l.cols} limit={filteredLimits[k]} label={`Map size ${k + 1}, map ${m.used[k][r]} after its own filter`} dim={!lit('filtered', k)} active={view.at === 'step' && view.level === k && view.row === r} window={marked} onOpen={() => setView({ at: 'step', level: k, row: r, tab: 'filter' })} />
            ))}
            <Outputs x={OUT_X} y={rowY(k)} w={OUT} h={OUT} level={l} cells={cells[k]} name={`Map ${k + 1}`} dim={{ scores: !lit('scores', k), moves: !lit('moves', k) }} mark={marked} onScores={() => open(bestOf(k))} onMoves={() => open(bestOf(k), 'move')} />
          </div>
        );
      })}

      <Results info={s.info} names={m.names} all={all} done={done} hover={hover} picked={opened} lowest={m.limits.score} onHover={setHover} onOpen={(c) => open(c)} onDoubles={() => setView({ at: 'doubles', label: top.label })} dim={(q) => !lit(q)} />
      <At x={FINAL_LEFT} y={650} w={312} dim={!lit('bill')}>
        <button type="button" data-nav="" tabIndex={-1} className="sl-strip" data-on={view.at === 'bill' || undefined} onClick={() => setView({ at: 'bill' })}>
          <b>Multiplications for one photo</b>
          {strip.map(([name, v]) => (
            <span key={name} className="sl-line">
              <span>{name}</span>
              <i className="sl-bar" data-real={name === 'SSDlite' || undefined} style={{ transform: `scaleX(${v / strip[1][1]})` }} />
              <span>{(v / 1e9).toFixed(1)} billion</span>
            </span>
          ))}
        </button>
      </At>

      {view.at === 'col' && (
        <ColumnCard x={COLS_X[view.col] + COL_S + 24} column={columns[view.col]} full={[m.columns[view.col].side, m.columns[view.col].side]} row={view.row} onClose={back} title={`MobileNet V3, ${m.columns[view.col].name.toLowerCase()}`} foot={view.col === 0 ? 'The first layer is a normal 3×3 filter over the three colours. That is cheap, because there are only three maps to read.' : 'The last step of this block: a 1×1 filter that mixes all maps at one cell. The blocks of MobileNet V3 save work in the same way as the finding filters of SSDlite.'} />
      )}
      {view.at === 'map' && <MapCard x={IN_X + 64} y={Math.min(300, Math.max(40, rowY(view.level) - 190))} model={model} photo={photo} s={s} level={view.level} row={view.row} onClose={back} />}
      {view.at === 'step' && (
        <StepCard x={view.tab === 'filter' ? FILTERED_X + 62 : OUT_X[1] + OUT + 24} y={Math.min(200, Math.max(40, rowY(view.level) - 200))} {...{ model, photo, s, alone, change }} level={view.level} row={view.row} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} onAlone={setAlone} onClose={back} />
      )}
      {view.at === 'bill' && <BillCard x={RESULT_X - 8} y={84} model={model} onClose={back} />}
      {view.at === 'box' && <AnswerCard x={RESULT_X - 8} y={70} {...{ model, photo, s, alone }} c={view} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} onClose={back} />}
      {view.at === 'doubles' && (
        <Card x={RESULT_X - CARD - 24} y={84} w={CARD} title="Remove the doubles" onClose={back} foot="The same rule as in SSD, only with other limits: torchvision lets boxes of one class overlap by up to 55% here, and by up to 45% in SSD.">
          <Doubles info={s.info} names={m.names} done={done} limits={limits} label={view.label || top.label} onLabel={(label) => setView({ at: 'doubles', label })} />
        </Card>
      )}
    </Stage>
  );
}
const FINAL_LEFT = 1274;
