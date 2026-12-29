import { useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Card, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { pct, usePack } from '../../ui';
import { Reading } from './Article';
import { AnswerCard, ColumnCard, MapCard, PresetCard, toPhoto } from './Cards';
import { finish, place, type Candidate, type Limits } from './boxes';
import { buildSsd, type SsdMeta, type SsdPhoto } from './data';
import { Outputs, Presets } from './levels';
import { CARD, COL_S, ColumnFan, Doubles, LimitControls, MapColumn, Photo, Photos, RESULT_X, ResultWires, Results, colMid, fitIn, rowsOf, strong, tileLeft, tileMiddle, type CandidateTab, type Column } from './parts';

type View =
  | { at: 'home' }
  | { at: 'col'; col: number; row: number }
  | { at: 'map'; level: number; row: number }
  | { at: 'preset'; level: number }
  | { at: 'box'; anchor: number; label: number; tab: CandidateTab }
  /** The best answer, whichever that is. */
  | { at: 'best'; tab: CandidateTab }
  | { at: 'doubles'; label: number };

const TOUR: Array<TourStep & { view: View; out?: number }> = [
  { view: { at: 'home' }, title: 'This is all of SSD', text: 'A photo goes in on the left. On the right it comes out with a box and a name around each thing. The network looks at the photo only once, which is why its name starts with “single shot”.' },
  { view: { at: 'col', col: 1, row: 2 }, title: 'First, find patterns', text: 'The first layers come from VGG-16, a network that was made to name pictures. Its filters turn the photo into maps of edges, colours and textures. Blue is positive.' },
  { view: { at: 'map', level: 1, row: 2 }, title: 'Six maps, from fine to coarse', text: 'SSD keeps shrinking the maps and uses six sizes. Map 1 has 38 × 38 small cells, good for small things. Map 6 is a single cell that sees the whole photo, good for big things.' },
  { view: { at: 'preset', level: 3 }, title: 'Every cell has preset boxes', text: 'Nobody tells the network where to look. So each cell comes with 4 or 6 boxes of fixed shapes. All six maps together have 8,732 of them. Point at the photo to move to another cell.' },
  { view: { at: 'best', tab: 'score' }, left: true, title: 'What is in this box?', text: 'For each preset box the network gives a score to every kind of thing, and one to “background”. Softmax turns the scores into shares. This is the box that won in this photo.' },
  { view: { at: 'best', tab: 'move' }, left: true, title: 'Make the box fit', text: 'A preset box is only a rough guess. Four more numbers shift it and stretch it until it sits around the thing. Watch it move, step by step.' },
  { view: { at: 'home' }, left: true, title: 'Far too many boxes', text: 'The top picture shows every box with a score above 1%. Most are weak, and many sit on the same thing. Your two limits at the top of the page decide what stays.' },
  { view: { at: 'doubles', label: 0 }, title: 'Remove the doubles', text: 'Take the best box. Every weaker box of the same class that overlaps it too much is a double and goes. Then take the next best that is left. Step through it here.' },
  { view: { at: 'map', level: 3, row: 0 }, out: 3, title: 'Leave one map out', text: 'PyTorch ran the end of the network again without the boxes of map 4. In the coffee photo another map still finds the cup, but it is less sure. Try the other maps and photos too.' },
  { view: { at: 'home' }, left: true, title: 'Now try it', text: 'Point at an answer to see the map and the cell it came from. Lower the score limit to see weaker guesses. Some are wrong: SSD calls the temple a boat.' },
];

export default function Page() {
  const model = usePack<SsdMeta>('ssd/model');
  return model.pack ? <Ssd model={model.pack} /> : <>{model.gate}</>;
}

function Ssd({ model }: { model: Pack<SsdMeta> }) {
  const m = model.meta;
  const own: Limits = { score: m.limits.score, iou: m.limits.iou };
  const [id, setId] = useState(m.photos[0].id);
  const { pack, gate } = usePack<SsdPhoto>(`ssd/${id}`);
  const last = useRef<{ pack: Pack<SsdPhoto>; id: string } | null>(null);
  if (pack) last.current = { pack, id };
  const photo = last.current;
  const [limits, setLimits] = useState<Limits>({ score: 0.3, iou: own.iou });
  const [view, setView] = useState<View>({ at: 'home' });
  const [out, setOut] = useState<number | null>(null);
  return (
    <NetPage
      title="SSD Explainer"
      tagline="See how one look at a photo finds things of every size"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setOut(t?.out ?? null);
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
          <LimitControls limits={limits} own={own} min={own.score} onChange={setLimits} />
          <div className="sd-status" role="status">
            {out !== null && (
              <>
                <span>
                  Map {out + 1} is <strong>left out</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setOut(null)}>
                  Put it back
                </button>
              </>
            )}
          </div>
        </>
      }
      article={<Reading model={model} info={m.photos.find((p) => p.id === id)!} />}
    >
      {photo ? <Board key={photo.id} {...{ model, photo: photo.pack, id: photo.id, limits, view, setView, out, setOut }} /> : gate}
    </NetPage>
  );
}

const [W, H] = [1600, 752];
const COLS_X = [200, 256, 312, 368];
const rowY = (k: number) => 138 + k * 105;
const LABEL_X = 446;
const MAPS_X = 510;
const SIZES = [46, 36, 27, 20, 15, 10];
const MINI = 92;
const MINI_X = 640;
const OUT_X = [776, 878] as [number, number];
const OUT = 78;

interface BoardProps {
  model: Pack<SsdMeta>;
  photo: Pack<SsdPhoto>;
  id: string;
  limits: Limits;
  view: View;
  setView: (v: View) => void;
  out: number | null;
  setOut: (k: number | null) => void;
}
function Board({ model, photo, id, limits, view: asked, setView, out, setOut }: BoardProps) {
  const m = model.meta;
  const s = useMemo(() => buildSsd(model, photo, id), [model, photo, id]);
  const rule = { topk: m.limits.topk, most: m.limits.most, by: 'class' as const };
  const all = useMemo(() => (out === null ? s.all : s.all.filter((c) => c.level !== out)), [s, out]);
  const done = useMemo(() => finish(all, limits, rule), [all, limits]); // eslint-disable-line react-hooks/exhaustive-deps
  const before = useMemo(() => finish(s.all, limits, rule), [s, limits]); // eslint-disable-line react-hooks/exhaustive-deps
  const [hover, setHover] = useState<Candidate | null>(null);
  const [cells, setCells] = useState<Array<Cell | null>>(m.levels.map(() => null));
  const top = done.kept[0] ?? all[0];
  const view: View = asked.at === 'best' ? { at: 'box', anchor: top.anchor, label: top.label, tab: asked.tab } : asked;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);

  const columns = useMemo<Column[]>(
    () =>
      m.columns.map((c, k) => {
        const a = photo.get(`col${k}`);
        return { name: c.name, size: `${c.channels} maps`, drawn: c.drawn, maps: rowsOf(a), rows: a.shape[1], cols: a.shape[2], sums: photo.meta.sums.cols[k] };
      }),
    [m, photo],
  );
  const maps = useMemo(() => m.levels.map((_, k) => rowsOf(photo.get(`map${k}`))), [m, photo]);
  const mapLimits = useMemo(() => maps.map(strong), [maps]);

  const opened = view.at === 'box' ? (s.all.find((c) => c.anchor === view.anchor && c.label === view.label) ?? null) : null;
  const source = hover ? place(m.levels, hover.anchor) : view.at === 'box' ? place(m.levels, view.anchor) : null;
  const cellOf = (k: number): Cell => (source?.level === k ? source : (cells[k] ?? { row: Math.floor(m.levels[k].rows / 2), col: Math.floor(m.levels[k].cols / 2) }));
  const open = (c: Pick<Candidate, 'anchor' | 'label'>, tab: CandidateTab = 'score') => setView({ at: 'box', anchor: c.anchor, label: c.label, tab });
  /** The strongest box of one map. */
  const bestOf = (k: number) => {
    const c = s.cells[k];
    const a = c.winner[c.score.indexOf(Math.max(...c.score))];
    return { anchor: a, label: s.bestLabel[a] };
  };

  const lit = (part: 'photo' | 'col' | 'map' | 'preset' | 'scores' | 'moves' | 'all' | 'doubles' | 'final', k = -1, row = -1): boolean => {
    if (hover) return part === 'final' || part === 'all' || ((part === 'map' || part === 'preset' || part === 'scores' || part === 'moves') && (k < 0 || k === source!.level));
    switch (view.at) {
      case 'home':
        return true;
      case 'col':
        return (part === 'col' && (k === view.col - 1 || (k === view.col && (row < 0 || row === view.row)))) || (part === 'photo' && view.col === 0);
      case 'map':
        return (part === 'map' && (k < 0 || k === view.level || k === view.level - 1)) || (part === 'col' && view.level < 2 && k === 3) || (out !== null && (part === 'final' || part === 'all' || part === 'doubles'));
      case 'preset':
        return part === 'preset' && (k < 0 || k === view.level);
      case 'box':
        return (part === 'map' || part === 'preset' || (part === 'scores' && view.tab === 'score') || (part === 'moves' && view.tab === 'move')) && (k < 0 || k === source!.level);
      case 'doubles':
        return part === 'all' || part === 'doubles' || part === 'final';
      default:
        return true;
    }
  };
  const wire = (k: number) => (hover ? (source!.level === k ? 'on' : 'off') : home ? 'idle' : view.at === 'box' && source!.level === k ? 'on' : 'off');
  const change = () => {
    const say = (f: typeof done) => (f.kept.length ? f.kept.slice(0, 3).map((c) => `${m.names[c.label]} ${pct(c.score)}`).join(', ') + (f.kept.length > 3 ? ' and more' : '') : 'nothing');
    const [a, b] = [say(before), say(done)];
    return a === b ? `Without it the answer stays the same: ${a}.` : `With all maps: ${a}. Without this one: ${b}.`;
  };
  const p = fitIn(s.info, 150, 150);

  return (
    <Stage width={W} height={H} label="SSD, from photo to boxes" onBack={back}>
      <Wires width={W} height={H}>
        {COLS_X.slice(1).map((x, k) => (
          <ColumnFan key={x} x1={COLS_X[k] + COL_S} x2={x} off={!home || !!hover} row={view.at === 'col' && view.col === k + 1 ? view.row : null} />
        ))}
        {Array.from({ length: 10 }, (_, r) => (
          <Wire key={r} d={curve(150, 96 + p.h + 122, COLS_X[0], colMid(r))} state={view.at === 'col' && view.col === 0 && view.row === r ? 'on' : home && !hover ? 'idle' : 'off'} />
        ))}
        {[0, 1].map((k) => (
          <Wire key={k} d={curve(COLS_X[3] + COL_S, colMid(4), LABEL_X - 4, rowY(k))} state={home && !hover ? 'idle' : view.at === 'map' && view.level === k ? 'on' : 'off'} width={2} />
        ))}
        {[1, 2, 3, 4].map((k) => (
          <Wire key={k} d={`M${MAPS_X + 47} ${rowY(k) + SIZES[k] + 3}V${rowY(k + 1) - SIZES[k + 1] - 4}`} state={home && !hover ? 'idle' : view.at === 'map' && view.level === k + 1 ? 'on' : 'off'} width={2} />
        ))}
        {m.levels.map((_, k) => (
          <g key={k} opacity={out === k ? 0.15 : 1}>
            <Wire d={`M${MAPS_X + 48 + SIZES[k]} ${rowY(k)}H${MINI_X}`} state={wire(k)} width={2} />
            <Wire d={`M${MINI_X + MINI} ${rowY(k)}H${OUT_X[1]}`} state={wire(k)} width={2} />
            <Wire d={curve(OUT_X[1] + OUT, rowY(k), tileLeft(s.info), tileMiddle(s.info))} state={wire(k)} width={2} />
          </g>
        ))}
        <ResultWires info={s.info} on={home || !!hover || view.at === 'doubles'} />
      </Wires>

      <Label x={91} y={40} w={150} name="Photo" size={`${s.info.w} × ${s.info.h}`} dim={!lit('photo')} />
      <At x={16} y={92} dim={!lit('photo')}>
        <Photo info={s.info} w={p.w} h={p.h} label={`The ${id} photo`} />
      </At>
      <At x={41} y={92 + p.h + 72} dim={!lit('photo')}>
        <Photo info={s.info} w={100} h={100} label="The photo squashed to a square" />
      </At>
      <At x={16} y={92 + p.h + 14} w={150} className="nx-note" dim={!lit('photo')}>
        SSD always reads 300 × 300 pixels, so the photo is squashed to a square
      </At>

      <Label x={304} y={4} w={210} name="First layers, from VGG-16" strong={view.at === 'col'} dim={!lit('col')} />
      {columns.map((c, k) => (
        <MapColumn key={k} x={COLS_X[k]} column={c} dim={(r) => !lit('col', k, r)} active={view.at === 'col' && view.col === k ? view.row : undefined} onOpen={(row) => setView({ at: 'col', col: k, row })} />
      ))}

      <Label x={530} y={4} w={170} name="Six map sizes" size="four maps of each are drawn" strong dim={!lit('map')} />
      <Label x={MINI_X + MINI / 2} y={4} w={120} name="Preset boxes" size="of one cell" strong dim={!lit('preset')} />
      <Label x={OUT_X[0] + OUT / 2} y={4} w={98} name="Class scores" size="best object" strong dim={!lit('scores')} />
      <Label x={OUT_X[1] + OUT / 2} y={4} w={98} name="Box moves" size="four numbers" strong dim={!lit('moves')} />
      {m.levels.map((l, k) => {
        const cell = cellOf(k);
        const gone = out === k;
        const size = SIZES[k];
        const marked = source?.level === k ? { row: source.row, col: source.col } : undefined;
        const boxes = source?.level === k ? [toPhoto(s, s.preset(hover?.anchor ?? (view as { anchor: number }).anchor))] : Array.from({ length: l.per }, (_, i) => toPhoto(s, s.preset(l.start + (cell.row * l.cols + cell.col) * l.per + i)));
        return (
          <div key={k}>
            <At x={LABEL_X} y={rowY(k) - 22} w={60} className="sd-size" dim={!lit('map', k)}>
              <b>Map {k + 1}</b>
              {l.rows} × {l.cols}
              <br />
              {l.channels.toLocaleString('en')} maps
            </At>
            {maps[k].map((d, r) => (
              <Neuron
                key={r}
                x={MAPS_X + 47 - (r % 2 ? -1 : size + 1)}
                y={rowY(k) - (r < 2 ? size + 1 : -1)}
                size={size}
                data={d}
                rows={l.rows}
                cols={l.cols}
                limit={mapLimits[k]}
                label={`Map size ${k + 1}, map ${m.used[k][r]}`}
                dim={!lit('map', k) || gone}
                active={view.at === 'map' && view.level === k && view.row === r}
                window={marked}
                onOpen={() => setView({ at: 'map', level: k, row: r })}
              />
            ))}
            <At x={MINI_X} y={rowY(k) - MINI / 2} dim={!lit('preset', k) || gone}>
              <button type="button" data-nav="" tabIndex={-1} className="sd-mini" aria-label={`Preset boxes of map ${k + 1}`} title={`Preset boxes of map ${k + 1}`} onClick={() => setView({ at: 'preset', level: k })}>
                <Presets info={s.info} level={l} w={MINI} h={MINI} cell={cell} boxes={boxes} />
              </button>
            </At>
            <Outputs x={OUT_X} y={rowY(k)} w={OUT} h={OUT} level={l} cells={s.cells[k]} name={`Map ${k + 1}`} dim={{ scores: !lit('scores', k) || gone, moves: !lit('moves', k) || gone }} mark={marked} onScores={() => open(bestOf(k))} onMoves={() => open(bestOf(k), 'move')} />
          </div>
        );
      })}

      <Results info={s.info} names={m.names} all={all} done={done} hover={hover} picked={opened} lowest={m.limits.score} onHover={setHover} onOpen={(c) => open(c)} onDoubles={() => setView({ at: 'doubles', label: top.label })} dim={(q) => !lit(q)} />
      {home && (
        <Note x={LABEL_X} y={716} w={520}>
          Big maps have small cells and find small things. Small maps have big cells and find big things.
        </Note>
      )}

      {view.at === 'col' && (
        <ColumnCard x={COLS_X[view.col] + COL_S + 24} column={columns[view.col]} full={[m.columns[view.col].side, m.columns[view.col].side]} row={view.row} onClose={back} title={`VGG-16, ${m.columns[view.col].name.toLowerCase()}`} foot="A 3×3 filter slides over all maps of the layer before. At each cell it multiplies the values by its weights and adds them up. This is the last filter layer of this part. Big maps are drawn smaller here." />
      )}
      {view.at === 'map' && <MapCard x={MINI_X - 14} y={Math.min(180, Math.max(40, rowY(view.level) - 200))} model={model} photo={photo} level={view.level} row={view.row} out={out} onOut={setOut} onClose={back} change={change()} />}
      {view.at === 'preset' && (
        <PresetCard
          x={MINI_X + MINI + 24}
          y={Math.min(120, Math.max(40, rowY(view.level) - 200))}
          s={s}
          levels={m.levels}
          names={m.names}
          level={view.level}
          cell={cellOf(view.level)}
          onCell={(c) => setCells((o) => o.map((v, i) => (i === view.level ? c : v)))}
          onOpen={(c) => open(c)}
          onClose={back}
          foot="The sizes are in pixels of the 300 × 300 picture. Beside each stands the best object the network sees for that box. Boxes that reach over the edge are normal."
        />
      )}
      {view.at === 'box' && <AnswerCard x={RESULT_X - 8} y={70} model={model} photo={photo} s={s} c={view} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} onClose={back} />}
      {view.at === 'doubles' && (
        <Card x={RESULT_X - CARD - 24} y={84} w={CARD} title="Remove the doubles" onClose={back} foot="This is called non-maximum suppression. It is not learned. Each class is done on its own, so a cup and a table may overlap as much as they like. Overlap is the shared area divided by the area both cover together.">
          <Doubles info={s.info} names={m.names} done={done} limits={limits} label={view.label || top.label} onLabel={(label) => setView({ at: 'doubles', label })} />
        </Card>
      )}
    </Stage>
  );
}
