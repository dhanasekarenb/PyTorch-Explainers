import { useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Card, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { num, pct, usePack } from '../../ui';
import { finish, place, type Candidate, type Limits } from '../ssd/boxes';
import { Outputs } from '../ssd/levels';
import { CARD, Doubles, FINAL, FINAL_X, LimitControls, Photos, RESULT_X, ResultWires, Results, fitIn, tileLeft, tileMiddle, whole } from '../ssd/parts';
import { MAPS_X, MergeCard, PyramidBoard, PyramidMapCard, PyramidWires, StageCard, rowY, type PyramidTab } from '../retinanet/Pyramid';
import { Reading } from './Article';
import { PlaceCard, type PlaceTab } from './Cards';
import { buildFcos, combine, type FcosMeta, type FcosPhoto, type Run } from './data';
import './fcos.css';

type View =
  | { at: 'home' }
  | { at: 'col'; col: number; row: number }
  | { at: 'merged'; level: number; row: number; tab: PyramidTab }
  | { at: 'map'; level: number; row: number }
  | { at: 'place'; a: number; label: number; tab: PlaceTab }
  | { at: 'best'; tab: PlaceTab }
  | { at: 'doubles'; label: number };

const TOUR: Array<TourStep & { view: View; plain?: boolean; photo?: string }> = [
  { view: { at: 'home' }, title: 'This is all of FCOS', text: 'It finds things in one look, like SSD and RetinaNet. But it has no preset boxes at all. Every place on the photo simply says how far the sides of a box are.' },
  { view: { at: 'col', col: 3, row: 4 }, title: 'ResNet-50 finds patterns', text: 'The start is the same as in RetinaNet: a photo goes through the five stages of a ResNet, from fine to coarse.' },
  { view: { at: 'merged', level: 1, row: 1, tab: 'add' }, title: 'The same pyramid', text: 'Coarse maps know what things are, fine maps know where they are. The way down adds the two, so every map size knows both.' },
  { view: { at: 'map', level: 4, row: 0 }, title: 'Five map sizes', text: 'Fine maps look for small things and coarse maps for big ones. Every cell stands for one point of the photo. For the coffee photo that makes 20,267 places. RetinaNet has nine boxes at each of them, FCOS only one.' },
  { view: { at: 'best', tab: 'box' }, left: true, title: 'Four distances make a box', text: 'From its point, each place gives the distance to the left, top, right and bottom side. That is the whole box. Move the pointer over the photo and watch what other places say.' },
  { view: { at: 'best', tab: 'score' }, left: true, title: 'What is it?', text: 'At the same time, each place says yes or no to every class. If all answers are low, there is nothing here, and its box is dropped.' },
  { view: { at: 'best', tab: 'centre' }, left: true, title: 'How central is this place?', text: 'Places near the side of a thing often draw bad boxes. So each place also says how central it is. Class and centre together make the final score.' },
  { view: { at: 'best', tab: 'centre' }, plain: true, photo: 'temple', left: true, title: 'Ignore the centre', text: 'PyTorch ran the end again without the centre score. In the temple photo, 12 boxes are now left above 50% instead of 3.' },
  { view: { at: 'doubles', label: 0 }, title: 'Remove the doubles', text: 'Many places see the same thing, so there are still doubles. The box with the best score stays, and the ones that overlap it too much go.' },
  { view: { at: 'home' }, left: true, photo: 'temple', title: 'It can be wrong', text: 'FCOS calls this temple a train. It only knows 80 kinds of things, and a temple is not one of them. A score is not a promise.' },
  { view: { at: 'home' }, left: true, title: 'Now try it', text: 'Click the photo on the left, then point anywhere in it. Point at an answer to see its map and cell, and move the two limits at the top.' },
];

export default function Page() {
  const model = usePack<FcosMeta>('fcos/model');
  return model.pack ? <Net model={model.pack} /> : <>{model.gate}</>;
}

function Net({ model }: { model: Pack<FcosMeta> }) {
  const m = model.meta;
  const own: Limits = { score: m.limits.score, iou: m.limits.iou };
  const [id, setId] = useState(m.photos[0].id);
  const { pack, gate } = usePack<FcosPhoto>(`fcos/${id}`);
  const last = useRef<{ pack: Pack<FcosPhoto>; id: string } | null>(null);
  if (pack) last.current = { pack, id };
  const photo = last.current;
  const [limits, setLimits] = useState<Limits>({ score: 0.5, iou: own.iou });
  const [view, setView] = useState<View>({ at: 'home' });
  const [run, setRun] = useState<Run>('run');
  /** The photo to go back to after a tour step that needs its own. */
  const before = useRef<string | null>(null);
  return (
    <NetPage
      title="FCOS Explainer"
      tagline="See how every point of a photo draws its own box"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setRun(t?.plain ? 'plain' : 'run');
        if (t?.photo) {
          before.current ??= id;
          setId(t.photo);
        } else if (before.current) {
          setId(before.current);
          before.current = null;
        }
      }}
      controls={
        <>
          <Photos
            photos={m.photos}
            value={id}
            onChange={(v) => {
              before.current = null;
              setId(v);
              setView((w) => (w.at === 'place' ? { at: 'best', tab: w.tab } : w));
            }}
          />
          <LimitControls limits={limits} own={own} min={own.score} onChange={setLimits} />
          <div className="sd-status" role="status">
            {run === 'plain' && (
              <>
                <span>
                  The centre is <strong>ignored</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setRun('run')}>
                  Use it again
                </button>
              </>
            )}
          </div>
        </>
      }
      article={<Reading model={model} info={m.photos.find((p) => p.id === id)!} />}
    >
      {photo ? <Board key={photo.id} {...{ model, photo: photo.pack, id: photo.id, limits, view, setView, run, setRun }} /> : gate}
    </NetPage>
  );
}

const [W, H] = [1600, 752];
const OUT = 68;
const [CLASS_X, CENTRE_X, FOUR_X] = [738, 816, 894];
interface BoardProps {
  model: Pack<FcosMeta>;
  photo: Pack<FcosPhoto>;
  id: string;
  limits: Limits;
  view: View;
  setView: (v: View) => void;
  run: Run;
  setRun: (r: Run) => void;
}
type Part = 'photo' | 'col' | 'merged' | 'map' | 'class' | 'centre' | 'four' | 'all' | 'doubles' | 'final' | 'strip';
function Board({ model, photo, id, limits, view: asked, setView, run, setRun }: BoardProps) {
  const m = model.meta;
  const s = useMemo(() => buildFcos(model, photo, id), [model, photo, id]);
  const all = s[run];
  const rule = { topk: m.limits.topk, most: m.limits.most, by: 'level' as const };
  const [normal, plain] = useMemo(() => [s.run, s.plain].map((a) => finish(a, limits, rule)), [s, limits]); // eslint-disable-line react-hooks/exhaustive-deps
  const done = run === 'plain' ? plain : normal;
  const [hover, setHover] = useState<Candidate | null>(null);
  const top = done.kept[0] ?? all[0];
  const view: View = asked.at === 'best' ? { at: 'place', a: top.anchor, label: top.label, tab: asked.tab } : asked;
  const home = view.at === 'home';
  const calm = home && !hover;
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const opened = view.at === 'place' ? (all.find((c) => c.anchor === view.a && c.label === view.label) ?? null) : null;
  const source = hover ? place(s.levels, hover.anchor) : view.at === 'place' ? place(s.levels, view.a) : null;
  const open = (a: number, label: number, tab: PlaceTab) => setView({ at: 'place', a, label, tab });
  /** The place of one map size with the best score. */
  const openLevel = (k: number, tab: PlaceTab) => {
    const l = s.levels[k];
    let a = l.start;
    for (let i = l.start; i < l.start + l.rows * l.cols; i++) if (s.score(i, run) > s.score(a, run)) a = i;
    open(a, s.bestLabel[a], tab);
  };
  const lit = (part: Part, k = -1, row = -1): boolean => {
    const mine = (level: number) => k < 0 || k === level;
    const found = part === 'map' || part === 'class' || part === 'centre' || part === 'four';
    const result = part === 'all' || part === 'doubles' || part === 'final';
    if (hover) return part === 'final' || part === 'all' || (found && mine(source!.level));
    switch (view.at) {
      case 'home':
        return true;
      case 'col':
        return (part === 'col' && (k < 0 || k === view.col - 1 || (k === view.col && (row < 0 || row === view.row)))) || (part === 'photo' && view.col === 0);
      case 'merged':
        return (part === 'merged' && (mine(view.level) || k === view.level + 1)) || (part === 'col' && k === view.level + 2);
      case 'map':
        return (part === 'map' && (mine(view.level) || (view.level > 2 && k === view.level - 1))) || (part === 'merged' && k === view.level);
      case 'place':
        if (part === 'photo') return view.tab === 'box';
        if (part === 'strip') return view.tab === 'centre';
        return found && mine(source!.level) && (part === 'map' || (view.tab === 'box' ? part === 'four' : part === 'class' || (part === 'centre' && view.tab === 'centre')));
      case 'doubles':
        return result;
      default:
        return true;
    }
  };
  const wire = (k: number) => (hover || view.at === 'place' ? (source!.level === k ? 'on' : 'off') : home ? 'idle' : 'off');
  const say = (f: typeof done) => (f.kept.length ? `${f.kept.length} ${f.kept.length === 1 ? 'box' : 'boxes'} (${f.kept.slice(0, 3).map((c) => `${m.names[c.label]} ${pct(c.score)}`).join(', ')}${f.kept.length > 3 ? ' and more' : ''})` : 'nothing');
  const change = `With the centre: ${say(normal)}. Without: ${say(plain)}.`;
  const p = fitIn(s.info, 150, 150);
  const share = run === 'plain' ? top.score ** 2 : top.score ** 2 / s.centre[top.anchor];
  const middle = run === 'plain' ? 1 : s.centre[top.anchor];

  return (
    <Stage width={W} height={H} label="FCOS, from photo to boxes" onBack={back}>
      <Wires width={W} height={H}>
        <PyramidWires s={s} calm={calm} col={view.at === 'col' ? view : null} merged={view.at === 'merged' ? view.level : null} map={view.at === 'map' ? view.level : null} cut={false} photoH={p.h} />
        {s.levels.map((_, k) => (
          <g key={k}>
            <Wire d={`M${MAPS_X + 52} ${rowY(k)}H${FOUR_X}`} state={wire(k)} width={2} />
            <Wire d={curve(FOUR_X + OUT, rowY(k), tileLeft(s.info), tileMiddle(s.info))} state={wire(k)} width={2} />
          </g>
        ))}
        <ResultWires info={s.info} on={home || !!hover || view.at === 'doubles'} />
      </Wires>

      <PyramidBoard
        s={s}
        m={m}
        id={id}
        maps={s.maps}
        cut={false}
        lit={lit}
        col={view.at === 'col' ? view : null}
        merged={view.at === 'merged' ? view : null}
        map={view.at === 'map' ? view : null}
        mark={source ?? undefined}
        onCol={(col, row) => setView({ at: 'col', col, row })}
        onMerged={(level, row) => setView({ at: 'merged', level, row, tab: 'add' })}
        onMap={(level, row) => setView({ at: 'map', level, row })}
      />
      <At x={16} y={92} w={p.w} h={p.h} dim={!lit('photo')}>
        <button type="button" data-nav="" tabIndex={-1} className="fc-open" data-on={(view.at === 'place' && view.tab === 'box') || undefined} aria-label="Point at any place of the photo" onClick={() => open(top.anchor, top.label, 'box')}>
          <span>Point anywhere</span>
        </button>
      </At>
      <Label x={CLASS_X + OUT / 2} y={4} w={84} name="Class" size="best class" strong dim={!lit('class')} />
      <Label x={CENTRE_X + OUT / 2} y={4} w={84} name="Centre" size={run === 'plain' ? 'ignored' : 'how central'} strong dim={!lit('centre')} />
      <Label x={FOUR_X + OUT / 2} y={4} w={92} name="Distances" size="to four sides" strong dim={!lit('four')} />
      {s.levels.map((l, k) => {
        const h = Math.min(OUT, (OUT * l.rows) / l.cols);
        const mark = source?.level === k ? source : undefined;
        return (
          <div key={k}>
            <Outputs x={[CLASS_X, FOUR_X]} y={rowY(k)} w={OUT} h={h} level={l} cells={s.cells[k]} name={`Map ${k + 1}`} moveScale="share" dim={{ scores: !lit('class', k), moves: !lit('four', k) }} mark={mark} onScores={() => openLevel(k, 'score')} onMoves={() => openLevel(k, 'box')} />
            <Neuron x={CENTRE_X} y={rowY(k) - h / 2} size={OUT} height={h} data={s.cells[k].centre} rows={l.rows} cols={l.cols} scale="share" limit={1} label={`Map ${k + 1}: how central each cell is`} dim={!lit('centre', k) || run === 'plain'} window={mark} onOpen={() => openLevel(k, 'centre')} />
          </div>
        );
      })}
      <Results info={s.info} names={m.names} all={all} done={done} hover={hover} picked={opened} lowest={m.limits.score} onHover={setHover} onOpen={(c) => open(c.anchor, c.label, 'box')} onDoubles={() => setView({ at: 'doubles', label: top.label })} dim={(q) => !lit(q)} />
      <At x={FINAL_X} y={662} w={FINAL} dim={!lit('strip')}>
        <button type="button" data-nav="" tabIndex={-1} className="fc-strip" data-on={(view.at === 'place' && view.tab === 'centre') || undefined} onClick={() => open(top.anchor, top.label, 'centre')}>
          <b>Score of the best box: {m.names[top.label]}</b>
          <span>
            √(class {num(share, 3)} × centre {run === 'plain' ? '1' : num(middle, 3)}) = {num(combine(share, middle), 3)}
          </span>
        </button>
      </At>

      {view.at === 'col' && <StageCard s={s} view={view} onClose={back} />}
      {view.at === 'merged' && <MergeCard s={s} m={m} photo={photo.meta} view={view} onTab={(tab) => setView({ ...view, tab })} onClose={back} />}
      {view.at === 'map' && <PyramidMapCard s={s} m={m} photo={photo.meta} maps={s.maps} view={view} onClose={back} />}
      {view.at === 'place' && <PlaceCard x={RESULT_X - 8} y={70} {...{ model, photo, s, run, change }} a={view.a} label={view.label} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} onPlace={(a) => setView({ ...view, a, label: s.bestLabel[a] })} onRun={setRun} onClose={back} />}
      {view.at === 'doubles' && (
        <Card x={RESULT_X - CARD - 24} y={84} w={CARD} title="Remove the doubles" onClose={back} foot={`The same rule as in the other one-look networks. Before this step, only the best ${whole(m.limits.topk)} of each map size go on, and at most ${m.limits.most} boxes are left in the end.`}>
          <Doubles info={s.info} names={m.names} done={done} limits={limits} label={view.label || top.label} onLabel={(label) => setView({ at: 'doubles', label })} />
        </Card>
      )}
    </Stage>
  );
}
