import { useCallback, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Card, Label, NetPage, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { pct, usePack } from '../../ui';
import { finish, place, type Candidate, type Limits } from '../ssd/boxes';
import { Outputs } from '../ssd/levels';
import { CARD, Doubles, FINAL, FINAL_X, LimitControls, Photos, RESULT_X, ResultWires, Results, fitIn, tileLeft, tileMiddle, whole, type CandidateTab } from '../ssd/parts';
import { Reading } from './Article';
import { AnswerCard, LossCard } from './Cards';
import { buildRetina, lossOf, type RetinaMeta, type RetinaPhoto } from './data';
import { MAPS_X, MergeCard, OUT, OUT_X, PyramidBoard, PyramidMapCard, PyramidWires, StageCard, outH, rowY, type PyramidTab } from './Pyramid';
import './retinanet.css';

type View =
  | { at: 'home' }
  | { at: 'col'; col: number; row: number }
  | { at: 'merged'; level: number; row: number; tab: PyramidTab }
  | { at: 'map'; level: number; row: number }
  | { at: 'box'; anchor: number; label: number; tab: CandidateTab }
  | { at: 'best'; tab: CandidateTab }
  | { at: 'empty'; level: number }
  | { at: 'doubles'; label: number }
  | { at: 'loss' };

const TOUR: Array<TourStep & { view: View; flat?: boolean; gamma?: number; photo?: string }> = [
  { view: { at: 'home' }, title: 'This is all of RetinaNet', text: 'A photo goes in on the left, boxes with names come out on the right. Like SSD it takes one look. It brought two new ideas: a better pyramid of maps, and a loss that ignores easy answers.' },
  { view: { at: 'col', col: 4, row: 2 }, title: 'ResNet-50 finds patterns', text: 'Five stages, from fine to coarse. The last one knows best what things are, but its cells are big. The early ones know where edges are, but not what they belong to.' },
  { view: { at: 'merged', level: 0, row: 1, tab: 'add' }, title: 'The way down', text: 'So the coarse maps are sent back down. Each is made twice as big and added to the finer map below it in ResNet. Now the finest map also knows what things are. This is a feature pyramid.' },
  { view: { at: 'merged', level: 0, row: 1, tab: 'add' }, flat: true, photo: 'temple', title: 'Cut the way down', text: 'PyTorch ran it again with nothing coming from above. In the temple photo, the small boats on the lake are lost. Only 32 of 1,341 candidates are left.' },
  { view: { at: 'map', level: 3, row: 1 }, title: 'Five map sizes', text: 'Two more maps are made on top for very big things. The same finding filters slide over all five sizes. SSD needs its own filters for each size.' },
  { view: { at: 'best', tab: 'score' }, left: true, title: 'Yes or no for each class', text: 'No softmax and no “background” here. Every class gets its own share between 0% and 100% from a sigmoid. If all of them are low, the box is empty.' },
  { view: { at: 'best', tab: 'move' }, left: true, title: 'Nine boxes in every cell', text: 'Each cell has nine preset boxes: three sizes in three shapes. For the coffee photo that makes 182,403 boxes, over 20 times as many as in SSD. Four numbers move each one.' },
  { view: { at: 'loss' }, gamma: 0, left: true, title: 'Too many easy answers', text: 'Nearly all of these boxes are empty, so the right answer is mostly “no”. Each easy “no” is only a little wrong, but there are millions of them. With a plain loss they drown out the rest.' },
  { view: { at: 'loss' }, gamma: 2, left: true, title: 'Focal loss turns them down', text: 'Gamma makes easy answers count far less. With gamma 2, the few hard and important answers are heard again. Pull the slider and watch the bars.' },
  { view: { at: 'doubles', label: 0 }, title: 'Remove the doubles', text: 'As in SSD, the best box of a class stays, and weaker boxes that overlap it too much go. Try the two limits at the top.' },
  { view: { at: 'home' }, left: true, title: 'Now try it', text: 'Point at an answer to see its map and cell. In the temple photo it finds small boats. In the flower photo it finds nothing, until you lower the score limit.' },
];

export default function Page() {
  const model = usePack<RetinaMeta>('retinanet/model');
  return model.pack ? <RetinaNet model={model.pack} /> : <>{model.gate}</>;
}

function RetinaNet({ model }: { model: Pack<RetinaMeta> }) {
  const m = model.meta;
  const own: Limits = { score: m.limits.score, iou: m.limits.iou };
  const [id, setId] = useState(m.photos[0].id);
  const { pack, gate } = usePack<RetinaPhoto>(`retinanet/${id}`);
  const last = useRef<{ pack: Pack<RetinaPhoto>; id: string } | null>(null);
  if (pack) last.current = { pack, id };
  const photo = last.current;
  const [limits, setLimits] = useState<Limits>({ score: 0.4, iou: own.iou });
  const [view, setView] = useState<View>({ at: 'home' });
  const [flat, setFlat] = useState(false);
  const [gamma, setGamma] = useState(2);
  /** The photo to go back to after a tour step that needs its own. */
  const before = useRef<string | null>(null);
  return (
    <NetPage
      title="RetinaNet Explainer"
      tagline="See how one look learns from the few answers that matter"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setFlat(t?.flat ?? false);
        setGamma(t?.gamma ?? 2);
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
              setView((w) => (w.at === 'box' || w.at === 'empty' ? { at: 'home' } : w));
            }}
          />
          <LimitControls limits={limits} own={own} min={own.score} onChange={setLimits} />
          <div className="sd-status" role="status">
            {flat && (
              <>
                <span>
                  The way down is <strong>cut</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setFlat(false)}>
                  Open it again
                </button>
              </>
            )}
          </div>
        </>
      }
      article={<Reading model={model} info={m.photos.find((p) => p.id === id)!} />}
    >
      {photo ? <Board key={photo.id} {...{ model, photo: photo.pack, id: photo.id, limits, view, setView, flat, setFlat, gamma, setGamma }} /> : gate}
    </NetPage>
  );
}

const [W, H] = [1600, 752];
interface BoardProps {
  model: Pack<RetinaMeta>;
  photo: Pack<RetinaPhoto>;
  id: string;
  limits: Limits;
  view: View;
  setView: (v: View) => void;
  flat: boolean;
  setFlat: (on: boolean) => void;
  gamma: number;
  setGamma: (g: number) => void;
}
type Part = 'photo' | 'col' | 'merged' | 'map' | 'scores' | 'moves' | 'all' | 'doubles' | 'final' | 'loss';
function Board({ model, photo, id, limits, view: asked, setView, flat, setFlat, gamma, setGamma }: BoardProps) {
  const m = model.meta;
  const s = useMemo(() => buildRetina(model, photo, id), [model, photo, id]);
  const run = flat ? 'flat' : 'run';
  const { all, cells } = s[run];
  const rule = { topk: m.limits.topk, most: m.limits.most, by: 'level' as const };
  const [normal, cut] = useMemo(() => [s.run.all, s.flat.all].map((a) => finish(a, limits, rule)), [s, limits]); // eslint-disable-line react-hooks/exhaustive-deps
  const done = flat ? cut : normal;
  const maps = flat ? s.flatMaps : s.maps;
  const [hover, setHover] = useState<Candidate | null>(null);
  const top = done.kept[0] ?? all[0];
  const view: View = asked.at === 'best' ? { at: 'box', anchor: top.anchor, label: top.label, tab: asked.tab } : asked.at === 'box' && !all.some((c) => c.anchor === asked.anchor) ? { at: 'home' } : asked;
  const home = view.at === 'home';
  const calm = home && !hover;
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const opened = view.at === 'box' ? (all.find((c) => c.anchor === view.anchor && c.label === view.label) ?? null) : null;
  const source = hover ? place(s.levels, hover.anchor) : view.at === 'box' ? place(s.levels, view.anchor) : null;
  const open = (c: Pick<Candidate, 'anchor' | 'label'>, tab: CandidateTab = 'score') => setView({ at: 'box', anchor: c.anchor, label: c.label, tab });
  const openLevel = (k: number, tab: CandidateTab) => {
    const c = all.find((o) => o.level === k);
    if (c) open(c, tab);
    else setView({ at: 'empty', level: k });
  };
  const lit = (part: Part, k = -1, row = -1): boolean => {
    const mine = (level: number) => k < 0 || k === level;
    const found = part === 'map' || part === 'scores' || part === 'moves';
    if (hover) return part === 'final' || part === 'all' || (found && mine(source!.level));
    const result = part === 'all' || part === 'doubles' || part === 'final';
    switch (view.at) {
      case 'home':
        return true;
      case 'col':
        return (part === 'col' && (k < 0 || k === view.col - 1 || (k === view.col && (row < 0 || row === view.row)))) || (part === 'photo' && view.col === 0);
      case 'merged':
        return (part === 'merged' && (mine(view.level) || k === view.level + 1)) || (part === 'col' && k === view.level + 2) || (flat && result);
      case 'map':
        return (part === 'map' && (mine(view.level) || (view.level > 2 && k === view.level - 1))) || (part === 'merged' && k === view.level);
      case 'box':
        return (found && mine(source!.level) && (part !== 'scores' || view.tab === 'score') && (part !== 'moves' || view.tab === 'move'));
      case 'empty':
        return found && mine(view.level);
      case 'doubles':
        return result;
      case 'loss':
        return part === 'loss' || part === 'scores';
      default:
        return true;
    }
  };
  const wire = (k: number) => (hover || view.at === 'box' ? (source!.level === k ? 'on' : 'off') : home ? 'idle' : 'off');
  const say = (f: typeof done) => (f.kept.length ? f.kept.slice(0, 3).map((c) => `${m.names[c.label]} ${pct(c.score)}`).join(', ') + (f.kept.length > 3 ? ' and more' : '') : 'nothing');
  const change = `Open: ${say(normal)}. Cut: ${say(cut)}. Boxes above 5% go from ${whole(s.run.all.length)} to ${whole(s.flat.all.length)}.`;
  const shares = useMemo(() => [0, 2].map((g) => lossOf(photo, g)).map((l) => l.noLoss / l.total), [photo]);

  return (
    <Stage width={W} height={H} label="RetinaNet, from photo to boxes" onBack={back}>
      <Wires width={W} height={H}>
        <PyramidWires s={s} calm={calm} col={view.at === 'col' ? view : null} merged={view.at === 'merged' ? view.level : null} map={view.at === 'map' ? view.level : null} cut={flat} photoH={fitIn(s.info, 150, 150).h} />
        {s.levels.map((_, k) => (
          <g key={k}>
            <Wire d={`M${MAPS_X + 52} ${rowY(k)}H${OUT_X[1]}`} state={wire(k)} width={2} />
            <Wire d={curve(OUT_X[1] + OUT, rowY(k), tileLeft(s.info), tileMiddle(s.info))} state={wire(k)} width={2} />
          </g>
        ))}
        <ResultWires info={s.info} on={home || !!hover || view.at === 'doubles'} />
      </Wires>

      <PyramidBoard
        s={s}
        m={m}
        id={id}
        maps={maps}
        cut={flat}
        lit={lit}
        col={view.at === 'col' ? view : null}
        merged={view.at === 'merged' ? view : null}
        map={view.at === 'map' ? view : null}
        mark={source ?? undefined}
        onCol={(col, row) => setView({ at: 'col', col, row })}
        onMerged={(level, row) => setView({ at: 'merged', level, row, tab: 'add' })}
        onMap={(level, row) => setView({ at: 'map', level, row })}
      />
      <Label x={OUT_X[0] + OUT / 2} y={4} w={104} name="Class scores" size="best class" strong dim={!lit('scores')} />
      <Label x={OUT_X[1] + OUT / 2} y={4} w={104} name="Box moves" size="four numbers" strong dim={!lit('moves')} />
      {s.levels.map((l, k) => (
        <Outputs key={k} x={OUT_X} y={rowY(k)} w={OUT} h={outH(l)} level={l} cells={cells[k]} name={`Map ${k + 1}`} dim={{ scores: !lit('scores', k), moves: !lit('moves', k) }} mark={source?.level === k ? source : undefined} onScores={() => openLevel(k, 'score')} onMoves={() => openLevel(k, 'move')} />
      ))}
      <Results info={s.info} names={m.names} all={all} done={done} hover={hover} picked={opened} lowest={m.limits.score} onHover={setHover} onOpen={(c) => open(c)} onDoubles={() => setView({ at: 'doubles', label: top?.label ?? 0 })} dim={(q) => !lit(q)} />
      <At x={FINAL_X} y={646} w={FINAL} dim={!lit('loss')}>
        <button type="button" data-nav="" tabIndex={-1} className="rt-strip" data-on={view.at === 'loss' || undefined} onClick={() => setView({ at: 'loss' })}>
          <b>Only in training: what is learned from</b>
          {['plain loss', 'focal loss'].map((name, i) => (
            <span key={name}>
              <span>{name}</span>
              <i className="rt-bar" style={{ transform: `scaleX(${shares[i]})` }} />
              <span>{pct(shares[i])}</span>
            </span>
          ))}
          <small>part of the loss that comes from “no” answers</small>
        </button>
      </At>

      {view.at === 'col' && <StageCard s={s} view={view} onClose={back} />}
      {view.at === 'merged' && <MergeCard s={s} m={m} photo={photo.meta} view={view} onTab={(tab) => setView({ ...view, tab })} cut={flat} change={change} onCut={setFlat} onClose={back} />}
      {view.at === 'map' && <PyramidMapCard s={s} m={m} photo={photo.meta} maps={maps} view={view} note={flat && view.level < 2 ? 'The map and its sum are from the run with the way down open.' : undefined} onClose={back} />}
      {view.at === 'loss' && <LossCard x={RESULT_X - 8} y={56} model={model} photo={photo} s={s} gamma={gamma} onGamma={setGamma} onClose={back} />}
      {view.at === 'box' && <AnswerCard x={RESULT_X - 8} y={70} {...{ model, photo, s, run }} c={view} tab={view.tab} onTab={(tab) => setView({ ...view, tab })} onClose={back} />}
      {view.at === 'empty' && (
        <Card x={RESULT_X - 8} y={Math.min(520, rowY(view.level) - 60)} w={CARD} title={`Map size ${view.level + 1}: nothing here`} onClose={back}>
          <p>No box of this map size gets more than 5% for any class in this photo. The best one gets {pct(Math.max(...cells[view.level].score))}.</p>
        </Card>
      )}
      {view.at === 'doubles' && (
        <Card x={RESULT_X - CARD - 24} y={84} w={CARD} title="Remove the doubles" onClose={back} foot="Not learned: a simple rule, used for each class on its own. Before this step, only the best 1,000 of each map size go on, and at most 300 boxes are left in the end.">
          <Doubles info={s.info} names={m.names} done={done} limits={limits} label={view.label || (top?.label ?? 0)} onLabel={(label) => setView({ at: 'doubles', label })} />
        </Card>
      )}
    </Stage>
  );
}
