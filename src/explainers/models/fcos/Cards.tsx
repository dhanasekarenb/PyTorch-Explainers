import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Choice, num, pct } from '../../ui';
import { place } from '../ssd/boxes';
import { PartsLine } from '../ssd/Cards';
import { CandidateCard, Photo, Rect, Scores, fitIn } from '../ssd/parts';
import { centreOf, combine, type Fcos, type FcosMeta, type FcosPhoto, type Run } from './data';

export type PlaceTab = 'box' | 'score' | 'centre';
const SIDES = ['left', 'up', 'right', 'down'];
const head = (x: number, y: number, side: number, k: number) => {
  const [a, b] = [5 * k, 8 * k];
  return [`M${x + b} ${y - a}L${x} ${y}L${x + b} ${y + a}`, `M${x - a} ${y + b}L${x} ${y}L${x + a} ${y + b}`, `M${x - b} ${y - a}L${x} ${y}L${x - b} ${y + a}`, `M${x - a} ${y - b}L${x} ${y}L${x + a} ${y - b}`][side];
};

/** One place on the photo with its four distances. Pointing anywhere, or the arrow keys, moves it. */
function PointPhoto({ s, a, level, onPlace }: { s: Fcos; a: number; level: number | null; onPlace: (a: number) => void }) {
  const f = fitIn(s.info, 300, 250);
  const k = s.info.w / f.w;
  const [x, y] = [(s.spot(a)[0] * s.info.w) / s.info.net[1], (s.spot(a)[1] * s.info.h) / s.info.net[0]];
  const box = s.toPhoto(s.boxOf(a, s.rawOf(a)));
  const ends: Array<[number, number]> = [
    [box[0], y],
    [x, box[1]],
    [box[2], y],
    [x, box[3]],
  ];
  const go = (px: number, py: number) => {
    if (level !== null) return onPlace(s.nearest(level, px, py));
    const near = s.levels.map((_, l) => s.nearest(l, px, py));
    onPlace(near.reduce((t, b) => (s.score(b, 'run') > s.score(t, 'run') ? b : t)));
  };
  const point = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    go(((ev.clientX - b.left) / b.width) * s.info.w, ((ev.clientY - b.top) / b.height) * s.info.h);
  };
  const p = place(s.levels, a);
  const l = s.levels[p.level];
  const keys = (ev: React.KeyboardEvent) => {
    const step = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[ev.key];
    if (!step) return;
    ev.preventDefault();
    ev.stopPropagation();
    const [row, col] = [p.row + step[0], p.col + step[1]];
    if (row < 0 || col < 0 || row * l.stride[0] >= s.info.net[0] || col * l.stride[1] >= s.info.net[1] || row >= l.rows || col >= l.cols) return;
    onPlace(l.start + row * l.cols + col);
  };
  return (
    <div className="fc-point" tabIndex={0} role="group" aria-label="Photo. Point at it or use the arrow keys to choose a place" onPointerMove={point} onPointerDown={point} onKeyDown={keys}>
      <Photo info={s.info} w={f.w} h={f.h} label="The place, its four distances and its box">
        <Rect box={box} kind="now" />
        {ends.map(([ex, ey], i) => {
          const d = `M${x} ${y}L${ex} ${ey}${head(ex, ey, i, k)}`;
          return (
            <g key={i}>
              <path d={d} className="fc-arrow fc-arrow--edge" vectorEffect="non-scaling-stroke" />
              <path d={d} className="fc-arrow" vectorEffect="non-scaling-stroke" />
            </g>
          );
        })}
        <circle cx={x} cy={y} r={5 * k} className="fc-dot" vectorEffect="non-scaling-stroke" />
      </Photo>
    </div>
  );
}

function Share({ name, v, off, note }: { name: string; v: number; off?: boolean; note?: string }) {
  return (
    <div className="fc-share" data-off={off || undefined}>
      <span>{name}</span>
      <i>
        <i style={{ transform: `scaleX(${v})` }} />
      </i>
      <b>{pct(v)}</b>
      {note && <small>{note}</small>}
    </div>
  );
}

export function PlaceCard({ x, y, model, photo, s, a, label, tab, run, change, onTab, onPlace, onRun, onClose }: { x: number; y: number; model: Pack<FcosMeta>; photo: Pack<FcosPhoto>; s: Fcos; a: number; label: number; tab: PlaceTab; run: Run; change: string; onTab: (t: PlaceTab) => void; onPlace: (a: number) => void; onRun: (r: Run) => void; onClose: () => void }) {
  const m = model.meta;
  const nameOf = (l: number) => (m.names[l] === 'N/A' ? 'a class COCO never used' : m.names[l]);
  const p = place(s.levels, a);
  const [level, setLevel] = useState<number | null>(null);
  const raw = s.rawOf(a);
  const size = m.sizes[p.level];
  const [px, py] = s.spot(a);
  const i = photo.get('pick.anchor').data.indexOf(a);
  const known = useMemo(() => s.run.find((c) => c.anchor === a && c.label === label), [s, a, label]);
  // The class share of this class. For places that were not saved in full, only the best class is known.
  const cls = i >= 0 ? 1 / (1 + Math.exp(-photo.get('pick.logits').data[i * 91 + label])) : known ? known.score ** 2 / s.centre[a] : s.cls[a];
  const centre = s.centre[a];
  const choose = (v: number) => {
    setLevel(v < 0 ? null : v);
    if (v < 0) return;
    onPlace(s.nearest(v, (px * s.info.w) / s.info.net[1], (py * s.info.h) / s.info.net[0]));
  };
  return (
    <CandidateCard
      x={x}
      y={y}
      title={`${tab === 'box' ? 'A place' : nameOf(label)}: map ${p.level + 1}, row ${p.row}, column ${p.col}`}
      tab={tab}
      tabs={[
        { value: 'box', label: 'Four distances' },
        { value: 'score', label: 'Class scores' },
        { value: 'centre', label: 'Class and centre' },
      ]}
      onTab={(t) => onTab(t as PlaceTab)}
      onClose={onClose}
      foot={
        tab === 'box'
          ? 'Every cell of every map stands for one point of the photo. It gives four distances from there to the sides of a box. No preset box is needed. Each map size has its own unit, so fine maps can measure small things.'
          : tab === 'score'
            ? 'As in RetinaNet, each class is its own yes or no question, answered with a sigmoid. A place that sees nothing says no to all of them.'
            : 'In training, the centre score learns this: 100% in the middle of the right box, and less toward its sides. A place near a side sees less of the thing, and its box is often worse. The low centre score pushes it down the list.'
      }
    >
      {tab === 'box' && (
        <>
          <div className="sd-row">
            <PointPhoto s={s} a={a} level={level} onPlace={onPlace} />
            <div className="fc-lines">
              {raw.map((v, k) => (
                <p key={k}>
                  <span>{SIDES[k]}</span> {num(v, 2)} × {size} = <b>{num(v * size, 0)}</b>
                </p>
              ))}
              <Share name="best class" v={s.cls[a]} note={nameOf(s.bestLabel[a])} />
              <Share name="centre" v={centre} />
              <Share name="score" v={s.score(a, run)} note={s.score(a, run) > m.limits.score ? 'a candidate' : 'too low, dropped'} />
            </div>
          </div>
          <div className="fc-levels">
            <Choice label="Map size" value={level ?? -1} onChange={choose} options={[{ value: -1, label: 'best' }, ...s.levels.map((_, k) => ({ value: k, label: `${k + 1}` }))]} />
          </div>
          <p className="sd-small">Point anywhere on the photo. Distances are in pixels of the {s.info.net[1]} × {s.info.net[0]} picture the network reads.</p>
        </>
      )}
      {tab === 'score' &&
        (i < 0 ? (
          <p>
            Best class here: {nameOf(s.bestLabel[a])} with {pct(s.cls[a])}. All class scores were saved only for the {photo.get('pick.anchor').data.length} strongest places.
          </p>
        ) : (
          <>
            <Scores logits={photo.get('pick.logits').data.subarray(i * 91, i * 91 + 91)} names={m.names} label={label} how="sigmoid" />
            {label === s.bestLabel[a] && <PartsLine parts={photo.get('pick.parts').data.subarray(i * 10, i * 10 + 10)} maps={256} />}
          </>
        ))}
      {tab === 'centre' && (
        <>
          <Share name="class share" v={cls} note={nameOf(label)} />
          <Share name="centre share" v={centre} off={run === 'plain'} note={run === 'plain' ? 'not used now' : 'from its own filter and a sigmoid'} />
          <Share name="score" v={combine(cls, run === 'plain' ? 1 : centre)} note="class × centre, then the square root" />
          <p className="sd-eq">
            √({num(cls, 3)} × {run === 'plain' ? '1' : num(centre, 3)}) = <b>{num(combine(cls, run === 'plain' ? 1 : centre), 3)}</b>
          </p>
          <p className="sd-fact">
            From its own four distances, this place is <strong>{pct(centreOf(raw))}</strong> central:
          </p>
          <p className="sd-eq fc-formula">
            √( {num(Math.min(raw[0], raw[2]), 2)}/{num(Math.max(raw[0], raw[2]), 2)} × {num(Math.min(raw[1], raw[3]), 2)}/{num(Math.max(raw[1], raw[3]), 2)} ) = {num(centreOf(raw), 3)}
          </p>
          <div className="sd-leave">
            <p>{run === 'plain' ? change : 'What if the centre score had no say?'}</p>
            <button type="button" className="xp-btn" onClick={() => onRun(run === 'plain' ? 'run' : 'plain')}>
              {run === 'plain' ? 'Use it again' : 'Ignore the centre'}
            </button>
          </div>
        </>
      )}
    </CandidateCard>
  );
}
