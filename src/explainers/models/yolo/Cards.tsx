import { useMemo, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { maxAbs, num, pct } from '../../ui';
import { overlap, type Candidate, type Finished, type Limits } from '../ssd/boxes';
import { LimitControls, ManyBoxes, Photo, Rect, same } from '../ssd/parts';
import { Pic, Shown, plus, usePaint, whole } from '../unet/parts';
import { GRIDS, boxAt, gridMaps, lostWithout, placeAt, scoreAt, solve, toPhoto, whereIs, type CellSum, type Layer, type Meta, type PhotoMeta, type Shot } from './model';
import { Frame, Lines, asInfo } from './parts';

interface Base {
  x: number;
  y: number;
  model: Pack<Meta>;
  shot: Pack<Shot>;
  photo: PhotoMeta;
  onClose: () => void;
}
const gridName = (g: number) => `${GRIDS[g]} × ${GRIDS[g]}`;
const signed = (v: number, d = 3) => (v < 0 ? `(${num(v, d)})` : num(v, d));

function Rest({ sum }: { sum: CellSum }) {
  const s = solve(sum);
  return (
    <p className="un-eq">
      sum of all {whole(sum.maps * (sum.parts ? 9 : 1))} products = {num(s.total, 3)}
      <br />
      batch norm: {num(s.total, 3)} × {num(sum.line[0], 4)} {plus(sum.line[1])} = {num(s.normed, 3)}
      <br />
      SiLU: {num(s.normed, 3)} ÷ (1 + e^{signed(-s.normed)}) = <b>{num(s.out, 3)}</b>
    </p>
  );
}

/** The photo is cut into four small ones before the first filter. */
export function SliceCard({ x, y, model, shot, k, data, side, onClose }: Base & { k: number; data: Float32Array; side: number }) {
  const sum = shot.meta.sums.stem[k];
  const { data: patch } = shot.get('patch');
  const at = (c: number, r: number, q: number) => patch[k * 108 + c * 36 + r * 6 + q];
  // The network reads blue, green, red.
  const colour = (r: number, q: number) => ({ background: `rgb(${at(2, r, q)} ${at(1, r, q)} ${at(0, r, q)})`, color: at(1, r, q) > 120 ? '#14181f' : '#fff' });
  const paint = usePaint();
  const top = maxAbs(sum.parts!);
  return (
    <Card x={x} y={y} w={680} title="Cut into four, lose nothing" onClose={onClose} foot={`The 416 × 416 photo becomes four pictures of 208 × 208: every second pixel, with four different starts. With three colours each that makes 12 small maps. So the first filter reads half the size, but no pixel is thrown away. This is map ${model.meta.drawn.stem[k]} of 24.`}>
      <div className="un-row">
        <Shown name="6 × 6 pixels" note="numbered 1 to 4">
          <div className="yo-px">
            {Array.from({ length: 36 }, (_, i) => {
              const [r, q] = [Math.floor(i / 6), i % 6];
              return (
                <span key={i} style={colour(r, q)}>
                  {(q % 2) * 2 + (r % 2) + 1}
                </span>
              );
            })}
          </div>
        </Shown>
        <Shown name="four small pictures" note="3 × 3 of each">
          <div className="yo-four">
            {[0, 1, 2, 3].map((n) => (
              <div key={n}>
                {Array.from({ length: 9 }, (_, i) => (
                  <span key={i} style={colour(Math.floor(i / 3) * 2 + (n % 2), (i % 3) * 2 + (n >> 1))} />
                ))}
              </div>
            ))}
          </div>
        </Shown>
        <Shown name="times the filter" note="nine places, each over 12 maps">
          <div className="yo-nine">
            {sum.parts!.map((v, i) => (
              <span key={i} style={paint(v / top, 'signed')}>
                {num(v, 1)}
              </span>
            ))}
          </div>
        </Shown>
        <Shown name="the map" note="strongest cell">
          <Pic data={data} rows={side} cols={side} size={120} at={{ row: Math.floor((sum.cell[0] / 208) * side), col: Math.floor((sum.cell[1] / 208) * side) }} label="The map" />
        </Shown>
      </div>
      <Rest sum={sum} />
    </Card>
  );
}

const ABOUT: Record<Exclude<Layer, 'stem'>, [title: string, text: string]> = {
  b1: ['Block 1', 'Filters find small patterns. The block has two ways: one goes through more filters, one goes around them. A last filter joins both.'],
  b2: ['Block 2: fine details', 'These maps still have 52 × 52 cells. They know well where things are, but not yet what they are.'],
  b3: ['Block 3: parts of things', 'Smaller maps, more of them. Each cell has seen a bigger part of the photo.'],
  b4: ['Block 4: whole things', 'Only 13 × 13 cells, but each has seen a lot of the photo. Inside the block, pools of 5 × 5, 9 × 9 and 13 × 13 look even wider.'],
  up3: ['The wide view goes up', 'The deepest maps are made thinner, from 384 maps to 192. Then they are enlarged and given to the finer grid.'],
  up2: ['Middle grid, with the wide view', 'It reads the enlarged deep maps and block 3 side by side. So a cell knows the parts and also what is around.'],
  up1: ['Fine grid, with the wide view', 'It reads the enlarged middle maps and block 2 side by side. These maps go to the first head.'],
  down2: ['Details go back down', 'It reads the shrunk fine maps and the middle maps side by side. These maps go to the second head.'],
  down3: ['Details reach the coarse grid', 'It reads the shrunk middle maps and the deep maps side by side. These maps go to the third head.'],
};
export function LayerCard({ x, y, model, shot, layer, k, data, rows, onClose }: Base & { layer: Exclude<Layer, 'stem'>; k: number; data: Float32Array; rows: number }) {
  const m = model.meta;
  const sum = shot.meta.sums[layer][k];
  const s = solve(sum);
  const full = { b1: 104, b2: 52, up1: 52, b3: 26, up2: 26, down2: 26, b4: 13, up3: 13, down3: 13 }[layer];
  return (
    <Card x={x} y={y} w={600} title={ABOUT[layer][0]} onClose={onClose} foot={`Map ${m.drawn[layer][k]} of ${m.channels[layer]}, ${full} × ${full} cells. Its last filter is 1 × 1: it mixes ${sum.maps} maps at one place. The marked cell is the strongest one.`}>
      <p>{ABOUT[layer][1]}</p>
      <div className="yo-calc yo-gap">
        <Pic data={data} rows={rows} cols={rows} size={190} at={{ row: Math.floor((sum.cell[0] / full) * rows), col: Math.floor((sum.cell[1] / full) * rows) }} label="The map" />
        <table className="un-table">
          <thead>
            <tr>
              <th scope="col">Map read</th>
              <th scope="col">Value × weight</th>
              <th scope="col">What it adds</th>
            </tr>
          </thead>
          <tbody>
            {sum.top!.map(([i, v, w]) => (
              <tr key={i}>
                <td>map {i}</td>
                <td>
                  {num(v, 3)} × {signed(w)}
                </td>
                <td>{num(v * w, 3)}</td>
              </tr>
            ))}
            <tr>
              <td>{sum.maps - sum.top!.length} others</td>
              <td />
              <td>{num(sum.rest!, 3)}</td>
            </tr>
            <tr data-sum="">
              <td>Sum</td>
              <td />
              <td>{num(s.total, 3)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <Rest sum={sum} />
    </Card>
  );
}

/** One place of one grid: "something here" times the class, or its box. */
export function PlaceCard({ x, y, model, shot, photo, place, tab, onTab, onPlace, onClose }: Base & { place: number; tab: 'score' | 'box'; onTab: (t: 'score' | 'box') => void; onPlace: (p: number) => void }) {
  const at = whereIs(place);
  const n = GRIDS[at.grid];
  const s = scoreAt(shot, place);
  const b = boxAt(shot, place);
  const score = useMemo(() => gridMaps(shot, at.grid)[2], [shot, at.grid]);
  const { labels, logits } = { labels: shot.get('label').data, logits: shot.get('logit').data };
  const names = model.meta.names;
  const kept = shot.meta.keep.indexOf(place);
  return (
    <Card x={x} y={y} w={660} title={`Grid ${gridName(at.grid)}, row ${at.row + 1}, column ${at.col + 1}`} onClose={onClose} foot={tab === 'score' ? 'Both numbers must be high. A sigmoid turns any number into a share between 0 and 1. Every class has its own sigmoid, so the shares do not add up to 100%.' : 'Many detectors start from preset boxes of fixed shapes and correct them. YOLOX has none: each place says where the middle is and how big the box is. e^ makes sure that a size is never below 0.'}>
      <div className="yo-tabs">
        <button type="button" className="xp-btn" aria-pressed={tab === 'score'} disabled={tab === 'score'} onClick={() => onTab('score')}>
          Its score
        </button>
        <button type="button" className="xp-btn" aria-pressed={tab === 'box'} disabled={tab === 'box'} onClick={() => onTab('box')}>
          Its box
        </button>
      </div>
      <div className="yo-calc">
        <Shown name={tab === 'score' ? 'score at every place' : 'its cell and its box'} note="point to choose a place">
          <div style={{ position: 'relative' }}>
            <Frame shot={shot} id={photo.id} size={234} label="The picture the network sees" faded={tab === 'score'}>
              <Lines cells={n} />
              {tab === 'score' && Array.from(score, (v, i) => v > 0.02 && <rect key={i} x={(i % n) * b.s} y={Math.floor(i / n) * b.s} width={b.s} height={b.s} fill={`rgb(170 110 255 / ${Math.min(0.95, 0.15 + v)})`} />)}
              {tab === 'box' && <Rect box={b.box} kind="now" />}
              <rect x={b.col * b.s} y={b.row * b.s} width={b.s} height={b.s} className="yo-cell" />
              {tab === 'box' && <circle cx={b.cx} cy={b.cy} r={6} className="yo-dot" />}
            </Frame>
            <div className="yo-pick">
              <Pic data={score} rows={n} cols={n} size={234} at={at} onCell={(c) => onPlace(placeAt(at.grid, c.row, c.col))} label={`Places of the ${gridName(at.grid)} grid`} />
            </div>
          </div>
        </Shown>
        {tab === 'score' ? (
          <div>
            <table className="un-table">
              <thead>
                <tr>
                  <th scope="col">Question</th>
                  <th scope="col">Number</th>
                  <th scope="col">Sigmoid</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>something here?</td>
                  <td>{num(s.obj, 3)}</td>
                  <td>{pct(s.something)}</td>
                </tr>
                {[0, 1, 2, 3, 4].map((i) => (
                  <tr key={i}>
                    <td>{names[labels[place * 5 + i]]}?</td>
                    <td>{num(logits[place * 5 + i], 3)}</td>
                    <td>{pct(1 / (1 + Math.exp(-logits[place * 5 + i])))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="yo-gap">The five best of 80 classes.</p>
            <p className="un-eq">
              {num(s.something, 3)} × {num(s.kind, 3)} = <b>{pct(s.score)}</b> {names[s.label]}
            </p>
          </div>
        ) : (
          <div>
            <p className="un-eq yo-left">
              one cell is {b.s} pixels wide
              <br />
              middle, across: ({b.col} {plus(b.x)}) × {b.s} = {num(b.cx, 1)}
              <br />
              middle, down: ({b.row} {plus(b.y)}) × {b.s} = {num(b.cy, 1)}
              <br />
              width: e^{signed(b.w)} × {b.s} = {num(b.bw, 1)}
              <br />
              height: e^{signed(b.h)} × {b.s} = {num(b.bh, 1)}
            </p>
            <p className="yo-gap">Rows and columns count from 0 in this sum. All numbers are pixels of the 416 × 416 picture.</p>
          </div>
        )}
      </div>
      {kept >= 0 && tab === 'score' && <Sources model={model} shot={shot} kept={kept} grid={at.grid} />}
    </Card>
  );
}
/** Where "something here" comes from, for the places that became answers. */
function Sources({ model, shot, kept, grid }: { model: Pack<Meta>; shot: Pack<Shot>; kept: number; grid: number }) {
  const v = shot.get('feat.reg').data.subarray(kept * 96, kept * 96 + 96);
  const w = model.get('w.obj').data.subarray(grid * 96, grid * 96 + 96);
  const adds = Array.from(v, (a, i) => a * w[i]);
  const bias = model.get('b.obj').data[grid];
  const top = adds.map((_, i) => i).sort((a, b) => Math.abs(adds[b]) - Math.abs(adds[a])).slice(0, 2);
  const rest = adds.reduce((t, a, i) => (top.includes(i) ? t : t + a), 0);
  return (
    <p className="un-eq">
      “something here?” is a sum of 96 products and a bias:
      <br />
      {top.map((i) => `${num(v[i], 2)} × ${signed(w[i], 2)}`).join(' + ')} + 94 others ({num(rest, 2)}) {plus(bias, 2)} = <b>{num(adds.reduce((a, b) => a + b, 0) + bias, 3)}</b>
    </p>
  );
}

/** Several places see the same thing. Only the best one stays. */
export function DoublesCard({ x, y, model, shot, photo, done, limits, onLimits, onClose }: Base & { done: Finished; limits: Limits; onLimits: (l: Limits) => void }) {
  const [own, setOwn] = useState<Candidate | null>(null);
  const judged = new Map(done.doubles.map((d) => [d.anchor, d]));
  const now = (own && done.strong.find((c) => same(c, own))) ?? done.doubles[0] ?? done.strong[0] ?? null;
  const by = now ? judged.get(now.anchor)?.by : undefined;
  const o = now && by ? overlap(now.box, by.box) : null;
  const info = asInfo(photo);
  const k = Math.min(270 / photo.w, 250 / photo.h);
  const [w, h] = [photo.w * k, photo.h * k];
  const back = (c: Candidate) => toPhoto(c.box, shot.meta.ratio, photo.w, photo.h);
  const boxes = useMemo(() => done.strong.map(back), [done]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Card x={x} y={y} w={680} title="Remove the doubles" onClose={onClose} foot="Start with the best box. Remove every other box of the same class that overlaps it too much. Go on with the best box that is left. This is called non-maximum suppression, NMS.">
      <LimitControls limits={limits} own={model.meta.limits} min={0.05} reset="Reset" onChange={onLimits} />
      <div className="yo-calc yo-gap">
        <Shown name={`${done.strong.length} boxes, ${done.kept.length} stay`} note="yellow: the better box, red: the double">
          <div style={{ position: 'relative' }}>
            <Photo info={info} w={w} h={h} faded label="All boxes above the limit" />
            <ManyBoxes boxes={boxes} info={info} w={w} h={h} strength={0.3} />
            <svg className="sd-over" viewBox={`0 0 ${photo.w} ${photo.h}`} aria-hidden="true">
              {now && <Rect box={back(now)} kind={by ? 'out' : 'now'} />}
              {by && <Rect box={back(by)} kind="now" />}
            </svg>
          </div>
        </Shown>
        <table className="un-table">
          <thead>
            <tr>
              <th scope="col">Box</th>
              <th scope="col">Score</th>
              <th scope="col">Grid</th>
              <th scope="col">Overlap</th>
              <th scope="col">Stays</th>
            </tr>
          </thead>
          <tbody>
            {done.strong.slice(0, 11).map((c) => (
              <tr key={c.anchor} onPointerEnter={() => setOwn(c)}>
                <td>
                  <button type="button" aria-pressed={same(c, now)} onClick={() => setOwn(c)}>
                    {model.meta.names[c.label]}
                  </button>
                </td>
                <td>{pct(c.score)}</td>
                <td>{GRIDS[c.level]}</td>
                <td>{judged.has(c.anchor) ? pct(judged.get(c.anchor)!.overlap!) : ''}</td>
                <td>{judged.has(c.anchor) ? 'no' : <b>yes</b>}</td>
              </tr>
            ))}
            {done.strong.length > 11 && (
              <tr>
                <td>{done.strong.length - 11} weaker</td>
              </tr>
            )}
            {!done.strong.length && (
              <tr>
                <td>no box above the limit</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {o && (
        <p className="un-eq">
          shared area {whole(Math.round(o.shared))} ÷ area of both together {whole(Math.round(o.together))} = <b>{pct(o.iou)}</b> overlap
        </p>
      )}
    </Card>
  );
}

const SIZE_NAMES: Record<string, string> = { 100: 'full', 50: 'half', 25: 'quarter' };
/** The experiment: which answers are gone when one grid is off? */
export function GridsCard({ x, y, model, current, onCase, onClose }: Omit<Base, 'shot' | 'photo'> & { current: string; onCase: (photo: string, scale: number) => void }) {
  const m = model.meta;
  const cases = Object.keys(m.found);
  const totals = [0, 1, 2].map((g) => cases.map((c) => lostWithout(m, c, g)).reduce((a, b) => ({ own: a.own + b.own, lost: a.lost + b.lost }), { own: 0, lost: 0 }));
  const say = (rows: Array<[number, number]>, all?: Array<[number, number]>): ReactNode => {
    const gone = all?.filter(([l]) => !rows.some(([q]) => q === l)) ?? [];
    return (
      <>
        {rows.map(([l, g]) => `${m.names[l]} ${GRIDS[g]}`).join(', ')}
        {gone.length > 0 && (
          <span data-lost="">
            {rows.length ? ', ' : ''}no {gone.map(([l]) => m.names[l]).join(', no ')}
          </span>
        )}
        {!rows.length && !gone.length && 'nothing'}
      </>
    );
  };
  return (
    <Card x={x} y={y} w={800} title="What does each grid find?" onClose={onClose} foot={`Real runs in PyTorch, score above ${pct(m.limits.score)}, overlap up to ${pct(m.limits.iou)}. The number after a name is the grid that gave the answer. The names are the network’s, right or wrong: no photo here shows a donut.`}>
      <table className="un-table yo-text">
        <thead>
          <tr>
            <th scope="col">Photo, size</th>
            <th scope="col">All grids</th>
            {GRIDS.map((g) => (
              <th key={g} scope="col">
                Without {g} × {g}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cases.map((c) => {
            const [id, scale] = c.split('-');
            const runs = m.found[c];
            const without = (g: number) => runs[m.subsets.findIndex((s) => s.length === 2 && !s.includes(g))];
            return (
              <tr key={c} data-now={c === current || undefined}>
                <td>
                  <button type="button" aria-pressed={c === current} onClick={() => onCase(id, Number(scale))}>
                    {id}, {SIZE_NAMES[scale]}
                  </button>
                </td>
                <td>{say(runs[0])}</td>
                {[0, 1, 2].map((g) => (
                  <td key={g}>{say(without(g), runs[0])}</td>
                ))}
              </tr>
            );
          })}
          <tr data-sum="">
            <td>Own answers lost</td>
            <td />
            {totals.map((t, g) => (
              <td key={g}>
                {t.lost} of {t.own}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
      <p className="yo-gap">Each thing is mostly the job of one grid. When that grid is off, another one rarely steps in, because in training it learned to stay quiet there.</p>
    </Card>
  );
}
