import { useMemo } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { Choice, maxAbs, num } from '../../ui';
import { Mark, type AnswerState } from '../fcn/Answer';
import { MixTable, NineLines, NinePlaces, NineSum, PhotoPic, Pic, Shown, middleOf, signed, under, usePaint } from '../fcn/Cards';
import { RunsCard } from '../fcn/Runs';
import { finish, mixAt, nineAt, type Cell } from '../fcn/seg';
import { BRANCHES, laneOf, placesInside, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';

export interface Part {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  a: AnswerState;
  src: string;
  setPixel: (c: Cell) => void;
  onClose: () => void;
}
const lineOf = (model: Pack<ModelMeta>, name: string, i: number) => model.get(name).data.subarray(i * 2, i * 2 + 2);
export function Chip({ branch }: { branch: number }) {
  return (
    <span className="dl-chip">
      <i style={{ background: `var(--dl-${branch})` }} />
      {BRANCHES[branch]}
    </span>
  );
}
function Finish({ z, line }: { z: number; line: ArrayLike<number> }) {
  return (
    <p className="fn-eq">
      max(0, {num(z, 3)} × {num(line[0], 3)} {signed(line[1])}) = <b>{num(finish(z, line), 3)}</b>
    </p>
  );
}

export function BodyCard({ model, photo, net, a, src, setPixel, onClose, col, row, x }: Part & { col: number; row: number; x: number }) {
  const deep = col === 4;
  const c = deep ? { maps: net.deep, rows: net.rows, cols: net.cols } : net.body[col];
  const [h, w] = photo.meta.size;
  const at = under(a, c.rows, c.cols);
  const [rh, rw] = photo.meta.sizes[col];
  const total = deep ? 960 : model.meta.bodyMaps[col];
  const pick = (q: Cell) => setPixel(middleOf(q, c.rows, c.cols));
  const every = Math.round(rh / c.rows);
  return (
    <Card x={x} y={170} w={596} title={`Body, map ${(deep ? model.meta.deep : model.meta.body[col])[row]}`} onClose={onClose} foot={`${total} maps of ${rh} × ${rw} cells. One cell stands for about ${Math.round(h / rh)} × ${Math.round(h / rh)} pixels.${every > 1 ? ` The picture shows every ${every === 2 ? 'second' : every === 3 ? 'third' : `${every}th`} cell.` : ''} The body is MobileNet V3, made for phones. ${deep ? 'All five branches read these 960 maps.' : 'Its own explainer shows how a block works.'}`}>
      <div className="fn-row">
        <Shown name="Place in the photo">
          <PhotoPic src={src} h={h} w={w} box={[250, 200]} at={at} rows={c.rows} cols={c.cols} onCell={pick}>
            <Mark {...at} rows={c.rows} cols={c.cols} />
          </PhotoPic>
        </Shown>
        <Shown name="Value in the map">
          <Pic data={c.maps[row]} rows={c.rows} cols={c.cols} box={[250, 200]} at={at} onCell={pick} label="Map" />
        </Shown>
      </div>
      <p className="fn-eq">
        value here = <b>{num(c.maps[row][at.row * c.cols + at.col])}</b>
      </p>
    </Card>
  );
}

export const BRANCH_CARD = 740;
/** One of the five branches, with its real sum at the chosen place. */
export function BranchCard({ model, photo, net, a, src, setPixel, onClose, row, onBranch }: Part & { row: number; onBranch: (j: number) => void }) {
  const m = model.meta;
  const j = laneOf(row);
  const { rows, cols } = net;
  const [h, w] = photo.meta.size;
  const at = under(a, rows, cols);
  const k = at.row * cols + at.col;
  const gapped = j > 0 && j < 4;
  const sweep = useSweep(gapped ? 9 : 10, 600, row);
  const line = lineOf(model, 'branch.line', row);
  const pick = (q: Cell) => setPixel(middleOf(q, rows, cols));
  const limit = useMemo(() => Math.max(...net.deep.map(maxAbs)), [net]);
  const id = m.branch[j][row % 2];
  const tabs = (
    <div className="fn-tabs">
      <Choice label="Branch" value={j} onChange={onBranch} options={BRANCHES.map((b, i) => ({ value: i, label: b }))} />
    </div>
  );
  const out = (
    <Shown name={`New map ${id}`} note={j === 4 ? 'the same everywhere' : `(${rows}, ${cols})`}>
      <Pic data={net.branch[row]} rows={rows} cols={cols} box={gapped ? [212, 170] : [180, 150]} at={at} onCell={pick} label="New map" />
    </Shown>
  );
  if (gapped) {
    const gap = m.gaps[j - 1];
    const g = (j - 1) * 2 + (row % 2);
    const input = m.gapPair[j - 1][row % 2];
    const nine = nineAt(net.deep[input], net.branchZ[row], model.get('gap.weight').data.subarray(g * 9, g * 9 + 9), rows, cols, gap, at);
    const inside = nine.cells.filter((c) => c.inside).length;
    return (
      <Card x={648} y={110} w={BRANCH_CARD} title={`A 3×3 filter that reads every ${gap}th cell`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Nine weights for each input map, whatever the step. Here ${inside} of the nine places ${inside === 1 ? 'is' : 'are'} inside the map. The others count as 0. Over all cells of this photo it is ${num(placesInside(rows, cols, gap), 1)} on average.${gap === 36 && inside === 1 ? ' With one place left, this filter works like a 1×1.' : ''} Point at the photo to move the filter. The values are from input map ${m.deep[input]}.`}>
        {tabs}
        <div className="fn-row">
          <Shown name="Places it reads" note={`${gap} cells are about ${Math.round((gap * h) / rows)} pixels`}>
            <PhotoPic src={src} h={h} w={w} box={[236, 190]} at={at} rows={rows} cols={cols} onCell={pick}>
              <NinePlaces nine={nine} rows={rows} cols={cols} />
            </PhotoPic>
          </Shown>
          <NineSum nine={nine} now={sweep.at} set={sweep.set} />
          {out}
        </div>
        <NineLines nine={nine} line={line} others={959} />
      </Card>
    );
  }
  const z = net.branchZ[row][k];
  const means = Array.from(photo.get('average.in').data, (v) => Float32Array.of(v));
  const mix = j === 0 ? mixAt(net.deep, model.get('one.weight').data.subarray(row * 10, row * 10 + 10), 0, z, k) : mixAt(means, model.get('average.weight').data.subarray((row - 8) * 10, (row - 8) * 10 + 10), 0, z, 0);
  return (
    <Card
      x={648}
      y={86}
      w={BRANCH_CARD}
      title={j === 0 ? 'A 1×1 filter reads one cell' : 'The average of the whole picture'}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={j === 0 ? 'At one cell it weighs all 960 maps. It does not see any neighbours.' : `Each of the 960 maps becomes one number: the average of its ${(rows * cols).toLocaleString('en')} cells. A 1×1 filter weighs these numbers. The result is copied to every cell, so each place knows what the whole photo is like.`}
    >
      {tabs}
      <div className="dl-split">
        <MixTable mix={mix} ids={m.deep} others={950} maps={net.deep} rows={rows} cols={cols} limit={limit} at={at} result="Sum" now={sweep.at} set={sweep.set} noBias head={j === 4 ? 'Average' : undefined} noMark={j === 4} />
        {out}
      </div>
      <Finish z={z} line={line} />
    </Card>
  );
}

/** The 1×1 filter that joins the branches: what does each of them add? */
export function JoinCard({ model, net, a, setPixel, onClose, row }: Part & { row: number }) {
  const m = model.meta;
  const { rows, cols } = net;
  const at = under(a, rows, cols);
  const k = at.row * cols + at.col;
  const paint = usePaint();
  const five = net.parts[row].map((p) => p[k]);
  const top = maxAbs(five);
  const z = net.projectZ[row][k];
  return (
    <Card x={712} y={110} w={560} title={`Joining the branches, new map ${m.project[row]}`} onClose={onClose} foot={`The five results are put in one pile of 5 × ${m.width} = ${(5 * m.width).toLocaleString('en')} maps. A 1×1 filter weighs all of them and makes ${m.width} new maps. The table adds up its ${(5 * m.width).toLocaleString('en')} products for each branch.`}>
      <div className="dl-split">
        <table className="fn-table">
          <thead>
            <tr>
              <th scope="col">Branch</th>
              <th scope="col">Its {m.width} products add</th>
            </tr>
          </thead>
          <tbody>
            {five.map((v, j) => (
              <tr key={j}>
                <td>
                  <Chip branch={j} />
                </td>
                <td>
                  <span className="fn-tile" style={paint(v / top, 'signed')}>
                    {num(v, 3)}
                  </span>
                </td>
              </tr>
            ))}
            <tr data-sum="">
              <td>Sum</td>
              <td>{num(z, 3)}</td>
            </tr>
          </tbody>
        </table>
        <Shown name={`New map ${m.project[row]}`} note={`(${rows}, ${cols})`}>
          <Pic data={net.project[row]} rows={rows} cols={cols} box={[210, 180]} at={at} onCell={(q) => setPixel(middleOf(q, rows, cols))} label="New map" />
        </Shown>
      </div>
      <Finish z={z} line={lineOf(model, 'project.line', row)} />
    </Card>
  );
}

export function LastCard({ model, net, a, setPixel, onClose, row }: Part & { row: number }) {
  const m = model.meta;
  const { rows, cols } = net;
  const at = under(a, rows, cols);
  const sweep = useSweep(9, 650, row);
  const nine = nineAt(net.project[m.pair[row]], net.lastZ[row], model.get('head.weight').data.subarray(row * 9, row * 9 + 9), rows, cols, 1, at);
  const pick = (q: Cell) => setPixel(middleOf(q, rows, cols));
  return (
    <Card x={18} y={120} w={606} title={`A plain 3×3 filter, new map ${m.last[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`One more filter, without gaps, tidies up: each cell looks at its neighbours in all ${m.width} joined maps. The nine cells are from map ${m.project[m.pair[row]]}.`}>
      <div className="fn-row">
        <Shown name={`Joined map ${m.project[m.pair[row]]}`}>
          <Pic data={net.project[m.pair[row]]} rows={rows} cols={cols} box={[166, 150]} at={at} onCell={pick} label="Joined map">
            <Mark row={at.row - 1} col={at.col - 1} h={3} w={3} rows={rows} cols={cols} />
          </Pic>
        </Shown>
        <NineSum nine={nine} now={sweep.at} set={sweep.set} />
        <Shown name={`New map ${m.last[row]}`}>
          <Pic data={net.last[row]} rows={rows} cols={cols} box={[166, 150]} at={at} onCell={pick} label="New map" />
        </Shown>
      </div>
      <NineLines nine={nine} line={lineOf(model, 'head.line', row)} others={m.width - 1} />
    </Card>
  );
}

export function ClassCard({ model, net, a, onClose, index }: Part & { index: number }) {
  const m = model.meta;
  const { rows, cols } = net;
  const at = under(a, rows, cols);
  const k = at.row * cols + at.col;
  const sweep = useSweep(10, 500, index);
  const mix = mixAt(net.last, model.get('class.weight').data.subarray(index * 10, index * 10 + 10), model.get('class.bias').data[index], net.runs[0].data[index * rows * cols + k], k);
  const limit = useMemo(() => Math.max(...net.last.map(maxAbs)), [net]);
  return (
    <Card x={110} y={100} w={520} title={`1×1 filter for “${m.classes[index]}”`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`The score of cell (${at.row}, ${at.col}), the one under the chosen pixel. As in FCN, the same ${m.width} weights are used at every cell, and every class has its own.`}>
      <MixTable mix={mix} ids={m.last} others={m.width - 10} maps={net.last} rows={rows} cols={cols} limit={limit} at={at} result={`Score for ${m.classes[index]}`} now={sweep.at} set={sweep.set} />
    </Card>
  );
}

/** The experiment: one branch set to 0. */
export function OffCard({ model, photo, net, src, cut, onCut, onClose }: Omit<Part, 'a' | 'setPixel'> & { cut: Cut; onCut: (c: Cut) => void }) {
  const runs = useMemo(() => net.runs.map((scores, i) => ({ key: String(i), name: i ? `Without ${BRANCHES[i - 1]}` : 'All five branches', scores, counts: photo.meta.runs[i].counts, same: photo.meta.runs[i].same })), [net, photo]);
  return (
    <RunsCard x={18} y={70} w={606} title="Experiment: switch off one branch" runs={runs} value={String(cut === null ? 0 : cut + 1)} onPick={(k) => onCut(k === '0' ? null : +k - 1)} src={src} names={model.meta.classes} onClose={onClose} foot="Each picture is one real run in PyTorch. All 256 maps of one branch are set to 0 before the branches are joined. Nothing was trained again, so this shows what the finished model relies on, not how good a model without that branch could be." />
  );
}
