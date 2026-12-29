import { useMemo } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { maxAbs, num, pct } from '../../ui';
import { Mark, type AnswerState } from '../fcn/Answer';
import { MixTable, PhotoPic, Pic, Shown, middleOf, signed, under, usePaint } from '../fcn/Cards';
import { RunsCard } from '../fcn/Runs';
import { finish, mixAt, type Cell } from '../fcn/seg';
import { CHANGES, type Change, type ModelMeta, type Net, type PhotoMeta } from './data';

export interface Part {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  a: AnswerState;
  src: string;
  setPixel: (c: Cell) => void;
  onClose: () => void;
}
const ten = (model: Pack<ModelMeta>, name: string, i: number) => model.get(name).data.subarray(i * 10, i * 10 + 10);

export function BodyCard({ model, photo, net, a, src, setPixel, onClose, col, row, x }: Part & { col: number; row: number; x: number }) {
  const m = model.meta;
  const c = net.body[col];
  const [h, w] = photo.meta.size;
  const at = under(a, c.rows, c.cols);
  const real = col === 2 ? photo.meta.low : col === 4 ? photo.meta.high : photo.meta.sizes[col === 3 ? 2 : col];
  const total = [m.bodyMaps[0], m.bodyMaps[1], 40, m.bodyMaps[2], 960][col];
  const id = [m.body[0], m.body[1], m.low, m.body[2], m.high][col][row];
  const every = Math.round(real[0] / c.rows);
  const pick = (q: Cell) => setPixel(middleOf(q, c.rows, c.cols));
  const more = col === 2 ? 'These early maps still have sharp outlines. The head uses them a second time at the very end.' : col === 4 ? 'These are the last maps of the body. They know best what is in the photo, but their outlines are coarse.' : 'The body is MobileNet V3, made for phones.';
  return (
    <Card x={x} y={170} w={596} title={`Body, map ${id}`} onClose={onClose} foot={`${total} maps of ${real[0]} × ${real[1]} cells. One cell stands for about ${Math.round(h / real[0])} × ${Math.round(h / real[0])} pixels.${every > 1 ? ` The picture shows every ${every === 2 ? 'second' : every === 3 ? 'third' : `${every}th`} cell.` : ''} ${more}`}>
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

export function MapCard({ model, net, a, setPixel, onClose, row }: Part & { row: number }) {
  const m = model.meta;
  const { rows, cols, maps } = net.high;
  const at = under(a, rows, cols);
  const k = at.row * cols + at.col;
  const sweep = useSweep(10, 600, row);
  const z = net.z[row][k];
  const line = model.get('map.line').data.subarray(row * 2, row * 2 + 2);
  const limit = useMemo(() => Math.max(...maps.map(maxAbs)), [maps]);
  return (
    <Card x={626} y={86} w={740} title={`A 1×1 filter makes new map ${m.maps[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="At one cell the filter weighs all 960 maps. 128 such filters turn 960 maps into 128. This is the only filter on this path before the scores. It does not look at any neighbours.">
      <div className="lr-split">
        <MixTable mix={mixAt(maps, ten(model, 'map.weight', row), 0, z, k)} ids={m.high} others={950} maps={maps} rows={rows} cols={cols} limit={limit} at={at} result="Sum" now={sweep.at} set={sweep.set} noBias />
        <Shown name={`New map ${m.maps[row]}`} note={`(${rows}, ${cols})`}>
          <Pic data={net.maps[row]} rows={rows} cols={cols} box={[190, 170]} at={at} onCell={(q) => setPixel(middleOf(q, rows, cols))} label="New map" />
        </Shown>
      </div>
      <p className="fn-eq">
        max(0, {num(z, 3)} × {num(line[0], 3)} {signed(line[1])}) = <b>{num(finish(z, line), 3)}</b>
      </p>
    </Card>
  );
}

export function DialCard({ model, net, onClose, row }: Part & { row: number }) {
  const m = model.meta;
  const { rows, cols, maps } = net.high;
  const sweep = useSweep(10, 600, row);
  const paint = usePaint();
  const z = net.dialSums[row];
  const limit = useMemo(() => Math.max(...maps.map(maxAbs)), [maps]);
  const mid = net.dials.reduce((t, v) => t + v, 0) / net.dials.length;
  return (
    <Card x={626} y={86} w={740} title={`The dial for map ${m.maps[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`First each of the 960 maps becomes one number: the average of its ${(rows * cols).toLocaleString('en')} cells. A 1×1 filter weighs these averages, and sigmoid squeezes the sum to between 0 and 1. So a dial depends on the whole photo and is the same for every pixel.`}>
      <div className="lr-split">
        <MixTable mix={mixAt(net.average, ten(model, 'dial.weight', row), 0, z, 0)} ids={m.high} others={950} maps={maps} rows={rows} cols={cols} limit={limit} at={{ row: 0, col: 0 }} result="Sum" now={sweep.at} set={sweep.set} noBias noMark head="Average" />
        <Shown name="All 128 dials" note={`from ${num(Math.min(...net.dials), 2)} to ${num(Math.max(...net.dials), 2)}, average ${num(mid, 2)}`}>
          <div className="lr-all" role="img" aria-label="All 128 dials of this photo. Darker means turned up more.">
            {Array.from(net.dials, (v, i) => (
              <i key={i} title={`Map ${i}: ${num(v, 3)}`} data-now={i === m.maps[row] || undefined} style={paint(v, 'share')} />
            ))}
          </div>
        </Shown>
      </div>
      <p className="fn-eq">
        sigmoid({num(z, 3)}) = 1 ÷ (1 + e<sup>{num(-z, 3)}</sup>) = <b>{num(net.runs.full.dial[row], 3)}</b>
      </p>
    </Card>
  );
}

export function TurnedCard({ model, net, a, setPixel, onClose, row }: Part & { row: number }) {
  const { rows, cols } = net.high;
  const at = under(a, rows, cols);
  const k = at.row * cols + at.col;
  const pick = (q: Cell) => setPixel(middleOf(q, rows, cols));
  const dial = net.runs.full.dial[row];
  const limit = maxAbs(net.maps[row]) || 1;
  return (
    <Card x={626} y={150} w={560} title={`Map ${model.meta.maps[row]}, turned ${dial < 0.5 ? 'down a lot' : 'down a little'}`} onClose={onClose} foot="One dial for a whole map. No dial goes above 1, so it can only keep a map or make it weaker. Both pictures use the same colour scale. The squeeze and excite blocks in the body of this model work in a similar way.">
      <div className="fn-row">
        <Shown name="Before" note={num(net.maps[row][k], 3)}>
          <Pic data={net.maps[row]} rows={rows} cols={cols} box={[190, 180]} limit={limit} at={at} onCell={pick} label="Map before the dial" />
        </Shown>
        <span className="lr-times">
          × <b>{num(dial, 3)}</b>
        </span>
        <Shown name="After" note={num(net.runs.full.turned[row][k], 3)}>
          <Pic data={net.runs.full.turned[row]} rows={rows} cols={cols} box={[190, 180]} limit={limit} at={at} onCell={pick} label="Map after the dial" />
        </Shown>
      </div>
      <p className="fn-eq">
        {num(net.maps[row][k], 3)} × {num(dial, 3)} = <b>{num(net.runs.full.turned[row][k], 3)}</b>
      </p>
    </Card>
  );
}

/** Late scores come from the 128 maps after the dials, early scores straight from the 40 early maps. */
export function ScoreCard({ model, net, a, onClose, index, early }: Part & { index: number; early: boolean }) {
  const m = model.meta;
  const { full } = net.runs;
  const { rows, cols } = early ? net.low : net.high;
  const maps = early ? net.low.maps : full.turned;
  const kind = early ? 'early' : 'late';
  const at = under(a, rows, cols);
  const k = at.row * cols + at.col;
  const sweep = useSweep(10, 500, index);
  const mix = mixAt(maps, ten(model, `${kind}.weight`, index), model.get(`${kind}.bias`).data[index], full[kind][index][k], k);
  const limit = useMemo(() => Math.max(...maps.map(maxAbs)), [maps]);
  return (
    <Card
      x={early ? 806 : 700}
      y={96}
      w={520}
      title={`${early ? 'Early' : 'Late'} score for “${m.classes[index]}”`}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={early ? `A 1×1 filter reads the 40 early maps directly, at cell (${at.row}, ${at.col}) of ${rows} × ${cols}. That costs only 41 weights per class.` : `A 1×1 filter reads the 128 maps after their dials, at cell (${at.row}, ${at.col}) of ${rows} × ${cols}.`}
    >
      <MixTable mix={mix} ids={early ? m.low : m.maps} others={early ? 30 : 118} maps={maps} rows={rows} cols={cols} limit={limit} at={at} result={`${early ? 'Early' : 'Late'} score`} now={sweep.at} set={sweep.set} />
    </Card>
  );
}

/** Late + early = the class map. */
export function SumCard({ model, net, a, setPixel, onClose, index }: Part & { index: number }) {
  const { full } = net.runs;
  const { rows, cols } = net.low;
  const at = under(a, rows, cols);
  const k = at.row * cols + at.col;
  const total = full.scores.data.subarray(index * rows * cols, (index + 1) * rows * cols) as Float32Array;
  const pick = (q: Cell) => setPixel(middleOf(q, rows, cols));
  const [x, y] = [full.lateUp[index][k], full.early[index][k]];
  const pics = [
    { name: 'Late, enlarged', data: full.lateUp[index], v: x },
    { name: 'Early', data: full.early[index], v: y },
    { name: 'Score', data: total, v: total[k] },
  ];
  return (
    <Card x={14} y={150} w={604} title={`Two maps make the score for “${model.meta.classes[index]}”`} onClose={onClose} foot={`The late map has ${net.high.rows} × ${net.high.cols} scores. It is enlarged to ${rows} × ${cols}, the size of the early map, and the two are added cell by cell. All three pictures use the same colour scale.`}>
      <div className="lr-sum">
        {pics.map((p, i) => (
          <div key={p.name}>
            {i > 0 && <span aria-hidden="true">{i === 1 ? '+' : '='}</span>}
            <Shown name={p.name} note={num(p.v, 3)}>
              <Pic data={p.data} rows={rows} cols={cols} box={[156, 156]} limit={a.limit} at={at} onCell={pick} label={p.name} />
            </Shown>
          </div>
        ))}
      </div>
      <p className="fn-eq">
        {num(x, 3)} {signed(y)} = <b>{num(total[k], 3)}</b>
      </p>
    </Card>
  );
}

export const RUN_NAMES: Record<Change, string> = { full: 'As trained', noEarly: 'No early map', dials1: 'All dials at 1' };
export function RunCard({ model, photo, net, src, change, onChange, onClose }: Omit<Part, 'a' | 'setPixel'> & { change: Change; onChange: (c: Change) => void }) {
  const runs = useMemo(() => CHANGES.map((c, i) => ({ key: c, name: RUN_NAMES[c], scores: net.runs[c].scores, ...photo.meta.runs[i] })), [net, photo]);
  return (
    <RunsCard x={14} y={110} w={604} title="Experiment: leave something out" runs={runs} value={change} onPick={(k) => onChange(k as Change)} src={src} names={model.meta.classes} onClose={onClose} foot="Each picture is one real run in PyTorch. For “No early map” the early scores are set to 0. For “All dials at 1” no map is turned down. Nothing was trained again, so this shows what the finished model relies on, not how good a model without that part could be." />
  );
}

const ROWS = [
  { name: 'Weights', of: (c: ModelMeta['compare'][number]) => c.params, text: (v: number) => `${(v / 1e6).toFixed(1)} million` },
  { name: 'Weights in the head alone', of: (c: ModelMeta['compare'][number]) => c.head, text: (v: number) => `${(v / 1e6).toFixed(2)} million` },
  { name: 'Multiplications for a photo of 520 × 520', of: (c: ModelMeta['compare'][number]) => c.mults, text: (v: number) => `${(v / 1e9).toFixed(1)} billion` },
  { name: 'Overlap with the true areas (mean IoU)', of: (c: ModelMeta['compare'][number]) => c.metrics.miou / 100, text: (v: number) => pct(v), full: 1 },
];
export function CostCard({ model, onClose }: { model: Pack<ModelMeta>; onClose: () => void }) {
  const { compare } = model.meta;
  return (
    <Card x={14} y={90} w={604} title="What does it cost?" onClose={onClose} foot="Weights and multiplications are counted in the models, without the extra head that FCN and DeepLabV3 only use in training. The overlap is published with torchvision's weights. Bars in one group start at 0 and share one scale.">
      <div className="lr-cost">
        {ROWS.map((r) => {
          const top = r.full ?? Math.max(...compare.map(r.of));
          return (
            <section key={r.name}>
              <h4>{r.name}</h4>
              {compare.map((c) => (
                <div key={c.id} data-own={c.id === 'lraspp' || undefined}>
                  <span>{c.name}</span>
                  <em>
                    <u style={{ width: `${Math.max(0.4, (r.of(c) / top) * 100)}%` }} />
                  </em>
                  <span>{r.text(r.of(c))}</span>
                </div>
              ))}
            </section>
          );
        })}
      </div>
    </Card>
  );
}
