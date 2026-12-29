import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Choice, num, pct } from '../../ui';
import type { Box } from '../faster-rcnn/boxes';
import { Pic, Products, Shown, plus, signed } from '../faster-rcnn/parts';
import { Patch } from '../mask-rcnn/Cards';
import { headMaps, part } from '../mask-rcnn/data';
import { HEAT, JOINTS, LOW, place, stretch, twiceCell, type ModelMeta, type Person, type PhotoMeta } from './data';
import { CARD, COLORS } from './layout';
import { Skeleton } from './Skeleton';

interface Base {
  x: number;
  y: number;
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  src: string;
  person: Person;
  onClose: () => void;
}
interface OfJoint {
  joint: number;
  onJoint: (j: number) => void;
}
/** Short names, so all 17 fit. "Left" is the person's own left. */
export const short = (name: string) => name.replace('left_', 'left ').replace('right_', 'right ');

function Joints({ model, joint, onJoint }: OfJoint & { model: Pack<ModelMeta> }) {
  return (
    <label className="kr-choose">
      Joint{' '}
      <select value={joint} onChange={(ev) => onJoint(Number(ev.target.value))}>
        {model.meta.joints.map((n, j) => (
          <option key={n} value={j}>
            {short(n)}
          </option>
        ))}
      </select>
    </label>
  );
}

/** One map of the keypoint head, with the sum behind its middle cell. */
export function LayerCard({ x, y, model, photo, src, person, layer, row, limits, onRow, onClose }: Base & { layer: number; row: number; limits: number[]; onRow: (r: number) => void }) {
  const m = model.meta;
  const maps = useMemo(() => headMaps(photo, `head${layer}`, person.index), [photo, layer, person]);
  const inputs = useMemo(() => (layer === 0 ? null : part(photo.get(`read${layer - 1}`), person.index)), [photo, layer, person]);
  const weight = layer === 0 ? null : model.get(`conv${layer - 1}.weight`).data;
  const bias = layer === 0 ? 0 : model.get(`conv${layer - 1}.bias`).data[row];
  const sum = inputs && weight ? inputs.reduce((t, v, i) => t + v * weight[row * inputs.length + i], bias) : 0;
  const channel = m.head[layer][row];
  const seen = Math.min(14, 1 + 2 * layer);
  const foot =
    layer === 0
      ? `The box of the person is cut out of level ${person.level} of the pyramid with RoIAlign, as in Faster R-CNN. It is cut into 14 × 14 cells, as for a mask.`
      : `A 3×3 filter over all ${layer === 1 ? '256 maps, so each sum has 9 × 256 = 2,304' : '512 maps, so each sum has 9 × 512 = 4,608'} products. ${layer === 1 ? 'There are 512 such filters. ' : ''}A cell of this layer has seen ${seen === 14 ? 'the whole crop' : `${seen} × ${seen} cells of the crop`}. ${layer > 4 ? 'That is how a shoulder can help to find an elbow.' : 'Nothing is flattened, so every cell keeps its place in the box.'}`;
  return (
    <Card x={x} y={y} w={CARD} title={layer ? `Head layer ${layer} of 8, map ${channel}` : `The crop, 14 × 14, map ${channel}`} onClose={onClose} foot={foot}>
      <div className="fr-row" style={{ justifyContent: 'center', gap: 36 }}>
        <Shown name={`person ${person.index + 1}`} note="the box in the photo">
          <Patch src={src} size={photo.meta.size} box={person.box} most={150} />
        </Shown>
        <span className="fr-op">→</span>
        <Shown name={`Map ${channel}`} note={`14 × 14, one of ${layer ? 512 : 256}`}>
          <Pic data={maps.maps[row]} rows={14} cols={14} width={150} limit={limits[layer]} at={layer ? { row: 7, col: 7 } : null} label="The map" />
        </Shown>
      </div>
      {inputs && weight && (
        <>
          <Products inputs={inputs} weights={weight} from={row * inputs.length} bias={bias} unit="input" name="sum" restart={`${layer}-${row}-${person.index}`} />
          <p className="fr-eq">
            ReLU: max(0, {num(sum, 3)}) = <b>{num(Math.max(0, sum), 3)}</b>, the marked cell
          </p>
        </>
      )}
      <div className="fr-small" style={{ marginTop: 10 }}>
        <Choice label="Map" value={row} onChange={onRow} options={m.head[layer].map((c, i) => ({ value: i, label: c }))} />
      </div>
    </Card>
  );
}

/** The hottest cell of the small heatmap: four cells of the last layer in 512 maps. */
export function LowCard({ x, y, model, photo, person, joint, limit, onJoint, onClose }: Base & OfJoint & { limit: number }) {
  const name = short(model.meta.joints[joint]);
  const low = part(photo.get('low'), person.index, joint);
  const at = person.index * JOINTS + joint;
  const [row, col, a, b] = photo.meta.cells[at];
  const inputs = useMemo(() => part(photo.get('reads'), at), [photo, at]);
  const weights = useMemo(() => {
    const all = model.get('low.weight').data;
    const out = new Float32Array(2048);
    [0, 1, 2, 3].forEach((k) => {
      const [dy, dx] = [k >> 1, k % 2];
      const from = ((joint * 4 + (row + 1 - 2 * (a + dy))) * 4 + (col + 1 - 2 * (b + dx))) * 512;
      out.set(all.subarray(from, from + 512), k * 512);
    });
    return out;
  }, [model, joint, row, col, a, b]);
  return (
    <Card x={x} y={y} w={CARD} title={`The small heatmap for “${name}”`} onClose={onClose} foot="This layer makes the maps twice as fine and turns 512 maps into 17, one per joint. It is a transposed convolution with 4×4 filters. Each new cell reads 2 × 2 cells of the last layer in all 512 maps, so its sum has 2,048 products. The marked cell is the hottest one.">
      <div className="fr-row" style={{ justifyContent: 'center', gap: 28 }}>
        <Shown name={name} note="28 × 28 cells">
          <Pic data={low} rows={LOW} cols={LOW} width={190} limit={limit} at={{ row, col }} label="The small heatmap" />
        </Shown>
        <Joints {...{ model, joint, onJoint }} />
      </div>
      <Products inputs={inputs} weights={weights} bias={model.get('low.bias').data[joint]} unit="input" name="heat" restart={at} />
    </Card>
  );
}

/** Twice as large once more, without any weights. */
export function TwiceCard({ x, y, model, photo, person, joint, heat, limit, onJoint, onClose }: Base & OfJoint & { heat: Float32Array; limit: number }) {
  const low = part(photo.get('low'), person.index, joint);
  const [r0, c0] = photo.meta.cells[person.index * JOINTS + joint];
  const [at, setAt] = useState<{ row: number; col: number } | null>(null);
  const cell = at ?? { row: r0 * 2, col: c0 * 2 };
  const q = twiceCell(low, cell.row, cell.col);
  const box = (rows: number[], cols: number[], n: number) => ({ left: `${(Math.min(...cols) / n) * 100}%`, top: `${(Math.min(...rows) / n) * 100}%`, width: `${((Math.max(...cols) - Math.min(...cols) + 1) / n) * 100}%`, height: `${((Math.max(...rows) - Math.min(...rows) + 1) / n) * 100}%` });
  return (
    <Card x={x} y={y} w={CARD} title={`Twice as large: “${short(model.meta.joints[joint])}”`} onClose={onClose} foot="Point at the large map. No weights are used here: every new cell mixes the four nearest old ones. The map gets smoother, but it learns nothing new.">
      <div className="fr-row" style={{ justifyContent: 'space-evenly' }}>
        <Shown name="Small heatmap" note="28 × 28">
          <Pic data={low} rows={LOW} cols={LOW} width={216} limit={limit} label="The small heatmap">
            <span className="nx-window" style={box(q.four.map((f) => f.row), q.four.map((f) => f.col), LOW)} />
          </Pic>
        </Shown>
        <span className="fr-op">→</span>
        <Shown name="Heatmap" note="56 × 56">
          <Pic data={heat} rows={HEAT} cols={HEAT} width={216} limit={limit} at={cell} onCell={setAt} label="The heatmap" />
        </Shown>
      </div>
      <p className="fr-eq">
        {q.four.map((f, i) => `${i ? ' + ' : ''}${signed(f.value, 2)}×${['9/16', '3/16', '3/16', '1/16'][i]}`).join('')}
        <br />= <b>{num(q.value, 3)}</b>
      </p>
      <Joints {...{ model, joint, onJoint }} />
    </Card>
  );
}

/** One heatmap, its peak, and the way back into the photo. */
export function PeakCard({ x, y, model, photo, src, person, joint, heat, limit, sure, onJoint, onClose }: Base & OfJoint & { heat: Float32Array; limit: number; sure: number }) {
  const { size, resized } = photo.meta;
  const name = short(model.meta.joints[joint]);
  const wide = useMemo(() => stretch(heat, person.inner), [heat, person]);
  const p = useMemo(() => place(wide, person.inner), [wide, person]);
  const [kx, ky] = [size[1] / resized[1], size[0] / resized[0]];
  const [left, top] = person.inner;
  const line = (axis: string, i: number, real: number, whole: number, from: number, k: number, result: number) => (
    <tr>
      <th scope="row">{axis}</th>
      <td>
        ({i} + 0.5) × {num(real, 1)}/{whole} {plus(from, 1)} = {num(result, 1)}
      </td>
      <td>
        × {num(k, 3)} = <b>{num(result * k, 1)}</b>
      </td>
    </tr>
  );
  return (
    <Card x={x} y={y} w={CARD} title={`Where is the ${name}?`} onClose={onClose} foot={`The heatmap is stretched to the size of the box in the resized photo, ${wide.w} × ${wide.h} pixels. The answer is simply the hottest pixel. Half a pixel is added to hit its middle, then the left or top edge of the box, and at last everything is scaled back to the real photo. There is always a hottest pixel, even when the joint is not in the picture, so its height matters too.`}>
      <div className="fr-row" style={{ justifyContent: 'space-evenly' }}>
        <Shown name="Heatmap" note="56 × 56 cells">
          <Pic data={heat} rows={HEAT} cols={HEAT} width={200} limit={limit} label={`Heatmap for ${name}`}>
            <i className="mr-dot" style={{ left: `${((p.col + 0.5) / wide.w) * 100}%`, top: `${((p.row + 0.5) / wide.h) * 100}%` }} />
          </Pic>
        </Shown>
        <span className="fr-op">→</span>
        <Shown name="In the box" note="the same place in the photo">
          <Patch src={src} size={size} box={person.box} most={200}>
            <i className="mr-dot" style={{ left: `${((p.col + 0.5) / wide.w) * 100}%`, top: `${((p.row + 0.5) / wide.h) * 100}%` }} />
          </Patch>
        </Shown>
      </div>
      <table className="kr-way">
        <thead>
          <tr>
            <td />
            <th scope="col">in the resized photo</th>
            <th scope="col">in the photo</th>
          </tr>
        </thead>
        <tbody>
          {line('x', p.col, wide.bw, wide.w, left, kx, p.x)}
          {line('y', p.row, wide.bh, wide.h, top, ky, p.y)}
        </tbody>
      </table>
      <p className="fr-verdict">
        The peak is <b>{num(p.score, 1)}</b> high: {p.score > sure ? 'above' : 'not above'} the joint limit {num(sure, 1)}, so it {p.score > sure ? 'is drawn as a joint' : 'is only drawn as an empty ring'}.
      </p>
      <Joints {...{ model, joint, onJoint }} />
    </Card>
  );
}

/** All 17 joints of a person, with the height of each peak. */
export function JointsCard({ x, y, model, photo, src, person, joint, sure, onJoint, onClose }: Base & OfJoint & { sure: number }) {
  const { size } = photo.meta;
  const scores = person.joints.map((j) => j.score);
  const [lo, hi] = [Math.min(0, ...scores), Math.max(sure, ...scores)];
  const at = (v: number) => ((v - lo) / (hi - lo)) * 100;
  const count = scores.filter((s) => s > sure).length;
  const n = Math.max(person.box[2] - person.box[0], person.box[3] - person.box[1]);
  return (
    <Card x={x} y={y} w={CARD} title={`The 17 joints of person ${person.index + 1}`} onClose={onClose} foot="Left and right are the person's own. The height of a peak is a raw number, not a share. The network does not say which joints are really there. A limit has to do that, and you can move it above the network. The bones are only drawn by this page: the network knows joints, not bones.">
      <div className="fr-row" data-top="">
        <div className="kr-bars">
          {model.meta.joints.map((name, j) => (
            <button key={name} type="button" aria-pressed={j === joint} data-low={scores[j] <= sure || undefined} onClick={() => onJoint(j)}>
              <span>{short(name)}</span>
              <span className="kr-bar">
                <i style={{ left: `${at(Math.min(0, scores[j]))}%`, width: `${Math.abs(at(scores[j]) - at(0))}%` }} data-minus={scores[j] < 0 || undefined} />
                <u style={{ left: `${at(sure)}%` }} />
              </span>
              <span>{num(scores[j], 1)}</span>
            </button>
          ))}
        </div>
        <Shown name={`${count} of 17`} note="peaks above the joint limit">
          <Patch src={src} size={size} box={person.box} most={260}>
            <svg className="fr-over" viewBox={`${person.box[0]} ${person.box[1]} ${person.box[2] - person.box[0]} ${person.box[3] - person.box[1]}`}>
              <Skeleton size={size} joints={person.joints} limit={sure} color={COLORS[person.index]} picked={joint} unit={n / 260} />
            </svg>
          </Patch>
        </Shown>
      </div>
    </Card>
  );
}

/** The experiment: hide one joint and run everything again. */
export function CoverCard({ x, y, model, photo, src, person, joint, sure, onJoint, onClose }: Base & OfJoint & { sure: number }) {
  const { size, covered } = photo.meta;
  const run = covered[joint];
  const before = person.joints[joint];
  const after = run.points?.[joint];
  const name = short(model.meta.joints[joint]);
  const side = Math.sqrt((person.box[2] - person.box[0]) * (person.box[3] - person.box[1]));
  const moved = (j: number) => {
    const p = covered[j].points?.[j];
    return p ? Math.hypot(p[0] - person.joints[j].x, p[1] - person.joints[j].y) / side : null;
  };
  const now = moved(joint);
  const seen = person.joints.map((_, j) => j).filter((j) => person.joints[j].score > sure);
  const kept = seen.filter((j) => (moved(j) ?? 1) < 0.1);
  const joints = run.points?.map(([px, py, score]) => ({ x: px, y: py, score }));
  const w = size[0] === size[1] ? 250 : 300;
  const [a, b, c, d] = run.square as Box;
  return (
    <Card x={x} y={y} w={CARD} title={`Experiment: cover the ${name}`} onClose={onClose} foot="PyTorch ran the whole network again, once per joint of the first person. Each time a grey square lay over the place of that joint. “Near” means closer than a tenth of the size of the box.">
      <div className="fr-row" data-top="">
        <div className="fr-photo" role="img" aria-label={`The photo with a grey square over the ${name}, and the joints found in it`} style={{ width: w, height: (w * size[0]) / size[1], flex: 'none' }}>
          <img src={src} alt="" draggable={false} />
          <svg viewBox={`0 0 ${size[1]} ${size[0]}`} preserveAspectRatio="none" aria-hidden="true">
            <rect x={a} y={b} width={c - a} height={d - b} fill="rgb(124,116,104)" />
            {joints && <Skeleton size={size} joints={joints} limit={sure} color={COLORS[0]} picked={joint} unit={size[1] / w} />}
          </svg>
        </div>
        <div className="kr-run">
          <Joints {...{ model, joint, onJoint }} />
          <table>
            <tbody>
              <tr>
                <td />
                <th scope="col">before</th>
                <th scope="col">covered</th>
              </tr>
              <tr>
                <th scope="row">person</th>
                <td>{pct(person.score)}</td>
                <td>{run.score === null ? 'lost' : pct(run.score)}</td>
              </tr>
              <tr>
                <th scope="row">height of the peak</th>
                <td>{num(before.score, 1)}</td>
                <td>{after ? num(after[2], 1) : 'none'}</td>
              </tr>
              <tr>
                <th scope="row">place</th>
                <td>
                  {num(before.x, 0)}, {num(before.y, 0)}
                </td>
                <td>{after ? `${num(after[0], 0)}, ${num(after[1], 0)}` : 'none'}</td>
              </tr>
            </tbody>
          </table>
          <p className="fr-verdict" role="status">
            {now === null ? (
              'The person is not found any more.'
            ) : (
              <>
                The hidden joint is still placed <b>{now < 0.1 ? 'near' : 'away from'}</b> its old place.
              </>
            )}
          </p>
        </div>
      </div>
      <p className="fr-text" style={{ marginTop: 12 }}>
        {seen.length ? (
          <>
            Of the {seen.length} joints above the limit, <b>{kept.length}</b> stay near their place when they are hidden.
          </>
        ) : (
          'No joint of this person is above the limit.'
        )}
      </p>
    </Card>
  );
}
