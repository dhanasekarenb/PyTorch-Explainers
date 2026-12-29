import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, type Cell } from '../../net';
import { Choice, num, pct } from '../../ui';
import type { Box } from '../faster-rcnn/boxes';
import { PhotoBoxes, Pic, Products, Shown, whole } from '../faster-rcnn/parts';
import { N, headMaps, levelFor, part, pixel, type ModelMeta, type Pasted, type PhotoMeta, type Thing } from './data';
import { CARD, COLORS } from './layout';
import { MaskCanvas } from './MaskCanvas';

interface Base {
  x: number;
  y: number;
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  src: string;
  thing: Thing;
  onClose: () => void;
}
/** What Keypoint R-CNN also has, so it can use the two cards about the first half. */
type Names = { names: string[] };
type Found = Pick<Thing, 'index' | 'label' | 'score' | 'box' | 'inner' | 'proposal'>;
type Sizes = Pick<PhotoMeta, 'size' | 'resized' | 'padded' | 'perLevel'>;
export const title = (m: Names, t: Pick<Thing, 'index' | 'label'>) => `${m.names[t.label]} ${t.index + 1}`;
export const colorFor = (i: number) => COLORS[i % COLORS.length];

/** The part of the photo inside a box, with room for something on top. */
export function Patch({ src, size, box, most = 170, children }: { src: string; size: readonly number[]; box: Box | readonly number[]; most?: number; children?: React.ReactNode }) {
  const [w, h] = [Math.max(1, box[2] - box[0]), Math.max(1, box[3] - box[1])];
  const k = most / Math.max(w, h);
  return (
    <div className="mr-patch" style={{ width: Math.max(8, w * k), height: Math.max(8, h * k) }}>
      <img src={src} alt="" draggable={false} style={{ width: size[1] * k, height: size[0] * k, left: -box[0] * k, top: -box[1] * k }} />
      {children}
    </div>
  );
}

/** One map of the mask head, with the sum behind its middle cell. */
export function LayerCard({ x, y, model, photo, src, thing, layer, row, limits, onRow, onClose }: Base & { layer: number; row: number; limits: number[]; onRow: (r: number) => void }) {
  const m = model.meta;
  const last = layer === 5;
  const maps = useMemo(() => headMaps(photo, last ? 'up' : `head${layer}`, thing.index), [photo, last, layer, thing]);
  const channels = last ? m.up : m.head[layer];
  const middle = last ? { row: 14, col: 14 } : { row: 7, col: 7 };
  const inputs = useMemo(() => (layer === 0 ? null : part(photo.get(last ? 'read4' : `read${layer - 1}`), thing.index)), [photo, last, layer, thing]);
  const weight = layer === 0 ? null : model.get(last ? 'up.weight' : `conv${layer - 1}.weight`).data;
  const bias = layer === 0 ? 0 : model.get(last ? 'up.bias' : `conv${layer - 1}.bias`).data[row];
  const sum = inputs && weight ? inputs.reduce((t, v, i) => t + v * weight[row * inputs.length + i], bias) : 0;
  const names = ['The crop, 14 × 14', 'Mask layer 1', 'Mask layer 2', 'Mask layer 3', 'Mask layer 4', 'Twice as fine'];
  const foot = [
    `The final box is cut out of level ${thing.level} of the pyramid with RoIAlign, as in Faster R-CNN. For the mask it is cut finer: 14 × 14 cells instead of 7 × 7, because the shape needs more detail than the name.`,
    'A 3×3 filter over all 256 maps, so each sum has 9 × 256 = 2,304 products. The maps stay 14 × 14. Nothing is flattened: every cell still belongs to one place in the box.',
    'The same again. With every layer a cell learns about a wider part of the box.',
    'The third of four equal layers.',
    'After the last of the four layers each cell has seen 9 × 9 cells of the crop.',
    'This layer turns every cell into 2 × 2 cells, each with 256 weights of its own. It is called a transposed convolution. Now there are 28 × 28 cells.',
  ][layer];
  return (
    <Card x={x} y={y} w={CARD} title={`${names[layer]}, map ${channels[row]}`} onClose={onClose} foot={foot}>
      <div className="fr-row" style={{ justifyContent: 'center', gap: 36 }}>
        <Shown name={title(m, thing)} note="the box in the photo">
          <Patch src={src} size={photo.meta.size} box={thing.box} most={150} />
        </Shown>
        <span className="fr-op">→</span>
        <Shown name={`Map ${channels[row]}`} note={`${maps.cols} × ${maps.rows}, one of 256`}>
          <Pic data={maps.maps[row]} rows={maps.rows} cols={maps.cols} width={150} limit={limits[layer]} at={layer ? middle : null} label="The map" />
        </Shown>
      </div>
      {inputs && weight && (
        <>
          <Products inputs={inputs} weights={weight} from={row * inputs.length} bias={bias} unit="input" name="sum" restart={`${layer}-${row}-${thing.index}`} />
          <p className="fr-eq">
            ReLU: max(0, {num(sum, 3)}) = <b>{num(Math.max(0, sum), 3)}</b>, the marked cell
          </p>
        </>
      )}
      <div className="fr-small" style={{ marginTop: 10 }}>
        <Choice label="Map" value={row} onChange={onRow} options={channels.map((c, i) => ({ value: i, label: c }))} />
      </div>
    </Card>
  );
}

/** One cell of the mask. */
export function CellCard({ x, y, model, photo, thing, limit, onClose }: Base & { limit: number }) {
  const m = model.meta;
  const [at, setAt] = useState<Cell>({ row: 2, col: 2 });
  const near = (v: number) => m.cells.reduce((a, c, i) => (Math.abs(c - v) < Math.abs(m.cells[a] - v) ? i : a), 0);
  const inputs = useMemo(() => part(photo.get('cells'), thing.index, at.row * 5 + at.col), [photo, thing, at]);
  const bias = model.get('mask.bias').data[thing.label];
  const cell = { row: m.cells[at.row], col: m.cells[at.col] };
  const k = cell.row * N + cell.col;
  const v = thing.logits[k];
  return (
    <Card x={x} y={y} w={CARD} title={`One cell of the mask for “${m.names[thing.label]}”`} onClose={onClose} foot="Point at the mask to choose one of 25 cells, marked with dots. Every cell is its own yes or no question: does this place belong to the object? The 256 weights are the same for all cells of a class.">
      <div className="fr-row" style={{ justifyContent: 'center' }}>
        <Pic data={thing.mask} rows={N} cols={N} width={196} scale="share" limit={1} at={cell} onCell={(c) => (near(c.row) !== at.row || near(c.col) !== at.col) && setAt({ row: near(c.row), col: near(c.col) })} label="The mask">
          <svg className="fr-over" viewBox="0 0 28 28" aria-hidden="true">
            {m.cells.flatMap((r) => m.cells.map((c) => <circle key={`${r}-${c}`} cx={c + 0.5} cy={r + 0.5} r={0.35} fill="var(--mark)" stroke="var(--mark-ink)" strokeWidth={0.12} />))}
          </svg>
        </Pic>
      </div>
      <Products inputs={inputs} weights={model.get('mask.weight').data} from={thing.label * 256} bias={bias} unit="map" name="score" restart={`${thing.index}-${k}`} />
      <p className="fr-eq">
        sigmoid: 1 ÷ (1 + e<sup>{num(-v, 3)}</sup>) = <b>{num(thing.mask[k], 3)}</b>
        <br />
        {num(thing.mask[k], 3)} is {thing.mask[k] > limit ? 'above' : 'not above'} the limit {num(limit)}: {thing.mask[k] > limit ? 'part of the object' : 'not the object'}
      </p>
    </Card>
  );
}

/** A mask for every class, and only one is used. */
export function ClassCard({ x, y, model, photo, thing, row, masks, onRow, onClose }: Base & { row: number; masks: Float32Array[]; onRow: (r: number) => void }) {
  const m = model.meta;
  const classes = photo.meta.classes[thing.index];
  const name = m.names[classes[row]];
  const above = masks[row].reduce((t, v) => t + (v > 0.5 ? 1 : 0), 0);
  return (
    <Card x={x} y={y} w={CARD} title="A mask for every class" onClose={onClose} foot={`The mask head draws 91 masks for each object, one per class, and does not decide which one is right. Ten are shown: the object's own class and the next likely ones. The masks do not compete, because each cell uses a sigmoid and not a softmax over the classes.`}>
      <div className="mr-ten">
        {classes.map((c, i) => (
          <button key={c} type="button" aria-pressed={i === row} data-own={i === 0 || undefined} onClick={() => onRow(i)}>
            <Pic data={masks[i]} rows={N} cols={N} width={86} scale="share" limit={1} label={`Mask for ${m.names[c]}`} />
            {m.names[c]}
          </button>
        ))}
      </div>
      <p className="fr-verdict">
        {row === 0 ? (
          <>
            The box head named this object <b>{name}</b> with {pct(thing.score)}, so this mask is used. The other 90 are thrown away.
          </>
        ) : (
          <>
            If the name were <b>{name}</b>, this mask would be used instead. It has {above} of 784 cells above 0.5.
          </>
        )}
      </p>
    </Card>
  );
}

/** From 28 × 28 back to the pixels of the photo. */
export function PasteCard({ x, y, model, photo, src, thing, pasted, limit, onClose }: Base & { pasted: Pasted; limit: number }) {
  const { frame } = pasted;
  const [at, setAt] = useState<[number, number] | null>(null);
  const [px, py] = at ?? [pasted.x + (pasted.w >> 1), pasted.y + (pasted.h >> 1)];
  const p = pixel(thing.mask, frame, px, py);
  const wide = useMemo(() => {
    const a = new Float32Array(900);
    for (let r = 0; r < N; r++) a.set(thing.mask.subarray(r * N, (r + 1) * N), (r + 1) * 30 + 1);
    return a;
  }, [thing]);
  const count = useMemo(() => pasted.value.reduce((t, v) => t + (v > limit ? 1 : 0), 0), [pasted, limit]);
  const box = [pasted.x, pasted.y, pasted.x + pasted.w, pasted.y + pasted.h];
  const move = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor((v / s) * n)));
    setAt([pasted.x + f(ev.clientX - b.left, b.width, pasted.w), pasted.y + f(ev.clientY - b.top, b.height, pasted.h)]);
  };
  return (
    <Card x={x} y={y} w={CARD} title={`Pasted into the photo: ${title(model.meta, thing)}`} onClose={onClose} foot={`The mask gets a border of one empty cell and is stretched to the size of its box, ${frame.w} × ${frame.h} pixels here. Each pixel mixes the four cells around it. Then every pixel above the limit belongs to the object. Move the mask limit above the network to make the shape smaller or larger.`}>
      <div className="fr-row" style={{ justifyContent: 'space-evenly' }}>
        <Shown name="The mask with its border" note="30 × 30 cells">
          <Pic data={wide} rows={30} cols={30} width={216} scale="share" limit={1} label="The mask with its border">
            <span className="nx-window" style={{ left: `${(p.four[0].col / 30) * 100}%`, top: `${(p.four[0].row / 30) * 100}%`, width: `${((p.four[3].col - p.four[0].col + 1) / 30) * 100}%`, height: `${((p.four[3].row - p.four[0].row + 1) / 30) * 100}%` }} />
          </Pic>
        </Shown>
        <span className="fr-op">→</span>
        <Shown name="In the photo" note={`${whole(count)} pixels above ${num(limit)}`}>
          <div onPointerMove={move} onPointerDown={move} style={{ cursor: 'crosshair', position: 'relative' }}>
            <Patch src={src} size={photo.meta.size} box={box} most={216}>
              <MaskCanvas width={pasted.w} height={pasted.h} things={[{ pasted, color: colorFor(thing.index), x: 0, y: 0 }]} limit={limit} />
            </Patch>
            <i className="mr-dot" style={{ left: `${((px - pasted.x + 0.5) / pasted.w) * 100}%`, top: `${((py - pasted.y + 0.5) / pasted.h) * 100}%` }} />
          </div>
        </Shown>
      </div>
      <p className="fr-eq">
        pixel {px}, {py}: {p.four.map((q) => `${num(q.value)}×${num(q.share)}`).join(' + ')}
        <br />= <b>{num(p.value, 3)}</b>
        <br />
        {p.value > limit ? `above ${num(limit)}: part of the object` : `not above ${num(limit)}: left out`}
      </p>
    </Card>
  );
}

/** Which level a box is cut from. */
export function LevelCard({ x, y, model: m, photo, things, level, map, limit, onClose }: { x: number; y: number; model: Names; photo: Pack<Sizes>; things: Found[]; level: number; map: { data: Float32Array; rows: number; cols: number; channel: number }; limit: number; onClose: () => void }) {
  const { perLevel, padded } = photo.meta;
  const step = Math.round(padded[1] / map.cols);
  const list = things.slice(0, 6);
  return (
    <Card x={x} y={y} w={CARD} title={`Level ${level + 1} of the pyramid`} onClose={onClose} foot={`Small things need fine maps, large things need cells that have seen a lot. That is why each level looks for its own size of object. ${level === 4 ? 'The last level only proposes regions. Nothing is cut out of it.' : ''} See Faster R-CNN for anchors and proposals.`}>
      <div className="fr-row" data-top="">
        <Shown name={`Map ${map.channel}`} note={`${map.cols} × ${map.rows} cells`}>
          <Pic data={map.data} rows={map.rows} cols={map.cols} width={230} limit={limit} label="The map" />
        </Shown>
        <p className="fr-text" style={{ flex: 1 }}>
          One cell here stands for {step} × {step} pixels. The anchors of this level have size {[32, 64, 128, 256, 512][level]}. In this photo it gave <b>{perLevel[level]}</b> of the 1,000 proposals.
        </p>
      </div>
      <p className="fr-text" style={{ margin: '12px 0 6px' }}>
        <b>Which level is an object cut from?</b> 3 + log₂(side ÷ 224), rounded down, from 1 to 4. The side is the square root of the area of the box.
      </p>
      <table className="fr-sum">
        <tbody>
          {list.map((t) => {
            const l = levelFor(t.inner);
            return (
              <tr key={t.index} data-now={l.level === level + 1 || undefined}>
                <td>{title(m, t)}</td>
                <td>
                  3 + log₂({num(l.side, 0)} ÷ 224) = {num(l.exact)}
                </td>
                <td>level {l.level}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </Card>
  );
}

/** What came before the mask: anchor, proposal, final box. */
export function BoxCard({ x, y, model: m, photo, src, thing, next, onClose }: { x: number; y: number; model: Names; photo: Pack<Sizes>; src: string; thing: Found; next: string; onClose: () => void }) {
  const { size, resized } = photo.meta;
  const p = thing.proposal;
  const back = (b: Box): Box => [(b[0] * size[1]) / resized[1], (b[1] * size[0]) / resized[0], (b[2] * size[1]) / resized[1], (b[3] * size[0]) / resized[0]];
  const [step, setStep] = useState(2);
  const steps = [
    { value: 0, label: 'Anchor', box: back(p.anchor), text: `A fixed box of level ${p.level + 1}, at row ${p.row} and column ${p.col}.` },
    { value: 1, label: 'Proposal', box: back(p.box), text: `Moved to fit. Objectness ${pct(p.score)}: there is something here.` },
    { value: 2, label: 'Final box', box: thing.box, text: `Moved once more and named: ${m.names[thing.label]}, ${pct(thing.score)}.` },
  ];
  return (
    <Card x={x} y={y} w={CARD} title={`How ${title(m, thing)} was found`} onClose={onClose} foot={<>This half is Faster R-CNN with a larger backbone. Its explainer shows every sum: <a href="/faster-rcnn/">Faster R-CNN</a>. {next}</>}>
      <div className="fr-row" data-top="">
        <PhotoBoxes src={src} size={size} width={size[0] === size[1] ? 260 : 320} faded label="Anchor, proposal and final box" boxes={steps.map((s) => ({ box: s.box, strong: s.value === step, dash: s.value < step, faint: s.value > step }))} />
        <div className="fr-picks" style={{ flex: 1 }}>
          {steps.map((s) => (
            <button key={s.value} type="button" aria-pressed={s.value === step} onClick={() => setStep(s.value)}>
              <b>{s.label}</b>
              {s.text}
            </button>
          ))}
        </div>
      </div>
    </Card>
  );
}

/** The experiment: one level may not propose regions. */
export function WithoutCard({ x, y, model, photo, src, things, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; src: string; things: Thing[]; onClose: () => void }) {
  const m = model.meta;
  const { size, without, perLevel } = photo.meta;
  const full = things.filter((t) => t.score > 0.5).map((t) => ({ l: t.label, s: t.score, box: t.box }));
  const runs = [full, ...without.map((r) => r.labels.map((l, i) => ({ l, s: r.scores[i], box: r.boxes[i] })))];
  const lose = (i: number) => full.length - runs[i].length;
  const [at, setAt] = useState(() => Math.max(1, runs.findIndex((_, i) => i > 0 && lose(i) === Math.max(...runs.slice(1).map((_, j) => lose(j + 1))))));
  const words = (r: typeof full) => r.map((d) => `${m.names[d.l]} ${pct(d.s)}`).join(', ') || 'nothing';
  return (
    <Card x={x} y={y} w={CARD} title="Experiment: take one level out" onClose={onClose} foot="PyTorch ran the second half again, five times. Each time the proposals of one level were thrown away; objects could still be cut from it. Answers above 50% are listed. A neighbouring level often finds the same object, but not always.">
      <div className="fr-row" data-top="">
        <table className="fr-runs">
          <thead>
            <tr>
              <th scope="col">Without</th>
              <th scope="col">Lost proposals</th>
              <th scope="col">Answers left</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r, i) => (
              <tr key={i} data-on={i === at || undefined}>
                <td>
                  <button type="button" aria-pressed={i === at} onClick={() => setAt(i)}>
                    {i ? `Level ${i}` : 'Nothing'}
                  </button>
                </td>
                <td>{i ? perLevel[i - 1] : 0}</td>
                <td>{words(r)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <PhotoBoxes src={src} size={size} width={200} faded label="The answers of this run" boxes={runs[at].map((d) => ({ box: d.box, strong: true }))} />
      </div>
      <p className="fr-verdict" role="status">
        {at === 0 ? `The whole network finds ${full.length} ${full.length === 1 ? 'object' : 'objects'}.` : lose(at) > 0 ? <>Without level {at} the network loses <b>{lose(at)} of {full.length}</b>.</> : `Without level ${at} the network still finds as many objects as before.`}
      </p>
    </Card>
  );
}
