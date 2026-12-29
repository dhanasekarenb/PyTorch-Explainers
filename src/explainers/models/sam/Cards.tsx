import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { maxAbs, num, pct } from '../../ui';
import { Mark, Pic, Shown, plus, usePaint, whole } from '../unet/parts';
import { NUMBERS, areaOf, codeAll, codeOf, inside, pairAt, part, pixelOf, type Meta, type Shot, type Totals } from './model';
import { Mask, Photo, Point, Shares } from './parts';

interface Base {
  x: number;
  y: number;
  shot: Pack<Shot>;
  onClose: () => void;
}
interface WithModel extends Base {
  model: Pack<Meta>;
}
const COLOURS = ['red', 'green', 'blue'];

/** The patch under the first point times one filter. */
export function PatchCard({ x, y, model, shot, id, k, onClose }: WithModel & { id: string; k: number }) {
  const s = shot.meta;
  const [colour, setColour] = useState(0);
  const parts = COLOURS.map((_, c) => {
    const w = part(model, 'filters', k, c);
    return part(shot, 'pixels', c).reduce((t, v, i) => t + v * w[i], 0);
  });
  const bias = model.get('filterBias').data[k];
  return (
    <Card x={x} y={y} w={600} title="Cut the photo into small patches" onClose={onClose} foot={`The photo is enlarged to 1,024 pixels on its long side and cut into patches of 16 × 16. Each of 768 filters gives one number per patch. This is filter ${model.meta.filters[k]}, for the patch under the first point.`}>
      <div className="un-row">
        <Photo pack={shot} id={id} w={170} label="The photo">
          <Mark row={s.place[0]} col={s.place[1]} rows={s.h / 16} cols={64} />
        </Photo>
        <Shown name={`patch, ${COLOURS[colour]}`} note="16 × 16 values">
          <Pic data={part(shot, 'pixels', colour)} rows={16} cols={16} size={104} label="Patch values" />
        </Shown>
        <span>×</span>
        <Shown name="filter" note="16 × 16 weights">
          <Pic data={part(model, 'filters', k, colour)} rows={16} cols={16} size={104} scale="weight" label="Filter weights" />
        </Shown>
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Colour</th>
            <th scope="col">256 products add</th>
          </tr>
        </thead>
        <tbody>
          {parts.map((v, c) => (
            <tr key={c}>
              <td>
                <button type="button" aria-pressed={c === colour} onClick={() => setColour(c)}>
                  {COLOURS[c]}
                </button>
              </td>
              <td>{num(v, 3)}</td>
            </tr>
          ))}
          <tr>
            <td>Bias</td>
            <td>{num(bias, 3)}</td>
          </tr>
          <tr data-sum="">
            <td>Sum</td>
            <td>{num(parts.reduce((a, b) => a + b, 0) + bias, 3)}</td>
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

/** The biggest shares, for an encoder layer or for a mask. */
function ShareTable({ data, rows }: { data: Float32Array; rows: number }) {
  const paint = usePaint();
  const order = Array.from(data.keys())
    .sort((a, b) => data[b] - data[a])
    .slice(0, 5);
  const all = data.reduce((a, b) => a + b, 0);
  const top = order.reduce((t, i) => t + data[i], 0);
  const show = (v: number) => `${(v * 100).toFixed(2)}%`;
  return (
    <table className="un-table">
      <thead>
        <tr>
          <th scope="col">Patch</th>
          <th scope="col">Share</th>
        </tr>
      </thead>
      <tbody>
        {order.map((i) => (
          <tr key={i}>
            <td className="sa-plain">
              row {Math.floor(i / 64) + 1}, column {(i % 64) + 1}
            </td>
            <td>
              <span className="sa-share" style={paint(data[i] / data[order[0]], 'share')}>
                {show(data[i])}
              </span>
            </td>
          </tr>
        ))}
        <tr>
          <td className="sa-plain">all others on the photo</td>
          <td>{show(all - top)}</td>
        </tr>
        {all < 0.9995 && (
          <tr>
            <td className="sa-plain">empty area around the photo</td>
            <td>{show(1 - all)}</td>
          </tr>
        )}
        <tr data-sum="">
          <td className="sa-plain">Together ({whole(rows * 64)} patches of photo)</td>
          <td>100%</td>
        </tr>
      </tbody>
    </table>
  );
}
export function LayerCard({ x, y, model, shot, id, layer, onLayer, onClose }: WithModel & { id: string; layer: number; onLayer: (l: number) => void }) {
  const m = model.meta;
  const s = shot.meta;
  const data = part(shot, 'shares', layer);
  return (
    <Card x={x} y={y} w={640} title={`Encoder layer ${layer + 1}: ${m.everywhere.includes(layer) ? 'look everywhere' : 'look in one window'}`} onClose={onClose} foot={`Layers ${m.everywhere.map((l) => l + 1).join(', ')} look at the whole picture. The other eight look only inside windows of ${m.window} × ${m.window} patches, which is much cheaper: ${m.window * m.window} places instead of 4,096.`}>
      <div className="sa-two">
        <Photo pack={shot} id={id} w={330} label="Where the marked patch looks">
          <Shares data={data} rows={s.mapRows} cols={64} />
          <Mark row={s.place[0]} col={s.place[1]} rows={s.h / 16} cols={64} />
        </Photo>
        <ShareTable data={data} rows={s.mapRows} />
      </div>
      <p className="sa-gap">
        Layer{' '}
        <select value={layer} aria-label="Layer" onChange={(ev) => onLayer(Number(ev.target.value))}>
          {Array.from({ length: 12 }, (_, i) => (
            <option key={i} value={i}>
              {i + 1}
            </option>
          ))}
        </select>{' '}
        The marked patch collects a lot from light places and little from dark ones. Shares are averaged over 12 heads.
      </p>
    </Card>
  );
}
export function LookCard({ x, y, shot, id, layer, mask, onClose }: Base & { id: string; layer: number; mask: number }) {
  const data = part(shot, 'looks', layer, mask);
  return (
    <Card x={x} y={y} w={640} title={`Decoder layer ${layer + 1}: mask ${mask + 1} searches the photo`} onClose={onClose} foot="Three learned lists stand for the three masks. They read the point, then collect from the memory of the photo. The memory also reads them back. This happens twice. Shares are averaged over 8 heads.">
      <div className="sa-two">
        <Photo pack={shot} id={id} w={330} label="Where this mask looks">
          <Shares data={data} rows={shot.meta.mapRows} cols={64} />
          <Point pack={shot} i={shot.meta.first} />
        </Photo>
        <ShareTable data={data} rows={shot.meta.mapRows} />
      </div>
    </Card>
  );
}

export function MemoryCard({ x, y, model, shot, onClose }: WithModel) {
  const { counts: c, ms } = model.meta;
  return (
    <Card x={x} y={y} w={600} title="The memory of the photo" onClose={onClose} foot={`Measured here on a small graphics card, with PyTorch. The time per point is an average over ${shot.meta.points.length} points, sent 16 at a time, so one single point takes longer.`}>
      <p>
        After 12 layers, two small filter layers shrink the 768 numbers of each patch to 256. The result, 64 × 64 × 256 = 1,048,576 numbers, is kept. Every new point
        uses the same memory. That is SAM’s trick: think hard once, then answer quickly.
      </p>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Part</th>
            <th scope="col">Runs</th>
            <th scope="col">Learned numbers</th>
            <th scope="col">Time</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td className="sa-plain">Encoder</td>
            <td className="sa-plain">once per photo</td>
            <td>{whole(c.encoder)}</td>
            <td>{num(ms.encoder, 0)} ms</td>
          </tr>
          <tr>
            <td className="sa-plain">Point and decoder</td>
            <td className="sa-plain">for every point</td>
            <td>{whole(c.prompt + c.decoder)}</td>
            <td>{num(ms.point, 1)} ms</td>
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

/** A point becomes 256 numbers. Computed in the browser for any point. */
export function CodeCard({ x, y, model, shot, id, point, onClose }: WithModel & { id: string; point: number }) {
  const at = shot.meta.points[point];
  const [i, setI] = useState(5);
  const c = codeOf(model, at, i, 'yes');
  const rows = shot.meta.mapRows;
  const wave = useMemo(() => Float32Array.from({ length: rows * 64 }, (_, k) => codeOf(model, [((k % 64) + 0.5) * 16, (Math.floor(k / 64) + 0.5) * 16], i, 'yes').wave), [model, i, rows]);
  return (
    <Card x={x} y={y} w={640} title="A point becomes 256 numbers" onClose={onClose} foot="Each of the 256 numbers is a wave over the picture with its own direction and width. Together they tell the place exactly. The learned part is the same for every point of the same kind: there is one list for “this” and one for “not this”.">
      <div className="un-row">
        <Shown name="the point" note={`${whole(at[0])} across, ${whole(at[1])} down`}>
          <Photo pack={shot} id={id} w={180} label="The photo with the point">
            <Point pack={shot} i={point} />
          </Photo>
        </Shown>
        <Shown name={`wave ${i}`} note="its value at every place">
          <span className="sa-photo" style={{ width: 180, height: (180 * rows) / 64 }}>
            <Pic data={wave} rows={rows} cols={64} size={180} limit={1} label="The wave" />
            <Point pack={shot} i={point} />
          </span>
        </Shown>
        <Shown name="all 256" note={`number ${i}: click another`}>
          <Pic data={codeAll(model, at, 'yes')} rows={16} cols={16} size={121} at={{ row: Math.floor(i / 16), col: i % 16 }} onCell={(q) => setI(Math.min(NUMBERS - 1, q.row * 16 + q.col))} label="All 256 numbers" />
        </Shown>
      </div>
      <p className="un-eq">
        place from −1 to 1: across {num(c.across, 3)}, down {num(c.down, 3)}
        <br />
        turn = 2π × ({num(c.across, 3)} × {num(c.a, 3)} {plus(c.down)} × {num(c.b, 3)}) = {num(c.turn, 3)}
        <br />
        {i < 128 ? 'sin' : 'cos'}({num(c.turn, 3)}) {plus(c.learned)} = <b>{num(c.value, 3)}</b>
      </p>
    </Card>
  );
}

/** One pixel of a mask is a sum of 32 products. */
export function PixelCard({ x, y, shot, mask, onMask, onClose }: Base & { mask: number; onMask: (m: number) => void }) {
  const s = shot.meta;
  const [, rows, cols] = shot.get('up').shape;
  const [cell, setCell] = useState({ row: Math.min(rows - 1, Math.floor(s.points[s.first][1] / 16)), col: Math.floor(s.points[s.first][0] / 16) });
  const all = pixelOf(shot, s.first, mask, cell.row * cols + cell.col);
  const order = all.map((_, i) => i).sort((a, b) => Math.abs(all[b].adds) - Math.abs(all[a].adds));
  const [own, setOwn] = useState<number | null>(null);
  const chosen = own ?? order[0];
  const total = all.reduce((t, q) => t + q.adds, 0);
  const map = useMemo(() => Float32Array.from({ length: rows * cols }, (_, c) => pixelOf(shot, s.first, mask, c).reduce((t, q) => t + q.adds, 0)), [shot, s.first, mask, rows, cols]);
  return (
    <Card x={x} y={y} w={660} title={`Mask ${mask + 1}: 32 maps, 32 weights`} onClose={onClose} foot="The memory is enlarged to 32 maps of 256 × 256. They are the same for all three masks. Each mask only brings its own 32 weights. Where the sum is above 0, the pixel belongs to the mask. We draw every fourth pixel.">
      <div className="un-row">
        <Shown name={`map ${chosen}`} note={`${num(all[chosen].value, 3)} here`}>
          <Pic data={part(shot, 'up', chosen)} rows={rows} cols={cols} size={190} at={cell} onCell={setCell} label="One of the 32 maps" />
        </Shown>
        <Shown name="32 weights" note={`weight ${chosen}: ${num(all[chosen].weight, 3)}`}>
          <Pic data={Float32Array.from(all, (q) => q.weight)} rows={8} cols={4} size={64} scale="weight" at={{ row: Math.floor(chosen / 4), col: chosen % 4 }} onCell={(q) => setOwn(q.row * 4 + q.col)} label="The mask's 32 weights" />
        </Shown>
        <Shown name="sum of all 32" note={`${num(total, 2)} here`}>
          <Pic data={map} rows={rows} cols={cols} size={190} limit={maxAbs(map) * 0.6} at={cell} onCell={setCell} label="The mask before the cut at 0" />
        </Shown>
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Map</th>
            <th scope="col">Value × weight</th>
            <th scope="col">What it adds</th>
          </tr>
        </thead>
        <tbody>
          {order.slice(0, 4).map((i) => (
            <tr key={i}>
              <td>
                <button type="button" aria-pressed={i === chosen} onClick={() => setOwn(i)}>
                  map {i}
                </button>
              </td>
              <td>
                {num(all[i].value, 3)} × {num(all[i].weight, 3)}
              </td>
              <td>{num(all[i].adds, 3)}</td>
            </tr>
          ))}
          <tr>
            <td>the other 28</td>
            <td />
            <td>{num(order.slice(4).reduce((t, i) => t + all[i].adds, 0), 3)}</td>
          </tr>
          <tr data-sum="">
            <td>Sum</td>
            <td />
            <td>{num(total, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="un-eq">
        {num(total, 3)} {total > 0 ? '> 0' : '≤ 0'}: <b>{total > 0 ? 'in the mask' : 'not in the mask'}</b>
      </p>
      <p className="un-act sa-which">
        {[0, 1, 2].map((k) => (
          <button key={k} type="button" className="xp-btn" disabled={k === mask} onClick={() => onMask(k)}>
            Mask {k + 1}
          </button>
        ))}
      </p>
    </Card>
  );
}

/** The network's own guess of how good each mask is. */
export function ScoreCard({ x, y, model, shot, mask, onClose }: WithModel & { mask: number }) {
  const v = shot.get('scoreIn').data as Float32Array;
  const w = part(model, 'score.w', mask + 1);
  const adds = Array.from(v, (a, i) => a * w[i]);
  const bias = model.get('score.b').data[mask + 1];
  const order = adds.map((_, i) => i).sort((a, b) => Math.abs(adds[b]) - Math.abs(adds[a]));
  return (
    <Card x={x} y={y} w={560} title={`How good is mask ${mask + 1}?`} onClose={onClose} foot="In training, SAM learned to predict how well its mask overlaps the correct one: 1 means a perfect fit. It is only a guess by the network, and nothing keeps it exactly below 1.">
      <div className="un-row">
        <Shown name="256 values" note="from a list that watches quality">
          <Pic data={v} rows={16} cols={16} size={130} label="Values" />
        </Shown>
        <span>×</span>
        <Shown name="256 weights" note={`for mask ${mask + 1}`}>
          <Pic data={w} rows={16} cols={16} size={130} scale="weight" label="Weights" />
        </Shown>
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Strongest products</th>
            <th scope="col">What it adds</th>
          </tr>
        </thead>
        <tbody>
          {order.slice(0, 3).map((i) => (
            <tr key={i}>
              <td>
                {num(v[i], 3)} × {num(w[i], 3)}
              </td>
              <td>{num(adds[i], 3)}</td>
            </tr>
          ))}
          <tr>
            <td>the other 253</td>
            <td>{num(order.slice(3).reduce((t, i) => t + adds[i], 0), 3)}</td>
          </tr>
          <tr>
            <td>Bias</td>
            <td>{num(bias, 3)}</td>
          </tr>
          <tr data-sum="">
            <td>Predicted overlap</td>
            <td>{num(adds.reduce((a, b) => a + b, 0) + bias, 3)}</td>
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

/** The experiment: a second point that says "not this". */
export function NotCard({ x, y, shot, id, second, totals, onSecond, onClose }: Base & { id: string; second: number; totals: Totals; onSecond: (i: number) => void }) {
  const s = shot.meta;
  const pairs = useMemo(() => s.points.map((_, i) => pairAt(shot, i)), [shot, s]);
  const areas = useMemo(() => pairs.map(areaOf), [pairs]);
  const alone = pairs[s.first];
  const paint = usePaint();
  const scores = shot.get('pairScores').data;
  const before = areas[s.first];
  const own = second === s.first;
  return (
    <Card x={x} y={y} w={700} title="What if we add “not this”?" onClose={onClose} foot={`Real runs in PyTorch: ${s.points.length - 1} second points for each photo. With more than one point SAM gives only one mask, made by a fourth list, because two points leave less doubt.`}>
      <div className="un-row">
        <Shown name="only the first point" note={`${pct(before)} of the photo, score ${num(scores[s.first])}`}>
          <Photo pack={shot} id={id} w={300} label="The mask from the first point alone">
            <Mask mask={alone} rows={s.maskRows} />
            <Point pack={shot} i={s.first} />
          </Photo>
        </Shown>
        <Shown name={own ? 'click to add “not this”' : 'with “not this”'} note={own ? 'or use the grid below' : `${pct(areas[second])} of the photo, score ${num(scores[second])}`}>
          <Photo pack={shot} id={id} w={300} label="The mask with the second point. Click to move it" onPoint={onSecond}>
            <Mask mask={pairs[second]} rows={s.maskRows} />
            <Point pack={shot} i={s.first} />
            {!own && <Point pack={shot} i={second} no />}
          </Photo>
        </Shown>
      </div>
      <p className="sa-gap">Every second point at once. The number is how much of the photo the new mask covers, in percent. A frame means: this place was inside the first mask.</p>
      <div className="sa-grid" style={{ gridTemplateColumns: `repeat(${s.cols}, 1fr)` }}>
        {areas.map((a, i) => (
          <button key={i} type="button" aria-pressed={i === second} aria-label={`Second point ${i + 1}: ${pct(a)}`} data-in={(i !== s.first && inside(shot, alone, i)) || undefined} style={paint(Math.min(1, a / before / 2), 'share')} onClick={() => onSecond(i)}>
            {i === s.first ? '+' : a >= 0.1 ? Math.round(a * 100) : (a * 100).toFixed(1)}
          </button>
        ))}
      </div>
      <p className="sa-gap">
        {s.asked ? `Here ${s.asked} second points lay inside the first mask. SAM gave up that place in ${s.obeyed} of them, and kept the first point in ${s.keptFirst}.` : 'Here no other point of the grid lay inside the first mask.'}{' '}
        Over all five photos: gave it up in {totals.obeyed} of {totals.asked}, kept the first point in {totals.keptFirst} of {totals.asked}.
      </p>
    </Card>
  );
}
