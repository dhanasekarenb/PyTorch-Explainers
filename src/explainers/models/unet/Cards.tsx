import { useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, type Cell } from '../../net';
import { maxAbs, num, pct } from '../../ui';
import { layerName, stepOf, type Judged, type Meta, type Run, type Step } from './model';
import { mapOf, readConv, readGrow } from './nn';
import { Mark, PartsTable, Pic, Products, Shown, plus, strongest, useWalk, whole } from './parts';

export const CARD = 580;
interface Base {
  x: number;
  y: number;
  pack: Pack<Meta>;
  run: Run;
  onClose: () => void;
}
const LEVEL = ['top level', 'second level', 'third level', 'bottom'];
/** Where a map read by a layer came from. */
function source(s: Step, m: Meta, map: number) {
  if (s.key === 'down0.one') return 'the picture';
  if (s.side === 'up' && s.role === 'one') return map < m.widths[s.level] ? `enlarged map ${map}` : `bridge map ${map - m.widths[s.level]}`;
  return `map ${map}`;
}

/** Any 3×3 layer: nine products per map it reads, all added, rescaled, ReLU. */
export function LayerCard({ x, y, pack, run, step, map, cut, onClose }: Base & { step: Step; map: number; cut: boolean }) {
  const n = layerName(step);
  const from = run.read[step.key];
  const out = run.out[step.key];
  const walk = useWalk(out.h, out.w, `${step.key}-${map}`, mapOf(out, map));
  const parts = readConv(from, pack.get(n.conv).data, 3, 1, 1, map, walk.at.row, walk.at.col);
  const [own, setOwn] = useState<number | null>(null);
  const chosen = own !== null && own < from.c ? own : strongest(parts);
  const z = parts.reduce((t, p) => t + p.adds, 0);
  const [slope, shift] = [pack.get(`${n.norm}.slope`).data[map], pack.get(`${n.norm}.shift`).data[map]];
  const value = mapOf(out, map)[walk.at.row * out.w + walk.at.col];
  const name = (i: number) => source(step, pack.meta, i);
  const limit = maxAbs(from.d);
  return (
    <Card
      x={x}
      y={y}
      w={CARD}
      title={`3×3 layer, map ${map}`}
      onClose={onClose}
      playing={walk.playing}
      onPlay={walk.toggle}
      foot={
        step.side === 'up' && step.role === 'one'
          ? `This layer reads two piles: maps enlarged from below, and maps that came over the bridge${cut ? ', which is cut now, so they are 0' : ''}.`
          : 'The same nine weights slide over the whole map. Pick another map in the table, or point at a picture to choose a place.'
      }
    >
      <div className="un-row">
        <Shown name={name(chosen)} note={`${from.h} × ${from.w}`}>
          <Pic data={mapOf(from, chosen)} rows={from.h} cols={from.w} size={138} limit={limit} at={walk.at} onCell={walk.set} label={`Input, ${name(chosen)}`}>
            <Mark row={walk.at.row - 1} col={walk.at.col - 1} rows={from.h} cols={from.w} h={3} w={3} />
          </Pic>
        </Shown>
        <Shown name={`nine products = ${num(parts[chosen].adds, 3)}`} note="value × weight">
          <Products cells={parts[chosen].cells} across={3} />
        </Shown>
        <Shown name="Result" note={`${out.h} × ${out.w}`}>
          <Pic data={mapOf(out, map)} rows={out.h} cols={out.w} size={138} at={walk.at} onCell={walk.set} label="Result" />
        </Shown>
      </div>
      <PartsTable
        parts={parts}
        chosen={chosen}
        onChoose={setOwn}
        nameOf={name}
        mapOf={(i) => mapOf(from, i)}
        rows={from.h}
        cols={from.w}
        limit={limit}
        total={
          <tr data-sum="">
            <td>Sum</td>
            <td>{num(z, 3)}</td>
          </tr>
        }
      />
      <p className="un-eq">
        rescale, then ReLU: max(0, {num(z, 3)} × {num(slope, 3)} {plus(shift)}) = <b>{num(value, 3)}</b>
      </p>
    </Card>
  );
}

export function PoolCard({ x, y, run, level, map, onClose }: Base & { level: number; map: number }) {
  const from = run.out[`down${level}.two`];
  const to = run.read[`down${level + 1}.one`];
  const walk = useWalk(to.h, to.w, `${level}-${map}`, mapOf(to, map));
  const { row, col } = walk.at;
  const big = mapOf(from, map);
  const four = [0, 1, 2, 3].map((i) => big[(row * 2 + (i >> 1)) * from.w + col * 2 + (i & 1)]);
  const limit = maxAbs(big);
  return (
    <Card x={x} y={y} w={CARD} title="Max pooling: half the size" onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot={`Of every 2 by 2 cells only the largest is kept. The next level then sees twice as far with the same 3×3 filter, but it no longer knows which of the four cells it was.`}>
      <div className="un-row">
        <Shown name={`map ${map}`} note={`${from.h} × ${from.w}`}>
          <Pic data={big} rows={from.h} cols={from.w} size={160} limit={limit} at={{ row: row * 2, col: col * 2 }} onCell={(c) => walk.set({ row: c.row >> 1, col: c.col >> 1 })} label="Before">
            <Mark row={row * 2} col={col * 2} rows={from.h} cols={from.w} h={2} w={2} />
          </Pic>
        </Shown>
        <p className="un-eq">
          {num(four[0])} &nbsp; {num(four[1])}
          <br />
          {num(four[2])} &nbsp; {num(four[3])}
          <br />
          largest = <b>{num(mapOf(to, map)[row * to.w + col])}</b>
        </p>
        <Shown name="smaller map" note={`${to.h} × ${to.w}`}>
          <Pic data={mapOf(to, map)} rows={to.h} cols={to.w} size={160} limit={limit} at={walk.at} onCell={walk.set} label="After" />
        </Shown>
      </div>
    </Card>
  );
}

/** One cell below paints a 2×2 square. */
export function EnlargeCard({ x, y, pack, run, level, map, onClose }: Base & { level: number; map: number }) {
  const from = run.out[level === 2 ? 'down3.two' : `up${level + 1}.two`];
  const out = run.out[`up${level}.up`];
  const walk = useWalk(out.h, out.w, `${level}-${map}`, mapOf(out, map));
  const { row, col } = walk.at;
  const weight = pack.get(`up.${level}.weight`).data;
  const bias = pack.get(`up.${level}.bias`).data[map];
  const parts = readGrow(from, weight, out.c, 2, 2, 0, map, row, col);
  const [own, setOwn] = useState<number | null>(null);
  const chosen = own ?? strongest(parts);
  const under = { row: row >> 1, col: col >> 1 };
  const four = [0, 1, 2, 3].map((i) => ({ row: i >> 1, col: i & 1, inside: true, value: parts[chosen].cells[0].value, weight: weight[(chosen * out.c + map) * 4 + i] }));
  const limit = maxAbs(from.d);
  return (
    <Card x={x} y={y} w={CARD} title={`Enlarge: one cell becomes four, map ${map}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot="Each cell from below is multiplied by a small 2×2 square of learned weights, one square per pair of maps. The marked cell gets one product from each map, plus a bias.">
      <div className="un-row">
        <Shown name={`map ${chosen} from below`} note={`${from.h} × ${from.w}`}>
          <Pic data={mapOf(from, chosen)} rows={from.h} cols={from.w} size={138} limit={limit} at={under} onCell={(c) => walk.set({ row: c.row * 2, col: c.col * 2 })} label="From below" />
        </Shown>
        <Shown name={`its part here: ${num(parts[chosen].adds, 3)}`} note={`${['top left', 'top right', 'bottom left', 'bottom right'][(row & 1) * 2 + (col & 1)]} of the four`}>
          <Products cells={four} across={2} />
        </Shown>
        <Shown name="Enlarged" note={`${out.h} × ${out.w}`}>
          <Pic data={mapOf(out, map)} rows={out.h} cols={out.w} size={138} at={walk.at} onCell={walk.set} label="Enlarged" />
        </Shown>
      </div>
      <PartsTable
        parts={parts}
        chosen={chosen}
        onChoose={setOwn}
        nameOf={(i) => `map ${i}`}
        mapOf={(i) => mapOf(from, i)}
        rows={from.h}
        cols={from.w}
        limit={limit}
        total={
          <>
            <tr>
              <td>Bias</td>
              <td>{num(bias, 3)}</td>
            </tr>
            <tr data-sum="">
              <td>Sum</td>
              <td>{num(mapOf(out, map)[row * out.w + col], 3)}</td>
            </tr>
          </>
        }
      />
    </Card>
  );
}

/** Two piles laid side by side, and how much the next layer takes from each. */
export function BridgeCard({ x, y, pack, run, step, map, cut, onCut, onClose }: Base & { step: Step; map: number; cut: boolean; onCut: () => void }) {
  const k = step.level;
  const w = pack.meta.widths[k];
  const up = run.out[`up${k}.up`];
  const copy = run.out[`down${k}.two`];
  const next = run.out[`up${k}.one`];
  const [to, setTo] = useState(() => pack.meta.drawn[stepOf(`up${k}.one`)][0]);
  const walk = useWalk(up.h, up.w, `${k}`, mapOf(next, to));
  const n = layerName({ key: `up${k}.one`, side: 'up', level: k, role: 'one' });
  const parts = readConv(run.read[`up${k}.one`], pack.get(n.conv).data, 3, 1, 1, to, walk.at.row, walk.at.col);
  const add = (a: typeof parts) => a.reduce((t, p) => t + p.adds, 0);
  const [below, over] = [add(parts.slice(0, w)), add(parts.slice(w))];
  const best = pack.meta.drawn[stepOf(`up${k}.up`)][0];
  return (
    <Card x={x} y={y} w={CARD} title={`The bridge at the ${LEVEL[k]}`} onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot="From below comes what is there, but blurred by the squeeze. Over the bridge comes where exactly, straight from the way down. The piles are laid next to each other, not added, and the next layer weighs both.">
      <div className="un-row">
        <Shown name={`from below, map ${best}`} note={`${w} maps of ${up.h} × ${up.w}`}>
          <Pic data={mapOf(up, best)} rows={up.h} cols={up.w} size={138} at={walk.at} onCell={walk.set} label="From below" />
        </Shown>
        <Shown name={`over the bridge, map ${map}`} note={cut ? 'cut: only zeros arrive' : `${w} maps of ${up.h} × ${up.w}`}>
          <div style={{ opacity: cut ? 0.2 : 1 }}>
            <Pic data={mapOf(copy, map)} rows={up.h} cols={up.w} size={138} at={walk.at} onCell={walk.set} label="Over the bridge" />
          </div>
        </Shown>
        <Shown
          name={
            <label>
              next layer, map{' '}
              <select value={to} onChange={(ev) => setTo(Number(ev.target.value))}>
                {pack.meta.drawn[stepOf(`up${k}.one`)].map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            </label>
          }
          note={`reads all ${2 * w} maps`}
        >
          <Pic data={mapOf(next, to)} rows={up.h} cols={up.w} size={138} at={walk.at} onCell={walk.set} label="Next layer" />
        </Shown>
      </div>
      <p className="un-eq">
        from below {num(below, 3)}, over the bridge {plus(over)}
        <br />
        sum = <b>{num(below + over, 3)}</b>
      </p>
      <p className="un-act">
        <button type="button" className="xp-btn" onClick={onCut}>
          {cut ? 'Mend this bridge' : 'Cut this bridge'}
        </button>
      </p>
    </Card>
  );
}

/** Eight maps → one score → a share → inside or not. */
export function OutCard({ x, y, pack, run, at, onAt, onClose }: Base & { at: Cell; onAt: (c: Cell) => void }) {
  const side = pack.meta.side;
  const last = run.out['up0.two'];
  const parts = readConv(last, pack.get('out.weight').data, 1, 1, 0, 0, at.row, at.col);
  const bias = pack.get('out.bias').data[0];
  const [own, setOwn] = useState<number | null>(null);
  const chosen = own ?? strongest(parts);
  const z = run.score[at.row * side + at.col];
  const share = 1 / (1 + Math.exp(-z));
  const weight = pack.get('out.weight').data;
  return (
    <Card x={x} y={y} w={CARD} title="One answer for every pixel" onClose={onClose} foot={`This sum runs ${whole(side * side)} times, once per pixel. Point at a picture to choose the pixel. A share above 50% means “inside a cell”.`}>
      <div className="un-row">
        <Shown name={`map ${chosen}`} note={`weight ${num(weight[chosen], 3)}`}>
          <Pic data={mapOf(last, chosen)} rows={side} cols={side} size={150} at={at} onCell={onAt} label={`Map ${chosen}`} />
        </Shown>
        <Shown name="Score" note="all eight maps mixed">
          <Pic data={run.score} rows={side} cols={side} size={150} at={at} onCell={onAt} label="Score" />
        </Shown>
      </div>
      <PartsTable
        parts={parts}
        show={8}
        chosen={chosen}
        onChoose={setOwn}
        nameOf={(i) => `map ${i}: ${num(parts[i].cells[0].value, 3)} × ${num(weight[i], 3)}`}
        mapOf={(i) => mapOf(last, i)}
        rows={side}
        cols={side}
        total={
          <>
            <tr>
              <td>Bias</td>
              <td>{num(bias, 3)}</td>
            </tr>
            <tr data-sum="">
              <td>Score</td>
              <td>{num(z, 3)}</td>
            </tr>
          </>
        }
      />
      <p className="un-eq">
        1 ÷ (1 + e<sup>{num(-z)}</sup>) = <b>{pct(share)}</b> {share > 0.5 ? 'inside a cell' : 'not inside a cell'}
      </p>
    </Card>
  );
}

const NAMES: Array<[string, string]> = [
  ['', 'All three bridges'],
  ['0', 'Without the top bridge'],
  ['1', 'Without the second'],
  ['2', 'Without the third'],
  ['01', 'Without top and second'],
  ['02', 'Without top and third'],
  ['12', 'Without second and third'],
  ['012', 'No bridge at all'],
];
export function RunsCard({ x, y, meta: m, now, onPick, onClose }: { x: number; y: number; meta: Meta; now: string; onPick: (cut: string) => void; onClose: () => void }) {
  const row = (r: Judged) => (
    <>
      <td>{pct(r.overlap)}</td>
      <td>
        {r.right} of {m.test}
      </td>
      <td>{num(r.off, 1)}</td>
    </>
  );
  return (
    <Card x={x} y={y} w={CARD} title={`What PyTorch found on ${m.test} new pictures`} onClose={onClose} foot="Overlap is the area that the answer and the truth share, divided by the area they cover together. Pick a row to cut those bridges in the picture.">
      <table className="un-table un-runs">
        <thead>
          <tr>
            <th scope="col">This network, trained with bridges</th>
            <th scope="col">Overlap</th>
            <th scope="col">Right count</th>
            <th scope="col">Off by, average</th>
          </tr>
        </thead>
        <tbody>
          {NAMES.map(([key, name]) => (
            <tr key={key}>
              <td>
                <button type="button" aria-pressed={now === key} onClick={() => onPick(key)}>
                  {name}
                </button>
              </td>
              {row(m.runs[key])}
            </tr>
          ))}
          <tr data-sum="">
            <td>Another one, trained without bridges</td>
            {row(m.without)}
          </tr>
        </tbody>
      </table>
    </Card>
  );
}
