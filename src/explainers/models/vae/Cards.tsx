import { useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { maxAbs, num } from '../../ui';
import { Mark, Pic, Products, Shown, plus, useWalk } from '../unet/parts';
import { CARD, List } from './Layers';
import { MapView } from './MapView';
import { pixelLoss, shapeLoss, type Encoded, type Meta, type Two, type Which } from './model';

interface Base {
  x: number;
  y: number;
  onClose: () => void;
}
const AXIS = ['across', 'up'];

/** Middle + spread × dice. */
export function PickCard({ x, y, pack, which, e, dice, z, onRoll, onClose }: Base & { pack: Pack<Meta>; which: Which; e: Encoded; dice: Two; z: Two; onRoll: () => void }) {
  const [axis, setAxis] = useState(0);
  const h = e.layers[2].out.d;
  const [at, setAt] = useState<number | null>(null);
  const [part, setPart] = useState<'mean' | 'logvar'>('mean');
  const done = e[part];
  const w = pack.get(`${done.key}.weight`).data.slice(axis * 64, axis * 64 + 64);
  const adds = h.map((v, i) => v * w[i]);
  const chosen = at ?? adds.reduce((b, v, i) => (Math.abs(v) > Math.abs(adds[b]) ? i : b), 0);
  const bias = pack.get(`${done.key}.bias`).data[axis];
  const total = adds.reduce((a, b) => a + b, 0);
  const lv = e.logvar.out.d;
  return (
    <Card x={x} y={y} w={CARD} title="Not a place, but a small cloud" onClose={onClose} foot={which === 'shaped' ? 'The encoder gives a middle and a spread, and the dice pick a place in that cloud. Because every picture owns a cloud and not a point, places near each other must give similar pictures.' : 'Without the map loss nothing rewards a wide cloud, so training made the spread very small. The dice hardly matter.'}>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Direction</th>
            <th scope="col">Middle</th>
            <th scope="col">Spread = e^(number ÷ 2)</th>
            <th scope="col">Dice</th>
            <th scope="col">Place</th>
          </tr>
        </thead>
        <tbody>
          {[0, 1].map((k) => (
            <tr key={k}>
              <td>
                <button type="button" aria-pressed={axis === k} onClick={() => setAxis(k)}>
                  {AXIS[k]}
                </button>
              </td>
              <td>{num(e.mean.out.d[k], 3)}</td>
              <td>
                e^({num(lv[k])} ÷ 2) = {num(e.spread[k], 3)}
              </td>
              <td>{num(dice[k])}</td>
              <td>{num(z[k], 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="un-eq">
        {num(e.mean.out.d[axis], 3)} {plus(e.spread[axis])} × {num(dice[axis])} = <b>{num(z[axis], 3)}</b>
      </p>
      <p className="un-act">
        <button type="button" className="xp-btn" onClick={onRoll}>
          Roll the dice again
        </button>
      </p>
      <p style={{ margin: '10px 0 6px' }}>
        Where does{' '}
        <select value={part} onChange={(ev) => setPart(ev.target.value as 'mean' | 'logvar')} aria-label="Which number">
          <option value="mean">the middle</option>
          <option value="logvar">the spread's number</option>
        </select>{' '}
        come from? From the 64 numbers before it:
      </p>
      <div className="un-row">
        <Shown name="64 numbers" note={`number ${chosen}`}>
          <List data={h} size={130} at={chosen} onPick={setAt} label="64 numbers" />
        </Shown>
        <Shown name={`adds ${num(adds[chosen], 3)}`} note="value × weight">
          <Products cells={[{ row: 0, col: 0, inside: true, value: h[chosen], weight: w[chosen] }]} across={1} digits={3} />
        </Shown>
        <Shown name="their weights" note="learned">
          <Pic data={w} rows={16} cols={4} size={32.5} scale="weight" label="Weights">
            <Mark row={chosen >> 2} col={chosen & 3} rows={16} cols={4} />
          </Pic>
        </Shown>
        <p className="un-eq" style={{ margin: 0 }}>
          all 64: {num(total, 3)}
          <br />
          bias: {num(bias, 3)}
          <br />= <b>{num(total + bias, 3)}</b>
        </p>
      </div>
    </Card>
  );
}

export function PictureLossCard({ x, y, real, made, total, onClose }: Base & { real: Float32Array; made: Float32Array; total: number }) {
  const cost = real.map((v, i) => pixelLoss(v, made[i]));
  const walk = useWalk(28, 28, 'picture-loss', cost);
  const i = walk.at.row * 28 + walk.at.col;
  return (
    <Card x={x} y={y} w={CARD} title="Loss 1: does it look the same?" onClose={onClose} playing={walk.playing} onPlay={walk.toggle} foot="Every pixel is compared, and all 784 costs are added. A grey pixel costs something even when it is rebuilt perfectly, so this loss never reaches 0.">
      <div className="un-row">
        <Shown name="Real" note={num(real[i], 3)}>
          <Pic data={real} rows={28} cols={28} size={150} scale="gray" limit={1} at={walk.at} onCell={walk.set} label="Real picture" />
        </Shown>
        <Shown name="Rebuilt" note={num(made[i], 3)}>
          <Pic data={made} rows={28} cols={28} size={150} scale="gray" limit={1} at={walk.at} onCell={walk.set} label="Rebuilt picture" />
        </Shown>
        <Shown name="Cost" note={num(cost[i], 3)}>
          <Pic data={cost} rows={28} cols={28} size={150} limit={Math.max(1, maxAbs(cost) * 0.6)} at={walk.at} onCell={walk.set} label="Cost per pixel" />
        </Shown>
      </div>
      <p className="un-eq">
        −({num(real[i])} × ln {num(made[i], 3)} + {num(1 - real[i])} × ln {num(1 - made[i], 3)}) = {num(cost[i], 3)}
        <br />
        all 784 pixels added = <b>{num(total, 1)}</b>
      </p>
    </Card>
  );
}

export function ShapeLossCard({ x, y, e, which, total, onClose }: Base & { e: Encoded; which: Which; total: number }) {
  const [axis, setAxis] = useState(0);
  const m = e.mean.out.d[axis];
  const lv = e.logvar.out.d[axis];
  const s = e.spread[axis];
  const X = (v: number) => 260 + (v / 4) * 240;
  const bell = (mid: number, sd: number) => {
    const at = Array.from({ length: 161 }, (_, i) => mid + ((i - 80) / 20) * sd).filter((v) => Math.abs(v) <= 4.2);
    return at.length ? `M${at.map((v) => `${X(v).toFixed(1)} ${(128 - 112 * Math.exp(-0.5 * ((v - mid) / sd) ** 2)).toFixed(1)}`).join('L')}` : '';
  };
  return (
    <Card x={x} y={y} w={CARD} title="Loss 2: stay near the middle, stay wide" onClose={onClose} foot={which === 'shaped' ? 'This loss is 0 when the middle is 0 and the spread is 1. It pulls all clouds together, so the map has few holes. Loss 1 pulls the other way, because clouds that lie on top of each other cannot be told apart.' : 'This network was trained without this loss. We still show what it would cost.'}>
      <svg viewBox="0 0 520 150" width="100%" aria-hidden="true" className="va-bells">
        <path d="M10 128H510" stroke="var(--control)" />
        <path d={bell(0, 1)} fill="none" stroke="var(--control)" strokeWidth="2" strokeDasharray="5 4" />
        <path d={bell(m, s)} fill="none" stroke="var(--pos)" strokeWidth="2.5" />
        {[-4, -2, 0, 2, 4].map((v) => (
          <text key={v} x={X(v)} y={144} textAnchor="middle" fontSize="12" fill="var(--soft)">
            {v}
          </text>
        ))}
        <text x={12} y={16} fontSize="13" fill="var(--soft)">
          dashed: the bell curve it should match
        </text>
        <text x={12} y={33} fontSize="13" fill="var(--pos)">
          blue: the cloud of this picture{Math.abs(m) > 4 ? `, off the chart at ${num(m, 1)}` : ''}
        </text>
      </svg>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Direction</th>
            <th scope="col">Middle</th>
            <th scope="col">Spread</th>
            <th scope="col">Cost</th>
          </tr>
        </thead>
        <tbody>
          {[0, 1].map((k) => (
            <tr key={k}>
              <td>
                <button type="button" aria-pressed={axis === k} onClick={() => setAxis(k)}>
                  {AXIS[k]}
                </button>
              </td>
              <td>{num(e.mean.out.d[k], 3)}</td>
              <td>{num(e.spread[k], 3)}</td>
              <td>{num(shapeLoss(e.mean.out.d[k], e.logvar.out.d[k]), 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={3}>Both</td>
            <td>{num(total, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="un-eq">
        ½ × (({num(m)})² + {num(s, 3)}² − 1 − ln({num(s, 3)}²))
        <br />= ½ × ({num(m * m, 3)} + {num(Math.exp(lv), 4)} − 1 {plus(-lv)}) = <b>{num(shapeLoss(m, lv), 3)}</b>
      </p>
    </Card>
  );
}

export function CompareCard({ x, y, pack, which, onWhich, onClose }: Base & { pack: Pack<Meta>; which: Which; onWhich: (w: Which) => void }) {
  const [a, b] = pack.meta.models;
  const rows: Array<[string, (m: typeof a) => string]> = [
    ['Loss 1, picture', (m) => num(m.picture, 1)],
    ['Loss 2, map', (m) => num(m.shape, 1)],
    ['Furthest test picture from 0', (m) => num(m.reach, 1)],
    ['Average spread', (m) => num(m.spread, 3)],
    ['Rebuilt test pictures: distance to the nearest training picture', (m) => num(m.backGap, 4)],
    ['Pictures from random places: the same distance', (m) => num(m.madeGap, 4)],
  ];
  return (
    <Card x={x} y={y} w={640} title="The same network, with and without the map loss" onClose={onClose} foot={`Averages over ${pack.meta.test.toLocaleString('en')} test pictures, measured in PyTorch. Random places come from the bell curve, 1,000 of them. Distance is the squared difference per pixel. Each network was trained once.`}>
      <div className="va-maps">
        {(['shaped', 'free'] as const).map((w) => (
          <Shown key={w} name={w === 'shaped' ? 'With both losses' : 'Only loss 1'} note={w === which ? 'on the board now' : ''}>
            <MapView pack={pack} which={w} size={200} show="dots" z={[99, 99]} mean={null} spread={null} onWalk={() => {}} />
          </Shown>
        ))}
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Measured</th>
            <th scope="col">Both losses</th>
            <th scope="col">Only loss 1</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, f]) => (
            <tr key={name}>
              <td style={{ fontFamily: 'inherit' }}>{name}</td>
              <td>{f(a)}</td>
              <td>{f(b)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="un-act">
        <button type="button" className="xp-btn" onClick={() => onWhich(which === 'shaped' ? 'free' : 'shaped')}>
          {which === 'shaped' ? 'Put the one without on the board' : 'Put the normal one back'}
        </button>
      </p>
    </Card>
  );
}
