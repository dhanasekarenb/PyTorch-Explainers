import { useEffect, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { maxAbs, num } from '../../ui';
import { mapOf, readConv, readGrow, type Maps, type Part } from '../unet/nn';
import { Mark, PartsTable, Pic, Products, Shown, plus, strongest, useWalk } from '../unet/parts';
import type { Bend, Done } from './seq';

/** Cards for any layer of a small network. Used by VAE and GAN. */
export const CARD = 580;
/** A list of numbers is drawn as a block four wide, or as one column when it is very short. */
export const blockCols = (n: number) => (n > 6 ? 4 : 1);

function parts(d: Done, weight: Float32Array, o: number, row: number, col: number): Part[] {
  const { layer: l, from, out } = d;
  if (l.kind === 'conv') return readConv(from, weight, l.k, l.stride, l.pad, o, row, col);
  if (l.kind === 'grow') return readGrow(from, weight, out.c, l.k, l.stride, l.pad, o, row, col);
  const n = (o * out.h + row) * out.w + col;
  const size = from.h * from.w;
  return Array.from({ length: from.c }, (_, i) => {
    const cells = Array.from({ length: size }, (_, j) => ({ row: Math.floor(j / from.w), col: j % from.w, inside: true, value: from.d[i * size + j], weight: weight[(n * from.c + i) * size + j] }));
    return { map: i, cells, adds: cells.reduce((t, c) => t + c.value * c.weight, 0) };
  });
}
export const bendText = (b: Bend, z: string) => ({ relu: `max(0, ${z})`, leaky: `leaky ReLU(${z})`, sigmoid: `sigmoid(${z})`, none: z })[b];
const FOOT = {
  conv: 'A 4×4 filter slides over the maps, 2 cells at a time, so the result has half the width and half the height.',
  grow: 'Each cell from the smaller maps paints a 4×4 square with learned weights, 2 cells further each time. Where squares overlap, they are added. That doubles the size.',
  dense: 'Here every number reads every number of the layer before, each with its own weight.',
};
const AFTER: Record<Bend, string> = { relu: ' ReLU turns negative results into 0.', leaky: ' Leaky ReLU keeps a fifth of a negative result.', sigmoid: ' Sigmoid squeezes the sum between 0 and 1: black to white.', none: '' };

export function LayerCard({ x, y, pack, done: d, map, title, nameOf, foot, extra, onMap, onClose }: { x: number; y: number; pack: Pack<unknown>; done: Done; map: number; title: string; nameOf?: (i: number) => string; foot?: ReactNode; extra?: ReactNode; onMap: (m: number) => void; onClose: () => void }) {
  const { layer: l, from, out, key } = d;
  const list = out.h * out.w === 1;
  const vector = from.h * from.w === 1;
  const chosenMap = mapOf(out, map);
  const walk = useWalk(out.h, out.w, `${key}-${map}`, chosenMap);
  const { row, col } = list ? { row: 0, col: 0 } : walk.at;
  const all = parts(d, pack.get(`${key}.weight`).data, map, row, col);
  const [own, setOwn] = useState<number | null>(null);
  useEffect(() => setOwn(null), [key]);
  const chosen = own ?? strongest(all);
  const part = all[chosen];
  const name = nameOf ?? ((i: number) => `${vector ? 'number' : 'map'} ${i}`);
  const biases = pack.has(`${key}.bias`) ? pack.get(`${key}.bias`).data : null;
  const bias = biases ? biases[l.kind === 'dense' ? (map * out.h + row) * out.w + col : map] : null;
  const z = all.reduce((t, p) => t + p.adds, 0) + (bias ?? 0);
  const value = chosenMap[row * out.w + col];
  const limit = maxAbs(from.d);
  const line = l.norm ? `${num(z, 3)} × ${num(pack.get(`${key}.slope`).data[map], 3)} ${plus(pack.get(`${key}.shift`).data[map])}` : num(z, 3);
  const picture = l.bend === 'sigmoid' && !list;
  return (
    <Card x={x} y={y} w={CARD} title={title} onClose={onClose} playing={list ? undefined : walk.playing} onPlay={list ? undefined : walk.toggle} foot={foot ?? FOOT[l.kind] + AFTER[l.bend]}>
      <div className="un-row">
        {vector ? (
          <Shown name={`${from.c} numbers in`} note={name(chosen)}>
            <List data={from.d} size={from.c > 6 ? 150 : 90} at={chosen} onPick={setOwn} label="Numbers in" />
          </Shown>
        ) : (
          <Shown name={from.c === 1 ? 'the picture' : name(chosen)} note={`${from.h} × ${from.w}`}>
            <Pic data={mapOf(from, chosen)} rows={from.h} cols={from.w} size={132} limit={limit} label="Input">
              {l.kind === 'conv' && <Mark row={row * l.stride - l.pad} col={col * l.stride - l.pad} rows={from.h} cols={from.w} h={l.k} w={l.k} />}
              {l.kind === 'grow' && part.cells.map((c, i) => <Mark key={i} row={c.row} col={c.col} rows={from.h} cols={from.w} />)}
            </Pic>
          </Shown>
        )}
        {l.kind !== 'dense' ? (
          <Shown name={`adds ${num(part.adds, 3)}`} note="value × weight">
            <Products cells={part.cells} across={l.kind === 'conv' ? 4 : part.cells.length > 1 ? 2 : 1} />
          </Shown>
        ) : vector ? (
          <Shown name={`adds ${num(part.adds, 3)}`} note="value × weight">
            <Products cells={part.cells} across={1} digits={3} />
          </Shown>
        ) : (
          <Shown name={`its ${part.cells.length} weights`} note={`${part.cells.length} products add ${num(part.adds, 3)}`}>
            <Pic data={Float32Array.from(part.cells, (c) => c.weight)} rows={from.h} cols={from.w} size={132} scale="weight" label="Weights" />
          </Shown>
        )}
        {list ? (
          <Shown name={out.c === 1 ? 'Result' : `${out.c} numbers out`} note={out.c === 1 ? num(value, 3) : `number ${map}`}>
            <List data={out.d} size={out.c > 6 ? 150 : 90} at={map} onPick={onMap} label="Numbers out" />
          </Shown>
        ) : (
          <Shown name={picture ? 'The picture' : `Result, map ${map}`} note={`${out.h} × ${out.w}`}>
            <Pic data={chosenMap as Float32Array} rows={out.h} cols={out.w} size={132} scale={picture ? 'gray' : undefined} limit={picture ? 1 : undefined} at={walk.at} onCell={walk.set} label="Result" />
          </Shown>
        )}
      </div>
      <PartsTable
        parts={all}
        chosen={chosen}
        onChoose={setOwn}
        nameOf={(i) => (vector ? `${name(i)}: ${num(all[i].cells[0].value, 3)} × ${num(all[i].cells[0].weight, 3)}` : from.c === 1 ? 'the picture' : name(i))}
        mapOf={vector ? undefined : (i) => mapOf(from, i)}
        rows={from.h}
        cols={from.w}
        limit={limit}
        noun={vector ? 'numbers' : 'maps'}
        total={
          <>
            {bias !== null && (
              <tr>
                <td>Bias</td>
                <td>{num(bias, 3)}</td>
              </tr>
            )}
            <tr data-sum="">
              <td>Sum</td>
              <td>{num(z, 3)}</td>
            </tr>
          </>
        }
      />
      {(l.bend !== 'none' || l.norm) && (
        <p className="un-eq">
          {bendText(l.bend, line)} = <b>{num(value, 3)}</b>
        </p>
      )}
      {extra}
    </Card>
  );
}

/** A list of numbers as a small block of cells. */
export function List({ data, size, at, onPick, label }: { data: Float32Array; size: number; at?: number; onPick?: (i: number) => void; label: string }) {
  const cols = blockCols(data.length);
  const rows = Math.ceil(data.length / cols);
  return <Pic data={data} rows={rows} cols={cols} size={(size * cols) / rows} at={at === undefined ? undefined : { row: Math.floor(at / cols), col: at % cols }} onCell={onPick && ((c) => onPick(Math.min(data.length - 1, c.row * cols + c.col)))} label={label} />;
}

/** The maps that vary most, in their own order: they are the ones drawn. */
export function liveliest(m: Maps, count: number) {
  const n = m.h * m.w;
  return Array.from({ length: m.c }, (_, i) => {
    const a = mapOf(m, i);
    const mean = a.reduce((t, v) => t + v, 0) / n;
    return { i, v: a.reduce((t, v) => t + (v - mean) ** 2, 0) };
  })
    .sort((a, b) => b.v - a.v)
    .slice(0, count)
    .map((q) => q.i)
    .sort((a, b) => a - b);
}
