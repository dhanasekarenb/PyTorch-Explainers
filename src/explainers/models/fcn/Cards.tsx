import type { ReactNode } from 'react';
import { Card, Pixels } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, useTheme, type Scale } from '../../ui';
import { Mark, Pick, fit, type AnswerState } from './Answer';
import { COLORS, best, finish, type Cell, type Mix, type Nine } from './seg';

/** Cards and card parts shared by FCN, DeepLabV3 and LRASPP. */
export const usePaint = () => {
  const { dark } = useTheme();
  return (v: number, s: Scale) => {
    const c = colorOf(v, s, dark);
    return { background: css(c), color: inkOn(c) };
  };
};
export const signed = (v: number, d = 3) => `${v < 0 ? '−' : '+'} ${num(Math.abs(v), d)}`;
export function Shown({ name, note, children }: { name: ReactNode; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="fn-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}
/** A map inside a card, any shape. Point at it to choose a cell. */
export function Pic({ data, rows, cols, box, scale, limit, at, onCell, label, children }: { data: Float32Array; rows: number; cols: number; box: readonly [number, number]; scale?: Scale; limit?: number; at: Cell; onCell?: (c: Cell) => void; label: string; children?: ReactNode }) {
  return (
    <Pick h={rows} w={cols} size={fit(rows, cols, box)} pixel={at} onPixel={onCell} label={label}>
      <Pixels data={data} rows={rows} cols={cols} scale={scale} limit={limit} />
      {children ?? <Mark {...at} rows={rows} cols={cols} />}
    </Pick>
  );
}
/** The photo with marked places on it. */
export function PhotoPic({ src, h, w, box, at, rows, cols, onCell, children }: { src: string; h: number; w: number; box: readonly [number, number]; at: Cell; rows: number; cols: number; onCell?: (c: Cell) => void; children?: ReactNode }) {
  return (
    <Pick h={rows} w={cols} size={fit(h, w, box)} pixel={at} onPixel={onCell} label="The photo">
      <img src={src} alt="" className="fn-fill" />
      {children}
    </Pick>
  );
}
/** The places a 3×3 filter reads, on any picture with the same grid. */
export function NinePlaces({ nine, rows, cols, now }: { nine: Nine; rows: number; cols: number; now?: number }) {
  return (
    <>
      {nine.cells.map((c, i) => c.inside && <Mark key={i} row={c.row} col={c.col} rows={rows} cols={cols} soft={now !== undefined && now !== i} />)}
    </>
  );
}
/** Nine values, each times its weight. */
export function NineSum({ nine, now, set }: { nine: Nine; now: number; set: (i: number) => void }) {
  const paint = usePaint();
  const v = maxAbs(nine.cells.map((c) => c.value));
  const w = maxAbs(nine.cells.map((c) => c.weight));
  return (
    <div className="fn-nine" role="img" aria-label="Nine values, each times its weight">
      {nine.cells.map((c, i) => (
        <span key={i} data-now={now === i || undefined} data-out={!c.inside || undefined} onPointerEnter={() => set(i)}>
          <i style={c.inside ? paint(c.value / v, 'signed') : undefined}>{c.inside ? num(c.value) : 'outside'}</i>
          <i style={paint(c.weight / w, 'weight')}>×{num(c.weight, 3)}</i>
        </span>
      ))}
    </div>
  );
}
export function NineLines({ nine, line, others }: { nine: Nine; line: ArrayLike<number>; others: number }) {
  return (
    <p className="fn-eq">
      nine products {num(nine.nine, 3)}, the other {others.toLocaleString('en')} maps {signed(nine.rest)}, sum {num(nine.z, 3)}
      <br />
      max(0, {num(nine.z, 3)} × {num(line[0], 3)} {signed(line[1])}) = <b>{num(finish(nine.z, line), 3)}</b>
    </p>
  );
}
/** A 1×1 sum: one place, all maps. */
export function MixTable({ mix, ids, others, maps, rows, cols, limit, at, result = 'Score', now, set, noBias, noMark, head = 'Value here' }: { mix: Mix; ids: ReactNode[]; others: number; maps?: Float32Array[]; rows: number; cols: number; limit: number; at: Cell; result?: string; now: number; set: (i: number) => void; noBias?: boolean; noMark?: boolean; head?: string }) {
  const paint = usePaint();
  const v = Math.max(maxAbs(mix.values), 1e-6);
  const w = maxAbs(mix.weights);
  const m = fit(rows, cols, [30, 20]);
  return (
    <table className="fn-table">
      <thead>
        <tr>
          <th scope="col">Map</th>
          <th scope="col">{head}</th>
          <th scope="col">Weight</th>
          <th scope="col">Adds</th>
        </tr>
      </thead>
      <tbody>
        {mix.values.map((x, i) => (
          <tr key={i} data-now={now === i || undefined} onPointerEnter={() => set(i)}>
            <td>
              {maps && (
                <span className="fn-mini" style={{ width: m.w, height: m.h }}>
                  <Pixels data={maps[i]} rows={rows} cols={cols} limit={limit} />
                  {!noMark && <Mark {...at} rows={rows} cols={cols} />}
                </span>
              )}
              {ids[i]}
            </td>
            <td>
              <span className="fn-tile" style={paint(x / v, 'signed')}>
                {num(x, 3)}
              </span>
            </td>
            <td>
              <span className="fn-tile" style={paint(mix.weights[i] / w, 'weight')}>
                × {num(mix.weights[i], 3)}
              </span>
            </td>
            <td>{num(x * mix.weights[i], 3)}</td>
          </tr>
        ))}
        <tr>
          <td colSpan={3}>The other {others.toLocaleString('en')} maps</td>
          <td>{num(mix.rest, 3)}</td>
        </tr>
        {!noBias && (
          <tr>
            <td colSpan={3}>Bias</td>
            <td>{num(mix.bias, 3)}</td>
          </tr>
        )}
        <tr data-sum="">
          <td colSpan={3}>{result}</td>
          <td>{num(mix.z, 3)}</td>
        </tr>
      </tbody>
    </table>
  );
}

/** The cell of a small map that lies under the chosen pixel. */
export const under = (a: AnswerState, rows = a.scores.rows, cols = a.scores.cols): Cell => ({ row: Math.min(rows - 1, Math.floor((a.at.row / a.scores.h) * rows)), col: Math.min(cols - 1, Math.floor((a.at.col / a.scores.w) * cols)) });
/** The other way round: a cell as a place on the photo, for `setPixel`. */
export const middleOf = (c: Cell, rows: number, cols: number): Cell => ({ row: (c.row + 0.5) / rows, col: (c.col + 0.5) / cols });

export const LEFT_CARD = 600;
/** Four neighbours, mixed by distance: one score of the big picture. */
export function EnlargeCard({ a, index, names, setPixel, onIndex, onClose }: { a: AnswerState; index: number; names: string[]; setPixel: (c: Cell) => void; onIndex: (k: number) => void; onClose: () => void }) {
  const paint = usePaint();
  const { rows, cols, data, h, w } = a.scores;
  const map = data.subarray(index * rows * cols, (index + 1) * rows * cols) as Float32Array;
  const part = a.cells.map((c) => ({ ...c, value: map[c.row * cols + c.col] }));
  const top = maxAbs(part.map((p) => p.value));
  const at = under(a);
  const options = [...new Set([a.winner, ...a.found.map((f) => f.k), index])].slice(0, 5);
  return (
    <Card x={176} y={150} w={LEFT_CARD} title={`Enlarging the map for ${names[index]}`} onClose={onClose} foot={`The small map has ${rows} × ${cols} scores, the photo ${h} × ${w} pixels. Each pixel mixes the four nearest scores. The nearer one counts more, and the four shares add up to 1. Nothing is learned here. That is why outlines are soft and thin things get lost.`}>
      <div className="fn-tabs">
        <Choice label="Class" value={index} onChange={onIndex} options={options.map((k) => ({ value: k, label: names[k] }))} />
      </div>
      <div className="fn-row">
        <Shown name="Small map" note={`(${rows}, ${cols})`}>
          <Pic data={map} rows={rows} cols={cols} box={[230, 180]} limit={a.limit} at={at} onCell={(c) => setPixel(middleOf(c, rows, cols))} label={`Class map for ${names[index]}`}>
            {part.map((p, i) => (
              <Mark key={i} row={p.row} col={p.col} rows={rows} cols={cols} />
            ))}
          </Pic>
        </Shown>
        <div>
          <div className="fn-four">
            {part.map((p, i) => (
              <span key={i}>
                <i style={{ ...paint(p.value / top, 'signed') }}>{num(p.value, 3)}</i>
                <i style={paint(p.share, 'share')}>× {num(p.share, 3)}</i>
              </span>
            ))}
          </div>
          <p className="fn-eq">
            sum = <b>{num(a.score[index], 3)}</b>
          </p>
        </div>
      </div>
      <p className="fn-eq">
        {part.map((p, i) => (
          <span key={i}>
            {i ? ` ${signed(p.value * p.share)}` : num(p.value * p.share, 3)}
          </span>
        ))}{' '}
        = {num(a.score[index], 3)}
      </p>
    </Card>
  );
}

/** 21 scores to 21 shares, and the winner. */
export function SoftmaxCard({ a, names, onClose, note }: { a: AnswerState; names: string[]; onClose: () => void; note?: ReactNode }) {
  const order = a.score.map((v, k) => ({ v, k })).sort((x, y) => y.v - x.v);
  const e = a.score.map(Math.exp);
  const sum = e.reduce((t, v) => t + v, 0);
  const big = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString('en') : v < 0.001 ? 'under 0.001' : num(v, 3));
  const rest = order.slice(5);
  return (
    <Card x={196} y={150} w={580} title={`Softmax at pixel (${a.at.row}, ${a.at.col})`} onClose={onClose} foot={note ?? 'Point at the coloured photo to choose another pixel. The page repeats this for every pixel, and the class with the largest share gives the pixel its colour. Softmax never changes which class wins. It only turns scores into shares.'}>
      <table className="fn-table fn-soft">
        <thead>
          <tr>
            <th scope="col">Class</th>
            <th scope="col">Score s</th>
            <th scope="col">
              e<sup>s</sup>
            </th>
            <th scope="col">Share</th>
          </tr>
        </thead>
        <tbody>
          {order.slice(0, 5).map(({ v, k }) => (
            <tr key={k} data-now={k === a.winner || undefined}>
              <td>
                <i className="fn-swatch" style={{ background: COLORS[k] }} /> {names[k]}
              </td>
              <td>{num(v, 3)}</td>
              <td>{big(e[k])}</td>
              <td>{pct(a.share[k])}</td>
            </tr>
          ))}
          <tr>
            <td colSpan={2}>The other 16 classes</td>
            <td>{big(rest.reduce((t, r) => t + e[r.k], 0))}</td>
            <td>{pct(rest.reduce((t, r) => t + a.share[r.k], 0))}</td>
          </tr>
          <tr data-sum="">
            <td colSpan={2}>Sum</td>
            <td>{big(sum)}</td>
            <td>100%</td>
          </tr>
        </tbody>
      </table>
      <p className="fn-eq">
        {big(e[best(a.score)])} ÷ {big(sum)} = <b>{pct(a.share[best(a.score)])}</b> {names[best(a.score)]}
      </p>
    </Card>
  );
}
