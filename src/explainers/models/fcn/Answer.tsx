import { memo, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import { At, Label, Neuron, Wire, Wires, curve } from '../../net';
import { Choice, colorOf, css, num, pct, useTheme } from '../../ui';
import { COLORS, CLASSES, anchors, corners, labels, scoresAt, softmax, type Cell, type PhotoInfo, type Scores } from './seg';
import './fcn.css';

/** The right half of the board, shared by FCN, DeepLabV3 and LRASPP: 21 small maps, the scores and shares of one pixel,
 *  and the photo coloured by class. */

/* ---------------------------------------------------------------- geometry */
export const W = 1600;
export const H = 876;
export const TOP = 62;
/** Left edge of the class maps, their box and the distance between rows. */
export const MAPS_X = 806;
export const MAP_BOX = [44, 29.5] as const;
export const PITCH = 34;
const NAME_X = MAPS_X + 52;
const SCORE_X = 958;
const SHARE_X = 1052;
const END_X = 1140;
export const PHOTO_X = 1190;
const PHOTO_BOX = [392, 348] as const;
export const rowMid = (k: number) => TOP + k * PITCH + 15;
export const MIDDLE = rowMid(10);
/** Ten rows spread over the same height as the 21 classes. */
export const tenMid = (r: number) => rowMid(0) + 10 + (r * (rowMid(20) - rowMid(0) - 20)) / 9;
/** The largest size with this shape that fits a box. */
export const fit = (rows: number, cols: number, [w, h]: readonly [number, number]) => {
  const s = Math.min(w / cols, h / rows);
  return { w: cols * s, h: rows * s };
};

/* ---------------------------------------------------------------- photos */
export const photoUrl = (folder: string, id: string) => `/explainers-data/${folder}/${id}.jpg`;

export function Photos({ folder, photos, value, onChange }: { folder: string; photos: PhotoInfo[]; value: string; onChange: (id: string) => void }) {
  return (
    <div className="fn-photos">
      <Choice
        label="Photo"
        hideLabel
        value={value}
        onChange={onChange}
        options={photos.map((p) => ({ value: p.id, title: p.id === 'astronaut' ? 'person in a space suit' : p.id, label: <img src={photoUrl(folder, p.id)} alt="" width={40} height={40} /> }))}
      />
    </div>
  );
}

/** The photo with every pixel in the colour of its class. The background stays grey. */
export const Coloured = memo(function Coloured({ src, map, h, w, only }: { src: string; map: Uint8Array; h: number; w: number; only?: number | null }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const { dark } = useTheme();
  useEffect(() => {
    let on = true;
    const i = new Image();
    i.onload = () => on && setImg(i);
    i.src = src;
    return () => {
      on = false;
    };
  }, [src]);
  useEffect(() => {
    if (!img) return;
    const cv = ref.current!;
    cv.width = w;
    cv.height = h;
    const g = cv.getContext('2d', { willReadFrequently: true })!;
    g.drawImage(img, 0, 0, w, h);
    const im = g.getImageData(0, 0, w, h);
    const rgb = COLORS.map((c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)));
    const d = im.data;
    for (let i = 0; i < map.length; i++) {
      const o = i * 4;
      const k = map[i];
      const grey = 0.3 * d[o] + 0.59 * d[o + 1] + 0.11 * d[o + 2];
      const shown = k > 0 && (only == null || only === k);
      const edge = shown && ((i % w && map[i - 1] !== k) || (i >= w && map[i - w] !== k) || (i % w > 1 && map[i - 2] !== k) || (i >= 2 * w && map[i - 2 * w] !== k));
      for (let c = 0; c < 3; c++) d[o + c] = edge ? 255 : shown ? grey * 0.36 + rgb[k][c] * 0.64 : dark ? grey * 0.55 : 90 + grey * 0.62;
    }
    g.putImageData(im, 0, 0);
  }, [img, map, h, w, only, dark]);
  return <canvas ref={ref} aria-hidden="true" />;
});

/** Something you can point at to choose a pixel. With the keyboard, arrow keys move the pixel. */
export function Pick({ h, w, size, pixel, onPixel, label, children, onEnter }: { h: number; w: number; size: { w: number; h: number }; pixel: Cell; onPixel?: (c: Cell) => void; label: string; children: ReactNode; onEnter?: () => void }) {
  const move = (ev: PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor(v * n)));
    onPixel?.({ row: f((ev.clientY - b.top) / b.height, h), col: f((ev.clientX - b.left) / b.width, w) });
  };
  const key = (ev: KeyboardEvent) => {
    if (ev.key === 'Enter') onEnter?.();
    const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[ev.key];
    if (!d) return;
    ev.preventDefault();
    const s = ev.shiftKey ? 1 : 8;
    onPixel?.({ row: Math.min(h - 1, Math.max(0, pixel.row + d[0] * s)), col: Math.min(w - 1, Math.max(0, pixel.col + d[1] * s)) });
  };
  return (
    <div className="fn-pick" role={onPixel ? 'application' : 'img'} aria-label={onPixel ? `${label}. Arrow keys move the chosen pixel.` : label} tabIndex={onPixel ? 0 : undefined} style={{ width: size.w, height: size.h }} onPointerMove={onPixel && move} onPointerDown={onPixel && move} onClick={onPixel && (() => onEnter?.())} onKeyDown={onPixel && key}>
      {children}
    </div>
  );
}
/** A marked rectangle, in cells of a grid of `rows` × `cols`. */
export function Mark({ row, col, rows, cols, h = 1, w = 1, soft, children }: Cell & { rows: number; cols: number; h?: number; w?: number; soft?: boolean; children?: ReactNode }) {
  return (
    <span className="fn-mark" data-soft={soft || undefined} style={{ left: `${(col / cols) * 100}%`, top: `${(row / rows) * 100}%`, width: `${(w / cols) * 100}%`, height: `${(h / rows) * 100}%` }}>
      {children}
    </span>
  );
}

/* ---------------------------------------------------------------- the answer */

/** Everything known about one run: labels for all pixels, places for the names, and the chosen pixel's numbers. */
export function useAnswer(scores: Scores, pixel: Cell | null) {
  const painted = useMemo(() => {
    const { map, counts } = labels(scores);
    const names = anchors(map, scores.h, scores.w, counts);
    const found = counts.map((n, k) => ({ k, share: n / (scores.h * scores.w) })).filter((c) => c.share > 0).sort((a, b) => b.share - a.share);
    let limit = 1;
    for (let i = 0; i < scores.data.length; i++) limit = Math.max(limit, Math.abs(scores.data[i]));
    return { map, names, found, limit };
  }, [scores]);
  const start = painted.names.find((n) => n.k > 0) ?? painted.names[0] ?? { row: 0, col: 0 };
  // A pixel chosen on one run stays at the same place of the photo when the size of the photo changes.
  const at = pixel ? { row: Math.floor(pixel.row * scores.h), col: Math.floor(pixel.col * scores.w) } : { row: start.row, col: start.col };
  const score = scoresAt(scores, at);
  const share = softmax(score);
  const winner = painted.map[at.row * scores.w + at.col];
  return { ...painted, scores, at, score, share, winner, cells: corners(scores, at) };
}
export type AnswerState = ReturnType<typeof useAnswer>;

export type AnswerView = { at: 'class' | 'enlarge'; index: number } | { at: 'softmax' };
export function Answer({ a, src, names, view, dim, setPixel, open, from, fromMids }: {
  a: AnswerState;
  src: string;
  names: string[];
  /** The open card, when it is about this half. */
  view: AnswerView | null;
  /** Another card is open. */
  dim: boolean;
  /** Fractions of the photo. */
  setPixel: (c: Cell) => void;
  open: (v: AnswerView) => void;
  /** Where lines into the class maps start. Leave out to draw your own. */
  from?: number;
  fromMids?: number[];
}) {
  const [over, setOver] = useState<number | null>(null);
  const { dark } = useTheme();
  const { rows, cols, h, w, data } = a.scores;
  const n = rows * cols;
  const m = fit(rows, cols, MAP_BOX);
  const big = fit(h, w, PHOTO_BOX);
  const left = PHOTO_X + (PHOTO_BOX[0] - big.w) / 2;
  const top = TOP + 6;
  const px = left + ((a.at.col + 0.5) / w) * big.w;
  const py = top + ((a.at.row + 0.5) / h) * big.h;
  const y0 = Math.min(...a.cells.map((c) => c.row));
  const x0 = Math.min(...a.cells.map((c) => c.col));
  const [ch, cw] = [Math.max(...a.cells.map((c) => c.row)) - y0 + 1, Math.max(...a.cells.map((c) => c.col)) - x0 + 1];
  const focus = view && 'index' in view ? view.index : null;
  const faint = (k: number) => dim || (focus !== null && focus !== k);
  const off = dim || (view !== null && view.at === 'class');
  const pick = (c: Cell) => setPixel({ row: (c.row + 0.5) / h, col: (c.col + 0.5) / w });
  const scoreTop = Math.max(...a.score.map(Math.abs));
  const legendY = top + big.h + 48;
  const shown = a.found.slice(0, 6);
  return (
    <>
      {/* Both line layers let clicks through: they also lie over the left half of the board. */}
      <Wires width={W} height={H} over>
        {from !== undefined &&
          fromMids!.flatMap((y, i) => Array.from({ length: CLASSES }, (_, k) => <Wire key={`${i}-${k}`} d={curve(from, y, MAPS_X, rowMid(k))} state={(view?.at === 'class' && focus === k) || (view === null && !dim && over === k) ? 'on' : dim || view ? 'off' : 'idle'} />))}
        {Array.from({ length: CLASSES }, (_, k) => (
          <Wire key={k} d={curve(END_X, rowMid(k), left, top + big.h / 2)} state={off || (view && view.at !== 'softmax') ? 'off' : 'idle'} />
        ))}
      </Wires>
      <Wires width={W} height={H} over>
        <path className="fn-win" data-faint={off || undefined} d={`${curve(END_X, rowMid(a.winner), left, py)}H${px}`} style={{ stroke: COLORS[a.winner] }} />
      </Wires>

      <Label x={MAPS_X + 60} y={12} w={170} name="21 class maps" size={`(${rows}, ${cols}, 21)`} strong={!off} dim={dim} />
      <Label x={SCORE_X + 40} y={12} w={90} name="score" size="at this pixel" strong={!off} dim={off} />
      <At x={SHARE_X - 4} y={8} w={92} dim={off} className="nx-label nx-label--strong">
        <button type="button" data-nav="" tabIndex={-1} onClick={() => open({ at: 'softmax' })}>
          <b>softmax</b>
          <small>share</small>
        </button>
      </At>
      {names.map((name, k) => {
        const map = data.subarray(k * n, k * n + n) as Float32Array;
        const y = rowMid(k);
        const wins = k === a.winner;
        return (
          <div key={k}>
            <Neuron
              x={MAPS_X + (MAP_BOX[0] - m.w) / 2}
              y={y - m.h / 2}
              size={m.w}
              height={m.h}
              data={map}
              rows={rows}
              cols={cols}
              limit={a.limit}
              label={`Class map for ${name}`}
              dim={faint(k)}
              active={focus === k && view?.at === 'class'}
              window={{ row: y0, col: x0, h: ch, w: cw }}
              onOver={(on) => setOver(on ? k : null)}
              onOpen={() => open({ at: 'class', index: k })}
            />
            <At x={NAME_X} y={y - 9} w={100} className="fn-name" dim={faint(k)} style={{ fontWeight: wins ? 750 : undefined, color: wins ? 'var(--ink)' : undefined }}>
              <i style={{ background: COLORS[k] }} />
              {name}
            </At>
            <At x={SCORE_X} y={y - 11} w={82} dim={off || faint(k)}>
              <button type="button" data-nav="" tabIndex={-1} className="fn-score" aria-label={`${name}, score ${num(a.score[k], 1)}. See how it was enlarged`} title="See how it was enlarged" data-active={(view?.at === 'enlarge' && focus === k) || undefined} onClick={() => open({ at: 'enlarge', index: k })}>
                <i style={{ background: css(colorOf(a.score[k] / scoreTop, 'signed', dark)), left: a.score[k] < 0 ? 61 + (a.score[k] / scoreTop) * 20 : 61, width: Math.max(1, (Math.abs(a.score[k]) / scoreTop) * 20) }} />
                <span>{num(a.score[k], 1)}</span>
              </button>
            </At>
            <At x={SHARE_X} y={y - 9} w={84} className="fn-share" dim={off || faint(k)}>
              <i>
                <b style={{ transform: `scaleX(${a.share[k]})` }} />
              </i>
              <span>{a.share[k] < 0.0005 ? '0' : a.share[k] > 0.9995 ? '100' : num(a.share[k] * 100, 1)}</span>
            </At>
          </div>
        );
      })}

      <Label x={PHOTO_X + PHOTO_BOX[0] / 2} y={12} w={300} name="One answer for every pixel" size={`(${h}, ${w}), the size of the photo`} strong={!off} dim={off} />
      <At x={left} y={top} dim={off} className="fn-result">
        <Pick h={h} w={w} size={big} pixel={a.at} onPixel={pick} label={`Photo coloured by class. Chosen pixel: ${names[a.winner]}`} onEnter={() => open({ at: 'softmax' })}>
          <Coloured src={src} map={a.map} h={h} w={w} only={over !== null && over > 0 && a.found.some((f) => f.k === over) ? over : null} />
          {a.names.map((q) => (
            <span key={q.k} className="fn-tag" style={{ left: `clamp(48px, ${(q.col / w) * 100}%, calc(100% - 48px))`, top: `min(${(q.row / h) * 100}%, calc(100% - 36px))` }}>
              {names[q.k]}
            </span>
          ))}
          <span className="fn-dot" style={{ left: `${((a.at.col + 0.5) / w) * 100}%`, top: `${((a.at.row + 0.5) / h) * 100}%` }} />
        </Pick>
      </At>
      <At x={left} y={top + big.h + 8} w={big.w} dim={off} className="fn-here">
        <span role="status">
          Pixel ({a.at.row}, {a.at.col}): <b style={{ borderColor: COLORS[a.winner] }}>{names[a.winner]}</b> {pct(a.share[a.winner])}
        </span>
      </At>
      <At x={PHOTO_X} y={legendY} w={PHOTO_BOX[0]} dim={off} className="fn-legend">
        <b>Part of the photo each class wins</b>
        <ul>
          {shown.map((f) => (
            <li key={f.k} onPointerEnter={() => setOver(f.k)} onPointerLeave={() => setOver(null)}>
              <i style={{ background: COLORS[f.k] }} />
              <span>{names[f.k]}</span>
              <em>
                <u style={{ width: `${Math.max(0.6, f.share * 100)}%`, background: COLORS[f.k] }} />
              </em>
              <span>{pct(f.share)}</span>
            </li>
          ))}
        </ul>
        <p>No other class wins a pixel{a.found.length > shown.length ? ', apart from a few specks' : ''}. Every pixel has to get one of the 21 names, so what the model does not know becomes “background”.</p>
      </At>
    </>
  );
}
