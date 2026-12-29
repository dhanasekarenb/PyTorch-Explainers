/** Turning a drawing into the 8 × 8 input. The board is 32 × 32 squares, like the bitmaps the dataset was made from. */
export const BOARD = 32;
export type Point = [x: number, y: number];
export type Stroke = Point[];

/** Marks every square whose centre is within `r` of a line. 1 = ink. */
export function paint(strokes: Stroke[], r: number): Float32Array {
  const out = new Float32Array(BOARD * BOARD);
  for (const s of strokes)
    for (let i = 0; i < s.length; i++) {
      const [ax, ay] = s[Math.max(0, i - 1)];
      const [bx, by] = s[i];
      const dx = bx - ax;
      const dy = by - ay;
      const len = dx * dx + dy * dy;
      const y1 = Math.min(BOARD - 1, Math.ceil(Math.max(ay, by) + r));
      const x1 = Math.min(BOARD - 1, Math.ceil(Math.max(ax, bx) + r));
      for (let y = Math.max(0, Math.floor(Math.min(ay, by) - r)); y <= y1; y++)
        for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - r)); x <= x1; x++) {
          const px = x + 0.5;
          const py = y + 0.5;
          const t = len ? Math.min(1, Math.max(0, ((px - ax) * dx + (py - ay) * dy) / len)) : 0;
          if ((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2 <= r * r) out[y * BOARD + x] = 1;
        }
    }
  return out;
}

function box(strokes: Stroke[]) {
  const p = strokes.flat();
  const xs = p.map((q) => q[0]);
  const ys = p.map((q) => q[1]);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

/** Too small to be a digit yet. */
export const isTiny = (strokes: Stroke[]) => {
  if (!strokes.length) return true;
  const b = box(strokes);
  return Math.max(b.w, b.h) < 7;
};

/**
 * Centres the drawing and makes it fill the height, as the digits in the dataset do. They also all have about the same
 * amount of ink (30% of the squares, measured over the 1,797 pictures), so the line is thickened until it has that.
 */
export function fit(strokes: Stroke[]): Float32Array {
  const b = box(strokes);
  let out: Float32Array = new Float32Array(BOARD * BOARD);
  for (let r = 1.5; r <= 5; r += 0.25) {
    const room = BOARD - 2 * r;
    const k = Math.min(room / Math.max(b.h, 0.01), Math.min(room, 28 - 2 * r) / Math.max(b.w, 0.01));
    const move = (p: Point): Point => [BOARD / 2 + (p[0] - b.x - b.w / 2) * k, BOARD / 2 + (p[1] - b.y - b.h / 2) * k];
    out = paint(strokes.map((s) => s.map(move)), r);
    if (out.reduce((a, v) => a + v, 0) >= 0.3 * BOARD * BOARD) break;
  }
  return out;
}

/** Share of ink in every 4 × 4 block: 8 × 8 values from 0 to 1. */
export function shrink(bitmap: Float32Array): Float32Array {
  const out = new Float32Array(64);
  for (let y = 0; y < BOARD; y++) for (let x = 0; x < BOARD; x++) out[(y >> 2) * 8 + (x >> 2)] += bitmap[y * BOARD + x] / 16;
  return out;
}
