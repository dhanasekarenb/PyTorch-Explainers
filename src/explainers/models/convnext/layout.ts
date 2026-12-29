import { FIRST, type Block } from './data';

/** Board geometry, in design pixels. Ten maps per layer; a row keeps its map through a whole stage. One block is open wide, the
 *  others show only the maps that leave them, and the total width never changes. */
export const W = 1600;
export const H = 752;
export const ROWS_Y = 112;
export const GAP = 52;
export const S = 40;
export const SMALL = 26;
export const TOP = ROWS_Y;
export const BOTTOM = TOP + 9 * GAP + S;
export const mid = (r: number) => TOP + r * GAP + S / 2;
export const INPUT_X = 20;
export const PATCH_X = 128;
export const AVG_X = 1399;
export const OUT_X = 1456;
export const CARD = 580;

const START = PATCH_X + S;
const END = AVG_X - 28;
/** Room for the crossing lines in front of a shrinking layer. */
const FAN = 28;
/** Steps of the open block, from the right edge of what comes in. */
const FILTER = 26;
const NORM = FILTER + S + 18;
const WIDE = NORM + S + 44;
const GELU = WIDE + S + 18;
const NARROW = GELU + S + 44;
const SUM = NARROW + S + 26;

export interface Open {
  filter: number;
  norm: number;
  wide: number;
  gelu: number;
  narrow: number;
}
export interface Place {
  /** The shrinking layer in front of a stage's first block. */
  shrink: number | null;
  /** Right edge of the maps that come in. */
  from: number;
  /** The open block's columns; null when closed. */
  open: Open | null;
  out: number;
}
/** `card`: a card stands beside the open block. Blocks near the middle then move a little, so the card fits on one side. */
export function layout(blocks: Block[], open: number, card: boolean) {
  const n = blocks.length;
  const plain = (END - START - SUM - n * SMALL - 3 * (FAN + SMALL)) / (n - 1);
  const place = (before: number, after: number) => {
    let x = START;
    return blocks.map((b, i): Place => {
      let shrink: number | null = null;
      if (b.stage > 0 && FIRST[b.stage] === i) x = (shrink = x + FAN) + SMALL;
      const from = x;
      x += i === open ? SUM : i < open ? before : after;
      const out = x;
      x += SMALL;
      return { shrink, from, out, open: i === open ? { filter: from + FILTER, norm: from + NORM, wide: from + WIDE, gelu: from + GELU, narrow: from + NARROW } : null };
    });
  };
  const places = place(plain, plain);
  if (!card) return places;
  const { from, out } = places[open];
  const tooFar = out + SMALL + 14 + CARD - (W - 8);
  const tooNear = 8 + CARD + 14 + SMALL - from;
  if (tooFar <= 0 || tooNear <= 0) return places;
  // Move left by closing the gaps before the block, or right by closing those after it, whichever is less.
  const left = tooFar / open;
  const right = tooNear / (n - 1 - open);
  return tooFar < tooNear ? place(Math.max(3, plain - left), plain + tooFar / (n - 1 - open)) : place(plain + tooNear / open, Math.max(3, plain - right));
}
/** Where the card goes. With `answers`, it leaves the answers on the right free. */
export function cardX(p: Place, answers: boolean) {
  const right = p.out + SMALL + 14;
  if (right + CARD <= (answers ? OUT_X - 6 : W - 8)) return right;
  const left = p.from - SMALL - 14 - CARD;
  return left >= 4 ? left : answers ? OUT_X - 6 - CARD : W - 8 - CARD;
}
/** The shortcut: out of the top of one column, over the block, into the top of the next. */
export function hop(from: number, to: number) {
  const y = TOP - 12;
  return `M${from} ${TOP + 5}V${y + 6}Q${from} ${y} ${from + 6} ${y}H${to - 6}Q${to} ${y} ${to} ${y + 6}V${TOP + 5}`;
}
