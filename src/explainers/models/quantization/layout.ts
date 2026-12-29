import type { Block } from './data';

/** Board geometry, in design pixels, in the manner of the MobileNet V2 page: wide layers are ten maps tall and thin ones five.
 *  One block is open; the total width never changes. Below the maps stand the rulers of all layers. */
export const W = 1600;
export const H = 818;
export const INPUT_X = 20;
export const WHOLE_X = 104;
export const FIRST_X = 186;
export const S = 40;
export const TOP = 112;
export const GAP = 52;
export const BOTTOM = TOP + 9 * GAP + S;
const MID = (TOP + BOTTOM) / 2;
export const wideY = (r: number) => TOP + r * GAP;
export const wideMid = (r: number) => wideY(r) + S / 2;
export const THIN_GAP = 38;
export const thinMid = (r: number) => MID + (r - 2) * THIN_GAP;
export const THIN_TOP = thinMid(0) - 17;
export const THIN_BOTTOM = thinMid(4) + 17;
export const LAST_X = 1340;
export const AVG_X = 1399;
export const OUT_X = 1456;
export const CARD = 580;

const START = FIRST_X + S + 10;
/** From here on a card fits to the left of the open block. */
export const LEFT_FROM = 34 + 18 + CARD + 8;
const SMALL = 26;
const BIG = 32;
export interface Place {
  /** Right edge of what comes in, and where the wide middle starts and ends. */
  from: number;
  /** The open block's columns; null when closed. */
  wide: number | null;
  filtered: number | null;
  change: number | null;
  /** The thin maps that leave the block. */
  out: number;
  size: number;
}
/** With `card`, a card stands beside the open block. In the middle of the board the blocks before it move closer together, so the
 *  card does not cover the answers. */
export function layout(blocks: Block[], groups: number[][], open: number, card: boolean) {
  const b = blocks[open];
  const inside = (b.widens ? 46 + S : 0) + 26 + S + 46 + (b.shortcut ? BIG + 28 : 0);
  const end = LAST_X - 48;
  const size = (i: number) => (i === open || i === open - 1 ? BIG : SMALL);
  const all = blocks.reduce((t, _, i) => t + size(i), 0);
  const bead = (end - START - all - inside - (groups.length - 1) * 8) / (blocks.length - 1);
  const span = (n: number) => blocks.slice(0, n).reduce((t, _, i) => t + size(i) + bead + (groups.some((g) => g.at(-1) === i) ? 8 : 0), START);
  const from = span(open);
  const over = from + inside + BIG + 18 + CARD - (OUT_X - 6);
  const squeeze = card && over > 0 && from < LEFT_FROM ? over / open : 0;
  let x = START;
  const places: Place[] = blocks.map((k, i) => {
    const from = x;
    const p: Place = { from, wide: null, filtered: null, change: null, out: 0, size: size(i) };
    if (i === open) {
      if (k.widens) x = (p.wide = x + 46) + S;
      x = (p.filtered = x + 26) + S;
      x += 46;
      if (k.shortcut) x = (p.change = x) + BIG + 28;
    } else x += i < open ? bead - squeeze : bead;
    p.out = x;
    x += p.size;
    if (groups.some((g) => g.at(-1) === i)) x += 8;
    return p;
  });
  return places;
}

/** A closed block: from thin to wide and back to thin. Block 1 starts from a wide layer. */
export function bead(x1: number, x2: number, startsWide: boolean) {
  const k = Math.min(8, (x2 - x1) * 0.42);
  const [t, b] = [TOP - 4, BOTTOM + 4];
  const left = startsWide ? `M${x1} ${b}V${t}` : `M${x1} ${THIN_BOTTOM}V${THIN_TOP}C${x1 + k * 0.8} ${THIN_TOP} ${x1 + k * 0.2} ${t} ${x1 + k} ${t}`;
  const right = `H${x2 - k}C${x2 - k * 0.2} ${t} ${x2 - k * 0.8} ${THIN_TOP} ${x2} ${THIN_TOP}V${THIN_BOTTOM}C${x2 - k * 0.8} ${THIN_BOTTOM} ${x2 - k * 0.2} ${b} ${x2 - k} ${b}`;
  return left + right + (startsWide ? 'Z' : `H${x1 + k}C${x1 + k * 0.2} ${b} ${x1 + k * 0.8} ${THIN_BOTTOM} ${x1} ${THIN_BOTTOM}Z`);
}
/** The shortcut: out of the top of one thin layer, over the wide middle, into the top of the next thin layer. */
export function hop(from: number, to: number) {
  const y = TOP - 13;
  return `M${from} ${THIN_TOP - 1}V${y + 7}Q${from} ${y} ${from + 7} ${y}H${to - 7}Q${to} ${y} ${to} ${y + 7}V${THIN_TOP - 11}`;
}

/** Where a card goes that leaves the answers free. */
export const FREE_X = OUT_X - 6 - CARD;
/** The rulers: the decimals that the 256 steps of a layer cover, on one common scale. */
export const RULE_0 = 759;
export const RULE_UNIT = 3.2;
