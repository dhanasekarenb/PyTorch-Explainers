/** The rule that draws every RegNet, as torchvision's BlockParams.from_init_params calculates it. No React here: check.mjs runs it. */

/** The numbers of the rule: blocks, first width, slope of the line, step between widths, maps per group, and channel attention. */
export interface Rule {
  depth: number;
  w0: number;
  wa: number;
  wm: number;
  group: number;
  dials: boolean;
}
/** The way of one block from the straight line to its width. */
export interface Step {
  line: number;
  /** How many times the step fits, before and after rounding. */
  times: number;
  power: number;
  exact: number;
  width: number;
}
export interface Shape {
  steps: Step[];
  depths: number[];
  widths: number[];
  groups: number[];
}
const f = Math.fround;
/** PyTorch rounds halves to the even number. */
const round = (v: number) => {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r;
};
/** The nearest width that the groups divide, but never more than a tenth smaller. */
function divisible(v: number, by: number) {
  const n = Math.max(by, Math.floor(Math.floor(v + by / 2) / by) * by);
  return n < 0.9 * v ? n + by : n;
}
export function draw({ depth, w0, wa, wm, group }: Rule): Shape {
  const steps = Array.from({ length: depth }, (_, j): Step => {
    const line = f(f(j * f(wa)) + w0);
    const times = f(f(Math.log(f(line / w0))) / f(Math.log(wm)));
    const power = round(times);
    const exact = f(w0 * f(Math.pow(wm, power)));
    return { line, times, power, exact, width: round(f(exact / 8)) * 8 };
  });
  const shape: Shape = { steps, depths: [], widths: [], groups: [] };
  steps.forEach((s, j) => {
    if (j && s.width === steps[j - 1].width) shape.depths[shape.depths.length - 1]++;
    else {
      const g = Math.min(group, s.width);
      shape.depths.push(1);
      shape.groups.push(g);
      shape.widths.push(divisible(s.width, g));
    }
  });
  return shape;
}
/** Weights of the network with this shape, and its multiplications for a photo of 224 × 224. */
export function costOf(shape: Shape, dials: boolean) {
  let [weights, ops, width, side] = [3 * 32 * 9 + 2 * 32, 3 * 32 * 9 * 112 * 112, 32, 112];
  shape.widths.forEach((w, s) => {
    for (let j = 0; j < shape.depths[s]; j++) {
      const after = j ? side : Math.ceil(side / 2);
      const small = dials ? round(width / 4) : 0;
      const grouped = w * shape.groups[s] * 9;
      const changes = j === 0;
      weights += width * w + grouped + w * w + 6 * w + (dials ? 2 * w * small + small + w : 0) + (changes ? width * w + 2 * w : 0);
      ops += width * w * side * side + (grouped + w * w + (changes ? width * w : 0)) * after * after + 2 * w * small;
      [width, side] = [w, after];
    }
  });
  return { weights: weights + (width + 1) * 1000, ops: ops + width * 1000 };
}
export const fromList = ([depth, w0, wa, wm, group, dials]: number[]): Rule => ({ depth, w0, wa, wm, group, dials: !!dials });
