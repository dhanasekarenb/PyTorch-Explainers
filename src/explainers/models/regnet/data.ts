import type { Pack } from '../../engine/pack.ts';
import { everySecond, mapsOf, mean, mix, norm, readLine, readRun, relu, rowsOf, runStem, slide, type BaseModel, type BasePhoto, type Run } from '../resnext/shared.ts';

export const LANES = 5;
/** Drawn maps per group, and maps in a group. Every group of this model has 8 maps. */
export const EACH = 2;
export const GROUP = 8;
export const ROWS = LANES * EACH;

export interface BlockMeta {
  stage: number;
  in: number;
  mid: number;
  out: number;
  groups: number;
  /** Numbers in the small layer that sets the dials. */
  small: number;
  stride: number;
  from: number;
  side: number;
  projection: boolean;
}
export interface Member {
  name: string;
  /** depth, w_0, w_a, w_m, maps per group, attention. */
  rule: number[];
  depths: number[];
  widths: number[];
  groups: number[];
  params: number;
  ops: number;
  top1: number;
  /** First trained on another, larger collection of photos. */
  swag: boolean;
}
/** One changed network: a block left out, or two blocks in each other's place. */
export interface Change {
  stage: number;
  skip?: number;
  swap?: [number, number];
}
export interface ModelMeta extends BaseModel {
  family: Member[];
  blocks: BlockMeta[];
  filters: number[];
  outs: number[][];
  lanes: Array<Array<{ group: number; outs: number[] }>>;
  runs: Change[];
  /** Per run, how many of the photos keep their answer. */
  stay: number[];
}
export type PhotoMeta = BasePhoto;

/** Everything the picture draws for one photo. The browser calculates the first layer, block 1 but for its dials, the first maps of
 *  block 2, every grouped filter, every turned map and every shortcut sum. The rest needs all channels and was saved from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const stem = runStem(model, photo, 3);
  const dialsOf = (i: number) => photo.get(`b${i}.dials`).data;
  /** One grouped filter: it reads the 8 maps of its own group. */
  const filter = (read: Float32Array[], first: number, w: Float32Array, side: number, stride: number) => {
    const out = new Float32Array((side / stride) ** 2);
    for (let k = 0; k < GROUP; k++) slide(out, read[first + k], side, w.subarray(k * 9, k * 9 + 9), 3, stride);
    return out;
  };

  // Block 1 with all its channels: block 2 reads them all.
  const one = m.blocks[0];
  const [a, g, c, s] = ['a', 'b', 'c', 'skip'].map((n) => readLine(model, `all.${n}`));
  const lines = (l: { slope: Float32Array }) => Array.from(l.slope, (_, r) => r);
  const allRaw = lines(a).map((r) => norm(mix(stem.maps, a.weight(r)), a, r));
  const allRead = allRaw.map(relu);
  const allTurned = lines(g).map((r) => relu(norm(filter(allRead, Math.floor(r / GROUP) * GROUP, g.weight(r), one.from, one.stride), g, r)).map((v) => v * dialsOf(0)[r]));
  const allChange = lines(c).map((r) => norm(mix(allTurned, c.weight(r)), c, r));
  const small = stem.maps.map((p) => everySecond(p, one.from, one.stride));
  const allSkip = lines(s).map((r) => norm(mix(small, s.weight(r)), s, r));
  const allOut = allChange.map((q, r) => q.map((v, k) => Math.max(0, v + allSkip[r][k])));
  const second = readLine(model, 'all.a1');

  let before: Float32Array[] = m.filters.map((f) => stem.maps[f]);
  const blocks = m.blocks.map((b, i) => {
    const lanes = m.lanes[i];
    const outs = lanes.flatMap((l) => l.outs);
    const channels = lanes.flatMap((l) => Array.from({ length: GROUP }, (_, k) => l.group * GROUP + k));
    const [reduce, group, widen] = ['a', 'b', 'c'].map((n) => readLine(model, `b${i}.${n}`));
    const input = before;
    const raw = i === 0 ? channels.map((k) => allRaw[k]) : i === 1 ? channels.map((_, r) => norm(mix(allOut, second.weight(r)), second, r)) : mapsOf(photo, `b${i}.a`, channels.length);
    const members = raw.map(relu);
    const rawGrouped = outs.map((_, r) => norm(filter(members, laneOf(r) * GROUP, group.weight(r), b.from, b.stride), group, r));
    const grouped = rawGrouped.map(relu);
    const dials = dialsOf(i);
    const own = outs.map((k) => dials[k]);
    const turned = grouped.map((q, r) => q.map((v) => v * own[r]));
    const change = i === 0 ? m.outs[0].map((k) => allChange[k]) : mapsOf(photo, `b${i}.c`, ROWS);
    const skip = i === 0 ? m.outs[0].map((k) => allSkip[k]) : b.projection ? mapsOf(photo, `b${i}.skip`, ROWS) : before;
    const result = change.map((q, r) => q.map((v, k) => Math.max(0, v + skip[r][k])));
    before = result;
    const squeeze = {
      hidden: photo.get(`b${i}.hidden`).data,
      small: rowsOf(model, `b${i}.small`),
      smallBias: model.get(`b${i}.small.bias`).data,
      dial: rowsOf(model, `b${i}.dial`),
      dialBias: model.get(`b${i}.dial.bias`).data,
    };
    return { ...b, lanes, outs, channels, input, reduce, group, widen, raw, members, rawGrouped, grouped, average: grouped.map(mean), dials, own, squeeze, turned, change, skip, result };
  });
  return { stem, first: m.filters.map((f) => stem.maps[f]), blocks, averages: blocks[15].result.map(mean) };
}
export type Net = ReturnType<typeof buildNet>;
export type Block = Net['blocks'][number];
export const laneOf = (row: number) => Math.floor(row / EACH);
/** Where the map that a row of the first column shows sits among the maps of its block. */
export const memberAt = (b: Pick<Block, 'outs'>, row: number) => laneOf(row) * GROUP + (b.outs[row] % GROUP);

/** How one dial is set: each small number times its weight, the bias, and a sigmoid. */
export function setDial(b: Block, row: number) {
  const { hidden, dial, dialBias } = b.squeeze;
  const parts = Array.from(hidden, (h, j) => ({ j, value: Math.max(0, h), weight: dial[row][j], adds: Math.max(0, h) * dial[row][j] }));
  const sum = parts.reduce((t, p) => t + p.adds, 0) + dialBias[row];
  return { parts, bias: dialBias[row], sum, dial: 1 / (1 + Math.exp(-sum)) };
}
/** How one small number is made from the averages: the drawn channels, all others together, and the bias. */
export function makeSmall(b: Block, j: number) {
  const { hidden, small, smallBias } = b.squeeze;
  const drawn = b.average.reduce((t, v, r) => t + v * small[j][r], 0);
  return { drawn, bias: smallBias[j], others: hidden[j] - smallBias[j] - drawn, sum: hidden[j] };
}
export const runOf = (photo: Pack<PhotoMeta>, change: number | null): Run | null => (change === null ? null : readRun(photo, 'runs', change));
/** Which block stands at place `i` in the changed network, or null when it is left out. */
export const placed = (c: Change | null, i: number) => (c?.skip === i ? null : c?.swap ? (c.swap[0] === i ? c.swap[1] : c.swap[1] === i ? c.swap[0] : i) : i);
