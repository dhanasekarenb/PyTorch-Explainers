import type { Net } from './data';
import type { Candidate, Judged } from './boxes';

/** Board geometry in design pixels. */
export const W = 1600;
export const H = 752;
export const TOP = 112;
export const PITCH = 52;
export const S = 40;
export const BOTTOM = TOP + 9 * PITCH + S;
export const MID = (TOP + BOTTOM) / 2;
export const PHOTO = { x: 16, w: 180 };
export const BACK = { x: 226, w: 36, pitch: 42 };
export const PYR = { x: 508, cell: 3.2, gap: 4, y: [140, 316, 492] };
export const SCORE = { x: 652, w: 32, pitch: 37 };
export const REGION = { x: 792, w: 190 };
export const CROP = { x: 1016 };
export const STRIP = { x: 1074, w: 16 };
export const FATE = { x: 1106, w: 128 };
export const FINAL = { x: 1276, w: 308 };
export const CARD = 580;
export const rowY = (r: number) => TOP + r * PITCH;
export const rowMid = (r: number) => rowY(r) + S / 2;

export type Fate = 'kept' | 'double' | 'weak';
export interface Row {
  proposal: number;
  fate: Fate;
  /** The class shown: that of the strongest guess of this proposal. */
  label: number;
  share: number;
  /** For a double, the proposal whose box removed it. */
  by?: number;
  iou?: number;
}
export function fateOf(net: Net, strong: Candidate[], judged: Judged[], proposal: number): Row {
  // A proposal can pass with more than one class: a kept box counts before a double.
  const mine = judged.filter((j) => strong[j.index].proposal === proposal);
  const j = mine.find((v) => v.by === null) ?? mine[0];
  if (j) {
    const c = strong[j.index];
    return { proposal, fate: j.by === null ? 'kept' : 'double', label: c.label, share: c.score, by: j.by === null ? undefined : strong[j.by].proposal, iou: j.iou };
  }
  const s = net.shares[proposal];
  let label = 0;
  for (let i = 1; i < s.length; i++) if (s[i] > s[label]) label = i;
  return { proposal, fate: 'weak', label, share: s[label] };
}
/** Ten proposals that show every fate: answers, doubles and regions with nothing certain in them. `also` is always among them. */
export function chooseRows(net: Net, strong: Candidate[], judged: Judged[], also: number): Row[] {
  const seen = new Set<number>();
  const take = (list: number[], n: number) => {
    const out: number[] = [];
    for (const p of list) if (out.length < n && !seen.has(p)) (seen.add(p), out.push(p));
    return out;
  };
  const by = (keep: boolean) => judged.filter((j) => (j.by === null) === keep).map((j) => strong[j.index].proposal);
  const passed = new Set(strong.map((c) => c.proposal));
  const weak = net.proposals.map((p) => p.index).filter((p) => !passed.has(p));
  const kept = take(by(true), 5);
  const double = take(by(false), 4);
  const rows = [...kept, ...double, ...take(weak, 10 - kept.length - double.length)];
  if (rows.length < 10) rows.push(...take(net.proposals.map((p) => p.index), 10 - rows.length));
  if (!rows.includes(also)) rows[rows.length - 1] = also;
  return rows.map((p) => fateOf(net, strong, judged, p));
}
