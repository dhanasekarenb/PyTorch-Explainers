/** One rule on every page, the same as CNN Explainer: blue is positive, red is negative, stronger means further from 0.
 *  Filters and weights use teal and brown, so they never look like data. Purple is a share from 0 to 1. */
type RGB = [number, number, number];
const LIGHT = { zero: [246, 247, 249], pos: [8, 81, 156], neg: [165, 15, 21], share: [91, 33, 182], wpos: [1, 102, 94], wneg: [140, 81, 10] } satisfies Record<string, RGB>;
const DARK = { zero: [31, 36, 44], pos: [107, 174, 255], neg: [255, 112, 98], share: [186, 150, 255], wpos: [90, 212, 192], wneg: [226, 170, 92] } satisfies Record<string, RGB>;
export type Scale = 'signed' | 'share' | 'gray' | 'weight';

/** `v` is value ÷ limit: -1 to 1 for signed, 0 to 1 otherwise. */
export function colorOf(v: number, scale: Scale, dark: boolean): RGB {
  const t = Math.min(1, Math.abs(v));
  if (scale === 'gray') return [t * 255, t * 255, t * 255];
  const p = dark ? DARK : LIGHT;
  const end: RGB = scale === 'share' ? p.share : scale === 'weight' ? (v >= 0 ? p.wpos : p.wneg) : v >= 0 ? p.pos : p.neg;
  const k = scale === 'share' ? Math.sqrt(t) : t ** 0.8;
  return [0, 1, 2].map((i) => Math.round(p.zero[i] + (end[i] - p.zero[i]) * k)) as RGB;
}
export const css = (c: RGB) => `rgb(${c[0]} ${c[1]} ${c[2]})`;
/** Black or white text, whichever reads on `c`. */
export function inkOn([r, g, b]: RGB): string {
  const lin = (x: number) => ((x /= 255) <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b) > 0.18 ? '#0d1117' : '#ffffff';
}
export const maxAbs = (a: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
  return m || 1;
};
export const num = (v: number, digits = 2) => (Object.is(Number(v.toFixed(digits)), -0) ? 0 : v).toFixed(digits).replace('-', '−');
export const pct = (v: number) => (v > 0 && v < 0.001 ? 'under 0.1%' : `${(v * 100).toFixed(1)}%`);
