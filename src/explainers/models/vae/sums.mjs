// The sums a card shows, for a few cells of every layer, against the values of the run.
import { readConv, readGrow } from '../unet/nn.ts';
import { BEND, readDense } from './seq.ts';

export function checkSums(p, layers, same) {
  const got = [];
  const want = [];
  for (const d of layers) {
    const { layer: l, from, out, key } = d;
    const w = p.get(`${key}.weight`).data;
    for (let t = 0; t < 6; t++) {
      const [c, r, q] = [(t * 5) % out.c, (t * 3 + 1) % out.h, (t * 5 + 2) % out.w];
      const n = (c * out.h + r) * out.w + q;
      let z = p.has(`${key}.bias`) ? p.get(`${key}.bias`).data[l.kind === 'dense' ? n : c] : 0;
      if (l.kind === 'dense') for (const x of readDense(d, w, n)) z += x.value * x.weight;
      else for (const x of l.kind === 'conv' ? readConv(from, w, l.k, l.stride, l.pad, c, r, q) : readGrow(from, w, out.c, l.k, l.stride, l.pad, c, r, q)) z += x.adds;
      if (l.norm) z = z * p.get(`${key}.slope`).data[c] + p.get(`${key}.shift`).data[c];
      got.push(BEND[l.bend](z));
      want.push(out.d[n]);
    }
  }
  same('sums in the cards', got, want);
}
