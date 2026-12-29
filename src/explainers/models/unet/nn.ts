/** The few layers the small trained picture models need, as PyTorch computes them. One picture at a time: channels × rows × cols. */
export interface Maps {
  c: number;
  h: number;
  w: number;
  d: Float32Array;
}
export const maps = (c: number, h: number, w: number, d = new Float32Array(c * h * w)): Maps => ({ c, h, w, d });
export const mapOf = (m: Maps, i: number) => m.d.subarray(i * m.h * m.w, (i + 1) * m.h * m.w);

/** nn.Conv2d. `weight` is out × in × k × k. */
export function conv(x: Maps, weight: Float32Array, out: number, k: number, stride = 1, pad = 0, bias?: ArrayLike<number>): Maps {
  const h = Math.floor((x.h + 2 * pad - k) / stride) + 1;
  const w = Math.floor((x.w + 2 * pad - k) / stride) + 1;
  const y = maps(out, h, w);
  const sum = new Float64Array(h * w);
  for (let o = 0; o < out; o++) {
    sum.fill(bias ? bias[o] : 0);
    for (let i = 0; i < x.c; i++)
      for (let a = 0; a < k; a++)
        for (let b = 0; b < k; b++) {
          const v = weight[((o * x.c + i) * k + a) * k + b];
          const c0 = Math.max(0, Math.ceil((pad - b) / stride));
          const c1 = Math.min(w, Math.floor((x.w - 1 + pad - b) / stride) + 1);
          for (let r = 0; r < h; r++) {
            const ir = r * stride - pad + a;
            if (ir < 0 || ir >= x.h) continue;
            const from = (i * x.h + ir) * x.w - pad + b;
            for (let c = c0; c < c1; c++) sum[r * w + c] += v * x.d[from + c * stride];
          }
        }
    y.d.set(sum, o * h * w);
  }
  return y;
}

/** nn.ConvTranspose2d: every input cell paints a k × k square. `weight` is in × out × k × k. */
export function grow(x: Maps, weight: Float32Array, out: number, k: number, stride: number, pad = 0, bias?: ArrayLike<number>): Maps {
  const h = (x.h - 1) * stride - 2 * pad + k;
  const w = (x.w - 1) * stride - 2 * pad + k;
  const y = maps(out, h, w);
  const sum = new Float64Array(h * w);
  for (let o = 0; o < out; o++) {
    sum.fill(bias ? bias[o] : 0);
    for (let i = 0; i < x.c; i++)
      for (let r = 0; r < x.h; r++)
        for (let c = 0; c < x.w; c++) {
          const v = x.d[(i * x.h + r) * x.w + c];
          if (v === 0) continue;
          for (let a = 0; a < k; a++) {
            const yr = r * stride - pad + a;
            if (yr < 0 || yr >= h) continue;
            for (let b = 0; b < k; b++) {
              const yc = c * stride - pad + b;
              if (yc >= 0 && yc < w) sum[yr * w + yc] += v * weight[((i * out + o) * k + a) * k + b];
            }
          }
        }
    y.d.set(sum, o * h * w);
  }
  return y;
}

/** Batch norm in evaluation mode, already worked out as one stretch and one shift per map. */
export function rescale(x: Maps, slope: ArrayLike<number>, shift: ArrayLike<number>, bend: (v: number) => number): Maps {
  const n = x.h * x.w;
  return { ...x, d: x.d.map((v, i) => bend(v * slope[Math.floor(i / n)] + shift[Math.floor(i / n)])) };
}
export const relu = (v: number) => (v > 0 ? v : 0);

/** nn.MaxPool2d(2). */
export function halve(x: Maps): Maps {
  const y = maps(x.c, x.h >> 1, x.w >> 1);
  for (let i = 0; i < x.c; i++)
    for (let r = 0; r < y.h; r++)
      for (let c = 0; c < y.w; c++) {
        const k = (i * x.h + r * 2) * x.w + c * 2;
        y.d[(i * y.h + r) * y.w + c] = Math.max(x.d[k], x.d[k + 1], x.d[k + x.w], x.d[k + x.w + 1]);
      }
  return y;
}

/** One place on one input map that a sum reads. */
export interface Read {
  row: number;
  col: number;
  inside: boolean;
  value: number;
  weight: number;
}
/** How one cell of a convolution was made: per input map its k × k products and what they add. */
export function readConv(x: Maps, weight: Float32Array, k: number, stride: number, pad: number, o: number, row: number, col: number) {
  return Array.from({ length: x.c }, (_, i) => {
    const cells = Array.from({ length: k * k }, (_, j): Read => {
      const r = row * stride - pad + Math.floor(j / k);
      const c = col * stride - pad + (j % k);
      const inside = r >= 0 && c >= 0 && r < x.h && c < x.w;
      return { row: r, col: c, inside, value: inside ? x.d[(i * x.h + r) * x.w + c] : 0, weight: weight[(o * x.c + i) * k * k + j] };
    });
    return { map: i, cells, adds: cells.reduce((t, c) => t + c.value * c.weight, 0) };
  });
}
/** The same for an enlarging layer: which input cells reach this output cell. */
export function readGrow(x: Maps, weight: Float32Array, out: number, k: number, stride: number, pad: number, o: number, row: number, col: number) {
  const from: Array<{ r: number; c: number; a: number; b: number }> = [];
  for (let r = 0; r < x.h; r++)
    for (let c = 0; c < x.w; c++) {
      const [a, b] = [row + pad - r * stride, col + pad - c * stride];
      if (a >= 0 && b >= 0 && a < k && b < k) from.push({ r, c, a, b });
    }
  return Array.from({ length: x.c }, (_, i) => {
    const cells = from.map(({ r, c, a, b }): Read => ({ row: r, col: c, inside: true, value: x.d[(i * x.h + r) * x.w + c], weight: weight[((i * out + o) * k + a) * k + b] }));
    return { map: i, cells, adds: cells.reduce((t, c) => t + c.value * c.weight, 0) };
  });
}
export type Part = ReturnType<typeof readConv>[number];
