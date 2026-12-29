/** The few tensor operations the live models need. Matrices are row-major Float32Arrays. */
export function softmax(x: ArrayLike<number>, temperature = 1): Float32Array {
  const out = new Float32Array(x.length);
  let max = -Infinity;
  for (let i = 0; i < x.length; i++) max = Math.max(max, x[i]);
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += out[i] = Math.exp((x[i] - max) / temperature);
  for (let i = 0; i < x.length; i++) out[i] /= sum;
  return out;
}

export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** y = x · Wᵀ + b for each of the `rows` rows of x, as nn.Linear does. W is out × in. */
export function linear(x: Float32Array, rows: number, W: Float32Array, b: Float32Array | null, outDim: number): Float32Array {
  const inDim = x.length / rows;
  const y = new Float32Array(rows * outDim);
  for (let r = 0; r < rows; r++)
    for (let o = 0; o < outDim; o++) {
      let s = b ? b[o] : 0;
      for (let i = 0; i < inDim; i++) s += x[r * inDim + i] * W[o * inDim + i];
      y[r * outDim + o] = s;
    }
  return y;
}

export function layerNorm(x: Float32Array, rows: number, w: Float32Array, b: Float32Array, eps: number): Float32Array {
  const d = x.length / rows;
  const y = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) {
    let mean = 0;
    for (let i = 0; i < d; i++) mean += x[r * d + i];
    mean /= d;
    let v = 0;
    for (let i = 0; i < d; i++) v += (x[r * d + i] - mean) ** 2;
    const sd = Math.sqrt(v / d + eps);
    for (let i = 0; i < d; i++) y[r * d + i] = ((x[r * d + i] - mean) / sd) * w[i] + b[i];
  }
  return y;
}

/** Error function by its Taylor series, continued fraction beyond 3: enough for float32. */
export function erf(x: number): number {
  const a = Math.abs(x);
  if (a > 6) return Math.sign(x);
  if (a < 3) {
    let term = a;
    let sum = a;
    for (let n = 1; n < 60; n++) {
      term *= (-a * a) / n;
      sum += term / (2 * n + 1);
    }
    return Math.sign(x) * sum * (2 / Math.sqrt(Math.PI));
  }
  let f = 0;
  for (let k = 40; k > 0; k--) f = k / 2 / (a + f);
  return Math.sign(x) * (1 - Math.exp(-a * a) / Math.sqrt(Math.PI) / (a + f));
}

export const gelu = (x: number) => 0.5 * x * (1 + erf(x / Math.SQRT2));

export function topK(p: ArrayLike<number>, k: number): Array<{ index: number; value: number }> {
  return Array.from({ length: p.length }, (_, index) => ({ index, value: p[index] }))
    .sort((a, b) => b.value - a.value)
    .slice(0, k);
}
