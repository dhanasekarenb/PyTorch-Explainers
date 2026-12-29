/** ResNet's first layer: 7×7 filters, step 2, padding 3, no bias (nn.Conv2d(3, 64, 7, stride=2, padding=3)). */
export const CONV1 = { size: 7, stride: 2, pad: 3, out: 112 } as const;

/** Photo bytes (H × W × 3) to the normalised 3 × H × W input PyTorch gets. */
export function normalise(pixels: Float32Array, mean: number[], std: number[]): Float32Array {
  const n = pixels.length / 3;
  const out = new Float32Array(pixels.length);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = (pixels[i * 3 + c] / 255 - mean[c]) / std[c];
  return out;
}

/** One output number: the 7×7×3 window times the filter, summed. Outside the photo counts as 0. */
export function conv1At(input: Float32Array, side: number, weight: Float32Array, filter: number, row: number, col: number): number {
  const { size: K, stride, pad } = CONV1;
  let s = 0;
  for (let c = 0; c < 3; c++)
    for (let y = 0; y < K; y++) {
      const iy = row * stride - pad + y;
      if (iy < 0 || iy >= side) continue;
      for (let x = 0; x < K; x++) {
        const ix = col * stride - pad + x;
        if (ix < 0 || ix >= side) continue;
        s += input[(c * side + iy) * side + ix] * weight[((filter * 3 + c) * K + y) * K + x];
      }
    }
  return s;
}

export function conv1Map(input: Float32Array, side: number, weight: Float32Array, filter: number): Float32Array {
  const n = CONV1.out;
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) out[r * n + c] = conv1At(input, side, weight, filter, r, c);
  return out;
}
