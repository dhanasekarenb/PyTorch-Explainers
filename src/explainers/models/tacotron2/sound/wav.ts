/** Reading sound files and looking at sound. No browser parts here, so check scripts can use it too. */

export interface Sound {
  /** Samples per second. */
  rate: number;
  /** One array per channel, values from -1 to 1. */
  channels: Float32Array[];
  length: number;
  seconds: number;
}

export const makeSound = (channels: Float32Array[], rate: number): Sound => ({ rate, channels, length: channels[0].length, seconds: channels[0].length / rate });

/** Reads a WAV file with 16-bit whole numbers or 32-bit decimals. The browser's own reader would change the sample rate; this keeps every sample. */
export function parseWav(buf: ArrayBuffer): Sound {
  const v = new DataView(buf);
  const tag = (o: number) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
  if (buf.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('Not a WAV file');
  let format = 0;
  let count = 0;
  let rate = 0;
  let bits = 0;
  for (let o = 12; o + 8 <= buf.byteLength; ) {
    const size = v.getUint32(o + 4, true);
    const at = o + 8;
    if (tag(o) === 'fmt ') {
      format = v.getUint16(at, true);
      count = v.getUint16(at + 2, true);
      rate = v.getUint32(at + 4, true);
      bits = v.getUint16(at + 14, true);
      if (format === 0xfffe) format = v.getUint16(at + 24, true);
    } else if (tag(o) === 'data') {
      const whole = format === 1 && bits === 16;
      if (!count || (!whole && !(format === 3 && bits === 32))) throw new Error(`WAV kind ${format} with ${bits} bits is not supported`);
      const bytes = bits / 8;
      const n = Math.floor(Math.min(size, buf.byteLength - at) / bytes / count);
      const channels = Array.from({ length: count }, () => new Float32Array(n));
      for (let i = 0; i < n; i++)
        for (let c = 0; c < count; c++) {
          const p = at + (i * count + c) * bytes;
          channels[c][i] = whole ? v.getInt16(p, true) / 32768 : v.getFloat32(p, true);
        }
      return makeSound(channels, rate);
    }
    o = at + size + (size % 2);
  }
  throw new Error('WAV file without sound');
}

export const peakOf = (s: Sound) => {
  let m = 0;
  for (const c of s.channels) for (let i = 0; i < c.length; i++) m = Math.max(m, Math.abs(c[i]));
  return m;
};

/** Lowest and highest value per column, for drawing samples `from` to `to` in `bins` columns. */
export function peaks(data: ArrayLike<number>, from: number, to: number, bins: number): { low: Float32Array; high: Float32Array } {
  const low = new Float32Array(bins);
  const high = new Float32Array(bins);
  const step = (to - from) / bins;
  for (let b = 0; b < bins; b++) {
    const s = Math.floor(from + b * step);
    const e = Math.max(s + 1, Math.floor(from + (b + 1) * step));
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = Math.max(0, s); i < Math.min(data.length, e); i++) {
      if (data[i] < lo) lo = data[i];
      if (data[i] > hi) hi = data[i];
    }
    low[b] = lo === Infinity ? 0 : lo;
    high[b] = hi === -Infinity ? 0 : hi;
  }
  return { low, high };
}

/** In-place fast Fourier transform. The length must be a power of two. */
function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    for (let k = 0; k < half; k++) {
      const a = (-2 * Math.PI * k) / len;
      const wr = Math.cos(a);
      const wi = Math.sin(a);
      for (let i = k; i < n; i += len) {
        const j = i + half;
        const xr = re[j] * wr - im[j] * wi;
        const xi = re[j] * wi + im[j] * wr;
        re[j] = re[i] - xr;
        im[j] = im[i] - xi;
        re[i] += xr;
        im[i] += xi;
      }
    }
  }
}

export interface Picture {
  /** Row by row, lowest pitch first. */
  data: Float32Array;
  rows: number;
  cols: number;
}

/**
 * How strong each pitch is at each moment: the size of a short-time Fourier transform with a Hann window. The same numbers as
 * `torch.stft(x, size, hop, window=torch.hann_window(size), pad_mode='constant').abs()`. `size` must be a power of two.
 */
export function stft(x: ArrayLike<number>, size: number, hop: number): Picture {
  const rows = size / 2 + 1;
  const cols = Math.floor(x.length / hop) + 1;
  const data = new Float32Array(rows * cols);
  const hann = Float64Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / size));
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  for (let c = 0; c < cols; c++) {
    const at = c * hop - size / 2;
    for (let i = 0; i < size; i++) {
      re[i] = (x[at + i] ?? 0) * hann[i];
      im[i] = 0;
    }
    fft(re, im);
    for (let r = 0; r < rows; r++) data[r * cols + c] = Math.hypot(re[r], im[r]);
  }
  return { data, rows, cols };
}

/** Loudness from 0 to 1: 1 is `top` (the loudest value by default) and 0 is `range` decibels below it. For drawing only. */
export function loudness(p: Picture, range = 70, top?: number): Picture {
  let max = top ?? 0;
  if (top === undefined) for (const v of p.data) max = Math.max(max, v);
  return { ...p, data: p.data.map((v) => Math.max(0, Math.min(1, 1 + (20 * Math.log10(Math.max(v, 1e-12) / (max || 1))) / range))) };
}

/** Scale-invariant signal-to-distortion ratio, in decibels: how much of `guess` is `truth`, whatever its volume. */
export function siSdr(guess: ArrayLike<number>, truth: ArrayLike<number>): number {
  const n = truth.length;
  let mg = 0;
  let mt = 0;
  for (let i = 0; i < n; i++) {
    mg += guess[i] / n;
    mt += truth[i] / n;
  }
  let dot = 0;
  let own = 0;
  for (let i = 0; i < n; i++) {
    dot += (guess[i] - mg) * (truth[i] - mt);
    own += (truth[i] - mt) ** 2;
  }
  const k = dot / own;
  let noise = 0;
  for (let i = 0; i < n; i++) noise += (guess[i] - mg - k * (truth[i] - mt)) ** 2;
  return 10 * Math.log10((k * k * own) / noise);
}
