// The shared sound maths. Run: node src/explainers/models/tacotron2/sound/check.mjs
import { parseWav, peaks, siSdr, stft } from './wav.ts';
let failed = 0;
const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: largest difference ${worst.toExponential(1)}`);
};
/** A two-channel 16-bit file with an extra odd-sized chunk before the sound, as some programs write. */
const left = [0, 16384, -32768, 32767];
const right = [1, -1, 100, -100];
const b = new DataView(new ArrayBuffer(36 + 12 + 8 + 16));
const text = (o, s) => [...s].forEach((c, i) => b.setUint8(o + i, c.charCodeAt(0)));
text(0, 'RIFF');
b.setUint32(4, b.byteLength - 8, true);
text(8, 'WAVEfmt ');
b.setUint32(16, 16, true);
[1, 2].forEach((v, i) => b.setUint16(20 + i * 2, v, true));
b.setUint32(24, 8000, true);
b.setUint32(28, 32000, true);
b.setUint16(32, 4, true);
b.setUint16(34, 16, true);
text(36, 'LIST');
b.setUint32(40, 3, true);
text(48, 'data');
b.setUint32(52, 16, true);
left.forEach((v, i) => (b.setInt16(56 + i * 4, v, true), b.setInt16(58 + i * 4, right[i], true)));
const s = parseWav(b.buffer);
same('WAV: rate and seconds', [s.rate, s.seconds], [8000, 4 / 8000], 0);
same('WAV: left', s.channels[0], left.map((v) => v / 32768), 0);
same('WAV: right', s.channels[1], right.map((v) => v / 32768), 1e-8);

const x = Float64Array.from({ length: 300 }, (_, i) => Math.sin(i * 0.31) + 0.4 * Math.cos(i * 1.7) + ((i * 7919) % 13) / 40);
const p = stft(x, 64, 16);
const slow = [];
for (let r = 0; r <= 32; r++)
  for (let c = 0; c <= Math.floor(300 / 16); c++) {
    let re = 0;
    let im = 0;
    for (let i = 0; i < 64; i++) {
      const v = (x[c * 16 - 32 + i] ?? 0) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / 64));
      re += v * Math.cos((2 * Math.PI * r * i) / 64);
      im -= v * Math.sin((2 * Math.PI * r * i) / 64);
    }
    slow.push(Math.hypot(re, im));
  }
same('Fourier transform against the plain sum', p.data, slow, 1e-5);
const { low, high } = peaks([1, -2, 3, 4, -5, 0], 0, 6, 3);
same('Peaks', [...low, ...high], [-2, 3, -5, 1, 4, 0], 0);
// Twice as loud plus noise that shares nothing with the truth, at a tenth of its strength: 20 dB.
const truth = [1, -1, 1, -1];
const noise = [1, 1, -1, -1];
same('SI-SDR', [siSdr(truth.map((v, i) => 2 * v + 0.2 * noise[i]), truth)], [20], 1e-9);
console.log(failed ? `${failed} failed` : 'All good.');
process.exit(failed ? 1 : 0);
