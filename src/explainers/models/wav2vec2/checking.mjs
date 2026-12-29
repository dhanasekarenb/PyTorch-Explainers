// Helpers for the checks of the speech pages: load packs and sounds, compare lists of numbers.
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { parseWav } from '../tacotron2/sound/wav.ts';

export function checker(folder) {
  const root = new URL(`../../../../public/explainers-data/${folder}/`, import.meta.url);
  let failed = 0;
  const buffer = (f) => {
    const b = readFileSync(new URL(f, root));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
  };
  return {
    load: (p) => readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), buffer(`${p}.bin`)),
    sound: (p) => parseWav(buffer(`${p}.wav`)).channels[0],
    same(name, a, b, tol) {
      let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
      for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
      if (!(worst <= tol)) failed++;
      console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
    },
    ok(name, good, note = '') {
      if (!good) failed++;
      console.log(`${good ? 'ok  ' : 'FAIL'} ${name} ${note}`);
    },
    done() {
      console.log(failed ? `${failed} failed` : 'All match PyTorch.');
      process.exit(failed ? 1 : 0);
    },
  };
}
/** Seven moments spread over a row, as torch.linspace(0, n - 1, 7).long() picks them. */
export const seven = (n) => Array.from({ length: 7 }, (_, i) => Math.floor(Math.fround((i * (n - 1)) / 6)));
