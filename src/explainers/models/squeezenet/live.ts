import { useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import type { ModelMeta } from './data';
import { readWeights, type Cut, type Run } from './engine';
import { prepare } from './resize';
import type { Ask, Reply } from './worker';

export interface Picture {
  key: string;
  /** 224 × 224 × 3 bytes, as floats. */
  pixels: Float32Array;
}
/** Everything the board shows. The parts always belong together, also while a newer run is on its way. */
export interface Shown {
  picture: Picture;
  whole: Run;
  /** The run on the board: `whole`, or the run with half a module off. */
  run: Run;
  cut: Cut | null;
}
const name = (key: string, cut: Cut | null) => (cut ? `${key}/${cut.fire}/${cut.half}` : key);

/** Runs the network for `picture`, then again with `cut` if there is one. Only the latest wish is run. */
export function useLive(model: Pack<ModelMeta>, picture: Picture | null, cut: Cut | null) {
  const weights = useMemo(() => readWeights(model), [model]);
  const worker = useRef<Worker | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState({ done: 0, layer: 'conv1' });
  const [failed, setFailed] = useState(false);
  const [ms, setMs] = useState<number | null>(null);
  const [runs, setRuns] = useState<Array<{ name: string; run: Run }>>([]);

  useEffect(() => {
    const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.current = w;
    setBusy(false);
    setFailed(false);
    w.onmessage = ({ data }: MessageEvent<Reply>) => {
      if ('done' in data) {
        setProgress(data);
        return;
      }
      // A run is about 17 MB, so only the last few are kept.
      setRuns((old) => [{ name: name(data.key, data.cut), run: data.run }, ...old].slice(0, 4));
      if (!data.cut) setMs(data.ms);
      setBusy(false);
    };
    w.onerror = () => {
      setBusy(false);
      setFailed(true);
    };
    w.postMessage({ weights, mean: model.meta.mean, std: model.meta.std } satisfies Ask);
    return () => w.terminate();
  }, [weights, model, attempt]);

  const find = (n: string) => runs.find((r) => r.name === n)?.run;
  const whole = picture && find(picture.key);
  const run = picture && (cut ? whole && find(name(picture.key, cut)) : whole);
  const missing = !!picture && !run;
  useEffect(() => {
    if (!missing || busy || failed || !picture) return;
    setBusy(true);
    setProgress({ done: 0, layer: 'conv1' });
    worker.current!.postMessage({ key: picture.key, pixels: picture.pixels, cut: whole ? cut : null } satisfies Ask);
  }, [missing, busy, failed, picture, whole, cut]);

  const last = useRef<Shown | null>(null);
  if (picture && whole && run && (last.current?.run !== run || last.current.picture !== picture)) last.current = { picture, whole, run, cut };
  return { shown: last.current, waiting: missing, progress, failed, ms, retry: () => setAttempt((n) => n + 1), weights };
}

/** Phones cannot draw more than about 16 million pixels on one canvas. */
const MOST = 16e6;
let count = 0;
/** Reads a photo from the visitor's device. It is only ever held in this page's memory. */
export async function readPhoto(file: File): Promise<Picture> {
  // No colour conversion, as in PyTorch's usual way of reading a file. Phones store photos sideways with a note: that is followed.
  let bitmap = await createImageBitmap(file, { colorSpaceConversion: 'none', imageOrientation: 'from-image' });
  const pixels = bitmap.width * bitmap.height;
  if (pixels > MOST) {
    const s = Math.sqrt(MOST / pixels);
    const big = bitmap;
    bitmap = await createImageBitmap(big, { resizeWidth: Math.max(1, Math.floor(big.width * s)), resizeHeight: Math.max(1, Math.floor(big.height * s)), resizeQuality: 'high' });
    big.close();
  }
  const canvas = document.createElement('canvas');
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const g = canvas.getContext('2d', { willReadFrequently: true })!;
  // See-through parts become white.
  g.fillStyle = '#fff';
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.drawImage(bitmap, 0, 0);
  bitmap.close();
  const { data, width, height } = g.getImageData(0, 0, canvas.width, canvas.height);
  return { key: `own-${++count}`, pixels: Float32Array.from(prepare(data, width, height)) };
}
