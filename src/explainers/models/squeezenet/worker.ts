import { normalise } from '../../engine/conv';
import { runSqueezeNet, type Cut, type Run, type Weights } from './engine';

/** Runs the network away from the page, so the page never freezes. Nothing here talks to a server. */
export type Ask = { weights: Weights; mean: number[]; std: number[] } | { key: string; pixels: Float32Array; cut: Cut | null };
export type Reply = { done: number; layer: string } | { key: string; cut: Cut | null; run: Run; ms: number };

const scope = self as unknown as { onmessage: (ev: MessageEvent<Ask>) => void; postMessage: (r: Reply) => void };
let model: Extract<Ask, { weights: Weights }>;
/** The latest full run. Switching half a module off starts from it. */
let whole: { key: string; run: Run } | null = null;

scope.onmessage = ({ data }) => {
  if ('weights' in data) {
    model = data;
    return;
  }
  const { key, pixels, cut } = data;
  const start = performance.now();
  const tell = (done: number, layer: string) => scope.postMessage({ done, layer });
  const input = whole?.key === key ? whole.run.input : normalise(pixels, model.mean, model.std);
  if (whole?.key !== key) whole = { key, run: runSqueezeNet(model.weights, input, null, null, tell) };
  const run = cut ? runSqueezeNet(model.weights, input, cut, whole.run, tell) : whole.run;
  scope.postMessage({ key, cut, run, ms: performance.now() - start });
};
