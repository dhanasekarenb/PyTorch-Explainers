/** The CTC rule: join letters that repeat, then drop the blanks. Shared by every speech page here that uses it. */

export interface CtcStep {
  label: number;
  /** new: written down. repeat: the same letter goes on. blank: nothing new here. */
  why: 'new' | 'repeat' | 'blank';
}
export const ctcSteps = (best: ArrayLike<number>, blank = 0): CtcStep[] =>
  Array.from(best, (label, i) => ({ label, why: label === blank ? 'blank' : i > 0 && best[i - 1] === label ? 'repeat' : 'new' }));

/** Text after the first `upTo` steps. */
export const ctcText = (best: ArrayLike<number>, labels: readonly string[], blank = 0, space = '|', upTo = best.length) =>
  ctcSteps(best, blank)
    .slice(0, upTo)
    .filter((s) => s.why === 'new')
    .map((s) => (labels[s.label] === space ? ' ' : labels[s.label]))
    .join('');

export interface Stretch {
  label: number;
  /** First step, and the step after the last one. */
  from: number;
  to: number;
}
/** The written letters with the steps they cover. */
export function stretches(best: ArrayLike<number>, blank = 0): Stretch[] {
  const out: Stretch[] = [];
  for (let i = 0; i < best.length; i++) {
    if (best[i] === blank) continue;
    if (i > 0 && best[i - 1] === best[i]) out[out.length - 1].to = i + 1;
    else out.push({ label: best[i], from: i, to: i + 1 });
  }
  return out;
}

/** Best label and its share at every step, from scores laid out step by step. */
export function readScores(logits: ArrayLike<number>, labels: number): { best: number[]; share: number[]; shares: Float32Array } {
  const steps = logits.length / labels;
  const shares = new Float32Array(logits.length);
  const best: number[] = [];
  const share: number[] = [];
  for (let t = 0; t < steps; t++) {
    let top = 0;
    let total = 0;
    for (let i = 1; i < labels; i++) if (logits[t * labels + i] > logits[t * labels + top]) top = i;
    for (let i = 0; i < labels; i++) total += shares[t * labels + i] = Math.exp(logits[t * labels + i] - logits[t * labels + top]);
    for (let i = 0; i < labels; i++) shares[t * labels + i] /= total;
    best.push(top);
    share.push(shares[t * labels + top]);
  }
  return { best, share, shares };
}
/** Turns rows into columns: scores step by step become one row per label, ready to draw with time to the right. */
export function turn(a: ArrayLike<number>, rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[c * rows + r] = a[r * cols + c];
  return out;
}
