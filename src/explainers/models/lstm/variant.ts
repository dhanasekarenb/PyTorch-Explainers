import type { Pack } from '../../engine/pack.ts';
import { linear, softmax } from '../../engine/math.ts';
import { cleanText, lstmStep, type LstmMeta, type LstmStep } from '../../engine/lstm.ts';

export interface Change {
  /** Hold every forget gate at this value: 0 drops all old memory, 1 keeps all of it. */
  forget?: 0 | 1;
  /** Set the memory and the last output to 0 just before this step. */
  wipeAt?: number;
}

/** runLstm with one part changed. With no change, the steps are the engine's own. */
export function runChanged(p: Pack<LstmMeta>, text: string, change: Change): LstmStep[] {
  const steps: LstmStep[] = [];
  for (const [i, ch] of [...`\n${cleanText(p.meta, text)}`].entries()) {
    const s = lstmStep(p, ch, i === change.wipeAt ? undefined : steps.at(-1));
    if (change.forget !== undefined) {
      const f = change.forget;
      s.forget = s.forget.map(() => f);
      s.c = s.cPrev.map((v, k) => f * v + s.input[k] * s.candidate[k]);
      s.h = s.c.map((v, k) => s.output[k] * Math.tanh(v));
      s.logits = linear(s.h, 1, p.get('head.weight').data, p.get('head.bias').data, p.meta.chars.length);
    }
    steps.push(s);
  }
  return steps;
}

export const probsOf = (s: LstmStep) => softmax(s.logits);

export interface Score {
  right: number;
  of: number;
  /** Largest memory value reached, ignoring its sign. */
  peak: number;
}
/** How often the first guess was the letter that really came next, inside this text. */
export function scoreRun(meta: LstmMeta, steps: LstmStep[]): Score {
  let right = 0;
  let peak = 0;
  steps.forEach((s, i) => {
    for (const v of s.c) peak = Math.max(peak, Math.abs(v));
    const next = steps[i + 1];
    if (next && meta.chars[s.logits.indexOf(Math.max(...s.logits))] === next.char) right++;
  });
  return { right, of: steps.length - 1, peak };
}
