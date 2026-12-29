import type { Pack } from '../../engine/pack.ts';
import { gelu, layerNorm, linear } from '../../engine/math.ts';
import type { VitMeta, VitRun } from '../../engine/vit.ts';

/** The values between the two halves of a block, which the engine does not keep. Checked against it in detail.check.mjs. */
export interface BlockDetail {
  /** tokens × hidden: what the block receives. */
  input: Float32Array;
  /** What attention gives back, all heads joined and mixed. */
  attention: Float32Array;
  /** Input plus attention. */
  mid: Float32Array;
  /** tokens × mlp: widened, then after GELU. */
  wide: Float32Array;
  act: Float32Array;
  /** Back to tokens × hidden. */
  narrow: Float32Array;
  /** mid plus narrow: the block's output. */
  out: Float32Array;
}

export function blockDetail(p: Pack<VitMeta>, run: VitRun, li: number): BlockDetail {
  const { hidden_dim: D, num_heads: H, mlp_dim: M } = p.meta;
  const hd = D / H;
  const T = run.tokens.length / D;
  const k = `encoder.layers.encoder_layer_${li}.`;
  const g = (n: string) => p.get(k + n).data;
  const { attn, v } = run.layers[li];
  const input = li ? run.layers[li - 1].out : run.tokens;
  const joined = new Float32Array(T * D);
  for (let h = 0; h < H; h++)
    for (let a = 0; a < T; a++)
      for (let b = 0; b < T; b++)
        for (let i = 0; i < hd; i++) joined[a * D + h * hd + i] += attn[(h * T + a) * T + b] * v[(h * T + b) * hd + i];
  const attention = linear(joined, T, g('self_attention.out_proj.weight'), g('self_attention.out_proj.bias'), D);
  const mid = input.map((x, i) => x + attention[i]);
  const wide = linear(layerNorm(mid, T, g('ln_2.weight'), g('ln_2.bias'), 1e-6), T, g('mlp.0.weight'), g('mlp.0.bias'), M);
  const act = wide.map(gelu);
  const narrow = linear(act, T, g('mlp.3.weight'), g('mlp.3.bias'), D);
  return { input, attention, mid, wide, act, narrow, out: mid.map((x, i) => x + narrow[i]) };
}

/** The class token after the last block, rescaled: what the last layer reads. */
export function classVector(p: Pack<VitMeta>, run: VitRun): Float32Array {
  const last = run.layers[run.layers.length - 1].out;
  return layerNorm(last.slice(0, p.meta.hidden_dim), 1, p.get('encoder.ln.weight').data, p.get('encoder.ln.bias').data, 1e-6);
}
