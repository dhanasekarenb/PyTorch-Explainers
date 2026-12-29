import type { Pack } from './pack.ts';
import { gelu, layerNorm, linear, softmax } from './math.ts';

export interface VitMeta {
  image_size: number;
  patch_size: number;
  num_layers: number;
  num_heads: number;
  hidden_dim: number;
  mlp_dim: number;
  num_classes: number;
  testAccuracy: number;
  testCount: number;
  trainCount: number;
  params: number;
  /** True digit of each array in `examples`. The last `misread` of them are ones the model gets wrong. */
  labels: number[];
  misread: number;
  refExample: number;
  torch: string;
}
export interface VitLayer {
  /** heads × tokens × tokens. Row = the token that looks, column = the token it looks at. Rows sum to 1. */
  attn: Float32Array;
  /** Attention scores before softmax, same shape. */
  scores: Float32Array;
  /** heads × tokens × headDim. */
  q: Float32Array;
  k: Float32Array;
  v: Float32Array;
  /** tokens × hidden, after this whole block. */
  out: Float32Array;
}
export interface VitRun {
  /** patches × hidden, before position is added. */
  patches: Float32Array;
  /** tokens × hidden (class token first), position added: what block 0 receives. */
  tokens: Float32Array;
  layers: VitLayer[];
  logits: Float32Array;
  probs: Float32Array;
}

/** torchvision VisionTransformer, evaluation mode. `image` is size × size, 0 to 1. */
export function runVit(p: Pack<VitMeta>, image: Float32Array): VitRun {
  const m = p.meta;
  const g = (n: string) => p.get(n).data;
  const { image_size: S, patch_size: P, hidden_dim: D, num_heads: H } = m;
  const side = S / P;
  const N = side * side;
  const T = N + 1;
  const hd = D / H;
  const cw = g('conv_proj.weight');
  const cb = g('conv_proj.bias');
  const patches = new Float32Array(N * D);
  for (let n = 0; n < N; n++)
    for (let d = 0; d < D; d++) {
      let s = cb[d];
      for (let c = 0; c < 3; c++)
        for (let y = 0; y < P; y++)
          for (let x = 0; x < P; x++)
            s += cw[((d * 3 + c) * P + y) * P + x] * image[(Math.floor(n / side) * P + y) * S + (n % side) * P + x];
      patches[n * D + d] = s;
    }
  const pos = g('encoder.pos_embedding');
  const cls = g('class_token');
  const tokens = new Float32Array(T * D);
  tokens.set(cls);
  tokens.set(patches, D);
  for (let i = 0; i < tokens.length; i++) tokens[i] += pos[i];

  let x: Float32Array = tokens;
  const layers: VitLayer[] = [];
  for (let li = 0; li < m.num_layers; li++) {
    const k = `encoder.layers.encoder_layer_${li}.`;
    const norm = layerNorm(x, T, g(`${k}ln_1.weight`), g(`${k}ln_1.bias`), 1e-6);
    const qkv = linear(norm, T, g(`${k}self_attention.in_proj_weight`), g(`${k}self_attention.in_proj_bias`), 3 * D);
    const split = [0, 1, 2].map((part) => {
      const out = new Float32Array(H * T * hd);
      for (let h = 0; h < H; h++)
        for (let t = 0; t < T; t++)
          for (let i = 0; i < hd; i++) out[(h * T + t) * hd + i] = qkv[t * 3 * D + part * D + h * hd + i];
      return out;
    });
    const [q, key, v] = split;
    const attn = new Float32Array(H * T * T);
    const scores = new Float32Array(H * T * T);
    const mixed = new Float32Array(T * D);
    for (let h = 0; h < H; h++)
      for (let a = 0; a < T; a++) {
        const row = (h * T + a) * T;
        for (let b = 0; b < T; b++) {
          let s = 0;
          for (let i = 0; i < hd; i++) s += q[(h * T + a) * hd + i] * key[(h * T + b) * hd + i];
          scores[row + b] = s / Math.sqrt(hd);
        }
        const w = softmax(scores.subarray(row, row + T));
        attn.set(w, row);
        for (let b = 0; b < T; b++)
          for (let i = 0; i < hd; i++) mixed[a * D + h * hd + i] += w[b] * v[(h * T + b) * hd + i];
      }
    const att = linear(mixed, T, g(`${k}self_attention.out_proj.weight`), g(`${k}self_attention.out_proj.bias`), D);
    const mid = x.map((val, i) => val + att[i]);
    const n2 = layerNorm(mid, T, g(`${k}ln_2.weight`), g(`${k}ln_2.bias`), 1e-6);
    const up = linear(n2, T, g(`${k}mlp.0.weight`), g(`${k}mlp.0.bias`), m.mlp_dim).map(gelu);
    const down = linear(up, T, g(`${k}mlp.3.weight`), g(`${k}mlp.3.bias`), D);
    const out = mid.map((val, i) => val + down[i]);
    layers.push({ attn, scores, q, k: key, v, out });
    x = out;
  }
  const fin = layerNorm(x, T, g('encoder.ln.weight'), g('encoder.ln.bias'), 1e-6).slice(0, D);
  const logits = linear(fin, 1, g('heads.head.weight'), g('heads.head.bias'), m.num_classes);
  return { patches, tokens, layers, logits, probs: softmax(logits) };
}
