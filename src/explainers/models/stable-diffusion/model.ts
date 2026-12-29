/** The structure of Stable Diffusion v1. Shapes, counts and the noise plan only: there are no weights on this page. */
export interface PartInfo {
  name: string;
  /** The shape of the weights. */
  weight: number[];
  bias: boolean;
  count: number;
  in: number[] | null;
  out: number[] | null;
}
export type Kind = 'conv' | 'res' | 'attn' | 'down' | 'up' | 'out' | 'mid' | 'block';
export interface Tile {
  id: string;
  kind: Kind;
  in: number[];
  out: number[];
  count: number;
  parts: PartInfo[];
  /** The part whose copy arrives over a bridge. */
  skip?: string;
  skipShape?: number[];
}
export interface Prompt {
  text: string;
  ids: number[];
  pieces: string[];
}
export interface Meta {
  unet: { conv_in: Tile; down: Tile[][]; mid: Tile[]; up: Tile[][]; out: Tile; time: { count: number; parts: PartInfo[] }; count: number; bridges: string[]; heads: number };
  vae: { tiles: Tile[]; count: number; decoder: number };
  text: { layer: PartInfo[]; layers: number; layerCount: number; tables: PartInfo[]; last: PartInfo[]; count: number; heads: number };
  prompts: Prompt[];
  scheduler: { beta_start: number; beta_end: number; num_train_timesteps: number; kept: number[]; steps: number[] };
}
export const product = (a: number[]) => a.reduce((x, y) => x * y, 1);
export const partCount = (p: PartInfo) => product(p.weight) + (p.bias ? p.weight[0] : 0);
export const sumOf = (p: PartInfo[]) => p.reduce((t, q) => t + q.count, 0);
export const times = (a: number[]) => a.map((v) => v.toLocaleString('en')).join(' × ');

/** How much of the clean picture is left after `t` steps of noise: the product of (1 − β) over all steps so far. */
export function plan(s: Meta['scheduler']) {
  const [a, b] = [Math.sqrt(s.beta_start), Math.sqrt(s.beta_end)];
  let left = 1;
  return Array.from({ length: s.num_train_timesteps }, (_, t) => (left *= 1 - (a + (t / (s.num_train_timesteps - 1)) * (b - a)) ** 2));
}
export const unetTiles = (m: Meta) => [m.unet.conv_in, ...m.unet.down.flat(), ...m.unet.mid, ...m.unet.up.flat(), m.unet.out];

/** Names a reader can follow, for the layers inside a part. */
export function nameOf(p: string) {
  const inner = p.replace('transformer_blocks.0.', '');
  const names: Record<string, string> = {
    norm1: 'norm', norm2: 'norm', norm3: 'norm', norm: 'norm', conv1: '3 × 3 filters', conv2: '3 × 3 filters', conv: '3 × 3 filters',
    time_emb_proj: 'step number comes in', conv_shortcut: 'shortcut, 1 × 1 filters', proj_in: 'mix channels, 1 × 1', proj_out: 'mix channels, 1 × 1',
    'attn1.to_q': 'places ask: question', 'attn1.to_k': 'places answer: key', 'attn1.to_v': 'places answer: value', 'attn1.to_out.0': 'join the heads',
    'attn2.to_q': 'places ask: question', 'attn2.to_k': 'text answers: key', 'attn2.to_v': 'text answers: value', 'attn2.to_out.0': 'join the heads',
    'ff.net.0.proj': 'widen, with a gate', 'ff.net.2': 'back to normal width',
  };
  return names[inner] ?? inner;
}
/** The decoder's blocks have many layers; they are shown in groups. */
export function groups(t: Tile) {
  const out = new Map<string, number>();
  for (const p of t.parts) {
    const [a, b] = p.name.split('.');
    const name = a === 'resnets' ? `residual block ${Number(b) + 1}` : a === 'attentions' ? 'attention between places' : a === 'upsamplers' ? 'enlarge × 2, then 3 × 3 filters' : nameOf(p.name);
    out.set(name, (out.get(name) ?? 0) + p.count);
  }
  return [...out];
}
