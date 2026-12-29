/** Exported PyTorch data: one .bin of arrays back to back and one .json index (written by tools/explainers/common.py). */
export interface Arr {
  data: Float32Array;
  shape: number[];
}
interface Entry {
  offset: number;
  shape: number[];
  type: 'f32' | 'u8' | 'u16';
  lo?: number;
  hi?: number;
}
export interface Pack<M> {
  meta: M;
  has: (name: string) => boolean;
  /** Values as floats. Stored bytes with a range are turned back into values; bytes without one stay 0 to 255. */
  get: (name: string) => Arr;
}

export function readPack<M>(json: { arrays: Record<string, Entry>; meta: M }, bin: ArrayBuffer): Pack<M> {
  const cache = new Map<string, Arr>();
  return {
    meta: json.meta,
    has: (name) => name in json.arrays,
    get(name) {
      const hit = cache.get(name);
      if (hit) return hit;
      const e = json.arrays[name];
      if (!e) throw new Error(`No array called ${name}`);
      const n = e.shape.reduce((a, b) => a * b, 1);
      let data: Float32Array;
      if (e.type === 'f32') data = new Float32Array(bin, e.offset, n);
      else {
        const wide = e.type === 'u16';
        const stored = wide ? new Uint16Array(bin, e.offset, n) : new Uint8Array(bin, e.offset, n);
        const lo = e.lo ?? 0;
        const step = e.hi === undefined ? 1 : (e.hi - lo) / (wide ? 65535 : 255);
        data = Float32Array.from(stored, (b) => lo + b * step);
      }
      const arr = { data, shape: e.shape };
      cache.set(name, arr);
      return arr;
    },
  };
}

const packs = new Map<string, Promise<Pack<unknown>>>();
const loaded = new Map<string, Pack<unknown>>();

/** Packs that a page asked for before they were there. The prerender step loads these and draws the page again. */
export const missing = new Set<string>();

/** A pack that is already loaded, without waiting. */
export function peekPack<M>(path: string): Pack<M> | undefined {
  const pack = loaded.get(path) as Pack<M> | undefined;
  if (!pack) missing.add(path);
  return pack;
}

/** Loads `/explainers-data/<path>.json` and `.bin` once. A failed load is forgotten, so trying again works. */
export function loadPack<M>(path: string): Promise<Pack<M>> {
  let p = packs.get(path) as Promise<Pack<M>> | undefined;
  if (!p) {
    const file = async (ext: string) => {
      const r = await fetch(`/explainers-data/${path}.${ext}`);
      if (!r.ok) throw new Error(`${path}.${ext}: ${r.status}`);
      return r;
    };
    p = Promise.all([file('json').then((r) => r.json()), file('bin').then((r) => r.arrayBuffer())]).then(([j, b]) =>
      readPack<M>(j, b),
    );
    packs.set(path, p as Promise<Pack<unknown>>);
    p.then(
      (pack) => loaded.set(path, pack),
      () => packs.delete(path),
    );
  }
  return p;
}
