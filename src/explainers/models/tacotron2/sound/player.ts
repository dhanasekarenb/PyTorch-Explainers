import { useEffect, useState, useSyncExternalStore } from 'react';
import { parseWav, peakOf, type Sound } from './wav';

/**
 * One player for the whole page. Nothing plays by itself, starting a sound stops the last one, and no sample ever leaves louder
 * than LIMIT, whatever the clip or the volume slider says.
 */
export const LIMIT = 0.5;
const FADE = 0.006;

export interface Clip {
  /** Tells clips apart. */
  id: string;
  sound: Sound;
  /** Clips of the same moment in time (a mix and its parts) share a timeline, so the marker moves over all their pictures. Default: `id`. */
  timeline?: string;
  /** Loudness factor. Clips that are compared must share one: see `sharedGain`. Default: as loud as LIMIT allows. */
  gain?: number;
}
export interface Playing {
  id: string;
  timeline: string;
  /** The stretch being played, in seconds. */
  from: number;
  to: number;
}

let ctx: AudioContext | null = null;
let node: { source: AudioBufferSourceNode; fade: GainNode } | null = null;
let master: GainNode | null = null;
let startedAt = 0;
let now: Playing | null = null;
let volume = 0.7;
const listeners = new Set<() => void>();
const tell = () => listeners.forEach((f) => f());
const buffers = new WeakMap<Sound, AudioBuffer>();
const tops = new WeakMap<Sound, number>();
const topOf = (s: Sound) => {
  let t = tops.get(s);
  if (t === undefined) tops.set(s, (t = peakOf(s)));
  return t;
};

/** One loudness for clips that are compared, so louder still sounds louder. */
export const sharedGain = (sounds: Sound[]) => LIMIT / Math.max(1e-6, ...sounds.map(topOf));

function quiet() {
  if (!node || !ctx) return;
  const { source, fade } = node;
  node = null;
  source.onended = null;
  // A short fade: cutting a wave in the middle makes a click.
  const t = ctx.currentTime;
  fade.gain.cancelScheduledValues(t);
  fade.gain.setTargetAtTime(0, t, FADE / 3);
  source.stop(t + FADE * 2);
}

export function stop() {
  quiet();
  if (!now) return;
  now = null;
  tell();
}

/** Plays a clip, or only the stretch between two times in seconds. Call it from a click. */
export function play(clip: Clip, from = 0, to = clip.sound.seconds) {
  quiet();
  const { sound } = clip;
  from = Math.max(0, Math.min(from, sound.seconds));
  to = Math.min(sound.seconds, to);
  if (to - from < 0.001) return stop();
  ctx ??= new AudioContext();
  void ctx.resume();
  if (!master) {
    master = ctx.createGain();
    master.gain.value = volume;
    master.connect(ctx.destination);
  }
  let buffer = buffers.get(sound);
  if (!buffer) {
    buffer = ctx.createBuffer(sound.channels.length, sound.length, sound.rate);
    sound.channels.forEach((c, i) => buffer!.copyToChannel(c as Float32Array<ArrayBuffer>, i));
    buffers.set(sound, buffer);
  }
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  const fade = ctx.createGain();
  const level = Math.min(clip.gain ?? Infinity, LIMIT / Math.max(1e-6, topOf(sound)));
  const t = ctx.currentTime + 0.02;
  const ramp = Math.min(FADE, (to - from) / 4);
  fade.gain.setValueAtTime(0, t);
  fade.gain.linearRampToValueAtTime(level, t + ramp);
  fade.gain.setValueAtTime(level, t + (to - from) - ramp);
  fade.gain.linearRampToValueAtTime(0, t + (to - from));
  source.connect(fade).connect(master);
  source.onended = () => {
    node = null;
    now = null;
    tell();
  };
  source.start(t, from, to - from);
  startedAt = t;
  node = { source, fade };
  now = { id: clip.id, timeline: clip.timeline ?? clip.id, from, to };
  tell();
}

/** The moment that is heard now, in seconds, or null. */
export function position(): number | null {
  if (!now || !ctx) return null;
  const heard = ctx.currentTime - startedAt - (ctx.outputLatency || 0);
  return Math.min(now.to, now.from + Math.max(0, heard));
}

const listen = (f: () => void) => {
  listeners.add(f);
  return () => void listeners.delete(f);
};
export const usePlaying = () => useSyncExternalStore(listen, () => now, () => now);
export const useVolume = () => useSyncExternalStore(listen, () => volume, () => volume);
/** 0 to 1. */
export function setVolume(v: number) {
  volume = Math.max(0, Math.min(1, v));
  if (master && ctx) master.gain.setTargetAtTime(volume, ctx.currentTime, 0.01);
  tell();
}

/** Stops the sound when `key` changes and when the page is left: give it the open card, the example, anything that changes the subject. */
export function useStopOn(key: unknown) {
  useEffect(() => stop, [key]);
}
if (typeof window !== 'undefined') {
  window.addEventListener('hashchange', stop);
  document.addEventListener('visibilitychange', () => document.hidden && stop());
}

/* ---------------------------------------------------------------- loading */

const files = new Map<string, Promise<Sound>>();
/** Loads `/explainers-data/<path>` once. A failed load is forgotten, so trying again works. */
export function loadSound(path: string): Promise<Sound> {
  let p = files.get(path);
  if (!p) {
    p = fetch(`/explainers-data/${path}`).then(async (r) => {
      if (!r.ok) throw new Error(`${path}: ${r.status}`);
      return parseWav(await r.arrayBuffer());
    });
    files.set(path, p);
    p.catch(() => files.delete(path));
  }
  return p;
}
/** Several sound files, in the order given. `sounds` is null while they load. */
export function useSounds(paths: string[]): { sounds: Sound[] | null; failed: boolean; retry: () => void } {
  const key = paths.join('|');
  const [state, set] = useState<{ key: string; sounds?: Sound[]; failed?: boolean }>({ key });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let on = true;
    set({ key });
    Promise.all((key ? key.split('|') : []).map(loadSound)).then(
      (sounds) => on && set({ key, sounds }),
      () => on && set({ key, failed: true }),
    );
    return () => {
      on = false;
    };
  }, [key, attempt]);
  const fresh = state.key === key;
  return { sounds: (fresh && state.sounds) || null, failed: fresh && !!state.failed, retry: () => setAttempt((n) => n + 1) };
}
