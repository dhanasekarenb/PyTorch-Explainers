import { useMemo, type KeyboardEvent } from 'react';
import { At, Card, Pixels, useSweep } from '../../net';
import { num } from '../../ui';
import type { Pack } from '../../engine/pack';
import { PlayButton, Wave, sharedGain, type Clip } from '../tacotron2/sound';
import { seconds } from '../wav2vec2/Cards';
import { silenced } from '../wav2vec2/data';
import { Pager, Terms } from '../wav2vec2/kit';
import { SIZE, distances, keptIn, keptOverall, likeness, runsOf, type Meta } from './data';
import './hb.css';

/** Group numbers along one recording. The colour says how alike each moment is to the picked one. */
export function Lane({ x, y, w, h = 26, alike, groups, base, picked, other, name, dim, onPick, onEnter }: { x: number; y: number; w: number; h?: number; alike: ArrayLike<number>; groups: number[]; base: number; picked: number; other?: number; name: string; dim?: boolean; onPick: (t: number) => void; onEnter?: () => void }) {
  return (
    <At x={x} y={y} w={w} h={h} dim={dim}>
      <LaneRow {...{ w, h, alike, groups, base, picked, other, name, onPick, onEnter }} nav />
    </At>
  );
}
export function LaneRow({ w, h = 26, alike, groups, base, picked, other, name, nav, onPick, onEnter }: { w: number; h?: number; alike: ArrayLike<number>; groups: number[]; base: number; picked: number; other?: number; name: string; nav?: boolean; onPick: (t: number) => void; onEnter?: () => void }) {
  const T = alike.length;
  const cw = w / T;
  const runs = useMemo(() => runsOf(groups, base, base + T), [groups, base, T]);
  const mine = picked >= base && picked < base + T ? picked - base : null;
  const at = mine ?? 0;
  const key = (ev: KeyboardEvent) => {
    if (onEnter && (ev.key === 'Enter' || ev.key === ' ')) {
      ev.preventDefault();
      if (mine === null) onPick(base);
      return onEnter();
    }
    const d = { ArrowRight: 1, ArrowLeft: -1 }[ev.key];
    if (!d || at + d < 0 || at + d >= T) return;
    ev.preventDefault();
    ev.stopPropagation();
    onPick(base + at + d);
  };
  return (
    <div
      className="hb-lane"
      role="application"
      data-nav={nav ? '' : undefined}
      tabIndex={nav ? -1 : 0}
      style={{ width: w, height: h }}
      aria-label={`${name}. ${mine === null ? '' : `${seconds(mine * 0.02)} is in group ${groups[picked] + 1}. `}Left and right arrow keys move${onEnter ? ', Enter opens the sum' : ''}.`}
      onKeyDown={key}
      onClick={(ev) => {
        const b = ev.currentTarget.getBoundingClientRect();
        onPick(base + Math.min(T - 1, Math.max(0, Math.floor(((ev.clientX - b.left) / b.width) * T))));
        onEnter?.();
      }}
    >
      <Pixels data={alike} rows={1} cols={T} scale="signed" limit={0.9} />
      {runs.map((r) => (
        <span key={r.from} data-same={r.g === groups[picked] || undefined} style={{ left: r.from * cw, width: (r.to - r.from) * cw }}>
          {(r.to - r.from) * cw > 21 && <b>{r.g + 1}</b>}
        </span>
      ))}
      {mine !== null && <i style={{ left: mine * cw, width: cw }} />}
      {other !== undefined && other >= base && other < base + T && <i data-other="" style={{ left: (other - base) * cw, width: cw }} />}
    </div>
  );
}

const where = (m: Meta, t: number) => {
  const T = m.group.length / 2;
  return { n: t < T ? 0 : 1, s: ((t % T) * m.hop) / m.rate };
};
/** Two short pieces of sound to compare by ear. */
function Listen({ m, clips, t, name }: { m: Meta; clips: Clip[]; t: number; name: string }) {
  const w = where(m, t);
  const from = Math.max(0, w.s - 0.09);
  return (
    <span className="w2-pager">
      <PlayButton plain small clip={clips[w.n]} from={from} to={Math.min(m.seconds, from + 0.2)} name={name} />
      <span>
        {name}: {seconds(w.s)}, {['first', 'second'][w.n]} recording
      </span>
    </span>
  );
}

/** How alike two moments are: multiply their numbers and add up. */
export function AlikeCard({ x, y, model, clips, a, b, onClose }: { x: number; y: number; model: Pack<Meta>; clips: Clip[]; a: number; b: number; onClose: () => void }) {
  const m = model.meta;
  const s = likeness(model, a, b);
  const top = s.parts.slice(0, 5);
  return (
    <Card x={x} y={y} w={540} title="How alike are two moments?" onClose={onClose} foot="First we take away the average of all moments and bring every moment to length 1. Then 1 means the same, 0 means nothing in common, and below 0 means opposite.">
      <p className="w2-pick" style={{ flexDirection: 'column', alignItems: 'flex-start' }}>
        <Listen m={m} clips={clips} t={a} name="Moment A" />
        <Listen m={m} clips={clips} t={b} name="Moment B" />
      </p>
      <Terms
        label="The likeness"
        terms={[
          ...top.map((p) => ({ name: `Number ${p.i}`, how: `${num(p.a, 3)} × ${num(p.b, 3)}`, value: p.value })),
          { name: `Other ${SIZE - 5} products`, value: s.sum - top.reduce((n, p) => n + p.value, 0) },
          { name: '= likeness', value: s.sum, strong: true },
        ]}
      />
      <p className="w2-cap" style={{ marginTop: 8 }}>
        A is in group {m.group[a] + 1}, B is in group {m.group[b] + 1}. {m.group[a] === m.group[b] ? 'The same group.' : 'Two different groups.'}
      </p>
    </Card>
  );
}

/** Which centre is nearest to one moment. */
export function GroupCard({ x, y, model, clips, t, onT, onClose }: { x: number; y: number; model: Pack<Meta>; clips: Clip[]; t: number; onT: (t: number) => void; onClose: () => void }) {
  const m = model.meta;
  const d = distances(model, t);
  const order = d.map((v, g) => ({ v, g })).sort((p, q) => p.v - q.v);
  return (
    <Card x={x} y={y} w={500} title="Which group is this moment in?" onClose={onClose} foot={`Each group has a centre: the average of its moments. For each of the ${SIZE} numbers, take the difference to the centre and square it. Add them all up and take the root. The nearest centre wins.`}>
      <p className="w2-pick">
        <Pager plain name="Moment" text={`${seconds(where(m, t).s)}, ${['first', 'second'][where(m, t).n]} recording`} value={t} count={m.group.length} onChange={onT} />
        <Listen m={m} clips={clips} t={t} name="Hear it" />
      </p>
      <Terms label="Distance to the six nearest centres" terms={order.slice(0, 6).map(({ v, g }, i) => ({ name: `Group ${g + 1}`, how: i === 0 ? 'nearest' : '', value: v }))} />
      <p className="w2-calc">
        so this moment gets the number <mark>{order[0].g + 1}</mark>
      </p>
    </Card>
  );
}

/** k-means, round by round, on a flat map. */
export function MapCard({ x, y, model, group, onGroup, onClose }: { x: number; y: number; model: Pack<Meta>; group: number; onGroup: (g: number) => void; onClose: () => void }) {
  const m = model.meta;
  const rounds = model.get('km.group').shape[0];
  const sweep = useSweep(rounds, 900, 'rounds');
  const N = m.group.length;
  const pts = model.get('map').data;
  const [lx, hx, ly, hy] = useMemo(() => {
    let r = [Infinity, -Infinity, Infinity, -Infinity];
    for (let i = 0; i < N; i++) r = [Math.min(r[0], pts[i * 2]), Math.max(r[1], pts[i * 2]), Math.min(r[2], pts[i * 2 + 1]), Math.max(r[3], pts[i * 2 + 1])];
    return r;
  }, [pts, N]);
  const [W, H] = [500, 250];
  const px = (v: number) => 14 + ((v - lx) / (hx - lx)) * (W - 28);
  const py = (v: number) => 14 + ((v - ly) / (hy - ly)) * (H - 28);
  const now = model.get('km.group').data.subarray(sweep.at * N, (sweep.at + 1) * N);
  const before = sweep.at ? model.get('km.group').data.subarray((sweep.at - 1) * N, sweep.at * N) : null;
  const moved = before ? now.reduce((s, g, i) => s + Number(g !== before[i]), 0) : null;
  const c = model.get('km.map').data.subarray(sweep.at * m.groups * 2, (sweep.at + 1) * m.groups * 2);
  let size = 0;
  for (const g of now) size += Number(g === group);
  return (
    <Card x={x} y={y} w={540} title="How the groups are made" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`This way of grouping is called k-means. The map is flat and keeps only ${Math.round(m.flat * 100)}% of the differences, so groups that look mixed here can be far apart in all ${SIZE} directions.`}>
      <svg className="hb-map" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${N} moments as dots and ${m.groups} group centres. Group ${group + 1} has ${size} moments.`}>
        {Array.from({ length: N }, (_, i) => (
          <circle key={i} cx={px(pts[i * 2])} cy={py(pts[i * 2 + 1])} r={3} data-on={now[i] === group || undefined} />
        ))}
        {Array.from({ length: m.groups }, (_, g) => (
          <g key={g} data-on={g === group || undefined} onClick={() => onGroup(g)}>
            <circle cx={px(c[g * 2])} cy={py(c[g * 2 + 1])} r={9} />
            <text x={px(c[g * 2])} y={py(c[g * 2 + 1]) + 4}>
              {g + 1}
            </text>
          </g>
        ))}
      </svg>
      <input className="w2-range" type="range" aria-label="Round" min={0} max={rounds - 1} value={sweep.at} onChange={(ev) => sweep.set(Number(ev.target.value))} />
      <p className="w2-pick">
        <b>
          Round {sweep.at + 1} of {rounds}
        </b>
        <Pager plain name="Group" text={`Group ${group + 1}: ${size} moments`} value={group} count={m.groups} onChange={onGroup} />
      </p>
      <p className="w2-why">
        {moved === null ? `${m.groups} moments that differ a lot are the first centres. Every dot joins its nearest centre.` : moved ? `Each centre moved to the middle of its dots. ${moved} dots changed to a nearer centre.` : 'No dot changed any more. The groups are done.'}
      </p>
    </Card>
  );
}

/** The experiment: silence 0.2 seconds and see which group each moment now falls in. */
export function HideCard({ x, y, model, clip, at, onAt, onClose }: { x: number; y: number; model: Pack<Meta>; clip: Clip; at: number; onAt: (i: number) => void; onClose: () => void }) {
  const m = model.meta;
  const from = at * m.hide.every;
  const sound = clip.sound.channels[0];
  const quiet = useMemo(() => silenced(sound, from, m.hide.width, m.rate), [sound, from, m.hide.width, m.rate]);
  const other: Clip = { id: `${clip.id}-quiet-${at}`, timeline: clip.id, sound: { ...clip.sound, channels: [quiet] }, gain: sharedGain([clip.sound]) };
  const k = keptIn(m, clip.id, at);
  const all = useMemo(() => keptOverall(m), [m]);
  // A window of 0.52 seconds around the gap, so that each moment can be read.
  const T = m.group.length / 2;
  const first = Math.min(T - 26, Math.max(0, k.from - 8));
  const cells = (v: (i: number) => number, compare: boolean) =>
    Array.from({ length: 26 }, (_, i) => {
      const t = first + i;
      const hidden = t >= k.from && t < k.to;
      const same = v(t) === m.group[k.base + t];
      return (
        <span key={i} style={{ padding: '4px 0', background: hidden ? (compare ? (same ? 'color-mix(in srgb, var(--pos) 30%, var(--panel))' : 'color-mix(in srgb, var(--neg) 30%, var(--panel))') : 'var(--sunk)') : undefined, color: hidden || !compare || same ? 'var(--ink)' : 'var(--neg)', fontWeight: hidden ? 700 : 500 }}>
          {v(t) + 1}
        </span>
      );
    });
  const grid = { gridTemplateColumns: 'repeat(26, minmax(0, 1fr))', gap: 0, fontSize: 12 };
  return (
    <Card x={x} y={y} w={572} title="Hide a part" onClose={onClose} foot={`Over all ${m.clips.length * m.hide.runs[clip.id].length} gaps we tried, ${num(all.kept, 1)} of 10 hidden moments kept their group. A blind guess by group size would get ${num(all.blind, 1)}. In real training the model was told which parts were hidden. Here it only hears silence, so this is harder.`}>
      <Wave data={quiet} rate={m.rate} w={540} h={56} label={`The recording with silence from ${seconds(from)} to ${seconds(from + m.hide.width)}`} clip={other} marks={[{ from, to: from + m.hide.width }]} />
      <input className="w2-range" type="range" aria-label="Where the silence starts" aria-valuetext={seconds(from)} min={0} max={m.hide.runs[clip.id].length - 1} value={at} onChange={(ev) => onAt(Number(ev.target.value))} />
      <p className="w2-pick">
        <PlayButton plain clip={other} name="the recording with the silence">
          Play
        </PlayButton>
        Silent from {seconds(from)} to {seconds(from + m.hide.width)}
      </p>
      <p className="w2-cap">Groups with the full sound, from {seconds(first * 0.02)}</p>
      <div className="w2-cells" style={grid}>
        {cells((t) => m.group[k.base + t], false)}
      </div>
      <p className="w2-cap" style={{ marginTop: 6 }}>
        Groups when the part is silent
      </p>
      <div className="w2-cells" style={grid}>
        {cells((t) => k.run.group[t], true)}
      </div>
      <p className="w2-calc" role="status">
        <mark>
          {k.kept} of {k.to - k.from}
        </mark>{' '}
        hidden moments kept their group (blue)
      </p>
    </Card>
  );
}
