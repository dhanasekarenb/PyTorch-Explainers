import { useMemo } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { Choice, maxAbs, num, pct } from '../../ui';
import { Pic, Shown, Verdict, plus, usePaint } from '../resnext/parts';
import { count, readRun } from '../resnext/shared';
import { makeSmall, runOf, setDial, type Block, type Change, type Member, type ModelMeta, type PhotoMeta } from './data';
import { costOf, draw, fromList, type Rule, type Shape } from './rule';

/* ---------------------------------------------------------------- the rule */

/** Every block as a bar as wide as its maps are many, and the straight line that the rule starts from. */
export function RuleChart({ shape, w, h, now, onNow, labels }: { shape: Shape; w: number; h: number; now: number | null; onNow?: (j: number) => void; labels: boolean }) {
  const all = shape.widths.flatMap((v, s) => Array.from({ length: shape.depths[s] }, () => ({ v, s })));
  const top = Math.max(...shape.widths, ...shape.steps.map((s) => s.line));
  const head = 6;
  const foot = labels ? 20 : 0;
  const step = w / all.length;
  const Y = (v: number) => h - ((h - head) * v) / top;
  const X = (j: number) => (j + 0.5) * step;
  let first = 0;
  return (
    <svg className="rg-chart" viewBox={`0 0 ${w} ${h + foot}`} width={w} height={h + foot} role="img" aria-label={`Widths per stage: ${shape.widths.map((v, s) => `${shape.depths[s]} blocks of ${v}`).join(', ')}`}>
      {all.map(({ v, s }, j) => (
        <rect key={j} data-now={now === j || undefined} data-odd={s % 2 || undefined} x={j * step + 1} width={Math.max(1, step - 2)} y={Y(v)} height={h - Y(v)} onPointerEnter={onNow && (() => onNow(j))} onClick={onNow && (() => onNow(j))} />
      ))}
      <path d={shape.steps.map((s, j) => `${j ? 'L' : 'M'}${X(j)} ${Y(s.line)}`).join('')} />
      {shape.steps.map((s, j) => (
        <circle key={j} cx={X(j)} cy={Y(s.line)} r={labels ? 3.5 : 2.2} data-now={now === j || undefined} />
      ))}
      {labels &&
        shape.widths.map((v, s) => {
          const mid = (first + shape.depths[s] / 2) * step;
          first += shape.depths[s];
          return (
            <text key={s} x={Math.min(w - 16, Math.max(12, mid))} y={h + 15}>
              {count(v)}
            </text>
          );
        })}
    </svg>
  );
}

const NUMBERS = [
  { key: 'depth', at: 0, name: 'Blocks', min: 8, max: 30, step: 1 },
  { key: 'w0', at: 1, name: 'First width', min: 8, max: 480, step: 8 },
  { key: 'wa', at: 2, name: 'Slope of the line', min: 0, max: 180, step: 0.01 },
  { key: 'wm', at: 3, name: 'Step between stages', min: 1.5, max: 3.5, step: 0.01 },
  { key: 'group', at: 4, name: 'Maps per group', min: 8, max: 264, step: 8 },
] as const;
const RULE_CARD = 880;
const sameRule = (a: Rule, m: Member) => {
  const b = fromList(m.rule);
  return a.depth === b.depth && a.w0 === b.w0 && a.wa === b.wa && a.wm === b.wm && a.group === b.group && a.dials === b.dials;
};
const amount = (v: number) => (v >= 1e9 ? `${num(v / 1e9, 1)} billion` : v >= 1e7 ? `${num(v / 1e6, 0)} million` : v >= 1e6 ? `${num(v / 1e6, 1)} million` : count(v));

export function RuleCard({ x, y, family, rule, onRule, onClose }: { x: number; y: number; family: Member[]; rule: Rule; onRule: (r: Rule) => void; onClose: () => void }) {
  const shape = useMemo(() => draw(rule), [rule]);
  const cost = costOf(shape, rule.dials);
  const sweep = useSweep(rule.depth, 1300, `${rule.depth}`);
  const j = Math.min(sweep.at, rule.depth - 1);
  const s = shape.steps[j];
  let stage = 0;
  for (let left = j; left >= shape.depths[stage]; stage++) left -= shape.depths[stage];
  const member = family.find((m) => sameRule(rule, m));
  const fit = shape.widths[stage];
  const pick = (kind: 'X' | 'Y') => (
    <div className="xp-choice-row">
      <span className="xp-label">{kind === 'Y' ? 'RegNetY, with attention' : 'RegNetX, without'}</span>
      <div className="xp-choice" role="group" aria-label={`RegNet${kind}`}>
        {family
          .filter((m) => m.name.startsWith(`RegNet${kind}`))
          .map((m) => (
            <button key={m.name} type="button" aria-pressed={m === member} onClick={() => onRule(fromList(m.rule))}>
              {m.name.split('-')[1]}
            </button>
          ))}
      </div>
    </div>
  );
  return (
    <Card x={x} y={y} w={RULE_CARD} title="The rule that draws every RegNet" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle}>
      <div className="rx-tabs rg-members">
        {pick('Y')}
        {pick('X')}
      </div>
      <div className="rg-rule">
        <div>
          <RuleChart shape={shape} w={560} h={216} now={j} onNow={sweep.set} labels />
          <p className="rg-key">
            <i data-line="" /> the straight line <i data-bar="" /> the real width of each block
          </p>
          <p className="rx-eq rg-steps">
            <span>block {j + 1}: the straight line says</span> {rule.w0} + {num(rule.wa)} × {j} = {num(s.line, 1)}
            <br />
            <span>how many steps of ×{num(rule.wm)} is that from {rule.w0}?</span> {num(s.times)}, <span>rounded</span> {s.power}
            <br />
            {rule.w0} × {num(rule.wm)}
            <sup>{s.power}</sup> = {num(s.exact, 1)}, <span>to a multiple of 8:</span> {fit === s.width ? <b>{fit}</b> : s.width}
            {fit !== s.width && (
              <>
                , <span>to fit groups of {shape.groups[stage]}:</span> <b>{fit}</b>
              </>
            )}
          </p>
        </div>
        <div className="rg-numbers">
          {NUMBERS.map((n) => (
            <label key={n.key}>
              <span>
                {n.name} <b>{n.step < 1 ? num(rule[n.key]) : rule[n.key]}</b>
              </span>
              <span className="rg-range">
                <input type="range" min={n.min} max={n.max} step={n.step} value={rule[n.key]} onChange={(ev) => onRule({ ...rule, [n.key]: Number(ev.target.value) })} />
                {family.map((m) => (
                  <i key={m.name} data-now={m === member || undefined} style={{ left: `calc(8px + (100% - 16px) * ${(m.rule[n.at] - n.min) / (n.max - n.min)})` }} />
                ))}
              </span>
            </label>
          ))}
          <Choice label="Attention" value={rule.dials ? 'on' : 'off'} onChange={(v) => onRule({ ...rule, dials: v === 'on' })} options={[{ value: 'on', label: 'On' }, { value: 'off', label: 'Off' }]} />
        </div>
      </div>
      <p className="rx-verdict" role="status">
        {member ? (
          <>
            This is <b>{member.name}</b>, a real model: {amount(member.params)} weights, {amount(member.ops * 1e9)} multiplications per photo, right first time for {member.top1.toFixed(1)}% of the ImageNet validation photos.
            {member.swag && ' It was first trained on another, much larger collection of photos, so its score does not compare with the others.'}
          </>
        ) : (
          <>
            <b>An invented shape.</b> It is not in the library and has no trained weights, so nobody can say here how good it is. It would have {amount(cost.weights)} weights and need {amount(cost.ops)} multiplications per photo.
          </>
        )}{' '}
        {shape.depths.length !== 4 && `It has ${shape.depths.length} ${shape.depths.length === 1 ? 'stage' : 'stages'}, and all real members have 4.`}
      </p>
      <p className="nx-card-foot">Small marks under a slider show where the 15 real members are. A new stage starts wherever the width jumps, and every stage makes the maps half as wide.</p>
    </Card>
  );
}

/* ---------------------------------------------------------------- the dials */

/** A dial from 0 to 1: how far the ring is filled is how much of the map is let through. */
export function Dial({ value, size }: { value: number; size: number }) {
  const len = 2 * Math.PI * 16;
  return (
    <svg className="rg-dial" viewBox="0 0 38 38" width={size} height={size} aria-hidden="true">
      <circle cx={19} cy={19} r={16} />
      <circle cx={19} cy={19} r={16} data-on="" strokeDasharray={`${value * len} ${len}`} transform="rotate(-90 19 19)" />
      <text x={19} y={23}>{value.toFixed(2).replace(/^0/, '')}</text>
    </svg>
  );
}
const SHOW = 5;
export const DIAL_CARD = 770;
export function DialCard({ x, y, b, index, row, onClose }: { x: number; y: number; b: Block; index: number; row: number; onClose: () => void }) {
  const paint = usePaint();
  const s = useMemo(() => setDial(b, row), [b, row]);
  const top = useMemo(() => [...s.parts].sort((p, q) => Math.abs(q.adds) - Math.abs(p.adds)).slice(0, SHOW), [s]);
  const sweep = useSweep(SHOW, 1400, s);
  const one = top[Math.min(sweep.at, SHOW - 1)];
  const made = makeSmall(b, one.j);
  const rest = s.sum - s.bias - top.reduce((t, p) => t + p.adds, 0);
  const sorted = useMemo(() => Float32Array.from(b.dials).sort(), [b]);
  const wTop = maxAbs(top.map((p) => p.weight));
  const vTop = maxAbs(top.map((p) => p.value));
  const limit = maxAbs(b.grouped[row]);
  const bar = 730 / sorted.length;
  const mine = sorted.findIndex((v) => v >= b.own[row]);
  return (
    <Card x={x} y={y} w={DIAL_CARD} title={`Block ${index + 1}: the dial of map ${b.outs[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Every one of the ${b.mid} maps gets a dial, and each dial depends on the averages of all ${b.mid} maps. The network looks at the whole photo and turns down the maps it does not need. This is channel attention, also called squeeze and excitation.`}>
      <div className="rg-dials">
        <Shown name="Map" note={`average ${num(b.average[row], 3)}`}>
          <Pic data={b.grouped[row]} side={b.side} size={104} limit={limit} label="The map before its dial" />
        </Shown>
        <div>
          <table className="rx-sums">
            <thead>
              <tr>
                <th scope="col">Of {b.small} small numbers</th>
                <th scope="col">Value</th>
                <th scope="col">Weight</th>
                <th scope="col">Adds</th>
              </tr>
            </thead>
            <tbody>
              {top.map((p, i) => (
                <tr key={p.j} data-now={sweep.at === i || undefined} onPointerEnter={() => sweep.set(i)}>
                  <td>number {p.j + 1}</td>
                  <td>
                    <i style={paint(p.value / vTop, 'signed')}>{num(p.value)}</i>
                  </td>
                  <td>
                    <i style={paint(p.weight / wTop, 'weight')}>×{num(p.weight, 3)}</i>
                  </td>
                  <td>{num(p.adds, 3)}</td>
                </tr>
              ))}
              <tr data-sum="">
                <td colSpan={3}>The other {b.small - SHOW}, and the bias {num(s.bias, 3)}</td>
                <td>{num(rest + s.bias, 3)}</td>
              </tr>
              <tr data-sum="">
                <td colSpan={3}>Sum</td>
                <td>{num(s.sum, 3)}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div className="rx-shown">
          <Dial value={s.dial} size={78} />
          <code>
            sigmoid({num(s.sum, 3)})
            <br />= {num(s.dial, 3)}
          </code>
        </div>
        <Shown name="Turned map" note={`every value × ${num(s.dial, 3)}`}>
          <Pic data={b.turned[row]} side={b.side} size={104} limit={limit} label="The map after its dial" />
        </Shown>
      </div>
      <p className="rx-eq">
        <span>
          number {one.j + 1} is made from the averages of all {b.mid} maps: the 10 drawn ones, the other {b.mid - 10}, and a bias
        </span>
        <br />
        {num(made.drawn, 3)} {plus(made.others, 3)} {plus(made.bias, 3)} = {num(made.sum, 3)}, max(0, {num(made.sum, 3)}) = <b>{num(Math.max(0, made.sum), 3)}</b>
      </p>
      <svg className="rg-sorted" viewBox="0 0 730 52" width={730} height={52} role="img" aria-label={`All ${b.mid} dials of this block, from ${num(sorted[0])} to ${num(sorted.at(-1)!)}`}>
        {Array.from(sorted, (v, i) => (
          <rect key={i} x={i * bar} y={50 - v * 48} width={Math.max(0.6, bar - (bar > 3 ? 1 : 0))} height={v * 48} data-now={i === mine || undefined} />
        ))}
      </svg>
      <p className="rg-key">
        All {b.mid} dials of this block for this photo, sorted from {num(sorted[0])} to {num(sorted.at(-1)!)}. Yellow is this one.
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- the experiment */

export const SWAP_CARD = 640;
export const changeText = (c: Change) => (c.swap ? `blocks ${c.swap[0] + 1} and ${c.swap[1] + 1} swapped` : `block ${c.skip! + 1} left out`);
export function SwapCard({ x, y, model, photo, stage, change, onStage, onChange, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; stage: number; change: number | null; onStage: (s: number) => void; onChange: (c: number | null) => void; onClose: () => void }) {
  const paint = usePaint();
  const { runs, stay, blocks, names, photos } = model.meta;
  const { classes } = photo.meta;
  const mine = blocks.flatMap((b, i) => (b.stage === stage ? [i] : [])).slice(1);
  const find = (a: number, b: number) => runs.findIndex((r) => (a === b ? r.skip === a : r.swap?.[0] === a && r.swap[1] === b));
  const swaps = runs.flatMap((r, i) => (r.swap ? [{ far: r.swap[1] - r.swap[0], kept: stay[i] }] : []));
  const near = swaps.filter((s) => s.far === 1);
  const far = swaps.filter((s) => s.far > 1);
  const total = (l: typeof swaps) => l.reduce((t, s) => t + s.kept, 0);
  return (
    <Card x={x} y={y} w={SWAP_CARD} title="Same shape, same job?" onClose={onClose}>
      <div className="rx-tabs">
        <Choice label="Blocks of" value={String(stage)} onChange={(v) => onStage(Number(v))} options={[1, 2, 3].map((s) => ({ value: String(s), label: `Stage ${s + 1}` }))} />
      </div>
      <div className="rg-matrix" role="group" aria-label={`Share of ${names[classes[0]]} after each change`} style={{ gridTemplateColumns: `52px repeat(${mine.length}, 104px)` }}>
        <span />
        {mine.map((k) => (
          <b key={k}>block {k + 1}</b>
        ))}
        {mine.map((a) => [
          <b key={`h${a}`}>{a + 1}</b>,
          ...mine.map((k) => {
            if (k < a) return <span key={k} />;
            const i = find(a, k);
            const r = readRun(photo, 'runs', i);
            const lost = r.best[0] !== classes[0];
            return (
              <button key={k} type="button" aria-pressed={change === i} style={paint(r.probs[0] * 0.55, 'share')} aria-label={`${changeText(runs[i])}: ${names[r.best[0]]}`} onClick={() => onChange(change === i ? null : i)}>
                <small>{a === k ? 'leave out' : 'swap'}</small>
                {pct(r.probs[0])}
                {lost && ' ×'}
              </button>
            );
          }),
        ])}
      </div>
      <Verdict names={names} photo={photo} run={runOf(photo, change)} what={change === null ? 'Click a square to change the network.' : `With ${changeText(runs[change])}:`} />
      <p className="nx-card-foot">
        Blocks {mine[0] + 1} to {mine.at(-1)! + 1} take in and give out {count(blocks[mine[0]].out)} maps of the same size, so they fit in each other's place. The first block of a stage changes the size and cannot move. Each square is a real run of PyTorch and shows the share left for {names[classes[0]]}. A × means another answer won. The maps on the board stay those of the full network.
      </p>
      <p className="nx-card-foot">
        Over all stages and photos, swapping neighbours kept the answer in {total(near)} of {near.length * photos.length} runs, and swapping blocks that are further apart in {total(far)} of {far.length * photos.length}.
      </p>
    </Card>
  );
}
