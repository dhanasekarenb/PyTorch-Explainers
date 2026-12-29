import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Choice, num, pct } from '../../ui';
import { EVERY, groupsOff, runOf, type Block, type BlockMeta, type Cut, type ModelMeta, type Order, type PhotoMeta } from './data';
import { count, readRun } from './shared';
import { CostBars, Verdict } from './parts';

/** How little a grouped filter reads: one box per group, this filter's own group filled. */
export function Reads({ b, group }: { b: Block; group: number }) {
  const own = 9 * b.each;
  const all = 9 * b.mid;
  return (
    <div className="rx-reads">
      <p>
        This filter reads only group {group + 1}, {b.each} of {count(b.mid)} maps:
      </p>
      <span role="img" aria-label={`Group ${group + 1} of 32`}>
        {Array.from({ length: 32 }, (_, g) => (
          <i key={g} data-own={g === group || undefined} />
        ))}
      </span>
      <p>
        It has 3 × 3 × {b.each} = <b>{count(own)}</b> weights. A normal filter here would read all {count(b.mid)} maps with 3 × 3 × {count(b.mid)} = <b>{count(all)}</b>.
      </p>
    </div>
  );
}

/* ---------------------------------------------------------------- cost */

const LAYERS = ['1×1 in', '3×3', '1×1 out'];
export function CostCard({ x, y, b, index, sizes, onClose }: { x: number; y: number; b: BlockMeta; index: number; sizes: ModelMeta['sizes']; onClose: () => void }) {
  const [plain, next] = sizes;
  const sum = (a: number[]) => a.reduce((t, v) => t + v, 0);
  const ungrouped = 9 * b.mid * b.mid;
  const shapes = (mid: number, each: number) => [`${b.in} × ${mid}`, each === mid ? `9 × ${mid} × ${mid}` : `9 × ${each} × ${mid}`, `${mid} × ${b.out}`];
  const mine = shapes(b.mid, b.each);
  const theirs = shapes(b.plain.mid, b.plain.mid);
  return (
    <Card x={x} y={y} w={700} title={`Block ${index + 1}: what it costs`} onClose={onClose} foot={`Batch norm${b.projection ? ' and the 1×1 layer in the shortcut are' : ' is'} not counted here. Over the whole network, ResNeXt-50 has ${(next.params / 1e6).toFixed(1)} million weights and needs ${next.ops.toFixed(1)} billion multiplications per photo. ResNet-50 has ${(plain.params / 1e6).toFixed(1)} million and needs ${plain.ops.toFixed(1)} billion.`}>
      <CostBars width={420} height={30} rows={[{ name: 'ResNeXt-50', cost: b }, { name: 'ResNet-50', cost: b.plain }]} />
      <table className="rx-sums rx-cost-table">
        <thead>
          <tr>
            <th scope="col">Layer</th>
            <th scope="col" colSpan={2}>
              ResNeXt-50, {b.mid} middle maps
            </th>
            <th scope="col" colSpan={2}>
              ResNet-50, {b.plain.mid} middle maps
            </th>
          </tr>
        </thead>
        <tbody>
          {LAYERS.map((name, j) => (
            <tr key={name} data-now={j === 1 || undefined}>
              <td>{j === 1 ? '3×3, grouped / normal' : name}</td>
              <td>{mine[j]}</td>
              <td>{count(b.weights[j])}</td>
              <td>{theirs[j]}</td>
              <td>{count(b.plain.weights[j])}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td>Weights</td>
            <td colSpan={2}>{count(sum(b.weights))}</td>
            <td colSpan={2}>{count(sum(b.plain.weights))}</td>
          </tr>
          <tr>
            <td>Multiplications per photo</td>
            <td colSpan={2}>{(sum(b.ops) / 1e6).toFixed(0)} million</td>
            <td colSpan={2}>{(sum(b.plain.ops) / 1e6).toFixed(0)} million</td>
          </tr>
        </tbody>
      </table>
      <p className="rx-verdict">
        Groups make the 3×3 layer so cheap that the middle can have {b.mid / b.plain.mid === 2 ? 'twice as many' : `${num(b.mid / b.plain.mid, 1)} times the`} maps for about the same total or less. Without groups, a 3×3 layer over {b.mid} maps would need {count(ungrouped)} weights, 32 times as many.
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- the experiment */

export type Tab = Exclude<Cut, null>['kind'];
export const GROUPS_CARD = 720;
const ORDER: Record<Order, string> = { weak: 'Least missed first', strong: 'Most missed first' };
export const cutText = (c: Exclude<Cut, null>) => (c.kind === 'one' ? `group ${c.group + 1} of block ${c.block + 1}` : `${c.n} of 32 groups in ${c.block === EVERY ? 'every block' : `block ${c.block + 1}`}`);

export function GroupsCard({ x, y, model, photo, block, tab, cut, onTab, onCut, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; block: number; tab: Tab; cut: Cut; onTab: (t: Tab) => void; onCut: (c: Cut) => void; onClose: () => void }) {
  const { names } = model.meta;
  const { classes, probs, holds } = photo.meta;
  const best = names[classes[0]];
  const run = runOf(photo, cut);
  const many = cut?.kind === 'many' ? cut : { kind: 'many' as const, block, order: 'weak' as Order, n: 0 };
  const one = Array.from({ length: 32 }, (_, g) => readRun(photo, 'one', block * 32 + g));
  const changed = one.filter((r) => r.best[0] !== classes[0]).length;
  const X = (n: number) => 14 + (n / 32) * 616;
  const Y = (p: number) => 122 - p * 108;
  const line = (order: Order) => Array.from({ length: 33 }, (_, n) => readRun(photo, `many.${order}`, many.block * 33 + n));
  const lines = { weak: line('weak'), strong: line('strong') };
  const hold = holds[many.order][many.block];
  return (
    <Card x={x} y={y} w={GROUPS_CARD} title={`Block ${block + 1}: switch groups off`} onClose={onClose}>
      <div className="rx-tabs">
        <Choice label="What to switch off" hideLabel value={tab} onChange={onTab} options={[{ value: 'one', label: 'One group' }, { value: 'many', label: 'Many groups' }]} />
        {tab === 'many' && (
          <>
            <Choice label="Order" hideLabel value={many.order} onChange={(order) => onCut({ ...many, order })} options={(['weak', 'strong'] as const).map((o) => ({ value: o, label: ORDER[o] }))} />
            <Choice label="Where" hideLabel value={many.block === EVERY ? 'all' : 'one'} onChange={(v) => onCut({ ...many, block: v === 'all' ? EVERY : block })} options={[{ value: 'one', label: `Block ${block + 1}` }, { value: 'all', label: 'All 16 blocks' }]} />
          </>
        )}
      </div>
      {tab === 'one' ? (
        <>
          <div className="rx-groups" role="group" aria-label={`Share of ${best} with one group off`}>
            {one.map((r, g) => {
              const on = cut?.kind === 'one' && cut.block === block && cut.group === g;
              return (
                <button key={g} type="button" aria-pressed={on} aria-label={`Group ${g + 1} off: ${names[r.best[0]]}, ${best} ${pct(r.probs[0])}`} title={`${best} ${pct(r.probs[0])}`} onClick={() => onCut(on ? null : { kind: 'one', block, group: g })}>
                  <span>
                    <i style={{ transform: `scaleY(${r.probs[0]})` }} />
                    {r.best[0] !== classes[0] && <b>×</b>}
                  </span>
                  {g + 1}
                </button>
              );
            })}
          </div>
          <Verdict names={names} photo={photo} run={run} what={cut?.kind === 'one' ? `Group ${cut.group + 1} is off.` : 'Click a group to switch it off.'} />
          <p className="nx-card-foot">
            A group that is off gives 0 in all its maps. Each bar is one real run of PyTorch, and its height is the share left for {best} (full network: {pct(probs[0])}). A × means another answer won. For this photo that happens for {changed} of 32 groups in this block.
          </p>
        </>
      ) : (
        <>
          <svg className="rx-chart" viewBox="0 0 684 146" width={684} height={146} role="img" aria-label={`Share of ${best} as more groups are off, ${ORDER[many.order].toLowerCase()}: ${[0, 4, 8, 16, 24, 32].map((n) => `${n} off ${pct(lines[many.order][n].probs[0])}`).join(', ')}`}>
            <path d={`M14 ${Y(0)}H630M14 ${Y(1)}H630`} stroke="var(--line)" />
            <path d={`M14 ${Y(probs[0])}H630`} stroke="var(--ink)" strokeDasharray="4 4" />
            {(['weak', 'strong'] as const).map((o) => (
              <path key={o} d={lines[o].map((r, n) => `${n ? 'L' : 'M'}${X(n)} ${Y(r.probs[0])}`).join('')} fill="none" stroke={o === many.order ? 'var(--share)' : 'var(--control)'} strokeWidth={o === many.order ? 3 : 1.5} />
            ))}
            {lines[many.order].map((r, n) => r.best[0] !== classes[0] && <path key={n} d={`M${X(n) - 4} ${Y(0) + 5}l8 8m0 -8l-8 8`} stroke="var(--ink)" strokeWidth={1.6} />)}
            <circle cx={X(many.n)} cy={Y(lines[many.order][many.n].probs[0])} r={6} fill="var(--mark)" stroke="var(--ink)" strokeWidth={1.5} />
            <text x={640} y={Y(1) + 4}>100%</text>
            <text x={640} y={Y(0) + 4}>0%</text>
          </svg>
          <label className="rx-range">
            <input type="range" min={0} max={32} value={many.n} onChange={(ev) => onCut({ ...many, n: Number(ev.target.value) })} aria-label="Groups off" aria-valuetext={`${many.n} of 32 groups off`} />
            <span>{many.n} of 32 off</span>
          </label>
          <Verdict names={names} photo={photo} run={run} what={many.n ? `${many.n} of 32 groups are off in ${many.block === EVERY ? 'every block' : `block ${block + 1}`}.` : 'Move the slider to switch groups off.'} />
          <p className="nx-card-foot">
            Every point is a real run. The order comes from the runs with one group off: the first group is the one that {best} misses {many.order === 'weak' ? 'least' : 'most'}. In this order the answer stays the same up to {hold} {hold === 1 ? 'group' : 'groups'}.
            {many.order === 'weak' && ' Some groups speak against this answer, so its share can rise when they go. That does not make the network better.'} The thin line is the other order.
          </p>
        </>
      )}
    </Card>
  );
}
/** One small box per group, on the board. */
export function GroupStrip({ photo, block, drawn, cut }: { photo: Pack<PhotoMeta>; block: number; drawn: number[]; cut: Cut }) {
  const off = groupsOff(photo, cut, block);
  return (
    <span className="rx-strip" aria-hidden="true">
      {Array.from({ length: 32 }, (_, g) => (
        <i key={g} data-drawn={drawn.includes(g) || undefined} data-off={off.includes(g) || undefined} />
      ))}
    </span>
  );
}
