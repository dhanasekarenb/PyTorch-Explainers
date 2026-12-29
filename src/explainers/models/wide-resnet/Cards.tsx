import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Choice, colorOf, css, num, pct, useTheme } from '../../ui';
import { count, type Run } from '../resnext/shared';
import { EVERY, STEPS, readCut, sum, type BlockMeta, type Cut, type ModelMeta, type Order, type PhotoMeta } from './data';

/* ---------------------------------------------------------------- why wider costs more */

export const WIDTH_CARD = 740;
export function WidthCard({ x, y, b, index, sizes, onClose }: { x: number; y: number; b: BlockMeta; index: number; sizes: ModelMeta['sizes']; onClose: () => void }) {
  const { dark } = useTheme();
  const [plain, wide] = sizes;
  const px = 196 / Math.max(b.in, b.out);
  const layers = [
    { name: '1×1 in', reads: [b.in, b.in], makes: [b.mid, b.plain.mid], k: 1 },
    { name: '3×3', reads: [b.mid, b.plain.mid], makes: [b.mid, b.plain.mid], k: 9 },
    { name: '1×1 out', reads: [b.mid, b.plain.mid], makes: [b.out, b.out], k: 1 },
  ];
  const tall = Math.max(...layers.map((l) => l.makes[0])) * px;
  const [mine, theirs] = [sum(b.weights), sum(b.plain.weights)];
  const paint = { light: css(colorOf(0.35, 'weight', dark)), dark: css(colorOf(0.95, 'weight', dark)) };
  const formula = (l: (typeof layers)[number], w: number) => `${l.k > 1 ? '9 × ' : ''}${count(l.reads[w])} × ${count(l.makes[w])}`;
  return (
    <Card x={x} y={y} w={WIDTH_CARD} title={`Block ${index + 1}: what twice as wide costs`} onClose={onClose} foot={`Batch norm${b.projection ? ' and the 1×1 layer in the shortcut are' : ' is'} not counted here. Over the whole network it is ${(wide.params / 1e6).toFixed(1)} against ${(plain.params / 1e6).toFixed(1)} million weights, and ${wide.ops.toFixed(1)} against ${plain.ops.toFixed(1)} billion multiplications per photo: ${num(wide.params / plain.params, 1)} and ${num(wide.ops / plain.ops, 1)} times.`}>
      <p className="wr-lead">
        Each box is one layer. It is as wide as the maps it reads and as tall as the maps it makes, so its area shows its weights (times 9 for the 3×3). <i style={{ background: paint.dark }} /> ResNet-50, <i style={{ background: paint.light }} /> added by Wide ResNet.
      </p>
      <div className="wr-boxes">
        {layers.map((l, j) => {
          const times = b.weights[j] / b.plain.weights[j];
          return (
            <div key={l.name}>
              <svg width={200} height={tall + 2} role="img" aria-label={`${l.name}: ${count(b.weights[j])} weights, ResNet-50 has ${count(b.plain.weights[j])}`}>
                <rect x={1} y={1} width={l.reads[0] * px} height={l.makes[0] * px} fill={paint.light} />
                <rect x={1} y={1} width={l.reads[1] * px} height={l.makes[1] * px} fill={paint.dark} stroke="var(--panel)" />
              </svg>
              <b>{l.name}</b>
              <span>{j === 1 ? 'both sides grow' : 'one side grows'}</span>
              <em>{times} times the weights</em>
            </div>
          );
        })}
      </div>
      <table className="rx-sums rx-cost-table">
        <thead>
          <tr>
            <th scope="col">Layer</th>
            <th scope="col" colSpan={2}>Wide ResNet-50-2</th>
            <th scope="col" colSpan={2}>ResNet-50</th>
          </tr>
        </thead>
        <tbody>
          {layers.map((l, j) => (
            <tr key={l.name} data-now={j === 1 || undefined}>
              <td>{l.name}{j === 1 && ', 9 weights per pair'}</td>
              <td>{formula(l, 0)}</td>
              <td>{count(b.weights[j])}</td>
              <td>{formula(l, 1)}</td>
              <td>{count(b.plain.weights[j])}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td>Weights</td>
            <td colSpan={2}>{count(mine)}</td>
            <td colSpan={2}>{count(theirs)}</td>
          </tr>
          <tr>
            <td>Multiplications per photo</td>
            <td colSpan={2}>{(sum(b.ops) / 1e6).toFixed(0)} million</td>
            <td colSpan={2}>{(sum(b.plain.ops) / 1e6).toFixed(0)} million</td>
          </tr>
        </tbody>
      </table>
      <p className="wr-say">
        The middle is 2 times as wide, but the block has <b>{num(mine / theirs, 2)} times</b> the weights.
      </p>
    </Card>
  );
}

/* ---------------------------------------------------------------- the experiment */

export const CUT_CARD = 720;
export const cutText = (c: Cut) => `${c.n} of every ${STEPS} middle maps in ${c.block === EVERY ? 'all 16 blocks' : `block ${c.block + 1}`}`;
const ORDER: Record<Order, string> = { weak: 'Smallest filters first', random: 'At random' };
const X = (n: number) => 14 + (n / (STEPS - 1)) * 600;
const Y = (p: number) => 132 - p * 116;

export function CutCard({ x, y, model, photo, block, cut, onCut, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; block: number; cut: Cut; onCut: (c: Cut) => void; onClose: () => void }) {
  const { names, blocks, draws } = model.meta;
  const { classes, plain } = photo.meta;
  const goal = { wide: classes[0], plain: plain.best };
  const line = (w: 'wide' | 'plain') => Array.from({ length: STEPS }, (_, n) => readCut(photo, w, { ...cut, n }));
  const lines = { wide: line('wide'), plain: line('plain') };
  const all = cut.block === EVERY;
  const faint = all && cut.order === 'random' ? (['wide', 'plain'] as const).flatMap((w) => Array.from({ length: draws - 1 }, (_, d) => ({ w, d, p: Array.from(photo.get(`${w}.draws`).data.subarray((d + 1) * STEPS, (d + 2) * STEPS)) }))) : [];
  const path = (p: number[]) => p.map((v, n) => `${n ? 'L' : 'M'}${X(n)} ${Y(v)}`).join('');
  const color = { wide: 'var(--share)', plain: 'var(--soft)' };
  const say = (w: 'wide' | 'plain', runs: Run[]) => {
    const r = runs[cut.n];
    const best = names[goal[w]];
    const ok = r.best[0] === goal[w];
    return (
      <tr key={w}>
        <td>
          <i className="wr-dot" style={{ background: color[w] }} />
          {w === 'wide' ? 'Wide ResNet' : 'ResNet-50'}
        </td>
        <td>{all ? '' : `${count(Math.round(((w === 'wide' ? blocks[block].mid : blocks[block].plain.mid) * (STEPS - cut.n)) / STEPS))} left`}</td>
        <td>
          {names[r.best[0]]} {pct(r.best[1])}
          {!ok && <b> changed</b>}
        </td>
        <td>
          {best}: {pct(runs[0].probs[0])} → {pct(r.probs[0])}
        </td>
      </tr>
    );
  };
  return (
    <Card x={x} y={y} w={CUT_CARD} title="Remove middle maps" onClose={onClose}>
      <div className="rx-tabs">
        <Choice label="Where" hideLabel value={all ? 'all' : 'one'} onChange={(v) => onCut({ ...cut, block: v === 'all' ? EVERY : block })} options={[{ value: 'all', label: 'All 16 blocks' }, { value: 'one', label: `Only block ${block + 1}` }]} />
        <Choice label="Order" hideLabel value={cut.order} onChange={(order) => onCut({ ...cut, order })} options={(['weak', 'random'] as const).map((o) => ({ value: o, label: ORDER[o] }))} />
      </div>
      <svg className="rx-chart" viewBox="0 0 684 154" width={684} height={154} role="img" aria-label={`Share of each network's own answer as more maps go. ${(['wide', 'plain'] as const).map((w) => `${w === 'wide' ? 'Wide ResNet' : 'ResNet-50'}: ${[0, 2, 4, 6, 8, 12].map((n) => `${n} of 16 removed ${pct(lines[w][n].probs[0])}`).join(', ')}`).join('. ')}`}>
        <path d={`M14 ${Y(0)}H614M14 ${Y(1)}H614`} stroke="var(--line)" />
        <path d={`M${X(cut.n)} ${Y(1)}V${Y(0)}`} stroke="var(--ink)" strokeDasharray="3 4" />
        {faint.map((f) => (
          <path key={`${f.w}${f.d}`} d={path(f.p)} fill="none" stroke={color[f.w]} strokeOpacity={0.4} />
        ))}
        {(['plain', 'wide'] as const).map((w) => (
          <g key={w}>
            <path d={path(lines[w].map((r) => r.probs[0]))} fill="none" stroke={color[w]} strokeWidth={3} />
            {lines[w].map((r, n) => r.best[0] !== goal[w] && <path key={n} d={`M${X(n) - 3.5} ${Y(0) + (w === 'wide' ? 3 : 13)}l7 7m0 -7l-7 7`} stroke={color[w]} strokeWidth={1.8} />)}
            <circle cx={X(cut.n)} cy={Y(lines[w][cut.n].probs[0])} r={5.5} fill={color[w]} stroke="var(--panel)" strokeWidth={1.5} />
          </g>
        ))}
        <text x={624} y={Y(1) + 4}>100%</text>
        <text x={624} y={Y(0) + 4}>0%</text>
      </svg>
      <label className="rx-range wr-range">
        <input type="range" min={0} max={STEPS - 1} value={cut.n} onChange={(ev) => onCut({ ...cut, n: Number(ev.target.value) })} aria-label="Middle maps removed" aria-valuetext={`${cut.n} of every 16 removed`} />
        <span>
          {cut.n} of every {STEPS} removed ({num((cut.n / STEPS) * 100, 0)}%)
        </span>
      </label>
      <table className="rx-sums wr-runs" role="status">
        <tbody>
          {say('wide', lines.wide)}
          {say('plain', lines.plain)}
        </tbody>
      </table>
      <p className="nx-card-foot">
        A removed map gives 0 after the 3×3 layer. Every point is a real run of PyTorch, and a line shows the share of the answer its own full network gave. A × means another answer won.{' '}
        {cut.order === 'weak' ? 'Smallest first means: the 3×3 filters whose weights are closest to 0 go first.' : `The order is drawn at random.${all ? ` The thin lines are ${draws - 1} more draws.` : ''}`} Nothing was trained again afterwards, so this is harder than real pruning.
        {all && cut.n === 8 && ' At half, Wide ResNet has as many middle maps left as a full ResNet-50, but they were trained to work with the ones that are gone.'}
      </p>
    </Card>
  );
}
