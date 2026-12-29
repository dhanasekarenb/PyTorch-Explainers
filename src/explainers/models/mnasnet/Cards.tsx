import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Choice, num } from '../../ui';
import { BLOCKS, EVERY, recipes, type Cut, type Mode, type ModelMeta, type PhotoMeta, type Timed } from './data';
import { Runs, Verdict, million, whole } from '../mobilenet-v3/shared/cards';

interface Place {
  x: number;
  y: number;
  onClose: () => void;
}
interface Experiment {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  index: number;
  cut: Cut;
  onCut: (c: Cut) => void;
}
export type Tab = 'recipe' | 'reach' | 'clock' | 'cut';
const LABELS = [...Array.from({ length: BLOCKS }, (_, i) => String(i + 1)), 'all'];
export const cutText = (c: NonNullable<Cut>) => `${c.block === EVERY ? 'The network' : `Block ${c.block + 1}`} runs ${c.mode === 'ring' ? (c.block === EVERY ? 'with all 5×5 filters cut' : 'with smaller filters') : c.block === EVERY ? 'without shortcuts' : 'without its shortcut'}`;

const TITLES: Record<Tab, string> = { recipe: 'What the search settled on', reach: 'Why so many 5×5 filters', clock: 'Counting is not the same as timing', cut: 'Take parts out' };
export function PatternCard({ tab, onTab, x, y, onClose, ...e }: Place & Experiment & { tab: Tab; onTab: (t: Tab) => void }) {
  return (
    <Card x={x} y={y} w={690} title={TITLES[tab]} onClose={onClose}>
      <div className="m3-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'recipe', label: 'The recipe' },
            { value: 'reach', label: 'Why 5×5' },
            { value: 'clock', label: 'Count or clock' },
            { value: 'cut', label: 'Take parts out' },
          ]}
        />
      </div>
      {tab === 'recipe' && <Recipe model={e.model} index={e.index} />}
      {tab === 'reach' && <Reach model={e.model} index={e.index} />}
      {tab === 'clock' && <Clock model={e.model} index={e.index} />}
      {tab === 'cut' && <TakeOut {...e} />}
    </Card>
  );
}

/** A filter as an empty grid with its true number of cells. */
export function Grid({ k, cell }: { k: number; cell: number }) {
  const s = k * cell;
  return (
    <svg className="mn-grid" width={s + 1} height={s + 1} viewBox={`-0.5 -0.5 ${s + 1} ${s + 1}`} aria-hidden="true">
      <path d={Array.from({ length: k + 1 }, (_, i) => `M0 ${i * cell}H${s}M${i * cell} 0V${s}`).join('')} />
    </svg>
  );
}

function Recipe({ model, index }: { model: Pack<ModelMeta>; index: number }) {
  const { blocks } = model.meta;
  return (
    <>
      <table className="mn-table">
        <thead>
          <tr>
            <th scope="col">Group</th>
            <th scope="col">Blocks</th>
            <th scope="col">Filter</th>
            <th scope="col">Widens</th>
            <th scope="col">Maps out</th>
            <th scope="col">Map size</th>
          </tr>
        </thead>
        <tbody>
          {recipes(model.meta).map((r) => (
            <tr key={r.g} data-now={blocks[index].group === r.g || undefined}>
              <th scope="row">{r.g + 1}</th>
              <td>
                <span className="mn-squares" role="img" aria-label={String(r.repeats)}>
                  {r.ks.map((k) => (
                    <i key={k} />
                  ))}
                </span>
              </td>
              <td>
                <span className="mn-with">
                  <Grid k={r.kernel} cell={4} /> {r.kernel}×{r.kernel}
                </span>
              </td>
              <td>{r.widen ? `${r.widen} times` : 'no'}</td>
              <td>{r.out}</td>
              <td>
                {r.side} × {r.side}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        A program built many networks, trained each for a short time and measured its speed on a real phone. The score was high only for networks that were right often and also fast. Each group could get its own kind of layer, its own filter size, number of maps and number of blocks. This page shows only the result, not the search. The search could
        also give a group dials (channel attention). This version, called B1, has none. It is also the half-width one: about half as many maps in each layer as the full design.
      </p>
    </>
  );
}

function Reach({ model, index }: { model: Pack<ModelMeta>; index: number }) {
  const { reach, blocks } = model.meta;
  // A block with 3×3 filters shows the nearest one with 5×5.
  const at = reach.reduce((best, r, i) => (r && Math.abs(i - index) < Math.abs(best - index) ? i : best), reach.findIndex(Boolean));
  const [five, three, two] = reach[at]!;
  const b = blocks[at];
  const rows: Array<[string, string, Timed]> = [
    ['One 5×5 block', 'sees 5 × 5 spots', five],
    ['One 3×3 block', 'sees only 3 × 3 spots', three],
    ['Two 3×3 blocks', 'see 5 × 5 spots together', two],
  ];
  const kinds: Array<[string, (t: Timed) => number, (v: number) => string]> = [
    ['Weights', (t) => t.weights, whole],
    ['Multiplications', (t) => t.mults, (v) => `${million(v)} M`],
    ['Time', (t) => t.ms, (v) => `${num(v)} ms`],
  ];
  const C = 15;
  const square = (x: number, y: number, k: number, of: number, cls: string) => <rect className={cls} x={x + ((of - k) / 2) * C} y={y + ((of - k) / 2) * C} width={k * C} height={k * C} />;
  const grid = (x: number, y: number, k: number) => <path className="mn-lines" d={Array.from({ length: k + 1 }, (_, i) => `M${x} ${y + i * C}h${k * C}M${x + i * C} ${y}v${k * C}`).join('')} />;
  const arrow = (x: number, text: string) => (
    <g>
      <path className="mn-arrow" d={`M${x} 51h64m-7 -5l7 5l-7 5`} />
      <text x={x + 32} y={42} textAnchor="middle">
        {text}
      </text>
    </g>
  );
  return (
    <>
      <svg className="m3-runs" viewBox="0 0 658 112" width={658} height={112} role="img" aria-label="One 5×5 filter reads 25 spots for one result. Two 3×3 filters in a row also reach 25 spots.">
        {square(0, 14, 5, 5, 'mn-reach')}
        {grid(0, 14, 5)}
        {arrow(84, '5×5')}
        {square(158, 44, 1, 1, 'mn-spot')}
        {grid(158, 44, 1)}
        {square(290, 14, 5, 5, 'mn-reach')}
        {grid(290, 14, 5)}
        {arrow(374, '3×3')}
        {square(448, 29, 3, 3, 'mn-reach')}
        {grid(448, 29, 3)}
        {arrow(502, '3×3')}
        {square(576, 44, 1, 1, 'mn-spot')}
        {grid(576, 44, 1)}
        <text x={0} y={106}>One filter, one step</text>
        <text x={290} y={106}>Two filters, two steps, the same reach</text>
      </svg>
      <table className="mn-table mn-reach-table">
        <thead>
          <tr>
            <th scope="col">In place of block {at + 1}</th>
            {kinds.map(([name]) => (
              <th key={name} scope="col">
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, note, t]) => (
            <tr key={name}>
              <th scope="row">
                {name}
                <small>{note}</small>
              </th>
              {kinds.map(([kind, of, show]) => (
                <td key={kind}>
                  {show(of(t))}
                  <i className="mn-bar" style={{ width: `${(of(t) / Math.max(...rows.map((r) => of(r[2])))) * 100}%` }} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        In a block, most of the work is making maps many and then few again, not the filter. So the larger filter adds little: {whole((five.mults / three.mults - 1) * 100)}% more multiplications here. A second block repeats all of the work. Block {at + 1} goes from {b.in} to {b.out} maps. The two other rows are blocks of the same shape built only to be counted and timed. They are
        not trained, so they say nothing about how often such a network would be right.
      </p>
    </>
  );
}

function Clock({ model, index }: { model: Pack<ModelMeta>; index: number }) {
  const m = model.meta;
  const mults = m.blocks.map((b) => Object.values(b.cost).reduce((t, c) => t + c.mults, 0));
  const dots = [{ name: 'first', x: m.ends[0].mults, y: m.ms[0] }, ...mults.map((x, i) => ({ name: String(i + 1), x, y: m.ms[i + 1] })), { name: 'last', x: m.ends[1].mults, y: m.ms[BLOCKS + 1] }];
  const [right, top] = [Math.ceil(Math.max(...dots.map((d) => d.x)) / 2e6) * 2e6, Math.ceil(Math.max(...dots.map((d) => d.y)) * 5) / 5];
  const X = (v: number) => 46 + (v / right) * 596;
  const Y = (v: number) => 236 - (v / top) * 212;
  // Only the marks the text speaks of have a name, so the names never cover each other.
  const named = (name: string) => (['1', '2', '17'].includes(name) || name === String(index + 1) ? `block ${name}` : name === 'first' || name === 'last' ? `${name} layer` : null);
  const [a, z] = [0, BLOCKS - 1];
  return (
    <>
      <svg className="m3-runs mn-clock" viewBox="0 0 658 272" width={658} height={272} role="img" aria-label={`Multiplications and time: ${dots.map((d) => `${d.name} ${million(d.x)} million, ${num(d.y)} ms`).join('; ')}`}>
        <text x={0} y={11}>Milliseconds here</text>
        <text x={642} y={269} textAnchor="end">Multiplications, in millions</text>
        <path className="mn-lines" d={`M46 24V236H642`} />
        {Array.from({ length: Math.round(top / 0.2) + 1 }, (_, i) => i * 0.2).map((v) => (
          <g key={v}>
            <path className="mn-lines" opacity={0.5} d={`M46 ${Y(v)}H642`} />
            <text x={38} y={Y(v) + 4} textAnchor="end">{num(v, 1)}</text>
          </g>
        ))}
        {Array.from({ length: right / 2e6 + 1 }, (_, i) => i * 2).map((v) => (
          <text key={v} x={X(v * 1e6)} y={252} textAnchor="middle">{v}</text>
        ))}
        {[...dots].sort((p, q) => Number(p.name === String(index + 1)) - Number(q.name === String(index + 1))).map((d) => (
          <g key={d.name} transform={`translate(${X(d.x)} ${Y(d.y)})`} className={d.name === String(index + 1) ? 'mn-dot mn-dot--on' : 'mn-dot'}>
            <circle r={d.name === String(index + 1) ? 6.5 : 5} />
            {named(d.name) && (
              <text y={-11} textAnchor="middle">
                {named(d.name)}
              </text>
            )}
          </g>
        ))}
      </svg>
      <p className="nx-card-foot">
        Each mark is a block or an end layer, and the open block is yellow. If counting were enough, they would lie on one straight line. They do not: block {z + 1} needs {num(mults[z] / mults[a], 1)} times the multiplications of block {a + 1}, yet it took {num(m.ms[z + 1])} ms and block {a + 1} took {num(m.ms[a + 1])} ms. Large maps must also be moved through memory, and that is not counted. So the
        search measured time on a phone. The times here are not from a phone: they are the fastest of 60 runs on one processor core of the computer that saved this data.
      </p>
    </>
  );
}

function TakeOut({ model, photo, index, cut, onCut }: Experiment) {
  const { off, classes, probs } = photo.meta;
  const { names, kept, blocks, ring } = model.meta;
  const mode: Mode = cut?.mode ?? 'ring';
  const pick = (v: string) => onCut(v === 'none' ? null : { mode: v as Mode, block: cut?.block === EVERY || !off[v as Mode][index] ? EVERY : index });
  const k = blocks[index].kernel;
  return (
    <>
      <div className="mn-hold">
        <Choice
          label="Run"
          value={cut?.mode ?? 'none'}
          onChange={pick}
          options={[
            { value: 'none', label: 'The real network' },
            { value: 'ring', label: 'Smaller filters' },
            { value: 'shortcut', label: 'No shortcut' },
          ]}
        />
        {cut && off[cut.mode][index] && (
          <Choice
            label="Where"
            value={cut.block === EVERY ? 'all' : 'one'}
            onChange={(v) => onCut({ ...cut, block: v === 'all' ? EVERY : index })}
            options={[
              { value: 'one', label: `Block ${index + 1}` },
              { value: 'all', label: 'Everywhere' },
            ]}
          />
        )}
      </div>
      <Verdict run={cut && off[cut.mode][cut.block]} classes={classes} probs={probs} names={names} lead={cut ? `${cutText(cut)}.` : 'Choose what to take out.'} />
      <Runs runs={off[mode]} labels={LABELS} best={classes[0]} before={probs[0]} name={names[classes[0]]} now={cut?.block ?? null} gapAt={[EVERY]} />
      <p className="nx-card-foot">
        Each bar is one real run with the change in that block. A cross means another answer won{mode === 'shortcut' && ', a dash means the block has no shortcut'}.{' '}
        {mode === 'ring' ? (
          <>
            The outer ring of each filter is set to 0, so 5×5 becomes 3×3 and 3×3 becomes a single cell. Block {index + 1} keeps {whole((1 - ring[index]) * 100)}% of its {k}×{k} filter weights, by size. Over all five photos, a cut in one 5×5 block kept the answer in {kept.ring['5'][0]} of {kept.ring['5'][1]} runs, and in one 3×3 block in {kept.ring['3'][0]} of {kept.ring['3'][1]}.
          </>
        ) : (
          <>
            Over all five photos, one missing shortcut kept the answer in {kept.shortcut['3'][0] + kept.shortcut['5'][0]} of {kept.shortcut['3'][1] + kept.shortcut['5'][1]} runs.
          </>
        )}{' '}
        {mode === 'ring' ? 'The last bar cuts all 5×5 filters at once and leaves the 3×3 ones alone. That' : 'The last bar takes out all shortcuts at once. That'} kept the answer in {kept[mode].all} of 5 photos. The network was not trained again after a cut, so this shows how much it relies on the part, not that it could not learn to do without. The maps on the board still show the untouched network.
      </p>
    </>
  );
}
