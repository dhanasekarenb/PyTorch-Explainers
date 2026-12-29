import { useEffect, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep, type Cell } from '../../net';
import { Choice, colorOf, css, inkOn, maxAbs, num, pct, useTheme } from '../../ui';
import { average4, joined, madeBy, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, limit, at, win = 1, onCell, label }: { data: Float32Array; side: number; size: number; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} limit={limit} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${(win / side) * 100}%`, height: `${(win / side) * 100}%` }} />}
    </div>
  );
}
function Shown({ name, note, children }: { name: string; note?: string; children: ReactNode }) {
  return (
    <div className="dn-shown">
      {children}
      <b>{name}</b>
      {note && <span>{note}</span>}
    </div>
  );
}

const big = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString('en') : num(v));

export type Tab = 'sum' | 'join' | 'off';
export const LAYER_CARD = 672;
interface LayerProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  block: number;
  layer: number;
  row: number;
}

export function LayerCard({ x, y, tab, onTab, onSource, cut, onCut, onClose, ...p }: LayerProps & { x: number; y: number; tab: Tab; onTab: (t: Tab) => void; onSource: (s: number | null) => void; cut: Cut; onCut: (c: Cut) => void; onClose: () => void }) {
  const h = p.net.blocks[p.block].how[p.layer][p.row];
  const side = p.net.blocks[p.block].side;
  // The sum: one step per source, one per window cell, and a rest at the end. Joining: a walk over the map.
  const parts = h.sources.length;
  const n = Math.min(14, side);
  const sweep = useSweep(tab === 'join' ? n * n : parts + 9 + 5, tab === 'join' ? 240 : 420, `${p.block}-${p.layer}-${p.row}-${tab}`);
  const source = tab === 'sum' && sweep.at < parts ? sweep.at : null;
  useEffect(() => {
    onSource(source);
    return () => onSource(null);
  }, [source, onSource]);
  const from = joined(p.model.meta, p.block, p.layer);
  return (
    <Card x={x} y={y} w={LAYER_CARD} title={`Block ${p.block + 1}, layer ${p.layer + 1}`} onClose={onClose} playing={sweep.playing} onPlay={tab === 'off' ? undefined : sweep.toggle}>
      <div className="dn-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'sum', label: 'How a map is made' },
            { value: 'join', label: 'Joining or adding' },
            { value: 'off', label: 'Take it out' },
          ]}
        />
      </div>
      {tab === 'sum' && (
        <>
          <ol className="dn-path">
            <li>
              <b>Join</b> {p.layer > 0 && `${p.model.meta.dense[p.block].in} + ${p.layer} × ${p.model.meta.growth} = `}
              {from} maps
            </li>
            <li>
              <b>1×1</b> {from} → {p.model.meta.mid}
            </li>
            <li>
              <b>3×3</b> {p.model.meta.mid} → {p.model.meta.growth} new maps
            </li>
          </ol>
          <Sum {...p} at={sweep.at} set={sweep.set} />
        </>
      )}
      {tab === 'join' && <Join {...p} cells={n} sweep={sweep} />}
      {tab === 'off' && <Off {...p} cut={cut} onCut={onCut} />}
    </Card>
  );
}

/** Parts that add up, one bar per source: up is positive, down is negative. */
function Parts({ values, at, onPick }: { values: Float32Array; at: number; onPick: (i: number) => void }) {
  const { dark } = useTheme();
  const top = maxAbs(values);
  const w = 316;
  const pitch = Math.min(44, w / values.length);
  const mid = 56;
  return (
    <svg className="dn-parts" viewBox={`0 0 ${w} 126`} width={w} height={126} role="img" aria-label={`What each source adds: ${Array.from(values, (v, i) => `${i ? `layer ${i}` : 'input'} ${num(v)}`).join(', ')}`}>
      <path d={`M0 ${mid}H${w}`} stroke="var(--control)" />
      {Array.from(values, (v, i) => {
        const h = (Math.abs(v) / top) * 50;
        return (
          <g key={i} onPointerMove={() => onPick(i)} onPointerDown={() => onPick(i)} opacity={i <= at ? 1 : 0.22}>
            <rect x={i * pitch} y={0} width={pitch} height={126} fill={i === at ? 'var(--sunk)' : 'transparent'} />
            <rect x={i * pitch + pitch * 0.15} y={v >= 0 ? mid - h : mid} width={pitch * 0.7} height={Math.max(1, h)} fill={css(colorOf(v < 0 ? -0.85 : 0.85, 'signed', dark))} />
            {(pitch > 15 || i % 2 === 0) && (
              <text x={(i + 0.5) * pitch} y={121} textAnchor="middle" fontSize={11} fill="var(--soft)">
                {i === 0 ? 'in' : i}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

function Sum({ net, model, block, layer, row, at, set }: LayerProps & { at: number; set: (i: number) => void }) {
  const { dark } = useTheme();
  const b = net.blocks[block];
  const h = b.how[layer][row];
  const parts = h.sources.length;
  const s = Math.min(at, parts - 1);
  const soFar = h.sources.subarray(0, s + 1).reduce((a, v) => a + v, 0);
  const products = Array.from(h.window, (v, i) => v * h.weight[i]);
  const reach = at - parts;
  const second = at >= parts;
  const nine = products.reduce((a, v) => a + v, 0);
  const wTop = maxAbs(h.weight);
  const vTop = maxAbs(h.window);
  return (
    <>
      <div className="dn-sum">
        <section>
          <h3>1×1: weigh every earlier map at one spot</h3>
          <Parts values={h.sources} at={second ? parts - 1 : s} onPick={set} />
          <p className="dn-eq">
            {second || s === parts - 1 ? (
              <>all together = {num(h.z, 3)}</>
            ) : (
              <>
                {s === 0 ? 'the input adds' : `layer ${s} adds`} {num(h.sources[s], 3)}, so far {num(soFar, 3)}
              </>
            )}
            <br />
            max(0, {num(h.z, 3)} × {num(h.slope, 3)} {h.shift < 0 ? '−' : '+'} {num(Math.abs(h.shift), 3)}) = <b>{num(h.window[h.place])}</b>
          </p>
        </section>
        <section style={{ opacity: second ? 1 : 0.45 }}>
          <h3>3×3: weigh the spot and its neighbours</h3>
          <div className="dn-nine-row">
            <div className="dn-nine" role="img" aria-label="Nine values, each times its weight">
              {products.map((_, i) => {
                const v = colorOf(h.window[i] / vTop, 'signed', dark);
                const w = colorOf(h.weight[i] / wTop, 'weight', dark);
                return (
                  <span key={i} data-from={i === h.place || undefined} data-now={reach === i || undefined}>
                    <i style={{ background: css(v), color: inkOn(v) }}>{num(h.window[i])}</i>
                    <i style={{ background: css(w), color: inkOn(w) }}>×{num(h.weight[i], 3)}</i>
                  </span>
                );
              })}
            </div>
            <Shown name="New map" note={`(${b.side}, ${b.side})`}>
              <Pic data={b.news[layer][row]} side={b.side} size={96} at={{ row: h.row, col: h.col }} label="The new map, with the cell that is explained" />
            </Shown>
          </div>
          <p className="dn-eq">
            nine products {num(nine, 3)}
            <br />
            other {model.meta.mid - 1} maps {num(h.rest, 3)}
            <br />
            new value <b>{num(h.value, 3)}</b>
          </p>
        </section>
      </div>
      <p className="nx-card-foot">
        This is the strongest cell of map {model.meta.channels[block][layer][row]}. {parts > 1 ? 'Each bar is one source: “in' : 'The bar is what comes in'}
        {parts > 1 && '” is what enters the block, and numbers are earlier layers. The yellow box is the same value on both sides.'}
        {parts === 1 && ': the first layer has no earlier layers yet. The yellow box is the same value on both sides.'}
      </p>
    </>
  );
}

function Join({ net, model, block, layer, row, cells, sweep }: LayerProps & { cells: number; sweep: ReturnType<typeof useSweep> }) {
  const b = net.blocks[block];
  const before = layer > 0 ? b.news[layer - 1][row] : block === 0 ? net.first.pool[row] : net.ends[block - 1].maps[row];
  const fresh = b.news[layer][row];
  const step = b.side / cells;
  const at = { row: Math.floor(sweep.at / cells) * step, col: (sweep.at % cells) * step };
  const k = at.row * b.side + at.col;
  const both = before.map((v, i) => v + fresh[i]);
  const limit = Math.max(maxAbs(before), maxAbs(fresh));
  const pick = (c: Cell) => sweep.set(Math.floor(c.row / step) * cells + Math.floor(c.col / step));
  const pic = (data: Float32Array, label: string) => <Pic data={data} side={b.side} size={92} limit={limit} at={at} onCell={pick} label={label} />;
  const from = joined(model.meta, block, layer);
  return (
    <>
      <div className="dn-join">
        <h3>ResNet adds</h3>
        {pic(before, 'Earlier map')}
        <span className="dn-op">+</span>
        {pic(fresh, 'New map')}
        <span className="dn-op">=</span>
        <div className="dn-join-out">{pic(both, 'Sum of both')}</div>
        <p>
          <span className="dn-eq">
            {num(before[k], 3)} {fresh[k] < 0 ? '−' : '+'} {num(Math.abs(fresh[k]), 3)} = <b>{num(before[k] + fresh[k], 3)}</b>
          </span>
          <br />
          One map. Old and new are mixed for good.
        </p>
        <h3>DenseNet joins</h3>
        {pic(before, 'Earlier map')}
        <span className="dn-op">,</span>
        {pic(fresh, 'New map')}
        <span className="dn-op">=</span>
        <div className="dn-join-out dn-join-pair">
          {pic(before, 'Earlier map, kept')}
          {pic(fresh, 'New map, kept')}
        </div>
        <p>
          <span className="dn-eq">
            <b>{num(before[k], 3)}</b> <b>{num(fresh[k], 3)}</b>
          </span>
          <br />
          Two maps. Later layers can read each one.
        </p>
      </div>
      <p className="nx-card-foot">
        Left: a map {layer > 0 ? `from layer ${layer}` : 'that enters the block'}. Next to it: a new map from layer {layer + 1}. The top row shows what ResNet's way would do with them. Joining makes the
        pile grow here from {from} to {from + model.meta.growth} maps.
      </p>
    </>
  );
}

function Off({ photo, model, block, layer, cut, onCut }: LayerProps & { cut: Cut; onCut: (c: Cut) => void }) {
  const { off, classes, probs } = photo.meta;
  const { names, dense } = model.meta;
  const mode = cut?.mode ?? 'one';
  const best = names[classes[0]];
  const run = cut && off[cut.mode][cut.block][cut.layer];
  const what = cut?.mode === 'rest' && layer < dense[block].layers - 1 ? `layers ${layer + 1} to ${dense[block].layers}` : `layer ${layer + 1}`;
  const runs = off[mode].flat();
  const kept = runs.filter((r) => r.best[0] === classes[0]).length;
  const pitch = 10;
  const start = dense.map((_, k) => dense.slice(0, k).reduce((a, d) => a + d.layers * pitch + 16, 0));
  return (
    <>
      <div className="dn-off">
        <Choice
          label="Set to 0"
          value={cut?.mode ?? 'none'}
          onChange={(v) => onCut(v === 'none' ? null : { block, layer, mode: v as 'one' | 'rest' })}
          options={[
            { value: 'none', label: 'Nothing' },
            { value: 'one', label: `Only layer ${layer + 1}` },
            { value: 'rest', label: 'This layer and the rest of its block' },
          ]}
        />
      </div>
      <p className="dn-verdict" role="status">
        {!run ? (
          <>
            With all layers on, DenseNet says <b>{best}</b>, {pct(probs[0])}.
          </>
        ) : run.best[0] === classes[0] ? (
          <>
            Without {what} it still says <b>{best}</b>: {pct(probs[0])} became {pct(run.best[1])}.
          </>
        ) : (
          <>
            Without {what} it says <b>{names[run.best[0]]}</b>, {pct(run.best[1])}. {best} went from {pct(probs[0])} to {pct(run.probs[0])}.
          </>
        )}
      </p>
      <svg className="dn-runs" viewBox="0 0 640 142" width="640" height="142" role="img" aria-label={`Share of ${best} for each of the ${runs.length} removals. The answer stays the same in ${kept}.`}>
        {dense.map((_, k) => (
          <g key={k} transform={`translate(${start[k]} 0)`}>
            {off[mode][k].map((r, i) => (
              <g key={i} data-changed={r.best[0] !== classes[0] || undefined}>
                <rect x={i * pitch} width={pitch - 2} height={100} y={4} fill="var(--sunk)" />
                <rect x={i * pitch} width={pitch - 2} height={r.probs[0] * 100} y={104 - r.probs[0] * 100} fill="var(--share)" />
                {r.best[0] !== classes[0] && <path d={`M${i * pitch + 1} 108l6 6m0 -6l-6 6`} stroke="var(--ink)" strokeWidth={1.5} />}
                {k === block && i === layer && <rect x={i * pitch - 2} y={2} width={pitch + 2} height={115} fill="none" stroke="var(--ink)" strokeWidth={2} />}
              </g>
            ))}
            <text y={135} fontSize={12} fill="var(--soft)">
              {k === 0 ? 'Block 1' : `Block ${k + 1}`}
            </text>
          </g>
        ))}
      </svg>
      <p className="nx-card-foot">
        Each bar is one real run of the network without {mode === 'one' ? 'that one layer' : 'that layer and the rest of its block'}. Its height is the share left for {best}. A cross means another answer won. For this photo the answer
        stays the same in {kept} of {runs.length} runs. The maps on the board still show the full network.
      </p>
    </>
  );
}

/** Half as many maps, half as wide: 1×1 convolution, then an average of every 2 by 2 cells. */
export function TransitionCard({ x, y, net, model, index, row, onClose }: { x: number; y: number; net: Net; model: Pack<ModelMeta>; index: number; row: number; onClose: () => void }) {
  const { dark } = useTheme();
  const b = net.blocks[index];
  const end = net.ends[index];
  const wide = end.wide![row];
  const n = Math.min(14, end.side);
  const step = end.side / n;
  const sweep = useSweep(n * n, 320, `${index}-${row}`);
  const at = { row: Math.floor(sweep.at / n) * step, col: (sweep.at % n) * step };
  const limit = maxAbs(wide);
  const cells = [0, 1, 2, 3].map((i) => wide[(at.row * 2 + (i >> 1)) * b.side + at.col * 2 + (i & 1)]);
  const choose = (c: Cell, side: number) => sweep.set(Math.min(n - 1, Math.floor((c.row / side) * n)) * n + Math.min(n - 1, Math.floor((c.col / side) * n)));
  const from = joined(model.meta, index, b.layers);
  return (
    <Card x={x} y={y} w={600} title={`Transition ${index + 1}, map ${model.meta.ends[index][row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Block ${index + 1} ends with ${from} joined maps. That is a lot to carry on, so the transition halves the number of maps, and then the width and height too.`}>
      <ol className="dn-path">
        <li>
          <b>1×1</b> {from} → {b.end} maps
        </li>
        <li>
          <b>Average</b> {b.side} × {b.side} → {end.side} × {end.side}
        </li>
      </ol>
      <div className="dn-row">
        <Shown name="After the 1×1" note={`(${b.side}, ${b.side})`}>
          <Pic data={wide} side={b.side} size={176} limit={limit} at={{ row: at.row * 2, col: at.col * 2 }} win={2} onCell={(c) => choose(c, b.side)} label="Map before the average" />
        </Shown>
        <div>
          <div className="dn-four">
            {cells.map((v, i) => {
              const c = colorOf(v / limit, 'signed', dark);
              return (
                <span key={i} style={{ background: css(c), color: inkOn(c) }}>
                  {num(v, 3)}
                </span>
              );
            })}
          </div>
          <p className="dn-eq">
            sum ÷ 4 = <b>{num(average4(wide, b.side, at.row, at.col), 3)}</b>
          </p>
        </div>
        <Shown name="Into the next block" note={`(${end.side}, ${end.side})`}>
          <Pic data={end.maps[row]} side={end.side} size={176} limit={limit} at={at} onCell={(c) => choose(c, end.side)} label="Map after the average" />
        </Shown>
      </div>
    </Card>
  );
}

/** Average each map, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, index, cut, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; cut: boolean; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const [now, setNow] = useState<number | null>(null);
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const all = joined(model.meta, 3, model.meta.dense[3].layers);
  const shown = w.average.reduce((t, v, i) => t + v * w.weight[i], 0);
  return (
    <Card x={x} y={y} w={520} title={`Why “${model.meta.names[classes[index]]}”?`} onClose={onClose} foot={`Each of the last ${all.toLocaleString('en')} maps is averaged to one number, and every class has its own weight for it. Layers here are layers of block 4.${cut ? ' This is the sum with all layers on. The bars on the right are for the run without a layer.' : ''}`}>
      <div className="dn-class">
        <table className="dn-why" onPointerLeave={() => setNow(null)}>
          <thead>
            <tr>
              <th scope="col">Map</th>
              <th scope="col">Made by</th>
              <th scope="col">Average</th>
              <th scope="col">Weight</th>
              <th scope="col">Adds</th>
            </tr>
          </thead>
          <tbody>
            {w.channels.map((c, i) => (
              <tr key={c} data-now={now === i || undefined} onPointerEnter={() => setNow(i)}>
                <td>
                  <span className="dn-mini">
                    <Pixels data={maps.subarray(i * 49, i * 49 + 49)} rows={7} cols={7} />
                  </span>{' '}
                  {c}
                </td>
                <td>{madeBy(model.meta, c)}</td>
                <td>{num(w.average[i], 3)}</td>
                <td>× {num(w.weight[i], 3)}</td>
                <td>{num(w.average[i] * w.weight[i], 3)}</td>
              </tr>
            ))}
            <tr data-sum="">
              <td colSpan={4}>These ten, the largest</td>
              <td>{num(shown, 3)}</td>
            </tr>
            <tr>
              <td colSpan={4}>The other {(all - w.channels.length).toLocaleString('en')} maps</td>
              <td>{num(w.rest, 3)}</td>
            </tr>
            <tr>
              <td colSpan={4}>Bias</td>
              <td>{num(w.bias, 3)}</td>
            </tr>
            <tr data-sum="">
              <td colSpan={4}>Score</td>
              <td>{num(w.score, 3)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="dn-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000 = {big(Math.exp(w.score))} ÷ {big(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}
