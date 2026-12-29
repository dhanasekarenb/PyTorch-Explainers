import { useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { Choice, num } from '../../ui';
import { BLOCKS, EVERY, curved, type Mode, type ModelMeta, type Net, type PhotoMeta, type Swap } from './data';
import { Curve, HowDial, Runs, Verdict, WhyTable, million, whole } from './shared/cards';
import { CURVES, CURVE_NAMES, total, type BlockMeta, type CurveName, type Split } from './shared/maths';

interface Place {
  x: number;
  y: number;
  onClose: () => void;
}
interface Experiment {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  index: number;
  swap: Swap;
  onSwap: (s: Swap) => void;
}
const LABELS = [...Array.from({ length: BLOCKS }, (_, i) => String(i + 1)), 'all'];
export const swapText = (s: NonNullable<Swap>) => `${s.block === EVERY ? 'The whole network' : `Block ${s.block + 1}`} runs ${{ smooth: 'with smooth curves', relu: 'with ReLU for Hardswish', open: 'without its dials' }[s.mode]}`;

/* ---------------------------------------------------------------- curves */

export type CurveTab = 'shape' | 'where' | 'swap';
export function CurveCard({ tab, onTab, x, y, onClose, ...e }: Place & Experiment & { tab: CurveTab; onTab: (t: CurveTab) => void }) {
  return (
    <Card x={x} y={y} w={690} title="Curves made of straight pieces" onClose={onClose}>
      <div className="m3-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'shape', label: 'Their shape' },
            { value: 'where', label: 'Where they are used' },
            { value: 'swap', label: 'Swap them' },
          ]}
        />
      </div>
      {tab === 'shape' && <Shape />}
      {tab === 'where' && <Where blocks={e.model.meta.blocks} />}
      {tab === 'swap' && <SwapCurves {...e} />}
    </Card>
  );
}
const widest = (a: CurveName, b: CurveName) => Math.max(...Array.from({ length: 2001 }, (_, i) => Math.abs(CURVES[a](i / 100 - 10) - CURVES[b](i / 100 - 10))));
function Shape() {
  const [z, setZ] = useState(-1.5);
  const inside = Math.min(6, Math.max(0, z + 3));
  const pair = (hard: CurveName, smooth: CurveName) => (
    <div>
      <Curve kind={hard} twin={smooth} z={z} w={320} h={190} onPick={setZ} />
      <p className="m3-eq">
        {hard === 'hardsigmoid' ? (
          <>
            min(6, max(0, {num(z)} + 3)) ÷ 6 = <b>{num(CURVES[hard](z), 3)}</b>
          </>
        ) : (
          <>
            {num(z)} × {num(inside)} ÷ 6 = <b>{num(CURVES[hard](z), 3)}</b>
          </>
        )}
        <br />
        dashed, {CURVE_NAMES[smooth]}: {num(CURVES[smooth](z), 3)}
      </p>
    </div>
  );
  return (
    <>
      <div className="m3-row">
        {pair('hardsigmoid', 'sigmoid')}
        {pair('hardswish', 'silu')}
      </div>
      <p className="nx-card-foot">
        Move over a curve to choose a number. The smooth sigmoid needs the function e<sup>x</sup>, which is slow on a phone. The hard sigmoid is a straight line with two flat ends, so adding, cutting and multiplying is enough. Hardswish is the number times its hard sigmoid. The hard versions stay close: at most{' '}
        {num(widest('hardsigmoid', 'sigmoid'))} and {num(widest('hardswish', 'silu'))} away from the smooth ones.
      </p>
    </>
  );
}
function Where({ blocks }: { blocks: BlockMeta[] }) {
  const bars = [{ name: 'first', n: 16 * 112 * 112, curve: 'hardswish' }, ...blocks.map((b, i) => ({ name: String(i + 1), n: curved(b), curve: b.curve as string })), { name: 'last', n: 576 * 49, curve: 'hardswish' }];
  const top = Math.max(...bars.map((b) => b.n));
  const sum = (c: string, from = 0) => bars.slice(from).reduce((t, b) => t + (b.curve === c ? b.n : 0), 0);
  return (
    <>
      <svg className="m3-runs" viewBox="0 0 658 216" width={658} height={216} role="img" aria-label={`Numbers that go through a curve: ${bars.map((b) => `${b.name} ${whole(b.n)}, ${b.curve}`).join('; ')}`}>
        <text x={0} y={11}>Numbers that go through a curve, in thousands, for one photo</text>
        {bars.map((b, i) => {
          const h = (b.n / top) * 146;
          return (
            <g key={i} transform={`translate(${i * 51} 0)`}>
              <rect x={4} y={182 - h} width={38} height={h} className={b.curve === 'relu' ? 'm3-is-relu' : 'm3-is-hard'} />
              <text x={23} y={176 - h} textAnchor="middle">{whole(b.n / 1000)}</text>
              <text x={23} y={198} textAnchor="middle">{b.name}</text>
            </g>
          );
        })}
        <rect x={420} y={30} width={12} height={12} className="m3-is-relu" />
        <text x={438} y={40}>ReLU</text>
        <rect x={500} y={30} width={12} height={12} className="m3-is-hard" />
        <text x={518} y={40}>Hardswish</text>
      </svg>
      <p className="nx-card-foot">
        A curve costs time for every number that goes through it. Early maps are large, so the first three blocks alone send {whole(sum('relu') / 1000)} thousand numbers through ReLU, the cheapest curve. The eight later blocks use Hardswish, on {whole((sum('hardswish', 1) - 576 * 49) / 1000)} thousand numbers together. The first layer is the exception: it uses
        Hardswish on large maps, but has only 16 of them.
      </p>
    </>
  );
}

/** Which block, or everything at once. */
function Range({ swap, index, onSwap }: { swap: NonNullable<Swap>; index: number; onSwap: (s: Swap) => void }) {
  return (
    <Choice
      label="Where"
      value={swap.block === EVERY ? 'all' : 'one'}
      onChange={(v) => onSwap({ ...swap, block: v === 'all' ? EVERY : index })}
      options={[
        { value: 'one', label: `Only block ${index + 1}` },
        { value: 'all', label: 'Everywhere at once' },
      ]}
    />
  );
}
function SwapCurves({ model, photo, index, swap, onSwap }: Experiment) {
  const { off, classes, probs } = photo.meta;
  const { names, kept } = model.meta;
  const mode: Mode = swap && swap.mode !== 'open' ? swap.mode : 'smooth';
  const mine = swap && swap.mode !== 'open' ? swap : null;
  const run = mine && off[mine.mode][mine.block];
  const has = (m: Mode) => off[m][index] !== null;
  const pick = (v: string) => onSwap(v === 'none' ? null : { mode: v as Mode, block: mine?.block === EVERY || !has(v as Mode) ? EVERY : index });
  return (
    <>
      <div className="m3-hold">
        <Choice
          label="Use"
          value={mine?.mode ?? 'none'}
          onChange={pick}
          options={[
            { value: 'none', label: 'The real curves' },
            { value: 'smooth', label: 'SiLU and sigmoid' },
            { value: 'relu', label: 'ReLU for Hardswish' },
          ]}
        />
        {mine && has(mine.mode) && <Range swap={mine} index={index} onSwap={onSwap} />}
      </div>
      <Verdict run={run} classes={classes} probs={probs} names={names} lead={mine ? `${swapText(mine)}.` : 'Choose other curves.'} />
      <Runs runs={off[mode]} labels={LABELS} best={classes[0]} before={probs[0]} name={names[classes[0]]} now={mine?.block ?? null} gapAt={[EVERY]} />
      <p className="nx-card-foot">
        Each bar is one real run with the swap in that block, and “all” swaps the whole network. A cross means another answer won, a dash means the block has no such curve. Over all five photos, {mode === 'smooth' ? 'the smooth curves' : 'ReLU'} in one block kept the answer in {kept[mode][0]} of {kept[mode][1]} runs, and everywhere at once in {kept[mode][2]} of 5.{' '}
        {mode === 'smooth' ? 'The two shapes are nearly the same, but this network was trained with the hard ones, and many small errors add up.' : 'The network was trained with Hardswish and was not trained again.'} The maps on the board still show the untouched network.
      </p>
    </>
  );
}

/* ---------------------------------------------------------------- dials */

export type DialTab = 'how' | 'cost' | 'open';
export const DIAL_CARD = 715;
export function DialCard({ b, row, channel, tab, onTab, x, y, onClose, ...e }: Place & Experiment & { b: Split; row: number; channel: number; tab: DialTab; onTab: (t: DialTab) => void }) {
  const sweep = useSweep(5, 1500, `${b.index}-${row}-${tab}`);
  return (
    <Card x={x} y={y} w={DIAL_CARD} title={tab === 'how' ? `Block ${b.index + 1}: the dial of map ${channel}` : `Block ${b.index + 1}: its dials`} onClose={onClose} playing={sweep.playing} onPlay={tab === 'how' ? sweep.toggle : undefined}>
      <div className="m3-tabs">
        <Choice
          label="What to show"
          hideLabel
          value={tab}
          onChange={onTab}
          options={[
            { value: 'how', label: 'How it is set' },
            { value: 'cost', label: 'What dials cost' },
            { value: 'open', label: 'Take them away' },
          ]}
        />
      </div>
      {tab === 'how' && b.dials && (
        <>
          <HowDial b={b} d={b.dials} row={row} at={sweep.at} set={sweep.set} />
          <p className="nx-card-foot">Every one of the {whole(b.wide)} maps gets a dial this way. Both curves are cheap ones: ReLU in the middle and the hard sigmoid at the end. The hard sigmoid reaches 0 and 1 exactly, so a map can be shut completely.</p>
        </>
      )}
      {tab === 'cost' && <DialCost model={e.model} index={b.index} />}
      {tab === 'open' && <NoDials {...e} />}
    </Card>
  );
}
const STEPS = [
  ['widen', 'widen'],
  ['depth', 'filter'],
  ['dials', 'dials'],
  ['narrow', 'narrow'],
] as const;
function DialCost({ model, index }: { model: Pack<ModelMeta>; index: number }) {
  const { blocks } = model.meta;
  const b = blocks[index];
  const share = (k: BlockMeta, w: 'weights' | 'mults') => k.cost.dials[w] / total(k, w);
  const percent = (v: number) => `${v < 0.001 ? (v * 100).toFixed(2) : v < 0.1 ? (v * 100).toFixed(1) : Math.round(v * 100)}%`;
  const line = (what: 'weights' | 'mults', name: string) => {
    const all = total(b, what);
    let at = 0;
    return (
      <g transform={`translate(0 ${what === 'weights' ? 0 : 62})`}>
        <text x={0} y={12}>
          {name}: {whole(all)} in block {index + 1}, dials {percent(share(b, what))}
        </text>
        {STEPS.map(([k, label]) => {
          const w = (b.cost[k][what] / all) * 680;
          const x = at;
          at += w;
          return (
            w > 0 && (
              <g key={k}>
                <rect x={x} y={20} width={Math.max(1.5, w - 1.5)} height={26} fill={k === 'dials' ? 'var(--share)' : 'var(--sunk)'} stroke={k === 'dials' ? 'none' : 'var(--control)'} strokeWidth={0.75} />
                {w > 48 && (
                  <text x={x + w / 2} y={37} textAnchor="middle" className={k === 'dials' ? 'm3-on-share' : undefined}>
                    {label}
                  </text>
                )}
              </g>
            )
          );
        })}
      </g>
    );
  };
  return (
    <>
      <svg className="m3-runs" viewBox="0 0 682 112" width={682} height={112} role="img" aria-label={`In block ${index + 1} the dials are ${percent(share(b, 'weights'))} of the weights and ${percent(share(b, 'mults'))} of the multiplications`}>
        {line('weights', 'Weights')}
        {line('mults', 'Multiplications')}
      </svg>
      <table className="m3-sum m3-costs">
        <thead>
          <tr>
            <th scope="col">Block</th>
            {blocks.map((_, i) => (
              <th key={i} scope="col" data-now={i === index || undefined}>
                {i + 1}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {(['weights', 'mults'] as const).map((w) => (
            <tr key={w}>
              <td>{w === 'weights' ? 'of the weights' : 'of the multiplications'}</td>
              {blocks.map((k, i) => (
                <td key={i} data-now={i === index || undefined}>
                  {k.squeeze ? percent(share(k, w)) : '–'}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        The dials work on averages: one number for each map. So their small layers run only once per photo, while the filters run at every one of the {whole(b.side ** 2)} spots. That is why dials are nearly free to calculate. They are not free to store: they hold many of the weights. To keep them small, the middle layer has about a
        quarter as many numbers as there are maps. Counted while PyTorch ran the block, without batch norm and bias.
      </p>
    </>
  );
}
function NoDials({ model, photo, index, swap, onSwap }: Experiment) {
  const { off, classes, probs } = photo.meta;
  const { names, kept } = model.meta;
  const mine = swap?.mode === 'open' ? swap : null;
  return (
    <>
      <div className="m3-hold">
        <Choice
          label="Dials"
          value={mine ? 'open' : 'none'}
          onChange={(v) => onSwap(v === 'none' ? null : { mode: 'open', block: index })}
          options={[
            { value: 'none', label: 'Working' },
            { value: 'open', label: 'Taken away' },
          ]}
        />
        {mine && <Range swap={mine} index={index} onSwap={onSwap} />}
      </div>
      <Verdict run={mine && off.open[mine.block]} classes={classes} probs={probs} names={names} lead={mine ? `${swapText(mine)}, so every map passes at full strength.` : 'Take the dials away to see what they do.'} />
      <Runs runs={off.open} labels={LABELS} best={classes[0]} before={probs[0]} name={names[classes[0]]} now={mine?.block ?? null} gapAt={[EVERY]} width={682} />
      <p className="nx-card-foot">
        Each bar is one real run without the dials of that block. A cross means another answer won, a dash means the block has no dials. Over all five photos the answer stayed the same in {kept.open[0]} of {kept.open[1]} runs. Without dials the maps are much stronger than the next layers expect. So this shows how much the trained network relies on
        its dials, not how good a network trained without them would be.
      </p>
    </>
  );
}

/* ---------------------------------------------------------------- the end */

export function TailCard({ model, photo, net, row, ...place }: Place & { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; net: Net; row: number }) {
  const { tail, tailCost, early, whole: all } = model.meta;
  const w = photo.meta.tail[row];
  const real = tailCost[1].mults;
  const bar = (name: string, v: number, note: string, y: number) => (
    <g transform={`translate(0 ${y})`}>
      <text x={0} y={11}>{name}</text>
      <rect x={0} y={17} width={Math.max(2, (v / all.mults) * 250)} height={16} className={v === real ? 'm3-is-hard' : 'm3-is-relu'} />
      <text x={0} y={48}>
        {million(v)} million, {note}
      </text>
    </g>
  );
  return (
    <Card {...place} w={690} title={`The lean end: number ${tail[row]} of 1,024`} foot={`The 576 last maps are averaged first. Only then does a wide layer make 1,024 numbers from them, so it runs once and not at 49 spots. MobileNet V2 has its widest layer before the average.`}>
      <div className="m3-tail">
        <div>
          <WhyTable w={w} of={576} unit="Map" value="Average" end="Sum" />
          <p className="m3-eq">
            Hardswish({num(w.score, 3)}) = <b>{num(net.tail[row], 3)}</b>
          </p>
        </div>
        <div>
          <h3>Multiplications of this wide layer</h3>
          <svg className="m3-runs" viewBox="0 0 270 200" width={270} height={200} role="img" aria-label={`After the average ${million(real)} million multiplications, before it ${million(early.mults)} million, the whole network ${million(all.mults)} million`}>
            {bar('After the average, as here', real, '1 spot', 0)}
            {bar('Before the average', early.mults, '49 spots', 68)}
            {bar('The whole real network', all.mults, 'all layers', 136)}
          </svg>
        </div>
      </div>
    </Card>
  );
}
