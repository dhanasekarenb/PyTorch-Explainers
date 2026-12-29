import { useState, type ReactNode } from 'react';
import { At, Neuron, Stage, Wires, curve, ribbon } from '../../net';
import { colorOf, css, maxAbs, num, pct, useTheme } from '../../ui';
import { Defs, Title, range } from '../gpt2/panel';
import type { Pack } from '../../engine/pack';
import { relu, type Guess, type Meta } from './run';

export const W = 1440;
export const H = 740;
const ROW = [104, 228, 356, 484, 612];
const IN = { x: 8, w: 178 };
const TABLE = { x: 214, w: 150 };
const VEC = { x: 430, w: 160, h: 22 };
const PRO = { x: 712, y: 96, pitch: 44, size: 26 };
const TOP = { x: 912, y: 84, pitch: 20 };
const L1 = { x: 1032, y: 84, pitch: 17.6 };
const L2 = { x: 1140, y: 98, pitch: 34 };
const OUT = { x: 1236, y: 350 };
const DOT = 13;
export type Zoom = 'lookup' | 'numbers' | 'pair' | 'node' | 'answer' | 'result' | 'off' | 'best' | null;
export const tone = (i: number) => `var(--dr-${i + 1})`;
export interface Node {
  layer: 1 | 2;
  i: number;
}

/** The largest contributions between two columns: [from, to, value]. */
function strongest(x: Float32Array, w: Float32Array, outs: number, live: Float32Array, count: number): Array<[number, number, number]> {
  const list: Array<[number, number, number]> = [];
  for (let o = 0; o < outs; o++) if (live[o] > 0) for (let i = 0; i < x.length; i++) if (x[i]) list.push([i, o, x[i] * w[o * x.length + i]]);
  return list.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2])).slice(0, count);
}

export function Net({ model, g, person, film, facts, zoom, pair, node, gave, onInput, onPair, onNode, onZoom, children }: {
  model: Pack<Meta>;
  g: Guess;
  person: number;
  film: number;
  /** What each input says, in words. */
  facts: ReactNode[];
  zoom: Zoom;
  pair: number;
  node: Node;
  gave: ReactNode;
  onInput: (i: number) => void;
  onPair: (i: number) => void;
  onNode: (n: Node) => void;
  onZoom: (z: Zoom) => void;
  children?: ReactNode;
}) {
  const m = model.meta;
  const { dark } = useTheme();
  const [over, setOver] = useState<{ kind: 'in' | 'pair' | 'top' | 'l1' | 'l2'; i: number } | null>(null);
  const fade = (...keep: Zoom[]) => zoom !== null && !keep.includes(zoom);
  const color = (v: number, limit: number) => css(colorOf(Math.max(-1, Math.min(1, v / limit)), 'signed', dark));
  const vecLimit = Math.max(...g.vectors.map((v) => maxAbs(v)));
  const proLimit = maxAbs(g.products) || 1;
  // The second network reads the numbers first; on the board the products stand above them.
  const topY = (i: number) => TOP.y + (i >= m.dim ? i - m.dim : i + m.pairs.length + 0.8) * TOP.pitch + 7;
  const l1Y = (i: number) => L1.y + i * L1.pitch + 7;
  const l2Y = (i: number) => L2.y + i * L2.pitch + 7;
  const proY = (i: number) => PRO.y + (i + 0.5) * PRO.pitch;
  const [a1, a2] = [relu(g.h1), relu(g.h2)];
  const [w1, w2, w3] = [model.get('t1w').data, model.get('t2w').data, model.get('t3w').data];
  const lines = [
    { list: strongest(g.top, w1, m.wide, a1, 130), x1: TOP.x + DOT, x2: L1.x, y1: topY, y2: l1Y, from: 'top', to: 'l1' },
    { list: strongest(a1, w2, m.mid, a2, 90), x1: L1.x + DOT, x2: L2.x, y1: l1Y, y2: l2Y, from: 'l1', to: 'l2' },
    { list: strongest(a2, w3, 1, new Float32Array([1]), 16), x1: L2.x + DOT, x2: OUT.x, y1: l2Y, y2: () => OUT.y, from: 'l2', to: '' },
  ] as const;
  const inOn = (i: number) => !over || (over.kind === 'in' ? over.i === i : over.kind === 'pair' ? m.pairs[over.i].includes(i) : true);
  const pairOn = (i: number) => !over || (over.kind === 'in' ? m.pairs[i].includes(over.i) : over.kind === 'pair' ? over.i === i : true);
  const tables = [
    { name: 'person', rows: m.people.length, pick: [person], h: 66 },
    { name: 'film', rows: m.films.length, pick: [film], h: 104 },
    { name: 'genre', rows: m.genres.length, pick: m.films[film].genres, h: 88 },
    { name: 'decade', rows: m.decades.length, pick: [m.films[film].decade], h: 66 },
  ];
  const tall = 104;
  const col = (x: number, data: Float32Array, y: (i: number) => number, limit: number) => data.map((_, i) => i) && range(data.length).map((i) => <circle key={i} cx={x} cy={y(i)} r={2.6} fill={color(data[i], limit)} stroke="var(--control)" strokeWidth={0.4} />);
  const spread = (n: number) => (i: number) => ROW[4] - tall / 2 + ((i + 0.5) * tall) / n;
  const low = relu(g.low);
  const [bw1, bw2] = [model.get('b1w').data, model.get('b2w').data];
  const dot = (kind: 'top' | 'l1' | 'l2', i: number, x: number, y: number, v: number, limit: number, label: string, open?: () => void, size = DOT) => (
    <At key={`${kind}${i}`} x={x} y={y - size / 2} dim={fade(...(kind === 'top' ? (['pair', 'node'] as Zoom[]) : (['node', 'answer'] as Zoom[])))}>
      <button type="button" className="dr-dot" data-nav={open && kind !== 'top' ? '' : undefined} tabIndex={-1} data-off={v === 0 || undefined} style={{ width: size, height: size, background: v === 0 ? undefined : color(v, limit) }} aria-label={label} title={label} onClick={open} onPointerEnter={() => setOver({ kind, i })} onPointerLeave={() => setOver(null)} />
    </At>
  );

  return (
    <Stage width={W} height={H} label="DLRM: tables on the left, products in the middle, the chance on the right" onBack={() => onZoom(null)}>
      <Wires width={W} height={H}>
        <Defs />
        {tables.map((t, i) =>
          t.pick.map((r) => {
            const y = ROW[i] - t.h / 2 + ((r + 0.5) * t.h) / t.rows;
            return (
              <g key={`${i}-${r}`} className="tf-g" data-dim={fade('lookup') || !inOn(i) || undefined}>
                <path d={curve(IN.x + IN.w, ROW[i], TABLE.x, y)} fill="none" stroke={tone(i)} strokeWidth={1.8} />
                <path d={ribbon(TABLE.x + TABLE.w, y - 1.5, 3, VEC.x, ROW[i] - VEC.h / 2, VEC.h)} fill={tone(i)} opacity={0.45} />
              </g>
            );
          }),
        )}
        <g className="tf-g" data-dim={fade('numbers') || !inOn(4) || undefined}>
          <path d={ribbon(IN.x + IN.w, ROW[4] - 40, 80, TABLE.x - 4, ROW[4] - tall / 2, tall)} fill={tone(4)} opacity={0.25} />
          {range(m.wide).map((o) => range(m.dense.length).map((i) => <path key={`${o}-${i}`} d={curve(TABLE.x, spread(5)(i), TABLE.x + 75, spread(m.wide)(o))} className="dr-weight" stroke={css(colorOf(Math.max(-1, Math.min(1, bw1[o * 5 + i])), 'weight', dark))} />))}
          {range(m.dim).map((o) => range(m.wide).map((i) => (low[i] ? <path key={`${o}-${i}`} d={curve(TABLE.x + 75, spread(m.wide)(i), TABLE.x + 150, spread(m.dim)(o))} className="dr-weight" stroke={css(colorOf(Math.max(-1, Math.min(1, bw2[o * m.wide + i] * 2)), 'weight', dark))} /> : null)))}
          {col(TABLE.x, g.ready, spread(5), 2)}
          {col(TABLE.x + 75, low, spread(m.wide), maxAbs(low) || 1)}
          {col(TABLE.x + 150, g.vectors[4], spread(m.dim), vecLimit)}
          <path d={ribbon(TABLE.x + 155, ROW[4] - tall / 2, tall, VEC.x, ROW[4] - VEC.h / 2, VEC.h)} fill={tone(4)} opacity={0.35} />
        </g>
        {m.pairs.map(([a, b], i) =>
          [a, b].map((v, k) => (
            <path key={`${i}-${k}`} className="tf-g dr-pairing" data-dim={fade('pair') || !pairOn(i) || undefined} d={curve(VEC.x + VEC.w, ROW[v], PRO.x, proY(i) + (k ? 5 : -5))} stroke={tone(v)} data-on={(over?.kind === 'pair' && over.i === i) || undefined} />
          )),
        )}
        {m.pairs.map((_, i) => (
          <path key={i} className="tf-g" data-dim={fade('pair', 'node') || !pairOn(i) || undefined} d={curve(PRO.x + 148, proY(i), TOP.x, topY(m.dim + i))} fill="none" stroke={color(g.products[i], proLimit)} strokeWidth={0.8 + (Math.abs(g.products[i]) / proLimit) * 4} />
        ))}
        <path className="tf-g" data-dim={fade('node', 'numbers') || !inOn(4) || undefined} d={ribbon(VEC.x + VEC.w, ROW[4] - VEC.h / 2, VEC.h, TOP.x - 6, topY(0) - 9, 16 * TOP.pitch)} fill={tone(4)} opacity={0.22} />
        {lines.map((l, li) => {
          const limit = Math.abs(l.list[0]?.[2] ?? 1);
          return (
            <g key={li} className="tf-g" data-dim={fade('node', 'answer') || undefined}>
              {l.list.map(([i, o, v]) => {
                const on = !over || (over.kind === l.from ? over.i === i : over.kind === l.to ? over.i === o : !['top', 'l1', 'l2'].includes(over.kind));
                return <path key={`${i}-${o}`} className="dr-line" data-off={!on || undefined} d={curve(l.x1, l.y1(i), l.x2, l.y2(o))} stroke={color(Math.sign(v), 1)} strokeWidth={0.4 + (Math.abs(v) / limit) * 3.4} />;
              })}
            </g>
          );
        })}
        <path className="tf-g" data-dim={fade('answer') || undefined} d={ribbon(OUT.x + 30, OUT.y - 6, 12, 1290, OUT.y - 14, 28)} fill="var(--tf-p-soft)" />
      </Wires>

      {[
        ['Tables', TABLE.x - 10, TABLE.w + 20, 'lookup'],
        ['Five vectors', VEC.x - 5, VEC.w + 10, 'lookup'],
        ['Ten products', PRO.x - 30, 190, 'pair'],
        ['Second network', TOP.x + 60, 170, 'node'],
      ].map(([name, x, w, z]) => (
        <Title key={name} x={x as number} y={14} w={w as number} name={name as string} active={zoom === z} dim={fade(z as Zoom)} onClick={() => onZoom(zoom === z ? null : (z as Zoom))} />
      ))}
      {m.inputs.map((name, i) => (
        <At key={name} x={IN.x} y={ROW[i] - (i === 4 ? 66 : 42)} w={IN.w} dim={fade(i === 4 ? 'numbers' : 'lookup') || !inOn(i)}>
          <button type="button" className="dr-input" data-nav="" tabIndex={-1} style={{ borderColor: tone(i), minHeight: i === 4 ? 132 : 84 }} onClick={() => onInput(i)} onPointerEnter={() => setOver({ kind: 'in', i })} onPointerLeave={() => setOver(null)}>
            <b>{name}</b>
            {facts[i]}
          </button>
        </At>
      ))}
      {tables.map((t, i) => (
        <div key={t.name}>
          <Neuron x={TABLE.x} y={ROW[i] - t.h / 2} size={TABLE.w} height={t.h} data={model.get(t.name).data} rows={t.rows} cols={m.dim} limit={vecLimit} label={`${m.inputs[i]} table: open`} dim={fade('lookup') || !inOn(i)} onOpen={() => onInput(i)} onOver={(o) => setOver(o ? { kind: 'in', i } : null)} />
          <At x={TABLE.x} y={ROW[i] + t.h / 2 + 2} w={TABLE.w} className="gp-small dr-mid" dim={fade('lookup')}>
            {t.rows === m.sizes[i] ? `${t.rows} rows` : `${t.rows} of ${m.sizes[i].toLocaleString('en')} rows`}
          </At>
        </div>
      ))}
      <At x={TABLE.x - 10} y={ROW[4] + tall / 2 + 4} w={TABLE.w + 20} className="tf-title" dim={fade('numbers')}>
        <button type="button" data-nav="" tabIndex={-1} data-active={zoom === 'numbers' || undefined} onClick={() => onInput(4)}>
          First network
        </button>
      </At>
      {g.vectors.map((v, i) => (
        <Neuron key={i} x={VEC.x} y={ROW[i] - VEC.h / 2} size={VEC.w} height={VEC.h} data={v} rows={1} cols={m.dim} limit={vecLimit} label={`Vector of ${m.inputs[i]}: 16 numbers`} active={zoom === 'pair' && m.pairs[pair].includes(i)} dim={fade('lookup', 'pair', 'numbers') || !inOn(i)} onOpen={() => onInput(i)} onOver={(o) => setOver(o ? { kind: 'in', i } : null)} />
      ))}
      {m.pairs.map(([a, b], i) => (
        <At key={i} x={PRO.x} y={proY(i) - 17} w={148} dim={fade('pair') || !pairOn(i)}>
          <button type="button" className="dr-pair" data-nav="" tabIndex={-1} data-active={(zoom === 'pair' && i === pair) || undefined} aria-label={`${m.inputs[a]} times ${m.inputs[b]}: ${num(g.products[i], 3)}. Open the sum`} onClick={() => onPair(i)} onPointerEnter={() => setOver({ kind: 'pair', i })} onPointerLeave={() => setOver(null)}>
            <i style={{ background: color(g.products[i], proLimit), width: PRO.size, height: PRO.size }} />
            <span>
              {m.inputs[a]} × {m.inputs[b]}
              <small>{num(g.products[i], 3)}</small>
            </span>
          </button>
        </At>
      ))}
      {range(g.top.length).map((i) => dot('top', i, TOP.x, topY(i), g.top[i], i < m.dim ? vecLimit : proLimit, i < m.dim ? `Number ${i + 1} of the numbers’ vector: ${num(g.top[i], 3)}` : `${m.inputs[m.pairs[i - m.dim][0]]} × ${m.inputs[m.pairs[i - m.dim][1]]}: ${num(g.top[i], 3)}`, i < m.dim ? () => onInput(4) : () => onPair(i - m.dim)))}
      {range(m.wide).map((i) => dot('l1', i, L1.x, l1Y(i), a1[i], maxAbs(a1) || 1, `First layer, neuron ${i + 1}: ${num(a1[i], 3)}`, () => onNode({ layer: 1, i })))}
      {range(m.mid).map((i) => dot('l2', i, L2.x, l2Y(i), a2[i], maxAbs(a2) || 1, `Second layer, neuron ${i + 1}: ${num(a2[i], 3)}`, () => onNode({ layer: 2, i })))}
      {zoom === 'node' && <At x={(node.layer === 1 ? L1.x : L2.x) - 4} y={(node.layer === 1 ? l1Y : l2Y)(node.i) - DOT / 2 - 4} w={DOT + 8} h={DOT + 8} className="dr-ring" />}
      {[
        ['26', TOP.x, topY(15) + 10],
        [String(m.wide), L1.x, l1Y(m.wide - 1) + 10],
        [String(m.mid), L2.x, l2Y(m.mid - 1) + 10],
      ].map(([t, x, y]) => (
        <At key={t} x={(x as number) - 20} y={y as number} w={DOT + 40} className="gp-small dr-mid" dim={fade('node')}>
          {t}
        </At>
      ))}
      <At x={OUT.x} y={OUT.y - 15} dim={fade('answer')}>
        <button type="button" className="dr-dot dr-dot--out" data-nav="" tabIndex={-1} style={{ background: color(g.score, 2.5) }} aria-label={`Score ${num(g.score)}. Open the sum`} onClick={() => onZoom('answer')} />
      </At>
      <Title x={1282} y={OUT.y - 86} w={150} name="Will they like it?" active={zoom === 'answer'} dim={fade('answer')} onClick={() => onZoom(zoom === 'answer' ? null : 'answer')} />
      <At x={1290} y={OUT.y - 44} w={142} className="dr-answer" dim={fade('answer')}>
        <strong>{pct(g.p)}</strong>
        <span className="dr-gauge">
          <i style={{ transform: `scaleX(${g.p})` }} />
        </span>
        <p>chance of 4 stars or more</p>
        <p>{gave}</p>
      </At>
      {children}
    </Stage>
  );
}
