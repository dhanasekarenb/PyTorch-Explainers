import { useState, type ReactNode } from 'react';
import { At, Stage, Wires, ribbon } from '../../net';
import { pct } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { Arrow, useOpen, type Answer } from '../gpt2/Board';
import { Defs, Mini, PanelParts, PanelWires, Title, geo, mark, range } from '../gpt2/panel';
import { letter, type Route } from './run';

export const W = 1440;
export const H = 776;
const TOP = 112;
const TALL = 602;
const LEFT = 62;
const RIGHT = 1186;
const THIN = 84;
const LIST = { x: 1240, w: 190, y: 112, pitch: 27 };
const COL = 24;
export type Zoom = 'attention' | 'router' | 'mix' | 'next' | 'who' | 'balance' | 'closed' | null;
export const tone = (e: number) => `var(--me-${e + 1})`;

export function Net({ layers, experts, letters, reads, at, block, head, full, share, pair, routes, load, known, answers, zoom, onZoom, onAt, onBlock, onHead, onPair, children }: {
  layers: number;
  experts: number;
  letters: string[];
  /** The letter that really comes next, under the list. */
  reads: ReactNode;
  /** The place that is read. */
  at: number;
  block: number;
  head: number;
  full: Float32Array[][];
  share: Float32Array;
  pair: CellAt;
  routes: Route[][];
  /** Share of all places in held-out text, for the open block. */
  load: number[];
  /** Letters that mostly go to each expert of the open block. */
  known: string[][];
  answers: Answer[];
  zoom: Zoom;
  onZoom: (z: Zoom) => void;
  onAt: (i: number) => void;
  onBlock: (b: number, h?: number) => void;
  onHead: (h: number) => void;
  onPair: (c: CellAt) => void;
  children?: ReactNode;
}) {
  const wide = RIGHT - LEFT - (layers - 1) * THIN;
  const now = useOpen(block);
  const [over, setOver] = useState<CellAt | null>(null);
  const [near, setNear] = useState<number | null>(null);
  const [expert, setExpert] = useState<number | null>(null);
  const n = letters.length;
  const pitch = TALL / n;
  const y = (i: number) => TOP + (i + 0.5) * pitch;
  const [bar, tall] = [10, 17];
  const open = LEFT + now * THIN;
  const xOf = (i: number) => LEFT + i * THIN + (i > now ? Math.min(1, i - now) * (wide - THIN) : 0);
  const g = geo(open + 46, TOP - 14, 268, TALL + 28, n, n, 0, 0.3);
  const end = g.x + g.w;
  const rx = end + 70;
  const bx = rx + experts * COL + 96;
  const bw = 126;
  const bh = (TALL - 3 * 18) / experts;
  const by = (e: number) => TOP + e * (bh + 18);
  const ox = bx + bw + 98;
  const fade = (...keep: Zoom[]) => zoom !== null && !keep.includes(zoom);
  const q = near ?? over?.q;
  const mine = routes[block];
  const lit = (i: number) => (expert !== null ? mine[i].who.includes(expert) : q === undefined || i === q || (near === null && i === over?.k));
  const goes = (i: number) => (expert !== null ? mine[i].who.includes(expert) : q === undefined || i === q);
  const busy = q !== undefined || expert !== null;
  // Where each letter's band meets a box: in reading order, without gaps.
  const slot = range(experts).map((e) => range(n).filter((i) => mine[i].who.includes(e)));
  const door = (e: number, i: number) => {
    const k = slot[e].indexOf(i);
    const step = Math.min(7, (bh - 16) / Math.max(1, slot[e].length));
    return by(e) + bh / 2 + (k - (slot[e].length - 1) / 2) * step;
  };
  const enter = (i: number) => ({ onPointerEnter: () => setNear(i), onPointerLeave: () => setNear(null) });
  const bars = (x: number, w: number, h: number, cls: string, on: (i: number) => boolean, ...keep: Zoom[]) =>
    range(n).map((i) => <At key={`${cls}${Math.round(x - open)}-${i}`} x={x} y={y(i) - h / 2} w={w} h={h} className={`tf-bar tf-bar--${cls}`} dim={fade(...keep) || !on(i)} />);

  return (
    <Stage width={W} height={H} label="Mixture of experts: letters on the left, 4 blocks with a router and 4 experts each, the next letter on the right" onBack={() => onZoom(null)}>
      <Wires width={W} height={H}>
        <Defs />
        <g className="tf-g" data-dim={fade() || undefined}>
          {range(n).map((i) => (
            <g key={i}>
              <rect className="tf-band" data-state={mark(busy, lit(i))} x={52} y={y(i) - bar / 2} width={open - 52} height={bar} fill="var(--tf-flow)" />
              <path className="tf-band" data-state={mark(busy, lit(i))} fill="var(--tf-flow)" d={ribbon(open, y(i) - bar / 2, bar, open + 16, y(i) - tall / 2, tall)} />
              <rect className="tf-band" data-state={mark(busy, goes(i))} x={ox + 8} y={y(i) - bar / 2} width={RIGHT + 10 - ox - 8} height={bar} fill="var(--tf-flow)" />
            </g>
          ))}
        </g>
        <g className="tf-g" data-dim={fade('router', 'mix') || undefined}>
          {range(n).map((i) => (
            <rect key={i} className="tf-band" data-state={mark(busy, goes(i))} x={end + 26} y={y(i) - bar / 2} width={rx - end - 28} height={bar} fill="var(--tf-p-soft)" />
          ))}
        </g>
        <path className="tf-residual" data-dim={fade('attention') || undefined} d={`M${open + 6} ${TOP}V${TOP - 23}q0 -6 6 -6H${end + 16}q6 0 6 6V${TOP}`} />
        <path className="tf-residual" data-dim={fade('router', 'mix') || undefined} d={`M${end + 30} ${TOP}V${TOP - 23}q0 -6 6 -6H${ox - 4}q6 0 6 6V${TOP}`} />
      </Wires>

      {range(layers).map((b) => {
        const far = Math.abs(b - now);
        return (
          <At key={b} x={xOf(b)} y={TOP - 34} w={THIN} h={TALL + 40} className="gp-thin" dim={fade()} hidden={far < 0.98} style={{ opacity: far < 1 ? 0 : undefined }}>
            {far >= 0.98 && (
              <>
                <button type="button" className="gp-thin-name" data-nav="" tabIndex={-1} aria-label={`Open block ${b + 1}`} onClick={() => onBlock(b)}>
                  {b + 1}
                </button>
                {full[b].map((s, h) => (
                  <Mini key={h} share={s} rows={n} cols={n} upTo={n} w={26} h={26} x={3} y={34 + ((h + 0.5) * TALL) / full[b].length - 13} label={`Block ${b + 1}, head ${h + 1}`} onOpen={() => onBlock(b, h)} />
                ))}
                <svg className="me-thin" width={46} height={TALL} style={{ left: 35, top: 34 }} aria-hidden="true">
                  {range(n).map((i) => routes[b][i].who.map((e, j) => <circle key={e} cx={6 + e * 11} cy={(i + 0.5) * pitch} r={1.5 + 3.5 * Math.sqrt(routes[b][i].weight[j])} fill={tone(e)} opacity={busy && !goes(i) ? 0.2 : 1} />))}
                </svg>
              </>
            )}
          </At>
        );
      })}

      {[2, 1].map((s) => (
        <At key={s} x={g.x + s * 4} y={g.y + s * 4} w={g.w} h={g.h} className="tf-sheet gp-at" dim={fade('attention')} />
      ))}
      <At x={g.x} y={g.y} w={g.w} h={g.h} className="tf-sheet tf-sheet--front gp-at" dim={fade('attention')} />
      {range(experts).map((e) => (
        <At key={e} x={bx} y={by(e)} w={bw} h={bh} dim={fade('mix') || (expert !== null ? expert !== e : q !== undefined && !mine[q].who.includes(e))}>
          <button
            type="button"
            className="me-box"
            data-nav=""
            tabIndex={-1}
            style={{ borderColor: tone(e) }}
            aria-label={`Expert ${e + 1}: ${slot[e].length} of these ${n} letters. Open what it gives`}
            onClick={() => onZoom('mix')}
            onPointerEnter={() => setExpert(e)}
            onPointerLeave={() => setExpert(null)}
            onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && setExpert(e)}
            onBlur={() => setExpert(null)}
          >
            <b style={{ background: tone(e) }}>Expert {e + 1}</b>
            <span>{slot[e].length} letters here</span>
            <small>
              often first for
              <br />
              {known[e].length ? known[e].join(' ') : 'no letter'}
            </small>
          </button>
        </At>
      ))}

      <Wires width={W} height={H} over>
        <PanelWires g={g} share={share} rows={n} cols={n} q={q} k={over?.k ?? near ?? undefined} mixed={q ?? at} qIn={(i) => [open + 26, y(i) - tall / 3]} kIn={(i) => [open + 26, y(i)]} vIn={(i) => [open + 26, y(i) + tall / 3]} fan={tall / 3 - 0.5} out={(i) => [end + 18, y(i)]} dim={fade('attention')} />
        <g className="tf-g" data-dim={fade('router', 'mix') || undefined}>
          {range(n).map((i) =>
            mine[i].who.map((e, j) => {
              const thick = 1 + 8 * mine[i].weight[j];
              const state = expert !== null ? mark(true, e === expert) : mark(busy, i === q);
              const x = rx + (e + 0.5) * COL;
              return (
                <g key={`${i}-${e}`}>
                  <path className="tf-band me-way" data-state={state} fill={tone(e)} d={ribbon(x, y(i) - thick / 4, thick / 2, bx, door(e, i) - thick / 4, thick / 2)} />
                  <path className="tf-band me-way" data-state={state} fill={tone(e)} d={ribbon(bx + bw, door(e, i) - thick / 4, thick / 2, ox, y(i) - thick / 2 + (j ? 2 : -2), thick)} />
                </g>
              );
            }),
          )}
          {range(n).map((i) => range(experts).map((e) => {
            const j = mine[i].who.indexOf(e);
            const on = expert !== null ? e === expert : goes(i);
            return j < 0 ? <circle key={`${i}-${e}`} cx={rx + (e + 0.5) * COL} cy={y(i)} r={1.6} fill="var(--line)" /> : <circle key={`${i}-${e}`} cx={rx + (e + 0.5) * COL} cy={y(i)} r={2 + 7 * Math.sqrt(mine[i].weight[j])} fill={tone(e)} stroke="var(--panel)" opacity={busy && !on ? 0.2 : 1} />;
          }))}
        </g>
        <g className="tf-g" data-dim={fade('next') || undefined}>
          {answers.map((a, i) => (
            <path key={i} fill="var(--tf-q)" opacity={0.4 + 0.6 * a.p} d={ribbon(RIGHT + 18, y(at) - bar / 2 + (i * bar) / answers.length, bar / answers.length, LIST.x - 2, LIST.y + (i + 0.5) * LIST.pitch - 1 - a.p * 7, 2 + a.p * 14)} />
          ))}
        </g>
      </Wires>

      <At x={open} y={6} w={ox - open} className="gp-block" dim={fade('attention', 'router', 'mix')}>
        <button type="button" data-nav={block ? '' : undefined} tabIndex={-1} aria-label="Block before" disabled={!block} onClick={() => onBlock(block - 1)}>
          <Arrow d="M10 3L5 8l5 5" />
        </button>
        <b>
          Block {block + 1} of {layers}
        </b>
        <button type="button" data-nav={block < layers - 1 ? '' : undefined} tabIndex={-1} aria-label="Next block" disabled={block === layers - 1} onClick={() => onBlock(block + 1)}>
          <Arrow d="M6 3l5 5-5 5" />
        </button>
      </At>
      <Title x={g.x} y={46} w={g.w} name="Masked self-attention" active={zoom === 'attention'} onClick={() => onZoom('attention')} dim={fade('attention')} />
      <Title x={rx - 20} y={46} w={experts * COL + 40} name="Router" active={zoom === 'router'} onClick={() => onZoom('router')} dim={fade('router')} />
      <Title x={bx - 10} y={46} w={bw + 20} name="Four experts" active={zoom === 'mix'} onClick={() => onZoom('mix')} dim={fade('mix')} />
      <Title x={LIST.x} y={TOP - 34} w={LIST.w} name="Next letter" active={zoom === 'next'} onClick={() => onZoom('next')} dim={fade('next')} />
      {range(experts).map((e) => (
        <At key={e} x={rx + e * COL} y={TOP - 25} w={COL} className="me-num" dim={fade('router', 'mix')} style={{ color: tone(e) }}>
          {e + 1}
        </At>
      ))}
      <PanelParts g={g} name={`Block ${block + 1}`} share={share} full={full[block]} rowNames={letters.map(letter)} colNames={letters.map(letter)} head={head} masked open={0} q={near === null ? over?.q : near} k={near === null ? over?.k : undefined} pair={pair} dim={fade('attention')} onOver={setOver} onPair={onPair} onHead={onHead} onOpen={() => onZoom('attention')} />
      <At x={g.x + 14} y={g.y + g.h - 84} w={g.w - 28} dim={fade('attention')} className="me-heads">
        {full[block].map((s, h) => (
          <Mini key={h} share={s} rows={n} cols={n} upTo={n} w={46} h={46} x={8 + h * 58} y={0} label={`Block ${block + 1}, head ${h + 1}`} active={h === head} onOpen={() => onHead(h)} />
        ))}
        <span>
          Head <b>{head + 1}</b> of {full[block].length}
        </span>
      </At>

      {letters.map((c, i) => (
        <At key={i} x={4} y={y(i) - 10} dim={zoom !== null || !lit(i)} className="gp-at">
          <button type="button" className="tf-token me-token" data-nav="" tabIndex={-1} data-now={i === at || undefined} aria-label={`Letter ${i + 1}, ${c === ' ' ? 'space' : c}. Read from here`} onClick={() => onAt(i)} onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && setNear(i)} onBlur={() => setNear(null)} {...enter(i)}>
            {letter(c)}
          </button>
        </At>
      ))}
      {bars(44, 8, bar, 'in', lit)}
      {bars(open + 16, 10, tall, 'qkv', lit, 'attention')}
      {bars(end + 18, 8, bar, 'p', goes, 'attention', 'router')}
      {bars(ox, 8, bar, 'out', goes, 'mix')}
      {range(n).map((i) => (
        <At key={i} x={RIGHT + 10} y={y(i) - bar / 2} w={8} h={bar} className="tf-bar tf-bar--out" dim={fade('next') || !goes(i)} style={i === at ? undefined : { filter: 'opacity(0.35)' }} />
      ))}

      {answers.map((a, i) => (
        <At key={i} x={LIST.x} y={LIST.y + i * LIST.pitch + 2} w={LIST.w} className="gp-prob me-prob" dim={fade('next')}>
          <button type="button" data-nav="" tabIndex={-1} data-best={a.chosen || undefined} aria-label={`${a.name}, ${pct(a.p)}. ${a.hint ?? ''} Open the sum`} title={a.hint} onClick={() => onZoom('next')}>
            <b>{a.name}</b>
            <span>
              <i style={{ transform: `scaleX(${Math.max(0.005, a.p)})` }} />
            </span>
            <small>{a.p < 0.001 ? '<0.1%' : pct(a.p)}</small>
          </button>
        </At>
      ))}
      <At x={LIST.x - 8} y={LIST.y + 8 * LIST.pitch + 6} w={LIST.w + 14} className="gp-rest" dim={fade('next')}>
        {reads}
      </At>
      <Title x={LIST.x - 14} y={LIST.y + 8 * LIST.pitch + 96} w={LIST.w + 18} name="Who does how much" active={zoom === 'balance'} onClick={() => onZoom('balance')} dim={fade('balance')} />
      <At x={LIST.x} y={LIST.y + 8 * LIST.pitch + 128} w={LIST.w} className="me-load" dim={fade('balance')}>
        {load.map((v, e) => (
          <div key={e}>
            <b>Expert {e + 1}</b>
            <span>
              <i style={{ transform: `scaleX(${v})`, background: tone(e) }} />
              <u />
            </span>
            <small>{pct(v)}</small>
          </div>
        ))}
        <p className="gp-small">Block {block + 1}, on the text it never trained on. The line marks an even 25%.</p>
      </At>
      {children}
    </Stage>
  );
}
