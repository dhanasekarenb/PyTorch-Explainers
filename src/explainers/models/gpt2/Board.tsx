import { useEffect, useRef, useState, type ReactNode } from 'react';
import { At, Stage, Wires, ribbon } from '../../net';
import { pct, reducedMotion } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { Defs, Mini, PanelParts, PanelWires, Title, geo, mark, range } from './panel';

/** Board of a text model with one lane, in design pixels. */
export const W = 1440;
export const H = 740;
const TOP = 100;
const TALL = 560;
const LEFT = 138;
const RIGHT = 1192;
const LIST = { x: 1244, w: 188, y: 102, pitch: 27 };

export interface Answer {
  name: string;
  p: number;
  /** Spoken and shown on hover. */
  hint?: string;
  /** Marks a piece the page can go on with. */
  open?: boolean;
  chosen?: boolean;
  onPick?: () => void;
}
export interface LensRow {
  block: number;
  name: string;
  p: number;
}
export interface TextBoardProps<Z extends string> {
  label: string;
  layers: number;
  /** Shares of every block and head, slots × slots. They must keep their identity while nothing changes. */
  full: Float32Array[][];
  /** The open head, rows × rows. */
  share: Float32Array;
  names: string[];
  slots: number;
  block: number;
  head: number;
  masked?: boolean;
  /** Width of the open block. */
  wide?: number;
  attentionTitle?: string;
  headNote?: string;
  mlpTitle?: string;
  /** The row the answer is read from. */
  read: number;
  /** Look of a token on the left. */
  tokenState?: (i: number) => string | undefined;
  answersTitle: string;
  answers: Answer[];
  rest?: string;
  lensTitle?: string;
  lens?: LensRow[];
  /** The list under the answers is a ranking, not one row per block. */
  lensRanks?: boolean;
  zoom: Z | null;
  pair: CellAt;
  onZoom: (z: Z | null) => void;
  onToken: (i: number) => void;
  onBlock: (b: number, h?: number) => void;
  onHead: (h: number) => void;
  onPair: (c: CellAt) => void;
  /** Under the network, on the left. */
  below?: ReactNode;
  children?: ReactNode;
}
type Part = 'embed' | 'attention' | 'mlp' | 'next' | 'lens';

/** Where every block starts. When another one opens, all of them glide there, and the lines with them. */
export function useOpen(block: number): number {
  const [at, setAt] = useState(block);
  const last = useRef(at);
  last.current = at;
  useEffect(() => {
    const from = last.current;
    if (from === block) return;
    if (reducedMotion()) {
      setAt(block);
      return;
    }
    const start = performance.now();
    let id = 0;
    const tick = (t: number) => {
      const p = Math.min(1, Math.max(0, (t - start) / 420));
      setAt(p < 1 ? from + (block - from) * (1 - (1 - p) ** 4) : block);
      if (p < 1) id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [block]);
  return at;
}

export function TextBoard<Z extends string>(b: TextBoardProps<Z | Part>) {
  const wide = b.wide ?? 700;
  const heads = b.full[0].length;
  const thin = (RIGHT - LEFT - wide) / (b.layers - 1);
  const at = useOpen(b.block);
  const [over, setOver] = useState<CellAt | null>(null);
  const [near, setNear] = useState<number | null>(null);
  // Where the board is wider than the screen, bring the block that was opened into view. Cards do this themselves.
  const view = `${b.block} ${b.zoom} ${thin}`;
  const seen = useRef(view);
  useEffect(() => {
    if (seen.current === view) return;
    seen.current = view;
    const stage = document.querySelector('.nx-stage');
    if (b.zoom || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: (LEFT + b.block * thin + 40) * (stage.scrollWidth / W), behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [view]);
  const t = b.names.length;
  const rows = range(t);
  // A text that got shorter must not leave a lit row behind.
  const q = near !== null && near < t ? near : over && over.q < t ? over.q : undefined;
  const k = near !== null ? undefined : over && over.k < t ? over.k : undefined;
  const busy = q !== undefined;
  const pitch = Math.min(36, TALL / b.slots);
  const bar = Math.min(12, pitch - 10);
  const tall = Math.min(24, pitch - 5);
  const y = (i: number) => TOP + (i + 0.5) * pitch;
  const open = LEFT + at * thin;
  const xOf = (i: number) => LEFT + i * thin + (i > at ? (Math.min(1, i - at) * (wide - thin)) : 0);
  const g = geo(open + 54, TOP - 14, wide - 208, TALL + 28, b.slots, b.slots);
  const end = g.x + g.w;
  const fade = (...keep: Part[]) => b.zoom !== null && !(keep as string[]).includes(b.zoom);
  const lit = (i: number) => !busy || i === q || i === k;
  const st = (i: number) => mark(busy, i === q);
  const size = Math.min(thin - 5, (TALL - 8) / heads - 4, 30);
  const step = (TALL - 6) / heads;
  const share = b.share;
  const bars = (x: number, w: number, h: number, cls: string, on: (i: number) => boolean, ...parts: Part[]) =>
    rows.map((i) => <At key={`${cls}${Math.round(x - open)}-${i}`} x={x} y={y(i) - h / 2} w={w} h={h} className={`tf-bar tf-bar--${cls}`} dim={fade(...parts) || !on(i)} />);
  return (
    <Stage width={W} height={H} label={b.label} onBack={() => b.onZoom(null)}>
      <Wires width={W} height={H}>
        <Defs />
        <g className="tf-g" data-dim={fade() || undefined}>
          {rows.map((i) => (
            <g key={i}>
              <rect className="tf-band" data-state={st(i)} x={118} y={y(i) - bar / 2} width={open - 118} height={bar} fill="var(--tf-flow)" />
              <path className="tf-band" data-state={st(i)} fill="var(--tf-flow)" d={ribbon(open, y(i) - bar / 2, bar, open + 20, y(i) - tall / 2, tall)} />
              <rect className="tf-band" data-state={st(i)} x={end + 112} y={y(i) - bar / 2} width={RIGHT + 14 - end - 112} height={bar} fill="var(--tf-flow)" />
            </g>
          ))}
        </g>
        {/* Shortcuts: what comes in is added back after both halves. */}
        <path className="tf-residual" data-dim={fade('attention') || undefined} d={`M${open + 6} ${TOP}V${TOP - 21}q0 -6 6 -6H${end + 20}q6 0 6 6V${TOP}`} />
        <path className="tf-residual" data-dim={fade('mlp') || undefined} d={`M${end + 30} ${TOP}V${TOP - 21}q0 -6 6 -6H${end + 104}q6 0 6 6V${TOP}`} />
      </Wires>

      {/* The other blocks, thin: every head as a tiny picture */}
      {range(b.layers).map((i) => {
        const near = Math.abs(i - at);
        return (
          <At key={i} x={xOf(i)} y={TOP - 34} w={thin} h={TALL + 40} className="gp-thin" dim={fade()} hidden={near < 0.98} style={{ opacity: near < 1 ? 0 : undefined }}>
            {near >= 0.98 && (
              <>
                <button type="button" className="gp-thin-name" data-nav="" tabIndex={-1} aria-label={`Open block ${i + 1}`} title={`Open block ${i + 1}`} style={{ fontSize: thin < 18 ? 10 : 12 }} onClick={() => b.onBlock(i)}>
                  {i + 1}
                </button>
                {b.full[i].map((s, h) => (
                  <Mini key={h} share={s} rows={b.slots} cols={b.slots} upTo={t} w={size} h={size} x={(thin - size) / 2} y={34 + h * step + (step - size) / 2} label={`Block ${i + 1}, head ${h + 1}`} onOpen={() => b.onBlock(i, h)} />
                ))}
              </>
            )}
          </At>
        );
      })}

      {[3, 2, 1].map((s) => (
        <At key={s} x={g.x + s * 4} y={g.y + s * 4} w={g.w} h={g.h} className="tf-sheet gp-at" dim={fade('attention')} />
      ))}
      <At x={g.x} y={g.y} w={g.w} h={g.h} className="tf-sheet tf-sheet--front gp-at" dim={fade('attention')} />

      <Wires width={W} height={H} over>
        <PanelWires
          g={g}
          share={share}
          rows={t}
          cols={t}
          q={q}
          k={k ?? (near !== null ? near : undefined)}
          mixed={q ?? b.read}
          qIn={(i) => [open + 30, y(i) - tall / 3]}
          kIn={(i) => [open + 30, y(i)]}
          vIn={(i) => [open + 30, y(i) + tall / 3]}
          fan={tall / 3 - 0.5}
          out={(i) => [end + 22, y(i)]}
          dim={fade('attention')}
        />
        <g className="tf-g" data-dim={fade('mlp') || undefined}>
          {rows.map((i) => (
            <g key={i}>
              <path className="tf-band" data-state={st(i)} fill="var(--tf-p-soft)" d={ribbon(end + 30, y(i) - bar / 2, bar, end + 62, y(i) - tall / 2, tall)} />
              <path className="tf-band" data-state={st(i)} fill="url(#gp-back)" d={ribbon(end + 72, y(i) - tall / 2, tall, end + 104, y(i) - bar / 2, bar)} />
            </g>
          ))}
        </g>
        <g className="tf-g" data-dim={fade('next') || undefined}>
          {b.answers.map((a, i) => (
            <path key={i} fill="var(--tf-q)" opacity={0.4 + 0.6 * a.p} d={ribbon(RIGHT + 22, y(b.read) - bar / 2 + (i * bar) / b.answers.length, bar / b.answers.length, LIST.x - 2, LIST.y + (i + 0.5) * LIST.pitch - 1 - a.p * 7, 2 + a.p * 14)} />
          ))}
        </g>
      </Wires>

      {/* Headings */}
      <Title x={0} y={TOP - 48} w={118} name="Embedding" onClick={() => b.onToken(b.read)} active={b.zoom === 'embed'} dim={fade('embed')} />
      <At x={open} y={6} w={wide - 56} className="gp-block" dim={fade('attention', 'mlp')}>
        <button type="button" data-nav={b.block ? '' : undefined} tabIndex={-1} aria-label="Block before" disabled={!b.block} onClick={() => b.onBlock(b.block - 1)}>
          <Arrow d="M10 3L5 8l5 5" />
        </button>
        <b>
          Block {b.block + 1} of {b.layers}
        </b>
        <button type="button" data-nav={b.block < b.layers - 1 ? '' : undefined} tabIndex={-1} aria-label="Next block" disabled={b.block === b.layers - 1} onClick={() => b.onBlock(b.block + 1)}>
          <Arrow d="M6 3l5 5-5 5" />
        </button>
      </At>
      <Title x={g.x} y={40} w={g.w} name={b.attentionTitle ?? 'Masked self-attention'} active={b.zoom === 'attention'} onClick={() => b.onZoom(b.zoom === 'attention' ? null : 'attention')} dim={fade('attention')} />
      <Title x={end + 32} y={40} w={72} name={b.mlpTitle ?? 'MLP'} active={b.zoom === 'mlp'} onClick={() => b.onZoom(b.zoom === 'mlp' ? null : 'mlp')} dim={fade('mlp')} />
      <Title x={LIST.x} y={TOP - 48} w={LIST.w} name={b.answersTitle} active={b.zoom === 'next'} onClick={() => b.onZoom(b.zoom === 'next' ? null : 'next')} dim={fade('next')} />

      {/* Tokens */}
      {range(b.slots).map((i) =>
        i < t ? (
          <At key={i} x={2} y={y(i) - 11} dim={fade('embed') || !lit(i)} className="gp-at">
            <button
              type="button"
              className="tf-token gp-token"
              data-nav=""
              tabIndex={-1}
              data-now={i === b.read || undefined}
              data-state={b.tokenState?.(i)}
              aria-label={`Token ${i + 1}, ${b.names[i]}. Open its numbers`}
              onClick={() => b.onToken(i)}
              onPointerEnter={() => setNear(i)}
              onPointerLeave={() => setNear(null)}
              onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && setNear(i)}
              onBlur={() => setNear(null)}
            >
              {b.names[i]}
            </button>
          </At>
        ) : (
          <At key={i} x={58} y={y(i) - 1} w={46} h={2} className="tf-slot" dim={b.zoom !== null} />
        ),
      )}
      {bars(110, 8, bar, 'in', lit, 'embed')}
      {bars(open + 20, 10, tall, 'qkv', lit, 'attention')}
      <PanelParts
        g={g}
        name={`Block ${b.block + 1}`}
        share={share}
        full={b.full[b.block]}
        rowNames={b.names}
        colNames={b.names}
        head={b.head}
        masked={b.masked}
        q={q}
        k={k}
        pair={b.pair}
        dim={fade('attention')}
        note={b.headNote}
        onOver={setOver}
        onPair={b.onPair}
        onHead={b.onHead}
        onOpen={() => b.onZoom('attention')}
      />
      {bars(end + 22, 8, bar, 'p', (i) => !busy || i === q, 'attention', 'mlp')}
      {bars(end + 62, 10, tall, 'p', (i) => !busy || i === q, 'mlp')}
      {bars(end + 104, 8, bar, 'out', (i) => !busy || i === q, 'mlp')}
      {rows.map((i) => (
        <At key={i} x={RIGHT + 14} y={y(i) - bar / 2} w={8} h={bar} className="tf-bar tf-bar--out" dim={fade('next') || (busy && i !== q)} style={i === b.read ? undefined : { filter: 'opacity(0.35)' }} />
      ))}

      {/* The answer */}
      {b.answers.map((a, i) => (
        <At key={i} x={LIST.x} y={LIST.y + i * LIST.pitch + 2} w={LIST.w} className="gp-prob" dim={fade('next')}>
          <button type="button" data-nav="" tabIndex={-1} data-best={a.chosen || undefined} data-open={a.open || undefined} aria-label={`${a.name}, ${pct(a.p)}. ${a.hint ?? 'Open the sum'}`} title={a.hint} onClick={a.onPick ?? (() => b.onZoom('next'))}>
            <b>{a.name}</b>
            <span>
              <i style={{ transform: `scaleX(${Math.max(0.005, a.p)})` }} />
            </span>
            <small>{a.p === 0 ? '0%' : a.p < 0.001 ? '<0.1%' : pct(a.p)}</small>
          </button>
        </At>
      ))}
      {b.rest && (
        <At x={LIST.x} y={LIST.y + b.answers.length * LIST.pitch + 3} w={LIST.w} className="gp-rest" dim={fade('next')}>
          {b.rest}
        </At>
      )}
      {b.lens && (
        <>
          <Title x={LIST.x - 14} y={LIST.y + 10 * LIST.pitch + 40} w={LIST.w + 18} name={b.lensTitle ?? 'Best guess after each block'} active={b.zoom === 'lens'} onClick={() => b.onZoom(b.zoom === 'lens' ? null : 'lens')} dim={fade('lens')} />
          <At x={LIST.x} y={LIST.y + 10 * LIST.pitch + 68} w={LIST.w} className="gp-lens" dim={fade('lens')}>
            {b.lens.map((l) => (
              <div key={l.block} data-on={(!b.lensRanks && l.block === b.block) || undefined}>
                <small>{l.block + 1}</small>
                <b>{l.name}</b>
                <span>
                  <i style={{ transform: `scaleX(${Math.max(0.005, l.p)})` }} />
                </span>
              </div>
            ))}
          </At>
        </>
      )}
      {b.below}
      {b.children}
    </Stage>
  );
}

export const Arrow = ({ d }: { d: string }) => (
  <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
    <path d={d} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

/** The whole text as pieces. The next one is being chosen. */
export function Pieces({ x = 8, y = 692, w = 1180, names, from, more, dim, state, can, onPick, label }: { x?: number; y?: number; w?: number; names: string[]; /** The first piece the model wrote. */ from: number; more: number; dim?: boolean; state?: (i: number) => string | undefined; /** Which pieces can be pressed. By default the ones the model wrote. */ can?: (i: number) => string | undefined; onPick?: (i: number) => void; label: string }) {
  return (
    <At x={x} y={y} w={w} dim={dim} className="gp-pieces">
      <span>{label}</span>
      {names.map((n, i) =>
        onPick && (can ? can(i) : i >= from) ? (
          <button key={i} type="button" data-nav="" tabIndex={-1} data-new={can ? undefined : ''} data-state={state?.(i)} aria-label={can ? can(i) : `${n}. Go to the step that chose it`} onClick={() => onPick(i)}>
            {n}
          </button>
        ) : (
          <i key={i} data-state={state?.(i)}>
            {n}
          </i>
        ),
      )}
      {range(more).map((i) => (
        <em key={i} data-next={i === 0 || undefined}>
          {i === 0 ? '?' : ''}
        </em>
      ))}
    </At>
  );
}
