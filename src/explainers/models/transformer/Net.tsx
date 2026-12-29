import { useEffect, useRef, useState, type ReactNode } from 'react';
import { At, Stage, Wires, ribbon } from '../../net';
import { pct, reducedMotion } from '../../ui';
import { Dots, type CellAt } from './Dots';
import type { Attention, Decoded, Encoded, Meta } from './engine';

/** The three attentions. */
export type Kind = 'enc' | 'self' | 'cross';
/** What a card can explain. The three attentions, plus the parts around them. */
export type Part = Kind | 'srcEmbed' | 'tgtEmbed' | 'encMlp' | 'decMlp' | 'output';
export const KIND: Record<Kind, string> = { enc: 'Self-attention', self: 'Masked self-attention', cross: 'Cross-attention' };

/* Board, in design pixels. The encoder is the upper lane, the decoder the lower one. */
export const W = 1440;
export const H = 802;
const TOP = { enc: 74, dec: 458 };
const TALL = 312;
const SMALL = 215;
const LARGE = 520;
const IN = { label: 4, embed: 98, qkv: 168, panel: 206 };
const RIGHT = 1080;
const AFTER = { in: 24, mid: 64, out: 106, end: 170 };
const PROB = { x: 1302, y: 382, pitch: 25 };
const SIDE = { x: 1096, w: 334, source: 62, answer: 196, pitch: 29 };
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** How far each attention is opened, 0 to 1. Moves over time, so parts and lines travel together. */
function useOpening(big: Kind): Record<Kind, number> {
  const goal = (k: Kind) => (k === big ? 1 : 0);
  const [now, setNow] = useState({ enc: goal('enc'), self: goal('self'), cross: goal('cross') });
  const last = useRef(now);
  last.current = now;
  useEffect(() => {
    const from = last.current;
    const to = { enc: goal('enc'), self: goal('self'), cross: goal('cross') };
    if (from.enc === to.enc && from.self === to.self && from.cross === to.cross) return;
    if (reducedMotion()) {
      setNow(to);
      return;
    }
    const start = performance.now();
    let id = 0;
    const tick = (t: number) => {
      const p = Math.min(1, Math.max(0, (t - start) / 460));
      const e = 1 - (1 - p) ** 4;
      setNow({ enc: lerp(from.enc, to.enc, e), self: lerp(from.self, to.self, e), cross: lerp(from.cross, to.cross, e) });
      if (p < 1) id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [big]);
  return now;
}

interface Panel {
  kind: Kind;
  x: number;
  y: number;
  w: number;
  open: number;
  mx: number;
  my: number;
  /** Places kept, and the size of one. */
  rowSlots: number;
  colSlots: number;
  rp: number;
  cp: number;
  outX: number;
}
const rowY = (p: Panel, i: number) => p.my + (i + 0.5) * p.rp;
const colX = (p: Panel, i: number) => p.mx + (i + 0.5) * p.cp;
const busK = (p: Panel, i: number) => p.y + 7 + i * 2.1;
const busV = (p: Panel, i: number) => p.y + 280 + i * 2.1;
/** Where the encoder's values come down, beside the cross-attention matrix. */
const dropV = (p: Panel, i: number) => p.mx + p.colSlots * p.cp + lerp(2, 16, p.open) + i * lerp(0.75, 2.1, p.open);

/** Marks a part for the arrow keys. A disabled button cannot take focus, so it is left out. */
const nav = (disabled: boolean) => (disabled ? undefined : '');

const Arrow = ({ d }: { d: string }) => (
  <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
    <path d={d} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);
function Pager({ x, y, name, label = name, value, count, onChange, dim }: { x: number; y: number; name: string; label?: string; value: number; count: number; onChange: (v: number) => void; dim?: boolean }) {
  return (
    <At x={x} y={y} className="tf-pager" dim={dim}>
      <span>
        {name} {value + 1} of {count}
      </span>
      <button type="button" data-nav={nav(value === 0)} tabIndex={-1} aria-label={`${label}: one back`} disabled={value === 0} onClick={() => onChange(value - 1)}>
        <Arrow d="M10 3L5 8l5 5" />
      </button>
      <button type="button" data-nav={nav(value === count - 1)} tabIndex={-1} aria-label={`${label}: next`} disabled={value === count - 1} onClick={() => onChange(value + 1)}>
        <Arrow d="M6 3l5 5-5 5" />
      </button>
    </At>
  );
}
function Title({ x, y, w, name, dim, onClick, active }: { x: number; y: number; w: number; name: string; dim?: boolean; onClick: () => void; active?: boolean }) {
  return (
    <At x={x} y={y} w={w} className="tf-title" dim={dim}>
      <button type="button" data-nav="" tabIndex={-1} data-active={active || undefined} onClick={onClick}>
        {name}
      </button>
    </At>
  );
}

/** What the pointer or the keyboard is on. */
type Over = { src: number } | { tgt: number } | ({ kind: Kind } & CellAt) | null;

export function Net({
  meta: m,
  enc,
  dec,
  answer,
  step,
  probs,
  block,
  heads,
  big,
  zoom,
  pairs,
  playing,
  onStep,
  onPlay,
  onForce,
  onBlock,
  onHead,
  onBig,
  onZoom,
  onToken,
  onPair,
  children,
}: {
  meta: Meta;
  enc: Encoded | null;
  dec: Decoded | null;
  /** The whole answer. The first `step` tokens are written; the next one is being chosen. */
  answer: number[];
  step: number;
  probs: Float32Array | null;
  block: { enc: number; dec: number };
  heads: Record<Kind, number>;
  /** The attention that is drawn large. */
  big: Kind;
  zoom: Part | null;
  pairs: Record<Kind, CellAt>;
  playing: boolean;
  onStep: (s: number) => void;
  onPlay: () => void;
  /** Write this token instead. */
  onForce: (token: number) => void;
  onBlock: (side: 'enc' | 'dec', b: number) => void;
  onHead: (k: Kind, h: number) => void;
  onBig: (k: Kind) => void;
  onZoom: (p: Part | null) => void;
  /** A token was opened. */
  onToken: (side: 'src' | 'tgt', i: number) => void;
  onPair: (k: Kind, p: CellAt) => void;
  /** The open card. */
  children: ReactNode;
}) {
  const open = useOpening(big);
  const [over, setOver] = useState<Over>(null);
  const n = enc?.ids.length ?? 0;
  const N = n || 7;
  const slots = m.maxTarget;
  const t = dec ? dec.ids.length : 0;
  const src = Array.from({ length: n }, (_, i) => i);
  const tgt = Array.from({ length: t }, (_, i) => i);
  const srcName = (i: number) => m.src[enc!.ids[i]];
  const readName = (i: number) => (dec!.ids[i] === m.edge ? 'start' : m.tgt[dec!.ids[i]]);
  const writtenName = (id: number) => (id === m.edge ? 'end' : m.tgt[id]);

  /* Places */
  const srcPitch = Math.min(38, TALL / N);
  const tgtPitch = TALL / slots;
  const srcY = (i: number) => TOP.enc + (i + 0.5) * srcPitch;
  const tgtY = (i: number) => TOP.dec + (i + 0.5) * tgtPitch;
  const panel = (kind: Kind): Panel => {
    const o = open[kind];
    const w = lerp(SMALL, LARGE, o);
    const x = kind === 'cross' ? RIGHT - w : IN.panel;
    const y = kind === 'enc' ? TOP.enc : TOP.dec;
    const box = lerp(144, 180, o);
    const rowSlots = kind === 'enc' ? N : slots;
    const colSlots = kind === 'self' ? slots : N;
    const most = lerp(17, 22, o);
    return { kind, x, y, w, open: o, mx: x + lerp(56, 152, o), my: y + 90, rowSlots, colSlots, rp: Math.min(most, box / rowSlots), cp: Math.min(most, box / colSlots), outX: x + lerp(206, 486, o) };
  };
  const P: Record<Kind, Panel> = { enc: panel('enc'), self: panel('self'), cross: panel('cross') };
  const encEnd = P.enc.x + P.enc.w;
  const selfEnd = P.self.x + P.self.w;
  const memX = encEnd + AFTER.end;

  /* What is lit */
  const lit = (k: Kind): Partial<CellAt> => {
    if (!over) return {};
    if ('kind' in over) {
      if (over.kind === k) return { q: over.q, k: over.k };
      if (k === 'enc') return over.kind === 'cross' ? { q: over.k } : {};
      return over.kind === 'enc' ? {} : { q: over.q };
    }
    if ('src' in over) return k === 'enc' ? { q: over.src, k: over.src } : k === 'cross' ? { k: over.src } : {};
    return k === 'enc' ? {} : k === 'self' ? { q: over.tgt, k: over.tgt } : { q: over.tgt };
  };
  const L = { enc: lit('enc'), self: lit('self'), cross: lit('cross') };
  const busy = over !== null;
  const st = (on: boolean) => (busy ? (on ? 'on' : 'off') : undefined);
  const srcLit = (i: number) => !busy || i === L.enc.q || i === L.enc.k || i === L.cross.k;
  const tgtLit = (i: number) => !busy || i === L.self.q || i === L.self.k || i === L.cross.q;
  const fade = (...keep: Part[]) => zoom !== null && !keep.includes(zoom);

  /** The attention shown: this block, this head. */
  const layer = (k: Kind): Attention | null => (k === 'enc' ? enc?.blocks[block.enc].self : dec?.blocks[block.dec][k]) ?? null;
  const share = (k: Kind) => {
    const a = layer(k);
    return a && a.attn.subarray(heads[k] * a.rows * a.cols, (heads[k] + 1) * a.rows * a.cols);
  };
  const S = { enc: share('enc'), self: share('self'), cross: share('cross') };

  // The row whose cross-attention is drawn over the source: the one pointed at, else the token being chosen.
  const focus = L.cross.q ?? t - 1;
  const cross = layer('cross');
  const look = src.map((k) => {
    let s = 0;
    for (let h = 0; h < m.nhead; h++) s += cross!.attn[(h * t + focus) * n + k];
    return s / m.nhead;
  });
  const most = look.indexOf(Math.max(...look));

  const open1 = (k: Kind) => (big === k ? onZoom(zoom === k ? null : k) : onBig(k));

  /* One attention panel: sheets for the other heads, labels, matrix */
  const drawPanel = (k: Kind) => {
    const p = P[k];
    const data = S[k];
    const rows = k === 'enc' ? n : t;
    const cols = k === 'self' ? t : n;
    const { q, k: c } = L[k];
    const rowName = k === 'enc' ? srcName : readName;
    const colName = k === 'self' ? readName : srcName;
    const dim = fade(k);
    const pair = pairs[k];
    let top = 0;
    if (data && q !== undefined) for (let i = 1; i < cols; i++) if (data[q * cols + i] > data[q * cols + top]) top = i;
    const picked = over && 'kind' in over && over.kind === k ? c : undefined;
    const hidden = k === 'self' && picked !== undefined && q !== undefined && picked > q;
    return (
      <div key={k}>
        <At x={p.mx} y={p.my} dim={dim}>
          {data ? (
            <Dots
              nav
              data={data}
              rows={rows}
              cols={cols}
              rowSlots={p.rowSlots}
              colSlots={p.colSlots}
              rowPitch={p.rp}
              colPitch={p.cp}
              masked={k === 'self'}
              row={q}
              col={c}
              pair={pair}
              label={`${KIND[k]}. Row ${rowName(pair.q)} takes ${pct(data[pair.q * cols + pair.k])} from ${colName(pair.k)}. Arrow keys pick a circle, Enter ${big === k ? 'opens the sum' : 'makes this attention large'}.`}
              onOver={(at) => setOver(at && { kind: k, ...at })}
              onPick={(at) => onPair(k, at)}
              onEnter={() => open1(k)}
            />
          ) : (
            <svg width={p.colSlots * p.cp} height={p.rowSlots * p.rp} aria-hidden="true">
              {Array.from({ length: p.colSlots * p.rowSlots }, (_, i) => (
                <circle key={i} cx={((i % p.colSlots) + 0.5) * p.cp} cy={(Math.floor(i / p.colSlots) + 0.5) * p.rp} r={1.6} className="tf-dot-empty" />
              ))}
            </svg>
          )}
        </At>
        {(k === 'enc' ? src : tgt).map((i) => (
          <At key={`r${i}`} x={p.mx - 58} y={rowY(p, i) - 7} w={55} h={14} className="tf-axis tf-axis--row" dim={dim || (busy && i !== q)}>
            <span>{rowName(i)}</span>
          </At>
        ))}
        {(k === 'self' ? tgt : src).map((i) => (
          <At key={`c${i}`} x={colX(p, i) - 7} y={p.y + 34} w={14} h={53} className="tf-axis tf-axis--col" dim={dim || (busy && c !== undefined && i !== c)}>
            <span>{colName(i)}</span>
          </At>
        ))}
        {p.open > 0.6 && (
          <>
            <At x={p.x + 10} y={p.my - 14} className="tf-name tf-name--q" dim={dim}>
              Query
            </At>
            <At x={p.x + (k === 'cross' ? 108 : 40)} y={p.y + (k === 'cross' ? 8 : 34)} className="tf-name tf-name--k" dim={dim}>
              Key
            </At>
            <At x={k === 'cross' ? dropV(p, n) + 4 : p.x + 40} y={k === 'cross' ? p.y + 60 : p.y + 263} className="tf-name tf-name--v" dim={dim}>
              Value
            </At>
            <At x={p.outX - 8} y={p.my - 20} className="tf-name tf-name--out" dim={dim}>
              Out
            </At>
          </>
        )}
        <Pager
          x={lerp(p.x + 46, p.x + 392, p.open)}
          y={lerp(p.y + 246, p.y + 8, p.open)}
          name="Head"
          label={`${KIND[k]}, head`}
          value={heads[k]}
          count={m.nhead}
          onChange={(h) => onHead(k, h)}
          dim={dim}
        />
        {p.open < 0.1 && (
          <At x={p.x + 46} y={p.y + 278} dim={dim} className="tf-enlarge">
            <button type="button" data-nav="" tabIndex={-1} aria-label={`Make ${KIND[k]} large`} onClick={() => onBig(k)}>
              Open large
            </button>
          </At>
        )}
        {data && p.open > 0.9 && q !== undefined && (
          <At x={p.x + 392} y={p.y + 262} w={122} className="tf-say" dim={dim}>
            {hidden ? (
              <>
                “{colName(picked)}” comes later: <b>hidden</b>
              </>
            ) : (
              <>
                “{rowName(q)}” takes {picked === undefined && 'most, '}
                <b>{pct(data[q * cols + (picked ?? top)])}</b>
                {picked === undefined && ','} from “{colName(picked ?? top)}”
              </>
            )}
          </At>
        )}
      </div>
    );
  };

  /* The lines of one attention panel */
  const panelWires = (k: Kind) => {
    const p = P[k];
    const data = S[k];
    const isCross = k === 'cross';
    const rowsOf = k === 'enc' ? src : tgt;
    const colsOf = k === 'self' ? tgt : src;
    const { q, k: c } = L[k];
    const cols = colsOf.length;
    // Whose values are shown being mixed: the row pointed at, else the newest row of the decoder.
    const mixed = q ?? (busy || k === 'enc' || !t ? undefined : t - 1);
    const yIn = k === 'enc' ? srcY : tgtY;
    const x0 = IN.qkv + 10;
    const bottom = p.my + p.rowSlots * p.rp;
    const right = p.mx + p.colSlots * p.cp;
    const qFrom = isCross ? selfEnd + AFTER.in + 8 : x0;
    return (
      <g key={k} className="tf-g" data-dim={fade(k) || undefined}>
        {/* Queries: into the rows */}
        {rowsOf.map((i) => (
          <g key={`q${i}`}>
            <path
              className="tf-band tf-band--fan"
              data-state={st(i === q)}
              fill="url(#tf-q)"
              d={isCross ? ribbon(qFrom, tgtY(i) - 6, 12, p.x, rowY(p, i) - 0.75, 1.5) : ribbon(qFrom, yIn(i) - 12, 7.5, p.x, rowY(p, i) - 0.75, 1.5)}
            />
            <path className="tf-line" stroke="var(--tf-q)" data-state={st(i === q)} d={`M${p.x} ${rowY(p, i)}H${p.mx}`} />
          </g>
        ))}
        {/* Keys: down into the columns. Values: to the mix. In cross-attention both come from the encoder above. */}
        {colsOf.map((i) =>
          isCross ? (
            <g key={`kv${i}`}>
              <path className="tf-line" stroke="var(--tf-k)" data-state={st(i === c)} d={`M${memX + 10} ${srcY(i) - 6}H${colX(p, i) - 10}q10 0 10 10V${p.my}`} />
              <path className="tf-line" stroke="var(--tf-v)" data-state={st(i === c)} d={`M${memX + 10} ${srcY(i) + 6}H${dropV(p, i) - 10}q10 0 10 10V${lerp(p.my, rowY(p, Math.max(0, rowsOf.length - 1)) - 10, p.open)}`} />
            </g>
          ) : (
            <g key={`kv${i}`}>
              <path className="tf-band tf-band--fan" data-state={st(i === c)} fill="url(#tf-k)" d={ribbon(x0, yIn(i) - 4, 7.5, p.x, busK(p, i) - 0.75, 1.5)} />
              <path className="tf-band tf-band--fan" data-state={st(i === c)} fill="url(#tf-v)" d={ribbon(x0, yIn(i) + 4, 7.5, p.x, busV(p, i) - 0.75, 1.5)} />
              <g opacity={p.open}>
                <path className="tf-line" stroke="var(--tf-k)" data-state={st(i === c)} d={`M${p.x} ${busK(p, i)}H${colX(p, i) - 6}q6 0 6 6V${p.my}`} />
              </g>
            </g>
          ),
        )}
        {/* The shares mix the values into Out */}
        <g opacity={p.open}>
          {!isCross && (
            <path
              className="tf-mix"
              d={`M${p.x} ${busV(p, 0) - 1}H${right + 10}C${right + 80} ${busV(p, 0)} ${p.outX - 70} ${p.my} ${p.outX} ${p.my}V${bottom}C${p.outX - 40} ${bottom} ${right + 130} ${busV(p, cols)} ${right + 10} ${busV(p, cols)}H${p.x}Z`}
            />
          )}
          {!isCross && <path className="tf-mix" d={ribbon(right + 2, p.my, bottom - p.my, p.outX, p.my, bottom - p.my)} />}
          {data &&
            mixed !== undefined &&
            colsOf.map((i) => {
              const s = data[mixed * cols + i];
              const y = rowY(p, mixed);
              return (
                <path
                  key={i}
                  fill="none"
                  stroke="var(--tf-v)"
                  opacity={0.8}
                  strokeWidth={Math.max(0.3, s * 9)}
                  d={isCross ? `M${dropV(p, i)} ${p.my - 10}V${y - 10}q0 10 10 10H${p.outX}` : `M${p.x} ${busV(p, i)}H${right + 10}C${right + 90} ${busV(p, i)} ${p.outX - 90} ${y} ${p.outX} ${y}`}
                />
              );
            })}
          {mixed !== undefined && <path className="tf-line" stroke="var(--tf-p)" data-state="on" d={`M${right} ${rowY(p, mixed)}H${p.outX}`} />}
          {rowsOf.map((i) => (
            <rect key={i} x={p.outX} y={rowY(p, i) - 1.5} width={12} height={3} fill="var(--tf-p-ink)" opacity={st(i === q) === 'off' ? 0.12 : 1} />
          ))}
        </g>
        {rowsOf.map((i) => (
          <path key={i} className="tf-band" data-state={st(i === q)} fill="url(#tf-up)" d={ribbon(lerp(p.x + p.w, p.outX + 12, p.open), rowY(p, i) - 0.75, 1.5, p.x + p.w + AFTER.in, yIn(i) - 6, 12)} />
        ))}
      </g>
    );
  };

  /* What follows an attention: the MLP and the way to the next block */
  const mlpWires = (end: number, rows: number[], y: (i: number) => number, on: (i: number) => boolean, part: Part, more: boolean) => (
    <g className="tf-g" data-dim={fade(part) || undefined}>
      {rows.map((i) => (
        <g key={i}>
          <path className="tf-band" data-state={st(on(i))} fill="var(--tf-p-soft)" d={ribbon(end + AFTER.in + 8, y(i) - 6, 12, end + AFTER.mid, y(i) - 12, 24)} />
          <path className="tf-band" data-state={st(on(i))} fill="url(#tf-back)" d={ribbon(end + AFTER.mid + 10, y(i) - 12, 24, end + AFTER.out, y(i) - 6, 12)} />
          {more ? (
            <>
              <rect className="tf-band" data-state={st(on(i))} x={end + AFTER.out + 8} y={y(i) - 6} width={26} height={12} fill="url(#tf-leave)" />
              <rect className="tf-band" data-state={st(on(i))} x={end + AFTER.end - 26} y={y(i) - 6} width={26} height={12} fill="url(#tf-arrive)" />
            </>
          ) : (
            <rect className="tf-band" data-state={st(on(i))} x={end + AFTER.out + 8} y={y(i) - 6} width={AFTER.end - AFTER.out - 8} height={12} fill="var(--tf-flow)" />
          )}
        </g>
      ))}
    </g>
  );
  const bars = (x: number, w: number, h: number, cls: string, rows: number[], y: (i: number) => number, on: (i: number) => boolean, ...parts: Part[]) =>
    rows.map((i) => <At key={`${cls}${x}-${i}`} x={x} y={y(i) - h / 2} w={w} h={h} className={`tf-bar tf-bar--${cls}`} dim={fade(...parts) || !on(i)} />);

  const encOn = (i: number) => !busy || i === L.enc.q || i === L.cross.k;
  const memOn = (i: number) => !busy || i === L.cross.k;
  const decOn = (i: number) => !busy || i === L.cross.q;
  const moreEnc = block.enc < m.num_encoder_layers - 1;
  const moreDec = block.dec < m.num_decoder_layers - 1;

  /* The small view of who looks at whom: source on top, answer below */
  const chipW = (s: string) => Math.max(15, s.length * 6.2 + 8);
  const total = src.reduce((a, i) => a + chipW(srcName(i)) + 2.5, -2.5);
  let cx = SIDE.x + (SIDE.w - total) / 2;
  const chips = src.map((i) => {
    const w = chipW(srcName(i));
    const x = cx;
    cx += w + 2.5;
    return { x, w };
  });
  const answerX = (i: number) => SIDE.x + 7 + i * SIDE.pitch;
  const chosen = answer[focus];

  const lastY = tgtY(Math.max(0, t - 1));
  return (
    <Stage width={W} height={H} label="The whole Transformer: the encoder above, the decoder below, the next token on the right" onBack={() => onZoom(null)}>
      <Wires width={W} height={H}>
        <defs>
          {(['q', 'k', 'v'] as const).map((c) => (
            <linearGradient key={c} id={`tf-${c}`}>
              <stop offset="0" stopColor={`var(--tf-${c})`} stopOpacity="0.55" />
              <stop offset="1" stopColor={`var(--tf-${c})`} stopOpacity="0.95" />
            </linearGradient>
          ))}
          {(
            [
              ['in', '--tf-flow', 0.35, '--tf-flow', 1],
              ['up', '--tf-p', 0.95, '--tf-p', 0.4],
              ['back', '--tf-p-soft', 1, '--tf-flow', 1],
              ['leave', '--tf-flow', 1, '--tf-flow', 0],
              ['arrive', '--tf-flow', 0, '--tf-flow', 1],
            ] as const
          ).map(([id, a, ao, b, bo]) => (
            <linearGradient key={id} id={`tf-${id}`}>
              <stop offset="0" stopColor={`var(${a})`} stopOpacity={ao} />
              <stop offset="1" stopColor={`var(${b})`} stopOpacity={bo} />
            </linearGradient>
          ))}
        </defs>
        {/* Shortcuts: the input is added back after every part. */}
        {(
          [
            [TOP.enc, 132, encEnd + 28, ['enc']],
            [TOP.enc, encEnd + 30, encEnd + 110, ['encMlp']],
            [TOP.dec, 132, selfEnd + 28, ['self']],
            [TOP.dec, selfEnd + 30, RIGHT + 28, ['cross']],
            [TOP.dec, RIGHT + 30, RIGHT + 110, ['decMlp']],
          ] as Array<[number, number, number, Part[]]>
        ).map(([y, a, b, parts], i) => (
          <path key={i} className="tf-residual" data-dim={fade(...parts) || undefined} d={`M${a} ${y}V${y - 5}q0 -7 7 -7H${b - 7}q7 0 7 7V${y}`} />
        ))}
        {(
          [
            [src, srcY, srcLit, 'srcEmbed', block.enc],
            [tgt, tgtY, tgtLit, 'tgtEmbed', block.dec],
          ] as const
        ).map(([rows, y, on, part, before]) => (
          <g key={part} className="tf-g" data-dim={fade(part) || undefined}>
            {rows.map((i) =>
              before ? (
                // An earlier block lies in between.
                <g key={i}>
                  <rect className="tf-band" data-state={st(on(i))} x={IN.embed + 8} y={y(i) - 6} width={22} height={12} fill="url(#tf-leave)" />
                  <path className="tf-band" data-state={st(on(i))} fill="url(#tf-arrive)" d={ribbon(IN.qkv - 28, y(i) - 6, 12, IN.qkv, y(i) - 12, 24)} />
                </g>
              ) : (
                <path key={i} className="tf-band" data-state={st(on(i))} fill="url(#tf-in)" d={ribbon(IN.embed + 8, y(i) - 6, 12, IN.qkv, y(i) - 12, 24)} />
              ),
            )}
          </g>
        ))}
        {/* The chosen token goes back to the start of the decoder. */}
        <g className="tf-g" data-dim={fade('output', 'tgtEmbed') || undefined}>
          <path className="tf-feedback" d={`M1366 ${PROB.y + 12 * PROB.pitch + 3}v6q0 8 -8 8H1276q-8 0 -8 8V${H - 18}q0 8 -8 8H58q-8 0 -8 -8V${TOP.dec + TALL + 6}`} />
          <path className="tf-feedback" d={`M45 ${TOP.dec + TALL + 11}L50 ${TOP.dec + TALL + 5}L55 ${TOP.dec + TALL + 11}`} />
        </g>
      </Wires>

      {(['enc', 'self', 'cross'] as const).map((k) => (
        <div key={k}>
          {[3, 2, 1].map((s) => (
            <At key={s} x={P[k].x + s * 4} y={P[k].y + s * 4} w={P[k].w} h={TALL} className="tf-sheet" dim={fade(k)} />
          ))}
          <At x={P[k].x} y={P[k].y} w={P[k].w} h={TALL} className="tf-sheet tf-sheet--front" dim={fade(k)} />
        </div>
      ))}

      <Wires width={W} height={H} over>
        {(['enc', 'self', 'cross'] as const).map(panelWires)}
        {mlpWires(encEnd, src, srcY, encOn, 'encMlp', moreEnc)}
        {mlpWires(RIGHT, tgt, tgtY, decOn, 'decMlp', moreDec)}
        {/* Only the newest row chooses the next token */}
        {probs && (
          <g className="tf-g" data-dim={fade('output') || undefined}>
            {Array.from(probs, (p, i) => (
              <path
                key={i}
                className="tf-band"
                fill="var(--tf-flow)"
                opacity={0.4 + 0.6 * p}
                d={ribbon(RIGHT + AFTER.end + 8, lastY - 6 + i, 1, PROB.x - 2, PROB.y + (i + 0.5) * PROB.pitch - 1 - p * 7, 2 + p * 14)}
              />
            ))}
          </g>
        )}
        {/* Who looks at whom */}
        <g className="tf-g" data-dim={fade('cross') || undefined}>
          {src.map((i) => (
            <path
              key={i}
              fill="none"
              stroke="var(--tf-p)"
              strokeWidth={Math.max(0.4, look[i] * 13)}
              opacity={0.3 + 0.6 * look[i]}
              d={(() => {
                const [x1, y1, x2, y2] = [chips[i].x + chips[i].w / 2, SIDE.source + 24, answerX(focus) + 13, SIDE.answer];
                return `M${x1} ${y1}C${x1} ${(y1 + y2) / 2} ${x2} ${(y1 + y2) / 2} ${x2} ${y2}`;
              })()}
            />
          ))}
        </g>
      </Wires>

      {/* Headings */}
      <Pager x={8} y={4} name="Encoder block" value={block.enc} count={m.num_encoder_layers} onChange={(b) => onBlock('enc', b)} dim={fade('enc', 'encMlp')} />
      <Pager x={8} y={TOP.dec - 58} name="Decoder block" value={block.dec} count={m.num_decoder_layers} onChange={(b) => onBlock('dec', b)} dim={fade('self', 'cross', 'decMlp')} />
      <Title x={0} y={TOP.enc - 40} w={100} name="Embedding" onClick={() => onToken('src', Math.min(2, n - 1))} dim={fade('srcEmbed')} />
      <Title x={0} y={TOP.dec - 32} w={100} name="Embedding" onClick={() => onToken('tgt', Math.max(0, t - 1))} dim={fade('tgtEmbed')} />
      <Title x={P.enc.x} y={TOP.enc - 40} w={P.enc.w} name={KIND.enc} active={big === 'enc'} onClick={() => open1('enc')} dim={fade('enc')} />
      <Title x={P.self.x} y={TOP.dec - 40} w={P.self.w} name={KIND.self} active={big === 'self'} onClick={() => open1('self')} dim={fade('self')} />
      <Title x={P.cross.x - lerp(20, 0, P.cross.open)} y={TOP.dec - 40} w={lerp(110, 150, P.cross.open)} name={KIND.cross} active={big === 'cross'} onClick={() => open1('cross')} dim={fade('cross')} />
      <Title x={encEnd + 39} y={TOP.enc - 40} w={60} name="MLP" onClick={() => onZoom('encMlp')} dim={fade('encMlp')} />
      <Title x={RIGHT + 39} y={TOP.dec - 40} w={60} name="MLP" onClick={() => onZoom('decMlp')} dim={fade('decMlp')} />
      <Title x={PROB.x - 6} y={PROB.y - 32} w={136} name="Next token" onClick={() => onZoom('output')} dim={fade('output')} />
      <At x={memX - 45} y={14} w={100} className="tf-caption" dim={fade()}>
        Encoder output
      </At>
      <At x={encEnd + 116} y={TOP.enc - 18} w={72} className="tf-caption" dim={fade()}>
        {moreEnc ? '1 more block' : 'last block'}
      </At>
      <At x={RIGHT + 116} y={TOP.dec - 18} w={72} className="tf-caption" dim={fade()}>
        {moreDec ? '1 more block' : 'last block'}
      </At>
      {([[TOP.enc, block.enc], [TOP.dec, block.dec]] as const).map(
        ([y, b]) =>
          b > 0 && (
            <At key={y} x={92} y={y + TALL} w={90} className="tf-caption" dim={fade()}>
              after block {b}
            </At>
          ),
      )}
      <At x={390} y={H - 18} w={420} className="tf-caption tf-caption--line" dim={fade('output', 'tgtEmbed')}>
        <span>The chosen token is written down, and read in the next step</span>
      </At>

      {/* Tokens */}
      {src.map((i) => (
        <At key={i} x={IN.label} y={srcY(i) - 11} dim={fade('srcEmbed') || !(srcLit(i) || L.cross.q !== undefined)}>
          <button
            type="button"
            className="tf-token"
            data-nav=""
            tabIndex={-1}
            aria-label={`Input token ${i + 1}, ${srcName(i)}. Open its numbers`}
            style={{ ['--look' as string]: `${Math.round(look[i] * 70)}%` }}
            onClick={() => onToken('src', i)}
            onPointerEnter={() => setOver({ src: i })}
            onPointerLeave={() => setOver(null)}
            onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && setOver({ src: i })}
            onBlur={() => setOver(null)}
          >
            {srcName(i)}
          </button>
        </At>
      ))}
      {tgt.map((i) => (
        <At key={i} x={IN.label} y={tgtY(i) - 11} dim={fade('tgtEmbed') || !tgtLit(i)}>
          <button
            type="button"
            className="tf-token"
            data-nav=""
            tabIndex={-1}
            data-now={i === t - 1 || undefined}
            aria-label={`Written token ${i + 1}, ${readName(i)}. Open its numbers`}
            onClick={() => onToken('tgt', i)}
            onPointerEnter={() => setOver({ tgt: i })}
            onPointerLeave={() => setOver(null)}
            onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && setOver({ tgt: i })}
            onBlur={() => setOver(null)}
          >
            {readName(i)}
          </button>
        </At>
      ))}
      {Array.from({ length: slots - t }, (_, i) => (
        <At key={i} x={62} y={tgtY(t + i) - 1} w={44} h={2} className="tf-slot" dim={zoom !== null} />
      ))}
      {bars(IN.embed, 8, 12, 'in', src, srcY, srcLit, 'srcEmbed')}
      {bars(IN.embed, 8, 12, 'in', tgt, tgtY, tgtLit, 'tgtEmbed')}
      {bars(IN.qkv, 10, 24, 'qkv', src, srcY, srcLit, 'enc')}
      {bars(IN.qkv, 10, 24, 'qkv', tgt, tgtY, tgtLit, 'self')}

      {(['enc', 'self', 'cross'] as const).map(drawPanel)}

      {bars(encEnd + AFTER.in, 8, 12, 'p', src, srcY, encOn, 'encMlp')}
      {bars(encEnd + AFTER.mid, 10, 24, 'p', src, srcY, encOn, 'encMlp')}
      {bars(encEnd + AFTER.out, 8, 12, 'out', src, srcY, encOn, 'encMlp')}
      {bars(memX, 10, 24, 'kv', src, srcY, memOn, 'cross')}
      {bars(selfEnd + AFTER.in, 8, 12, 'out', tgt, tgtY, decOn, 'cross')}
      {bars(RIGHT + AFTER.in, 8, 12, 'p', tgt, tgtY, decOn, 'decMlp')}
      {bars(RIGHT + AFTER.mid, 10, 24, 'p', tgt, tgtY, decOn, 'decMlp')}
      {bars(RIGHT + AFTER.out, 8, 12, 'out', tgt, tgtY, decOn, 'decMlp')}
      {tgt.map((i) => (
        <At key={i} x={RIGHT + AFTER.end} y={tgtY(i) - 6} w={8} h={12} className="tf-bar tf-bar--out" dim={fade('output') || !decOn(i)} style={i < t - 1 ? { filter: 'opacity(0.35)' } : undefined} />
      ))}

      {/* The next token */}
      {m.tgt.map((_, i) => (
        <At key={i} x={PROB.x} y={PROB.y + i * PROB.pitch + 1.5} w={132} className="tf-prob" dim={fade('output')}>
          <button type="button" data-nav={nav(!probs)} tabIndex={-1} disabled={!probs} data-best={(probs && answer[step] === i) || undefined} aria-label={`${writtenName(i)}, ${probs ? pct(probs[i]) : 'no chance yet'}. Write this token instead`} title="Write this token instead" onClick={() => onForce(i)}>
            <b>{writtenName(i)}</b>
            <span>{probs && <i style={{ transform: `scaleX(${Math.max(0.01, probs[i])})` }} />}</span>
            <small>{probs && (probs[i] < 0.001 ? '<0.1%' : pct(probs[i]))}</small>
          </button>
        </At>
      ))}

      {/* Input, answer, and the attention between them */}
      <At x={SIDE.x} y={8} w={SIDE.w} className="tf-side-head" dim={fade('cross')}>
        <b>What it looks at while it writes</b>
        <small>Cross-attention in decoder block {block.dec + 1}, average of {m.nhead} heads</small>
      </At>
      {chips.map((c, i) => (
        <At key={i} x={c.x} y={SIDE.source} w={c.w} h={24} className="tf-chip" dim={fade('cross')} style={{ ['--look' as string]: `${Math.round(look[i] * 70)}%` }}>
          {srcName(i)}
        </At>
      ))}
      {enc &&
        answer.map((id, i) => (
          <At key={i} x={answerX(i)} y={SIDE.answer} dim={fade('cross')}>
            <button
              type="button"
              className="tf-chip tf-chip--answer"
              data-nav=""
              tabIndex={-1}
              style={id === m.edge ? { fontSize: 12 } : undefined}
              data-state={i === focus ? 'now' : i < step ? 'done' : i === step ? 'next' : 'later'}
              aria-label={i <= step ? `Answer token ${i + 1}, ${writtenName(id)}. Go to the step that chose it` : `Go to step ${i + 1}`}
              onClick={() => onStep(i)}
              onPointerEnter={() => i < t && setOver({ tgt: i })}
              onPointerLeave={() => setOver(null)}
              onFocus={(ev) => i < t && ev.currentTarget.matches(':focus-visible') && setOver({ tgt: i })}
              onBlur={() => setOver(null)}
            >
              {i <= step ? writtenName(id) : ''}
            </button>
          </At>
        ))}
      <At x={SIDE.x} y={SIDE.answer + 42} w={SIDE.w} className="tf-side-say" dim={fade('cross')}>
        {enc ? (
          <>
            To write “{writtenName(chosen)}” it takes most, <b>{pct(look[most])}</b>, from “{srcName(most)}”
          </>
        ) : (
          'Type a date in the box above, or pick an example.'
        )}
      </At>
      {enc && (
        <At x={SIDE.x + 7} y={SIDE.answer + 92} w={SIDE.w} className="tf-player" dim={fade('output')}>
          <button type="button" className="xp-btn" data-nav={nav(step === 0)} tabIndex={-1} disabled={step === 0} onClick={() => onStep(step - 1)}>
            Back
          </button>
          <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={onPlay}>
            {playing ? 'Pause' : 'Play'}
          </button>
          <button type="button" className="xp-btn" data-nav={nav(step >= answer.length - 1)} tabIndex={-1} disabled={step >= answer.length - 1} onClick={() => onStep(step + 1)}>
            Next
          </button>
          <span>
            Token {step + 1} of {answer.length}
          </span>
        </At>
      )}
      {children}
    </Stage>
  );
}
