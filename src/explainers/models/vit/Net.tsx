import { useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import type { VitMeta, VitRun } from '../../engine/vit';
import { At, Label, Note, Pixels, Stage, Wires, curve, ribbon } from '../../net';
import { colorOf, css, pct, useTheme } from '../../ui';

export type Zoom = 'embedding' | 'attention' | 'mlp' | 'answer' | null;
export interface Pair {
  /** The token that looks. */
  q: number;
  /** The token it looks at. */
  k: number;
}
export const W = 1440;
export const H = 740;
const T = 17;
const rows = Array.from({ length: T }, (_, i) => i);

// Heights are to scale: a token is 48 numbers (18 px), and 96 in the middle of the MLP (36 px).
const thin = (i: number) => 100 + i * 26;
const tall = (i: number) => 92 + i * 37;
const X = { thumb: 72, embed: 104, qkv: 216, list: 446, matrix: 542, out: 838, thumb2: 958, mlpIn: 984, mlpMid: 1078, mlpOut: 1172, end: 1250, prob: 1304 };
const PANEL = { x: 330, y: 92, w: 544, h: 606 };
const listY = { k: 122, q: 326, v: 520, out: 344 };
const tick = (y0: number, i: number) => y0 + i * 9 + 4;
const M = { y: 290, pitch: 15 };
const colX = (i: number) => X.matrix + i * M.pitch + 7.5;
const rowY = (i: number) => M.y + i * M.pitch + 7.5;
const probY = (d: number) => 104 + d * 36;

export const tokenName = (t: number) => (t === 0 ? 'the class token' : `patch ${t}`);
/** The 2 × 2 pixels of a patch. */
export const patchPixels = (image: ArrayLike<number>, t: number) => {
  const n = t - 1;
  return [0, 1, 2, 3].map((i) => image[(Math.floor(n / 4) * 2 + (i >> 1)) * 8 + (n % 4) * 2 + (i & 1)]);
};

/** A token as a tiny picture: its patch, or a C for the class token. */
function Thumb({ image, t, size }: { image: Float32Array; t: number; size: number }) {
  return (
    <span className="vit-thumb" style={{ width: size, height: size, fontSize: size * 0.72 }}>
      {t === 0 ? 'C' : <Pixels data={patchPixels(image, t)} rows={2} cols={2} scale="gray" limit={1} />}
    </span>
  );
}

const HeadIcon = ({ d }: { d: string }) => (
  <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
    <path d={d} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);
function Pager({ x, y, name, value, count, onChange, dim }: { x: number; y: number; name: string; value: number; count: number; onChange: (v: number) => void; dim?: boolean }) {
  return (
    <At x={x} y={y} className="vit-pager" dim={dim}>
      <span>
        {name} {value + 1} of {count}
      </span>
      <button type="button" data-nav="" tabIndex={-1} aria-label={`${name} before`} disabled={value === 0} onClick={() => onChange(value - 1)}>
        <HeadIcon d="M10 3L5 8l5 5" />
      </button>
      <button type="button" data-nav="" tabIndex={-1} aria-label={`Next ${name.toLowerCase()}`} disabled={value === count - 1} onClick={() => onChange(value + 1)}>
        <HeadIcon d="M6 3l5 5-5 5" />
      </button>
    </At>
  );
}

export function Net({
  meta,
  image,
  run,
  probs,
  block,
  head,
  zoom,
  pair,
  onBlock,
  onHead,
  onZoom,
  onToken,
  onPair,
  children,
}: {
  meta: VitMeta;
  /** 64 pixels, all 0 while the board is blank. */
  image: Float32Array;
  run: VitRun | null;
  /** The answer after the chosen temperature. */
  probs: Float32Array | null;
  block: number;
  head: number;
  zoom: Zoom;
  pair: Pair;
  onBlock: (b: number) => void;
  onHead: (h: number) => void;
  onZoom: (z: Zoom) => void;
  /** A token was opened. */
  onToken: (t: number) => void;
  onPair: (p: Pair) => void;
  /** The open zoom card. */
  children: ReactNode;
}) {
  const { dark } = useTheme();
  const [over, setOver] = useState<{ q: number; k: number; whole?: boolean } | null>(null);
  const attn = run && run.layers[block].attn.subarray(head * T * T, (head + 1) * T * T);
  // A token under the pointer looks (row) and offers its key and value (column).
  const row = over?.q;
  const col = over?.k;
  const busy = row !== undefined;
  const lit = (t: number) => !busy || t === row || (col !== row && t === col);
  const st = (on: boolean) => (busy ? (on ? 'on' : 'off') : undefined);
  const token = (t: number | null) => setOver(t === null ? null : { q: t, k: t, whole: true });
  // Pointing at a whole token: name the one it takes most from.
  let most = 0;
  if (attn && over?.whole) for (let k = 1; k < T; k++) if (attn[over.q * T + k] > attn[over.q * T + most]) most = k;
  const dim = (...keep: Zoom[]) => zoom !== null && !keep.includes(zoom);
  const best = probs ? probs.indexOf(Math.max(...probs)) : -1;

  const at = (ev: PointerEvent): Pair => {
    const b = ev.currentTarget.getBoundingClientRect();
    const c = (v: number) => Math.min(T - 1, Math.max(0, Math.floor(v * T)));
    return { q: c((ev.clientY - b.top) / b.height), k: c((ev.clientX - b.left) / b.width) };
  };
  const matrixKey = (ev: KeyboardEvent) => {
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      onZoom('attention');
      return;
    }
    const d = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[ev.key];
    if (!d) return;
    const next = { q: pair.q + d[0], k: pair.k + d[1] };
    // At an edge the key goes on to the board, which moves to the next part.
    if (next.q < 0 || next.k < 0 || next.q >= T || next.k >= T) return;
    ev.preventDefault();
    ev.stopPropagation();
    onPair(next);
    setOver(next);
  };

  return (
    <Stage width={W} height={H} label="The whole Vision Transformer, from picture to answer" onBack={() => onZoom(null)}>
      <Wires width={W} height={H}>
        <defs>
          {(['q', 'k', 'v'] as const).map((c) => (
            <linearGradient key={c} id={`vit-${c}`}>
              <stop offset="0" stopColor={`var(--vit-${c})`} stopOpacity="0.55" />
              <stop offset="1" stopColor={`var(--vit-${c})`} stopOpacity="0.95" />
            </linearGradient>
          ))}
          <linearGradient id="vit-in">
            <stop offset="0" stopColor="var(--vit-flow)" stopOpacity="0.35" />
            <stop offset="1" stopColor="var(--vit-flow)" />
          </linearGradient>
          <linearGradient id="vit-up">
            <stop offset="0" stopColor="var(--vit-p)" stopOpacity="0.95" />
            <stop offset="1" stopColor="var(--vit-p)" stopOpacity="0.4" />
          </linearGradient>
          <linearGradient id="vit-back">
            <stop offset="0" stopColor="var(--vit-p-soft)" />
            <stop offset="1" stopColor="var(--vit-flow)" />
          </linearGradient>
          <linearGradient id="vit-leave">
            <stop offset="0" stopColor="var(--vit-flow)" />
            <stop offset="1" stopColor="var(--vit-flow)" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="vit-arrive">
            <stop offset="0" stopColor="var(--vit-flow)" stopOpacity="0" />
            <stop offset="1" stopColor="var(--vit-flow)" />
          </linearGradient>
        </defs>

        {/* The two shortcuts: the input is added back after each half. */}
        <g className="vit-residual" data-dim={dim('mlp') || undefined}>
          <path d="M136 98V84q0-8 8-8H966q8 0 8 8V98" />
          <path d="M1012 98V84q0-8 8-8H1146q8 0 8 8V98" />
        </g>

        <g className="vit-g" data-dim={dim('embedding') || undefined}>
          {rows.map((t) => (
            <path key={t} className="vit-band" data-state={st(lit(t))} fill="url(#vit-in)" d={ribbon(X.embed + 10, thin(t), 18, X.qkv, tall(t), 36)} />
          ))}
        </g>
        <g className="vit-g" data-dim={dim() || undefined}>
          {(['q', 'k', 'v'] as const).map((c, ci) =>
            rows.map((t) => (
              <path
                key={c + t}
                className="vit-band vit-band--fan"
                data-state={st(c === 'q' ? t === row : t === col)}
                fill={`url(#vit-${c})`}
                d={ribbon(X.qkv + 14, tall(t) + ci * 12, 11, X.list - 14, tick(listY[c], t) - 0.75, 1.5)}
              />
            )),
          )}
        </g>
      </Wires>

      {/* The attention panel, with the other heads as sheets behind it. */}
      {rows.slice(1, meta.num_heads).reverse().map((s) => (
        <At key={s} x={PANEL.x + s * 9} y={PANEL.y + s * 9} w={PANEL.w} h={PANEL.h} className="vit-sheet" dim={dim()} style={{ zIndex: 0 }} />
      ))}
      <At x={PANEL.x} y={PANEL.y} w={PANEL.w} h={PANEL.h} className="vit-sheet vit-sheet--front" dim={dim()} />

      <Wires width={W} height={H} over>
        <g className="vit-g" data-dim={dim() || undefined}>
          {(['q', 'k', 'v'] as const).map((c, ci) =>
            rows.map((t) => (
              <path
                key={c + t}
                className="vit-band vit-band--fan"
                data-state={st(c === 'q' ? t === row : t === col)}
                fill={`url(#vit-${c})`}
                clipPath="url(#vit-inpanel)"
                d={ribbon(X.qkv + 14, tall(t) + ci * 12, 11, X.list - 14, tick(listY[c], t) - 0.75, 1.5)}
              />
            )),
          )}
          <clipPath id="vit-inpanel">
            <rect x={PANEL.x} y={PANEL.y} width={PANEL.w} height={PANEL.h} />
          </clipPath>
          {/* Values travel under the matrix and are mixed into Out by the shares. */}
          <path className="vit-mix" d={`M${X.list + 12} ${listY.v}H700C790 ${listY.v} 770 ${listY.out} ${X.out} ${listY.out}V${listY.out + 153}C800 ${listY.out + 153} 830 ${listY.v + 153} 700 ${listY.v + 153}H${X.list + 12}Z`} />
          <path className="vit-mix" d={ribbon(X.matrix + 258, M.y, 255, X.out, listY.out, 153)} />
          {rows.map((t) => (
            <g key={t}>
              <path className="vit-line" stroke="var(--vit-k)" data-state={st(t === col)} d={`M${X.list + 12} ${tick(listY.k, t)}H${colX(t) - 8}q8 0 8 8V${M.y}`} />
              <path className="vit-line" stroke="var(--vit-q)" data-state={st(t === row)} d={curve(X.list + 12, tick(listY.q, t), X.matrix, rowY(t))} />
              <path
                className="vit-band"
                data-state={st(t === row)}
                fill="url(#vit-up)"
                d={ribbon(X.out + 12, tick(listY.out, t) - 0.75, 1.5, X.thumb2 - 4, thin(t), 18)}
              />
            </g>
          ))}
          {attn && busy && (
            <>
              <path className="vit-line" stroke="var(--vit-p)" data-state="on" d={curve(X.matrix + 256, rowY(row), X.out, tick(listY.out, row))} />
              {rows.map((k) => (
                <path
                  key={k}
                  fill="none"
                  stroke="var(--vit-v)"
                  strokeWidth={Math.max(0.3, attn[row * T + k] * 9)}
                  opacity={0.75}
                  d={`M${X.list + 12} ${tick(listY.v, k)}H700C790 ${tick(listY.v, k)} 770 ${tick(listY.out, row)} ${X.out} ${tick(listY.out, row)}`}
                />
              ))}
            </>
          )}
        </g>
        <g className="vit-g" data-dim={dim('mlp') || undefined}>
          {rows.map((t) => (
            <g key={t}>
              <path className="vit-band" data-state={st(t === row)} fill="var(--vit-p-soft)" d={ribbon(X.mlpIn + 10, thin(t), 18, X.mlpMid, tall(t), 36)} />
              <path className="vit-band" data-state={st(t === row)} fill="url(#vit-back)" d={ribbon(X.mlpMid + 12, tall(t), 36, X.mlpOut, thin(t), 18)} />
            </g>
          ))}
        </g>
        <g className="vit-g" data-dim={dim() || undefined}>
          {rows.map((t) => (
            <g key={t}>
              <rect className="vit-band" data-state={st(t === row)} x={X.mlpOut + 10} y={thin(t)} width={28} height={18} fill="url(#vit-leave)" />
              <rect className="vit-band" data-state={st(t === row)} x={X.end - 28} y={thin(t)} width={28} height={18} fill="url(#vit-arrive)" />
            </g>
          ))}
        </g>
        <g className="vit-g" data-dim={dim('answer') || undefined}>
          {Array.from({ length: 10 }, (_, d) => (
            <path
              key={d}
              className="vit-band"
              fill="var(--vit-flow)"
              opacity={probs ? 0.35 + 0.65 * probs[d] : 0.35}
              d={ribbon(X.end + 10, thin(0) + d * 1.8, 1.8, X.prob - 2, probY(d) + 9 - (probs ? 1 + probs[d] * 8 : 1), probs ? 2 + probs[d] * 16 : 2)}
            />
          ))}
        </g>
      </Wires>

      {/* Headings */}
      <Pager x={X.qkv} y={2} name="Transformer block" value={block} count={meta.num_layers} onChange={onBlock} dim={dim('attention', 'mlp')} />
      <Label x={100} y={36} w={130} name="Embedding" strong onClick={() => onZoom('embedding')} dim={dim('embedding')} />
      <Label x={PANEL.x + 90} y={38} w={260} name="Self-attention with 4 heads" strong dim={dim('attention')} />
      <Label x={X.mlpMid + 6} y={36} w={90} name="MLP" strong onClick={() => onZoom('mlp')} dim={dim('mlp')} />
      <Label x={X.end - 38} y={26} w={110} name="2 more identical blocks" dim={dim()} />
      <Label x={X.prob + 58} y={36} w={130} name="Probabilities" strong onClick={() => onZoom('answer')} dim={dim('answer')} />
      <At x={583} y={67} w={64} className="vit-res-label" dim={dim('mlp')}>
        Residual
      </At>
      <At x={X.mlpMid - 27} y={67} w={64} className="vit-res-label" dim={dim('mlp')}>
        Residual
      </At>
      {block > 0 && (
        <At x={140} y={548} w={76} className="nx-note" dim={dim()}>
          here: what block {block} sent on
        </At>
      )}

      {/* Tokens */}
      {rows.map((t) => (
        <At key={t} x={8} y={thin(t) - 3} dim={dim('embedding') || !lit(t)}>
          <button
            type="button"
            className="vit-token"
            data-nav=""
            tabIndex={-1}
            aria-label={`Open ${tokenName(t)}`}
            onClick={() => onToken(t)}
            onPointerEnter={() => token(t)}
            onPointerLeave={() => token(null)}
            onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && token(t)}
            onBlur={() => token(null)}
          >
            <span>{t === 0 ? 'class' : t}</span>
            <Thumb image={image} t={t} size={22} />
          </button>
        </At>
      ))}
      {rows.map((t) => (
        <At key={t} x={X.embed} y={thin(t)} w={10} h={18} className="vit-bar vit-bar--in" dim={dim('embedding') || !lit(t)} />
      ))}
      {rows.map((t) => (
        <At key={t} x={X.qkv} y={tall(t)} w={14} h={36} className="vit-qkv" dim={dim() || !lit(t)}>
          <i>Q</i>
          <i>K</i>
          <i>V</i>
        </At>
      ))}

      {/* Inside the panel */}
      {(
        [
          ['Key', 'k', X.list],
          ['Query', 'q', X.list],
          ['Value', 'v', X.list],
          ['Out', 'out', X.out],
        ] as const
      ).map(([name, c, x]) => (
        <At key={c} x={x - 34} y={listY[c] - 22} w={80} className={`vit-name vit-name--${c}`} dim={dim()}>
          {name}
        </At>
      ))}
      {(['k', 'q', 'v', 'out'] as const).map((c) =>
        rows.map((t) => {
          const on = !busy || (c === 'q' || c === 'out' ? t === row : t === col);
          return (
            <At key={c + t} x={c === 'out' ? X.out : X.list - 11} y={listY[c] + t * 9} className={`vit-tick vit-tick--${c}`} dim={dim() || !on}>
              {c !== 'out' && <Thumb image={image} t={t} size={8} />}
              <i />
            </At>
          );
        }),
      )}
      <At x={X.matrix} y={M.y} dim={dim()}>
        <div
          className="vit-matrix"
          data-nav=""
          tabIndex={-1}
          role="application"
          aria-label={
            attn
              ? `Attention shares. ${tokenName(pair.q)} takes ${pct(attn[pair.q * T + pair.k])} from ${tokenName(pair.k)}. Arrow keys pick a circle, Enter opens the sum.`
              : 'Attention shares. Draw a digit first.'
          }
          onPointerMove={(ev) => setOver(at(ev))}
          onPointerLeave={() => setOver(null)}
          onClick={(ev) => {
            onPair(at(ev as unknown as PointerEvent));
            onZoom('attention');
          }}
          onKeyDown={matrixKey}
          onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && setOver(pair)}
          onBlur={() => setOver(null)}
        >
          <svg width={T * M.pitch} height={T * M.pitch} aria-hidden="true">
            {rows.map((q) =>
              rows.map((k) => (
                <circle
                  key={q * T + k}
                  cx={k * M.pitch + 7.5}
                  cy={q * M.pitch + 7.5}
                  r={6.2}
                  fill={attn ? css(colorOf(attn[q * T + k], 'share', dark)) : 'var(--sunk)'}
                  className="vit-dot"
                  data-off={(busy && q !== row && k !== col) || undefined}
                  data-on={(q === row && k === col) || undefined}
                />
              )),
            )}
          </svg>
        </div>
      </At>
      {attn && over && row !== undefined && col !== undefined && (
        <At x={X.matrix - 20} y={M.y - 26 + 288} w={296} className="vit-say" dim={dim()}>
          {tokenName(row)} takes {over.whole ? 'most, ' : ''}
          <b>{pct(attn[row * T + (over.whole ? most : col)])}</b>
          {over.whole ? ', from ' : ' from '}
          {row === (over.whole ? most : col) ? 'itself' : tokenName(over.whole ? most : col)}
        </At>
      )}
      <Label x={X.matrix + 128} y={576} w={150} name="Attention" strong onClick={() => onZoom('attention')} dim={dim()} />
      <Pager x={PANEL.x + PANEL.w - 178} y={PANEL.y + PANEL.h - 36} name="Head" value={head} count={meta.num_heads} onChange={onHead} dim={dim()} />

      {/* MLP and the way out */}
      {rows.map((t) => (
        <At key={t} x={X.thumb2} y={thin(t)} dim={dim('mlp') || (busy && t !== row)}>
          <Thumb image={image} t={t} size={18} />
        </At>
      ))}
      {(
        [
          [X.mlpIn, 10, thin, 18, 'p'],
          [X.mlpMid, 12, tall, 36, 'p'],
          [X.mlpOut, 10, thin, 18, 'out'],
        ] as const
      ).map(([x, w, y, h, c]) => rows.map((t) => <At key={`${x}-${t}`} x={x} y={y(t)} w={w} h={h} className={`vit-bar vit-bar--${c}`} dim={dim('mlp') || (busy && t !== row)} />))}
      {rows.map((t) => (
        <At key={t} x={X.end} y={thin(t)} w={10} h={18} className="vit-bar vit-bar--out" dim={dim('answer') || (busy && t !== row)} style={t ? { filter: 'opacity(0.45)' } : undefined} />
      ))}

      {/* The answer */}
      {Array.from({ length: 10 }, (_, d) => (
        <At key={d} x={X.prob} y={probY(d)} w={136} className="vit-prob" dim={dim('answer')}>
          <b data-best={d === best || undefined}>{d}</b>
          <span>{probs && <i style={{ transform: `scaleX(${Math.max(0.01, probs[d])})` }} />}</span>
          <small>{probs && (probs[d] < 0.001 ? '<0.1%' : pct(probs[d]))}</small>
        </At>
      ))}
      {!zoom && (
        <Note x={X.prob - 24} y={probY(10) + 10} w={150}>
          {run ? 'Only the class token goes on to the answer. The patches have done their work.' : 'Draw a digit to get an answer. An empty board has none.'}
        </Note>
      )}
      {children}
    </Stage>
  );
}
