import { useEffect, useRef, useState, type ReactNode } from 'react';
import { At, Stage, Wires, ribbon } from '../../net';
import { pct, reducedMotion } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { Arrow, type Answer } from '../gpt2/Board';
import { Defs, Mini, PanelParts, PanelWires, Title, geo, lerp, mark, range } from '../gpt2/panel';
import { KINDS, type Kind } from './run';

export const W = 1440;
export const H = 836;
const TOP = 74;
const GAP = 66;
/** Heights of both lanes together. */
const ROOM = 684;
const [BIG, LOW] = [444, 240];
const LIST = { x: 1250, w: 184, pitch: 26 };
const [ENC, DEC] = [{ x: 140, thin: 32 }, { x: 140, thin: 50 }];
export type Zoom = Kind | 'embed' | 'encMlp' | 'decMlp' | 'next' | 'tasks' | 'blind' | 'distance' | null;
export const NAME: Record<Kind, string> = { encSelf: 'Self-attention', decSelf: 'Masked self-attention', decCross: 'Cross-attention' };

type Weights = Record<Kind, number>;
/** How far each attention is open, 0 to 1. They always add up to 1 and move together with all lines. */
function useWeights(big: Kind): Weights {
  const goal = (): Weights => ({ encSelf: +(big === 'encSelf'), decSelf: +(big === 'decSelf'), decCross: +(big === 'decCross') });
  const [now, setNow] = useState(goal);
  const last = useRef(now);
  last.current = now;
  useEffect(() => {
    const [from, to] = [last.current, goal()];
    if (KINDS.every((k) => from[k] === to[k])) return;
    if (reducedMotion()) {
      setNow(to);
      return;
    }
    const start = performance.now();
    let id = 0;
    const tick = (t: number) => {
      const p = Math.min(1, Math.max(0, (t - start) / 440));
      const e = 1 - (1 - p) ** 4;
      setNow(p < 1 ? { encSelf: lerp(from.encSelf, to.encSelf, e), decSelf: lerp(from.decSelf, to.decSelf, e), decCross: lerp(from.decCross, to.decCross, e) } : to);
      if (p < 1) id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [big]);
  return now;
}

export function Net({ layers, src, tgt, slots, full, share, block, heads, big, zoom, pairs, answers, rest, side, onToken, onBlock, onHead, onBig, onZoom, onPair, children }: {
  layers: number;
  src: string[];
  /** What the decoder has read so far, start token first. */
  tgt: string[];
  slots: number;
  /** Shares of every block and head, places kept included. */
  full: Record<Kind, Float32Array[][]>;
  /** The open heads, only the rows that are there. */
  share: Record<Kind, Float32Array>;
  block: { enc: number; dec: number };
  heads: Record<Kind, number>;
  big: Kind;
  zoom: Zoom;
  pairs: Record<Kind, CellAt>;
  answers: Answer[];
  rest: string;
  /** Text in, text out. */
  side: ReactNode;
  onToken: (side: 'enc' | 'dec', i: number) => void;
  onBlock: (side: 'enc' | 'dec', b: number, kind?: Kind, head?: number) => void;
  onHead: (k: Kind, h: number) => void;
  onBig: (k: Kind) => void;
  onZoom: (z: Zoom) => void;
  onPair: (k: Kind, c: CellAt) => void;
  children?: ReactNode;
}) {
  const o = useWeights(big);
  const [over, setOver] = useState<({ kind: Kind } & CellAt) | { side: 'enc' | 'dec'; i: number } | null>(null);
  const [n, t] = [src.length, tgt.length];
  const encH = lerp(LOW, BIG, o.encSelf);
  const decH = ROOM - encH;
  const decTop = TOP + encH + GAP;
  const encP = encH / n;
  const decP = decH / slots;
  const encY = (i: number) => TOP + (i + 0.5) * encP;
  const decY = (i: number) => decTop + (i + 0.5) * decP;
  const sizes = (p: number) => ({ bar: Math.min(12, p - 4), tall: Math.min(24, p - 2), font: Math.min(14, p + 0.5) });
  const [E, D] = [sizes(encP), sizes(decP)];

  const at = (lane: typeof ENC, b: number, open: number, wide: number) => lane.x + b * lane.thin + (b > open ? wide - lane.thin : 0);
  const encOpen = ENC.x + block.enc * ENC.thin;
  const decOpen = DEC.x + block.dec * DEC.thin;
  const encW = lerp(330, 556, o.encSelf);
  const selfW = 152 + 218 * o.decSelf + 88 * o.encSelf;
  const crossW = 190 + 218 * o.decCross + 130 * o.encSelf;
  const g = {
    encSelf: geo(encOpen + 50, TOP - 6, encW, encH + 12, n, n, o.encSelf, 0.4),
    decSelf: geo(decOpen + 50, decTop - 6, selfW, decH + 12, slots, slots, o.decSelf, 0.4),
    decCross: geo(decOpen + 50 + selfW + 50, decTop - 6, crossW, decH + 12, slots, n, o.decCross, 0.4),
  };
  const encEnd = g.encSelf.x + encW;
  const selfEnd = g.decSelf.x + selfW;
  const decEnd = g.decCross.x + crossW;
  const AFTER = 118;
  // On a phone the board is wider than the screen: bring the large panel into view, across and down.
  const view = `${big} ${block.enc} ${block.dec} ${zoom}`;
  const seen = useRef(view);
  const spot = useRef({ x: 0, y: 0 });
  spot.current = { x: g[big].x, y: big === 'encSelf' ? 0 : decTop - 60 };
  useEffect(() => {
    if (seen.current === view) return;
    seen.current = view;
    // After the glide, when the places are final.
    const id = setTimeout(
      () => {
        const stage = document.querySelector('.nx-stage');
        if (!stage || stage.scrollWidth <= stage.clientWidth + 1) return;
        const scale = stage.scrollWidth / W;
        const behavior = reducedMotion() ? 'auto' : 'smooth';
        if (zoom) {
          window.scrollTo({ top: 0, behavior });
          return;
        }
        stage.scrollTo({ left: spot.current.x * scale - 12, behavior });
        window.scrollTo({ top: spot.current.y && stage.getBoundingClientRect().top + window.scrollY + spot.current.y * scale, behavior });
      },
      reducedMotion() ? 0 : 470,
    );
    return () => clearTimeout(id);
  }, [view]);
  const memX = encEnd + AFTER + 8 + (layers - 1 - block.enc) * ENC.thin;
  const lastX = decEnd + AFTER + 8 + (layers - 1 - block.dec) * DEC.thin;
  const list = decTop + Math.max(0, (decH - 10 * LIST.pitch - 18) / 2);

  /* What is lit */
  const lit = (k: Kind): { q?: number; k?: number } => {
    if (!over) return {};
    if ('kind' in over) {
      if (over.kind === k) return { q: over.q < (k === 'encSelf' ? n : t) ? over.q : undefined, k: over.k };
      if (k === 'encSelf') return over.kind === 'decCross' ? { q: over.k, k: over.k } : {};
      return over.kind === 'encSelf' ? {} : { q: over.q < t ? over.q : undefined };
    }
    if (over.side === 'enc') return k === 'encSelf' ? { q: over.i, k: over.i } : k === 'decCross' ? { k: over.i } : {};
    return k === 'encSelf' || over.i >= t ? {} : { q: over.i, k: k === 'decSelf' ? over.i : undefined };
  };
  const L = { encSelf: lit('encSelf'), decSelf: lit('decSelf'), decCross: lit('decCross') };
  const busyE = L.encSelf.q !== undefined;
  const busyD = L.decCross.q !== undefined;
  const onE = (i: number) => !busyE || i === L.encSelf.q || i === L.encSelf.k;
  const onD = (i: number) => !busyD || i === L.decCross.q || i === L.decSelf.k;
  const fade = (...keep: Zoom[]) => zoom !== null && !keep.includes(zoom);
  const names = { encSelf: [src, src], decSelf: [tgt, tgt], decCross: [tgt, src] } as const;

  const mlp = (end: number, count: number, y: (i: number) => number, s: typeof E, q: number | undefined, z: Zoom, to: number) => (
    <g className="tf-g" data-dim={fade(z) || undefined}>
      {range(count).map((i) => (
        <g key={i}>
          <path className="tf-band" data-state={mark(q !== undefined, i === q)} fill="var(--tf-p-soft)" d={ribbon(end + 30, y(i) - s.bar / 2, s.bar, end + 62, y(i) - s.tall / 2, s.tall)} />
          <path className="tf-band" data-state={mark(q !== undefined, i === q)} fill="url(#gp-back)" d={ribbon(end + 72, y(i) - s.tall / 2, s.tall, end + 104, y(i) - s.bar / 2, s.bar)} />
          <rect className="tf-band" data-state={mark(q !== undefined, i === q)} x={end + 112} y={y(i) - s.bar / 2} width={Math.max(0, to - end - 112)} height={s.bar} fill="var(--tf-flow)" />
        </g>
      ))}
    </g>
  );
  const bars = (key: string, x: number, w: number, h: number, cls: string, count: number, y: (i: number) => number, on: (i: number) => boolean, ...keep: Zoom[]) =>
    range(count).map((i) => <At key={`${key}${i}`} x={x} y={y(i) - h / 2} w={w} h={h} className={`tf-bar tf-bar--${cls}`} dim={fade(...keep) || !on(i)} />);
  const thins = (sideName: 'enc' | 'dec') => {
    const lane = sideName === 'enc' ? ENC : DEC;
    const [open, top, high, wide] = sideName === 'enc' ? [block.enc, TOP, encH, encEnd + AFTER - encOpen] : [block.dec, decTop, decH, decEnd + AFTER - decOpen];
    const kinds: Kind[] = sideName === 'enc' ? ['encSelf'] : ['decSelf', 'decCross'];
    const count = full[kinds[0]][0].length;
    const step = high / count;
    const size = Math.min(25, step - 3);
    return range(layers).map((b) =>
      b === open ? null : (
        <At key={`${sideName}${b}`} x={at(lane, b, open, wide)} y={top - 24} w={lane.thin} h={high + 24} className="gp-thin" dim={fade()}>
          <button type="button" className="gp-thin-name" style={{ height: 20, fontSize: 12 }} data-nav="" tabIndex={-1} aria-label={`Open ${sideName === 'enc' ? 'encoder' : 'decoder'} block ${b + 1}`} onClick={() => onBlock(sideName, b)}>
            {b + 1}
          </button>
          {kinds.map((k, c) =>
            full[k][b].map((s, h) => {
              const [rows, cols] = k === 'encSelf' ? [n, n] : k === 'decSelf' ? [slots, slots] : [slots, n];
              return <Mini key={`${k}${h}`} share={s} rows={rows} cols={cols} upTo={k === 'encSelf' ? n : t} w={size} h={size} x={(lane.thin - kinds.length * (size + 3) + 3) / 2 + c * (size + 3)} y={24 + h * step + (step - size) / 2} label={`${NAME[k]}, ${sideName === 'enc' ? 'encoder' : 'decoder'} block ${b + 1}, head ${h + 1}`} onOpen={() => onBlock(sideName, b, k, h)} />;
            }),
          )}
        </At>
      ),
    );
  };
  const pager = (sideName: 'enc' | 'dec', x: number, y: number, keep: Zoom[]) => (
    <At x={x} y={y} className="gp-block t5-block" dim={fade(...keep)}>
      <b>
        {sideName === 'enc' ? 'Encoder' : 'Decoder'} block {block[sideName] + 1} of {layers}
      </b>
      <button type="button" data-nav={block[sideName] ? '' : undefined} tabIndex={-1} aria-label={`${sideName === 'enc' ? 'Encoder' : 'Decoder'}: block before`} disabled={!block[sideName]} onClick={() => onBlock(sideName, block[sideName] - 1)}>
        <Arrow d="M10 3L5 8l5 5" />
      </button>
      <button type="button" data-nav={block[sideName] < layers - 1 ? '' : undefined} tabIndex={-1} aria-label={`${sideName === 'enc' ? 'Encoder' : 'Decoder'}: next block`} disabled={block[sideName] === layers - 1} onClick={() => onBlock(sideName, block[sideName] + 1)}>
        <Arrow d="M6 3l5 5-5 5" />
      </button>
    </At>
  );
  const tokens = (sideName: 'enc' | 'dec', list: string[], y: (i: number) => number, p: number, font: number, on: (i: number) => boolean) =>
    list.map((name, i) => (
      <At key={`${sideName}t${i}`} x={2} y={y(i) - Math.min(22, p) / 2} dim={fade('embed') || !on(i)} className="gp-at">
        <button
          type="button"
          className="tf-token gp-token"
          style={{ height: Math.min(22, p), fontSize: font }}
          data-nav=""
          tabIndex={-1}
          data-now={(sideName === 'dec' && i === t - 1) || undefined}
          aria-label={`${sideName === 'enc' ? 'Input' : 'Written'} token ${i + 1}, ${name}. Open its numbers`}
          onClick={() => onToken(sideName, i)}
          onPointerEnter={() => setOver({ side: sideName, i })}
          onPointerLeave={() => setOver(null)}
          onFocus={(ev) => ev.currentTarget.matches(':focus-visible') && setOver({ side: sideName, i })}
          onBlur={() => setOver(null)}
        >
          {name}
        </button>
      </At>
    ));
  const press = (k: Kind) => (big === k ? onZoom(zoom === k ? null : k) : onBig(k));

  return (
    <Stage width={W} height={H} label="T5: the encoder above, the decoder below, the next piece on the right" onBack={() => onZoom(null)}>
      <Wires width={W} height={H}>
        <Defs />
        <g className="tf-g" data-dim={fade() || undefined}>
          {range(n).map((i) => (
            <g key={i}>
              <rect className="tf-band" data-state={mark(busyE, onE(i))} x={118} y={encY(i) - E.bar / 2} width={encOpen - 118} height={E.bar} fill="var(--tf-flow)" />
              <path className="tf-band" data-state={mark(busyE, onE(i))} fill="var(--tf-flow)" d={ribbon(encOpen, encY(i) - E.bar / 2, E.bar, encOpen + 16, encY(i) - E.tall / 2, E.tall)} />
            </g>
          ))}
          {range(t).map((i) => (
            <g key={i}>
              <rect className="tf-band" data-state={mark(busyD, onD(i))} x={118} y={decY(i) - D.bar / 2} width={decOpen - 118} height={D.bar} fill="var(--tf-flow)" />
              <path className="tf-band" data-state={mark(busyD, onD(i))} fill="var(--tf-flow)" d={ribbon(decOpen, decY(i) - D.bar / 2, D.bar, decOpen + 16, decY(i) - D.tall / 2, D.tall)} />
            </g>
          ))}
        </g>
        {(
          [
            [TOP, encOpen + 6, encEnd + 24, 'encSelf'],
            [TOP, encEnd + 28, encEnd + 108, 'encMlp'],
            [decTop, decOpen + 6, selfEnd + 22, 'decSelf'],
            [decTop, selfEnd + 26, decEnd + 24, 'decCross'],
            [decTop, decEnd + 28, decEnd + 108, 'decMlp'],
          ] as const
        ).map(([y, a, b, z]) => (
          <path key={z} className="tf-residual" data-dim={fade(z) || undefined} d={`M${a} ${y}V${y - 8}q0 -6 6 -6H${b - 6}q6 0 6 6V${y}`} />
        ))}
      </Wires>
      {KINDS.map((k) => (
        <div key={k}>
          {[2, 1].map((s) => (
            <At key={s} x={g[k].x + s * 4} y={g[k].y + s * 4} w={g[k].w} h={g[k].h} className="tf-sheet gp-at" dim={fade(k)} />
          ))}
          <At x={g[k].x} y={g[k].y} w={g[k].w} h={g[k].h} className="tf-sheet tf-sheet--front gp-at" dim={fade(k)} />
        </div>
      ))}
      <Wires width={W} height={H} over>
        <PanelWires g={g.encSelf} share={share.encSelf} rows={n} cols={n} {...L.encSelf} mixed={L.encSelf.q ?? pairs.encSelf.q} qIn={(i) => [encOpen + 26, encY(i) - E.tall / 3]} kIn={(i) => [encOpen + 26, encY(i)]} vIn={(i) => [encOpen + 26, encY(i) + E.tall / 3]} fan={E.tall / 3 - 0.5} out={(i) => [encEnd + 22, encY(i)]} dim={fade('encSelf')} />
        <PanelWires g={g.decSelf} share={share.decSelf} rows={t} cols={t} {...L.decSelf} mixed={L.decSelf.q ?? t - 1} qIn={(i) => [decOpen + 26, decY(i) - D.tall / 3]} kIn={(i) => [decOpen + 26, decY(i)]} vIn={(i) => [decOpen + 26, decY(i) + D.tall / 3]} fan={D.tall / 3 - 0.5} out={(i) => [selfEnd + 18, decY(i)]} dim={fade('decSelf')} />
        <PanelWires g={g.decCross} share={share.decCross} rows={t} cols={n} {...L.decCross} mixed={L.decCross.q ?? t - 1} qIn={(i) => [selfEnd + 26, decY(i)]} from={(i) => [memX + 10, encY(i)]} fan={D.bar} out={(i) => [decEnd + 22, decY(i)]} dim={fade('decCross')} />
        {mlp(encEnd, n, encY, E, L.encSelf.q, 'encMlp', memX)}
        {mlp(decEnd, t, decY, D, L.decCross.q, 'decMlp', lastX)}
        <g className="tf-g" data-dim={fade('next') || undefined}>
          {answers.map((a, i) => (
            <path key={i} fill="var(--tf-q)" opacity={0.4 + 0.6 * a.p} d={ribbon(lastX + 8, decY(t - 1) - D.bar / 2 + (i * D.bar) / answers.length, D.bar / answers.length, LIST.x - 2, list + (i + 0.5) * LIST.pitch - 1 - a.p * 7, 2 + a.p * 14)} />
          ))}
        </g>
      </Wires>

      {pager('enc', 8, 4, ['encMlp'])}
      {pager('dec', 8, decTop - 56, ['decMlp'])}
      <Title x={g.encSelf.x} y={TOP - 42} w={encW} name={NAME.encSelf} active={big === 'encSelf'} onClick={() => press('encSelf')} dim={fade('encSelf')} />
      <Title x={encEnd + 32} y={TOP - 42} w={72} name="MLP" active={zoom === 'encMlp'} onClick={() => onZoom('encMlp')} dim={fade('encMlp')} />
      <Title x={g.decSelf.x} y={decTop - 42} w={selfW} name={selfW < 200 ? 'Masked self-att.' : NAME.decSelf} active={big === 'decSelf'} onClick={() => press('decSelf')} dim={fade('decSelf')} />
      <Title x={g.decCross.x} y={decTop - 42} w={crossW} name={NAME.decCross} active={big === 'decCross'} onClick={() => press('decCross')} dim={fade('decCross')} />
      <Title x={decEnd + 32} y={decTop - 42} w={72} name="MLP" active={zoom === 'decMlp'} onClick={() => onZoom('decMlp')} dim={fade('decMlp')} />
      <Title x={LIST.x} y={list - 32} w={LIST.w} name="Next piece" active={zoom === 'next'} onClick={() => onZoom(zoom === 'next' ? null : 'next')} dim={fade('next')} />
      {thins('enc')}
      {thins('dec')}
      {tokens('enc', src, encY, encP, E.font, onE)}
      {tokens('dec', tgt, decY, decP, D.font, onD)}
      {range(slots - t).map((i) => (
        <At key={i} x={58} y={decY(t + i) - 1} w={46} h={2} className="tf-slot" dim={zoom !== null} />
      ))}
      {bars('a', 110, 8, E.bar, 'in', n, encY, onE, 'embed')}
      {bars('b', 110, 8, D.bar, 'in', t, decY, onD, 'embed')}
      {bars('c', encOpen + 16, 10, E.tall, 'qkv', n, encY, onE, 'encSelf')}
      {bars('d', decOpen + 16, 10, D.tall, 'qkv', t, decY, onD, 'decSelf')}
      {KINDS.map((k) => (
        <PanelParts
          key={k}
          g={g[k]}
          name={NAME[k]}
          share={share[k]}
          full={full[k][k === 'encSelf' ? block.enc : block.dec]}
          rowNames={names[k][0]}
          colNames={names[k][1]}
          head={heads[k]}
          masked={k === 'decSelf'}
          cross={k === 'decCross'}
          open={o[k]}
          {...L[k]}
          pair={pairs[k]}
          dim={fade(k)}
          onOver={(c) => setOver(c && { kind: k, ...c })}
          onPair={(c) => onPair(k, c)}
          onHead={(h) => onHead(k, h)}
          onOpen={() => press(k)}
        />
      ))}
      {bars('e', encEnd + 22, 8, E.bar, 'p', n, encY, (i) => !busyE || i === L.encSelf.q, 'encSelf', 'encMlp')}
      {bars('f', encEnd + 62, 10, E.tall, 'p', n, encY, (i) => !busyE || i === L.encSelf.q, 'encMlp')}
      {bars('g', encEnd + 104, 8, E.bar, 'out', n, encY, (i) => !busyE || i === L.encSelf.q, 'encMlp')}
      {bars('h', memX, 10, E.tall, 'kv', n, encY, (i) => !busyE || i === L.encSelf.q, 'decCross')}
      {bars('i', selfEnd + 18, 8, D.bar, 'out', t, decY, (i) => !busyD || i === L.decCross.q, 'decCross')}
      {bars('j', decEnd + 22, 8, D.bar, 'p', t, decY, (i) => !busyD || i === L.decCross.q, 'decCross', 'decMlp')}
      {bars('k', decEnd + 62, 10, D.tall, 'p', t, decY, (i) => !busyD || i === L.decCross.q, 'decMlp')}
      {bars('l', decEnd + 104, 8, D.bar, 'out', t, decY, (i) => !busyD || i === L.decCross.q, 'decMlp')}
      {range(t).map((i) => (
        <At key={i} x={lastX} y={decY(i) - D.bar / 2} w={8} h={D.bar} className="tf-bar tf-bar--out" dim={fade('next')} style={i === t - 1 ? undefined : { filter: 'opacity(0.35)' }} />
      ))}
      <At x={memX - 126} y={TOP - 48} w={140} className="t5-to gp-at" dim={fade('decCross')}>
        to every decoder block
      </At>
      {answers.map((a, i) => (
        <At key={i} x={LIST.x} y={list + i * LIST.pitch + 1} w={LIST.w} className="gp-prob" dim={fade('next')}>
          <button type="button" data-nav="" tabIndex={-1} data-best={a.chosen || undefined} aria-label={`${a.name}, ${pct(a.p)}. Open the sum`} onClick={() => onZoom('next')}>
            <b>{a.name}</b>
            <span>
              <i style={{ transform: `scaleX(${Math.max(0.005, a.p)})` }} />
            </span>
            <small>{a.p < 0.001 ? '<0.1%' : pct(a.p)}</small>
          </button>
        </At>
      ))}
      <At x={LIST.x} y={list + 10 * LIST.pitch + 2} w={LIST.w} className="gp-rest" dim={fade('next')}>
        {rest}
      </At>
      <At x={1092} y={8} w={340} className="t5-side" dim={fade('decCross')}>
        {side}
      </At>
      {children}
    </Stage>
  );
}
