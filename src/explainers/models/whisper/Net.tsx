import { useEffect, useRef, useState, type ReactNode } from 'react';
import { At, Neuron, Stage, Wires, ribbon } from '../../net';
import { pct, reducedMotion } from '../../ui';
import { Arrow, type Answer } from '../gpt2/Board';
import { limitOf } from '../gpt2/Cards';
import { Defs, Mini, Title, mark, range } from '../gpt2/panel';
import type { Pack } from '../../engine/pack';
import { Pieces, Spectrogram, TimeAxis, Wave, type Clip, type Piece, type Picture } from '../tacotron2/sound';
import { STEP, type Look, type Run } from './run';

export const W = 1440;
export const H = 836;
/** Sound, encoder and cross-attention share one time axis. */
export const X0 = 430;
export const XW = 610;
const RIGHT = X0 + XW;
const WAVE = { y: 8, h: 50 };
const SAID = { y: 62, h: 22 };
const SPEC = { y: 96, h: 92 };
const CONV = { y: 208, h: 38 };
const ENC = { y: 266, h: 26, step: 35 };
const ENC_END = ENC.y + 3 * ENC.step + ENC.h;
const MY = 492;
const MAP_H = 286;
const [LEFT, THIN, SIDE] = [128, 34, 130];
const MLP = 1052;
const LIST = { x: 1258, w: 178, pitch: 26 };
/** A share this large gets the full colour: one step is only 0.02 s, so shares are small. */
export const FULL = 0.3;
export type Zoom = 'sound' | 'conv' | 'encoder' | 'self' | 'cross' | 'sum' | 'next' | 'times' | 'noise' | 'off' | null;
const CHANNELS = 24;

export function Net({ p, clip, picture, layers, names, slots, looks, back, near, enc, encHead, dec, head, selfHead, moment, zoom, focus, answers, rest, pieces, side, onEnc, onDec, onZoom, onMoment, onRow, children }: {
  p: Pack<Run>;
  clip: Clip;
  picture: Picture;
  layers: number;
  /** Start signs and what is written so far. */
  names: string[];
  slots: number;
  looks: Look[][];
  back: Float32Array;
  /** One encoder head: groups × groups. */
  near: (b: number, h: number) => Float32Array;
  enc: number;
  encHead: number;
  dec: number;
  head: number;
  selfHead: number;
  /** The step that is followed up to the sound. */
  moment: number;
  zoom: Zoom;
  /** What a phone brings into view. */
  focus: 'sound' | 'encoder' | 'cross' | 'next';
  answers: Answer[];
  rest: string;
  pieces: Piece[];
  side: ReactNode;
  onEnc: (b: number, h: number) => void;
  onDec: (b: number, h: number) => void;
  onZoom: (z: Zoom) => void;
  onMoment: (row: number, step: number) => void;
  onRow: (i: number) => void;
  children?: ReactNode;
}) {
  const S = p.meta;
  const N = S.frames;
  const t = names.length;
  const G = S.groups;
  const pitch = Math.min(22, MAP_H / slots);
  const [over, setOver] = useState<{ q: number; k?: number } | null>(null);
  const [square, setSquare] = useState<{ row: number; col: number } | null>(null);
  const q = over && over.q < t ? over.q : t - 1;
  const busy = !!over && over.q < t;
  const now = looks[dec][head];
  const row = now.share.subarray(q * N, (q + 1) * N);
  const spot = over?.k ?? moment;
  const y = (i: number) => MY + (i + 0.5) * pitch;
  const x = (step: number) => X0 + (step / N) * XW;
  const bar = Math.min(12, pitch - 3);
  const sx = LEFT + dec * THIN + 10;
  const sy = MY + (pitch * slots - SIDE) / 2;
  const small = SIDE / slots;
  const lastX = MLP + 72 + (layers - 1 - dec) * THIN;
  const list = MY + Math.max(0, (pitch * slots - 10 * LIST.pitch - 18) / 2);
  const fade = (...keep: Zoom[]) => zoom !== null && !keep.includes(zoom);
  const press = (z: Zoom) => onZoom(zoom === z ? null : z);
  const conv = p.get('conv2').data;
  const waves = p.get('enc').data;

  // On a phone the board is wider than the screen: bring the part that is talked about into view, across and down.
  const view = `${focus} ${zoom} ${dec} ${enc}`;
  const seen = useRef(view);
  useEffect(() => {
    if (seen.current === view) return;
    seen.current = view;
    const stage = document.querySelector('.nx-stage');
    if (!stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    const scale = stage.scrollWidth / W;
    const behavior = reducedMotion() ? 'auto' : 'smooth';
    if (zoom) {
      window.scrollTo({ top: 0, behavior });
      return;
    }
    const [left, top] = { sound: [X0 - 150, 0], encoder: [RIGHT - 160, 0], cross: [X0 - 20, MY - 90], next: [LIST.x - 330, MY - 90] }[focus];
    stage.scrollTo({ left: left * scale, behavior });
    window.scrollTo({ top: top && stage.getBoundingClientRect().top + window.scrollY + top * scale, behavior });
  }, [view]);

  /** Steps that are looked at together: one line for each eighth of a second or so. */
  const lines = range(G).map((g) => {
    const from = g * 8;
    const to = Math.min(N, from + 8);
    let sum = 0;
    for (let i = from; i < to; i++) sum += row[i];
    return { at: x((from + to) / 2), sum };
  });
  const bars = (key: string, bx: number, w: number, h: number, cls: string, ...keep: Zoom[]) =>
    range(t).map((i) => <At key={`${key}${i}`} x={bx} y={y(i) - h / 2} w={w} h={h} className={`tf-bar tf-bar--${cls}`} dim={fade(...keep) || (busy && i !== q)} />);
  const label = (ly: number, name: string, z: Zoom, active: boolean, onClick: () => void) => <Title x={X0 - 196} y={ly} w={186} name={name} active={active} dim={fade(z)} onClick={onClick} />;
  const seconds = (step: number) => `${(step * STEP).toFixed(2)} s`;
  const tight = pitch < 14;

  return (
    <Stage width={W} height={H} label="Whisper: the sound and its encoder above, the writing decoder below, on one time axis" onBack={() => onZoom(null)}>
      <Wires width={W} height={H}>
        <Defs />
        {/* Down through the encoder */}
        {[
          [WAVE.y + WAVE.h + 28, SPEC.y, 'sound'],
          [SPEC.y + SPEC.h, CONV.y, 'conv'],
          [CONV.y + CONV.h, ENC.y, 'encoder'],
          ...range(layers - 1).map((b) => [ENC.y + b * ENC.step + ENC.h, ENC.y + (b + 1) * ENC.step, 'encoder'] as const),
        ].map(([a, b, z], i) => (
          <rect key={i} x={X0} y={a as number} width={XW} height={(b as number) - (a as number)} fill="var(--tf-flow)" opacity={0.55} className="tf-g" data-dim={fade(z as Zoom) || undefined} />
        ))}
        {/* Keys and values fall down to the writing half */}
        <g className="tf-g" data-dim={fade('cross') || undefined}>
          {lines.map((l, i) => (
            <g key={i}>
              <path className="tf-line" stroke="var(--tf-k)" data-state={undefined} d={`M${l.at - 2} ${ENC_END}V${MY}`} />
              <path fill="none" stroke="var(--tf-v)" opacity={0.85} strokeWidth={Math.max(0.6, l.sum * (XW / G) * 0.9)} d={`M${l.at + 1} ${ENC_END}V${MY}`} />
            </g>
          ))}
        </g>
        <g className="tf-g" data-dim={fade('encoder') || undefined}>
          {(['q', 'k', 'v'] as const).map((c, i) => (
            <path key={c} fill={`url(#gp-${c})`} d={ribbon(RIGHT, ENC.y + enc * ENC.step + 2 + i * 8, 6, 1092, 116 + i * 74, 40)} />
          ))}
        </g>
        <g className="tf-g" data-dim={fade('self', 'cross') || undefined}>
          {range(t).map((i) => (
            <g key={i}>
              <rect className="tf-band" data-state={mark(busy, i === q)} x={118} y={y(i) - bar / 2} width={sx - 130} height={bar} fill="var(--tf-flow)" />
              <path className="tf-band" data-state={mark(busy, i === q)} fill="var(--tf-flow)" d={ribbon(sx - 13, y(i) - bar / 2, bar, sx + 10, sy + i * small, small)} />
              <path className="tf-band" data-state={mark(busy, i === q)} fill="url(#gp-q)" d={ribbon(sx + 10 + SIDE, sy + i * small, small, sx + SIDE + 44, y(i) - bar / 2, bar)} />
              <rect className="tf-band" data-state={mark(busy, i === q)} x={sx + SIDE + 44} y={y(i) - bar / 2} width={X0 - sx - SIDE - 44} height={bar} fill="var(--tf-q)" opacity={0.9} />
            </g>
          ))}
        </g>
        <g className="tf-g" data-dim={fade('sum') || undefined}>
          {range(t).map((i) => (
            <g key={i}>
              <rect className="tf-band" data-state={mark(busy, i === q)} x={RIGHT} y={y(i) - bar / 2} width={12} height={bar} fill="var(--tf-p)" opacity={0.6} />
              <path className="tf-band" data-state={mark(busy, i === q)} fill="var(--tf-p-soft)" d={ribbon(MLP + 6, y(i) - bar / 2, bar, MLP + 28, y(i) - pitch / 2 + 0.5, pitch - 1)} />
              <path className="tf-band" data-state={mark(busy, i === q)} fill="url(#gp-back)" d={ribbon(MLP + 36, y(i) - pitch / 2 + 0.5, pitch - 1, MLP + 60, y(i) - bar / 2, bar)} />
              <rect className="tf-band" data-state={mark(busy, i === q)} x={MLP + 60} y={y(i) - bar / 2} width={lastX - MLP - 60} height={bar} fill="var(--tf-flow)" />
            </g>
          ))}
        </g>
        <g className="tf-g" data-dim={fade('next') || undefined}>
          {answers.map((a, i) => (
            <path key={i} fill="var(--tf-q)" opacity={0.4 + 0.6 * a.p} d={ribbon(lastX + 8, y(t - 1) - bar / 2 + (i * bar) / answers.length, bar / answers.length, LIST.x - 2, list + (i + 0.5) * LIST.pitch - 1 - a.p * 7, 2 + a.p * 14)} />
          ))}
        </g>
      </Wires>

      {/* The sound */}
      <At x={X0} y={WAVE.y} dim={fade('sound', 'times')}>
        <Wave data={clip.sound.channels[0]} rate={clip.sound.rate} w={XW} h={WAVE.h} label={`Sound wave, ${S.seconds.toFixed(2)} seconds`} clip={clip} />
      </At>
      <At x={X0} y={SAID.y} dim={fade('times')}>
        <Pieces pieces={pieces} clip={clip} to={S.seconds} w={XW} h={SAID.h} picked={pieces.length - 1} label="Written words at the moment they were said" />
      </At>
      <At x={X0} y={SPEC.y} dim={fade('sound', 'conv')}>
        <Spectrogram picture={picture} w={XW} h={SPEC.h} to={S.seconds} clip={clip} label="Spectrogram: time runs right, pitch runs up, deeper blue is louder" />
      </At>
      <Neuron x={X0} y={CONV.y} size={XW} height={CONV.h} data={conv} rows={CHANNELS} cols={N} limit={limitOf(conv)} label="After two convolutions, 24 of 384 numbers. Open the sum" dim={fade('conv')} onOpen={() => onZoom('conv')} />
      {range(layers).map((b) => (
        <Neuron key={b} x={X0} y={ENC.y + b * ENC.step} size={XW} height={ENC.h} data={waves.subarray(b * CHANNELS * N, (b + 1) * CHANNELS * N)} rows={CHANNELS} cols={N} limit={2.5} label={`Encoder block ${b + 1}, 24 of 384 numbers`} active={b === enc} dim={fade('encoder')} onOpen={() => onEnc(b, encHead)} />
      ))}
      <At x={X0} y={ENC_END + 2} dim={fade('encoder', 'sound')}>
        <TimeAxis to={S.seconds} w={XW} />
      </At>
      {label(WAVE.y + 10, 'Sound wave', 'sound', zoom === 'sound', () => press('sound'))}
      {label(SPEC.y + 30, 'Spectrogram', 'sound', zoom === 'sound', () => press('sound'))}
      {label(CONV.y + 5, 'Two convolutions', 'conv', zoom === 'conv', () => press('conv'))}
      {range(layers).map((b) => (
        <div key={b}>{label(ENC.y + b * ENC.step - 1, `Encoder block ${b + 1}`, 'encoder', b === enc, () => onEnc(b, encHead))}</div>
      ))}
      <Wires width={W} height={H} over>
        {/* What one encoder step has seen of the sound */}
        <g className="tf-g" data-dim={fade('cross', 'conv') || undefined}>
          <path className="wh-see" d={`M${x(spot)} ${CONV.y + CONV.h}V${CONV.y}L${x(Math.max(0, spot - 1))} ${SPEC.y + SPEC.h}V${SPEC.y}M${x(spot + 1)} ${CONV.y + CONV.h}V${CONV.y}L${x(Math.min(N, spot + 1.5))} ${SPEC.y + SPEC.h}V${SPEC.y}`} />
          <path className="wh-see" d={`M${x(spot + 0.5)} ${CONV.y + CONV.h}V${ENC_END}`} />
          <path className="wh-see wh-see--now" d={`M${x(spot + 0.5)} ${ENC_END}V${y(q)}`} />
        </g>
      </Wires>
      <At x={8} y={8} w={216} className="wh-side" dim={zoom !== null}>
        {side}
      </At>

      {/* Attention among the moments of the sound */}
      {[2, 1].map((s) => (
        <At key={s} x={1092 + s * 4} y={42 + s * 4} w={332} h={352} className="tf-sheet gp-at" dim={fade('encoder')} />
      ))}
      <At x={1092} y={42} w={332} h={352} className="tf-sheet tf-sheet--front gp-at" dim={fade('encoder')} />
      <Title x={1092} y={8} w={332} name={`Self-attention, encoder block ${enc + 1}`} active={zoom === 'encoder'} dim={fade('encoder')} onClick={() => press('encoder')} />
      <Neuron x={1150} y={76} size={216} data={near(enc, encHead)} rows={G} cols={G} scale="share" limit={0.6} label="Which moments look at which. Open all heads" dim={fade('encoder')} onOpen={() => onZoom('encoder')} onCell={setSquare} onOver={(o) => !o && setSquare(null)} />
      <At x={1150} y={54} w={216} className="gp-small wh-mid" dim={fade('encoder')}>
        looked at, over time →
      </At>
      <At x={1026} y={175} w={216} className="gp-small wh-mid wh-turn" dim={fade('encoder')}>
        ← moments that look
      </At>
      <At x={1098} y={298} w={320} className="gp-small wh-mid" dim={fade('encoder')}>
        {square ? (
          <>
            {seconds(square.row * 8)} takes <b>{pct(near(enc, encHead)[square.row * G + square.col])}</b> from {seconds(square.col * 8)}
          </>
        ) : (
          'one square is 0.16 s'
        )}
      </At>
      <At x={1126} y={322} w={264} h={64} className="gp-strip" dim={fade('encoder')}>
        {range(6).map((h) => (
          <Mini key={h} share={near(enc, h)} rows={G} cols={G} upTo={G} w={38} h={38} x={h * 44 + 3} y={0} label={`Encoder block ${enc + 1}, head ${h + 1}`} active={h === encHead} onOpen={() => onEnc(enc, h)} />
        ))}
        <span style={{ top: 44 }}>
          Head <b>{encHead + 1}</b> of 6
        </span>
      </At>

      {/* The writing half */}
      <At x={8} y={MY - 44} className="gp-block t5-block" dim={zoom !== null}>
        <b>Decoder block {dec + 1} of {layers}</b>
        <button type="button" data-nav={dec ? '' : undefined} tabIndex={-1} aria-label="Block before" disabled={!dec} onClick={() => onDec(dec - 1, head)}>
          <Arrow d="M10 3L5 8l5 5" />
        </button>
        <button type="button" data-nav={dec < layers - 1 ? '' : undefined} tabIndex={-1} aria-label="Next block" disabled={dec === layers - 1} onClick={() => onDec(dec + 1, head)}>
          <Arrow d="M6 3l5 5-5 5" />
        </button>
      </At>
      <Title x={sx - 10} y={sy - 42} w={SIDE + 40} name="Look back" active={zoom === 'self'} dim={fade('self')} onClick={() => press('self')} />
      <Title x={X0 + XW / 2 - 90} y={MY - 40} w={180} name="Look at the sound" active={zoom === 'cross'} dim={fade('cross')} onClick={() => press('cross')} />
      <Title x={MLP - 10} y={MY - 40} w={82} name="MLP" active={zoom === 'sum'} dim={fade('sum')} onClick={() => press('sum')} />
      <Title x={LIST.x} y={list - 34} w={LIST.w} name="Next piece" active={zoom === 'next'} dim={fade('next')} onClick={() => press('next')} />
      {names.map((name, i) => (
        <At key={i} x={2} y={y(i) - Math.min(22, pitch) / 2} dim={fade('self', 'cross') || (busy && i !== q)} className="gp-at">
          <button type="button" className="tf-token gp-token" style={{ height: Math.min(22, pitch), fontSize: tight ? 11.5 : 14 }} data-nav="" tabIndex={-1} data-now={i === t - 1 || undefined} aria-label={`Row ${i + 1}, ${name}. See where it looks`} onClick={() => onRow(i)} onPointerEnter={() => setOver({ q: i })} onPointerLeave={() => setOver(null)}>
            {name}
          </button>
        </At>
      ))}
      {range(slots - t).map((i) => (
        <At key={i} x={58} y={y(t + i) - 1} w={46} h={2} className="tf-slot" dim={zoom !== null} />
      ))}
      {bars('a', 110, 8, bar, 'in', 'self')}
      <At x={sx} y={sy - 10} w={SIDE + 20} h={SIDE + 20} className="tf-sheet tf-sheet--front gp-at" dim={fade('self')} />
      <Neuron x={sx + 10} y={sy} size={SIDE} data={back} rows={slots} cols={slots} scale="share" limit={1} upTo={t * slots} label={`Masked self-attention, block ${dec + 1}, head ${selfHead + 1}. Open the sum`} dim={fade('self')} onOpen={() => onZoom('self')} />
      <Neuron x={X0} y={MY} size={XW} height={pitch * slots} data={now.share} rows={slots} cols={N} scale="share" limit={FULL} upTo={t * N} window={{ row: q, col: 0, w: N }} label={`Cross-attention, block ${dec + 1}, head ${head + 1}: rows are written pieces, columns are moments of the sound. Open the sum`} dim={fade('cross')} onOpen={() => (over?.k !== undefined && over.q < t ? onMoment(over.q, over.k) : onZoom('cross'))} onCell={(c) => setOver({ q: c.row, k: c.col })} onOver={(o) => !o && setOver(null)} />
      {bars('b', MLP, 7, bar, 'p', 'cross', 'sum')}
      {bars('c', MLP + 28, 8, pitch - 2, 'p', 'sum')}
      {bars('d', lastX, 8, bar, 'out', 'next')}
      {range(layers).map((b) =>
        b === dec ? null : (
          <At key={b} x={b < dec ? LEFT + b * THIN - 6 : MLP + 68 + (b - dec - 1) * THIN} y={MY - 22} w={THIN} h={pitch * slots + 22} className="gp-thin" dim={zoom !== null}>
            <button type="button" className="gp-thin-name" style={{ height: 20, fontSize: 12 }} data-nav="" tabIndex={-1} aria-label={`Open decoder block ${b + 1}`} onClick={() => onDec(b, head)}>
              {b + 1}
            </button>
            {looks[b].map((l, h) => (
              <Mini key={h} share={l.share} rows={slots} cols={N} upTo={t} w={28} h={36} x={3} y={26 + h * ((pitch * slots) / 6)} label={`Look at the sound, decoder block ${b + 1}, head ${h + 1}`} onOpen={() => onDec(b, h)} />
            ))}
          </At>
        ),
      )}
      <At x={X0} y={MY + pitch * slots + 14} w={XW} h={34} className="gp-strip" dim={fade('cross')}>
        {looks[dec].map((l, h) => (
          <Mini key={h} share={l.share} rows={slots} cols={N} upTo={t} w={62} h={28} x={h * 68} y={0} label={`Look at the sound, block ${dec + 1}, head ${h + 1}`} active={h === head} onOpen={() => onDec(dec, h)} />
        ))}
        <span style={{ top: 5, left: 414, right: 0, textAlign: 'left' }}>
          {over?.k !== undefined && over.q < t ? (
            <>
              “{names[over.q]}”: <b>{pct(row[over.k])}</b> from {seconds(over.k)}
            </>
          ) : (
            <>
              Head <b>{head + 1}</b> of 6. {pct(now.late[q])} on silence after
            </>
          )}
        </span>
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
      {children}
    </Stage>
  );
}
