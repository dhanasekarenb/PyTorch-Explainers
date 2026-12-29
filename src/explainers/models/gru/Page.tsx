import { useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { softmax, topK } from '../../engine/math';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { Key, Player, num, pct, reducedMotion, usePack } from '../../ui';
import { Article } from './Article';
import { PART, PartCard, ProbCard, type PartId } from './Cards';
import { cleanText, countRight, runGru, type GruMeta, type GruStep, type Hold, type HoldId } from './gru';
import './gru.css';

/* Board, in design pixels */
const W = 1440;
const H = 740;
const LEFT = 30;
const RIGHT = 1150;
const OPEN = 760;
const MEM = { y: 72, h: 120 };
const MID = MEM.y + MEM.h / 2;
const ROW = 40;
const ROWS = 10;
/* Inside the opened cell: centres of the parts and of the three sums */
const GATE = { y: 292, size: 96 };
const LOW = GATE.y + GATE.size;
const RESET = 168;
const UPDATE = 338;
const IDEA = 520;
const MIX = { x: 168, y: 478, size: 90 };
const MIX_MID = MIX.y + MIX.size / 2;
const CUT = 392;
/* The two small charts of every letter */
const BLEND_BAR = { y: 246, h: 110 };
const RESET_BAR = { y: 430, h: 110 };

const MAX = 30;
const EXAMPLES = ['the default val', 'return a list of the ', 'if the file does not exis', 'this method is call'];
const show = (c: string) => (c === ' ' ? 'space' : c === '\n' ? 'end' : c);
const stepName = (s: GruStep, i: number) => (i === 0 ? 'start' : show(s.char));
const mean = (a: Float32Array) => a.reduce((s, v) => s + v, 0) / a.length;
const share = (v: number) => `${Math.round(v * 100)}%`;
type Mode = 'normal' | HoldId;
type Open = PartId | 'probs' | null;

const HOLDS: Record<HoldId, { hold: Hold; name: string; what: string }> = {
  update1: { hold: { update: 1 }, name: 'update gate stuck at 1', what: 'Everything old is kept, so nothing is ever written. The memory stays empty and every guess is the same.' },
  update0: { hold: { update: 0 }, name: 'update gate stuck at 0', what: 'The new idea replaces the whole memory at every letter.' },
  reset1: { hold: { reset: 1 }, name: 'reset gate stuck at 1', what: 'Every new idea hears all of the old memory.' },
  reset0: { hold: { reset: 0 }, name: 'reset gate stuck at 0', what: 'Every new idea is made from the letter alone.' },
};

export default function Page() {
  const { pack, gate } = usePack<GruMeta>('gru/model');
  return pack ? <Explainer pack={pack} /> : <>{gate}</>;
}

/** The cell whose value moves the most: the most to see when the page opens. */
function widestCell(steps: GruStep[]): number {
  const range = Array.from({ length: 64 }, (_, k) => {
    const v = steps.map((s) => s.h[k]);
    return Math.max(...v) - Math.min(...v);
  });
  return range.indexOf(Math.max(...range));
}

const TOUR: Array<TourStep & { open: Open }> = [
  {
    open: null,
    title: 'A memory with two gates',
    text: 'This GRU reads text one letter at a time and guesses the next letter. Everything flows from left to right. Every coloured square is a real number.',
  },
  {
    open: null,
    title: 'One cell, used again and again',
    text: 'Each letter at the bottom goes through the same cell. One letter is opened large. Click another letter and the opening glides there.',
  },
  {
    open: 'old',
    title: 'One memory',
    text: 'The wide band on top is the memory: 64 numbers that travel through the whole text. Blue is positive and red is negative. An LSTM carries two such rows of numbers. A GRU carries only this one.',
  },
  {
    open: 'mixed',
    title: 'Mixed memory',
    text: 'To make a new idea, the cell first looks at the old memory. It multiplies all 64 numbers by learned weights and adds them up.',
  },
  {
    open: 'reset',
    title: 'Reset gate',
    text: 'The reset gate is 64 numbers from 0 to 1. The mixed memory is multiplied by them. Near 0, the new idea ignores the past.',
  },
  {
    open: 'idea',
    title: 'New idea',
    text: 'What got through the reset gate and the letter are added and squeezed to between −1 and 1. This is what the step would like to remember.',
  },
  {
    open: 'update',
    title: 'Update gate',
    text: 'One gate does two jobs. It says how much old memory to keep, and the rest is filled with the new idea. In PyTorch, 1 means keep the old. Many texts write it the other way round.',
  },
  {
    open: 'new',
    title: 'The blend',
    text: 'Old memory × gate, plus new idea × the rest. The two bands always fill the full height again. The result is the new memory, and it is also the output.',
  },
  {
    open: 'probs',
    title: 'The next letter',
    left: true,
    text: 'The memory becomes one score per letter. Softmax turns the scores into chances that add up to 100%. Change the temperature to make it bolder or wilder.',
  },
  {
    open: null,
    title: 'Now break it',
    left: true,
    text: 'In the strip above, set Gates to one that is stuck. The whole text is read again with that change. The small marks on the bars show the normal chances.',
  },
];

/** Which parts a part exchanges numbers with. The rest fades. */
const NEAR: Record<PartId, PartId[]> = {
  old: ['old', 'mixed', 'reset', 'update', 'new'],
  mixed: ['old', 'mixed', 'reset', 'idea'],
  reset: ['old', 'mixed', 'reset', 'idea'],
  update: ['old', 'update', 'idea', 'new'],
  idea: ['mixed', 'reset', 'idea', 'new'],
  new: ['old', 'update', 'idea', 'new'],
};

/** The zoom card sits beside the opened cell, on the side with room, and never on top of it. */
const cardAt = (x: number) => (x > W - OPEN - 350 ? Math.max(6, x - 350) : x + OPEN + 10);

function Explainer({ pack }: { pack: Pack<GruMeta> }) {
  const { meta } = pack;
  const [raw, setRaw] = useState(EXAMPLES[0]);
  const [at, setAt] = useState(EXAMPLES[0].length);
  const [mode, setMode] = useState<Mode>('normal');
  const [temp, setTemp] = useState(1);
  const [open, setOpen] = useState<Open>(null);
  const [near, setNear] = useState<PartId | null>(null);
  const [cell, setCell] = useState(() => widestCell(runGru(pack, EXAMPLES[0])));
  const [over, setOver] = useState<number | null>(null);

  const text = cleanText(meta, raw).slice(0, MAX);
  const hold: Hold = mode === 'normal' ? {} : HOLDS[mode].hold;
  const normal = useMemo(() => runGru(pack, text), [pack, text]);
  const steps = useMemo(() => (mode === 'normal' ? normal : runGru(pack, text, HOLDS[mode].hold)), [pack, text, mode, normal]);
  const n = steps.length;
  const step = Math.min(at, n - 1);
  const cur = steps[step];
  // A few mixed numbers grow far larger than the rest. Full colour at the 95th percentile keeps the others visible.
  const limit = useMemo(() => {
    const all = steps.flatMap((s) => Array.from(s.mixed, Math.abs)).sort((a, b) => a - b);
    return Math.max(1, Math.ceil(all[Math.floor(all.length * 0.95)]));
  }, [steps]);

  const setText = (next: string) => {
    setRaw(next);
    setAt(cleanText(meta, next).slice(0, MAX).length);
  };
  const addLetter = () => {
    const p = softmax(steps[n - 1].logits, temp);
    let r = Math.random();
    let i = 0;
    while (i < p.length - 1 && (r -= p[i]) > 0) i++;
    // A line end finishes the sentence: there is no such key in the box, so take the best real letter.
    const c = meta.chars[i] === '\n' ? topK(p, 2).map((t) => meta.chars[t.index]).find((x) => x !== '\n')! : meta.chars[i];
    setText(text + c);
  };

  const k = over ?? cell;
  const spot: Cell = { row: Math.floor(k / 8), col: k % 8 };
  const cw = Math.min(48, (RIGHT - LEFT - OPEN) / Math.max(1, n - 1));
  const X = LEFT + step * cw;
  const xOf = (i: number) => LEFT + i * cw + (i > step ? OPEN - cw : 0);
  const lit = near ?? (open && open !== 'probs' ? open : null);
  const dim = (...ids: PartId[]) => open === 'probs' || (lit !== null && !ids.some((id) => NEAR[lit].includes(id)));
  const wire = (id: PartId, from?: PartId) => (open === 'probs' ? 'off' : lit === null ? 'idle' : lit === id || (from && lit === from) ? 'on' : 'off');

  const part = (id: PartId, cx: number, y: number, size: number, data: Float32Array, scale: 'signed' | 'share', lim: number) => (
    <Neuron
      x={cx - size / 2}
      y={y}
      size={size}
      data={data}
      rows={8}
      cols={8}
      scale={scale}
      limit={lim}
      label={`${PART[id].name}: ${num(data[k])}. Open the maths`}
      dim={dim(id)}
      active={open === id}
      window={spot}
      onOpen={() => {
        setCell(k);
        setOpen(open === id ? null : id);
      }}
      onOver={(on) => {
        setNear(on ? id : null);
        if (!on) setOver(null);
      }}
      onCell={(c) => setOver(c.row * 8 + c.col)}
    />
  );
  const kept = mean(cur.update);
  const heard = mean(cur.reset);

  /* Next letter */
  const probs = softmax(cur.logits, temp);
  const usual = softmax(normal[step].logits, temp);
  const best = topK(probs, ROWS);
  const score = countRight(meta, steps);
  const was = countRight(meta, normal);
  const rowY = (i: number) => 96 + i * ROW;
  const guessDim = open !== null && open !== 'probs';

  // On a narrow screen the board scrolls: keep what was just opened in view.
  const root = useRef<HTMLDivElement>(null);
  const seen = open === 'probs' ? 760 : open ? cardAt(X) : X;
  useEffect(() => {
    const stage = root.current?.querySelector('.nx-stage');
    if (!stage || stage.scrollWidth <= stage.clientWidth) return;
    stage.scrollTo({ left: (seen - 8) * (stage.scrollWidth / W), behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [seen]);

  const controls = (
    <>
      <span className="gru-field">
        <select
          aria-label="Examples"
          value=""
          onChange={(ev) => {
            setText(EXAMPLES[Number(ev.target.value)]);
            setOpen(null);
          }}
        >
          <option value="" disabled>
            Examples
          </option>
          {EXAMPLES.map((e, i) => (
            <option key={e} value={i}>
              {e}
            </option>
          ))}
        </select>
        <input
          type="text"
          aria-label="Your text"
          value={raw}
          maxLength={MAX}
          autoComplete="off"
          autoCapitalize="off"
          spellCheck={false}
          placeholder="Type some text"
          onChange={(ev) => setText(ev.target.value)}
        />
        <button type="button" className="gru-add" disabled={text.length >= MAX} onClick={addLetter}>
          Add letter
        </button>
      </span>
      <label className="gru-control">
        Temperature
        <input type="range" aria-label="Temperature" min={0.2} max={2} step={0.1} value={temp} onChange={(ev) => setTemp(Number(ev.target.value))} />
        <span className="xp-num">{temp.toFixed(1)}</span>
      </label>
      <label className="gru-control">
        Gates
        <select aria-label="Gates" value={mode} onChange={(ev) => setMode(ev.target.value as Mode)}>
          <option value="normal">work normally</option>
          {(Object.keys(HOLDS) as HoldId[]).map((id) => (
            <option key={id} value={id}>
              {HOLDS[id].name}
            </option>
          ))}
        </select>
      </label>
      {cleanText(meta, raw).length !== raw.length && <span className="xp-label">The model only knows a to z, spaces and . , ’</span>}
    </>
  );

  const lane = { w: X - LEFT, hidden: step * cw < 180, dim: open === 'probs', className: 'gru-lane' };
  return (
    <NetPage
      title="GRU Explainer"
      tagline="One memory, two gates, letter by letter"
      kind="live"
      controls={controls}
      tour={TOUR}
      onTour={(s) => setOpen(s === null ? null : TOUR[s].open)}
      article={<Article meta={meta} />}
    >
      <div className="gru" ref={root}>
        <Stage width={W} height={H} label="GRU reading your text" onBack={() => setOpen(null)}>
          {/* The memory that runs through the whole text, and the fan to the guesses */}
          <Wires width={W} height={H}>
            <rect x={LEFT} y={MEM.y} width={RIGHT - LEFT} height={MEM.h} className="gru-flow" />
            {best.map((b, i) => (
              <Wire
                key={i}
                d={curve(RIGHT, MEM.y + 12 + i * 10.6, 1196, rowY(i) + 10)}
                color="var(--g-mem)"
                width={1 + probs[b.index] * 9}
                state={guessDim ? 'off' : 'idle'}
              />
            ))}
          </Wires>
          <At x={LEFT} y={46} {...lane}>
            Memory
          </At>
          <At x={LEFT} y={BLEND_BAR.y - 24} {...lane}>
            <i style={{ background: 'var(--g-mem)' }} /> old kept <i style={{ background: 'var(--g-idea)' }} /> new
          </At>
          <At x={LEFT} y={RESET_BAR.y - 24} {...lane}>
            <i style={{ background: 'var(--g-reset)' }} /> reset gate open
          </At>

          {/* One thin slice per letter */}
          {steps.map((s, i) =>
            i === step ? null : <Slice key={i} x={xOf(i)} w={Math.max(4, cw - 2)} s={s} name={stepName(s, i)} k={k} dim={open === 'probs'} onOpen={() => setAt(i)} />,
          )}
          {steps.map((s, i) => {
            const on = i === step;
            return (
              <At key={i} x={on ? X + 272 : xOf(i)} y={on ? 632 : 648} className="gru-letter" dim={open === 'probs'}>
                <button
                  type="button"
                  data-nav=""
                  tabIndex={-1}
                  data-on={on || undefined}
                  aria-current={on || undefined}
                  aria-label={`Letter ${i} of ${n - 1}: ${stepName(s, i)}`}
                  title={stepName(s, i)}
                  style={{ width: on ? 56 : Math.max(10, cw - 1), fontSize: on && i === 0 ? 16 : undefined }}
                  onClick={() => setAt(i)}
                >
                  {i === 0 ? (on ? 'start' : '|') : s.char === ' ' ? '␣' : s.char}
                </button>
              </At>
            );
          })}

          {/* The opened cell */}
          <At x={X} y={26} w={OPEN} h={594} className="gru-panel" />
          <At x={X} y={0} w={OPEN} h={H} className="gru-open">
            <CellWires kept={kept} heard={heard} wire={wire} dim={dim} />
            <Label x={76} y={44} name="Old memory" dim={dim('old')} />
            {part('old', 76, MEM.y, MEM.h, cur.hPrev, 'signed', 1)}
            {part('new', 684, MEM.y, MEM.h, cur.h, 'signed', 1)}
            <Label x={684} y={44} name="New memory" dim={dim('new')} />
            <Label x={684} y={198} w={140} name="also the output" dim={dim('new')} />
            {part('reset', RESET, GATE.y, GATE.size, cur.reset, 'share', 1)}
            {part('update', UPDATE, GATE.y, GATE.size, cur.update, 'share', 1)}
            {part('idea', IDEA, GATE.y, GATE.size, cur.idea, 'signed', 1)}
            {part('mixed', MIX.x, MIX.y, MIX.size, cur.mixed, 'signed', limit)}
            <Label x={RESET} y={256} name="Reset gate" size={`lets ${share(heard)} through`} dim={dim('reset')} />
            <Label x={UPDATE} y={LOW + 5} name="Update gate" size={`keeps ${share(kept)}`} dim={dim('update')} />
            <Label x={IDEA + 104} y={322} w={100} name="New idea" size={`fills ${share(1 - kept)}`} dim={dim('idea')} />
            <Label x={MIX.x} y={MIX.y + MIX.size + 5} name="Mixed memory" dim={dim('mixed')} />
            <At x={UPDATE + 38} y={MID + 38} dim={dim('update')} className="gru-times">
              gate
            </At>
            <At x={UPDATE + 74} y={214} dim={dim('update')} className="gru-times">
              1 − gate
            </At>
            <Op x={UPDATE} y={MID} sign="×" dim={dim('update')} />
            <Op x={IDEA} y={240} sign="×" dim={dim('update', 'idea')} />
            <Op x={IDEA} y={MID} sign="+" dim={dim('new')} />
            <Op x={CUT} y={MIX_MID} sign="×" dim={dim('reset')} />
          </At>

          {/* Guesses */}
          <At x={1196} y={36} w={224} dim={guessDim} className="gru-guess-head">
            <b>Next letter</b>
            <button type="button" data-nav="" tabIndex={-1} aria-expanded={open === 'probs'} onClick={() => setOpen(open === 'probs' ? null : 'probs')}>
              {open === 'probs' ? 'Hide maths' : 'Show maths'}
            </button>
          </At>
          <At x={1196} y={66} w={224} dim={guessDim} className="gru-after">
            after “{step === 0 ? 'start' : steps.slice(Math.max(1, step - 14), step + 1).map((s) => s.char).join('')}”
          </At>
          {best.map((b, i) => (
            <At key={i} x={1196} y={rowY(i)} w={224} dim={guessDim} className="gru-prob">
              <button type="button" data-nav="" tabIndex={-1} title="Add this letter to the text" disabled={meta.chars[b.index] === '\n' || step >= MAX} onClick={() => setText(text.slice(0, step) + meta.chars[b.index])}>
                <span>{show(meta.chars[b.index])}</span>
                <i>
                  <em style={{ transform: `scaleX(${probs[b.index]})` }} />
                  {mode !== 'normal' && <u style={{ left: `${usual[b.index] * 100}%` }} />}
                </i>
                <span>{pct(probs[b.index])}</span>
              </button>
            </At>
          ))}
          {mode !== 'normal' && (
            <At x={1196} y={rowY(ROWS) + 2} w={228} className="gru-verdict" dim={guessDim}>
              <p>{HOLDS[mode].what}</p>
              <table>
                <thead>
                  <tr>
                    <th scope="col">Right first guesses</th>
                    <th scope="col">Now</th>
                    <th scope="col">Normal</th>
                  </tr>
                </thead>
                <tbody>
                  {n > 1 && (
                    <tr>
                      <th scope="row">Your text, of {score.of}</th>
                      <td>{score.right}</td>
                      <td>{was.right}</td>
                    </tr>
                  )}
                  <tr>
                    <th scope="row">Unseen test text</th>
                    <td>{share(meta.held[mode].top1)}</td>
                    <td>{share(meta.top1)}</td>
                  </tr>
                </tbody>
              </table>
            </At>
          )}

          <At x={LEFT} y={692} className="gru-player">
            <Player step={step} count={n} onStep={setAt} name="Letter" />
          </At>
          <At x={560} y={700} className="gru-keys">
            <span>
              Memory, idea <Key low="−1" high="1" />
            </span>
            <span>
              Mixed <Key low={`−${limit}`} high={`${limit}`} />
            </span>
            <span>
              Gates <Key scale="share" />
            </span>
          </At>

          {open && open !== 'probs' && (
            <PartCard id={open} x={cardAt(X)} pack={pack} steps={steps} step={step} k={k} hold={hold} names={steps.map(stepName)} onCell={setCell} onClose={() => setOpen(null)} />
          )}
          {open === 'probs' && <ProbCard x={760} logits={cur.logits} temp={temp} chars={meta.chars} onClose={() => setOpen(null)} />}
        </Stage>
      </div>
    </NetPage>
  );
}

function Slice({ x, w, s, name, k, dim, onOpen }: { x: number; w: number; s: GruStep; name: string; k: number; dim: boolean; onOpen: () => void }) {
  const kept = BLEND_BAR.h * mean(s.update);
  const heard = RESET_BAR.h * mean(s.reset);
  return (
    <>
      <Neuron x={x} y={MEM.y} size={w} height={MEM.h} rows={64} cols={1} data={s.h} limit={1} dim={dim} window={{ row: k, col: 0 }} label={`Memory after ${name}. Open this letter`} onOpen={onOpen} />
      <At x={x} y={BLEND_BAR.y} w={w} dim={dim} className="gru-mini">
        <svg width={w} height={RESET_BAR.y + RESET_BAR.h - BLEND_BAR.y} aria-hidden="true">
          <rect width={w} height={kept} style={{ fill: 'var(--g-mem)' }} />
          <rect y={kept} width={w} height={BLEND_BAR.h - kept} style={{ fill: 'var(--g-idea)' }} />
          <rect y={RESET_BAR.y - BLEND_BAR.y} width={w} height={RESET_BAR.h} style={{ fill: 'var(--sunk)' }} />
          <rect y={RESET_BAR.y - BLEND_BAR.y + RESET_BAR.h - heard} width={w} height={heard} style={{ fill: 'var(--g-reset)' }} />
        </svg>
      </At>
    </>
  );
}

function Op({ x, y, sign, dim }: { x: number; y: number; sign: string; dim: boolean }) {
  return (
    <At x={x - 14} y={y - 14} dim={dim} className="gru-op">
      <svg viewBox="0 0 28 28" width="28" height="28" aria-hidden="true">
        <circle cx="14" cy="14" r="12.5" />
        <path d={sign === '+' ? 'M14 8v12M8 14h12' : 'M10 10l8 8M18 10l-8 8'} />
      </svg>
    </At>
  );
}

/** A band between two places that may change thickness: sideways (by its top edge) or upwards (by its middle). */
const across = (x1: number, t1: number, h1: number, x2: number, t2: number, h2: number) => {
  const m = (x1 + x2) / 2;
  return `M${x1} ${t1}C${m} ${t1} ${m} ${t2} ${x2} ${t2}V${t2 + h2}C${m} ${t2 + h2} ${m} ${t1 + h1} ${x1} ${t1 + h1}Z`;
};
const upright = (x1: number, y1: number, w1: number, x2: number, y2: number, w2: number) => {
  const m = (y1 + y2) / 2;
  return `M${x1 - w1 / 2} ${y1}C${x1 - w1 / 2} ${m} ${x2 - w2 / 2} ${m} ${x2 - w2 / 2} ${y2}H${x2 + w2 / 2}C${x2 + w2 / 2} ${m} ${x1 + w1 / 2} ${m} ${x1 + w1 / 2} ${y1}Z`;
};
const rise = (x1: number, y1: number, x2: number, y2: number) => `M${x1} ${y1}C${x1} ${(y1 + y2) / 2} ${x2} ${(y1 + y2) / 2} ${x2} ${y2}`;

function CellWires({ kept, heard, wire, dim }: { kept: number; heard: number; wire: (id: PartId, from?: PartId) => 'idle' | 'on' | 'off'; dim: (...ids: PartId[]) => boolean }) {
  // Thickness is real. What the update gate keeps and what the new idea adds always fill the memory band exactly.
  const keep = MEM.h * kept;
  const fill = MEM.h - keep;
  const through = 60 * heard;
  const rest = 18 * (1 - kept);
  const top = MEM.y;
  const cls = (name: string, ...ids: PartId[]) => `gru-band gru-band--${name}${dim(...ids) ? ' gru-band--off' : ''}`;
  return (
    <Wires width={OPEN} height={H}>
      {/* The memory band: full, cut by the update gate, topped up by the new idea */}
      <path d={across(136, top, MEM.h, UPDATE - 60, top, MEM.h)} className={cls('mem', 'old')} />
      <path d={across(UPDATE - 60, top, MEM.h, UPDATE, MID - keep / 2, keep)} className={cls('mem', 'old')} />
      <path d={across(UPDATE, MID - keep / 2, keep, IDEA - 40, MID - keep / 2, keep)} className={cls('mem', 'update')} />
      <path d={across(IDEA - 40, MID - keep / 2, keep, 624, top, keep)} className={cls('mem', 'new')} />
      {fill > 1 && (
        <path d={`M${IDEA - fill / 2} 240V${MID}C${IDEA + 20} ${MID + 6} ${IDEA + 40} ${top + keep} 624 ${top + keep}V${top + MEM.h}C${IDEA + fill / 2 + 30} ${top + MEM.h} ${IDEA + fill / 2} ${top + MEM.h + 10} ${IDEA + fill / 2} 240Z`} className={cls('idea', 'new')} />
      )}
      <path d={across(744, top, MEM.h, OPEN, top, MEM.h)} className={cls('mem', 'new')} />
      {/* The new idea on its way up, cut to what the update gate leaves over */}
      <path d={upright(IDEA, GATE.y, GATE.size, IDEA, 240, fill)} className={cls('idea', 'idea')} />
      <path d={upright(UPDATE, GATE.y, GATE.size, UPDATE, MID, Math.max(6, 60 * kept))} className={cls('update', 'update')} />
      <path d={`M${UPDATE + 48} 304C${UPDATE + 110} 304 ${UPDATE + 100} ${240 - rest} ${IDEA} ${240 - rest}V${240 + rest}C${UPDATE + 126} ${240 + rest} ${UPDATE + 120} 376 ${UPDATE + 48} 376Z`} className={cls('update', 'update')} />
      {/* The old memory on its way to the new idea, cut by the reset gate */}
      <path d={`M46 192V${MIX_MID - 15}Q46 ${MIX_MID + 15} 76 ${MIX_MID + 15}H${MIX.x - 45}V${MIX_MID - 15}H84Q76 ${MIX_MID - 15} 76 ${MIX_MID - 23}V192Z`} className={cls('mem', 'mixed')} />
      <path d={across(MIX.x + 45, MIX_MID - 30, 60, CUT - 50, MIX_MID - 30, 60)} className={cls('mem', 'mixed')} />
      <path d={across(CUT - 50, MIX_MID - 30, 60, CUT, MIX_MID - through / 2, through)} className={cls('mem', 'mixed')} />
      <path d={upright(RESET, LOW, GATE.size, CUT, MIX_MID, Math.max(4, 24 * heard))} className={cls('reset', 'reset')} />
      <path d={`M${CUT} ${MIX_MID - through / 2}C${IDEA - 30 - through / 2} ${MIX_MID - through / 2} ${IDEA - through / 2} ${MIX_MID - 40} ${IDEA - through / 2} ${LOW}H${IDEA + through / 2}C${IDEA + through / 2} ${MIX_MID} ${IDEA - 10} ${MIX_MID + through / 2} ${CUT} ${MIX_MID + through / 2}Z`} className={cls('mem', 'mixed')} />
      {/* Who feeds whom: the letter goes to all three, the memory also to both gates */}
      {(
        [
          ['reset', rise(300, 632, RESET + 24, LOW), 'var(--g-reset)', undefined],
          ['update', rise(300, 632, UPDATE, 428), 'var(--g-update)', undefined],
          ['idea', `M328 655C500 655 ${IDEA + 36} 600 ${IDEA + 36} ${LOW}`, 'var(--g-idea)', undefined],
          ['reset', `M62 192C62 300 80 340 ${RESET - 48} 340`, 'var(--g-reset)', 'old'],
          ['update', `M128 192C128 262 268 196 ${UPDATE - 48} 316`, 'var(--g-update)', 'old'],
        ] as const
      ).map(([id, d, color, from], i) => (
        <Wire key={i} d={d} state={wire(id, from)} color={color} width={2.5} flow={wire(id, from) === 'on'} />
      ))}
    </Wires>
  );
}
