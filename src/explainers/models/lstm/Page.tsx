import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { softmax, topK } from '../../engine/math';
import { cleanText, runLstm, type LstmMeta, type LstmStep } from '../../engine/lstm';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { Key, Player, num, pct, reducedMotion, usePack } from '../../ui';
import { PART, PartCard, ProbCard, type PartId } from './Cards';
import { runChanged, scoreRun, type Change } from './variant';
import './lstm.css';

/* Board, in design pixels */
const W = 1440;
const H = 740;
const LEFT = 30;
const RIGHT = 1150;
const OPEN = 760;
const MEM = { y: 72, h: 104 };
const OUT = { y: 500, h: 90 };
const ROW = 40;
const ROWS = 10;

const MAX = 30;
const EXAMPLES = ['the default val', 'return a list of the ', 'if the file does not exis', 'this method is call'];
export const show = (c: string) => (c === ' ' ? 'space' : c === '\n' ? 'end' : c);
const stepName = (s: LstmStep, i: number) => (i === 0 ? 'start' : show(s.char));
const whole = (n: number) => n.toLocaleString('en');
const mean = (a: Float32Array) => a.reduce((s, v) => s + v, 0) / a.length;
type Mode = 'normal' | 'never' | 'always' | 'wipe';
type Open = PartId | 'probs' | null;

export default function Page() {
  const { pack, gate } = usePack<LstmMeta>('lstm/model');
  return pack ? <Explainer pack={pack} /> : <>{gate}</>;
}

/** The cell whose value moves the most: the most to see when the page opens. */
function widestCell(steps: LstmStep[]): number {
  const range = Array.from({ length: 64 }, (_, k) => {
    const v = steps.map((s) => s.c[k]);
    return Math.max(...v) - Math.min(...v);
  });
  return range.indexOf(Math.max(...range));
}

const TOUR: Array<TourStep & { open: Open }> = [
  {
    open: null,
    title: 'A network with a memory',
    text: 'This LSTM reads text one letter at a time and guesses the next letter. Everything flows from left to right. Every coloured square is a real number.',
  },
  {
    open: null,
    title: 'One cell, used again and again',
    text: 'Each letter at the bottom goes through the same cell. One letter is opened large. Click another letter and the opening glides there.',
  },
  {
    open: 'old',
    title: 'The memory',
    text: 'The wide band on top is the memory: 64 numbers that travel through the whole text. Blue is positive and red is negative. Each thin stripe is the memory after one letter.',
  },
  {
    open: 'forget',
    title: 'Forget gate',
    text: 'The letter and the last output make 64 numbers from 0 to 1. The old memory is multiplied by them. 1 keeps a number and 0 erases it.',
  },
  {
    open: 'idea',
    title: 'New idea',
    text: 'The same letter also suggests 64 new values for the memory, each from −1 to 1.',
  },
  {
    open: 'input',
    title: 'Input gate',
    text: 'The input gate decides how much of each new value is stored. Then the result is added to the memory.',
  },
  {
    open: 'new',
    title: 'New memory',
    left: true,
    text: 'What was kept plus what was added is the new memory. Adding, not replacing, is what lets an LSTM remember for longer.',
  },
  {
    open: 'out',
    title: 'Output',
    left: true,
    text: 'The output gate picks which parts of the memory to show now. The output makes the guess, and also goes to the next letter.',
  },
  {
    open: 'probs',
    title: 'The next letter',
    left: true,
    text: 'The output becomes one score per letter. Softmax turns the scores into chances that add up to 100%. Change the temperature to make it bolder or wilder.',
  },
  {
    open: null,
    title: 'Now break it',
    text: 'In the strip above, set Memory to “never forget” or “wipe it here”. The whole text is read again with that change, and the small marks on the bars show the normal chances.',
  },
];

/** Which parts a part exchanges numbers with. The rest fades. */
const NEAR: Record<PartId, PartId[]> = {
  last: ['last', 'forget', 'input', 'idea', 'show'],
  old: ['old', 'forget', 'new'],
  forget: ['last', 'forget', 'old', 'new'],
  input: ['last', 'input', 'idea', 'new'],
  idea: ['last', 'input', 'idea', 'new'],
  new: ['old', 'forget', 'input', 'idea', 'new', 'out'],
  show: ['last', 'show', 'new', 'out'],
  out: ['new', 'show', 'out'],
};

/** The zoom card sits beside the opened cell, on the side with room, and never on top of it. */
const cardAt = (x: number) => (x > W - OPEN - 350 ? Math.max(6, x - 350) : x + OPEN + 10);

function Explainer({ pack }: { pack: Pack<LstmMeta> }) {
  const { meta } = pack;
  const [raw, setRaw] = useState(EXAMPLES[0]);
  const [at, setAt] = useState(EXAMPLES[0].length);
  const [mode, setMode] = useState<Mode>('normal');
  const [wipeAt, setWipeAt] = useState(0);
  const [temp, setTemp] = useState(1);
  const [open, setOpen] = useState<Open>(null);
  const [near, setNear] = useState<PartId | null>(null);
  const [cell, setCell] = useState(() => widestCell(runLstm(pack, EXAMPLES[0])));
  const [over, setOver] = useState<number | null>(null);

  const text = cleanText(meta, raw).slice(0, MAX);
  const normal = useMemo(() => runLstm(pack, text), [pack, text]);
  const n = normal.length;
  const step = Math.min(at, n - 1);
  const wipe = Math.min(wipeAt, n - 1);
  const steps = useMemo(() => {
    const change: Change = mode === 'never' ? { forget: 1 } : mode === 'always' ? { forget: 0 } : mode === 'wipe' ? { wipeAt: wipe } : {};
    return mode === 'normal' ? normal : runChanged(pack, text, change);
  }, [pack, text, mode, wipe, normal]);
  const cur = steps[step];
  // A few cells grow far larger than the rest. Full colour at the 95th percentile keeps the others visible.
  const limit = useMemo(() => {
    const all = steps.flatMap((s) => Array.from(s.c, Math.abs)).sort((a, b) => a - b);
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
  const wire = (...ids: PartId[]) => (open === 'probs' ? 'off' : lit === null ? 'idle' : ids.includes(lit) ? 'on' : 'off');

  const part = (id: PartId, x: number, y: number, size: number, data: Float32Array, scale: 'signed' | 'share', lim: number, value: string) => (
    <Neuron
      x={x}
      y={y}
      size={size}
      data={data}
      rows={8}
      cols={8}
      scale={scale}
      limit={lim}
      label={`${PART[id].name}: ${value}. Open the maths`}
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
  const gates = [mean(cur.forget), mean(cur.input), mean(cur.output)];

  /* Next letter */
  const probs = softmax(cur.logits, temp);
  const usual = softmax(normal[step].logits, temp);
  const best = topK(probs, ROWS);
  const score = scoreRun(meta, steps);
  const was = scoreRun(meta, normal);
  const rowY = (i: number) => 96 + i * ROW;

  // On a narrow screen the board scrolls: keep what was just opened in view.
  const root = useRef<HTMLDivElement>(null);
  const seen = open === 'probs' ? 760 : open ? cardAt(X) : X;
  useEffect(() => {
    const stage = root.current?.querySelector('.nx-stage');
    if (!stage || stage.scrollWidth <= stage.clientWidth) return;
    // One frame later: on the first draw the board does not have its final size yet.
    const f = requestAnimationFrame(() => stage.scrollTo({ left: (seen - 8) * (stage.scrollWidth / W), behavior: reducedMotion() ? 'auto' : 'smooth' }));
    return () => cancelAnimationFrame(f);
  }, [seen]);

  const cardX = cardAt(X);
  const controls = (
    <>
      <span className="lstm-field">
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
        <button type="button" className="lstm-add" disabled={text.length >= MAX} onClick={addLetter}>
          Add letter
        </button>
      </span>
      <label className="lstm-control">
        Temperature
        <input type="range" aria-label="Temperature" min={0.2} max={2} step={0.1} value={temp} onChange={(ev) => setTemp(Number(ev.target.value))} />
        <span className="xp-num">{temp.toFixed(1)}</span>
      </label>
      <label className="lstm-control">
        Memory
        <select
          aria-label="Memory"
          value={mode}
          onChange={(ev) => {
            setMode(ev.target.value as Mode);
            setWipeAt(step);
          }}
        >
          <option value="normal">works normally</option>
          <option value="never">never forgets</option>
          <option value="always">always forgets</option>
          <option value="wipe">wiped once, here</option>
        </select>
      </label>
      {cleanText(meta, raw).length !== raw.length && <span className="xp-label">The model only knows a to z, spaces and . , ’</span>}
    </>
  );

  return (
    <NetPage
      title="LSTM Explainer"
      tagline="Watch a memory grow, letter by letter"
      kind="live"
      controls={controls}
      tour={TOUR}
      onTour={(s) => setOpen(s === null ? null : TOUR[s].open)}
      article={<Article meta={meta} />}
    >
      <div className="lstm" ref={root}>
        <Stage width={W} height={H} label="LSTM reading your text" onBack={() => setOpen(null)}>
          {/* The two flows that run through the whole text, and the fan to the guesses */}
          <Wires width={W} height={H}>
            <rect x={LEFT} y={MEM.y} width={RIGHT - LEFT} height={MEM.h} className="lstm-flow-mem" />
            <rect x={LEFT} y={OUT.y} width={RIGHT - LEFT} height={OUT.h} className="lstm-flow-out" />
            {best.map((b, i) => (
              <Wire
                key={i}
                d={curve(RIGHT, OUT.y + 10 + i * 7.8, 1196, rowY(i) + 10)}
                color="var(--l-out)"
                width={1 + probs[b.index] * 9}
                state={open === null || open === 'probs' ? 'idle' : 'off'}
              />
            ))}
          </Wires>
          <At x={LEFT} y={28} w={X - LEFT} hidden={step * cw < 120} className="lstm-lane">
            Memory
          </At>
          <At x={LEFT} y={238} w={X - LEFT} hidden={step * cw < 120} className="lstm-lane">
            Gates, average open
          </At>
          <At x={LEFT} y={OUT.y + OUT.h + 6} w={X - LEFT} hidden={step * cw < 120} className="lstm-lane">
            Output
          </At>

          {/* One thin slice per letter */}
          {steps.map((s, i) =>
            i === step ? null : (
              <Slice key={i} x={xOf(i)} w={Math.max(4, cw - 2)} s={s} name={stepName(s, i)} limit={limit} k={k} dim={open === 'probs'} onOpen={() => setAt(i)} />
            ),
          )}
          {steps.map((s, i) => {
            const on = i === step;
            const w = on ? 56 : Math.max(10, cw - 1);
            return (
              <At key={i} x={on ? X + 188 : xOf(i)} y={on ? 632 : 648} className="lstm-letter" dim={open === 'probs'}>
                <button
                  type="button"
                  data-nav=""
                  tabIndex={-1}
                  data-on={on || undefined}
                  data-wipe={(mode === 'wipe' && i === wipe) || undefined}
                  aria-current={on || undefined}
                  aria-label={`Letter ${i} of ${n - 1}: ${stepName(s, i)}`}
                  title={stepName(s, i)}
                  style={{ width: w, fontSize: on && i === 0 ? 16 : undefined }}
                  onClick={() => setAt(i)}
                >
                  {i === 0 ? (on ? 'start' : '|') : s.char === ' ' ? '␣' : s.char}
                </button>
              </At>
            );
          })}

          {/* The opened cell */}
          <At x={X} y={26} w={OPEN} h={594} className="lstm-panel" />
          <At x={X} y={0} w={OPEN} h={H} className="lstm-open">
            <CellWires cur={cur} wire={wire} dim={dim} />
            <Label x={68} y={42} name="Old memory" size={mode === 'wipe' && step === wipe ? 'wiped to 0' : undefined} dim={dim('old')} />
            {part('old', 16, MEM.y, 104, cur.cPrev, 'signed', limit, num(cur.cPrev[k]))}
            {part('new', 640, MEM.y, 104, cur.c, 'signed', limit, num(cur.c[k]))}
            <Label x={692} y={42} name="New memory" dim={dim('new')} />
            {part('forget', 130, 290, 96, cur.forget, 'share', 1, num(cur.forget[k]))}
            {part('input', 262, 290, 96, cur.input, 'share', 1, num(cur.input[k]))}
            {part('idea', 394, 290, 96, cur.candidate, 'signed', 1, num(cur.candidate[k]))}
            {part('show', 526, 290, 96, cur.output, 'share', 1, num(cur.output[k]))}
            <Label x={178} y={392} name="Forget gate" size={`keeps ${Math.round(gates[0] * 100)}%`} dim={dim('forget')} />
            <Label x={310} y={392} name="Input gate" size={`stores ${Math.round(gates[1] * 100)}%`} dim={dim('input')} />
            <Label x={442} y={392} name="New idea" size="what to store" dim={dim('idea')} />
            <Label x={574} y={392} name="Output gate" size={`shows ${Math.round(gates[2] * 100)}%`} dim={dim('show')} />
            {part('last', 16, OUT.y, 90, cur.hPrev, 'signed', 1, num(cur.hPrev[k]))}
            {part('out', 647, OUT.y, 90, cur.h, 'signed', 1, num(cur.h[k]))}
            <Label x={61} y={594} name="Last output" dim={dim('last')} />
            <Label x={692} y={594} name="Output" dim={dim('out')} />
            <Op x={178} y={124} sign="×" dim={dim('forget')} />
            <Op x={376} y={222} sign="×" dim={dim('input')} />
            <Op x={376} y={124} sign="+" dim={dim('input', 'forget')} />
            <Op x={692} y={432} sign="×" dim={dim('show')} />
            <At x={704} y={262} dim={dim('out')} className="lstm-tanh">
              tanh
            </At>
          </At>

          {/* Guesses */}
          <At x={1196} y={36} w={224} dim={open !== null && open !== 'probs'} className="lstm-guess-head">
            <b>Next letter</b>
            <button type="button" data-nav="" tabIndex={-1} aria-expanded={open === 'probs'} onClick={() => setOpen(open === 'probs' ? null : 'probs')}>
              {open === 'probs' ? 'Hide maths' : 'Show maths'}
            </button>
          </At>
          <At x={1196} y={66} w={224} dim={open !== null && open !== 'probs'} className="lstm-after">
            after “{step === 0 ? 'start' : steps.slice(Math.max(1, step - 14), step + 1).map((s) => s.char).join('')}”
          </At>
          {best.map((b, i) => (
            <At key={i} x={1196} y={rowY(i)} w={224} dim={open !== null && open !== 'probs'} className="lstm-prob">
              <button type="button" data-nav="" tabIndex={-1} title="Add this letter to the text" disabled={meta.chars[b.index] === '\n' || n > MAX} onClick={() => setText(text.slice(0, step) + meta.chars[b.index])}>
                <span>{show(meta.chars[b.index])}</span>
                <i>
                  <em style={{ transform: `scaleX(${probs[b.index]})` }} />
                  {mode !== 'normal' && <u style={{ left: `${usual[b.index] * 100}%` }} />}
                </i>
                <span>{pct(probs[b.index])}</span>
              </button>
            </At>
          ))}
          {mode !== 'normal' && n > 1 && (
            <At x={1196} y={rowY(ROWS) + 4} w={224} className="lstm-verdict" dim={open !== null && open !== 'probs'}>
              Right first guesses in this text: <b>{score.right}</b> of {score.of}. Normally {was.right}. The marks on the bars are the normal chances.
            </At>
          )}

          <At x={LEFT} y={692} className="lstm-player">
            <Player step={step} count={n} onStep={setAt} name="Letter" />
          </At>
          <At x={560} y={700} className="lstm-keys">
            <span>
              Memory <Key low={`−${limit}`} high={`${limit}`} />
            </span>
            <span>
              Idea, output <Key low="−1" high="1" />
            </span>
            <span>
              Gates <Key scale="share" />
            </span>
          </At>

          {open && open !== 'probs' && (
            <PartCard
              id={open}
              x={cardX}
              pack={pack}
              steps={steps}
              step={step}
              k={k}
              held={mode === 'never' ? 1 : mode === 'always' ? 0 : null}
              names={steps.map(stepName)}
              onCell={setCell}
              onClose={() => setOpen(null)}
            />
          )}
          {open === 'probs' && <ProbCard x={760} logits={cur.logits} temp={temp} chars={meta.chars} onClose={() => setOpen(null)} />}
        </Stage>
      </div>
    </NetPage>
  );
}

function Slice({ x, w, s, name, limit, k, dim, onOpen }: { x: number; w: number; s: LstmStep; name: string; limit: number; k: number; dim: boolean; onOpen: () => void }) {
  const win = { row: k, col: 0 };
  return (
    <>
      <Neuron x={x} y={MEM.y} size={w} height={MEM.h} rows={64} cols={1} data={s.c} limit={limit} dim={dim} window={win} label={`Memory after ${name}. Open this letter`} onOpen={onOpen} />
      <Neuron x={x} y={OUT.y} size={w} height={OUT.h} rows={64} cols={1} data={s.h} limit={1} dim={dim} window={win} label={`Output after ${name}. Open this letter`} onOpen={onOpen} />
      <At x={x} y={262} w={w} dim={dim} className="lstm-mini">
        <svg width={w} height="222" aria-hidden="true">
          {([s.forget, s.input, s.output] as const).map((g, i) => {
            const h = 60 * mean(g);
            return <rect key={i} x={0} y={i * 74 + 60 - h} width={w} height={h} style={{ fill: `var(--l-${['forget', 'input', 'show'][i]})` }} />;
          })}
        </svg>
      </At>
    </>
  );
}

function Op({ x, y, sign, dim }: { x: number; y: number; sign: string; dim: boolean }) {
  return (
    <At x={x - 14} y={y - 14} dim={dim} className="lstm-op">
      <svg viewBox="0 0 28 28" width="28" height="28" aria-hidden="true">
        <circle cx="14" cy="14" r="12.5" />
        <path d={sign === '+' ? 'M14 8v12M8 14h12' : 'M10 10l8 8M18 10l-8 8'} />
      </svg>
    </At>
  );
}

/** A band between two places that may change thickness: sideways or upwards. */
const across = (x1: number, h1: number, x2: number, h2: number, cy: number) =>
  `M${x1} ${cy - h1 / 2}C${(x1 + x2) / 2} ${cy - h1 / 2} ${(x1 + x2) / 2} ${cy - h2 / 2} ${x2} ${cy - h2 / 2}V${cy + h2 / 2}C${(x1 + x2) / 2} ${cy + h2 / 2} ${(x1 + x2) / 2} ${cy + h1 / 2} ${x1} ${cy + h1 / 2}Z`;
const upright = (x1: number, y1: number, w1: number, x2: number, y2: number, w2: number) => {
  const m = (y1 + y2) / 2;
  return `M${x1 - w1 / 2} ${y1}C${x1 - w1 / 2} ${m} ${x2 - w2 / 2} ${m} ${x2 - w2 / 2} ${y2}H${x2 + w2 / 2}C${x2 + w2 / 2} ${m} ${x1 + w1 / 2} ${m} ${x1 + w1 / 2} ${y1}Z`;
};
const rise = (x1: number, y1: number, x2: number, y2: number) => `M${x1} ${y1}C${x1} ${(y1 + y2) / 2} ${x2} ${(y1 + y2) / 2} ${x2} ${y2}`;

function CellWires({ cur, wire, dim }: { cur: LstmStep; wire: (...ids: PartId[]) => 'idle' | 'on' | 'off'; dim: (...ids: PartId[]) => boolean }) {
  // Thickness is real: the share of the band that is left is the average of the gate.
  const kept = Math.max(4, MEM.h * mean(cur.forget));
  const added = Math.max(4, 60 * mean(cur.input));
  const shown = Math.max(4, 60 * mean(cur.output));
  const cy = MEM.y + MEM.h / 2;
  const cls = (name: string, ...ids: PartId[]) => `lstm-band lstm-band--${name}${dim(...ids) ? ' lstm-band--off' : ''}`;
  const targets: Array<[PartId, number, string]> = [
    ['forget', 178, 'var(--l-forget)'],
    ['input', 310, 'var(--l-input)'],
    ['idea', 442, 'var(--l-idea)'],
    ['show', 574, 'var(--l-show)'],
  ];
  return (
    <Wires width={OPEN} height={H}>
      <path d={across(0, MEM.h, 122, MEM.h, cy)} className={cls('mem', 'old')} />
      <path d={across(122, MEM.h, 178, kept, cy)} className={cls('mem', 'old')} />
      <path d={across(178, kept, 376, kept, cy)} className={cls('mem', 'forget')} />
      <path d={across(376, kept, 640, MEM.h, cy)} className={cls('mem', 'new')} />
      <path d={across(744, MEM.h, OPEN, MEM.h, cy)} className={cls('mem', 'new')} />
      <path d={upright(178, 290, 96, 178, cy, Math.max(6, 60 * mean(cur.forget)))} className={cls('forget', 'forget')} />
      <path d={upright(310, 290, 96, 366, 222, added)} className={cls('input', 'input')} />
      <path d={upright(442, 290, 96, 386, 222, 34)} className={cls('idea', 'idea')} />
      <path d={upright(376, 222, added, 376, cy, added)} className={cls('input', 'input')} />
      <path d={upright(692, 432, 34, 692, MEM.y + MEM.h, 104)} className={cls('mem', 'out')} />
      <path d={`M622 306C660 306 660 ${432 - shown / 2} 692 ${432 - shown / 2}V${432 + shown / 2}C650 ${432 + shown / 2} 650 370 622 370Z`} className={cls('show', 'show')} />
      <path d={upright(692, OUT.y, 90, 692, 432, shown)} className={cls('out', 'out')} />
      <path d={across(0, OUT.h, 16, OUT.h, OUT.y + OUT.h / 2)} className={cls('out', 'last')} />
      <path d={across(737, OUT.h, OPEN, OUT.h, OUT.y + OUT.h / 2)} className={cls('out', 'out')} />
      {targets.map(([id, x, color]) => (
        <g key={id}>
          <Wire d={`M106 545C${x - 20} 545 ${x} 500 ${x} 428`} state={wire(id, 'last')} color={color} width={2.5} flow={wire(id, 'last') === 'on'} />
          <Wire d={rise(216, 632, x, 428)} state={wire(id)} color={color} width={2.5} flow={wire(id) === 'on'} />
        </g>
      ))}
    </Wires>
  );
}

function Article({ meta }: { meta: LstmMeta }): ReactNode {
  return (
    <>
      <h2>What is an LSTM?</h2>
      <p>
        LSTM means long short-term memory. It is a network for things that come in order, such as text, sound or prices. It reads one piece
        at a time. After each piece it passes two things on: a memory and an output.
      </p>
      <p>
        Simple networks of this kind write over their whole memory at every step, so old facts fade fast. An LSTM changes its memory with
        care. One gate says what to forget, one says what to store, and one says what to show. A gate is just 64 numbers between 0 and 1.
      </p>
      <h2>How to use this page</h2>
      <p>
        Type in the box, or press Add letter to let the model write. Click a letter to open the cell there. Point at any small square to see
        the same memory cell in every part. Click a part to see its sum. The width of a coloured band after a gate is the average of that
        gate, so a thin band means little got through.
      </p>
      <p>
        Then change the memory. If it never forgets, old values pile up. If it always forgets, only the last letter and the last output are
        left. The model was not trained that way, so this shows how much it relies on its gates.
      </p>
      <h2>What this small model is</h2>
      <p>
        It is PyTorch’s own nn.LSTM with 64 memory cells and {whole(meta.params)} learned numbers. It runs in your browser. It was trained on{' '}
        {whole(meta.trainChars)} characters of English help text from Python’s standard library, which is why it likes words such as “return”
        and “default”.
      </p>
      <p>
        On {whole(meta.valChars)} characters it had never seen, its first guess was right {pct(meta.top1)} of the time. The right letter was in
        its first three guesses {pct(meta.top3)} of the time.
      </p>
      <h2>What it cannot do</h2>
      <p>
        It is far too small to understand meaning, and it will probably do worse on other kinds of writing. Your text here is short, so its
        memory is not tested over long distances. We do not say what a single memory cell means, because the numbers alone do not show it.
      </p>
    </>
  );
}

