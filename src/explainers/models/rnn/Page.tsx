import { useDeferredValue, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { Pack } from '../../engine/pack';
import { softmax, topK } from '../../engine/math';
import { At, Label, NetPage, Neuron, Pixels, Stage, Wire, Wires, curve, ribbon, type TourStep } from '../../net';
import { Key, Player, num, pct, reducedMotion, usePack } from '../../ui';
import { FeltCard, PartCard, ProbCard, show, type PartId } from './Cards';
import { cleanText, runRnn, swaps, weights, type RnnMeta, type RnnStep, type Swaps } from './rnn';
import './rnn.css';

/* Board, in design pixels. Every column of 64 numbers is MEM.h tall, so one memory cell is one straight row. */
const W = 1440;
const H = 740;
const LEFT = 30;
const RIGHT = 1150;
const OPEN = 720;
const MEM = { y: 100, h: 192 };
const LOW = 376;
const SAME = 334;
const FELT = { y: 412, h: 190 };
const ROWS = 10;
const ROW = 40;

const MAX = 30;
const EXAMPLES = ['the default val', 'return a list of the ', 'if the file does not exis', 'this method is call'];
const stepName = (s: RnnStep, i: number) => (i === 0 ? 'start' : show(s.char));
const whole = (n: number) => n.toLocaleString('en');
type Open = PartId | 'felt' | 'probs' | null;

export default function Page() {
  const { pack, gate } = usePack<RnnMeta>('rnn/model');
  return pack ? <Explainer pack={pack} /> : <>{gate}</>;
}

/** The cell whose value moves the most and is not at the flat end of tanh now: the most to see when the page opens. */
function widestCell(steps: RnnStep[]): number {
  const range = Array.from(steps[0].h, (_, k) => {
    const v = steps.map((s) => s.h[k]);
    return Math.abs(v.at(-1)!) > 0.95 ? 0 : Math.max(...v) - Math.min(...v);
  });
  return range.indexOf(Math.max(...range));
}
/** A few numbers are far larger than the rest. Full colour at the 95th percentile keeps the others visible. */
const strong = (arrays: Float32Array[]) => {
  const all = arrays.flatMap((a) => Array.from(a, Math.abs)).sort((a, b) => a - b);
  return Math.max(0.1, all[Math.floor(all.length * 0.95)]);
};

const TOUR: Array<TourStep & { open: Open }> = [
  {
    open: null,
    title: 'The simplest network with a memory',
    text: 'This RNN reads text one letter at a time and guesses the next letter. Everything flows from left to right. Every coloured square is a real number.',
  },
  {
    open: null,
    title: 'One cell, used again and again',
    text: 'One letter is opened large, the others are thin slices. The small teal and brown pictures are the memory weights. They are the same at every letter. Click a letter to open it.',
  },
  {
    open: 'letter',
    title: 'The letter comes in',
    text: 'Each letter is stored as 16 learned numbers. They are multiplied by the letter weights and added up, once for each of the 64 memory cells.',
  },
  {
    open: 'old',
    title: 'The last memory',
    text: 'The wide band is the memory: 64 numbers passed from letter to letter. Blue is positive and red is negative. It is all the network knows about the text so far.',
  },
  {
    open: 'mem',
    title: 'The memory is mixed',
    text: 'The last memory is multiplied by its own table of 64 × 64 weights. So every new number is made from all 64 old ones.',
  },
  {
    open: 'score',
    title: 'Add up',
    left: true,
    text: 'The letter part, the memory part and a fixed bias are added. Nothing here can protect an old fact from a new letter.',
  },
  {
    open: 'new',
    title: 'Squeeze with tanh',
    text: 'Tanh squeezes each score to between −1 and 1. The result is the new memory. It goes to the next letter, where the same cell starts again.',
  },
  {
    open: 'probs',
    title: 'The next letter',
    left: true,
    text: 'The memory also becomes one score per letter. Softmax turns the scores into chances that add up to 100%. The temperature makes the guess bolder or wilder.',
  },
  {
    open: 'felt',
    title: 'A plain RNN forgets',
    text: 'The purple bars show how much the guess moves if that one letter is changed. Close letters matter a lot. Letters further back soon matter very little. Click a bar to try a change.',
  },
  {
    open: null,
    title: 'Try it yourself',
    text: 'Type a longer text, or press Play at the bottom, and watch old bars shrink. They do not shrink evenly: in this model, a word often matters much less as soon as the space after it is read.',
  },
];

/** Which parts a part exchanges numbers with. The rest fades. */
const NEAR: Record<PartId, PartId[]> = {
  letter: ['letter', 'score'],
  old: ['old', 'mem'],
  mem: ['old', 'mem', 'score'],
  score: ['letter', 'mem', 'score', 'new'],
  new: ['score', 'new'],
};

/** The zoom card sits beside the opened cell, on the side with room, and never on top of it. */
const cardAt = (x: number) => (x > W - OPEN - 350 ? Math.max(6, x - 350) : x + OPEN + 10);

function Explainer({ pack }: { pack: Pack<RnnMeta> }) {
  const { meta } = pack;
  const [raw, setRaw] = useState(EXAMPLES[0]);
  const [at, setAt] = useState(EXAMPLES[0].length);
  const [temp, setTemp] = useState(1);
  const [open, setOpen] = useState<Open>(null);
  const [near, setNear] = useState<PartId | null>(null);
  const [cell, setCell] = useState(() => widestCell(runRnn(pack, EXAMPLES[0])));
  const [over, setOver] = useState<number | null>(null);
  const [picked, setPicked] = useState(0);
  const [tourAt, setTourAt] = useState<number | null>(0);

  const text = cleanText(meta, raw).slice(0, MAX);
  const steps = useMemo(() => runRnn(pack, text), [pack, text]);
  const n = steps.length;
  const step = Math.min(at, n - 1);
  const cur = steps[step];
  const w = weights(pack);
  const k = over ?? cell;

  // A long new text takes a moment to read again with every swap: show the text first, then the bars.
  const ready = useDeferredValue(steps) === steps;
  const effect = useMemo(() => (ready ? swaps(pack, steps, step) : null), [ready, pack, steps, step]);
  const lastEffect = useRef<Swaps | null>(null);
  if (effect) lastEffect.current = effect;
  const felt = (effect ?? lastEffect.current)?.guess;
  // Until a bar is clicked, look at a letter a few steps back.
  const pick = Math.min(Math.max(1, step), picked || Math.max(1, step - 5));

  const partLimit = useMemo(() => strong(steps.flatMap((s) => [s.fromLetter, s.fromMemory, s.score])), [steps]);
  const wLimit = useMemo(() => strong([w.wx, w.wh]), [w]);

  const setText = (next: string) => {
    setRaw(next);
    setAt(cleanText(meta, next).slice(0, MAX).length);
    setPicked(0);
  };
  const addLetter = () => {
    const p = softmax(steps[n - 1].logits, temp);
    let r = Math.random();
    let i = 0;
    while (i < p.length - 1 && (r -= p[i]) > 0) i++;
    // A line end finishes the sentence: there is no such key in the box, so take the best real letter.
    setText(text + (meta.chars[i] === '\n' ? topK(p, 2).map((t) => meta.chars[t.index]).find((c) => c !== '\n')! : meta.chars[i]));
  };

  const cw = Math.min(48, (RIGHT - LEFT - OPEN) / Math.max(1, n - 1));
  const X = LEFT + step * cw;
  const xOf = (i: number) => LEFT + i * cw + (i > step ? OPEN - cw : 0);
  const away = open === 'probs' || open === 'felt';
  const lit = near ?? (open && !away ? (open as PartId) : null);
  const dim = (...ids: PartId[]) => away || (lit !== null && !ids.some((id) => NEAR[lit].includes(id)));
  const biasDim = away || (lit !== null && lit !== 'score');
  const slicesDim = open === 'probs' || open === 'felt';

  /** One picture in the opened cell. All have one row per memory cell unless `rows` says otherwise. */
  const part = (id: PartId, name: string, x: number, y: number, size: number, data: Float32Array, o: { h?: number; rows?: number; cols?: number; weight?: boolean; limit: number; dim?: boolean }) => {
    const rows = o.rows ?? 64;
    const cols = o.cols ?? 1;
    const byCell = rows === 64;
    return (
      <Neuron
        x={x}
        y={y}
        size={size}
        height={o.h ?? MEM.h}
        data={data}
        rows={rows}
        cols={cols}
        scale={o.weight ? 'weight' : 'signed'}
        limit={o.limit}
        label={`${name}${byCell && cols === 1 ? `: ${num(data[k])}` : ''}. Open the maths`}
        dim={o.dim ?? dim(id)}
        active={open === id}
        window={byCell ? { row: k, col: 0, w: cols } : undefined}
        onOpen={() => {
          setCell(k);
          setOpen(open === id ? null : id);
        }}
        onOver={(on) => {
          setNear(on ? id : null);
          if (!on) setOver(null);
        }}
        onCell={byCell ? (c) => setOver(c.row) : undefined}
      />
    );
  };
  const band = (name: string, ...ids: PartId[]) => `rnn-band rnn-band--${name}${dim(...ids) ? ' rnn-band--off' : ''}`;

  /* Next letter */
  const probs = softmax(cur.logits, temp);
  const best = topK(probs, ROWS);
  const rowY = (i: number) => 96 + i * ROW;
  const guessDim = open !== null && open !== 'probs';

  // On a narrow screen the board scrolls: keep what was just opened in view.
  const cardX = open === 'probs' ? 760 : open === 'felt' ? Math.max(X + 20, 450) : cardAt(X);
  const root = useRef<HTMLDivElement>(null);
  // The bars belong to the forgetting card, and tour step 2 is about the slices: leave room for them on the left.
  const seen = open === 'felt' ? cardX - 180 : open ? cardX : tourAt === 1 ? X - 280 : X;
  useEffect(() => {
    const stage = root.current?.querySelector('.nx-stage');
    if (!stage || stage.scrollWidth <= stage.clientWidth) return;
    // One frame later: on the first draw the board does not have its final size yet.
    const f = requestAnimationFrame(() => stage.scrollTo({ left: (seen - 8) * (stage.scrollWidth / W), behavior: reducedMotion() ? 'auto' : 'smooth' }));
    return () => cancelAnimationFrame(f);
  }, [seen]);

  const controls = (
    <>
      <span className="rnn-field">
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
        <button type="button" className="rnn-add" disabled={text.length >= MAX} onClick={addLetter}>
          Add letter
        </button>
      </span>
      <label className="rnn-control">
        Temperature
        <input type="range" aria-label="Temperature" min={0.2} max={2} step={0.1} value={temp} onChange={(ev) => setTemp(Number(ev.target.value))} />
        <span className="xp-num">{temp.toFixed(1)}</span>
      </label>
      {cleanText(meta, raw).length !== raw.length ? (
        <span className="xp-label">The model only knows a to z, spaces and . , ’</span>
      ) : (
        text.length >= MAX && <span className="xp-label">The box is full at {MAX} letters</span>
      )}
    </>
  );

  return (
    <NetPage
      title="RNN Explainer"
      tagline="See a simple memory grow, and fade"
      kind="live"
      controls={controls}
      tour={TOUR}
      onTour={(s) => {
        setTourAt(s);
        setOpen(s === null ? null : TOUR[s].open);
      }}
      article={<Article pack={pack} />}
    >
      <div className="rnn" ref={root}>
        <Stage width={W} height={H} label="RNN reading your text" onBack={() => setOpen(null)}>
          {/* The one memory through the whole text, the shared weights, and the fan to the guesses */}
          <Wires width={W} height={H}>
            <rect x={LEFT} y={MEM.y} width={RIGHT - LEFT} height={MEM.h} className="rnn-flow" />
            <path d={`M${LEFT} ${SAME}H${RIGHT}`} className="rnn-same" opacity={slicesDim ? 0.14 : 1} />
            {best.map((b, i) => (
              <Wire
                key={i}
                d={curve(RIGHT, MEM.y + 10 + i * 19, 1196, rowY(i) + 10)}
                color="var(--r-mem)"
                width={1 + probs[b.index] * 9}
                state={guessDim ? 'off' : 'idle'}
              />
            ))}
          </Wires>
          <At x={LEFT} y={74} hidden={step * cw < 70} dim={slicesDim} className="rnn-lane">
            Memory
          </At>
          <At x={LEFT} y={FELT.y + FELT.h + 8} w={X - LEFT} hidden={step * cw < 190} dim={open === 'probs'} className="rnn-lane">
            How much the guess still
            <br />
            depends on each letter
          </At>

          {/* One thin slice per letter */}
          {steps.map((s, i) => {
            const size = Math.max(4, cw - 2);
            if (i === step) return null;
            return (
              <Slice
                key={i}
                x={xOf(i)}
                w={size}
                s={s}
                name={stepName(s, i)}
                wh={w.wh}
                wLimit={wLimit}
                k={k}
                dim={slicesDim}
                onOpen={() => setAt(i)}
              />
            );
          })}
          {steps.map((s, i) =>
            i === step ? null : (
              <At key={i} x={xOf(i)} y={376} className="rnn-letter" dim={open === 'probs'}>
                <button
                  type="button"
                  data-nav=""
                  tabIndex={-1}
                  aria-label={`Letter ${i} of ${n - 1}: ${stepName(s, i)}`}
                  title={stepName(s, i)}
                  style={{ width: Math.max(10, cw - 2) }}
                  onClick={() => setAt(i)}
                >
                  {i === 0 ? '|' : s.char === ' ' ? '␣' : s.char}
                </button>
              </At>
            ),
          )}
          {felt &&
            steps.map((s, i) =>
              i === 0 || i >= step ? null : (
                <At key={i} x={xOf(i)} y={FELT.y} w={Math.max(4, cw - 2)} h={FELT.h} className="rnn-felt" dim={open === 'probs'}>
                  <button
                    type="button"
                    data-nav=""
                    tabIndex={-1}
                    data-active={(open === 'felt' && i === pick) || undefined}
                    aria-label={`Changing letter ${i}, ${stepName(s, i)}, moves the guess by ${pct(felt[i] ?? 0)} on average. Try it`}
                    title={`Changing “${stepName(s, i)}” moves the guess by ${pct(felt[i] ?? 0)}`}
                    onClick={() => {
                      setPicked(i);
                      setOpen('felt');
                    }}
                  >
                    <i style={{ transform: `scaleY(${felt[i] ?? 0})` }} />
                  </button>
                </At>
              ),
            )}

          {/* The opened cell */}
          <At x={X} y={26} w={OPEN} h={620} className="rnn-panel" />
          <At x={X} y={0} w={OPEN} h={H} className="rnn-open">
            <Wires width={OPEN} height={H}>
              <path d={ribbon(0, MEM.y, MEM.h, 14, MEM.y, MEM.h)} className={band('mem', 'old')} />
              <path d={ribbon(50, MEM.y, MEM.h, 116, MEM.y, MEM.h)} className={band('mem', 'old')} />
              <path d={ribbon(308, MEM.y, MEM.h, 356, MEM.y, MEM.h)} className={band('mem', 'mem')} />
              <path d={ribbon(392, MEM.y, MEM.h, 536, MEM.y, MEM.h)} className={band('mem', 'mem')} />
              <path d={ribbon(572, MEM.y, MEM.h, 668, MEM.y, MEM.h)} className={band('mem', 'new')} />
              <path d={ribbon(704, MEM.y, MEM.h, OPEN, MEM.y, MEM.h)} className={band('mem', 'new')} />
              <path d={ribbon(66, 446, 52, 96, 424, 96)} className={band('let', 'letter')} />
              <path d={ribbon(132, 424, 96, 208, LOW, MEM.h)} className={band('let', 'letter')} />
              <path d={ribbon(272, LOW, MEM.h, 356, LOW, MEM.h)} className={band('let', 'letter')} />
              <path d={`M392 ${LOW}C452 ${LOW} 446 330 446 196H466C466 360 462 ${LOW + MEM.h} 392 ${LOW + MEM.h}Z`} className={band('let', 'letter')} />
              <path d={`M536 ${LOW}C500 ${LOW} 472 340 472 196H462C462 380 490 ${LOW + MEM.h} 536 ${LOW + MEM.h}Z`} className={`rnn-band rnn-band--bias${biasDim ? ' rnn-band--off' : ''}`} />
              <path d={`M0 ${SAME}H${OPEN}M212 ${SAME}V${MEM.y + MEM.h}M240 ${SAME}V${LOW}`} className={`rnn-same ${dim('mem', 'letter') ? 'rnn-band--off' : ''}`} />
            </Wires>
            <Label x={47} y={56} w={90} name="Last memory" size="64 numbers" dim={dim('old')} />
            {part('old', 'Last memory', 14, MEM.y, 36, cur.hPrev, { limit: 1 })}
            <Label x={212} y={56} w={150} name="Memory weights" size="64 × 64" dim={dim('mem')} />
            {part('mem', 'Memory weights', 116, MEM.y, 192, w.wh, { cols: 64, weight: true, limit: wLimit })}
            <Label x={374} y={56} name="From memory" size="64 numbers" dim={dim('mem')} />
            {part('mem', 'From the last memory', 356, MEM.y, 36, cur.fromMemory, { limit: partLimit })}
            <Label x={554} y={56} w={90} name="Score" size="64 numbers" dim={dim('score')} />
            {part('score', 'Score', 536, MEM.y, 36, cur.score, { limit: partLimit })}
            <Label x={672} y={56} w={90} name="New memory" size="64 numbers" dim={dim('new')} />
            {part('new', 'New memory', 668, MEM.y, 36, cur.h, { limit: 1 })}

            <At x={14} y={446} className="rnn-letter rnn-letter--on" dim={dim('letter')}>
              <button
                type="button"
                data-nav=""
                tabIndex={-1}
                aria-current="true"
                data-active={open === 'letter' || undefined}
                aria-label={`Letter ${step} of ${n - 1}, open now: ${stepName(cur, step)}. Open the maths`}
                style={{ fontSize: step === 0 ? 16 : undefined }}
                onClick={() => setOpen(open === 'letter' ? null : 'letter')}
              >
                {step === 0 ? 'start' : cur.char === ' ' ? '␣' : cur.char}
              </button>
            </At>
            <Label x={40} y={576} w={80} name="Letter" dim={dim('letter')} />
            {part('letter', 'The letter as 16 numbers', 96, 424, 36, cur.x, { h: 96, rows: 16, limit: 2 })}
            <Label x={114} y={576} w={90} name="As numbers" size="16 numbers" dim={dim('letter')} />
            {part('letter', 'Letter weights', 208, LOW, 64, w.wx, { cols: 16, weight: true, limit: wLimit })}
            <Label x={240} y={576} name="Letter weights" size="64 × 16" dim={dim('letter')} />
            {part('letter', 'From the letter', 356, LOW, 36, cur.fromLetter, { limit: partLimit })}
            <Label x={374} y={576} name="From letter" size="64 numbers" dim={dim('letter')} />
            {part('score', 'Bias', 536, LOW, 36, w.bias, { limit: partLimit, dim: biasDim })}
            <Label x={554} y={576} name="Bias" size="64 numbers" dim={biasDim} />
            <At x={450} y={MEM.y + MEM.h / 2 - 14} dim={dim('score')} className="rnn-op">
              <svg viewBox="0 0 28 28" width="28" height="28" aria-hidden="true">
                <circle cx="14" cy="14" r="12.5" />
                <path d="M14 8v12M8 14h12" />
              </svg>
            </At>
            <At x={594} y={MEM.y + MEM.h / 2 - 11} w={52} dim={dim('new')} className="rnn-pill">
              tanh
            </At>
            <At x={0} y={SAME - 10} w={OPEN} dim={dim('mem', 'letter')} className="rnn-same-label" style={{ paddingLeft: 250, textAlign: 'left' }}>
              <span>Same weights at every letter</span>
            </At>
          </At>

          {/* Guesses */}
          <At x={1196} y={36} w={224} dim={guessDim} className="rnn-guess-head">
            <b>Next letter</b>
            <button type="button" data-nav="" tabIndex={-1} aria-expanded={open === 'probs'} onClick={() => setOpen(open === 'probs' ? null : 'probs')}>
              {open === 'probs' ? 'Hide maths' : 'Show maths'}
            </button>
          </At>
          <At x={1196} y={66} w={224} dim={guessDim} className="rnn-after">
            after “{step === 0 ? 'start' : steps.slice(Math.max(1, step - 14), step + 1).map((s) => s.char).join('')}”
          </At>
          {best.map((b, i) => (
            <At key={i} x={1196} y={rowY(i)} w={224} dim={guessDim} className="rnn-prob">
              <button
                type="button"
                data-nav=""
                tabIndex={-1}
                title="Write this letter here"
                disabled={meta.chars[b.index] === '\n' || step >= MAX}
                onClick={() => setText(text.slice(0, step) + meta.chars[b.index])}
              >
                <span>{show(meta.chars[b.index])}</span>
                <i>
                  <em style={{ transform: `scaleX(${probs[b.index]})` }} />
                </i>
                <span>{pct(probs[b.index])}</span>
              </button>
            </At>
          ))}

          <At x={LEFT} y={692} className="rnn-player">
            <Player step={step} count={n} onStep={setAt} name="Letter" />
          </At>
          <At x={480} y={700} className="rnn-keys">
            <span>
              Memory <Key low="−1" high="1" />
            </span>
            <span>
              Letter <Key low="−2" high="2" />
            </span>
            <span>
              Sums <Key low={`−${num(partLimit, 1)}`} high={num(partLimit, 1)} />
            </span>
            <span>
              Weights <Key scale="weight" low={`−${num(wLimit, 1)}`} high={num(wLimit, 1)} />
            </span>
          </At>

          {open === 'probs' ? (
            <ProbCard x={cardX} logits={cur.logits} temp={temp} chars={meta.chars} onClose={() => setOpen(null)} />
          ) : open === 'felt' ? (
            <FeltCard x={cardX} pack={pack} steps={steps} step={step} pick={pick} effect={effect} names={steps.map(stepName)} onPick={setPicked} onClose={() => setOpen(null)} />
          ) : (
            open && <PartCard id={open} x={cardX} pack={pack} steps={steps} step={step} k={k} names={steps.map(stepName)} onCell={setCell} onClose={() => setOpen(null)} />
          )}
        </Stage>
      </div>
    </NetPage>
  );
}

function Slice({ x, w, s, name, wh, wLimit, k, dim, onOpen }: { x: number; w: number; s: RnnStep; name: string; wh: Float32Array; wLimit: number; k: number; dim: boolean; onOpen: () => void }) {
  return (
    <>
      <Neuron x={x} y={MEM.y} size={w} height={MEM.h} rows={64} cols={1} data={s.h} limit={1} dim={dim} window={{ row: k, col: 0 }} label={`Memory after ${name}. Open this letter`} onOpen={onOpen} />
      <At x={x} y={SAME - 14} w={w} h={28} dim={dim}>
        <Pixels data={wh} rows={64} cols={64} scale="weight" limit={wLimit} />
      </At>
    </>
  );
}

/** Both models on the same unseen text: one letter changed, the guess measured further and further on. */
function FarChart({ rnn, lstm }: { rnn: Float32Array; lstm: Float32Array }) {
  const x = (i: number) => 44 + (i / (rnn.length - 1)) * 596;
  const y = (v: number) => 210 - v * 200;
  const line = (a: Float32Array) => Array.from(a, (v, i) => `${i ? 'L' : 'M'}${x(i)} ${y(v)}`).join('');
  return (
    <svg className="rnn-far" viewBox="0 0 650 250" role="img" aria-label={`Effect of one changed letter. After 10 letters: RNN ${pct(rnn[10])}, LSTM ${pct(lstm[10])}.`}>
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <path d={`M44 ${y(v)}H640`} style={{ stroke: 'var(--line)', strokeWidth: 1 }} />
          <text x="36" y={y(v) + 4} textAnchor="end">{v * 100}%</text>
        </g>
      ))}
      {[0, 10, 20, 30, 40].map((i) => (
        <text key={i} x={x(i)} y="230" textAnchor="middle">{i}</text>
      ))}
      <text x="342" y="248" textAnchor="middle">letters read since the change</text>
      <path d={line(lstm)} style={{ stroke: 'var(--share)', strokeDasharray: '7 5' }} />
      <path d={line(rnn)} style={{ stroke: 'var(--ink)' }} />
      <path d="M430 34H466" style={{ stroke: 'var(--ink)' }} />
      <text x="474" y="39">This RNN</text>
      <path d="M430 58H466" style={{ stroke: 'var(--share)', strokeDasharray: '7 5' }} />
      <text x="474" y="63">The LSTM explainer’s model</text>
    </svg>
  );
}

function Article({ pack }: { pack: Pack<RnnMeta> }): ReactNode {
  const { meta } = pack;
  const rnn = pack.get('far.rnn').data;
  const lstm = pack.get('far.lstm').data;
  return (
    <>
      <h2>What is an RNN?</h2>
      <p>
        RNN means recurrent neural network. It is for things that come in order, such as text, sound or prices. It reads one piece at a time
        and keeps one memory. The same small cell, with the same weights, is used for every piece, so a text can have any length.
      </p>
      <h2>The formula in words</h2>
      <p>
        New memory = tanh(letter × letter weights + last memory × memory weights + bias). That is the whole cell. The next letter is guessed
        from the new memory with one more table of weights and softmax.
      </p>
      <h2>Why it forgets</h2>
      <p>
        At every letter the old memory is multiplied by the same weights and squeezed by tanh. What a letter left behind goes through this
        again and again. If each pass makes it a little smaller, it fades to almost nothing. If each pass makes it larger, it grows out of
        control.
      </p>
      <p>
        Training sends its corrections back along the same path, so the same thing happens to them. This is called the vanishing gradient and
        the exploding gradient. With a vanishing gradient the network can hardly learn that an early letter mattered. Exploding gradients are
        often cut to a maximum size during training.
      </p>
      <h2>What this small model really shows</h2>
      <p>
        We changed one letter at {whole(meta.farPlaces)} places in text the model had never seen, and measured how much of the chance moved to
        other next letters. Right at the change it was {pct(rnn[0])}. After 5 more letters it was {pct(rnn[5])}, after 10 it was {pct(rnn[10])},
        and after 20 it was {pct(rnn[20])}.
      </p>
      <FarChart rnn={rnn} lstm={lstm} />
      <p>
        The LSTM remembers longer here, but the gap is small: {pct(lstm[10])} against {pct(rnn[10])} after 10 letters. Guessing the next letter
        mostly needs the last few letters, so neither model had much reason to learn a long memory.
      </p>
      <p>
        On the board the fading is not always smooth. A push can even grow for a few letters before it fades, and you can see this in the
        example “this method is call”. During this training no gradient was large enough to be cut: the largest was {num(meta.largestGrad, 1)} and the
        limit was 1. So this model shows forgetting, but not an exploding gradient.
      </p>
      <h2>How LSTM and GRU answered it</h2>
      <p>
        Both add gates: numbers from 0 to 1 that decide what to keep. An <a href="#/lstm">LSTM</a> has a second memory that is changed by
        adding, so a value can pass many steps almost untouched. A <a href="#/gru">GRU</a> does a similar thing with one memory and fewer gates.
        This makes long memory easier to learn, but does not promise it.
      </p>
      <h2>What this model is</h2>
      <p>
        It is PyTorch’s own nn.RNN with 64 memory cells and {whole(meta.params)} learned numbers. It runs in your browser. It was trained on{' '}
        {whole(meta.trainChars)} characters of English help text from Python’s standard library, which is the same text, in the same way, as the
        LSTM explainer’s model.
      </p>
      <p>
        On {whole(meta.valChars)} characters it had never seen, its first guess was right {pct(meta.top1)} of the time, and the right letter was in
        its first three guesses {pct(meta.top3)} of the time. The LSTM got {pct(meta.lstm.top1)} and {pct(meta.lstm.top3)}, with{' '}
        {whole(meta.lstm.params)} learned numbers. So part of its lead may come from its size.
      </p>
      <p>
        This RNN is far too small to understand meaning, and it will probably do worse on other kinds of writing. We do not say what a single
        memory cell means, because the numbers alone do not show it.
      </p>
    </>
  );
}
