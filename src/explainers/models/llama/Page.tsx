import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Card, NetPage, type TourStep } from '../../net';
import { Key, maxAbs, num, pct, usePack } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { Pieces, TextBoard } from '../gpt2/Board';
import { AttentionCard, NextCard, Strip, TokenPick, plus } from '../gpt2/Cards';
import { chances, crop, listed, pieceList, plain, type Head } from '../gpt2/text';
import { dot, headsOf, raw, scoresAt, silu, speed, turned, type Meta, type Run } from './run';
import './lm.css';

type Zoom = 'embed' | 'attention' | 'mlp' | 'next' | 'lens' | 'rope' | 'groups' | 'none' | null;
const whole = (n: number) => n.toLocaleString('en');
/** The head that finds what followed an earlier copy. */
const START: [number, number] = [17, 4];

export default function Page() {
  const { pack, gate } = usePack<Meta>('llama/model');
  return pack ? <Loader model={pack} /> : <div className="xp-page">{gate}</div>;
}
function Loader({ model }: { model: Pack<Meta> }) {
  const [s, setS] = useState(0);
  const [last, setLast] = useState<Pack<Run> | null>(null);
  const { pack, gate } = usePack<Run>(`llama/s${s}`);
  useEffect(() => {
    if (pack) setLast(pack);
  }, [pack]);
  const shown = pack ?? last;
  return shown ? <Explainer model={model} p={shown} s={s} onText={setS} /> : <div className="xp-page">{gate}</div>;
}

const TOUR: Array<TourStep & { zoom: Zoom; at?: [block: number, head: number]; step?: number; pair?: CellAt }> = [
  { zoom: null, title: 'Newer, but the same idea', text: 'Llama guesses the next piece, just like GPT-2. Four parts changed, and this tour shows each one. The model here is SmolLM2-135M. It has the Llama design, but it is not Meta’s model.' },
  { zoom: 'embed', title: 'No place is added', text: 'Each piece has 576 learned numbers. GPT-2 also adds a list for the place in the text. Llama adds nothing here. The place comes in later, inside each attention.' },
  { zoom: null, at: [17, 4], title: '30 thin blocks', text: 'There are 30 blocks with 9 heads each. This head finds repeats. The last piece is “red”, and it takes 84% from “bike”, which followed “red” before.' },
  { zoom: 'rope', at: [17, 4], pair: { q: 9, k: 2 }, title: 'Change 1: turn the arrows', text: 'Two numbers of a query make an arrow. It is turned by an angle that grows with its place. The key is turned the same way. This is called RoPE, rotary position embedding.' },
  { zoom: 'rope', at: [17, 4], pair: { q: 9, k: 2 }, title: 'Only the distance counts', text: 'Drag “Move both” to the right. Both arrows turn, but the product stays the same. Drag the key alone, and it changes. So the score knows how far apart two pieces are.' },
  { zoom: 'attention', at: [17, 4], pair: { q: 9, k: 2 }, title: 'After that, nothing new', text: 'Turned query times turned key, divided by 8, the later pieces hidden, then softmax. This is the same sum as in GPT-2.' },
  { zoom: 'groups', at: [17, 4], pair: { q: 9, k: 2 }, left: true, title: 'Change 2: shared keys and values', text: 'Nine heads ask, but there are only three sets of keys and values. Heads 4, 5 and 6 look at the same keys with different queries. A chat program has less to remember.' },
  { zoom: 'mlp', at: [17, 4], left: true, title: 'Change 3: a simpler rescaling', text: 'Before each part, the row is divided by the root of its mean square. This is RMS norm. GPT-2 also takes the mean away and adds a learned number. Llama does without both.' },
  { zoom: 'mlp', at: [17, 4], left: true, title: 'Change 4: an MLP with gates', text: 'SwiGLU makes 1,536 inner numbers twice. One copy goes through SiLU and becomes the gate. Gate times value is what gets through, as the table shows.' },
  { zoom: 'next', left: true, title: 'The next piece', text: 'The last row is compared with the learned list of each of the 49,152 pieces. “bike” wins with 52%. The lists are the same ones that turned the pieces into numbers.' },
  { zoom: 'none', left: true, title: 'What if nothing is turned?', text: 'PyTorch ran the text again with every piece at place 0. The model loses the order and writes empty phrases. With all places moved by 1,000, nothing changes.' },
];

function Explainer({ model, p, s, onText }: { model: Pack<Meta>; p: Pack<Run>; s: number; onText: (s: number) => void }) {
  const m = model.meta;
  const S = p.meta;
  const [step, setStep] = useState(0);
  const [at, setAt] = useState<[number, number]>(START);
  const [zoom, setZoom] = useState<Zoom>(null);
  const [picked, setPicked] = useState<CellAt | null>(null);
  const [token, setToken] = useState(2);
  const [playing, setPlaying] = useState(false);
  const [block, head] = at;
  const N = S.names.length;
  const t = S.prompt + Math.min(step, S.new);

  useEffect(() => {
    setStep(0);
    setPicked(null);
    setPlaying(false);
  }, [p]);
  useEffect(() => {
    if (!playing) return;
    if (step >= S.new) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(() => (setPicked(null), setStep(step + 1)), 1100);
    return () => clearTimeout(id);
  }, [playing, step, S.new]);

  const all = useMemo(() => headsOf(p, m), [p, m]);
  const full = useMemo(() => all.map((b) => b.map((h) => h.share)), [all]);
  const names = S.names.map(plain);
  const shown = names.slice(0, t);
  const cut = (H: Head): Head => ({ ...H, rows: t, cols: t, scores: crop(H.scores, N, t, t), share: crop(H.share, N, t, t) });
  const part = useMemo(() => cut(all[block][head]), [all, block, head, t]);
  const si = t - S.prompt;
  const st = S.steps[si];
  const scores = useMemo(() => scoresAt(p, si), [p, si]);
  const { p: chance, rest } = chances(scores, 1);
  const last = part.share.subarray((t - 1) * t, t * t);
  const pair = picked && picked.q < t && picked.k < t ? picked : { q: t - 1, k: last.indexOf(Math.max(...last)) };
  const tok = Math.min(token, t - 1);
  const go = (n: number) => {
    setPlaying(false);
    setPicked(null);
    setStep(n);
  };
  const close = () => setZoom(null);
  const toggle = (z: Zoom) => setZoom(zoom === z ? null : z);
  const per = m.heads / m.groups;
  const mates = Array.from({ length: per }, (_, i) => Math.floor(head / per) * per + i + 1).filter((h) => h !== head + 1);

  return (
    <NetPage
      title="Llama Explainer"
      tagline="What changed since GPT-2"
      kind="recorded"
      tour={TOUR}
      onTour={(i) => {
        const x = i === null ? null : TOUR[i];
        setPlaying(false);
        setZoom(x?.zoom ?? null);
        if (!x) return;
        onText(0);
        go(x.step ?? 0);
        setToken(x.zoom === 'mlp' ? 9 : 2);
        if (x.at) setAt(x.at);
        if (x.pair) setPicked(x.pair);
      }}
      controls={
        <>
          <label className="gp-select">
            <select aria-label="Text" value={s} onChange={(ev) => (onText(Number(ev.target.value)), close())}>
              {m.sentences.map((x, i) => (
                <option key={i} value={i}>
                  {x.text} …
                </option>
              ))}
            </select>
          </label>
          <span className="xp-player">
            <button type="button" className="xp-btn" disabled={step === 0} onClick={() => go(step - 1)}>
              Back
            </button>
            <button
              type="button"
              className="xp-btn"
              onClick={() => {
                if (!playing && step >= S.new) go(0);
                setPlaying(!playing);
              }}
            >
              {playing ? 'Pause' : 'Write'}
            </button>
            <button type="button" className="xp-btn" disabled={step >= S.new} onClick={() => go(step + 1)}>
              Next
            </button>
          </span>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'rope'} onClick={() => toggle('rope')}>
            Turn the arrows
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'groups'} onClick={() => toggle('groups')}>
            Shared keys
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'none'} onClick={() => toggle('none')}>
            Switch off places
          </button>
        </>
      }
      article={<Article m={m} />}
    >
      <TextBoard<NonNullable<Zoom>>
        label="A model with the Llama design: the text on the left, 30 blocks, the next piece on the right"
        layers={m.layers}
        full={full}
        share={part.share}
        names={shown}
        slots={N}
        block={block}
        head={head}
        masked
        wide={610}
        attentionTitle="Masked self-attention, turned by place"
        headNote={`shares keys and values with ${mates.join(' and ')}`}
        mlpTitle="SwiGLU"
        read={t - 1}
        tokenState={(i) => (i >= S.prompt ? 'new' : undefined)}
        answersTitle="Next piece"
        answers={listed(st.names).map((name, i) => ({ name, p: chance[i], chosen: i === 0 }))}
        rest={`all ${whole(m.vocab - 10)} others: ${pct(rest + chance.slice(10).reduce((a, b) => a + b, 0))}`}
        lens={st.lens.map(([name, v], b) => ({ block: b, name: plain(name), p: v })).filter((l) => l.block % 3 === 2)}
        zoom={zoom}
        pair={pair}
        onZoom={setZoom}
        onToken={(i) => {
          setToken(i);
          setZoom('embed');
        }}
        onBlock={(b, h) => {
          setAt([b, h ?? head]);
          setPicked(null);
          if (zoom !== 'mlp') close();
        }}
        onHead={(h) => (setAt([block, h]), setPicked(null))}
        onPair={setPicked}
        below={
          <>
            <Pieces y={680} label="The text" names={shown} from={S.prompt} more={N - t} onPick={(i) => go(i - S.prompt)} dim={zoom !== null} />
            <At x={8} y={716} w={900} className="gp-at lm-note" dim={zoom !== null}>
              This is SmolLM2-135M, a small open model with the Llama design. It is not Meta’s Llama.
            </At>
          </>
        }
      >
        {zoom === 'embed' && <EmbedCard m={m} p={p} names={shown} token={tok} onToken={setToken} onClose={close} />}
        {zoom === 'rope' && <RopeCard m={m} p={p} block={block} head={head} pair={pair} names={shown} onPair={setPicked} onClose={close} />}
        {zoom === 'attention' && (
          <AttentionCard
            x={130}
            y={90}
            title={`Masked self-attention, block ${block + 1}, head ${head + 1}`}
            head={part}
            masked
            rowNames={shown}
            colNames={shown}
            pair={pair}
            onPair={setPicked}
            onClose={close}
            sweepKey={`${s}-${block}-${head}`}
            foot="Query and key are shown after they were turned by their places. Everything else is as in GPT-2."
          >
            <button type="button" className="xp-btn lm-more" onClick={() => setZoom('rope')}>
              See them turn
            </button>
          </AttentionCard>
        )}
        {zoom === 'groups' && <GroupsCard m={m} p={p} block={block} head={head} pair={pair} names={shown} heads={all[block]} onHead={(h) => setAt([block, h])} onClose={close} />}
        {zoom === 'mlp' && <MlpCard model={model} p={p} block={block} names={shown} token={tok} onToken={setToken} onClose={close} />}
        {zoom === 'next' && (
          <NextCard
            x={560}
            y={96}
            key={`${s}-${si}`}
            scores={scores}
            temperature={1}
            k={Infinity}
            vocab={m.vocab}
            rowName={`Row of “${shown[t - 1]}”`}
            row={p.get('final').data.slice(si * m.width, (si + 1) * m.width)}
            list={(i) => pieceList(p, p.get('which').data[si * 6 + i])}
            foot="Before this step the row is rescaled once more with RMS norm. Then it is compared with the same lists that turned the pieces into numbers."
            onClose={close}
          />
        )}
        {zoom === 'lens' && <LensCard st={st} onClose={close} />}
        {zoom === 'none' && <NoneCard S={S} onClose={close} />}
      </TextBoard>
    </NetPage>
  );
}

function EmbedCard({ m, p, names, token, onToken, onClose }: { m: Meta; p: Pack<Run>; names: string[]; token: number; onToken: (t: number) => void; onClose: () => void }) {
  const [d, setD] = useState(0);
  const data = p.get('pre').data.slice(token * 16, token * 16 + 16);
  const same = names.findIndex((_, i) => i !== token && p.meta.ids[i] === p.meta.ids[token]);
  return (
    <Card x={150} y={110} w={560} title={`From a piece to ${m.width} numbers`} onClose={onClose}>
      <TokenPick names={names} token={token} onToken={onToken} />
      <p className="gp-small" style={{ marginTop: 8 }}>
        “{names[token]}” is number {whole(p.meta.ids[token])} in a list of {whole(m.vocab)} pieces. The model looks up its learned list:
      </p>
      <div className="tf-strips">
        <Strip name="Learned list" data={data} limit={maxAbs(data)} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="tf-calc">
        square {d + 1} = <mark>{num(data[d], 4)}</mark>
      </p>
      <p className="nx-card-foot">
        Shown are 16 of the {m.width} numbers. {same >= 0 ? `The same piece also stands at place ${same + 1}, and starts with exactly the same numbers. ` : ''}Nothing here tells the model where the piece stands.
      </p>
    </Card>
  );
}

/** An arrow made of two numbers, before (thin) and after (thick) it is turned. */
function Dial({ from, to, color, name, note }: { from: [number, number]; to: [number, number]; color: string; name: string; note: string }) {
  const size = Math.hypot(...from) || 1;
  const end = ([a, b]: [number, number]) => [75 + (a / size) * 58, 75 - (b / size) * 58];
  const [x0, y0] = end(from);
  const [x, y] = end(to);
  const angle = (Math.atan2(75 - y, x - 75) * 180) / Math.PI;
  return (
    <figure className="lm-dial">
      <figcaption>
        <b>{name}</b> <span>{note}</span>
      </figcaption>
      <svg viewBox="0 0 150 150" width="150" height="150" role="img" aria-label={`${name}: from ${num(from[0])}, ${num(from[1])} to ${num(to[0])}, ${num(to[1])}`}>
        <circle cx="75" cy="75" r="58" fill="none" stroke="var(--line)" />
        <path d="M75 8V142M8 75H142" stroke="var(--line)" />
        <path d={`M75 75L${x0} ${y0}`} stroke="var(--soft)" strokeWidth="2" strokeDasharray="4 3" />
        <g transform={`translate(75 75) rotate(${-angle})`} fill={color} stroke={color}>
          <path d="M0 0H50" strokeWidth="4" />
          <path d="M58 0L46 -6V6Z" stroke="none" />
        </g>
      </svg>
      <span className="lm-two">
        {num(from[0])}, {num(from[1])}
        <br />→ {num(to[0])}, {num(to[1])}
      </span>
    </figure>
  );
}

function RopeCard({ m, p, block, head, pair, names, onPair, onClose }: { m: Meta; p: Pack<Run>; block: number; head: number; pair: CellAt; names: string[]; onPair: (c: CellAt) => void; onClose: () => void }) {
  const [move, setMove] = useState(0);
  const [alone, setAlone] = useState(0);
  const [i, setI] = useState(4);
  const half = m.headSize / 2;
  useEffect(() => (setMove(0), setAlone(0)), [pair.q, pair.k, block, head]);
  const [q, k] = useMemo(() => [raw(p, m, 'q', block, head, pair.q), raw(p, m, 'k', block, head, pair.k)], [p, m, block, head, pair.q, pair.k]);
  const [pq, pk] = [pair.q + move, pair.k + move + alone];
  const [tq, tk] = [turned(q, pq, m.theta), turned(k, pk, m.theta)];
  const two = (a: Float32Array): [number, number] => [a[i], a[i + half]];
  const [Q, K] = [two(tq), two(tk)];
  const total = dot(tq, tk);
  const each = Float32Array.from({ length: half }, (_, j) => tq[j] * tk[j] + tq[j + half] * tk[j + half]);
  const degrees = (speed(i, m.headSize, m.theta) * 180) / Math.PI;
  const angle = (v: number) => (v >= 100 ? Math.round(v).toLocaleString('en') : v >= 1 ? v.toFixed(1) : v.toFixed(3));
  return (
    <Card x={150} y={84} w={900} title={`Turned by place: block ${block + 1}, head ${head + 1}`} onClose={onClose}>
      <div className="lm-picks">
        <TokenPick label="Query of" names={names} token={pair.q} onToken={(v) => onPair({ q: v, k: Math.min(pair.k, v) })} />
        <TokenPick label="Key of" names={names.slice(0, pair.q + 1)} token={pair.k} onToken={(v) => onPair({ q: pair.q, k: v })} />
        <label className="tf-pick">
          Arrow
          <select value={i} onChange={(ev) => setI(Number(ev.target.value))}>
            {Array.from({ length: half }, (_, j) => (
              <option key={j} value={j}>
                {j + 1} of {half}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="lm-rope">
        <Dial from={two(q)} to={Q} color="var(--tf-q)" name="Query" note={`“${names[pair.q]}”, place ${whole(pq + 1)}`} />
        <Dial from={two(k)} to={K} color="var(--tf-k)" name="Key" note={`“${names[pair.k]}”, place ${whole(pk + 1)}`} />
        <div>
          <label className="lm-slide">
            Move both
            <input type="range" min={0} max={1000} value={move} onChange={(ev) => setMove(Number(ev.target.value))} />
            <output>+{move}</output>
          </label>
          <label className="lm-slide">
            Move the key only
            <input type="range" min={-pair.k} max={pair.q - pair.k} value={alone} onChange={(ev) => setAlone(Number(ev.target.value))} />
            <output>{alone > 0 ? `+${alone}` : num(alone, 0)}</output>
          </label>
          <p className="tf-calc">
            arrow {i + 1} turns by {angle(degrees)}° per place
            <br />
            query: {whole(pq)} × {angle(degrees)}° = {angle(pq * degrees)}°
            <br />
            key: {whole(pk)} × {angle(degrees)}° = {angle(pk * degrees)}°
            <br />
            {num(Q[0])} × {num(K[0])} + {num(Q[1])} × {num(K[1])} = {num(each[i])}
            <br />
            all {half} arrows added = {num(total)}
            <br />÷ √{m.headSize} = <mark>{num(total / Math.sqrt(m.headSize))}</mark>
          </p>
        </div>
      </div>
      <div className="tf-strips">
        <Strip name="Each arrow adds" data={each} cols={half} limit={maxAbs(each)} pick={i} onPick={setI} />
        <Key />
      </div>
      <p className="nx-card-foot">
        A query has {m.headSize} numbers, so {half} arrows. The first turns fastest, the last hardly at all: fast ones tell near pieces apart, slow ones far pieces. The first piece is counted as place 0 in the sum. The dashed line is the arrow before it is turned. Values are never turned.
      </p>
    </Card>
  );
}

function GroupsCard({ m, p, block, head, pair, names, heads, onHead, onClose }: { m: Meta; p: Pack<Run>; block: number; head: number; pair: CellAt; names: string[]; heads: Head[]; onHead: (h: number) => void; onClose: () => void }) {
  const per = m.heads / m.groups;
  const N = p.meta.names.length;
  const at = pair.q * N + pair.k;
  const keys = Array.from({ length: m.groups }, (_, g) => heads[g * per].k.slice(pair.k * m.headSize, (pair.k + 1) * m.headSize));
  const saved = 2 * m.groups * m.headSize * m.layers;
  return (
    <Card x={300} y={84} w={880} title={`${m.heads} heads, ${m.groups} sets of keys and values: block ${block + 1}`} onClose={onClose}>
      <p className="gp-lead">
        “{names[pair.q]}” looks at “{names[pair.k]}”.
      </p>
      <div className="lm-groups">
        {keys.map((key, g) => (
          <section key={g}>
            <b>Key set {g + 1}</b>
            <Strip name="" data={key} limit={maxAbs(key)} />
            {Array.from({ length: per }, (_, i) => g * per + i).map((h) => (
              <button key={h} type="button" aria-pressed={h === head} onClick={() => onHead(h)}>
                <span>Head {h + 1}</span>
                <span>score {num(heads[h].scores[at])}</span>
                <b>{pct(heads[h].share[at])}</b>
              </button>
            ))}
          </section>
        ))}
      </div>
      <table className="gp-rows lm-count">
        <thead>
          <tr>
            <th />
            <th>shared, as here</th>
            <th>one set per head</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th>learned numbers for K and V, one block</th>
            <td>{whole(m.kParams + m.vParams)}</td>
            <td>{whole((m.kParams + m.vParams) * per)}</td>
          </tr>
          <tr>
            <th>numbers to remember per piece, all blocks</th>
            <td>{whole(saved)}</td>
            <td>{whole(saved * per)}</td>
          </tr>
        </tbody>
      </table>
      <p className="nx-card-foot">
        While it writes, a program keeps the keys and values of all earlier pieces, so it need not work them out again. For long texts this fills the memory. Sharing makes it {per} times smaller. The queries still differ, so the heads can look at different places.
      </p>
    </Card>
  );
}

function MlpCard({ model, p, block, names, token, onToken, onClose }: { model: Pack<Meta>; p: Pack<Run>; block: number; names: string[]; token: number; onToken: (t: number) => void; onClose: () => void }) {
  const m = model.meta;
  const N = p.meta.names.length;
  const [d, setD] = useState(0);
  const o = block * N + token;
  const cut = (n: string) => p.get(n).data.slice(o * 16, o * 16 + 16);
  const [pre, att, mlp] = [cut('pre'), cut('att'), cut('mlp')];
  const mid = pre.map((v, i) => v + att[i]);
  const w = model.get('w2').data.subarray(block * 16, block * 16 + 16);
  const rms = p.get('rms2').data[o];
  const norm = mid.map((v, i) => (v / rms) * w[i]);
  const out = mid.map((v, i) => v + mlp[i]);
  const limit = Math.max(...[pre, att, mid, mlp, out].map(maxAbs));
  return (
    <Card x={250} y={84} w={860} title={`Block ${block + 1}: RMS norm and SwiGLU`} onClose={onClose}>
      <TokenPick names={names} token={token} onToken={onToken} />
      <div className="gp-split" style={{ gridTemplateColumns: '1fr 330px', marginTop: 10 }}>
        <div>
          <div className="tf-strips">
            <Strip name="Comes in" data={pre} limit={limit} pick={d} onPick={setD} />
            <Strip name="+ attention" data={att} limit={limit} pick={d} onPick={setD} />
            <Strip name="= sum" data={mid} limit={limit} pick={d} onPick={setD} />
            <Strip name="rescaled for the MLP" data={norm} limit={maxAbs(norm)} pick={d} onPick={setD} />
            <Strip name="+ MLP" data={mlp} limit={limit} pick={d} onPick={setD} />
            <Strip name="= goes out" data={out} limit={limit} pick={d} onPick={setD} />
            <Key />
          </div>
          <p className="tf-calc">
            <b>square {d + 1}</b>
            <br />
            sum: {num(pre[d], 3)} {plus(att[d], 3)} = {num(mid[d], 3)}
            <br />
            RMS norm: {num(mid[d], 3)} ÷ {num(rms, 3)} × {num(w[d], 3)} = <mark>{num(norm[d], 3)}</mark>
            <br />
            out: {num(mid[d], 3)} {plus(mlp[d], 3)} = <mark>{num(out[d], 3)}</mark>
          </p>
        </div>
        <div>
          <b>The strongest of {whole(m.wide)} inner numbers</b>
          <table className="gp-rows">
            <thead>
              <tr>
                <th>number</th>
                <th>gate</th>
                <th>SiLU</th>
                <th>× value</th>
                <th>= through</th>
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: 6 }, (_, i) => {
                const [g, u] = [p.get('gate').data[o * 6 + i], p.get('up').data[o * 6 + i]];
                return (
                  <tr key={i}>
                    <td>{whole(p.get('nid').data[o * 6 + i] + 1)}</td>
                    <td>{num(g)}</td>
                    <td>{num(silu(g))}</td>
                    <td>{num(u)}</td>
                    <td>{num(silu(g) * u)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="gp-small" style={{ marginTop: 6 }}>
            SiLU lets positive gates through nearly unchanged and presses negative ones towards 0. The value can have either sign.
          </p>
        </div>
      </div>
      <p className="nx-card-foot">
        {num(rms, 3)} is the root of the mean square over all {m.width} numbers of this row; 16 of them are shown. {token === 0 ? 'The first piece often has a few very large numbers, so its value is far bigger than for the others.' : 'The last factor is learned, one for each of the numbers.'}
      </p>
    </Card>
  );
}

function LensCard({ st, onClose }: { st: Run['steps'][number]; onClose: () => void }) {
  const goal = plain(st.names[0]);
  const third = Math.ceil(st.lens.length / 2);
  return (
    <Card x={500} y={110} w={690} title="What if it stopped after this block?" onClose={onClose}>
      <div className="gp-split">
        {[0, 1].map((c) => (
          <table key={c} className="gp-rows">
            <thead>
              <tr>
                <th>block</th>
                <th>best guess</th>
                <th>chance</th>
                <th>“{goal}”</th>
              </tr>
            </thead>
            <tbody>
              {st.lens.slice(c * third, (c + 1) * third).map(([name, a, b], i) => (
                <tr key={i} data-on={name === st.names[0] || undefined}>
                  <td>{c * third + i + 1}</td>
                  <td>{plain(name)}</td>
                  <td>{pct(a)}</td>
                  <td>{b < 0.0005 ? '<0.1%' : pct(b)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ))}
      </div>
      <p className="nx-card-foot">
        We took the last row after each block and gave it straight to the last step. The model was not trained for this, so early guesses look odd. Rows that already have the final answer are marked. This model often turns to its answer very late.
      </p>
    </Card>
  );
}

function NoneCard({ S, onClose }: { S: Run; onClose: () => void }) {
  const rows = [
    ['as_is', 'As it is', 'places 1, 2, 3, …'],
    ['later', 'All moved', 'places 1,001, 1,002, …'],
    ['none', 'Nothing turned', 'all at the same place'],
  ] as const;
  return (
    <Card x={250} y={110} w={900} title="What if the places change?" onClose={onClose}>
      <div className="lm-turn">
        {rows.map(([key, name, note]) => (
          <section key={key}>
            <h3>{name}</h3>
            <p className="gp-small">{note}</p>
            <ul className="gp-two lm-best">
              {S.turn[key].best.map(([n, v], i) => (
                <li key={i}>
                  <b>{plain(n)}</b>
                  <span aria-hidden="true">
                    <i style={{ transform: `scaleX(${Math.max(0.004, v)})` }} />
                  </span>
                  <small>{pct(v)}</small>
                </li>
              ))}
            </ul>
            <p className="lm-out">
              <span>{S.text}</span> <mark>{S.turn[key].out.replace(/\n+/g, ' ↵ ')}</mark>
            </p>
          </section>
        ))}
      </div>
      <p className="nx-card-foot">
        PyTorch really wrote these texts, ten pieces each, always taking the best one; ↵ is a new line. In the last run every piece has place 0, so no arrow is turned. The mask is still there, so the model knows what came before, but not in which order.
      </p>
    </Card>
  );
}

function Article({ m }: { m: Meta }) {
  return (
    <>
      <h2>What is Llama?</h2>
      <p>
        Llama is a family of language models from Meta, first published in 2023. Its design became a common pattern, and many open models follow it. It does the same job as{' '}
        <a href="/gpt2/">GPT-2</a>: read a text and give every possible next piece a chance.
      </p>
      <h2>Which model runs here</h2>
      <p>
        <b>Not Meta’s.</b> This page uses SmolLM2-135M from Hugging Face, a small open model built with the same parts. Meta’s models are much larger. What you learn here about the parts is true
        for both. The numbers and the texts belong to SmolLM2 alone.
      </p>
      <h2>What changed since GPT-2</h2>
      <div className="tf-scroll">
        <table className="tf-table">
          <thead>
            <tr>
              <td />
              <th scope="col">GPT-2 small</th>
              <th scope="col">Here</th>
            </tr>
          </thead>
          <tbody>
            {[
              ['Place in the text', 'a learned list, added once', 'turns queries and keys, in every block'],
              ['Rescaling', 'mean and spread', 'root of the mean square'],
              ['MLP', 'GELU', 'SwiGLU: gate times value'],
              ['Keys and values', 'one set per head', `one set for ${m.heads / m.groups} heads`],
              ['Blocks and heads', '12 × 12', `${m.layers} × ${m.heads}`],
              ['Longest text, in pieces', '1,024', whole(m.context)],
            ].map(([a, b, c]) => (
              <tr key={a}>
                <th scope="row">{a}</th>
                <td>{b}</td>
                <td>{c}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2>Why turn arrows?</h2>
      <p>
        If both arrows of a pair turn by the same angle, the angle between them stays. So the score of two pieces depends on their distance, not on where the pair stands. A learned list of
        places ends at its last entry. An angle can always be worked out, although a model still gets worse far beyond the lengths it was trained on.
      </p>
      <h2>What is real on this page</h2>
      <p>
        Everything was computed by SmolLM2-135M with its published weights, and saved for four texts. Your browser turns the saved queries and keys itself and rebuilds the shares of all{' '}
        {m.layers * m.heads} heads. The model always takes the best piece here.
      </p>
      <div className="tf-scroll">
        <table className="tf-table">
          <tbody>
            {(
              [
                ['Numbers per piece', m.width],
                ['Numbers in one query or key', m.headSize],
                ['Numbers inside the MLP', whole(m.wide)],
                ['Pieces it knows', whole(m.vocab)],
                ['Learned numbers in the piece lists', whole(m.tableParams)],
                ['Learned numbers in one block', whole(m.layerParams)],
                ['… of these for queries', whole(m.qParams)],
                ['… for keys and values', whole(m.kParams + m.vParams)],
                ['… for putting the heads together', whole(m.oParams)],
                ['… in the MLP', whole(m.mlpParams)],
                ['Learned numbers in total', whole(m.params)],
              ] as const
            ).map(([a, b]) => (
              <tr key={a}>
                <th scope="row">{a}</th>
                <td>{b}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>Counted from the model itself, run with PyTorch {m.torch.split('+')[0]} and the Hugging Face transformers library.</p>
      <h2>What it cannot do</h2>
      <p>
        This is a very small model. It writes likely words, not true ones, and it soon loses the thread. This version was not trained to follow instructions or to chat.
      </p>
      <h2>Go on from here</h2>
      <p>
        <a href="/moe/">Mixture of experts</a> changes the MLP again. <a href="/t5/">T5</a> uses the distance in another way: it adds a learned value to the score.
      </p>
    </>
  );
}
