import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, NetPage, type TourStep } from '../../net';
import { Choice, Grid, Key, maxAbs, num, pct, usePack } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { AttentionCard, NextCard, Strip, TokenPick, plus } from '../gpt2/Cards';
import { chances, crop, pieceList } from '../gpt2/text';
import { Net, NAME, type Zoom } from './Net';
import { KINDS, bucket, headsOf, scoresAt, word, type Kind, type Meta, type Run } from './run';
import './t5.css';

const whole = (n: number) => n.toLocaleString('en');
/** For each text, a cross-attention head that finds the matching word: [block, head]. */
const MATCH: Array<[number, number]> = [[4, 5], [2, 3], [4, 6], [2, 3], [3, 0]];
type Heads = Record<Kind, number>;
type Blocks = { enc: number; dec: number };

export default function Page() {
  const { pack, gate } = usePack<Meta>('t5/model');
  return pack ? <Loader model={pack} /> : <div className="xp-page">{gate}</div>;
}
function Loader({ model }: { model: Pack<Meta> }) {
  const [r, setR] = useState(0);
  const [last, setLast] = useState<Pack<Run> | null>(null);
  const { pack, gate } = usePack<Run>(`t5/r${r}`);
  useEffect(() => {
    if (pack) setLast(pack);
  }, [pack]);
  const shown = pack ?? last;
  return shown ? <Explainer model={model} p={shown} r={r} onRun={setR} /> : <div className="xp-page">{gate}</div>;
}

const TOUR: Array<TourStep & { zoom: Zoom; big?: Kind; step?: number; enc?: [number, number]; self?: [number, number]; cross?: [number, number]; pair?: CellAt }> = [
  { zoom: null, step: 1, title: 'Text in, text out', text: 'T5 does every task the same way. The task is written in front: “translate English to German”. The encoder above reads the text. The decoder below writes the answer, one piece at a time.' },
  { zoom: 'embed', step: 1, title: 'Pieces become numbers', text: 'Each piece has 512 learned numbers. GPT-2 adds a second list for the place in the text. T5 does not. It must learn the order in another way.' },
  { zoom: null, step: 1, big: 'encSelf', enc: [0, 7], title: 'The encoder reads both ways', text: 'Every piece may look at every other. Head 8 in the first block mostly looks one piece ahead. How does it know what is next to it?' },
  { zoom: 'distance', step: 1, big: 'encSelf', enc: [0, 7], left: true, title: 'Only the distance counts', text: 'Each head has 32 learned values, one for each range of distances. Head 8 gives +5.6 to the piece just after. The value is added to the score.' },
  { zoom: 'encSelf', step: 1, big: 'encSelf', enc: [0, 7], pair: { q: 6, k: 7 }, title: 'See it in the sum', text: '“garden” looks at “is”, one piece ahead. First the dot product of query and key, then + 5.6 for the distance, then softmax. T5 does not divide by √64 as others do.' },
  { zoom: null, step: 1, big: 'decSelf', self: [0, 0], title: 'The decoder looks back', text: 'The decoder starts with a start token. Its first attention sees only what is already written. Later pieces are crossed out, as in GPT-2.' },
  { zoom: null, step: 1, big: 'decCross', cross: [4, 5], title: 'The bridge between both halves', text: 'In cross-attention the queries come from the decoder, and keys and values come down from the encoder. To write “Garten”, this head takes 87% from “garden”.' },
  { zoom: null, step: 5, big: 'decCross', cross: [4, 5], title: 'The order changes', text: 'German puts “schön” at the end. After “Frühling” this head goes back to “beautiful”, with 92%. Follow the coloured words at the top right.' },
  { zoom: 'decMlp', step: 5, left: true, title: 'Then each piece works alone', text: 'The MLP widens 512 numbers to 2,048. Everything below 0 becomes exactly 0. That leaves only a small part switched on.' },
  { zoom: 'next', step: 5, left: true, title: 'A chance for every piece', text: 'The last row is compared with the same learned lists that turned pieces into numbers. “schön” wins with 49%. T5 writes it and runs the decoder again.' },
  { zoom: 'tasks', step: 5, left: true, title: 'Change only the task', text: 'PyTorch ran the same sentence with other words in front. It became French, Romanian, or a judgement such as “positive”. The network and its weights stayed the same.' },
];

function Explainer({ model, p, r, onRun }: { model: Pack<Meta>; p: Pack<Run>; r: number; onRun: (r: number) => void }) {
  const m = model.meta;
  const S = p.meta;
  const [step, setStep] = useState(1);
  const [block, setBlock] = useState<Blocks>({ enc: 0, dec: MATCH[0][0] });
  const [heads, setHeads] = useState<Heads>({ encSelf: 7, decSelf: 0, decCross: MATCH[0][1] });
  const [big, setBig] = useState<Kind>('decCross');
  const [zoom, setZoom] = useState<Zoom>(null);
  const [picked, setPicked] = useState<({ kind: Kind } & CellAt) | null>(null);
  const [token, setToken] = useState<{ side: 'enc' | 'dec'; i: number }>({ side: 'enc', i: 6 });
  const [playing, setPlaying] = useState(false);

  const src = useMemo(() => S.src.map(word), [S]);
  const written = useMemo(() => S.tgt.map(word), [S]);
  const slots = S.tgt.length - 1;
  const n = src.length;
  const at = Math.min(step, slots - 1);
  const t = at + 1;
  const all = useMemo(() => ({ encSelf: headsOf(p, model, 'encSelf'), decSelf: headsOf(p, model, 'decSelf'), decCross: headsOf(p, model, 'decCross') }), [p, model]);
  const full = useMemo(() => Object.fromEntries(KINDS.map((k) => [k, all[k].map((b) => b.map((h) => h.share))])) as Record<Kind, Float32Array[][]>, [all]);
  const open = (k: Kind) => all[k][k === 'encSelf' ? block.enc : block.dec][heads[k]];
  /** The open head, cut to the rows that are written. */
  const part = (k: Kind) => {
    const H = open(k);
    if (k === 'encSelf') return H;
    const cols = k === 'decSelf' ? t : n;
    const cut = (a: Float32Array) => crop(a, H.cols, t, cols);
    return { ...H, rows: t, cols, scores: cut(H.scores), share: cut(H.share), bias: H.bias && cut(H.bias) };
  };
  const parts = { encSelf: part('encSelf'), decSelf: part('decSelf'), decCross: part('decCross') };
  const best = (k: Kind, q: number): CellAt => {
    const row = parts[k].share.subarray(q * parts[k].cols, (q + 1) * parts[k].cols);
    return { q, k: row.indexOf(Math.max(...row)) };
  };
  const pairs = Object.fromEntries(
    KINDS.map((k) => [k, picked?.kind === k && picked.q < parts[k].rows && picked.k < parts[k].cols ? { q: picked.q, k: picked.k } : best(k, k === 'encSelf' ? Math.min(6, n - 1) : t - 1)]),
  ) as Record<Kind, CellAt>;
  const scores = useMemo(() => scoresAt(p, at), [p, at]);
  const { p: chance, rest } = chances(scores, 1);
  const st = S.steps[at];

  useEffect(() => {
    if (!playing) return;
    if (at >= slots - 1) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(() => (setPicked(null), setStep(at + 1)), 1200);
    return () => clearTimeout(id);
  }, [playing, at, slots]);

  const close = () => setZoom(null);
  const go = (i: number) => {
    setPlaying(false);
    setPicked(null);
    setStep(i);
  };
  const choose = (i: number) => {
    onRun(i);
    go(1);
    setBlock({ enc: 0, dec: MATCH[i][0] });
    setHeads({ encSelf: 7, decSelf: 0, decCross: MATCH[i][1] });
    setBig('decCross');
    setToken({ side: 'enc', i: 6 });
    close();
  };
  const cross = parts.decCross.share.subarray((t - 1) * n, t * n);
  const tok = { side: token.side, i: Math.min(token.i, (token.side === 'enc' ? n : t) - 1) };
  const attention = zoom === 'encSelf' || zoom === 'decSelf' || zoom === 'decCross' ? zoom : null;

  return (
    <NetPage
      title="T5 Explainer"
      tagline="Every task is text in, text out"
      kind="recorded"
      tour={TOUR}
      onTour={(i) => {
        const s = i === null ? null : TOUR[i];
        if (!s) {
          setPlaying(false);
          close();
          return;
        }
        choose(0);
        go(s.step ?? 1);
        if (s.big) setBig(s.big);
        setBlock({ enc: s.enc?.[0] ?? 0, dec: s.cross?.[0] ?? s.self?.[0] ?? MATCH[0][0] });
        setHeads({ encSelf: s.enc?.[1] ?? 7, decSelf: s.self?.[1] ?? 0, decCross: s.cross?.[1] ?? MATCH[0][1] });
        if (s.pair && s.big) setPicked({ kind: s.big, ...s.pair });
        setZoom(s.zoom);
      }}
      controls={
        <>
          <label className="gp-select">
            <select aria-label="Task and text" value={r} onChange={(ev) => choose(Number(ev.target.value))}>
              {m.runs.map((x, i) => (
                <option key={i} value={i}>
                  {x.title}
                </option>
              ))}
            </select>
          </label>
          <span className="xp-player">
            <button type="button" className="xp-btn" disabled={at === 0} onClick={() => go(at - 1)}>
              Back
            </button>
            <button
              type="button"
              className="xp-btn"
              onClick={() => {
                if (!playing && at >= slots - 1) go(0);
                setPlaying(!playing);
              }}
            >
              {playing ? 'Pause' : 'Write'}
            </button>
            <button type="button" className="xp-btn" disabled={at >= slots - 1} onClick={() => go(at + 1)}>
              Next
            </button>
          </span>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'tasks'} onClick={() => setZoom(zoom === 'tasks' ? null : 'tasks')}>
            Change the task
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'distance'} onClick={() => setZoom(zoom === 'distance' ? null : 'distance')}>
            Distance values
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'blind'} onClick={() => setZoom(zoom === 'blind' ? null : 'blind')}>
            Switch off distance
          </button>
        </>
      }
      article={<Article m={m} />}
    >
      <Net
        layers={m.layers}
        src={src}
        tgt={written.slice(0, t)}
        slots={slots}
        full={full}
        share={{ encSelf: parts.encSelf.share, decSelf: parts.decSelf.share, decCross: parts.decCross.share }}
        block={block}
        heads={heads}
        big={big}
        zoom={zoom}
        pairs={pairs}
        answers={st.names.map((name, i) => ({ name: word(name), p: chance[i], chosen: i === 0 }))}
        rest={`all ${whole(m.vocab - 10)} others: ${pct(rest + chance.slice(10).reduce((a, b) => a + b, 0))}`}
        side={
          <>
            <p className="t5-words" aria-label="Text in">
              <b>In</b>
              {src.map((w, i) => (
                <span key={i} style={{ background: `color-mix(in srgb, var(--share) ${Math.round(cross[i] * 80)}%, var(--sunk))` }} title={`${w}: ${pct(cross[i])}`}>
                  {w}
                </span>
              ))}
            </p>
            <p className="t5-words" aria-label="Text out">
              <b>Out</b>
              {written.slice(1).map((w, i) =>
                i > at ? (
                  <i key={i} />
                ) : (
                  <button key={i} type="button" data-now={i === at || undefined} aria-label={`Go to the step that writes ${w}`} onClick={() => go(i)}>
                    {w}
                  </button>
                ),
              )}
            </p>
            <p className="gp-small">
              To write “{written[at + 1]}”, cross-attention block {block.dec + 1}, head {heads.decCross + 1} looks at the coloured words.
            </p>
          </>
        }
        onToken={(side, i) => {
          setToken({ side, i });
          setZoom('embed');
        }}
        onBlock={(side, b, kind, head) => {
          setBlock({ ...block, [side]: b });
          setPicked(null);
          if (kind && head !== undefined) {
            setHeads({ ...heads, [kind]: head });
            setBig(kind);
          }
          if (attention) close();
        }}
        onHead={(k, h) => (setHeads({ ...heads, [k]: h }), setPicked(null))}
        onBig={(k) => (setBig(k), close())}
        onZoom={setZoom}
        onPair={(kind, c) => setPicked({ kind, ...c })}
      >
        {zoom === 'embed' && <EmbedCard m={m} p={p} at={tok} src={src} tgt={written.slice(0, t)} onAt={setToken} onClose={close} />}
        {attention && (
          <AttentionCard
            x={60}
            y={96}
            title={`${NAME[attention]}, block ${(attention === 'encSelf' ? block.enc : block.dec) + 1}, head ${heads[attention] + 1}`}
            head={parts[attention]}
            masked={attention === 'decSelf'}
            bias={attention === 'decCross' ? undefined : 'distance'}
            rowNames={attention === 'encSelf' ? src : written.slice(0, t)}
            colNames={attention === 'decSelf' ? written.slice(0, t) : src}
            pair={pairs[attention]}
            onPair={(c) => setPicked({ kind: attention, ...c })}
            onClose={close}
            sweepKey={`${r}-${attention}-${block.enc}-${block.dec}-${heads[attention]}`}
            foot={
              attention === 'decCross'
                ? 'Rows are written pieces and look; columns are pieces of the input. Two texts have no common count of places, so there is no distance value here. The row of the last written piece prepares the next one.'
                : 'The distance value is learned for each head, and all blocks share it. T5 does not divide the dot product by √64. Its weights start out small instead, and learn from there.'
            }
          />
        )}
        {(zoom === 'encMlp' || zoom === 'decMlp') && (
          <MlpCard m={m} p={p} side={zoom === 'encMlp' ? 'enc' : 'dec'} block={zoom === 'encMlp' ? block.enc : block.dec} names={zoom === 'encMlp' ? src : written.slice(0, t)} key={zoom} start={zoom === 'encMlp' ? pairs.encSelf.q : t - 1} onClose={close} />
        )}
        {zoom === 'next' && (
          <NextCard
            x={560}
            y={96}
            key={`${r}-${at}`}
            scores={{ ...scores, names: scores.names.map(word) }}
            temperature={1}
            k={Infinity}
            vocab={m.vocab}
            rowName={`Row of “${written[at]}”`}
            row={p.get('final').data.slice(at * m.width, (at + 1) * m.width)}
            list={(i) => pieceList(p, p.get('which').data[at * 6 + i])}
            foot="The lists are the same ones that turned the pieces into numbers, so the model needs only one table for both ends. T5 here always takes the best piece. It stops when the best piece is the end sign."
            onClose={close}
          />
        )}
        {zoom === 'tasks' && <TasksCard m={m} onClose={close} />}
        {zoom === 'distance' && <DistanceCard model={model} head={heads.encSelf} onClose={close} />}
        {zoom === 'blind' && <BlindCard m={m} r={r} onClose={close} />}
      </Net>
    </NetPage>
  );
}

function EmbedCard({ m, p, at, src, tgt, onAt, onClose }: { m: Meta; p: Pack<Run>; at: { side: 'enc' | 'dec'; i: number }; src: string[]; tgt: string[]; onAt: (a: { side: 'enc' | 'dec'; i: number }) => void; onClose: () => void }) {
  const names = at.side === 'enc' ? src : tgt;
  const row = (side: 'enc' | 'dec', i: number) => p.get(`${side}Pre`).data.slice(i * 16, i * 16 + 16);
  const data = row(at.side, at.i);
  const [d, setD] = useState(0);
  return (
    <Card x={150} y={110} w={560} title="From a piece to 512 numbers" onClose={onClose}>
      <Choice label="Text" options={[{ value: 'enc', label: 'Text in' }, { value: 'dec', label: 'Written so far' }]} value={at.side} onChange={(side) => onAt({ side, i: 0 })} />
      <div style={{ marginTop: 10 }}>
        <TokenPick names={names} token={at.i} onToken={(i) => onAt({ side: at.side, i })} />
      </div>
      <p className="gp-small" style={{ marginTop: 8 }}>
        “{names[at.i]}” is one of {whole(m.vocab)} pieces.{at.side === 'enc' && ` Its number is ${whole(p.meta.srcIds[at.i])}.`} The model looks up its learned list:
      </p>
      <div className="tf-strips">
        <Strip name="Learned list" data={data} limit={maxAbs(data)} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="tf-calc">
        square {d + 1} = <mark>{num(data[d], 3)}</mark>
      </p>
      <p className="nx-card-foot">
        Shown are 16 of the {m.width} numbers. Nothing is added for the place in the text: the same piece starts with the same numbers everywhere. English, German, French and Romanian share this one table.
      </p>
    </Card>
  );
}

function MlpCard({ m, p, side, block, names, start, onClose }: { m: Meta; p: Pack<Run>; side: 'enc' | 'dec'; block: number; names: string[]; start: number; onClose: () => void }) {
  const [picked, setToken] = useState(start);
  const token = Math.min(picked, names.length - 1);
  const [d, setD] = useState(0);
  const rows = side === 'enc' ? p.meta.src.length : p.meta.tgt.length - 1;
  const o = block * rows + token;
  const cut = (name: string) => p.get(side + name).data.slice(o * 16, o * 16 + 16);
  const lines: Array<[string, Float32Array]> = [['Comes in', cut('Pre')], [side === 'enc' ? '+ attention' : '+ self-attention', cut('SelfOut')], ...(side === 'dec' ? [['+ cross-attention', cut('CrossOut')] as [string, Float32Array]] : []), ['+ MLP', cut('Mlp')], ['= goes out', cut('Block')]];
  const limit = Math.max(...lines.map(([, a]) => maxAbs(a)));
  const active = p.get(`${side}Active`).data[o];
  return (
    <Card x={360} y={100} w={740} title={`${side === 'enc' ? 'Encoder' : 'Decoder'} block ${block + 1}: attention and MLP add to the row`} onClose={onClose}>
      <TokenPick names={names} token={token} onToken={setToken} />
      <div className="gp-split" style={{ gridTemplateColumns: '1fr 230px', marginTop: 10 }}>
        <div>
          <div className="tf-strips">
            {lines.map(([name, a]) => (
              <Strip key={name} name={name} data={a} limit={limit} pick={d} onPick={setD} />
            ))}
            <Key />
          </div>
          <p className="tf-calc">
            square {d + 1}: {num(lines[0][1][d], 3)} {lines.slice(1, -1).map(([, a]) => plus(a[d], 3)).join(' ')} = <mark>{num(lines[lines.length - 1][1][d], 3)}</mark>
          </p>
        </div>
        <div>
          <b>The strongest of {whole(m.wide)} inner numbers</b>
          <table className="gp-rows">
            <thead>
              <tr>
                <th>number</th>
                <th>after ReLU</th>
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: 6 }, (_, i) => (
                <tr key={i}>
                  <td>{whole(p.get(`${side}Nid`).data[o * 6 + i] + 1)}</td>
                  <td>{num(p.get(`${side}Nout`).data[o * 6 + i], 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="gp-small">
            Above 0 for this piece: {whole(active)} of {whole(m.wide)}, or {pct(active / m.wide)}. The others are exactly 0.
          </p>
        </div>
      </div>
      <p className="nx-card-foot">Shown are 16 of the {m.width} numbers. Before each part the row is rescaled: divided by the root of its mean square, then multiplied by learned numbers. T5 does not take the mean away first.</p>
    </Card>
  );
}

function TasksCard({ m, onClose }: { m: Meta; onClose: () => void }) {
  return (
    <Card x={300} y={110} w={760} title="Same sentence, other task" onClose={onClose}>
      <table className="t5-table">
        <thead>
          <tr>
            <th scope="col">Written in front</th>
            <th scope="col">T5 writes</th>
          </tr>
        </thead>
        <tbody>
          {m.tasks.map((x) => (
            <tr key={x.prefix}>
              <td>{x.prefix ? <b>{x.prefix}</b> : <i>nothing</i>}</td>
              <td>{x.out}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        PyTorch ran the sentence “{m.tasks[0].text}” once for each line. T5 learned these exact words in training. “cola” asks if a sentence is good English, “sst2” if it sounds positive. With nothing in front it still writes German, only in another order.
      </p>
    </Card>
  );
}

const SPAN = 15;
function DistanceCard({ model, head, onClose }: { model: Pack<Meta>; head: number; onClose: () => void }) {
  const m = model.meta;
  const [side, setSide] = useState<'enc' | 'dec'>('enc');
  const [at, setAt] = useState({ row: head, col: SPAN + 1 });
  const cols = SPAN * 2 + 1;
  const from = side === 'enc' ? -SPAN : -SPAN * 2;
  const values = model.get(`${side}Bias`).data;
  const data = Float32Array.from({ length: m.heads * cols }, (_, i) => values[Math.floor(i / cols) * m.buckets + bucket((i % cols) + from, side === 'enc', m.buckets, m.far)]);
  const d = at.col + from;
  const same = Array.from({ length: 2 * m.far + 1 }, (_, i) => i - m.far).filter((x) => (side === 'enc' || x <= 0) && bucket(x, side === 'enc', m.buckets, m.far) === bucket(d, side === 'enc', m.buckets, m.far));
  const words = (x: number) => (x === 0 ? 'itself' : `${Math.abs(x)} ${Math.abs(x) === 1 ? 'piece' : 'pieces'} ${x < 0 ? 'back' : 'ahead'}`);
  return (
    <Card x={250} y={110} w={760} title="The learned value of a distance" onClose={onClose}>
      <Choice label="Half" options={[{ value: 'enc', label: 'Encoder' }, { value: 'dec', label: 'Decoder' }]} value={side} onChange={(s) => (setSide(s), setAt({ row: at.row, col: s === 'enc' ? SPAN + 1 : 2 * SPAN - 1 }))} />
      <div className="t5-far">
        <span />
        <div className="t5-far-top">
          <span>{words(from)}</span>
          {side === 'enc' && <span>itself</span>}
          <span>{side === 'enc' ? words(SPAN) : 'itself'}</span>
        </div>
        <div className="gp-off-side">
          {Array.from({ length: m.heads }, (_, h) => (
            <span key={h}>head {h + 1}</span>
          ))}
        </div>
        <Grid data={data} rows={m.heads} cols={cols} limit={maxAbs(data)} label={`Distance values of the ${side === 'enc' ? 'encoder' : 'decoder'}`} selected={at} onSelect={setAt} />
      </div>
      <Key />
      <p className="tf-calc">
        head {at.row + 1}, {words(d)}: <mark>{plus(data[at.row * cols + at.col], 2)}</mark>
        <br />
        {same.length === 1 ? 'this distance has a value of its own' : `the same value for ${Math.min(...same.map(Math.abs))} to ${Math.max(...same.map(Math.abs)) === m.far ? 'any number of' : Math.max(...same.map(Math.abs))} pieces ${d < 0 ? 'back' : 'ahead'}`}
      </p>
      <p className="nx-card-foot">
        The value is added to the score of every pair with this distance, in all {m.layers} blocks. Near distances have a value each. Far ones share: it matters little whether a word is 40 or 45 pieces away. {side === 'dec' && 'The decoder never looks ahead, so all 32 values are for looking back.'}
      </p>
    </Card>
  );
}

function BlindCard({ m, r, onClose }: { m: Meta; r: number; onClose: () => void }) {
  const b = m.blind[r];
  return (
    <Card x={300} y={120} w={760} title="What if T5 cannot tell the distance?" onClose={onClose}>
      <p className="gp-lead">{m.runs[r].text}</p>
      <table className="t5-table">
        <thead>
          <tr>
            <th scope="col">Distance values</th>
            <th scope="col">T5 writes</th>
          </tr>
        </thead>
        <tbody>
          {(
            [
              ['as learned', m.runs[r].out],
              ['0 in the decoder', b.dec],
              ['0 in the encoder', b.enc],
              ['0 in both', b.both],
            ] as const
          ).map(([a, out]) => (
            <tr key={a}>
              <td>
                <b>{a}</b>
              </td>
              <td>{out}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        PyTorch really wrote these texts, up to 24 pieces each; “…” means it had not stopped by then. Without distances the encoder sees a bag of words with no order. The decoder still knows a little, because it only sees what is already written.
      </p>
    </Card>
  );
}

function Article({ m }: { m: Meta }) {
  return (
    <>
      <h2>What is T5?</h2>
      <p>
        T5 stands for “text-to-text transfer transformer”. Google published it in 2019. It keeps both halves of the <a href="/transformer/">Transformer</a>: an encoder that reads and a
        decoder that writes. Its idea is simple. Translation, summaries, questions and even yes-or-no judgements all become the same job: read a text, write a text.
      </p>
      <h2>How it learned</h2>
      <p>
        First it filled gaps in a large collection of web pages, called C4. Short stretches of text were cut out, and the decoder had to write them. After that it practised many tasks, each
        with its own words in front. This is why “translate English to German:” works, and why other wordings may not.
      </p>
      <h2>Knowing the order by distance</h2>
      <p>
        Attention alone does not know which word stands where. GPT-2 and <a href="/bert/">BERT</a> add a learned list for each place. T5 adds one number to the score instead, and that
        number depends only on how far apart two pieces are. There are {m.buckets} values per head, and the six blocks share them.
      </p>
      <h2>What is real on this page</h2>
      <p>
        All numbers come from T5 small with its published weights. PyTorch wrote five answers, always taking the best piece, and we saved those runs. Your browser rebuilds the shares of all
        {' '}{m.layers * m.heads * 3} heads from the saved queries, keys and distance values.
      </p>
      <div className="tf-scroll">
        <table className="tf-table">
          <tbody>
            {(
              [
                ['Encoder blocks', m.layers],
                ['Decoder blocks', m.layers],
                ['Heads in each attention', m.heads],
                ['Numbers per piece', m.width],
                ['Numbers inside the MLP', whole(m.wide)],
                ['Pieces it knows', whole(m.vocab)],
                ['Learned numbers in the piece lists', whole(m.tableParams)],
                ['Learned numbers in the encoder blocks', whole(m.encParams)],
                ['Learned numbers in the decoder blocks', whole(m.decParams)],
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
      <p>
        Counted from the model itself, run with PyTorch {m.torch.split('+')[0]} and the Hugging Face transformers library. The total also has {whole(m.params - m.tableParams - m.encParams - m.decParams)} numbers for
        the last rescaling of each half.
      </p>
      <h2>Where it goes wrong</h2>
      <p>
        This is the smallest T5. For “umbrella” it writes “Sonnenschirm”, which is a parasol, although the sentence is about rain. Its summary of the bridge text copies the first sentence and
        leaves the broken cables out. The larger ones do better.
      </p>
      <h2>Go on from here</h2>
      <p>
        <a href="/gpt2/">GPT-2</a> keeps only the writing half, and <a href="/bert/">BERT</a> only the reading half. <a href="/whisper/">Whisper</a> has both halves too, but reads sound.
      </p>
    </>
  );
}
