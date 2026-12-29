import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Choice, Grid, Key, maxAbs, num, pct } from '../../ui';
import { Strip, plus, small } from '../gpt2/Cards';
import type { Node } from './Net';
import { guess, relu, title, type Guess, type Meta } from './run';

const whole = (n: number) => n.toLocaleString('en');
const TABLES = ['person', 'film', 'genre', 'decade'];
export const decadeName = (s: string) => (s === 'unknown' ? 'unknown' : `${s}s`);
export const stars = (v: number) => `${v} ${v === 1 ? 'star' : 'stars'}`;

function Inputs({ m, input, onInput }: { m: Meta; input: number; onInput: (i: number) => void }) {
  return (
    <div className="dr-chips" role="group" aria-label="Input">
      {m.inputs.map((n, i) => (
        <button key={n} type="button" aria-pressed={i === input} onClick={() => onInput(i)}>
          {n}
        </button>
      ))}
    </div>
  );
}

export function LookupCard({ model, g, person, film, input, onInput, onPerson, onFilm, onClose }: { model: Pack<Meta>; g: Guess; person: number; film: number; input: number; onInput: (i: number) => void; onPerson: (i: number) => void; onFilm: (i: number) => void; onClose: () => void }) {
  const m = model.meta;
  const table = model.get(TABLES[input]).data;
  const rows = table.length / m.dim;
  const f = m.films[film];
  const [genre, setGenre] = useState(f.genres[0]);
  const [d, setD] = useState(0);
  const g1 = f.genres.includes(genre) ? genre : f.genres[0];
  const at = [person, film, g1, f.decade][input];
  const name = [`Person ${at + 1}`, title(m.films[at]?.title ?? ''), m.genres[at], decadeName(m.decades[at] ?? '')][input];
  const change = input === 0 ? onPerson : input === 1 ? onFilm : input === 2 ? (i: number) => f.genres.includes(i) && setGenre(i) : undefined;
  const list = input === 2 ? f.genres : [at];
  const limit = maxAbs(table);
  return (
    <Card x={250} y={64} w={680} title={`Look up: ${m.inputs[input]}`} onClose={onClose}>
      <Inputs m={m} input={input} onInput={onInput} />
      <div className="gp-split" style={{ gridTemplateColumns: '210px 1fr' }}>
        <div className={rows > 30 ? 'dr-long' : undefined}>
          <Grid data={table} rows={rows} cols={m.dim} limit={limit} label={`Table: ${rows} rows of ${m.dim} numbers`} selected={{ row: at, col: d }} onSelect={(c) => (setD(c.col), change?.(c.row))} />
          <p className="gp-small">{rows === m.sizes[input] ? `The whole table: ${rows} rows.` : `${rows} of ${whole(m.sizes[input])} rows.`}</p>
        </div>
        <div>
          <p>
            <b>{name}</b> is row {at + 1} here.
          </p>
          <div className="tf-strips">
            {list.map((r) => (
              <Strip key={r} name={input === 2 ? m.genres[r] : 'The row'} data={table.slice(r * m.dim, (r + 1) * m.dim)} limit={limit} pick={d} onPick={setD} />
            ))}
            {input === 2 && <Strip name="= mean" data={g.vectors[2]} limit={limit} pick={d} onPick={setD} />}
            <Key />
          </div>
          <p className="tf-calc">
            {input === 2 ? (
              <>
                square {d + 1}: ({list.map((r, i) => (i ? plus(table[r * m.dim + d], 3) : num(table[r * m.dim + d], 3))).join(' ')}) ÷ {list.length} = <mark>{num(g.vectors[2][d], 3)}</mark>
              </>
            ) : (
              <>
                square {d + 1} = <mark>{num(table[at * m.dim + d], 3)}</mark>
              </>
            )}
          </p>
        </div>
      </div>
      <p className="nx-card-foot">
        {
          [
            'Nobody described these people. A row starts at random, and training moves it a little each time this person rates a film.',
            'The network does not see the title. A film is only a row number. What its 16 numbers say was learned from ratings.',
            'A film can have several genres. Their rows are averaged, so there is always one vector of 16 numbers.',
            'The year is also used as a kind: every ten years share a row.',
          ][input]
        }{' '}
        No single number has a name or a clear meaning.
      </p>
    </Card>
  );
}

export function NumbersCard({ model, g, onInput, onClose }: { model: Pack<Meta>; g: Guess; onInput: (i: number) => void; onClose: () => void }) {
  const m = model.meta;
  const [o, setO] = useState(() => g.low.indexOf(Math.max(...g.low)));
  const w = model.get('b1w').data;
  const b = model.get('b1b').data[o];
  const by = g.ready.map((v, i) => v * w[o * 5 + i]);
  return (
    <Card x={250} y={64} w={760} title="Five plain numbers go through a small network" onClose={onClose}>
      <Inputs m={m} input={4} onInput={onInput} />
      <table className="dr-table">
        <thead>
          <tr>
            <th scope="col">Number</th>
            <th scope="col">value</th>
            <th scope="col">− mean, ÷ spread</th>
            <th scope="col">× weight</th>
            <th scope="col">= part</th>
          </tr>
        </thead>
        <tbody>
          {m.dense.map((n, i) => (
            <tr key={n}>
              <th scope="row">
                {n}
                {n.includes('number of') && ' (log)'}
              </th>
              <td>{num(g.raw[i], i === 4 ? 0 : 2)}</td>
              <td>{num(g.ready[i], 3)}</td>
              <td>{num(w[o * 5 + i], 3)}</td>
              <td>{num(by[i], 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="tf-calc">
        neuron {o + 1}: all added {plus(b, 3)} = {num(g.low[o], 3)}, after ReLU <mark>{num(Math.max(0, g.low[o]), 3)}</mark>
      </p>
      <b>All {m.wide} neurons, and the 16 numbers they make</b>
      <Grid data={relu(g.low)} rows={1} cols={m.wide} label="32 neurons after ReLU" selected={{ row: 0, col: o }} onSelect={(c) => setO(c.col)} />
      <div style={{ width: '50%', marginTop: 6 }}>
        <Grid data={g.vectors[4]} rows={1} cols={m.dim} label="The vector of the numbers" />
      </div>
      <p className="nx-card-foot">
        Counts are taken as logarithms, because some films have hundreds of ratings and most only a few. A mean from few ratings is pulled towards the mean of all, as if there were {m.pull} more
        ratings. Only ratings from the training part count.
      </p>
    </Card>
  );
}

export function PairCard({ m, g, pair, onPair, onClose }: { m: Meta; g: Guess; pair: number; onPair: (i: number) => void; onClose: () => void }) {
  const [a, b] = m.pairs[pair];
  const [d, setD] = useState(0);
  const [x, y] = [g.vectors[a], g.vectors[b]];
  const by = x.map((v, i) => v * y[i]);
  const limit = Math.max(maxAbs(x), maxAbs(y));
  return (
    <Card x={60} y={64} w={620} title={`${m.inputs[a]} × ${m.inputs[b]}: one number for how well they fit`} onClose={onClose}>
      <div className="dr-chips" role="group" aria-label="Pair">
        {m.pairs.map(([i, j], k) => (
          <button key={k} type="button" aria-pressed={k === pair} onClick={() => onPair(k)}>
            {m.inputs[i]} × {m.inputs[j]}
          </button>
        ))}
      </div>
      <div className="tf-strips">
        <Strip name={m.inputs[a]} data={x} limit={limit} pick={d} onPick={setD} />
        <Strip name={`× ${m.inputs[b]}`} data={y} limit={limit} pick={d} onPick={setD} />
        <Strip name="= multiplied" data={by} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="tf-calc">
        square {d + 1}: {num(x[d], 3)} × {num(y[d], 3)} = {num(by[d], 4)}
        <br />
        all 16 added = <mark>{num(g.products[pair], 3)}</mark>
      </p>
      <p className="nx-card-foot">
        Where both numbers have the same sign, the product is positive. So the sum is large when two vectors point the same way. DLRM does this for every pair of its vectors, and passes on only
        the {m.pairs.length} sums.
      </p>
    </Card>
  );
}

export function NodeCard({ model, g, node, onNode, onClose }: { model: Pack<Meta>; g: Guess; node: Node; onNode: (n: Node) => void; onClose: () => void }) {
  const m = model.meta;
  const first = node.layer === 1;
  const x = first ? g.top : relu(g.h1);
  const w = model.get(first ? 't1w' : 't2w').data;
  const b = model.get(first ? 't1b' : 't2b').data[node.i];
  const out = (first ? g.h1 : g.h2)[node.i];
  const name = (i: number) => (first ? (i < m.dim ? `numbers’ vector, ${i + 1}` : `${m.inputs[m.pairs[i - m.dim][0]]} × ${m.inputs[m.pairs[i - m.dim][1]]}`) : `neuron ${i + 1} before`);
  const parts = Array.from(x, (v, i) => ({ i, v, w: w[node.i * x.length + i], by: v * w[node.i * x.length + i] })).sort((p, q) => Math.abs(q.by) - Math.abs(p.by));
  const SHOW = 7;
  const others = parts.slice(SHOW).reduce((a, p) => a + p.by, 0);
  return (
    <Card x={250} y={64} w={600} title={`Second network, layer ${node.layer}, neuron ${node.i + 1}`} onClose={onClose}>
      <Choice label="Layer" options={[{ value: 1, label: `1: ${m.wide} neurons` }, { value: 2, label: `2: ${m.mid} neurons` }]} value={node.layer} onChange={(l) => onNode({ layer: l as 1 | 2, i: (l === 1 ? g.h1 : g.h2).indexOf(Math.max(...(l === 1 ? g.h1 : g.h2))) })} />
      <table className="dr-table" style={{ marginTop: 8 }}>
        <thead>
          <tr>
            <th scope="col">Comes in</th>
            <th scope="col">value</th>
            <th scope="col">× weight</th>
            <th scope="col">= part</th>
          </tr>
        </thead>
        <tbody>
          {parts.slice(0, SHOW).map((p) => (
            <tr key={p.i}>
              <th scope="row">{name(p.i)}</th>
              <td>{num(p.v, 3)}</td>
              <td>{num(p.w, 3)}</td>
              <td>{num(p.by, 3)}</td>
            </tr>
          ))}
          <tr>
            <th scope="row">the other {parts.length - SHOW}</th>
            <td />
            <td />
            <td>{num(others, 3)}</td>
          </tr>
          <tr>
            <th scope="row">bias</th>
            <td />
            <td />
            <td>{num(b, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="tf-calc">
        all added = {num(out, 3)}, after ReLU <mark>{num(Math.max(0, out), 3)}</mark>
      </p>
      <p className="nx-card-foot">The largest parts come first. Press any other neuron on the board. Below 0 a neuron gives exactly 0, so an empty square takes no part in this guess.</p>
    </Card>
  );
}

export function AnswerCard({ model, g, onClose }: { model: Pack<Meta>; g: Guess; onClose: () => void }) {
  const h = relu(g.h2);
  const w = model.get('t3w').data;
  const b = model.get('t3b').data[0];
  return (
    <Card x={560} y={64} w={620} title="From 16 numbers to one chance" onClose={onClose}>
      <div className="tf-strips">
        <Strip name="Last layer" data={h} />
        <Strip name="× weights" data={w} scale="weight" />
        <Strip name="= multiplied" data={h.map((v, i) => v * w[i])} />
      </div>
      <p className="tf-calc">
        all added {plus(b, 3)} (bias) = score {num(g.score, 3)}
        <br />e to the power {num(-g.score, 3)} = {small(Math.exp(-g.score))}
        <br />1 ÷ (1 + {small(Math.exp(-g.score))}) = <mark>{pct(g.p)}</mark>
      </p>
      <p className="nx-card-foot">This last step is called sigmoid. It turns any score into a chance between 0 and 100%. A score of 0 means 50%.</p>
    </Card>
  );
}

export function ResultCard({ m, onClose }: { m: Meta; onClose: () => void }) {
  return (
    <Card x={250} y={80} w={760} title="How good is it, really?" onClose={onClose}>
      <table className="dr-table">
        <thead>
          <tr>
            <th scope="col">On {whole(m.counts[2])} ratings it never saw</th>
            <th scope="col">right order</th>
            <th scope="col">right side of 50%</th>
            <th scope="col">loss</th>
          </tr>
        </thead>
        <tbody>
          {m.results.map((r, i) => (
            <tr key={r.name} data-on={i === 0 || undefined}>
              <th scope="row">{r.name}</th>
              <td>{pct(r.auc)}</td>
              <td>{pct(r.right)}</td>
              <td>{num(r.loss, 3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p style={{ marginTop: 12 }}>
        “Right order” takes one film that was liked and one that was not, and asks how often the liked one gets the higher chance. Guessing gives 50%. A lower loss is better.
      </p>
      <p className="nx-card-foot">
        The kept-back ratings are the newest tenth of each person. “Only the two means” is a simple rule from the film’s mean and the person’s mean. DLRM beats it, but not by far: with only{' '}
        {whole(m.counts[0])} ratings to learn from, there is little to find beyond these means. Each network was trained once, so very small differences may be luck.
      </p>
    </Card>
  );
}

export function OffCard({ model, g, person, film, onClose }: { model: Pack<Meta>; g: Guess; person: number; film: number; onClose: () => void }) {
  const m = model.meta;
  const [at, setAt] = useState(4);
  const base = m.results[0].auc;
  const names = [...m.inputs, ...m.pairs.map(([a, b]) => `${m.inputs[a]} × ${m.inputs[b]}`)];
  const loss = m.off.map((r) => base - r.auc);
  const top = Math.max(...loss);
  const now = useMemo(() => guess(model, person, film, at), [model, person, film, at]);
  const line = (i: number) => (
    <button key={i} type="button" aria-pressed={i === at} onClick={() => setAt(i)}>
      {names[i]}
      <span>
        <i style={{ width: `${Math.max(0, loss[i] / top) * 100}%` }} />
      </span>
      <small>{num(loss[i] * 100, 1)}</small>
    </button>
  );
  return (
    <Card x={250} y={64} w={760} title="Switch off a part" onClose={onClose}>
      <p className="gp-small">Points of “right order” lost on the kept-back ratings, out of {num(base * 100, 1)}</p>
      <div className="dr-bars">
        <div>
          <b>A whole vector</b>
          {[0, 1, 2, 3, 4].map(line)}
        </div>
        <div>
          <b>One product</b>
          {m.pairs.map((_, i) => line(i + 5))}
        </div>
      </div>
      <p className="tf-calc">
        {names[at]} off: right order {pct(base)} → {pct(m.off[at].auc)}
        <br />
        this guess: {pct(g.p)} → <mark>{pct(now.p)}</mark>
      </p>
      <p className="nx-card-foot">
        PyTorch ran all kept-back ratings again for each part, with its numbers set to 0. The plain numbers matter most by far. Next comes the person’s own vector, mostly through its product with
        the numbers. The film’s own vector adds almost nothing here: most films have too few ratings to learn a good one.
      </p>
    </Card>
  );
}

export function BestCard({ model, person, film, onFilm, onClose }: { model: Pack<Meta>; person: number; film: number; onFilm: (i: number) => void; onClose: () => void }) {
  const m = model.meta;
  const n = m.films.length;
  const list = useMemo(() => m.films.map((_, i) => ({ i, p: guess(model, person, i).p })).sort((a, b) => b.p - a.p), [model, person, m]);
  const [end, setEnd] = useState<'best' | 'worst'>('best');
  const given = model.get('given').data;
  const kept = model.get('kept').data;
  const rows = end === 'best' ? list.slice(0, 8) : list.slice(-8).reverse();
  return (
    <Card x={250} y={64} w={680} title={`What would Person ${person + 1} like?`} onClose={onClose}>
      <Choice label="Show" options={[{ value: 'best', label: 'Best 8' }, { value: 'worst', label: 'Worst 8' }]} value={end} onChange={setEnd} />
      <table className="dr-table" style={{ marginTop: 8 }}>
        <thead>
          <tr>
            <th scope="col">Film</th>
            <th scope="col">chance</th>
            <th scope="col">really gave</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ i, p }) => {
            const v = given[person * n + i];
            return (
              <tr key={i} data-on={i === film || undefined}>
                <th scope="row">
                  <button type="button" onClick={() => onFilm(i)}>
                    {title(m.films[i].title)}
                  </button>
                </th>
                <td>{pct(p)}</td>
                <td>{v ? `${stars(v)}${kept[person * n + i] === 2 ? ', kept back' : ''}` : 'not rated'}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="nx-card-foot">
        A recommender does just this: it works out a chance for many films and shows the highest ones. Here it is only the {n} films with the most ratings. Your browser just ran the network {n}{' '}
        times. The lists of different people look much alike, because the film’s mean counts so much.
      </p>
    </Card>
  );
}
