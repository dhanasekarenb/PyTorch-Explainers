import { useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Choice, Key, Grid, maxAbs, num, pct } from '../../ui';
import { Strip, TokenPick, plus, small } from '../gpt2/Cards';
import { tone } from './Net';
import { letter, type Meta, type Route, type Run } from './run';

const whole = (n: number) => n.toLocaleString('en');
const Tag = ({ e }: { e: number }) => (
  <span className="me-tag" style={{ background: tone(e) }}>
    Expert {e + 1}
  </span>
);

export function RouterCard({ model, p, block, at, letters, r, onAt, onClose }: { model: Pack<Meta>; p: Pack<Run>; block: number; at: number; letters: string[]; r: Route; onAt: (i: number) => void; onClose: () => void }) {
  const { width: D, experts: E, slots } = model.meta;
  const [e, setE] = useState(r.who[0]);
  const o = (block * slots + at) * D;
  const x = p.get('x').data.slice(o, o + D);
  const w = model.get('router').data.slice((block * E + e) * D, (block * E + e + 1) * D);
  const by = x.map((v, i) => v * w[i]);
  const best = r.score[r.who[0]];
  const total = r.who.reduce((s, i) => s + Math.exp(r.score[i] - best), 0);
  return (
    <Card x={210} y={96} w={700} title={`Router, block ${block + 1}: who gets this letter?`} onClose={onClose}>
      <TokenPick label="Letter" names={letters.map(letter)} token={at} onToken={onAt} />
      <div style={{ marginTop: 10 }}>
        <Choice label="Expert" options={Array.from({ length: E }, (_, i) => ({ value: i, label: String(i + 1) }))} value={e} onChange={setE} />
      </div>
      <div className="tf-strips">
        <Strip name={`Row of “${letter(letters[at])}”`} data={x} cols={64} limit={maxAbs(x)} />
        <Strip name={`× list of expert ${e + 1}`} data={w} cols={64} scale="weight" limit={maxAbs(w)} />
        <Strip name="= multiplied" data={by} cols={64} limit={maxAbs(by)} />
      </div>
      <p className="tf-calc">
        all {D} added = score of expert {e + 1} = <mark>{num(r.score[e])}</mark>
      </p>
      <table className="gp-rows me-table">
        <thead>
          <tr>
            <th />
            <th>score</th>
            <th>minus the best</th>
            <th>e to that power</th>
            <th>÷ {total.toFixed(3)} = weight</th>
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: E }, (_, i) => {
            const j = r.who.indexOf(i);
            return (
              <tr key={i}>
                <th>
                  <Tag e={i} />
                </th>
                <td>{num(r.score[i])}</td>
                {j < 0 ? (
                  <td colSpan={3}>not among the best two: does no work</td>
                ) : (
                  <>
                    <td>{num(r.score[i] - best)}</td>
                    <td>{small(Math.exp(r.score[i] - best))}</td>
                    <td>
                      <b>{pct(r.weight[j])}</b>
                    </td>
                  </>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="nx-card-foot">
        The router is tiny: one learned list of {D} numbers for each expert. Softmax runs over the chosen two only, so their weights add up to 100%.
      </p>
    </Card>
  );
}

export function MixCard({ model, p, block, at, letters, r, onAt, onClose }: { model: Pack<Meta>; p: Pack<Run>; block: number; at: number; letters: string[]; r: Route; onAt: (i: number) => void; onClose: () => void }) {
  const { slots, wide, width } = model.meta;
  const [d, setD] = useState(0);
  const o = block * slots + at;
  const cut = (n: string) => p.get(n).data.slice(o * 16, o * 16 + 16);
  const each = r.who.map((_, j) => p.get('each').data.slice((o * 2 + j) * 16, (o * 2 + j + 1) * 16));
  const [pre, att, mlp] = [cut('pre'), cut('att'), cut('mlp')];
  const out = pre.map((v, i) => v + att[i] + mlp[i]);
  const inner = Math.max(...each.map(maxAbs), maxAbs(mlp));
  const limit = Math.max(...[pre, att, mlp, out].map(maxAbs));
  return (
    <Card x={230} y={96} w={660} title={`Block ${block + 1}: two experts, one answer`} onClose={onClose}>
      <TokenPick label="Letter" names={letters.map(letter)} token={at} onToken={onAt} />
      <p style={{ margin: '10px 0' }}>
        “{letter(letters[at])}” goes to <Tag e={r.who[0]} /> with weight {pct(r.weight[0])} and <Tag e={r.who[1]} /> with {pct(r.weight[1])}.
      </p>
      <div className="tf-strips">
        {each.map((a, j) => (
          <Strip key={j} name={`Expert ${r.who[j] + 1} gives`} data={a} limit={inner} pick={d} onPick={setD} />
        ))}
        <Strip name="= mixed" data={mlp} limit={inner} pick={d} onPick={setD} />
      </div>
      <p className="tf-calc">
        square {d + 1}: {num(r.weight[0], 3)} × {num(each[0][d], 3)} + {num(r.weight[1], 3)} × {num(each[1][d], 3)} = <mark>{num(mlp[d], 3)}</mark>
      </p>
      <div className="tf-strips">
        <Strip name="Comes in" data={pre} limit={limit} pick={d} onPick={setD} />
        <Strip name="+ attention" data={att} limit={limit} pick={d} onPick={setD} />
        <Strip name="+ mixed" data={mlp} limit={limit} pick={d} onPick={setD} />
        <Strip name="= goes out" data={out} limit={limit} pick={d} onPick={setD} />
        <Key />
      </div>
      <p className="tf-calc">
        {num(pre[d], 3)} {plus(att[d], 3)} {plus(mlp[d], 3)} = <mark>{num(out[d], 3)}</mark>
      </p>
      <p className="nx-card-foot">
        Shown are 16 of the {width} numbers. Each expert is a small MLP: {width} numbers widened to {wide}, GELU, and back to {width}. The four have the same shape but learned different weights.
      </p>
    </Card>
  );
}

export function WhoCard({ model, block, onBlock, onClose }: { model: Pack<Meta>; block: number; onBlock: (b: number) => void; onClose: () => void }) {
  const { chars, experts: E, layers, heldLetters } = model.meta;
  const first = model.get('first').data;
  const row = (c: number) => Array.from(first.subarray((block * chars.length + c) * E, (block * chars.length + c + 1) * E));
  const [pick, setPick] = useState(chars.indexOf('e'));
  const counts = row(pick);
  const total = counts.reduce((a, b) => a + b, 0);
  return (
    <Card x={200} y={96} w={800} title="Who gets which letter?" onClose={onClose}>
      <Choice label="Block" options={Array.from({ length: layers }, (_, b) => ({ value: b, label: String(b + 1) }))} value={block} onChange={onBlock} />
      <div className="me-abc" role="group" aria-label="Letters">
        {chars.map((c, i) => {
          const n = row(i);
          const sum = n.reduce((a, b) => a + b, 0);
          return (
            <button key={i} type="button" aria-pressed={i === pick} disabled={!sum} aria-label={c === '\n' ? 'new line' : c === ' ' ? 'space' : c} onClick={() => setPick(i)}>
              <b>{letter(c)}</b>
              <span>{sum > 0 && n.map((v, e) => <i key={e} style={{ flexGrow: v, background: tone(e) }} />)}</span>
            </button>
          );
        })}
      </div>
      <p className="me-line">
        “{letter(chars[pick])}” stands there {whole(total)} times. First choice:
        {counts.map((v, e) => (
          <span key={e}>
            <Tag e={e} /> {pct(v / total)}
          </span>
        ))}
      </p>
      <p className="nx-card-foot">
        Counted on {whole(heldLetters)} letters of text it never trained on. A bar shows how often each expert was the first choice for that letter. Nobody told the experts what to do: the split came out of the training. It is not a clean one, because the router looks at the whole row and not only at the letter.
      </p>
    </Card>
  );
}

function Loads({ load }: { load: number[] }) {
  return (
    <span className="me-stack">
      {load.map((v, e) => (
        <i key={e} style={{ flexGrow: v, background: tone(e) }} title={`Expert ${e + 1}: ${pct(v)}`}>
          {v > 0.09 ? Math.round(v * 100) : ''}
        </i>
      ))}
    </span>
  );
}
export function BalanceCard({ m, onClose }: { m: Meta; onClose: () => void }) {
  const { balanced, free, plain } = m.result;
  const [b, setB] = useState(0);
  const [which, setWhich] = useState<'balanced' | 'free'>('balanced');
  const r = m.result[which];
  const [load, chance] = [r.load![b], r.chance![b]];
  return (
    <Card x={200} y={84} w={860} title="Sharing out the work" onClose={onClose}>
      <div className="me-two">
        {([['balanced', balanced, 'With the balance loss'], ['free', free, 'Without it']] as const).map(([key, x, name]) => (
          <section key={key}>
            <h3>{name}</h3>
            {x.load!.map((l, i) => (
              <p key={i}>
                <small>block {i + 1}</small>
                <Loads load={l} />
                <small>{x.balance![i].toFixed(2)}</small>
              </p>
            ))}
          </section>
        ))}
      </div>
      <p className="gp-small">Numbers in the bars are percent of all places. At the end of each line: the balance number. Even sharing gives 1.00.</p>
      <div className="me-pick">
        <Choice label="Network" options={[{ value: 'balanced', label: 'With' }, { value: 'free', label: 'Without' }]} value={which} onChange={setWhich} />
        <Choice label="Block" options={load.map((_, i) => ({ value: i, label: String(i + 1) }))} value={b} onChange={setB} />
      </div>
      <p className="tf-calc">
        {m.experts} × ({load.map((l, e) => `${l.toFixed(3)} × ${chance[e].toFixed(3)}`).join(' + ')})
        <br />= <mark>{r.balance![b].toFixed(2)}</mark> (share of the places × mean chance, for each expert)
      </p>
      <table className="gp-rows me-table">
        <thead>
          <tr>
            <th>trained the same way</th>
            <th>loss on new text</th>
            <th>learned numbers</th>
            <th>time</th>
          </tr>
        </thead>
        <tbody>
          {([['experts, with balance', balanced], ['experts, without balance', free], ['one plain MLP instead', plain]] as const).map(([name, x]) => (
            <tr key={name}>
              <th>{name}</th>
              <td>{x.loss.toFixed(3)}</td>
              <td>{whole(x.params)}</td>
              <td>
                {Math.floor(x.seconds / 60)} min {x.seconds % 60} s
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        In training, {m.balance} × the balance number of each block was added to the loss. Lower loss is better. Each network was trained once with one random start, so small differences may be luck.
      </p>
    </Card>
  );
}

export function ClosedCard({ model, onClose }: { model: Pack<Meta>; onClose: () => void }) {
  const m = model.meta;
  const base = m.result.balanced.loss;
  const change = model.get('closed').data.map((v) => v - base);
  const [at, setAt] = useState(() => {
    const i = change.indexOf(Math.max(...change));
    return { row: Math.floor(i / m.experts), col: i % m.experts };
  });
  const v = change[at.row * m.experts + at.col];
  return (
    <Card x={300} y={110} w={640} title="Close one expert" onClose={onClose}>
      <div className="gp-split" style={{ gridTemplateColumns: '250px 1fr' }}>
        <div className="me-closed">
          <span />
          <div>
            {Array.from({ length: m.experts }, (_, e) => (
              <b key={e} style={{ color: tone(e) }}>
                {e + 1}
              </b>
            ))}
          </div>
          <div className="gp-off-side">
            {Array.from({ length: m.layers }, (_, b) => (
              <span key={b}>block {b + 1}</span>
            ))}
          </div>
          <Grid data={change} rows={m.layers} cols={m.experts} limit={maxAbs(change)} label="Change of the loss with one expert closed" selected={at} onSelect={setAt} />
        </div>
        <div>
          <p>
            <b>Block {at.row + 1},</b> <Tag e={at.col} /> <b>closed</b>
          </p>
          <p className="tf-calc">
            loss with all: {base.toFixed(3)}
            <br />
            loss now: {(base + v).toFixed(3)}
            <br />
            change: <mark>{plus(v, 3)}</mark>
          </p>
          <p className="gp-small">It did {pct(m.result.balanced.load![at.row][at.col])} of the work in this block.</p>
        </div>
      </div>
      <Key low="better" high="worse" />
      <p className="nx-card-foot">
        PyTorch read all {whole(m.heldLetters)} held-out letters again, {m.layers * m.experts} times, each time with one expert closed. Its letters went to the next best one. A higher loss means worse guesses.
      </p>
    </Card>
  );
}
