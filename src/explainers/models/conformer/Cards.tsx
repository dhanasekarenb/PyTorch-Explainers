import type { Pack } from '../../engine/pack';
import { Card, Pixels, useSweep } from '../../net';
import { Grid, num, pct } from '../../ui';
import { Pager, Terms } from '../wav2vec2/kit';
import type { WayInfo } from '../deepspeech/Cards';
import { clock } from '../deepspeech/Cards';
import { ROWS, blockSum, keySize, row, silu, windowSum, type Meta, type attention } from './data';

type Base = { x: number; y: number; m: Meta; clip: Pack<unknown>; block: number; t: number; onClose: () => void };

/** What a whole block adds to one number. */
export function BlockCard({ x, y, m, model, clip, block, t, r, onRow, onClose }: Base & { model: Pack<Meta>; r: number; onRow: (r: number) => void }) {
  const s = blockSum(model, clip, block, r, t);
  return (
    <Card x={x} y={y} w={540} title={`Block ${block + 1}: four parts, all added`} onClose={onClose} foot="Each part only adds a change, so nothing before it is lost. The two MLPs count half. This order, MLP, attention, convolution, MLP, is what makes a Conformer.">
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${m.dims[r]} of ${m.hidden}, at ${clock(t)}`} value={r} count={ROWS} onChange={onRow} />
      </p>
      <Terms
        label="The sum of the block"
        terms={[
          { name: 'Comes in', value: s.before },
          { name: '+ ½ MLP', how: 'this step alone', value: s.ff1 },
          { name: '+ attention', how: 'far: all steps', value: s.att },
          { name: '+ convolution', how: 'near: 15 steps', value: s.conv },
          { name: '+ ½ MLP', how: 'this step alone', value: s.ff2 },
          { name: '= sum', value: s.sum, strong: true },
          { name: 'Goes on', how: 'layer norm', value: s.out, strong: true },
        ]}
      />
    </Card>
  );
}

/** Far: one step looks at all steps. */
export function FarCard({ x, y, m, clip, block, t, head, col, map, onHead, onT, onCol, onClose }: Base & { head: number; col: number; map: ReturnType<typeof attention>; onHead: (h: number) => void; onT: (t: number) => void; onCol: (c: number) => void }) {
  const T = clip.get('q').shape[1];
  const d = keySize(m);
  const s = map.scores[t * T + col];
  return (
    <Card x={x} y={y} w={560} title={`Far: attention in block ${block + 1}`} onClose={onClose} foot={`Every step may look at the whole recording. The shares of a row add up to 100%. This is one of ${m.heads} heads. This model gets no signal for the place of a step, so only the convolutions tell it about order.`}>
      <p className="w2-pick">
        <Pager plain name="Head" value={head} count={m.heads} onChange={onHead} />
        <Pager plain name="Listens" text={`${clock(t)} listens`} value={t} count={T} onChange={onT} />
        <Pager plain name="Heard" text={`to ${clock(col)}`} value={col} count={T} onChange={onCol} />
      </p>
      <div className="w2-two">
        <div>
          <h3>The query of {clock(t)}</h3>
          <Grid data={map.query(t)} rows={2} cols={d / 2} label="Query" />
        </div>
        <div>
          <h3>The key of {clock(col)}</h3>
          <Grid data={map.key(col)} rows={2} cols={d / 2} label="Key" />
        </div>
      </div>
      <p className="w2-calc">
        multiply and add = {num(s * Math.sqrt(d))}, ÷ √{d} = {num(s)}
        <br />
        softmax over {T} steps = <mark>{pct(map.shares[t * T + col])}</mark>
      </p>
      <p className="w2-cap" style={{ marginTop: 8 }}>
        The shares of {clock(t)} over the whole recording
      </p>
      <div style={{ position: 'relative', height: 22 }} role="img" aria-label="Shares over the whole recording">
        <Pixels data={map.shares.subarray(t * T, (t + 1) * T)} rows={1} cols={T} scale="share" limit={Math.max(...map.shares.subarray(t * T, (t + 1) * T))} />
        <i className="cf-here" style={{ left: `${(col / T) * 100}%`, width: `${100 / T}%` }} />
      </div>
    </Card>
  );
}

/** Near: a window over 15 steps, one channel on its own. */
export function NearCard({ x, y, m, model, clip, block, t, r, onRow, onClose }: Base & { model: Pack<Meta>; r: number; onRow: (r: number) => void }) {
  const T = clip.get('q').shape[1];
  const home = Math.max(0, Math.min(T - 24, t - 6));
  const sweep = useSweep(24, 520, `${block}-${home}`);
  const now = home + sweep.at;
  const s = windowSum(m, model, clip, block, r, now);
  const out = row(clip, 'even', block, r).slice(home, home + 24).map(silu);
  return (
    <Card x={x} y={y} w={560} title={`Near: convolution in block ${block + 1}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`A window over ${m.kernel} steps, ${num((m.kernel * m.hop) / m.rate, 1)} seconds. Each channel has its own small window and does not look at the others (a depthwise convolution). Plain layers before and after it mix the channels.`}>
      <p className="w2-pick">
        <Pager plain name="Channel" text={`Channel ${m.chans[block][r]} of ${m.hidden}, at ${clock(now)}`} value={r} count={ROWS} onChange={onRow} />
      </p>
      <p className="w2-calc" style={{ marginTop: 0 }}>
        a gate lets a part through: {num(s.value)} × {num(s.gate)} = {num(s.inputs[s.half])}
      </p>
      <p className="w2-cap" style={{ marginTop: 6 }}>
        After the gate, {s.half} steps before and {s.half} after
      </p>
      <Grid data={s.inputs} rows={1} cols={m.kernel} label="The values in the window" />
      <p className="w2-cap" style={{ marginTop: 6 }}>
        × the {m.kernel} weights
      </p>
      <Grid data={s.weights} rows={1} cols={m.kernel} scale="weight" label="The weights of the window" />
      <p className="w2-cap" style={{ marginTop: 6 }}>
        = {m.kernel} products
      </p>
      <Grid data={s.products} rows={1} cols={m.kernel} label="The products" />
      <p className="w2-calc">
        products added {num(s.deep - s.bias)}, bias {num(s.bias)}, together {num(s.deep)}
        <br />
        evened out (batch norm) = {num(s.even)}, then SiLU = <mark>{num(s.out)}</mark>
      </p>
      <p className="w2-cap" style={{ marginTop: 8 }}>
        The new row, one value for every stop of the window
      </p>
      <Grid data={out} rows={1} cols={24} label="Twenty-four values of this channel" selected={{ row: 0, col: sweep.at }} onSelect={(c) => sweep.set(c.col)} />
    </Card>
  );
}

export const WAYS: WayInfo[] = [
  { id: 'all', name: 'All parts', why: 'The normal model, with attention for far and convolution for near.' },
  { id: 'noatt', name: 'No attention', why: 'Attention adds nothing in all four blocks. The ten digit names are short, so the windows alone are enough here. Whole sentences need more clues from far away.' },
  { id: 'near', name: 'Attention only near', why: 'Attention still works, but only looks at the 15 steps that the convolution sees too.' },
  { id: 'noconv', name: 'No convolution', why: 'The convolutions add nothing in all four blocks. Only they tell this model which step comes first, so it cannot read any word without them.' },
  { id: 'nomlp', name: 'No MLPs', why: 'Both MLPs add nothing in all four blocks.' },
];
