import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { topK } from '../../engine/math';
import { Card, Pixels } from '../../net';
import { Grid, num, pct } from '../../ui';
import { Pager, Terms } from '../wav2vec2/kit';
import { Reading } from '../wav2vec2/Cards';
import { KEY, ROWS, layerSum, sameWords, view, windowSize, windowSum, type ClipMeta, type Meta } from './data';
import './em.css';

export const clock = (t: number) => `${(t * 0.04).toFixed(2)} s`;
export const wayName = (w: string) => (w === 'late' ? 'Nothing ahead' : w === 'all' ? 'All at once' : `${(Number(w) * 0.04).toFixed(2)} s of past`);

/** One head, one step: 35 places it may look at. */
export function LookCard({ x, y, m, clip, head, t, onHead, onT, onClose }: { x: number; y: number; m: Meta; clip: Pack<unknown>; head: number; t: number; onHead: (h: number) => void; onT: (t: number) => void; onClose: () => void }) {
  const s = useMemo(() => windowSum(m, clip, head, t), [m, clip, head, t]);
  const v = view(m, t);
  const n = windowSize(m);
  const best = topK(s.shares, 1)[0].index;
  const [chosen, setChosen] = useState<{ t: number; i: number } | null>(null);
  const at = chosen?.t === t && s.shares[chosen.i] > 0 ? chosen.i : best;
  const zone = (i: number) => (i < m.left ? 'past' : i < m.left + m.segment ? 'own' : 'ahead');
  const part = (z: string) => s.shares.reduce((a, p, i) => a + (zone(i) === z ? p : 0), 0);
  const top = Math.max(...s.shares);
  const name = (i: number) => clock(v.own - m.left + i);
  return (
    <Card x={x} y={y} w={576} title={`What ${clock(t)} can hear, layer ${m.open + 1}, head ${head + 1}`} onClose={onClose} foot="These are all the places this step may use. The keys and values of the past are stored, so nothing old is worked out again. Shares add up to 100%.">
      <p className="w2-pick">
        <Pager plain name="Head" value={head} count={m.heads} onChange={onHead} />
        <Pager plain name="Step" text={`Step at ${clock(t)}`} value={t} count={clip.get('q').shape[0]} onChange={onT} />
      </p>
      <div className="em-bars" role="group" aria-label="Share for every place in the window">
        {s.shares.map((p, i) => (
          <button key={i} type="button" data-zone={zone(i)} disabled={!Number.isFinite(s.scores[i])} aria-pressed={i === at} aria-label={`${name(i)}: ${pct(p)}`} onClick={() => setChosen({ t, i })}>
            <i style={{ height: `${(p / top) * 100}%` }} />
          </button>
        ))}
      </div>
      <p className="w2-cap" style={{ marginTop: 6 }}>
        Stored past <b>{pct(part('past'))}</b>, its own piece (yellow) <b>{pct(part('own'))}</b>, one step ahead (dashed) <b>{pct(part('ahead'))}</b>
      </p>
      <div className="w2-two" style={{ marginTop: 6 }}>
        <div>
          <h3>The query of {clock(t)}</h3>
          <Grid data={s.q} rows={4} cols={16} label="Query" />
        </div>
        <div>
          <h3>The key of {name(at)}{at === n - 1 && ', ahead'}</h3>
          <Grid data={s.key(at)} rows={4} cols={16} label="Key" />
        </div>
      </div>
      <p className="w2-calc">
        multiply and add = {num(s.scores[at] * Math.sqrt(KEY))}, ÷ √64 = {num(s.scores[at])}, softmax = <mark>{pct(s.shares[at])}</mark>
      </p>
    </Card>
  );
}

/** One number on its way through one layer. */
export function LayerCard({ x, y, m, model, clip, layer, row, t, onRow, onClose }: { x: number; y: number; m: Meta; model: Pack<Meta>; clip: Pack<unknown>; layer: number; row: number; t: number; onRow: (r: number) => void; onClose: () => void }) {
  const s = layerSum(model, clip, layer, row, t);
  return (
    <Card x={x} y={y} w={520} title={`Layer ${layer + 1}: two changes added`} onClose={onClose} foot="Attention brings in news from the window. The MLP then works on this step alone. All 20 layers are built like this.">
      <p className="w2-pick">
        <Pager plain name="Number" text={`Number ${m.dims[row]} of 512, at ${clock(t)}`} value={row} count={ROWS} onChange={onRow} />
      </p>
      <Terms
        label="Both sums of the layer"
        terms={[
          { name: 'Comes in', value: s.before },
          { name: '+ attention', how: 'news from the window', value: s.att },
          { name: '= sum', value: s.y, strong: true },
          { name: '+ MLP', how: 'this step alone', value: s.ff },
          { name: '= sum', value: s.z, strong: true },
          { name: 'Goes on', how: 'layer norm', value: s.out },
        ]}
      />
    </Card>
  );
}

/** The experiment: a shorter or longer past, nothing ahead, or everything at once. */
export function WayCard({ x, y, m, k, clip, way, onWay, onClose }: { x: number; y: number; m: Meta; k: ClipMeta; clip: Pack<unknown>; way: string; onWay: (w: string) => void; onClose: () => void }) {
  const names = [...m.back.map(String), 'late', 'all'];
  const at = names.indexOf(way);
  const T = k.steps;
  // Which steps may be used by which, for this way of hearing.
  const mask = useMemo(() => {
    const out = new Float32Array(T * T);
    for (let t = 0; t < T; t++) {
      const v = view(m, t);
      const from = way === 'all' ? 0 : v.own - (way === 'late' ? m.left : Number(way));
      const to = way === 'all' ? T : v.ahead + (way === 'late' ? 0 : m.ahead);
      for (let j = Math.max(0, from); j < Math.min(T, to); j++) out[t * T + j] = 1;
    }
    return out;
  }, [m, T, way]);
  const text = k.ways[way];
  const why =
    way === 'all'
      ? 'More sound does not help here. The model never learned to deal with such a wide view, and it breaks.'
      : way === 'late'
        ? 'For this recording the short look ahead makes no difference to the text.'
        : text === ''
          ? 'With only its own 160 ms and one step ahead, it writes nothing at all.'
          : Number(way) === m.left
            ? 'This is the normal setting, the one it was trained with.'
            : text === k.text
              ? 'The same text as normal.'
              : 'Words that differ from the normal text are red.';
  return (
    <Card x={x} y={y} w={572} title="Change how much it can hear" onClose={onClose} foot="We changed which steps attention may use in all 20 layers and ran the whole model again. The model was only trained with 1.2 seconds of past and one step ahead.">
      <p className="w2-pick">
        <Pager plain name="Way of hearing" text={wayName(way)} value={at} count={names.length} onChange={(i) => onWay(names[i])} />
      </p>
      <div style={{ display: 'grid', gridTemplateColumns: '150px 1fr', gap: 16 }}>
        <div>
          <div style={{ position: 'relative', width: 150, height: 150 }} role="img" aria-label="Which steps each step may use">
            <Pixels data={mask} rows={T} cols={T} scale="share" limit={1.6} />
          </div>
          <p className="w2-cap" style={{ marginTop: 4 }}>
            Rows listen, purple is allowed
          </p>
        </div>
        <div>
          <p className="w2-cap">The model now writes</p>
          <p className="w2-written" role="status" style={{ marginTop: 0, fontSize: 15, whiteSpace: 'normal' }}>
            <span className="w2-text" style={{ fontSize: 15, whiteSpace: 'normal' }}>
              {text ? <Reading text={text} normal={k.text} /> : <span style={{ opacity: 0.6 }}>nothing</span>}
            </span>
          </p>
          <p style={{ marginTop: 8 }}>{why}</p>
          <p className="w2-cap" style={{ marginTop: 6 }}>
            {sameWords(text, k.text)} of {k.text.split(' ').length} words as normal
          </p>
        </div>
      </div>
      {way === 'all' && (
        <div style={{ display: 'grid', gridTemplateColumns: '150px 1fr', gap: 16, marginTop: 8 }}>
          <div style={{ position: 'relative', width: 150, height: 150 }} role="img" aria-label={`Shares in layer ${m.open + 1} when everything is heard at once`}>
            <Pixels data={clip.get('all').data} rows={T} cols={T} scale="share" limit={0.1} />
          </div>
          <p className="w2-cap">The shares in layer {m.open + 1} now, average of its 8 heads. A part of the attention now goes to places all over the recording.</p>
        </div>
      )}
    </Card>
  );
}

/** Why hearing it live costs nothing. */
export function LiveCard({ x, y, m, k, onClose }: { x: number; y: number; m: Meta; k: ClipMeta; onClose: () => void }) {
  return (
    <Card x={x} y={y} w={540} title="Live or at once: the same numbers" onClose={onClose} foot={`Live, the model gets ${m.segment * 4 + 4} frames at a time: 160 ms of new sound and 40 ms of the future. It keeps the keys and values of the last ${m.left} steps in every layer.`}>
      <p className="w2-cap">The whole recording in one run, with the staircase window</p>
      <p className="w2-written" style={{ marginTop: 0, fontSize: 15, whiteSpace: 'normal' }}>
        {k.text}
      </p>
      <p className="w2-cap" style={{ marginTop: 8 }}>
        Live, {k.steps / m.segment} pieces one after the other
      </p>
      <p className="w2-written" style={{ marginTop: 0, fontSize: 15, whiteSpace: 'normal' }}>
        {k.ways.live}
      </p>
      <p className="w2-calc">
        largest difference in {(k.steps * 1024).toLocaleString('en')} numbers = <mark>{k.off.toFixed(6)}</mark>
      </p>
      <p style={{ marginTop: 6 }}>So it can be trained on whole recordings and then used while someone speaks. A word can appear about 200 ms after its sound, plus the time to compute.</p>
    </Card>
  );
}
