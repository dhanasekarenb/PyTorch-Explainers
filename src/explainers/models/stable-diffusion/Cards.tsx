import { useMemo, useState, type ReactNode } from 'react';
import { Card } from '../../net';
import { num } from '../../ui';
import { whole } from '../unet/parts';
import { groups, nameOf, plan, sumOf, times, type Meta, type PartInfo, type Prompt, type Tile } from './model';

interface Base {
  x: number;
  y: number;
  m: Meta;
  onClose: () => void;
}
const NOT_RUN = 'Only shapes and counts: this model was not run here.';

function Layers({ parts, total, mark }: { parts: PartInfo[]; total: ReactNode; mark?: (p: PartInfo) => boolean }) {
  return (
    <table className="un-table st-table">
      <thead>
        <tr>
          <th scope="col">Layer</th>
          <th scope="col">Weights</th>
          <th scope="col">Learned numbers</th>
          <th scope="col">Shape after it</th>
        </tr>
      </thead>
      <tbody>
        {parts.map((p) => (
          <tr key={p.name} data-text={mark?.(p) || undefined}>
            <td>{nameOf(p.name)}</td>
            <td>
              {times(p.weight)}
              {p.bias && ` + ${whole(p.weight[0])}`}
            </td>
            <td>{whole(p.count)}</td>
            <td>{p.out ? times(p.out) : ''}</td>
          </tr>
        ))}
        <tr data-sum="">
          <td>Together</td>
          <td />
          <td>{total}</td>
          <td />
        </tr>
      </tbody>
    </table>
  );
}
function Box({ w, h, name, shape, share }: { w: number; h: number; name: string; shape: string; share?: boolean }) {
  return (
    <div>
      <i data-share={share || undefined} style={{ width: w, height: h }} />
      <b>{name}</b>
      <small>{shape}</small>
    </div>
  );
}

/** Filters, with the step number added in the middle. */
export function ResCard({ x, y, m, t, from, onClose }: Base & { t: Tile; from?: string }) {
  const [c, h, w] = t.out;
  const short = t.parts.some((p) => p.name === 'conv_shortcut');
  return (
    <Card x={x} y={y} w={640} title="Residual block: look at the neighbours" onClose={onClose} foot={NOT_RUN}>
      <p>
        Two filter layers look at small areas of 3 × 3. Between them comes the step number: {whole(m.unet.time.parts.at(-1)!.weight[0])} numbers become {whole(c)}, one for each map, and
        are added at every place. So the block knows how much noise to expect.
      </p>
      {t.skipShape && (
        <p className="un-eq">
          from below {times([t.in[0] - t.skipShape[0], h, w])}, over the bridge {times(t.skipShape)}
          <br />
          side by side: {whole(t.in[0] - t.skipShape[0])} + {whole(t.skipShape[0])} = <b>{whole(t.in[0])} maps</b>
        </p>
      )}
      <Layers parts={t.parts} total={whole(t.count)} />
      <p className="un-eq">
        output = {short ? 'shortcut(input)' : 'input'} + filters(input, step)
      </p>
      <p className="st-gap">
        {short ? 'The number of maps changes, so the shortcut needs its own 1 × 1 filters.' : 'The input goes around the filters and is added at the end.'}
        {from && (
          <>
            {' '}
            The bridge comes from this part: {from}. More about bridges: <a href="/unet/">U-Net</a>.
          </>
        )}
      </p>
    </Card>
  );
}

/** Places ask, words answer. */
export function AttentionCard({ x, y, m, t, onClose }: Base & { t: Tile }) {
  const [c, h, w] = t.out;
  const places = h * w;
  const d = c / m.unet.heads;
  const [view, setView] = useState<'cross' | 'all'>('cross');
  const tall = Math.max(26, Math.sqrt(places) * 1.45);
  return (
    <Card x={x} y={y} w={680} title="Attention: every place reads the text" onClose={onClose} foot={NOT_RUN}>
      <p>
        First all {whole(places)} places look at each other. Then each place asks the {whole(77)} pieces of the text. Here the words decide what appears where.
      </p>
      {view === 'cross' ? (
        <>
          <div className="st-shapes">
            <Box w={34} h={tall} name="question" shape={`${whole(places)} × ${d}`} />
            <span>×</span>
            <Box w={62} h={34} name="key, turned" shape={`${d} × 77`} />
            <span>→</span>
            <Box w={62} h={tall} name="shares" shape={`${whole(places)} × 77`} share />
            <span>×</span>
            <Box w={34} h={62} name="value" shape={`77 × ${d}`} />
            <span>=</span>
            <Box w={34} h={tall} name="answer" shape={`${whole(places)} × ${d}`} />
          </div>
          <p className="un-eq">
            shares = softmax(question × key ÷ √{d}), each row adds up to 1
            <br />
            {m.unet.heads} heads × {whole(places)} places × 77 pieces = <b>{whole(m.unet.heads * places * 77)} shares</b>
          </p>
          <p className="st-gap">
            The questions come from the picture, {whole(c)} numbers per place. The keys and values come from the text, 768 numbers per piece. This is called cross attention. How
            softmax works: <a href="/transformer/">Transformer</a>.
          </p>
        </>
      ) : (
        <Layers parts={t.parts} total={whole(t.count)} mark={(p) => p.name.includes('attn2.to_k') || p.name.includes('attn2.to_v')} />
      )}
      <p className="un-act st-gap">
        <button type="button" className="xp-btn" onClick={() => setView(view === 'cross' ? 'all' : 'cross')}>
          {view === 'cross' ? `Show all ${t.parts.length} layers` : 'Show how places read the text'}
        </button>
      </p>
    </Card>
  );
}

const PLAIN: Record<string, [title: string, text: string]> = {
  down: ['Make it smaller', 'Filters of 3 × 3 move two cells at a time. So the maps come out half as wide and half as high, and later layers see more at once.'],
  up: ['Make it bigger', 'Each cell is copied to a square of 2 × 2. Then filters of 3 × 3 smooth the result.'],
  conv: ['First filters', 'The noisy picture has only 4 maps. Filters of 3 × 3 turn them into 320 maps for the network.'],
  out: ['The guess', 'The last filters turn 320 maps into 4. The result has the same shape as the input, and it is a guess: which part of the input is noise?'],
};
export function PlainCard({ x, y, t, onClose }: Base & { t: Tile }) {
  const [title, text] = PLAIN[t.kind];
  return (
    <Card x={x} y={y} w={560} title={title} onClose={onClose} foot={NOT_RUN}>
      <p>{text}</p>
      <p className="un-eq">
        {times(t.in)} → <b>{times(t.out)}</b>
      </p>
      <Layers parts={t.parts} total={whole(t.count)} />
    </Card>
  );
}

export function DecoderCard({ x, y, m, i, onClose }: Base & { i: number }) {
  const t = m.vae.tiles[i];
  const text = i === 0 ? 'Tiny filters of 1 × 1 mix the 4 maps once.' : i === 1 ? 'Filters of 3 × 3 turn 4 maps into 512.' : t.kind === 'mid' ? 'Two residual blocks, and between them attention: all places look at each other once.' : t.kind === 'out' ? 'The last filters give three maps: red, green and blue.' : t.out[1] > t.in[1] ? 'Three residual blocks draw details. Then the maps are made twice as big.' : 'Three residual blocks draw the finest details at full size.';
  return (
    <Card x={x} y={y} w={560} title="Decoder: from small to big" onClose={onClose} foot={NOT_RUN}>
      <p>{text}</p>
      <p className="un-eq">
        {times(t.in)} → <b>{times(t.out)}</b>
      </p>
      <table className="un-table st-table">
        <thead>
          <tr>
            <th scope="col">Layer</th>
            <th scope="col">Learned numbers</th>
          </tr>
        </thead>
        <tbody>
          {groups(t).map(([n, c]) => (
            <tr key={n}>
              <td>{n}</td>
              <td>{whole(c)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td>Together</td>
            <td>{whole(t.count)}</td>
          </tr>
        </tbody>
      </table>
      <p className="st-gap">
        The decoder runs once, at the very end. It is one half of a <a href="/vae/">VAE</a>. The other half, the encoder, was used in training to make pictures small.
      </p>
    </Card>
  );
}

export function LatentCard({ x, y, onClose }: Base) {
  return (
    <Card x={x} y={y} w={540} title="Start with small noise" onClose={onClose} foot={NOT_RUN}>
      <p>
        The network does not work on pixels. It works on a small hidden picture with 4 maps of 64 × 64. At the start it is pure random noise. Another noise gives another picture for
        the same words.
      </p>
      <table className="un-table st-table">
        <tbody>
          <tr>
            <td>the finished picture</td>
            <td>3 × 512 × 512</td>
            <td>{whole(3 * 512 * 512)}</td>
          </tr>
          <tr>
            <td>the hidden picture</td>
            <td>4 × 64 × 64</td>
            <td>{whole(4 * 64 * 64)}</td>
          </tr>
        </tbody>
      </table>
      <p className="un-eq">
        {whole(3 * 512 * 512)} ÷ {whole(4 * 64 * 64)} = <b>48 times fewer numbers</b>
      </p>
      <p className="st-gap">That is the “latent” in the name latent diffusion. Latent means hidden.</p>
    </Card>
  );
}

export function TextCard({ x, y, m, prompt, onClose }: Base & { prompt: Prompt }) {
  const words = prompt.ids.indexOf(49407) + 1;
  const [t, p] = m.text.tables;
  return (
    <Card x={x} y={y} w={560} title="Words become numbers" onClose={onClose} foot="The pieces and their numbers are real: they come from the model’s own word list. The lists of 768 numbers need the weights, so they are not shown.">
      <table className="un-table st-table">
        <thead>
          <tr>
            <th scope="col">Piece</th>
            <th scope="col">Its number in the list</th>
          </tr>
        </thead>
        <tbody>
          {prompt.pieces.slice(0, words).map((w, i) => (
            <tr key={i}>
              <td>{pieceName(w)}</td>
              <td>{whole(prompt.ids[i])}</td>
            </tr>
          ))}
          <tr>
            <td>{77 - words} more end marks, to fill 77 places</td>
            <td>{whole(prompt.ids[76])}</td>
          </tr>
        </tbody>
      </table>
      <p className="un-eq">
        list of pieces: {times(t.weight)} = {whole(t.count)}
        <br />
        list of places: {times(p.weight)} = {whole(p.count)}
        <br />
        row of the piece + row of the place = <b>768 numbers</b>
      </p>
    </Card>
  );
}
export const pieceName = (w: string) => (w === '<|startoftext|>' ? 'start' : w === '<|endoftext|>' ? 'end' : w.replace('</w>', ''));

const TEXT_NAMES: Array<[RegExp, string]> = [
  [/q_proj/, 'question'],
  [/k_proj/, 'key'],
  [/v_proj/, 'value'],
  [/out_proj/, 'join the heads'],
  [/fc1/, 'widen'],
  [/fc2/, 'back to normal width'],
  [/norm/, 'norm'],
];
export function EncoderCard({ x, y, m, onClose }: Base) {
  const t = m.text;
  return (
    <Card x={x} y={y} w={580} title="12 layers read the sentence" onClose={onClose} foot={`${NOT_RUN} The text encoder was not trained for Stable Diffusion. It comes from OpenAI’s CLIP and stayed as it was.`}>
      <p>
        Each layer lets every piece read the pieces before it, with {t.heads} heads. At the end each of the 77 pieces has 768 numbers that also tell something about its
        sentence. More about it: <a href="/clip/">CLIP</a>.
      </p>
      <table className="un-table st-table">
        <thead>
          <tr>
            <th scope="col">One layer</th>
            <th scope="col">Weights</th>
            <th scope="col">Learned numbers</th>
          </tr>
        </thead>
        <tbody>
          {t.layer.map((p) => (
            <tr key={p.name}>
              <td>{TEXT_NAMES.find(([r]) => r.test(p.name))?.[1] ?? p.name}</td>
              <td>
                {times(p.weight)}
                {p.bias && ` + ${whole(p.weight[0])}`}
              </td>
              <td>{whole(p.count)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td>Together</td>
            <td />
            <td>{whole(t.layerCount)}</td>
          </tr>
        </tbody>
      </table>
      <p className="un-eq">
        {t.layers} × {whole(t.layerCount)} + lists {whole(sumOf(t.tables))} + last norm {whole(sumOf(t.last))} = <b>{whole(t.count)}</b>
      </p>
    </Card>
  );
}

export function TimeCard({ x, y, m, onClose }: Base) {
  const [a, b] = m.unet.time.parts;
  return (
    <Card x={x} y={y} w={560} title="Which step is it?" onClose={onClose} foot={NOT_RUN}>
      <p>
        At the start there is much noise, at the end only a little. The network must know which it is. So the step number t becomes a list of waves, slow ones and fast ones. Two layers
        turn it into {whole(b.weight[0])} numbers, and every residual block gets them.
      </p>
      <p className="un-eq">
        cos(t × s) and sin(t × s), with s = 1 ÷ 10,000^(i ÷ 160)
        <br />
        for i = 0 to 159: 160 + 160 = <b>320 numbers</b>
      </p>
      <table className="un-table st-table">
        <tbody>
          {[a, b].map((p) => (
            <tr key={p.name}>
              <td>{whole(p.weight[1])} numbers to {whole(p.weight[0])}</td>
              <td>
                {times(p.weight)} + {whole(p.weight[0])}
              </td>
              <td>{whole(p.count)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td>Together</td>
            <td />
            <td>{whole(m.unet.time.count)}</td>
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

/** How much picture and how much noise there is at each step, from the config file alone. */
export function Curve({ kept, w, h, at }: { kept: number[]; w: number; h: number; at?: number }) {
  const line = (f: (v: number) => number) => kept.filter((_, i) => i % 10 === 0 || i === kept.length - 1).map((v, i, a) => `${i ? 'L' : 'M'}${(i / (a.length - 1)) * w} ${h - f(v) * h}`).join('');
  return (
    <svg className="st-curve" width={w} height={h} viewBox={`0 0 ${w} ${h}`} role="img" aria-label="The picture gets weaker and the noise gets stronger from step 0 to step 999" style={{ overflow: 'visible' }}>
      <line x1={0} y1={h} x2={w} y2={h} />
      {at !== undefined && <line x1={(at / 999) * w} y1={0} x2={(at / 999) * w} y2={h} />}
      <path d={line(Math.sqrt)} />
      <path d={line((v) => Math.sqrt(1 - v))} data-noise="" />
    </svg>
  );
}
export function SchedulerCard({ x, y, m, onClose }: Base) {
  const s = m.scheduler;
  const kept = useMemo(() => plan(s), [s]);
  const [t, setT] = useState(500);
  const steps = [...new Set(s.steps)];
  return (
    <Card x={x} y={y} w={620} title="The noise plan" onClose={onClose} foot={`These numbers are real: they follow from the model’s config file (β from ${s.beta_start} to ${s.beta_end} in ${whole(s.num_train_timesteps)} steps). They need no weights.`}>
      <p>In training, clean pictures were mixed with noise. This plan says how much. Line: the picture. Dashes: the noise.</p>
      <div className="st-gap" style={{ padding: '4px 0' }}>
        <Curve kept={kept} w={592} h={110} at={t} />
      </div>
      <label className="st-range">
        <span>
          Step <output>{t}</output> of 999
        </span>
        <input type="range" min={0} max={999} value={t} onChange={(ev) => setT(Number(ev.target.value))} />
      </label>
      <p className="un-eq">
        ᾱ = all (1 − β) up to step {t}, multiplied = {num(kept[t], 4)}
        <br />
        √ᾱ × picture + √(1 − ᾱ) × noise
        <br />
        = <b>{num(Math.sqrt(kept[t]), 3)}</b> × picture + <b>{num(Math.sqrt(1 - kept[t]), 3)}</b> × noise
      </p>
      <p className="st-gap">
        To make a picture, the plan runs backwards: {steps.slice(0, 3).join(', ')}, … {steps.at(-1)}. That is {steps.length} steps. The first one needs a second look, so the U-Net is asked{' '}
        {s.steps.length} times. This way of stepping is called PNDM. It mixes the last four guesses to go further in one step:
      </p>
      <p className="un-eq">(55 × newest − 59 × second + 37 × third − 9 × fourth) ÷ 24</p>
    </Card>
  );
}

export function GuidanceCard({ x, y, m, onClose }: Base) {
  const n = m.scheduler.steps.length;
  return (
    <Card x={x} y={y} w={560} title="Listen harder to the words" onClose={onClose} foot={`${NOT_RUN} This trick is called classifier-free guidance. The usual strength in the diffusers library is 7.5.`}>
      <p>One guess alone often follows the words too weakly. So in every step the U-Net guesses twice: once with your words and once with an empty sentence.</p>
      <p className="un-eq">
        guess = empty + strength × (with words − empty)
      </p>
      <p className="st-gap">
        The difference between the two guesses is what the words change. A strength of 1 gives the plain guess with words. A bigger one pushes further in that direction. Too much makes
        pictures look unnatural.
      </p>
      <p className="un-eq">
        {n} calls × 2 guesses = <b>{n * 2} passes</b> through {whole(m.unet.count)} numbers
      </p>
      <p className="st-gap">The strength is a setting that you choose. It is not learned.</p>
    </Card>
  );
}
