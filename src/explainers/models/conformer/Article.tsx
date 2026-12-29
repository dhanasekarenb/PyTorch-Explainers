import { DigitCredit, Training } from '../wav2letter/digits';
import { pct } from '../../ui';
import { WAYS } from './Cards';
import type { Meta } from './data';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: Meta }) {
  const rows: Array<[string, string, keyof Meta['parts']]> = [
    ['First layer (added by us)', '40 pitches of one step', 'start'],
    ['MLPs, two in each block', 'one step', 'ff'],
    ['Attention', 'all steps', 'att'],
    ['Convolution', `${m.kernel} steps`, 'conv'],
    ['Last layer norm of each block', 'one step', 'norm'],
    ['Letters (added by us)', 'one step', 'end'],
  ];
  return (
    <>
      <h2>What is a Conformer?</h2>
      <p>
        The name comes from convolution and Transformer. A Conformer block has both. Attention lets every step look at the whole recording, which is good for things that are far
        apart. A convolution looks at a small window, which is good for the exact shape of a sound. Speech needs both.
      </p>
      <h2>The four parts of a block</h2>
      <p>
        First an MLP that counts half, then attention, then a convolution, then a second MLP that counts half. Each part adds its change to what came in. At the end a layer norm
        evens the numbers out. This model has {m.layers} such blocks, one after the other.
      </p>
      <div className="w2-scroll">
        <table className="w2-table">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Sees</th>
              <th scope="col">Weights, all blocks</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, sees, key]) => (
              <tr key={key}>
                <th scope="row">{name}</th>
                <td>{sees}</td>
                <td>{whole(m.parts[key])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2>Inside the convolution</h2>
      <p>
        A plain layer makes two lists, a value and a gate. The gate decides how much of the value goes through. Then each channel slides its own window of {m.kernel} weights along
        the time. After that the numbers are evened out (batch norm), bent (SiLU), and mixed by one more plain layer.
      </p>
      <h2>What is real on this page?</h2>
      <p>
        The blocks are torchaudio’s own <code>Conformer</code> class, run in PyTorch {m.torch}, with {m.hidden} numbers per step, {m.heads} heads and {m.layers} blocks. The class has no
        way in and no way out, so we added one plain layer before it and one after it. The class also has no signal for the place of a step. The original Conformer has one in its
        attention.
      </p>
      <Training r={m.report} params={m.params} clips={m.clips} extra="While it learned, one tenth of the numbers were switched off at random (dropout)." />
      <h2>The experiment</h2>
      <p>
        We switched one part off in all blocks, or let attention look only at its near steps, and ran the trained model again. The other parts had learned to work together with the missing
        one. So the result shows how much this model leans on each part, not how good a model without it could be.
      </p>
      <div className="w2-scroll">
        <table className="w2-table">
          <thead>
            <tr>
              <th scope="col">Words right</th>
              <th scope="col">Known voices</th>
              <th scope="col">New voice</th>
            </tr>
          </thead>
          <tbody>
            {WAYS.map((w) => (
              <tr key={w.id}>
                <th scope="row">{w.name}</th>
                <td>{pct(1 - m.tests[w.id][0])}</td>
                <td>{pct(1 - m.tests[w.id][1])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        For ten separate digit names, near clues are enough. The model hardly needs its attention, and without convolutions it cannot read at all, because nothing else tells it
        the order of the steps. In whole sentences, words depend on each other, and there attention has more to do. This page cannot show that, because the model only knows digits.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="#/transformer">Transformer</a> explains attention step by step. <a href="#/wav2vec2">Wav2Vec2</a> uses convolutions first and attention after. <a href="#/wav2letter">Wav2Letter</a>{' '}
        and <a href="#/deepspeech">DeepSpeech</a> learned the same digits here in other ways.
      </p>
      <h2>Recordings</h2>
      <DigitCredit />
    </>
  );
}
