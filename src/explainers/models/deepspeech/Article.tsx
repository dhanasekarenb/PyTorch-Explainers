import { DigitCredit, Training } from '../wav2letter/digits';
import type { Meta } from './data';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: Meta }) {
  const rows: Array<[string, string, string]> = [
    ['Layer 1', '9 frames × 40 pitches', 'fc1'],
    ['Layer 2', '256 numbers', 'fc2'],
    ['Layer 3', '256 numbers', 'fc3'],
    ['Layer 4, both directions', '256 numbers and its memory', 'bi_rnn'],
    ['Layer 5', '256 numbers', 'fc4'],
    ['Letters', '256 numbers', 'out'],
  ];
  return (
    <>
      <h2>What is DeepSpeech?</h2>
      <p>
        DeepSpeech turns sound into letters with one simple network. Older systems were built from many separate parts, with a dictionary of how words sound. DeepSpeech
        learns the way from sound to letters in one go.
      </p>
      <h2>Reading in both directions</h2>
      <p>
        The heart of the model is a recurrent layer. It walks along the sound step by step and carries a memory with it. One half walks from the beginning to the end. The
        other half walks from the end to the beginning. At each step the two are added, so every letter can use the sound before it and the sound after it.
      </p>
      <p>The price: the backward half can only start when the recording is over. So this model cannot write along while someone is speaking.</p>
      <h2>The layers</h2>
      <div className="w2-scroll">
        <table className="w2-table">
          <thead>
            <tr>
              <th scope="col">Layer</th>
              <th scope="col">Sees</th>
              <th scope="col">Weights</th>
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
      <h2>What is real on this page?</h2>
      <p>
        This is torchaudio’s own <code>DeepSpeech</code> class, run in PyTorch {m.torch}. We made it smaller: {m.hidden} numbers per layer where the class has 2,048 by default. All its weights
        and all its values are saved here, so every sum in the cards is complete. The class expects a picture of the sound. We give it 40 pitch bands every 20 ms, with 4
        frames on each side.
      </p>
      <Training r={m.report} params={m.params} clips={m.clips} extra="While it learned, one tenth of the numbers were switched off at random (dropout)." />
      <h2>The experiment</h2>
      <p>
        We set one direction to 0, or let both forget everything at each step, and ran the trained model again. The layers after it had learned to expect both halves. So the
        result shows how much this model leans on each one, not how good a model with one direction could be.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="#/rnn">RNN</a> explains a memory that is carried along. <a href="#/emformer">Emformer</a> is made for listening live. <a href="#/wav2letter">Wav2Letter</a> and{' '}
        <a href="#/conformer">Conformer</a> learned the same digits here in other ways.
      </p>
      <h2>Recordings</h2>
      <DigitCredit />
    </>
  );
}
