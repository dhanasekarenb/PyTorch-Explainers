import { SpeechCredit } from '../wav2vec2/Article';
import type { Meta } from './data';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: Meta }) {
  return (
    <>
      <h2>What is RNN-T?</h2>
      <p>
        RNN-T is a way to turn speech into text while someone is still talking. The name is short for recurrent neural network transducer. It
        has three parts. One listens, one remembers what was written, and one brings both together and decides.
      </p>
      <h2>Write or listen on</h2>
      <p>
        At each step the joiner has one question: write a piece now, or listen on? If it writes, it stays at the same moment and asks again. If
        it listens on, it takes the next 40 ms of sound. So it can write several pieces at one moment, or none for a long time.
      </p>
      <p>
        In the picture, listening on is a step to the right and writing is a step down. The result is one path from the top left to the bottom.
      </p>
      <h2>How does it learn?</h2>
      <p>
        The training data has recordings and their text, but not at which moment each word was said. Many paths through the grid write the same
        text. Training makes all these paths together more likely, so nobody has to mark the moments.
      </p>
      <h2>How is it different from CTC?</h2>
      <p>
        <a href="/wav2vec2/">Wav2Vec2</a> and its CTC rule give one answer per step, and no answer knows about the others. Here the predictor
        tells the joiner what was already written. The experiment shows why that matters: without it, the model repeats every word.
      </p>
      <h2>What is real on this page?</h2>
      <p>
        This is torchaudio’s <code>EMFORMER_RNNT_BASE_LIBRISPEECH</code>, trained on LibriSpeech. We ran it in PyTorch {m.torch} and saved its
        numbers. The path takes the best answer every time. We also ran torchaudio’s own search, which keeps ten sentences at once. For both
        recordings it found the same text.
      </p>
      <p>
        The model makes a mistake in the first recording. The speaker says “I had”, and it writes “i have”. We left it as it is.
      </p>
      <h2>How big is it?</h2>
      <div className="w2-scroll">
        <table className="w2-table">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Learned numbers</th>
              <th scope="col">Job</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Encoder</th>
              <td>{whole(m.params.encoder)}</td>
              <td>listens to the sound</td>
            </tr>
            <tr>
              <th scope="row">Predictor</th>
              <td>{whole(m.params.predictor)}</td>
              <td>remembers the text</td>
            </tr>
            <tr>
              <th scope="row">Joiner</th>
              <td>{whole(m.params.joiner)}</td>
              <td>decides</td>
            </tr>
          </tbody>
        </table>
      </div>
      <h2>What it cannot do</h2>
      <p>
        It writes small letters without commas or full stops. It learned from read books, so street noise or a different way of speaking can
        confuse it. What it wrote stays written: a later word cannot repair an earlier one, unless a search keeps several sentences open.
      </p>
      <h2>Related explainers</h2>
      <p>
        The encoder has its own page: <a href="/emformer/">Emformer</a> shows how it hears in short pieces. The predictor is an{' '}
        <a href="/lstm/">LSTM</a>. <a href="/wav2vec2/">Wav2Vec2</a> uses the CTC rule instead.
      </p>
      <h2>Recordings</h2>
      <SpeechCredit cut="We use the first 3.6 seconds." />
    </>
  );
}
