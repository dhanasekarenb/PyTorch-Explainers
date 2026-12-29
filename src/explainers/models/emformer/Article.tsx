import { SpeechCredit } from '../wav2vec2/Article';
import type { Meta } from './data';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: Meta }) {
  const ms = (steps: number) => `${steps * 40} ms`;
  return (
    <>
      <h2>What is an Emformer?</h2>
      <p>
        An Emformer is a Transformer that can listen live. A normal Transformer needs the whole recording before it starts, because every moment
        may look at every other moment. An Emformer takes the sound in short pieces and works on each piece as soon as it arrives.
      </p>
      <h2>The window</h2>
      <p>
        Each step may look at three things: the stored past, its own piece, and a little of the future. In a picture of all steps this gives a
        staircase. With a new piece, the window moves on. What falls out of it on the left is forgotten by that layer.
      </p>
      <div className="w2-scroll">
        <table className="w2-table">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Steps</th>
              <th scope="col">Time</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Stored past</th>
              <td>{m.left}</td>
              <td>{ms(m.left)}</td>
            </tr>
            <tr>
              <th scope="row">Own piece</th>
              <td>{m.segment}</td>
              <td>{ms(m.segment)}</td>
            </tr>
            <tr>
              <th scope="row">Ahead</th>
              <td>{m.ahead}</td>
              <td>{ms(m.ahead)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        There are {m.layers} layers, and each one looks back on its own. So a step deep in the network can still carry news from long before its
        window, passed on from layer to layer.
      </p>
      <h2>The memory bank is off here</h2>
      <p>
        The idea also has a memory bank: short summaries of older pieces, so that the model can remember more than its window. Torchaudio has the
        code for it, but this trained model does not use it.
      </p>
      <h2>What is real on this page?</h2>
      <p>
        This is the encoder of torchaudio’s <code>EMFORMER_RNNT_BASE_LIBRISPEECH</code>. We ran it in PyTorch {m.torch} and saved the shares of
        all 8 heads in all {m.layers} layers. Queries and keys are saved for layer {m.open + 1}. The text comes from the <a href="#/rnnt">RNN-T</a>{' '}
        parts that belong to it, always taking the best answer.
      </p>
      <h2>The experiment</h2>
      <p>
        We gave attention a shorter past, a longer past, no future, or the whole recording at once. The model was not trained for any of these.
        Without a past it writes nothing. From about half a second on, the text is nearly the normal one. With everything at once it
        fails: a model only handles the kind of view it has learned with. This says nothing against Transformers that are trained on whole
        recordings.
      </p>
      <h2>How big is it?</h2>
      <p>
        The encoder has {whole(m.params.encoder)} of the {whole(m.params.all)} learned numbers. Every step is a list of 512 numbers.
      </p>
      <h2>What it cannot do</h2>
      <p>
        It cannot wait for the rest of a sentence before it decides. The short look ahead is all it gets. It also makes mistakes: in the first
        recording it writes “have” where the speaker says “had”.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="#/rnnt">RNN-T</a> shows how the text is written from these numbers. <a href="#/transformer">Transformer</a> explains attention
        step by step. <a href="#/wav2vec2">Wav2Vec2</a> hears the whole recording at once, and was trained that way.
      </p>
      <h2>Recordings</h2>
      <SpeechCredit cut="We use all 7 seconds." />
    </>
  );
}
