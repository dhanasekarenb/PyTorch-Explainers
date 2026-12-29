import { views, type Meta } from './data';
import { DigitCredit, Training } from './digits';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: Meta }) {
  const v = views(m);
  const wide = m.layerParams[9] / m.params;
  return (
    <>
      <h2>What is Wav2Letter?</h2>
      <p>
        Wav2Letter turns sound into letters with convolutions only. It has no memory that runs along the sentence and no attention. Every layer slides small windows
        over the layer before it. All steps can be worked out at the same time, which makes it simple and fast.
      </p>
      <h2>How can a small window hear a whole word?</h2>
      <p>
        By stacking. The first layer hears {Math.round((v[0].sees / m.rate) * 1000)} ms. The second looks at 48 values of the first, so it hears about half a second. Each
        layer adds a little, and a letter at the end has heard {(v[11].sees / m.rate).toFixed(2)} seconds. This stretch is called the receptive field. It is fixed:
        whatever lies outside can never change the letter.
      </p>
      <h2>From steps to words</h2>
      <p>
        Every 20 ms the model gives one of {m.chars.length} answers: a letter, a space, or a blank. The CTC rule joins repeats and drops blanks. During training CTC only needs
        the right text, not the time of each letter. The model finds the times itself.
      </p>
      <h2>The layers</h2>
      <div className="w2-scroll">
        <table className="w2-table">
          <thead>
            <tr>
              <th scope="col">Layer</th>
              <th scope="col">Window</th>
              <th scope="col">Step</th>
              <th scope="col">Channels</th>
              <th scope="col">Weights</th>
            </tr>
          </thead>
          <tbody>
            {m.kernels.map((k, i) => (
              <tr key={i}>
                <th scope="row">{i + 1}</th>
                <td>{k}</td>
                <td>{m.strides[i]}</td>
                <td>{whole(m.widths[i])}</td>
                <td>{whole(m.layerParams[i])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Layer 10 alone holds {Math.round(wide * 100)}% of all weights. It looks at 32 moments at once and makes 2,000 channels. The last two layers look at a single moment.
      </p>
      <h2>What is real on this page?</h2>
      <p>
        This is torchaudio’s own <code>Wav2Letter</code> class at its full size, with the sound itself as input. We ran it in PyTorch {m.torch} and saved ten channels of
        every layer. The sums in the cards use the real weights, and the letters are what the model gave. Its ReLU after the last layer is unusual, but it is in the class.
      </p>
      <Training r={m.report} params={m.params} clips={m.clips} extra="The class starts badly because of its last ReLU, so we set the last bias to 1 before training." />
      <h2>The experiment</h2>
      <p>
        We let every step hear only a short piece around it and made the rest silent. This shows how much of its view the model really uses. The view on paper and the view in
        use are not the same thing.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="#/wav2vec2">Wav2Vec2</a> also starts from raw sound, but adds attention over the whole recording. <a href="#/deepspeech">DeepSpeech</a> and{' '}
        <a href="#/conformer">Conformer</a> learned the same digits here in other ways. For convolutions on pictures, see <a href="#/alexnet">AlexNet</a>.
      </p>
      <h2>Recordings</h2>
      <DigitCredit />
    </>
  );
}
