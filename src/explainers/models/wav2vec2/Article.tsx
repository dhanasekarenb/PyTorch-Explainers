import { Credit } from '../tacotron2/sound';
import type { Meta } from './data';

const whole = (n: number) => n.toLocaleString('en');
/** Where the two recordings on the speech pages come from. */
export function SpeechCredit({ cut = 'We use the first 3.4 seconds.' }: { cut?: string }) {
  return (
    <Credit
      items={[
        { title: 'VOiCES corpus, speaker 307', href: 'https://iqtlabs.github.io/voices/', licence: 'CC BY 4.0', licenceHref: 'https://creativecommons.org/licenses/by/4.0/', changes: 'The sample from PyTorch’s audio tutorials. VOiCES is built from LibriSpeech readings, so the model may have heard this one while it learned.' },
        { title: 'LibriSpeech, 1688-142285-0007', href: 'https://www.openslr.org/12', licence: 'CC BY 4.0', licenceHref: 'https://creativecommons.org/licenses/by/4.0/', changes: `Also from PyTorch’s audio tutorials. ${cut}` },
      ]}
    />
  );
}

export function Article({ meta: m }: { meta: Meta }) {
  return (
    <>
      <h2>What is Wav2Vec2?</h2>
      <p>
        It is a model that turns speech into text. Its special idea is how it learns. Writing down what people say is slow work, but plain
        recordings are easy to get. So Wav2Vec2 learns most of what it knows from recordings without any text.
      </p>
      <h2>Learning by filling in hidden parts</h2>
      <p>
        First the seven convolutions turn the sound into short steps. Then some stretches are hidden, and the Transformer has to work out what
        was there from the sound around them. It does not have to draw the missing wave. It gets the right piece mixed with wrong pieces from
        the same recording, and must pick the right one. To make this possible, sounds are also sorted into a fixed set of learned pieces.
      </p>
      <p>
        Nobody has to label anything for this. After it, one small layer for letters is put on top, and the model is trained again on
        recordings with their text. The model on this page has done both. The hiding game itself is not shown here, because its extra parts are
        not in this file.
      </p>
      <h2>What is real on this page?</h2>
      <p>
        This is torchaudio’s <code>WAV2VEC2_ASR_BASE_960H</code>. We ran it in PyTorch {m.torch} and saved its numbers. Every strip,
        square and sum comes from that run. We draw 10 channels or numbers per layer, and state how many there are. The average attention is
        saved for all 12 blocks, and each head on its own for block {m.open + 1}.
      </p>
      <p>
        The silence is an experiment of ours. PyTorch ran the whole model again for every position. The page plays the same silenced sound that
        the model got.
      </p>
      <h2>How big is it?</h2>
      <div className="w2-scroll">
        <table className="w2-table">
          <thead>
            <tr>
              <th scope="col">Layer</th>
              <th scope="col">Window</th>
              <th scope="col">Moves by</th>
              <th scope="col">Steps for 3.4 s</th>
            </tr>
          </thead>
          <tbody>
            {m.kernels.map((k, i) => (
              <tr key={i}>
                <th scope="row">Convolution {i + 1}</th>
                <td>{k}</td>
                <td>{m.strides[i]}</td>
                <td>{whole(m.lengths[i])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        The model has {whole(m.params)} learned numbers. Only {whole(m.frontParams)} of them are in the convolutions. Nearly all the rest are in
        the 12 Transformer blocks. It was trained on 960 hours of read English from LibriSpeech, first without and then with the text.
      </p>
      <h2>What it cannot do</h2>
      <p>
        It writes only capital letters, without commas or full stops. It has no dictionary, so it can write words that do not exist, as you can
        see when you silence a moment. It hears the whole recording before it answers. For a model that writes while you talk, see{' '}
        <a href="/rnnt/">RNN-T</a> and <a href="/emformer/">Emformer</a>.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="/hubert/">HuBERT</a> has the same layers and learns with another game. <a href="/transformer/">Transformer</a> and{' '}
        <a href="/vit/">Vision Transformer</a> show attention on words and pictures. <a href="/wav2letter/">Wav2Letter</a>,{' '}
        <a href="/deepspeech/">DeepSpeech</a> and <a href="/conformer/">Conformer</a> use the same CTC rule.
      </p>
      <h2>Recordings</h2>
      <SpeechCredit />
    </>
  );
}
