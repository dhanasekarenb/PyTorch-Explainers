import type { ModelMeta } from './data';
import { Credit } from './sound';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: ModelMeta }) {
  const p = m.params;
  const rows: Array<[string, string, number]> = [
    ['Letter table', `${m.symbols.length} signs, 512 numbers each`, p.letters],
    ['Encoder', '3 convolutions, 1 LSTM in both directions', p.encoder],
    ['Decoder', '2 helper layers, attention, 2 LSTMs, frame and stop layers', p.decoder],
    ['Correcting layers', '5 convolutions', p.postnet],
  ];
  const all = p.letters + p.encoder + p.decoder + p.postnet;
  return (
    <>
      <h2>What is Tacotron2?</h2>
      <p>
        Tacotron2 turns written text into a mel spectrogram. That is a picture of sound: time runs to the right, pitch runs up, and the
        colour shows how loud each pitch is. Mel means that the pitch bands are spaced more like human hearing, with finer steps for low
        sounds.
      </p>
      <p>
        The hard part is timing. Nobody tells the model how long each letter should last. It learns this through attention: for every
        frame it decides which letters to read. In a good reading, the attention walks from the first letter to the last.
      </p>
      <h2>How to use this page</h2>
      <p>
        Press Play and watch the marked frame travel through every picture. Drag the frame slider to stop at one moment. Click any part to
        see its sum. The letters below the wave show which letter had the most attention. Click one to hear that moment.
      </p>
      <h2>The experiment</h2>
      <p>
        Before each frame, the attention is told two things: which letters it read in the last frame, and how much it has read each letter
        so far. In “Forgets what it has read” we set the second one to zero and ran PyTorch again. In all three sentences the attention
        kept returning to the first few letters. None of these runs had stopped after {m.limit} frames, so we ended them. The model was
        trained with this information, so the test shows how much it relies on it. A model trained without it might do better.
      </p>
      <p>
        “Same text, new dice” changes nothing but the random numbers that switch off helpers. The sentence is the same, but the length and
        the melody change a little.
      </p>
      <h2>What is inside</h2>
      <div className="tc-table">
        <table>
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Made of</th>
              <th scope="col">Learned numbers</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([a, b, c]) => (
              <tr key={a}>
                <th scope="row">{a}</th>
                <td>{b}</td>
                <td>{whole(c)}</td>
              </tr>
            ))}
            <tr>
              <th scope="row">Together</th>
              <td />
              <td>{whole(all)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <h2>What is real on this page</h2>
      <p>
        This is torchaudio’s trained Tacotron2 from the bundle TACOTRON2_WAVERNN_CHAR_LJSPEECH. It learned from LJSpeech, recordings of
        one English speaker reading books aloud. We wrote the three sentences, and nobody spoke them: every sound here is made by the
        networks. The numbers were saved from PyTorch, and the sums on the cards were checked against it. You cannot type your own text,
        because the model is too large for this page.
      </p>
      <p>
        Attention does not always sit on the letter you hear. It often runs slightly ahead, and in the silence at the end it may jump back.
        Ten numbers are drawn from each layer: those that change the most.
      </p>
      <h2>Go on</h2>
      <p>
        <a href="#/wavernn">WaveRNN</a> takes the picture from here and makes the sound. <a href="#/lstm">LSTM</a> shows the memory cell
        used four times in this model. <a href="#/transformer">Transformer</a> uses attention without any LSTM.
      </p>
      <h2>Sources</h2>
      <Credit
        items={[
          { title: 'LJSpeech, the recordings the networks learned from', href: 'https://keithito.com/LJ-Speech-Dataset/', licence: 'public domain' },
          { title: 'torchaudio’s Tacotron2 and WaveRNN', href: 'https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.Tacotron2TTSBundle.html', licence: 'code under BSD 2-Clause' },
        ]}
      />
    </>
  );
}
