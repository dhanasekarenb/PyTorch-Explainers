import type { ModelMeta } from './data';
import { Credit } from '../tacotron2/sound';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: ModelMeta }) {
  const p = m.params;
  const rows: Array<[string, string, number]> = [
    ['Helper network', '1 convolution, 10 blocks with shortcuts, 1 last layer', p.helpers],
    ['Stretching', '3 convolutions, one number wide in pitch', p.stretch],
    ['First mix', '1 layer: 113 numbers in, 512 out', p.input],
    ['Memories', '2 GRU layers, 512 numbers each', p.grus],
    ['Last layers', '3 layers, down to 256 scores', p.output],
  ];
  const all = rows.reduce((s, r) => s + r[2], 0);
  const speed = m.timing.seconds / (m.timing.samples / m.rate);
  const pair = m.sentences.map((s) => ({ text: s.text, sure: m.runs.find((r) => r.id === s.id && r.run === 'sure')!, dice: m.runs.find((r) => r.id === s.id && r.run === 'dice')! }));
  return (
    <>
      <h2>What is WaveRNN?</h2>
      <p>
        WaveRNN is a vocoder: it turns a spectrogram into a sound you can play. A spectrogram says how loud each pitch is, but not the exact
        shape of the wave. WaveRNN fills in that shape, one sample at a time. A sample is one number of the wave.
      </p>
      <p>
        Every sample depends on the one before. So the network runs in a loop: it reads its own last pick, thinks, and picks again. Two GRU
        layers remember what happened earlier.
      </p>
      <h2>How to use this page</h2>
      <p>
        Choose Run the loop and watch {m.steps} samples being made. Four moments of each sentence are saved: its start, its loudest frame,
        the frame where the choice is most open, and its end. Click any part to see its sum. In the purple picture, each column is one
        step, and the dots are the levels that won.
      </p>
      <h2>Why is it slow?</h2>
      <p>
        One second of sound needs {whole(m.rate)} turns of the loop, and each turn has to wait for the one before. On our computer’s
        processor, {(m.timing.samples / m.rate).toFixed(2)} s of sound took {m.timing.seconds.toFixed(1)} s. That is about{' '}
        {Math.round(speed)} times slower than real time. This is why the page plays recordings and does not run the model.
      </p>
      <h2>The experiment</h2>
      <p>
        We ran every sentence twice in PyTorch. Once the next level was drawn by chance, which is how the model is meant to work. Once the
        most likely level always won. The second way does not fall silent. Its spectrogram stays close to the first one (correlation 0.94 to 0.97, against 0.29 to 0.40 between different sentences). But it can freeze:
      </p>
      <ul>
        {pair.map((s) => (
          <li key={s.text}>
            “{s.text}” stayed on one level for {whole(s.sure.longest)} steps ({(s.sure.longest / m.rate).toFixed(2)} s). With dice, the longest
            was {s.dice.longest} steps.
          </li>
        ))}
      </ul>
      <p>These are three short sentences with one voice, so other sentences may behave differently.</p>
      <h2>What is inside</h2>
      <div className="wv-table">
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
        This is torchaudio’s trained WaveRNN from the bundle TACOTRON2_WAVERNN_CHAR_LJSPEECH. We wrote the sentences, Tacotron2 made the
        pictures, and nobody spoke the words. The numbers were saved from PyTorch, and the sums on the cards were checked against it.
      </p>
      <p>
        Ten numbers are drawn from each layer. Many of them are busy only in quiet or only in loud moments, so we took the ones that change
        the most in each kind of moment.
      </p>
      <h2>Go on</h2>
      <p>
        <a href="#/tacotron2">Tacotron2</a> makes the picture that goes in here. <a href="#/gru">GRU</a> shows the memory cell step by step.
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
