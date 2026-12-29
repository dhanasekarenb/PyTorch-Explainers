import { num, pct } from '../../ui';
import { Credit } from '../tacotron2/sound';
import type { ModelMeta } from './data';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: ModelMeta }) {
  const p = m.params;
  const rows: Array<[string, string, number]> = [
    ['Spectrogram branch', '5 layers down, 5 layers up', p.spec],
    ['Wave branch', '5 layers down, 5 layers up', p.wave],
    ['In the middle', '1 layer down, 1 layer up, for both branches', p.shared],
  ];
  const all = rows.reduce((s, r) => s + r[2], 0);
  const [normal, nowave, nospec] = (['normal', 'nowave', 'nospec'] as const).map((id) => m.runs.find((r) => r.id === id)!);
  const seconds = (m.frames * m.hop) / m.rate;
  return (
    <>
      <h2>What is Hybrid Demucs?</h2>
      <p>
        Hybrid Demucs separates a finished song into four parts: drums, bass, vocals and other. “Other” is everything that fits nowhere else,
        such as guitars and keyboards.
      </p>
      <p>
        There are two common ways to show a sound to a network. A spectrogram makes pitches easy to see. The wave keeps the exact timing. Hybrid
        Demucs uses both, in two branches that meet in the middle, and adds their answers at the end.
      </p>
      <h2>How to use this page</h2>
      <p>
        Play the song and then each part. Every column is a layer, and ten of its channels are drawn. The numbers above a column are its
        channels, pitch rows and time steps. Click any part to see its sum. The curved lines show what is saved on the way down and used
        again on the way up.
      </p>
      <h2>The experiment</h2>
      <p>
        We gave one branch silence and ran PyTorch again. Without the wave, the vocals stay like the normal answer ({num(nowave.like[3]!, 1)} dB),
        but the drums ({num(nowave.like[0]!, 1)} dB) and the bass ({num(nowave.like[1]!, 1)} dB) are lost. Without the spectrogram, the drums stay
        ({num(nospec.like[0]!, 1)} dB), the bass changes more ({num(nospec.like[1]!, 1)} dB) and the vocals become about{' '}
        {Math.round(normal.loud[3] / nospec.loud[3])} times quieter.
      </p>
      <p>
        In the normal run, the wave branch makes {pct(normal.share[1])} of the energy of the bass and {pct(normal.share[0])} of the drums. The
        spectrogram branch makes {pct(1 - normal.share[3])} of the vocals and {pct(1 - normal.share[2])} of the other part. Nobody chose this. It came out
        of the training. These numbers are for {seconds.toFixed(0)} seconds of one song. In ten other pieces of this song the pattern was
        nearly the same, but other songs may differ.
      </p>
      <h2>What is inside</h2>
      <div className="hd-article-table">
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
        This is torchaudio’s trained model HDEMUCS_HIGH_MUSDB. It learned from the training songs of MUSDB18-HQ. <b>Our song is not in that
        collection,</b> so the model did not learn from it. We do not have the separate recordings, so we cannot say how correct the four parts
        are.
      </p>
      <p>
        We ran {seconds.toFixed(1)} seconds in stereo at {whole(m.rate)} samples per second. To keep the page small, you hear them in mono at{' '}
        {whole(m.play)}. The numbers in the layers were saved from PyTorch, and the sums on the cards were checked against it. The small pictures of the layers show the
        strongest value of every cell, because the real ones are far larger. The two inner layers inside each layer are not shown.
      </p>
      <h2>Go on</h2>
      <p>
        <a href="#/conv-tasnet">Conv-TasNet</a> separates voices with the wave alone. <a href="#/lstm">LSTM</a> and{' '}
        <a href="#/transformer">Transformer</a> explain the two tools used in the middle.
      </p>
      <h2>Sources</h2>
      <Credit
        items={[
          {
            title: `The song “Bully” by Josh Woodward, from the album The Shade from Our Trees, ${m.start.toFixed(0)} to ${(m.start + seconds).toFixed(0)} seconds`,
            href: 'https://archive.org/details/pandacd-707-the-shade-from-our-trees',
            licence: 'CC BY 4.0',
            licenceHref: 'https://creativecommons.org/licenses/by/4.0/',
            changes: 'We cut four seconds out of an MP3 file, made them mono at a lower rate, and split them with the model.',
          },
          { title: 'torchaudio’s Hybrid Demucs', href: 'https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.HDEMUCS_HIGH_MUSDB.html', licence: 'code under BSD 2-Clause and MIT' },
        ]}
      />
    </>
  );
}
