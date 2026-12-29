import { num } from '../../ui';
import { Credit } from '../tacotron2/sound';
import { TESTS } from './Page';
import type { ModelMeta } from './data';

const whole = (n: number) => n.toLocaleString('en');
const BY = { licence: 'CC BY 4.0', licenceHref: 'https://creativecommons.org/licenses/by/4.0/' };
export function Article({ meta: m }: { meta: ModelMeta }) {
  const rows: Array<[string, string, number]> = [
    ['Filters', '7 layers, 512 channels', m.params.conv],
    ['Attention', '12 layers, 768 channels', m.params.transformer],
    ['Comparing', '3 small layers', m.params.last],
  ];
  const all = rows.reduce((s, r) => s + r[2], 0);
  return (
    <>
      <h2>What is SQUIM Subjective?</h2>
      <p>
        The best judge of a voice recording is a person. In a listening test, many people rate a sound from 1, bad, to 5, excellent. The average is
        called the mean opinion score. Such tests are slow and cost a lot.
      </p>
      <p>
        SQUIM Subjective guesses this score. It needs a second recording that is clean, but this one may be of anyone, saying anything. Its
        sister, <a href="/squim-objective/">SQUIM Objective</a>, needs no second recording and copies formulas instead of people.
      </p>
      <h2>How to use this page</h2>
      <p>
        Choose one of the eight sounds at the bottom and play it. Then change the recording it is compared with. The upper half of the picture
        shows the sound to judge, the lower half the reference. Both go through the same network.
      </p>
      <h2>What we found</h2>
      <p>
        We damaged one sentence in seven ways. Compared with a clean recording of another person, the undamaged sentence got the best score,{' '}
        {num(m.table.clean[0])}. That fits. But loud hiss got {num(m.table.loud[0])} and a little hiss only {num(m.table.hiss[0])}. More noise should not make a
        sound better.
      </p>
      <p>We also swapped the two people, damaged the other voice in the same ways, and compared it with the first one:</p>
      <div className="sqs-article-table">
        <table>
          <thead>
            <tr>
              <th scope="col">Sound</th>
              <th scope="col">First voice</th>
              <th scope="col">Second voice</th>
            </tr>
          </thead>
          <tbody>
            {m.tests.map((t) => (
              <tr key={t}>
                <th scope="row">{TESTS[t].name}</th>
                <td>{num(m.table[t][0])}</td>
                <td>{num(m.swapped[t])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        For the second voice, the telephone line and loud hiss even beat the clean recording. The model learned mostly from artificial and changed voices, not from
        noise that was added like ours. That may be the reason, but we did not test it. Two sentences are too few to judge the model in general.
      </p>
      <h2>What is inside</h2>
      <div className="sqs-article-table">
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
        The model is torchaudio’s SQUIM_SUBJECTIVE, trained on the BVCC and DAPS data. <b>No real listener rated the sounds on this page.</b> All ratings are
        guesses of the model. The numbers in the layers were saved from PyTorch. The last part, from the 32 numbers to the score, is calculated in your browser
        and was checked against PyTorch for all 24 pairs. We draw 8 of the 512 or 768 channels, and the strongest value of every cell.
      </p>
      <h2>Go on</h2>
      <p>
        <a href="/wav2vec2/">Wav2Vec2</a> shows the large network in the middle, trained to write down speech. <a href="/transformer/">Transformer</a> explains
        attention.
      </p>
      <h2>Sources</h2>
      <Credit
        items={[
          { title: 'The first voice: LibriSpeech, 1688-142285-0007', href: 'https://www.openslr.org/12', ...BY, changes: 'We cut out 3.4 seconds and damaged them in seven ways.' },
          { title: 'The second voice: a sample of the VOiCES data', href: 'https://iqtlabs.github.io/voices/', ...BY, changes: 'We changed the loudness, and added hiss for the noisy reference.' },
          { title: 'The trained model: SQUIM Subjective in torchaudio, not for commercial use', href: 'https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.SQUIM_SUBJECTIVE.html', licence: 'CC BY-NC 4.0', licenceHref: 'https://creativecommons.org/licenses/by-nc/4.0/' },
        ]}
      />
    </>
  );
}
