import { num } from '../../ui';
import { Credit } from '../tacotron2/sound';
import { runId, type ModelMeta } from './data';

const whole = (n: number) => n.toLocaleString('en');
const BY = { licence: 'CC BY 4.0', licenceHref: 'https://creativecommons.org/licenses/by/4.0/' };
export function Article({ meta: m }: { meta: ModelMeta }) {
  const rows: Array<[string, string, number]> = [
    ['Filters', '256 filters, 64 samples long', m.params.enc],
    ['Reading along and across', '4 LSTMs that read in both directions', m.params.dprnn],
    ['Three branches', 'attention, weighted average, 2 layers each', 3 * m.params.branch],
  ];
  const all = rows.reduce((s, r) => s + r[2], 0);
  const voice = m.runs.find((r) => r.id === runId('voice', -10))!;
  // Hiss and rumble between 20 and -10 dB: the largest error of the SI-SDR guess.
  const near = m.runs.filter((r) => r.noise !== 'voice' && r.level !== null && r.level <= 20);
  const worst = Math.max(...near.map((r) => Math.abs(r.scores[2] - r.true!)));
  const other = m.other.find((r) => r.level === null)!;
  const hiss = m.other.find((r) => r.id === runId('hiss', 20))!;
  return (
    <>
      <h2>What is SQUIM Objective?</h2>
      <p>
        When people clean up or send speech, they want to know how good it still is. There are formulas for that: STOI for understanding, PESQ
        for quality, SI-SDR for the strength of the voice. But all three compare with the clean original. For a real phone call, nobody has
        that original.
      </p>
      <p>
        SQUIM learned to guess the three results from the noisy sound alone. “Objective” means that it copies formulas. Its sister,{' '}
        <a href="#/squim-subjective">SQUIM Subjective</a>, copies the opinion of people.
      </p>
      <h2>How to use this page</h2>
      <p>
        Choose a noise and how strong the voice is against it, and play the result. Watch the three scores on the right, and the charts below
        them. The model gets every sound at the same loudness, and so do you.
      </p>
      <h2>What we found</h2>
      <ul>
        <li>
          With hiss or rumble between 20 and −10 dB, the SI-SDR guess for this recording was never more than {num(worst, 1)} dB from the
          truth.
        </li>
        <li>For very clean sound, the guess stops near 24 dB, although the real value goes on rising.</li>
        <li>
          When the noise was another, louder voice, the model said {num(voice.scores[2], 1)} dB. The truth was {num(voice.true!, 1)} dB. It has
          no way to know which voice was meant.
        </li>
        <li>
          Our second recording got only {num(other.scores[2], 1)} dB with nothing added, and {num(hiss.scores[2], 1)} dB with a little hiss. So one score
          alone can mislead. We do not know the reason.
        </li>
      </ul>
      <p>These are two recordings and one piece of each noise. They show how the model behaves here, not how good it is in general.</p>
      <h2>What is inside</h2>
      <div className="sqo-article-table">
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
        The model is torchaudio’s SQUIM_OBJECTIVE, trained on the DNS 2020 data. All scores and all numbers in the layers were saved from
        PyTorch, and the sums on the cards were checked against it. We made the hiss and the rumble with a random generator. The true SI-SDR is calculated
        from the clean recording. We did not calculate the true STOI and PESQ, so for those you see only the guess. The attention inside the
        three branches is not shown in detail.
      </p>
      <h2>Go on</h2>
      <p>
        <a href="#/conv-tasnet">Conv-TasNet</a> pulls voices apart, and SI-SDR is how we measured it. <a href="#/lstm">LSTM</a> shows the
        memory used here.
      </p>
      <h2>Sources</h2>
      <Credit
        items={[
          { title: 'The voice: a sample of the VOiCES data', href: 'https://iqtlabs.github.io/voices/', ...BY, changes: 'We added noise and changed the loudness.' },
          { title: 'The second voice: LibriSpeech, 1688-142285-0007', href: 'https://www.openslr.org/12', ...BY, changes: 'We cut out 3.4 seconds and changed the loudness.' },
          { title: 'The trained model: SQUIM Objective in torchaudio', href: 'https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.SQUIM_OBJECTIVE.html', ...BY },
        ]}
      />
    </>
  );
}
