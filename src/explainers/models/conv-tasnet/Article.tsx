import { num, pct } from '../../ui';
import { Credit } from '../tacotron2/sound';
import type { ModelMeta } from './data';

const whole = (n: number) => n.toLocaleString('en');
const by = { licence: 'CC BY 4.0', licenceHref: 'https://creativecommons.org/licenses/by/4.0/' };
export function Article({ meta: m }: { meta: ModelMeta }) {
  const p = m.params;
  const rows: Array<[string, string, number]> = [
    ['Filters in', '512 filters, 16 samples long', p.encoder],
    ['First mix', '1 layer, 512 to 128 rows', p.first],
    ['Blocks', '24 blocks with gaps from 1 to 128', p.blocks],
    ['Mask layer', '1 layer, 128 rows to two masks of 512', p.last],
    ['Filters out', '512 pieces of wave, 16 samples long', p.decoder],
  ];
  const all = rows.reduce((s, r) => s + r[2], 0);
  const [two, quiet, same] = m.mixes;
  const gain = (i: typeof two, v: number) => num(i.after[v] - i.before[v], 1);
  return (
    <>
      <h2>What is Conv-TasNet?</h2>
      <p>
        Conv-TasNet separates people who speak at the same time. It listens to one recording and gives back one recording per person. Its
        name says how: convolutions only, on the wave itself (TasNet stands for time-domain audio separation network).
      </p>
      <p>
        Older methods turn the sound into a spectrogram first. Conv-TasNet learns its own filters. This lets it work in very short steps, one
        thousandth of a second each. The masks then decide, filter by filter, who gets what.
      </p>
      <h2>How to use this page</h2>
      <p>
        Choose a mix, then play the model’s voices and the true ones. Click a picture to move to that moment and open its sum. The dots in the
        24 strips show the three moments that each block looks at. In the close-up at the bottom, the purple line should lie on the dark one.
      </p>
      <h2>The experiment</h2>
      <p>
        We ran the same model on three mixes. With two different people, the voices became {gain(two, 0)} and {gain(two, 1)} dB cleaner. With
        one voice 10 dB quieter, they still became {gain(quiet, 0)} and {gain(quiet, 1)} dB cleaner. The quiet voice ends at only{' '}
        {num(quiet.after[0], 1)} dB, because it started at {num(quiet.before[0], 1)}.
      </p>
      <p>
        With the same person twice, the change was {gain(same, 0)} and {gain(same, 1)} dB, which is almost nothing. The model was trained on
        mixes of two different people. It seems to use the sound of a voice, not the meaning of the words. These are only three mixes from
        two recordings, so other sounds can give other numbers.
      </p>
      <p>
        The model does not know which voice is which. It gives them back in any order. We sorted its outputs by comparing them with the true
        voices.
      </p>
      <h2>What is inside</h2>
      <div className="ct-table">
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
        This is torchaudio’s trained model CONVTASNET_BASE_LIBRI2MIX. It learned from Libri2Mix, a collection of mixed voices from audiobooks,
        at 8,000 samples per second. That is why the voices sound like a telephone. All numbers were saved from PyTorch, and the sums on the
        cards were checked against it. You cannot use your own recording here, because the model does not run on this page.
      </p>
      <p>
        Libri2Mix was made from LibriSpeech, and both of our recordings go back to it: VOiCES uses its readings too. We did not check whether
        these speakers were in the training data. If they were, other voices may be harder.
      </p>
      <p>
        We draw 10 of the 512 filters, spread over low and high pitch. Between {pct(Math.min(...m.shut))} and {pct(Math.max(...m.shut))} of all
        mask values are 0, and {m.never} filters stayed shut in all three mixes. The model may still use those to decide about the others.
      </p>
      <h2>Go on</h2>
      <p>
        <a href="/hdemucs/">Hybrid Demucs</a> separates the instruments of a song. <a href="/squim-objective/">SQUIM</a> guesses how clean a
        voice is when nobody has the true recording. <a href="/resnet/">ResNet</a> shows the shortcuts inside every block.
      </p>
      <h2>Sources</h2>
      <Credit
        items={[
          { title: 'Lower voice: VOiCES, sample sp0307-ch127535-sg0042', href: 'https://iqtlabs.github.io/voices/', ...by, changes: 'We changed the rate to 8,000 Hz, made it equally loud, cut it, mixed it and separated it again.' },
          { title: 'Higher voice: LibriSpeech, recording 1688-142285-0007', href: 'https://www.openslr.org/12', ...by, changes: 'Changed in the same way.' },
          { title: 'torchaudio’s Conv-TasNet', href: 'https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX.html', licence: 'code under BSD 2-Clause' },
        ]}
      />
    </>
  );
}
