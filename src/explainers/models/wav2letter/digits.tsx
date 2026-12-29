/** Shared by the three models that were trained here on spoken digits: Wav2Letter, DeepSpeech and Conformer. */
import type { ReactNode } from 'react';
import { Card } from '../../net';
import { pct } from '../../ui';
import type { DigitClip, Report } from './data';
import './wl.css';

export const CLIP_NAMES: Record<string, string> = { known: 'Known voice', new: 'New voice', wrong: 'A mistake' };
export const clipTitle = (c: DigitClip) => `Says: ${c.said}. The model wrote: ${c.text}`;
const whole = (n: number) => n.toLocaleString('en');
export const minutes = (s: number) => (s < 90 ? `${s} seconds` : `${Math.round(s / 60)} minutes`);

/** The words that were really said, over the sound. */
export function Said({ clip, w, text }: { clip: DigitClip; w: number; text?: string }) {
  const got = new Set((text ?? clip.text).split(' '));
  return (
    <div className="wl-said" style={{ width: w }} role="img" aria-label={`Really said: ${clip.said}`}>
      {clip.said.split(' ').map((word, i) => (
        <span key={i} data-missed={!got.has(word) || undefined} style={{ left: (clip.spans[i][0] / clip.seconds) * w, width: ((clip.spans[i][1] - clip.spans[i][0]) / clip.seconds) * w }}>
          {word}
        </span>
      ))}
    </div>
  );
}

/** How it was trained and how well it hears new recordings. */
export function LearnCard({ x, y, r, params, name, onClose }: { x: number; y: number; r: Report; params: number; name: string; onClose: () => void }) {
  const W = 500;
  const H = 110;
  const top = Math.log(r.curve[0][1]);
  const low = Math.log(Math.min(...r.curve.map((c) => c[1])));
  const at = (c: [number, number]) => `${((c[0] / r.steps) * W).toFixed(1)} ${(H - ((Math.log(c[1]) - low) / (top - low)) * H).toFixed(1)}`;
  return (
    <Card x={x} y={y} w={540} title="Trained here, on spoken digits" onClose={onClose} foot={`Tested on ${r.takes.count} new strings of ${r.takes.length} digits for each row. A word counts as wrong when it is missing, extra or different.`}>
      <p>
        {name} with {whole(params)} weights learned for {minutes(r.seconds)} on a laptop GPU. It saw {whole(r.steps * r.batch)} strings of one to five digits, put together from {whole(r.train)} recordings of 5 people.
      </p>
      <p className="w2-cap" style={{ marginTop: 8 }}>
        The error (CTC loss) falls from {r.curve[0][1].toFixed(1)} to {r.curve[r.curve.length - 1][1].toFixed(3)}
      </p>
      <svg width={W} height={H + 6} viewBox={`0 -3 ${W} ${H + 6}`} role="img" aria-label="The error during training, going down" className="wl-curve">
        <polyline points={r.curve.map(at).join(' ')} />
      </svg>
      <table className="wl-score">
        <tbody>
          <tr>
            <th scope="row">Known voices, new recordings</th>
            <td>{pct(1 - r.takes.wer)} of words right</td>
          </tr>
          <tr>
            <th scope="row">A voice it never heard</th>
            <td>{pct(1 - r.speaker.wer)} of words right</td>
          </tr>
        </tbody>
      </table>
    </Card>
  );
}

/** The part of each article about the data and the training. */
export function Training({ r, params, extra, clips }: { r: Report; params: number; extra?: ReactNode; clips: DigitClip[] }) {
  const tries = (id: string) => clips.find((c) => c.id === id)!.tries;
  return (
    <>
      <h2>How was it trained?</h2>
      <p>
        There are no ready weights for this model in torchaudio, so we trained it ourselves. It has {whole(params)} weights and learned for{' '}
        {minutes(r.seconds)} on a laptop GPU. The data is the Free Spoken Digit Dataset: 6 people who say the digits zero to nine. We joined single recordings to
        strings of one to five digits, a little faster or slower and with some noise. {extra}
      </p>
      <p>
        We kept two kinds of recordings away from the training. The first is {whole(r.held.takes)} recordings of the 5 voices it knows. The second is one whole person,
        all {whole(r.held.speakerTakes)} recordings. The model gets {pct(1 - r.takes.wer)} of the words right for the known voices and {pct(1 - r.speaker.wer)} for the new voice, on
        strings of {r.takes.length} digits. The three recordings on this page all come from these kept ones. We drew strings by chance and took the first one
        that fits. A string of 5 digits that is fully right came at try {tries('known')} for a known voice and at try {tries('new')} for the new voice.
      </p>
      <p>
        <b>It only knows the ten digit names.</b> Any other word comes out as digits, parts of digits, or nothing. The original model was trained on many hours of
        speech, and this small one says nothing about how good that is.
      </p>
    </>
  );
}

export function DigitCredit() {
  return (
    <p>
      Free Spoken Digit Dataset by Zohar Jackson and others,{' '}
      <a href="https://github.com/Jakobovski/free-spoken-digit-dataset" rel="noreferrer" target="_blank">
        github.com/Jakobovski/free-spoken-digit-dataset
      </a>
      , <a href="https://creativecommons.org/licenses/by-sa/4.0/" rel="noreferrer" target="_blank">CC BY-SA 4.0</a>. We joined single recordings, made them equally loud and added
      very soft noise. The joined sounds here are shared under the same licence.
    </p>
  );
}
