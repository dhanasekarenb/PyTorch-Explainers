import { SpeechCredit } from '../wav2vec2/Article';
import { keptOverall, type Meta } from './data';

const whole = (n: number) => n.toLocaleString('en');
export function Article({ meta: m }: { meta: Meta }) {
  const k = keptOverall(m);
  return (
    <>
      <h2>What is HuBERT?</h2>
      <p>
        HuBERT learns from recordings without any text. It does not write words. For every 20 ms of sound it gives 768 numbers that describe
        what is heard there. Such numbers are called features. Other models can build on them, for example to write text or to tell speakers
        apart.
      </p>
      <h2>Learning by guessing sound groups</h2>
      <p>
        Nobody tells HuBERT which sounds exist. So it makes its own answers first. All moments of all recordings are sorted into groups of
        moments that are alike, and every group gets a number. Then parts of a recording are hidden, and the model must guess the group numbers
        there from the sound around them.
      </p>
      <p>
        The first groups come from simple measurements of pitch and loudness. After training, the model itself describes sound better than
        that. So its own features are grouped again, and the training starts over with these better answers.
      </p>
      <h2>How is it different from Wav2Vec2?</h2>
      <p>
        The layers are the same: seven convolutions and 12 Transformer blocks. The game is different. <a href="#/wav2vec2">Wav2Vec2</a> has to
        pick the right piece out of several and learns its set of pieces along the way. HuBERT gets fixed answers that were made before the
        training, so its task is a plain choice from a list.
      </p>
      <h2>What is real on this page?</h2>
      <p>
        This is torchaudio’s <code>HUBERT_BASE</code>, trained on 960 hours of LibriSpeech without text. We ran it in PyTorch {m.torch}. Every
        strip and every likeness comes from that run.
      </p>
      <p>
        <strong>The {m.groups} groups were made here</strong>, from only the two recordings on this page, with the features after block{' '}
        {m.layer}. They show the idea. The authors used far more sound and many more groups. Their group list is not in the file of the model.
      </p>
      <p>
        The small letters under the sound were read by the model of the Wav2Vec2 page. HuBERT never saw them. They help you compare groups with
        letters.
      </p>
      <h2>The experiment</h2>
      <p>
        We silenced 0.2 seconds at {m.clips.length * m.hide.runs[m.clips[0].id].length} places and ran the whole model again each time. Of ten
        hidden moments, {k.kept.toFixed(1)} kept their group on average. A blind guess by group size would get {k.blind.toFixed(1)}. So the
        sound around a gap helps, but only a little. This test is harder than the real training, where a special sign marks the hidden parts.
        That sign is not in the file either.
      </p>
      <h2>How big is it?</h2>
      <p>
        The model has {whole(m.params)} learned numbers, {whole(m.frontParams)} of them in the convolutions. A recording of 3.4 seconds becomes{' '}
        {m.group.length / 2} steps with 768 numbers each.
      </p>
      <h2>What it cannot do</h2>
      <p>
        It gives no letters, words or meanings. A group is not a letter either: one group can hold several sounds, and one sound can fall into
        several groups. To get text, a last layer has to be added and trained with written examples.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="#/wav2vec2">Wav2Vec2</a> shows the same layers with a letter layer on top. <a href="#/transformer">Transformer</a> explains
        attention, which every block uses. <a href="#/rnnt">RNN-T</a> and <a href="#/emformer">Emformer</a> write text while you speak.
      </p>
      <h2>Recordings</h2>
      <SpeechCredit />
    </>
  );
}
