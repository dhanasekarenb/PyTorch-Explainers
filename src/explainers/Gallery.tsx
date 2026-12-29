import { useMemo, useState } from 'react';
import { ENTRIES, GROUPS, READY } from './catalog';
import { Footer, KindTag } from './ui';

const INVITE: Record<string, string> = {
  resnet: 'The whole of ResNet-50 on one screen. Switch off a shortcut and watch the answer fall apart.',
  vit: 'Draw a digit and follow it through attention to the answer.',
  lstm: 'Type a sentence and follow its memory letter by letter.',
  alexnet: 'Follow a photo through the eight layers that started the boom.',
  densenet: 'See every layer reuse the work of all the layers before it.',
  rnn: 'Type a sentence and watch a simple memory fade.',
  gru: 'Two gates do the work of three. Type and watch them open.',
  transformer: 'Watch the encoder read and the decoder write, one piece at a time.',
  squeezenet: 'Add your own photo and watch each block squeeze its maps down.',
  'mobilenet-v2': 'See how a phone-sized network splits one big filter into cheap steps.',
  'shufflenet-v2': 'Follow the channels as they split, work and shuffle.',
  googlenet: 'Look at one picture through four kinds of filter at once.',
  efficientnet: 'Watch each block turn its own channels up and down.',
  resnext: 'See one block split its work into 32 groups.',
  'wide-resnet': 'Compare a wide block with a narrow one, layer by layer.',
  regnet: 'Watch a whole network grow from one simple rule.',
  'mobilenet-v3': 'See which phone-sized blocks get dials, and how they turn.',
  mnasnet: 'Open a network whose layers were picked by a search.',
  efficientnetv2: 'Find where joined filters beat the cheap ones.',
  vgg: 'Follow a photo through small filters, stacked deep.',
  'inception-v3': 'See big filters swapped for pairs of thin ones.',
  convnext: 'Follow a convolution network that borrows from Transformers.',
  quantization: 'Turn real weights into 8-bit numbers and see what is lost.',
  swin: 'Watch attention stay inside windows, then see the windows move.',
  maxvit: 'Look closely in blocks, then widely across a grid.',
  'faster-rcnn': 'Watch it guess regions first, then name each one.',
  fcos: 'Point at any spot and see the box it draws.',
  retinanet: 'See how hard examples get more attention in training.',
  ssd: 'Find objects at six sizes in one pass.',
  ssdlite: 'The same one-pass idea, small enough for a phone.',
  'mask-rcnn': 'Follow one object from a box to its exact outline.',
  'keypoint-rcnn': 'See how a person becomes 17 joints.',
  fcn: 'Give every pixel a name.',
  deeplabv3: 'Spread a filter out and see how much further it looks.',
  lraspp: 'Name every pixel with very little work.',
  'video-resnet': 'See filters that look across time as well as space.',
  s3d: 'Watch space and time handled in separate steps.',
  mvit: 'Follow tokens as they get fewer and richer.',
  swin3d: 'Move a window through space and time.',
  raft: 'Watch the motion of every pixel get better, step by step.',
  wav2letter: 'Watch filters slide along a sound and spell it.',
  deepspeech: 'Read a sound forwards and backwards at once.',
  wav2vec2: 'Follow raw sound until it turns into letters.',
  hubert: 'See how sounds fall into groups nobody named.',
  conformer: 'See near and far sounds handled in one block.',
  emformer: 'Listen in short pieces with a small memory.',
  rnnt: 'Watch it choose: write a piece, or keep listening.',
  tacotron2: 'Type becomes a picture of sound, step by step.',
  wavernn: 'Build a wave one tiny step at a time.',
  'conv-tasnet': 'Take two voices apart with masks.',
  hdemucs: 'Pull drums, bass and voice out of a song.',
  'squim-objective': 'Add noise and watch the score fall.',
  'squim-subjective': 'Compare a sound with a clean one and guess a rating.',
  gpt2: 'Watch it pick the next piece of a sentence.',
  bert: 'Hide a word and see what it guesses.',
  t5: 'Give it a task in words and follow the answer.',
  llama: 'See what changed since GPT-2.',
  moe: 'See which specialist each letter is sent to.',
  unet: 'Follow the bridges that bring the details back.',
  'stable-diffusion': 'Watch a picture come out of noise.',
  gan: 'Watch the forger get better, round by round.',
  vae: 'Walk across a map where every place is a picture.',
  yolo: 'See every guess before the best ones are kept.',
  clip: 'Match pictures with sentences.',
  whisper: 'Watch it listen and write.',
  sam: 'Point at something and see it cut out.',
  dlrm: 'See how a person and a film become a guess.',
};

export function Gallery() {
  const [find, setFind] = useState('');
  const q = find.trim().toLowerCase();
  const groups = useMemo(
    () =>
      GROUPS.map((g) => ({
        ...g,
        entries: g.entries.filter((x) => !q || `${x.name} ${x.about} ${g.name} ${g.source}`.toLowerCase().includes(q)),
      })).filter((g) => g.entries.length),
    [q],
  );
  return (
    <div className="xp-page">
      <div className="xp-intro">
        <h1>See inside neural networks</h1>
        <p className="xp-lead">
          {READY.length} interactive explainers, from ResNet and LSTM to GPT-2 and Stable Diffusion. Open a real network, step through it and
          see its maths. Every number on these pages comes from a model built with PyTorch.
        </p>
        <p className="xp-source">
          Inspired by <a href="https://poloclub.github.io/cnn-explainer/">CNN Explainer</a> and{' '}
          <a href="https://poloclub.github.io/transformer-explainer/">Transformer Explainer</a> from the Polo Club of Data Science at Georgia
          Tech. This project is not made by them, and it is not connected to them or to PyTorch.
        </p>
      </div>
      <ul className="xp-ready">
        {READY.map((x) => (
          <li key={x.id}>
            <a href={`/${x.id}/`}>
              <img src={`/explainers-data/covers/${x.id}.jpg`} alt="" width="480" height="300" />
              <span className="xp-ready-name">
                {x.name} <KindTag kind={x.kind!} />
              </span>
              <span>{INVITE[x.id] ?? x.about}</span>
            </a>
          </li>
        ))}
      </ul>
      <p className="xp-source">
        <strong>Live</strong> models run in your browser on what you type or draw. <strong>Recorded</strong> models are too big for that, so
        you explore values saved from a real run. <strong>Structure only</strong> means the model was too heavy to run here, so you see how it
        is built, with its real sizes.
      </p>
      <div className="xp-list-head">
        <h2>
          All models <span className="xp-muted">{`${READY.length} of ${ENTRIES.length} ready`}</span>
        </h2>
        <input type="search" value={find} onChange={(ev) => setFind(ev.target.value)} placeholder="Find a model" aria-label="Find a model" />
      </div>
      {groups.length === 0 && <p className="xp-message">No model matches “{find}”.</p>}
      {groups.map((g) => (
        <section key={g.id} className="xp-group" aria-labelledby={`g-${g.id}`}>
          <h3 id={`g-${g.id}`}>
            {g.name} <span className="xp-muted">{g.source}</span>
          </h3>
          <ul>
            {g.entries.map((x) => (
              <li key={x.id}>
                {x.page ? (
                  <a href={`/${x.id}/`}>{x.name}</a>
                ) : (
                  <span className="xp-planned">
                    {x.name} <small>planned</small>
                  </span>
                )}
                <span className="xp-muted">{x.about}</span>
              </li>
            ))}
          </ul>
        </section>
      ))}
      <section className="xp-group xp-questions" aria-labelledby="questions">
        <h2 id="questions">Questions</h2>
        <h3>What is PyTorch Explainers?</h3>
        <p>
          A free website with {READY.length} interactive pages. Each page draws one neural network on one screen. Click a part and you see the
          calculation behind it, with real numbers.
        </p>
        <h3>Is it made by the Polo Club of Data Science?</h3>
        <p>
          No. It is an independent project by one developer, inspired by their CNN Explainer and Transformer Explainer. Those two pages explain
          a small image network and GPT-2. This site uses the same idea for many more models.
        </p>
        <h3>Do I need to install PyTorch?</h3>
        <p>No. Everything opens in the browser, and there is no account. The code is open source under the MIT licence.</p>
        <h3>Where should a beginner start?</h3>
        <p>
          For pictures, start with <a href="/alexnet/">AlexNet</a>, then <a href="/resnet/">ResNet</a>. For text, start with{' '}
          <a href="/rnn/">RNN</a>, then <a href="/lstm/">LSTM</a>, <a href="/transformer/">Transformer</a> and <a href="/gpt2/">GPT-2</a>.
        </p>
      </section>
      <Footer />
    </div>
  );
}
