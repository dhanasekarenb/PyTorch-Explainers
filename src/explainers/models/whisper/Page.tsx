import { useEffect, useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { NetPage, type TourStep } from '../../net';
import { pct, usePack } from '../../ui';
import type { CellAt } from '../transformer/Dots';
import { AttentionCard, NextCard } from '../gpt2/Cards';
import { chances, crop, pieceList, plain } from '../gpt2/text';
import { Credit, PlayButton, makeSound, Volume, useSounds, useStopOn, type Clip, type Piece, type Picture, type Sound } from '../tacotron2/sound';
import { Net, type Zoom } from './Net';
import { ConvCard, CrossCard, EncoderCard, Heard, NoiseCard, OffCard, SoundCard, SumCard, TimesCard } from './cards';
import { STEP, backs, looks, scoresAt, type Meta, type Run } from './run';
import './wh.css';

const whole = (n: number) => n.toLocaleString('en');
/** The decoder head that is open first: [block, head]. */
const HEAD: [number, number] = [2, 0];
const FIRST = 3;

export default function Page() {
  const { pack, gate } = usePack<Meta>('whisper/model');
  return pack ? <Loader model={pack} /> : <div className="xp-page">{gate}</div>;
}
function Loader({ model }: { model: Pack<Meta> }) {
  const [r, setR] = useState(0);
  const [last, setLast] = useState<{ p: Pack<Run>; sound: Sound } | null>(null);
  const key = model.meta.runs[r].key;
  const { pack, gate } = usePack<Run>(`whisper/${key}`);
  const { sounds, failed, retry } = useSounds([`whisper/${key}.wav`]);
  useEffect(() => {
    if (pack && sounds) setLast({ p: pack, sound: sounds[0] });
  }, [pack, sounds]);
  // The prerender step only needs the words, so silence will do.
  if (import.meta.env.SSR && pack) return <Explainer model={model} p={pack} sound={makeSound([new Float32Array(1)], 16000)} r={r} onRun={setR} />;
  if (failed)
    return (
      <div className="xp-page">
        <p>The recording did not load.</p>
        <button type="button" className="xp-btn" onClick={retry}>
          Try again
        </button>
      </div>
    );
  return last ? <Explainer model={model} p={last.p} sound={last.sound} r={r} onRun={setR} /> : <div className="xp-page">{gate}</div>;
}

const TOUR: Array<TourStep & { zoom: Zoom; at?: number; focus?: 'sound' | 'encoder' | 'cross' | 'next'; enc?: [number, number]; dec?: [number, number] }> = [
  { zoom: null, focus: 'sound', left: true, title: 'From sound to text', text: 'Whisper listens to a recording and writes down what was said. The sound goes in at the top. The words come out at the bottom. Press Play to hear it.' },
  { zoom: 'sound', left: true, title: 'A picture of the sound', text: 'Every hundredth of a second Whisper measures how loud 80 pitch bands are. Time runs to the right, pitch runs up. Deeper blue is louder.' },
  { zoom: 'conv', left: true, title: 'Two convolutions', text: 'Small filters slide along this picture, as in an image network. The second one moves two moments at a time. What remains is one row of 384 numbers for every 0.02 seconds.' },
  { zoom: null, focus: 'encoder', enc: [0, 4], left: true, title: 'The moments look around', text: 'In four encoder blocks every moment collects from others. The dark diagonal of this head means: look at what is right beside you.' },
  { zoom: 'encoder', focus: 'encoder', enc: [1, 4], left: true, title: 'Near and far', text: 'Other heads look far away. Head 5 of block 2 keeps only about an eighth of its looks nearby. The others spread over the recording and the silence behind it.' },
  { zoom: null, title: 'Now the text looks at the sound', text: 'The lower half writes. Each row is a piece of text, and it looks up into the sound. See how the dark spots walk to the right: the words follow the speaker.' },
  { zoom: 'cross', left: true, title: 'Find “curiosity”', text: 'The row of “that” prepares the next word. This head looks at 1.02 seconds, with 32%. Press Hear: this is where “curiosity” begins.' },
  { zoom: 'self', title: 'It also reads its own text', text: 'Before it listens, each row looks back at what is written. So Whisper is a language model too. It knows which words often follow each other.' },
  { zoom: 'next', focus: 'next', left: true, title: 'Choose the next piece', text: '“curiosity” gets 98% of the chance. It is written down, and the lower half starts again with one more row. The sound has to be encoded only once.' },
  { zoom: 'times', at: 10, focus: 'sound', left: true, title: 'When was each word said?', text: 'The looks show when each word was said, although Whisper was not asked for it. Click on a word to hear only that word.' },
  { zoom: 'noise', at: 10, focus: 'sound', left: true, title: 'Add noise', text: 'With a lot of noise Whisper does not fall silent. It writes a fluent sentence that nobody said. That is a real danger when people trust the text.' },
  { zoom: 'off', at: 10, left: true, title: 'Switch off one head', text: 'Most heads can be spared. Without head 3 of block 2, the text ends after “curiosity”. This head was one that follows the speaker.' },
];

function Explainer({ model, p, sound, r, onRun }: { model: Pack<Meta>; p: Pack<Run>; sound: Sound; r: number; onRun: (r: number) => void }) {
  const m = model.meta;
  const S = p.meta;
  const N = S.frames;
  const slots = S.names.length - 1;
  const last = S.steps.length - 1;
  const [step, setAt] = useState(FIRST);
  // While another recording loads, the old one stays on the page.
  const at = Math.min(step, last);
  const [enc, setEnc] = useState<[number, number]>([0, 0]);
  const [dec, setDec] = useState<[number, number]>(HEAD);
  const [selfHead, setSelfHead] = useState(0);
  const [zoom, setZoom] = useState<Zoom>(null);
  const [focus, setFocus] = useState<'sound' | 'encoder' | 'cross' | 'next'>('cross');
  const [picked, setPicked] = useState<{ row: number; step: number } | null>(null);
  const [pair, setPair] = useState<CellAt | null>(null);
  const [frame, setFrame] = useState(140);
  const [playing, setPlaying] = useState(false);
  useStopOn(`${zoom} ${S.key}`);

  const clip = useMemo<Clip>(() => ({ id: S.key, sound }), [S, sound]);
  const picture = useMemo<Picture>(() => {
    const { data, shape } = p.get('mel');
    const cols = N * 2;
    return { rows: shape[0], cols, data: Float32Array.from({ length: shape[0] * cols }, (_, i) => Math.max(0, Math.min(1, (data[Math.floor(i / cols) * shape[1] + (i % cols)] - S.top + 2) / 2))) };
  }, [p, N, S]);
  const all = useMemo(() => looks(p, m), [p, m]);
  const back = useMemo(() => backs(p, m), [p, m]);
  const near = useMemo(() => {
    const { data, shape } = p.get('near');
    const n = shape[2] * shape[3];
    const list = Array.from({ length: shape[0] * shape[1] }, (_, i) => data.subarray(i * n, (i + 1) * n));
    return (b: number, h: number) => list[b * shape[1] + h];
  }, [p]);
  const names = useMemo(() => S.names.map(plain), [S]);
  const t = S.start + at;
  const now = names.slice(0, t);
  const look = all[dec[0]][dec[1]];
  const peak = (row: number) => {
    const line = look.share.subarray(row * N, (row + 1) * N);
    return line.reduce((b, v, i) => (v > line[b] ? i : b), 0);
  };
  const place = picked && picked.row < t ? picked : { row: t - 1, step: peak(t - 1) };
  const pieces = useMemo<Piece[]>(() => S.first.slice(0, -1).map((f, i) => ({ text: names[S.start + i], from: f * STEP, to: Math.min(S.seconds, S.first[i + 1] * STEP), share: S.steps[i].soft[0] })).filter((x) => x.to > x.from), [S, names]);
  const scores = useMemo(() => scoresAt(p, at), [p, at]);
  const { p: chance, rest } = chances(scores, 1);
  const st = S.steps[at];
  const self = back[dec[0]][selfHead];
  const cut = useMemo(() => ({ ...self, rows: t, cols: t, scores: crop(self.scores, slots, t, t), share: crop(self.share, slots, t, t) }), [self, t, slots]);
  const seen: CellAt = pair && pair.q < t && pair.k < t ? pair : { q: t - 1, k: t - 1 };

  useEffect(() => {
    if (!playing) return;
    if (at >= last) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(() => (setPicked(null), setAt(at + 1)), 900);
    return () => clearTimeout(id);
  }, [playing, at, last]);
  const close = () => setZoom(null);
  const go = (i: number) => {
    setPlaying(false);
    setPicked(null);
    setPair(null);
    setAt(i);
  };
  const choose = (i: number) => {
    onRun(i);
    go(FIRST);
    setFrame(140);
    close();
  };
  const toggle = (z: Zoom) => setZoom(zoom === z ? null : z);

  return (
    <NetPage
      title="Whisper Explainer"
      tagline="Listens to speech and writes it down"
      kind="recorded"
      tour={TOUR}
      onTour={(i) => {
        const s = i === null ? null : TOUR[i];
        if (!s) {
          setPlaying(false);
          close();
          return;
        }
        if (r) onRun(0);
        go(s.at ?? FIRST);
        setEnc(s.enc ?? [0, 0]);
        setDec(s.dec ?? HEAD);
        setFocus(s.focus ?? 'cross');
        setZoom(s.zoom);
      }}
      controls={
        <>
          <label className="gp-select">
            <select aria-label="Recording" value={r} onChange={(ev) => choose(Number(ev.target.value))}>
              {m.runs.map((x, i) => (
                <option key={i} value={i}>
                  {x.text}
                </option>
              ))}
            </select>
          </label>
          <span className="xp-player">
            <button type="button" className="xp-btn" disabled={at === 0} onClick={() => go(at - 1)}>
              Back
            </button>
            <button
              type="button"
              className="xp-btn"
              onClick={() => {
                if (!playing && at >= last) go(0);
                setPlaying(!playing);
              }}
            >
              {playing ? 'Pause' : 'Write'}
            </button>
            <button type="button" className="xp-btn" disabled={at >= last} onClick={() => go(at + 1)}>
              Next
            </button>
          </span>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'times'} onClick={() => toggle('times')}>
            When?
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'noise'} onClick={() => toggle('noise')}>
            Add noise
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'off'} onClick={() => toggle('off')}>
            Switch off a head
          </button>
          <Volume />
        </>
      }
      article={<Article m={m} />}
    >
      <Net
        p={p}
        clip={clip}
        picture={picture}
        layers={m.layers}
        names={now}
        slots={slots}
        looks={all}
        back={self.share}
        near={near}
        enc={enc[0]}
        encHead={enc[1]}
        dec={dec[0]}
        head={dec[1]}
        selfHead={selfHead}
        moment={place.step}
        zoom={zoom}
        focus={focus}
        answers={st.names.map((name, i) => ({ name: plain(name), p: chance[i], chosen: i === 0 }))}
        rest={`all ${whole(m.vocab - 10)} others: ${pct(rest + chance.slice(10).reduce((a, b) => a + b, 0))}`}
        pieces={pieces.slice(0, at)}
        side={
          <>
            <PlayButton clip={clip} name="the recording">
              Play the recording
            </PlayButton>
            <p>
              <b>Whisper writes</b>
              {at ? <Heard text={now.slice(S.start).join(' ').replace(/ ([.,])/g, '$1')} truth={S.truth} /> : '…'}
            </p>
            {at >= last && (
              <p>
                <b>Really said</b>
                {S.truth}.
              </p>
            )}
            <p className="gp-small">Next: “{names[t]}”. The row “{names[t - 1]}” looks for it in the sound.</p>
          </>
        }
        onEnc={(b, h) => (setEnc([b, h]), setFocus('encoder'))}
        onDec={(b, h) => (setDec([b, h]), setPicked(null), setFocus('cross'))}
        onZoom={setZoom}
        onMoment={(row, step) => (setPicked({ row, step }), setZoom('cross'))}
        onRow={(row) => (setPicked({ row, step: peak(row) }), setZoom('cross'))}
      >
        {zoom === 'sound' && <SoundCard p={p} picture={picture} clip={clip} frame={frame} onFrame={setFrame} onClose={close} />}
        {zoom === 'conv' && <ConvCard model={model} p={p} clip={clip} frame={frame} onFrame={setFrame} onClose={close} />}
        {zoom === 'encoder' && <EncoderCard near={near} groups={S.groups} layers={m.layers} enc={enc[0]} head={enc[1]} onPick={(b, h) => setEnc([b, h])} onClose={close} />}
        {zoom === 'cross' && <CrossCard p={p} clip={clip} look={look} block={dec[0]} head={dec[1]} names={now} at={place} onAt={(row, step) => setPicked({ row, step })} onClose={close} />}
        {zoom === 'self' && (
          <AttentionCard
            x={150}
            y={96}
            title={`Look back at the text: masked self-attention, block ${dec[0] + 1}, head ${selfHead + 1}`}
            head={cut}
            masked
            rowNames={now}
            colNames={now}
            pair={seen}
            onPair={setPair}
            onClose={close}
            sweepKey={`${S.key}-${dec[0]}-${selfHead}`}
            foot={
              <span className="wh-row" style={{ margin: 0 }}>
                Head
                {Array.from({ length: m.heads }, (_, h) => (
                  <button key={h} type="button" className="xp-btn" aria-pressed={h === selfHead} aria-label={`Head ${h + 1}`} onClick={() => setSelfHead(h)}>
                    {h + 1}
                  </button>
                ))}
                This half works as in GPT-2: a row sees only what is already written.
              </span>
            }
          />
        )}
        {zoom === 'sum' && <SumCard m={m} p={p} block={dec[0]} names={now} start={t - 1} onClose={close} />}
        {zoom === 'next' && (
          <NextCard
            x={560}
            y={96}
            key={at}
            scores={scores}
            temperature={1}
            k={Infinity}
            vocab={m.vocab}
            rowName={`Row of “${names[t - 1]}”`}
            row={p.get('final').data.slice(at * m.width, (at + 1) * m.width)}
            list={(i) => pieceList(p, p.get('which').data[at * 6 + i])}
            foot="Whisper compares the row with one learned list for each piece. The best one is written, and the decoder runs again with one more row. It stops when the end sign is best."
            onClose={close}
          />
        )}
        {zoom === 'times' && <TimesCard key={S.key} m={m} p={p} clip={clip} pieces={pieces} onClose={close} />}
        {zoom === 'noise' && <NoiseCard m={m} p={p} clip={clip} onClose={close} />}
        {zoom === 'off' && <OffCard key={S.key} m={m} p={p} onClose={close} />}
      </Net>
    </NetPage>
  );
}

function Article({ m }: { m: Meta }) {
  return (
    <>
      <h2>What is Whisper?</h2>
      <p>
        Whisper turns speech into text. OpenAI published it in 2022. It learned from 680,000 hours of sound with text from the internet, in many languages. It is a{' '}
        <a href="/transformer/">Transformer</a> with both halves: one listens, the other writes.
      </p>
      <h2>Always 30 seconds</h2>
      <p>
        Whisper hears sound in pieces of exactly 30 seconds. Shorter recordings are filled up with silence. The page shows only the part with sound, but the network also saw the silence behind
        it, and a part of its looks goes there.
      </p>
      <h2>Four signs before the first word</h2>
      <p>
        The text begins with signs that are not words: start, the language, the task, and whether to write times. Here they say English, write down, no times. With other signs the same network
        translates into English.
      </p>
      <h2>What is real on this page</h2>
      <p>
        This is Whisper tiny, the smallest of the family, with its published weights. PyTorch ran it on two recordings and always took the best piece. Your browser rebuilds the looks of all{' '}
        {m.layers * m.heads} heads that connect text and sound from the saved queries and keys. The pictures of the encoder show 24 of its {m.width} numbers, each brought to the same spread.
      </p>
      <div className="tf-scroll">
        <table className="tf-table">
          <tbody>
            {(
              [
                ['Encoder blocks', m.layers],
                ['Decoder blocks', m.layers],
                ['Heads in each attention', m.heads],
                ['Numbers per row', m.width],
                ['Pitch bands', m.bands],
                ['Steps for 30 seconds', whole(1500)],
                ['Pieces it knows', whole(m.vocab)],
                ['Learned numbers in the piece lists', whole(m.tableParams)],
                ['Learned numbers in the two convolutions', whole(m.convParams)],
                ['Learned numbers in total', whole(m.params)],
              ] as const
            ).map(([a, b]) => (
              <tr key={a}>
                <th scope="row">{a}</th>
                <td>{b}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>Counted from the model itself, run with PyTorch {m.torch.split('+')[0]} and the Hugging Face transformers library.</p>
      <h2>Where it goes wrong</h2>
      <p>
        In the second recording it writes “how much shock there was” where the speaker says “how much shocked I was”. Its version is more common English. The decoder is also a language model, and
        it likes what is usual. The larger Whispers make fewer mistakes.
      </p>
      <h2>The recordings</h2>
      <Credit
        items={[
          { title: 'VOiCES corpus, speaker 307, chapter 127535', href: 'https://iqtlabs.github.io/voices/', licence: 'CC BY 4.0', licenceHref: 'https://creativecommons.org/licenses/by/4.0/', changes: 'We added noise for the experiment.' },
          { title: 'LibriSpeech, 1688-142285-0007', href: 'https://www.openslr.org/12', licence: 'CC BY 4.0', licenceHref: 'https://creativecommons.org/licenses/by/4.0/', changes: 'Stored with 16 bits. We added noise for the experiment.' },
        ]}
      />
      <h2>Go on from here</h2>
      <p>
        <a href="/t5/">T5</a> has the same two halves, but reads text. <a href="/tacotron2/">Tacotron 2</a> goes the other way, from text to speech.
      </p>
    </>
  );
}
