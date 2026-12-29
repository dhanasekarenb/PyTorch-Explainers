import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { Grid, Key, maxAbs, num, pct } from '../../ui';
import { OffGrid, Strip, TokenPick, plus, small } from '../gpt2/Cards';
import { Mini, range } from '../gpt2/panel';
import { plain } from '../gpt2/text';
import { Pieces, PlayButton, Spectrogram, TimeAxis, Wave, sharedGain, useSounds, type Clip, type Piece, type Picture } from '../tacotron2/sound';
import { STEP, filterAt, gelu, type Look, type Meta, type Run } from './run';

const whole = (n: number) => n.toLocaleString('en');
const sec = (t: number, d = 2) => `${t.toFixed(d)} s`;
const FRAME = 0.01;
/** The words that were not really said are marked. */
export function Heard({ text, truth }: { text: string; truth: string }) {
  const bare = (s: string) => s.toLowerCase().replace(/[^a-z' ]/g, '').split(' ').filter(Boolean);
  const [a, b] = [bare(text), bare(truth)];
  // The longest run of words that both texts share, in order.
  const len = a.map(() => new Array<number>(b.length + 1).fill(0)).concat([new Array<number>(b.length + 1).fill(0)]);
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--) len[i][j] = a[i] === b[j] ? len[i + 1][j + 1] + 1 : Math.max(len[i + 1][j], len[i][j + 1]);
  const good = new Set<number>();
  for (let i = 0, j = 0; i < a.length && j < b.length; ) {
    if (a[i] === b[j]) (good.add(i), i++, j++);
    else if (len[i + 1][j] >= len[i][j + 1]) i++;
    else j++;
  }
  return (
    <>
      {text.split(' ').map((w, i) => (
        <span key={i}>{good.has(i) ? w : <mark>{w}</mark>} </span>
      ))}
    </>
  );
}

function Moment({ frame, frames, onFrame, clip }: { frame: number; frames: number; onFrame: (f: number) => void; clip: Clip }) {
  const t = frame * FRAME;
  return (
    <div className="wh-row">
      <label htmlFor="wh-moment">Moment</label>
      <input id="wh-moment" type="range" min={0} max={frames - 1} value={frame} aria-valuetext={sec(t)} onChange={(ev) => onFrame(Number(ev.target.value))} />
      <b>{sec(t)}</b>
      <PlayButton clip={clip} from={Math.max(0, t - 0.15)} to={t + 0.15} name={`0.3 seconds around ${sec(t)}`} small />
    </div>
  );
}

export function SoundCard({ p, picture, clip, frame, onFrame, onClose }: { p: Pack<Run>; picture: Picture; clip: Clip; frame: number; onFrame: (f: number) => void; onClose: () => void }) {
  const S = p.meta;
  const t = frame * FRAME;
  const column = Float32Array.from({ length: picture.rows }, (_, b) => picture.data[b * picture.cols + frame]);
  const top = column.indexOf(Math.max(...column));
  return (
    <Card x={250} y={96} w={760} title="From the wave to a picture of pitches" onClose={onClose}>
      <Spectrogram picture={picture} w={724} h={100} to={S.seconds} clip={clip} marks={[{ from: t, to: t + FRAME }]} label="Spectrogram with the chosen moment marked" />
      <TimeAxis to={S.seconds} w={724} />
      <Moment frame={frame} frames={S.frames * 2} onFrame={onFrame} clip={clip} />
      <div className="gp-split">
        <div>
          <b>25 thousandths of a second: 400 samples</b>
          <Wave data={clip.sound.channels[0]} rate={clip.sound.rate} from={t - 0.0125} to={t + 0.0125} w={350} h={100} label={`The wave around ${sec(t)}`} />
        </div>
        <div>
          <b>How loud each of 80 pitch bands is</b>
          <svg width={350} height={100} role="img" aria-label={`Loudness of 80 bands. Band ${top + 1} is loudest.`}>
            {range(80).map((b) => (
              <rect key={b} x={b * 4.375} width={3.6} y={98 - column[b] * 96} height={2 + column[b] * 96} fill={b === top ? 'var(--ink)' : 'var(--pos, var(--share))'} />
            ))}
          </svg>
          <p className="gp-small">Low pitch left, high pitch right. Band {top + 1} is loudest here.</p>
        </div>
      </div>
      <p className="nx-card-foot">
        Such a window starts every hundredth of a second. A Fourier transform finds how much of each pitch it holds. The pitches are gathered into 80 bands, narrow for low pitch and wide for
        high pitch, much like our ears. The loudness is a logarithm. Here 0 is the quietest value Whisper keeps and 1 the loudest of this recording.
      </p>
    </Card>
  );
}

export function ConvCard({ model, p, clip, frame, onFrame, onClose }: { model: Pack<Meta>; p: Pack<Run>; clip: Clip; frame: number; onFrame: (f: number) => void; onClose: () => void }) {
  const m = model.meta;
  const F = p.meta.frames * 2;
  const s = filterAt(p, model, frame);
  const after = useMemo(() => p.get('conv1').data.map(gelu), [p]);
  return (
    <Card x={250} y={96} w={760} title={`One filter slides along the sound: filter ${m.unit} of ${m.width}`} onClose={onClose}>
      <Moment frame={frame} frames={F} onFrame={onFrame} clip={clip} />
      <div className="tf-strips">
        <Strip name="3 moments × 80 bands" data={s.see} cols={80} />
        <Strip name="× filter" data={s.weights} cols={80} scale="weight" />
        <Strip name="= multiplied" data={s.by} cols={80} />
      </div>
      <p className="tf-calc">
        all 240 added = {num(s.sum, 3)}, {plus(m.bias, 3)} = {num(s.out, 3)}
        <br />
        GELU: <mark>{num(gelu(s.out), 3)}</mark>
      </p>
      <b>The answers of this filter, all along the recording</b>
      <div className="wh-wide">
        <Grid data={after} rows={1} cols={F} label="Answers of the filter over time" selected={{ row: 0, col: frame }} onSelect={(c) => onFrame(c.col)} />
      </div>
      <Key />
      <p className="nx-card-foot">
        There are {m.width} such filters. The second convolution works the same way on their answers, but moves two moments at a time. So a hundred moments per second become 50, each with
        {' '}{m.width} numbers. Then a fixed pattern of waves is added, which tells the place in time.
      </p>
    </Card>
  );
}

export function EncoderCard({ near, groups, layers, enc, head, onPick, onClose }: { near: (b: number, h: number) => Float32Array; groups: number; layers: number; enc: number; head: number; onPick: (b: number, h: number) => void; onClose: () => void }) {
  const [at, setAt] = useState({ row: Math.floor(groups / 2), col: Math.floor(groups / 2) });
  const data = near(enc, head);
  const v = data[at.row * groups + at.col];
  const span = (g: number) => `${sec(g * 8 * STEP)}`;
  return (
    <Card x={170} y={96} w={900} title="How moments of the sound look at each other" onClose={onClose}>
      <div className="gp-split" style={{ gridTemplateColumns: '580px 1fr' }}>
        <div className="wh-heads">
          <span />
          {range(6).map((h) => (
            <span key={h}>head {h + 1}</span>
          ))}
          {range(layers).map((b) => [
            <span key={`n${b}`}>block {b + 1}</span>,
            ...range(6).map((h) => <Mini key={`${b}-${h}`} share={near(b, h)} rows={groups} cols={groups} upTo={groups} w={78} h={78} x={0} y={0} label={`Encoder block ${b + 1}, head ${h + 1}`} active={b === enc && h === head} onOpen={() => onPick(b, h)} />),
          ])}
        </div>
        <div>
          <b>
            Block {enc + 1}, head {head + 1}
          </b>
          <Grid data={data} rows={groups} cols={groups} scale="share" limit={0.6} label="Shares of the chosen head" selected={at} onSelect={setAt} />
          <p className="tf-calc">
            {span(at.row)} takes
            <br />
            <mark>{pct(v)}</mark>
            <br />
            from {span(at.col)}
          </p>
        </div>
      </div>
      <p className="nx-card-foot">
        Rows look, columns are looked at. Nothing is hidden: the whole recording is there from the start, so a moment may look ahead. Each square joins 8 steps, or 0.16 s. A row can add up to
        less than 100%, because Whisper always gets 30 seconds, and some looks go to the silence it fills up with.
      </p>
    </Card>
  );
}

export function CrossCard({ p, clip, look, block, head, names, at, onAt, onClose }: { p: Pack<Run>; clip: Clip; look: Look; block: number; head: number; names: string[]; at: { row: number; step: number }; onAt: (row: number, step: number) => void; onClose: () => void }) {
  const S = p.meta;
  const N = S.frames;
  const D = look.dim;
  const i = at.row * N + at.step;
  const line = look.share.subarray(at.row * N, (at.row + 1) * N);
  const best = look.scores.subarray(at.row * N, (at.row + 1) * N).reduce((a, v) => Math.max(a, v), -Infinity);
  const peak = line.indexOf(Math.max(...line));
  const query = look.q.slice(at.row * D, (at.row + 1) * D);
  const key = look.k.slice(at.step * D, (at.step + 1) * D);
  const t = at.step * STEP;
  return (
    <Card x={200} y={96} w={840} title={`The text looks at the sound: decoder block ${block + 1}, head ${head + 1}`} onClose={onClose}>
      <div className="wh-row">
        <TokenPick names={names} token={at.row} label="Row" onToken={(r) => onAt(r, look.share.subarray(r * N, (r + 1) * N).reduce((b, v, j, a) => (v > a[b] ? j : b), 0))} />
        <span>
          prepares “<b>{plain(S.names[at.row + 1])}</b>”
        </span>
        <PlayButton clip={clip} from={Math.max(0, t - 0.15)} to={t + 0.17} name={`the sound around ${sec(t)}`}>
          Hear {sec(t)}
        </PlayButton>
      </div>
      <Wave data={clip.sound.channels[0]} rate={clip.sound.rate} w={804} h={52} clip={clip} marks={[{ from: t, to: t + STEP }]} label="The recording with the chosen step marked" />
      <div className="wh-wide" style={{ marginTop: 4 }}>
        <Grid data={line} rows={1} cols={N} scale="share" limit={line[peak]} label={`Share of each step for ${names[at.row]}`} selected={{ row: 0, col: at.step }} onSelect={(c) => onAt(at.row, c.col)} />
      </div>
      <div className="gp-split" style={{ marginTop: 12 }}>
        <div className="tf-strips">
          <Strip name="Query" data={query} />
          <Strip name="Key" data={key} />
          <Strip name="= multiplied" data={query.map((v, j) => v * key[j])} />
        </div>
        <p className="tf-calc">
          {D} pairs added, ÷ √{D} = {num(look.scores[i])}
          <br />
          minus the row’s best ({num(best)}) = {num(look.scores[i] - best)}
          <br />e to that power = {small(Math.exp(look.scores[i] - best))}
          <br />÷ {num(look.total[at.row])} (all 1,500 steps) = <mark>{pct(look.share[i])}</mark>
        </p>
      </div>
      <p className="nx-card-foot">
        The query comes from the text written so far, keys and values from the sound. A step lasts {STEP} s. This row looks most at {sec(peak * STEP)}, with {pct(line[peak])}, and gives{' '}
        {pct(look.late[at.row])} to the silence after the recording.
      </p>
    </Card>
  );
}

export function SumCard({ m, p, block, names, start, onClose }: { m: Meta; p: Pack<Run>; block: number; names: string[]; start: number; onClose: () => void }) {
  const [picked, setPicked] = useState(start);
  const [d, setD] = useState(0);
  const row = Math.min(picked, names.length - 1);
  const T = p.meta.names.length - 1;
  const cut = (n: string) => p.get(n).data.slice((block * T + row) * 16, (block * T + row + 1) * 16);
  const lines: Array<[string, Float32Array]> = [['Comes in', cut('pre')], ['+ look back', cut('self')], ['+ look at the sound', cut('cross')], ['+ MLP', cut('mlp')]];
  const out = lines[0][1].map((_, i) => lines.reduce((a, [, v]) => a + v[i], 0));
  const limit = Math.max(maxAbs(out), ...lines.map(([, v]) => maxAbs(v)));
  return (
    <Card x={480} y={96} w={620} title={`Decoder block ${block + 1}: three parts add to the row`} onClose={onClose}>
      <TokenPick names={names} token={row} label="Row" onToken={setPicked} />
      <div className="tf-strips" style={{ marginTop: 10 }}>
        {[...lines, ['= goes out', out] as [string, Float32Array]].map(([n, a]) => (
          <Strip key={n} name={n} data={a} limit={limit} pick={d} onPick={setD} />
        ))}
        <Key />
      </div>
      <p className="tf-calc">
        square {d + 1}: {num(lines[0][1][d], 3)} {lines.slice(1).map(([, a]) => plus(a[d], 3)).join(' ')} = <mark>{num(out[d], 3)}</mark>
      </p>
      <p className="nx-card-foot">
        Shown are 16 of the {m.width} numbers. The MLP widens each row to {whole(m.wide)} numbers, applies GELU and brings it back. Before each part the row is brought to mean 0 and spread 1.
      </p>
    </Card>
  );
}

export function TimesCard({ m, p, clip, pieces, onClose }: { m: Meta; p: Pack<Run>; clip: Clip; pieces: Piece[]; onClose: () => void }) {
  const [at, setAt] = useState(Math.min(3, pieces.length - 1));
  const s = pieces[at];
  return (
    <Card x={210} y={110} w={860} title="When was each word said?" onClose={onClose}>
      <Wave data={clip.sound.channels[0]} rate={clip.sound.rate} w={824} h={90} clip={clip} marks={[{ from: s.from, to: s.to }]} label="The recording with the chosen word marked" />
      <Pieces pieces={pieces} clip={clip} to={p.meta.seconds} w={824} h={30} picked={at} onPick={setAt} label="Words at their moments. A click plays one" />
      <TimeAxis to={p.meta.seconds} w={824} />
      <p className="tf-calc">
        “{s.text}”: <mark>{sec(s.from)}</mark> to {sec(s.to)}
      </p>
      <p className="nx-card-foot">
        Whisper was not asked for times here. They come from its looks at the sound. OpenAI names {m.marks.length} of the {m.layers * m.heads} heads that follow the speaker best. PyTorch averaged them and
        searched the best way through that only moves forward. The times are good to about a tenth of a second. The first word also holds the silence before it.
      </p>
    </Card>
  );
}

export function NoiseCard({ m, p, clip, onClose }: { m: Meta; p: Pack<Run>; clip: Clip; onClose: () => void }) {
  const S = p.meta;
  const { sounds, failed, retry } = useSounds(S.noise.map((n) => n.file));
  const gain = useMemo(() => sounds && sharedGain([clip.sound, ...sounds]), [sounds, clip]);
  const rows = [{ name: 'as recorded', text: S.text, clip: { ...clip, id: `${S.key}-as`, gain: gain ?? undefined } as Clip | null }, ...S.noise.map((n, i) => ({ name: n.db === 0 ? 'noise as strong as speech' : `speech ${Math.abs(n.db)} dB ${n.db > 0 ? 'above' : 'below'} the noise`, text: n.text, clip: sounds && gain ? { id: n.file, sound: sounds[i], timeline: S.key, gain } : null }))];
  return (
    <Card x={250} y={100} w={800} title="How much noise can it take?" onClose={onClose}>
      {failed && (
        <p>
          The noisy sounds did not load.{' '}
          <button type="button" className="xp-btn" onClick={retry}>
            Try again
          </button>
        </p>
      )}
      <table className="wh-table">
        <thead>
          <tr>
            <th scope="col">Hear</th>
            <th scope="col">Sound</th>
            <th scope="col">Whisper writes</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <td>
                <PlayButton clip={r.clip} name={`the recording, ${r.name}`} small />
              </td>
              <td style={{ width: 170 }}>{r.name}</td>
              <td className="wh-text">
                <Heard text={r.text} truth={S.truth} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="nx-card-foot">
        PyTorch added hiss and ran Whisper again each time. Marked words were not said. It never says “I did not understand”. It goes on writing sentences that sound right. For three seconds of
        pure silence it wrote “{m.quiet.silence}”, and for pure hiss “{m.quiet.hiss}”.
      </p>
    </Card>
  );
}

export function OffCard({ m, p, onClose }: { m: Meta; p: Pack<Run>; onClose: () => void }) {
  const S = p.meta;
  const left = p.get('heads').data;
  const worst = left.indexOf(Math.min(...left));
  const [at, setAt] = useState({ row: Math.floor(worst / m.heads), col: worst % m.heads });
  const i = at.row * m.heads + at.col;
  const data = left.map((v) => v - S.base);
  return (
    <Card x={250} y={110} w={760} title="Switch off one head that looks at the sound" onClose={onClose}>
      <div className="gp-split" style={{ gridTemplateColumns: '270px 1fr' }}>
        <OffGrid data={data} rows={m.layers} cols={m.heads} limit={maxAbs(data)} at={at} onAt={setAt} width={270} label="Change of the mean chance of the right piece, by block and head" />
        <div>
          <b>
            Block {at.row + 1}, head {at.col + 1} off
          </b>
          <p className="tf-calc">
            mean chance of the written pieces:
            <br />
            {pct(S.base)} → <mark>{pct(left[i])}</mark>
          </p>
          <p className="wh-text">
            {S.texts[i] === S.text ? 'It still writes the same text.' : <>Now it writes: “{S.texts[i]}”</>}
          </p>
        </div>
      </div>
      <p className="nx-card-foot">
        For each of the {m.layers * m.heads} heads PyTorch did two runs with its result set to 0. In one the old text was given, to see how likely each piece still is. In the other Whisper wrote
        freely. Most heads can be spared here. A few can not.
      </p>
    </Card>
  );
}
