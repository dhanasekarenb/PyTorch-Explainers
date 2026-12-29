import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { num, pct } from '../../ui';
import { Pic, Shown, whole } from '../unet/parts';
import { chance, cost, type Meta, type Round } from './model';

interface Base {
  x: number;
  y: number;
  onClose: () => void;
}

/** Both losses, from the two scores on the board. */
export function LossCard({ x, y, fake, real, made, photo, frozen, onClose }: Base & { fake: number; real: number; made: Float32Array; photo: Float32Array; frozen: boolean }) {
  const [f, r] = [chance(fake), chance(real)];
  return (
    <Card x={x} y={y} w={600} title="Two losses that pull against each other" onClose={onClose} foot={frozen ? 'Here the detective no longer learns, so only the forger’s loss is used.' : 'Each network changes only its own weights. The forger learns through the detective: the detective’s weights tell it which pixels to change.'}>
      <div className="un-row">
        <Shown name={`score ${num(fake, 3)}`} note={`sigmoid = ${num(f, 3)} real`}>
          <Pic data={made} rows={28} cols={28} size={110} scale="gray" limit={1} label="The forgery" />
        </Shown>
        <Shown name={`score ${num(real, 3)}`} note={`sigmoid = ${num(r, 3)} real`}>
          <Pic data={photo} rows={28} cols={28} size={110} scale="gray" limit={1} label="The real picture" />
        </Shown>
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Who</th>
            <th scope="col">What it wants</th>
            <th scope="col">What it costs</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td className="ga-plain" rowSpan={2}>
              Detective
            </td>
            <td className="ga-plain">real picture → 1</td>
            <td>
              −log({num(r, 3)}) = {num(cost(real), 3)}
            </td>
          </tr>
          <tr>
            <td className="ga-plain">forgery → 0</td>
            <td>
              −log(1 − {num(f, 3)}) = {num(cost(-fake), 3)}
            </td>
          </tr>
          <tr data-sum="">
            <td className="ga-plain" colSpan={2}>
              Detective’s loss
            </td>
            <td>{num(cost(real) + cost(-fake), 3)}</td>
          </tr>
          <tr data-sum="">
            <td className="ga-plain">Forger’s loss</td>
            <td className="ga-plain">forgery → 1</td>
            <td>
              −log({num(f, 3)}) = {num(cost(fake), 3)}
            </td>
          </tr>
        </tbody>
      </table>
      <p>If the detective can only guess, both chances are 0.5. Then its loss is 2 × 0.693 = 1.386, and the forger’s loss is 0.693.</p>
    </Card>
  );
}

/** Many forgeries of one round. The last eight are the ones furthest from any training picture. */
export function GalleryCard({ x, y, pictures, chosen, round, onPick, onClose }: Base & { pictures: Float32Array[]; chosen: number; round: Round; onPick: (i: number) => void }) {
  const row = (from: number, to: number) => (
    <div className="ga-many">
      {pictures.slice(from, to).map((p, i) => (
        <button key={i} type="button" aria-label={`Forgery ${from + i + 1}`} aria-pressed={chosen === from + i} onClick={() => onPick(from + i)}>
          <Pic data={p} rows={28} cols={28} size={62} scale="gray" limit={1} label={`Forgery ${from + i + 1}`} />
        </button>
      ))}
    </div>
  );
  return (
    <Card x={x} y={y} w={600} title={`32 forgeries from round ${whole(round.step)}`} onClose={onClose} foot="Click one to put it on the board. The same noises are used in every round.">
      <p>Twenty-four noises, not chosen by hand:</p>
      {row(0, 24)}
      <p>The weakest eight of 1,000. They were furthest from any training picture after the last round:</p>
      {row(24, 32)}
    </Card>
  );
}

/** The detective stops learning after `freeze` rounds and the forger goes on. */
export function FreezeCard({ x, y, pack, pictures, onPut, frozen, onClose }: Base & { pack: Pack<Meta>; pictures: [Float32Array, Float32Array, Float32Array]; frozen: boolean; onPut: (name: string) => void }) {
  const m = pack.meta;
  const f = m.rounds[m.rounds.length - 1];
  const start = m.rounds.find((r) => r.name === `r${m.freeze}`)!;
  const normal = m.rounds.find((r) => r.name === `r${f.step}`)!;
  const cols = [start, normal, f];
  const rows: Array<[string, (r: Round) => string]> = [
    ['Average “real” score of forgeries', (r) => pct(r.fake)],
    ['Forgeries that fool their detective', (r) => pct(r.fooled)],
    ['Distance to the nearest training picture', (r) => num(r.gap, 3)],
    ['Difference between two forgeries', (r) => num(r.variety, 3)],
  ];
  return (
    <Card x={x} y={y} w={660} title="What if the detective stops learning?" onClose={onClose} foot={`Measured in PyTorch on 1,000 forgeries. A forgery fools the detective when it scores above 50%. Distance and difference are squared, per pixel. For real test pictures they are ${num(m.reality.gap, 3)} and ${num(m.reality.variety, 3)}. Each version was trained once.`}>
      <div className="un-row">
        {cols.map((r, i) => (
          <Shown key={r.name} name={['The start', 'Both learn', 'Only the forger learns'][i]} note={`round ${whole(r.step)}`}>
            <Pic data={pictures[i]} rows={28} cols={28} size={112} scale="gray" limit={1} label="A forgery" />
          </Shown>
        ))}
      </div>
      <table className="un-table">
        <thead>
          <tr>
            <th scope="col">Measured</th>
            <th scope="col">Start</th>
            <th scope="col">Both learn</th>
            <th scope="col">Only forger</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, get]) => (
            <tr key={name}>
              <td className="ga-plain">{name}</td>
              {cols.map((r) => (
                <td key={r.name}>{get(r)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        The forger found one pattern that this detective calls real, and now makes it from every noise. It wins, but it no longer makes clothes. The
        detective has to keep learning, or its score stops meaning “looks real”.
      </p>
      <p className="un-act">
        <button type="button" className="xp-btn" onClick={() => onPut(frozen ? normal.name : f.name)}>
          {frozen ? 'Put the normal round back' : 'Put this forger on the board'}
        </button>
      </p>
    </Card>
  );
}
