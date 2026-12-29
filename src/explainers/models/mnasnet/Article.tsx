import type { Pack } from '../../engine/pack';
import { Key } from '../../ui';
import { PhotoCanvas } from '../mobilenet-v3/shared/board';
import { whole } from '../mobilenet-v3/shared/cards';
import { recipes, type ModelMeta, type PhotoMeta } from './data';

export function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { compare, kept, whole: all, blocks } = model.meta;
  return (
    <>
      <h2>What is MNASNet?</h2>
      <div className="m3-intro">
        {photo && (
          <div className="m3-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          MNASNet names what is in a picture, fast enough for a phone. Researchers at Google presented it in 2018. The special thing is not a new
          layer. It is who made the design: a program tried out many networks and kept what worked.
        </p>
        <p>
          The building block comes from <a href="#/mobilenet-v2">MobileNet V2</a>: make many maps, filter each one alone, and make them few again.
          The search decided how to use it in each part of the network.
        </p>
      </div>
      <h2>A search with a stopwatch</h2>
      <p>
        Earlier searches often counted multiplications to guess the speed. But two layers with the same count can take very different times on a real
        device. So this search ran each candidate on a phone and measured it. The score combined how often a network was right with how long it took.
        A network that was a little better but much slower did not win.
      </p>
      <p>
        The search could pick a different recipe for each group: the kind of layer, 3×3 or 5×5 filters, dials or no dials, the kind of shortcut, the
        number of maps and the number of blocks. Within a group all blocks follow the same recipe. That keeps the number of possible networks small
        enough to search.
      </p>
      <h2>What came out</h2>
      <div className="m3-scroll">
        <table className="m3-table">
          <thead>
            <tr>
              <th scope="col">Group</th>
              <th scope="col">Blocks</th>
              <th scope="col">Filter</th>
              <th scope="col">Widens</th>
              <th scope="col">Maps out</th>
              <th scope="col">Size</th>
            </tr>
          </thead>
          <tbody>
            {recipes(model.meta).map((r) => (
              <tr key={r.g}>
                <th scope="row">{r.g + 1}</th>
                <td>{r.repeats}</td>
                <td>
                  {r.kernel}×{r.kernel}
                </td>
                <td>{r.widen ? `${r.widen} times` : 'no'}</td>
                <td>{r.out}</td>
                <td>
                  {r.side} × {r.side}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        {blocks.filter((b) => b.kernel === 5).length} of the {blocks.length} blocks use 5×5 filters, at a time when most hand-made networks used only
        3×3. In this kind of block a larger filter costs little, because the 1×1 layers around it do most of the work.
      </p>
      <h2>Which version is this?</h2>
      <p>
        The paper describes several versions. The best known one, A1, has dials in some groups, also called squeeze and excitation or channel attention.
        Torchvision's version is B1, which has no dials. You can see dials at work in <a href="#/mobilenet-v3">MobileNet V3</a>, whose large version
        started from this search. This page shows the half-width version of B1, with {(all.weights / 1e6).toFixed(1)} million weights and{' '}
        {whole(all.mults / 1e6)} million multiplications.
      </p>
      <h2>What happens when parts are taken out</h2>
      <p>
        PyTorch ran the trained network again with changed parts, on all five photos. With the outer ring of the filters set to 0 in one 5×5 block,
        the answer stayed the same in {kept.ring['5'][0]} of {kept.ring['5'][1]} runs. In a 3×3 block, where only the middle cell is left, it stayed in{' '}
        {kept.ring['3'][0]} of {kept.ring['3'][1]}. Without the shortcut of one block it stayed in {kept.shortcut['3'][0] + kept.shortcut['5'][0]} of{' '}
        {kept.shortcut['3'][1] + kept.shortcut['5'][1]}. Cutting all 5×5 filters at once, or all shortcuts at once, left {kept.ring.all + kept.shortcut.all === 0 ? 'no answer' : 'few answers'}{' '}
        unchanged.
      </p>
      <p>
        So the trained network does use the wide reach and the shortcuts. But it was not trained again after a cut. A network trained with small filters
        from the start could do much better than these runs.
      </p>
      <h2>Sizes</h2>
      <div className="m3-scroll">
        <table className="m3-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiplications</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.link ? <a href={`#/${c.link}`}>{c.name}</a> : c.name}</th>
                <td>{(c.params / 1e6).toFixed(1)} million</td>
                <td>{whole(c.ops * 1000)} million</td>
                <td>{c.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Published with torchvision's first set of weights for each model. The number after MNASNet says how wide it is compared with the design that was
        found. “Right first time” is the share of ImageNet validation photos where the best guess was correct.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a recipe or a thin block to open it, and click a picture to see how it was made. The button “What was searched?”
        and the two buttons beside the bars explain the design. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the
        network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key /> and for filter weights <Key scale="weight" low="negative" high="positive" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's MNASNet 0.5 with its ImageNet weights. Your browser calculates the first layer, all filters of the drawn maps and
        the shortcut sums. The other values and every changed run were saved from PyTorch. So you can explore these five photos, but not add your own.
        The times were measured on one processor core of an ordinary computer, not on a phone, and they change a little from run to run. Before batch
        norm, some sums in this network are large, so the cards show them with fewer digits. Ten maps per layer are drawn, or 8 where there are only 8.
        The real layers have up to 1,280. The model is not always right, and for some photos it is not sure.
      </p>
    </>
  );
}
