import type { Pack } from '../../engine/pack';
import { Key } from '../../ui';
import type { ModelMeta, PhotoMeta } from './data';
import { PhotoCanvas } from './shared/board';
import { whole } from './shared/cards';
import { CURVE_NAMES } from './shared/maths';

export function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { blocks, compare, kept, whole: all } = model.meta;
  const dials = blocks.reduce((t, b) => ({ weights: t.weights + b.cost.dials.weights, mults: t.mults + b.cost.dials.mults }), { weights: 0, mults: 0 });
  return (
    <>
      <h2>What is MobileNet V3?</h2>
      <div className="m3-intro">
        {photo && (
          <div className="m3-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          MobileNet V3 names what is in a picture, and it is made to do that quickly on a phone. Researchers at Google presented it in 2019. It comes
          in two sizes. This page shows the small one.
        </p>
        <p>
          It keeps the block of <a href="#/mobilenet-v2">MobileNet V2</a>: make many maps, filter each one alone, and make them few again. What is
          new is how the parts were chosen. An automatic search that measured speed on phones picked the rough design. A second method then trimmed
          it layer by layer. And the authors changed the slowest parts by hand.
        </p>
      </div>
      <h2>Each block has its own parts</h2>
      <p>In V2 nearly all blocks follow one recipe. In V3 they differ. This is torchvision's real setting:</p>
      <div className="m3-scroll">
        <table className="m3-table">
          <thead>
            <tr>
              <th scope="col">Block</th>
              <th scope="col">Maps</th>
              <th scope="col">Size</th>
              <th scope="col">Filter</th>
              <th scope="col">Curve</th>
              <th scope="col">Dials</th>
              <th scope="col">Shortcut</th>
            </tr>
          </thead>
          <tbody>
            {blocks.map((b, i) => (
              <tr key={i}>
                <th scope="row">{i + 1}</th>
                <td>
                  {b.in} → {b.wide} → {b.out}
                </td>
                <td>
                  {b.side} × {b.side}
                </td>
                <td>
                  {b.kernel}×{b.kernel}
                </td>
                <td>{CURVE_NAMES[b.curve]}</td>
                <td>{b.squeeze ? 'yes' : 'no'}</td>
                <td>{b.shortcut ? 'yes' : 'no'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2>Hard curves</h2>
      <p>
        The smooth curve SiLU, also called Swish, often gives better networks than ReLU. But it needs a sigmoid, and that is slow on a phone.
        Hardswish replaces the sigmoid with a straight line that is cut off at 0 and 1. The authors found that most of the gain comes from the deeper
        layers. There the maps are small, so the curve also costs less. So the first three blocks keep ReLU.
      </p>
      <h2>Dials that are cheap to calculate</h2>
      <p>
        The dials are called squeeze and excitation, or channel attention. All dials of this network together take {whole(dials.mults)} of{' '}
        {(all.mults / 1e6).toFixed(1)} million multiplications. That is {((dials.mults / all.mults) * 100).toFixed(1)}%. But they hold{' '}
        {whole(dials.weights)} of {(all.weights / 1e6).toFixed(1)} million weights, which is {((dials.weights / all.weights) * 100).toFixed(0)}%. So they
        cost little time and quite some memory. Every other step in a block runs at each spot of the map. The dials run once.
      </p>
      <h2>What happens when parts are swapped</h2>
      <p>
        PyTorch ran the trained network again with changed parts, on all five photos. With the smooth curves in a single block, the answer stayed the
        same in {kept.smooth[0]} of {kept.smooth[1]} runs. With ReLU in place of Hardswish in a single block it stayed in {kept.relu[0]} of{' '}
        {kept.relu[1]}, and without the dials of a single block in {kept.open[0]} of {kept.open[1]}. {kept.smooth[2] + kept.relu[2] + kept.open[2] === 0 ? 'When a part was changed everywhere at once, no photo kept its answer.' : `With a change everywhere at once, the answer was kept in ${kept.smooth[2]}, ${kept.relu[2]} and ${kept.open[2]} of 5.`}
      </p>
      <p>
        This does not mean that smooth curves are worse. The network was trained with the hard ones and was not trained again after the swap. The runs
        show that a trained network fits its own parts closely, even where the difference looks small.
      </p>
      <h2>Compared with V2</h2>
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
        Published with torchvision's first set of weights for each model. “Right first time” is the share of ImageNet validation photos where the best
        guess was correct.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a thin block to open it, and click a picture or a dial to see how it was made. The two buttons on the left of
        the table explain the curves and the dials. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network,
        the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for dials <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's MobileNet V3 small with its ImageNet weights. Your browser calculates the first layer, and in every block the
        filters, the dials of the drawn maps and the shortcut sums. The other values and every changed run were saved from PyTorch. So you can explore
        these five photos, but not add your own. Batch norm rescales every sum before it goes on, and the cards show that step too. Ten maps per
        layer are drawn. The real layers have 16 to 576. The model is not always right, and for some photos it is not sure.
      </p>
    </>
  );
}
