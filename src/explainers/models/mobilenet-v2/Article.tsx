import type { Pack } from '../../engine/pack';
import { Key } from '../../ui';
import { withNormal, type ModelMeta, type PhotoMeta } from './data';
import { PhotoCanvas } from './PhotoCanvas';

const whole = (v: number) => v.toLocaleString('en');

/** How often the answer survives, counted from the saved runs of the chosen photo. */
function Survives({ model, photo }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> }) {
  const { off, classes } = photo.meta;
  const { blocks } = model.meta;
  const kept = (runs: Array<{ best: [number, number] } | null>) => runs.filter((r) => r?.best[0] === classes[0]).length;
  return (
    <>
      For the chosen photo the answer stays the same in {kept(off.change)} of 10 runs without a change, but in {kept(off.shortcut)} of 10 runs without a
      shortcut. With a ReLU6 after the narrow layer it stays the same in {kept(off.relu.filter((_, i) => !blocks[i].shortcut))} of the 7 blocks that have no shortcut.
    </>
  );
}

export function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { compare, blocks, whole: total } = model.meta;
  const b = blocks[2];
  const [mobile, res] = compare;
  return (
    <>
      <h2>What is MobileNet V2?</h2>
      <div className="mb-intro">
        {photo && (
          <div className="mb-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          MobileNet V2 is a network that names what is in a picture, made small enough for phones. Mark Sandler and his colleagues at Google presented
          it in 2018. It is built from 17 blocks of the same kind. Each block takes a few maps, widens them to many, filters each one alone, and
          narrows them to a few again. Only the first block skips the widening. Just the few maps travel from block to block.
        </p>
      </div>
      <h2>Why depthwise filters are cheap</h2>
      <p>
        A normal 3×3 filter reads every map that comes in. In block 3 the middle has {b.wide} maps, so one normal filter needs {b.wide} × 9 ={' '}
        {whole(b.wide * 9)} weights, and {b.wide} of them need {whole(b.cost.normal.weights)}. A depthwise filter reads one map and needs 9 weights, so all{' '}
        {b.wide} need {whole(b.cost.steps[1].weights)}.
      </p>
      <p>
        The price is that a depthwise filter cannot mix maps. The two 1×1 layers around it do that job. They mix maps but look at one spot only.
        All three together have {whole(b.cost.block.weights)} weights. The same block with normal filters in the middle would have{' '}
        {whole(withNormal(b, 'weights'))}. If all 17 blocks were changed like this, the network would need {(total.normal.mults / 1e9).toFixed(1)} billion
        multiplications for one photo instead of {(total.real.mults / 1e9).toFixed(1)} billion.
      </p>
      <h2>Why it is called inverted</h2>
      <p>
        A block of <a href="/resnet/">ResNet-50</a> goes wide, thin, wide, and its shortcut joins the wide ends. MobileNet V2 turns this around: thin,
        wide, thin, with the shortcut between the thin ends. So the maps that have to be kept in memory for the shortcut are few. A block has a
        shortcut only if its maps keep their size and their number, which is true for 10 of the 17 blocks.
      </p>
      <h2>Why the narrow layer has no activation</h2>
      <p>
        ReLU6 sets everything below 0 to 0, and that cannot be undone. In a wide layer this does little harm, because other maps often still hold
        what was cut. In a thin layer there are few other maps. So the last step of each block only adds up, with no cut after it. The authors call
        this a linear bottleneck.
      </p>
      <h2>What happens when it breaks</h2>
      <p>
        {photo && <Survives model={model} photo={photo} />} These runs show what the trained network relies on. They do not show how good a network would be if
        it was trained that way from the start.
      </p>
      <h2>Next to ResNet-50</h2>
      <div className="mb-scroll">
        <table className="mb-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiplications</th>
              <th scope="col">Right first time</th>
              <th scope="col">With older weights</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.name}</th>
                <td>{(c.params / 1e6).toFixed(1)} million</td>
                <td>{c.ops.toFixed(1)} billion</td>
                <td>{c.top1.toFixed(1)}%</td>
                <td>{c.first.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        ResNet-50 is right more often, but it has {(res.params / mobile.params).toFixed(0)} times the weights and needs {(res.ops / mobile.ops).toFixed(0)} times the
        multiplications.
      </p>
      <p className="xp-source">
        “Right first time” is the share of ImageNet validation photos where the best guess was correct, as published with torchvision's default
        weights, which are also the ones on this page. “With older weights” is the same for torchvision's older set of weights.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a closed block, or its number, to open it. Click a picture to see how it was made, and use the buttons in the
        card to go through the steps of the block. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network,
        the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" /> and for shares <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's MobileNet V2 with its ImageNet weights. Your browser calculates the first layer, all depthwise filters that are
        drawn, and the shortcut sums. The 1×1 layers read up to 960 maps each, so their results were saved from PyTorch, and so was every run of a broken
        network. You can explore these five photos, but not add your own. The model is not always sure or right: for the rocket and the flower its
        best guess is wrong.
      </p>
    </>
  );
}
