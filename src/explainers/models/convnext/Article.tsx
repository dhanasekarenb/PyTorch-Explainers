import type { Pack } from '../../engine/pack';
import { Key, pct } from '../../ui';
import type { ModelMeta, PhotoMeta } from './data';
import { PhotoCanvas } from './PhotoCanvas';

const whole = (v: number) => v.toLocaleString('en');

/** What the saved runs of the chosen photo say. */
function Runs({ model, photo }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> }) {
  const { off, all, classes, probs } = photo.meta;
  const { names } = model.meta;
  const kept = (runs: Array<{ best: [number, number] }>) => runs.filter((r) => r.best[0] === classes[0]).length;
  const small = all.k3;
  return (
    <>
      For the chosen photo the answer stays the same in {kept(off.k3)} of 18 runs where one block keeps only the middle 3×3 of its filters, in{' '}
      {kept(off.change)} of 18 runs where one block changes nothing, and in {kept(off.shortcut)} of 18 runs where one block loses its shortcut. With small filters in
      all blocks at once, the answer {small.best[0] === classes[0] ? 'stays' : 'goes from'} {names[classes[0]]}
      {small.best[0] === classes[0] ? ` and its share goes from ${pct(probs[0])} to ${pct(small.best[1])}` : ` to ${names[small.best[0]]}`}.
    </>
  );
}

export function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { sizes, blocks } = model.meta;
  const b = blocks[1];
  const [filter, , widen, narrow] = b.steps;
  return (
    <>
      <h2>What is ConvNeXt?</h2>
      <div className="cx-intro">
        {photo && (
          <div className="cx-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          ConvNeXt is a network that names what is in a picture. Zhuang Liu and colleagues at Facebook AI Research and UC Berkeley presented it in 2022, in a
          paper called “A ConvNet for the 2020s”. At that time Transformers had overtaken filter networks on many picture tasks. The authors
          started from a ResNet and changed it step by step, borrowing choices from Transformers, but never adding attention. The result kept up
          with Transformers of the same size.
        </p>
      </div>
      <h2>What it borrows</h2>
      <p>
        From the outside in: the photo is cut into patches instead of being scanned. Each block does its two jobs apart, first mixing places and
        then mixing maps. The filter that mixes places is large, 7×7 instead of 3×3. The middle of the block is 4 times wider than its ends.
        There is one layer norm and one GELU per block, where a <a href="/resnet/">ResNet-50</a> block has three batch norms and three ReLUs. A{' '}
        <a href="/vit/">Vision Transformer</a> block has the same widening, GELU and narrowing in its second half.
      </p>
      <h2>Why a large filter is affordable</h2>
      <p>
        The 7×7 filter is depthwise: it reads one map only. In block 2 the filters of all {b.maps} maps have {whole(filter)} weights together, with
        their biases. Widening and narrowing have {whole(widen + narrow)}. So making the filters larger costs little. Depthwise filters are also the
        trick behind <a href="/mobilenet-v2/">MobileNet V2</a>.
      </p>
      <h2>What happens when it breaks</h2>
      <p>
        {photo && <Runs model={model} photo={photo} />} These runs show what the trained network relies on. They do not show how good a network with small
        filters would be if it was trained that way from the start.
      </p>
      <h2>Sizes</h2>
      <div className="cx-scroll">
        <table className="cx-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiplications</th>
              <th scope="col">File</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {sizes.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.name}</th>
                <td>{(c.params / 1e6).toFixed(1)} million</td>
                <td>{c.ops.toFixed(1)} billion</td>
                <td>{c.file.toFixed(0)} MB</td>
                <td>{c.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        These numbers are published with torchvision's default weights. “Right first time” is the share of ImageNet validation photos where the best guess
        was correct. The models were trained with different recipes, so the last column does not compare the designs alone.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a block's number to open it wide. Click a picture to see how it was made, and use the buttons in the card to go
        through the steps of the block. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the
        arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" /> and for shares <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's ConvNeXt-Tiny with its ImageNet weights. Your browser calculates the patch layer, the 7×7 filters, the layer norms, GELU,
        the scales and the shortcut sums. Widening, narrowing and shrinking read up to 3,072 numbers for one result, so their maps were saved from
        PyTorch. For one place in every block all numbers were saved, and there you can redo the full sum. Every run of a changed network was done by
        PyTorch too. You can explore these five photos, but not add your own. The model is not always sure or right: for the rocket and the flower its best
        guess is wrong.
      </p>
    </>
  );
}
