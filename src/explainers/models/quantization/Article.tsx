import type { Pack } from '../../engine/pack';
import { Key, num, pct } from '../../ui';
import { sizeOf, toDecimal, type ModelMeta, type PhotoMeta } from './data';
import { PhotoCanvas } from './PhotoCanvas';

const whole = (v: number) => v.toLocaleString('en');
const mb = (bytes: number) => `${(bytes / 2 ** 20).toFixed(1)} MB`;

export function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const { counts, files, grids, offers, names } = model.meta;
  const s = grids.input;
  return (
    <>
      <h2>What is a quantized model?</h2>
      <div className="qt-intro">
        {photo && (
          <div className="qt-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          A network is mostly numbers. Usually each one is a decimal stored in 32 bits. A quantized model stores its numbers in 8 bits, as whole numbers
          with 256 possible values. The design of the network stays the same. The file gets about four times smaller, and phones and other small
          chips can often work faster with whole numbers.
        </p>
      </div>
      <h2>Scale and zero point</h2>
      <p>
        A whole number needs a meaning. The scale says how large one step is, and the zero point says which whole number stands for 0. In the rounded
        photo one step is {num(s.scale, 4)} and the zero point is {s.zero}. So 255 stands for (255 − {s.zero}) × {num(s.scale, 4)} ={' '}
        {num(toDecimal(255, s))}. A wide range means large steps and more rounding. A narrow range means fine steps, but values outside it are cut
        off. Every layer has its own pair of settings.
      </p>
      <h2>Sums without decimals</h2>
      <p>
        A layer multiplies and adds as always. Two 8-bit numbers give a product of at most 16 bits, and many products are collected in 32 bits. At the
        end one multiplication brings the sum to the steps of the next layer, and it is rounded and cut to 8 bits. Batch norm has disappeared: its
        slope and shift were merged into the weights and biases beforehand. ReLU is only a cut at the zero point.
      </p>
      <h2>Before or after training</h2>
      <p>
        There are two ways to get such a model. The simple one is to train with decimals and round afterwards. A few sample photos then show
        how large the values in each layer get. The other way is to pretend to round during training, so the network learns to live with it.
        torchvision made the network on this page in the second way, starting from its older decimal weights.
      </p>
      <h2>Fewer than 8 bits</h2>
      <p>
        The network has {whole(counts.weights)} weights. With 4 bits each, they and the biases would need {mb(sizeOf(counts, 4))} instead of {mb(sizeOf(counts, 8))}.{' '}
        {photo && (
          <>
            For the chosen photo, 4 bits with one scale per layer turn {names[photo.meta.classes[0]]} at {pct(photo.meta.probs[0])} into{' '}
            {names[photo.meta.bits[4].layer.best[0]]} at {pct(photo.meta.bits[4].layer.best[1])}. With one scale per filter it is{' '}
            {names[photo.meta.bits[4].filter.best[0]]} at {pct(photo.meta.bits[4].filter.best[1])}.{' '}
          </>
        )}
        This test only rounds a finished network harder. A network trained for few bits can do better.
      </p>
      <h2>What rounding costs</h2>
      <div className="qt-scroll">
        <table className="qt-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Decimal file</th>
              <th scope="col">8-bit file</th>
              <th scope="col">Right with decimals</th>
              <th scope="col">Right with 8 bits</th>
            </tr>
          </thead>
          <tbody>
            {offers.map((o) => (
              <tr key={o.name}>
                <th scope="row">{o.name}</th>
                <td>{o.from.toFixed(1)} MB</td>
                <td>{o.size.toFixed(1)} MB</td>
                <td>{o.fromTop1.toFixed(1)}%</td>
                <td>{o.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        These are all the picture models torchvision offers with 8-bit weights, with the numbers published there. “Right” is the share of ImageNet validation
        photos where the best guess was correct. The decimal columns are for the weights each 8-bit model was made from. Where there are several versions, the
        default one is shown. The 8-bit file of MobileNet V3 is not smaller because it still holds decimals, which are rounded when the model is loaded. As in
        torchvision, 1 MB is 1,048,576 bytes.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo and a number of bits at the top. Click a closed block, or its number, to open it. Click a picture to see how it was made, and use the
        buttons in the card to go through the steps of the block. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter
        the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for weights <Key scale="weight" /> and for shares <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's <a href="/mobilenet-v2/">MobileNet V2</a> with its published 8-bit weights, run by PyTorch. Your browser redoes the rounding of the photo, the first
        layer, all depthwise filters that are drawn, and the shortcut sums, and gets exactly the same whole numbers. The 1×1 layers read up to 960 maps
        each, so their results were saved. Every answer with fewer bits comes from a real run in PyTorch. The file sizes of {mb(files.decimal)}, {mb(files.eight)}{' '}
        and {mb(files.ours)} were measured on disk; the last one is the decimal file after we rounded it ourselves, using only the five photos here to choose
        the scales. That is far too few for real use. You can explore these five photos, but not add your own. The model is not always right: for the
        rocket and the flower its best guess is wrong.
      </p>
    </>
  );
}
