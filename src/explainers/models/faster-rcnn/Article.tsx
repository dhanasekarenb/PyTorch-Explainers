import type { Pack } from '../../engine/pack';
import { Key, pct } from '../../ui';
import type { ModelMeta } from './data';

export function Compare({ rows, columns, note }: { rows: ModelMeta['compare']; columns: Array<[string, (r: ModelMeta['compare'][number]) => string]>; note: string }) {
  return (
    <>
      <div className="fr-scroll">
        <table className="fr-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              {columns.map(([c]) => (
                <th key={c} scope="col">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name}>
                <th scope="row">{r.name}</th>
                {columns.map(([c, f]) => (
                  <td key={c}>{f(r)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">{note}</p>
    </>
  );
}

export function Reading({ model, credit }: { model: Pack<ModelMeta>; credit: string }) {
  const { compare, skipped } = model.meta;
  return (
    <>
      <h2>What is Faster R-CNN?</h2>
      <p>
        A network like <a href="/resnet/">ResNet</a> gives one name for a whole photo. Faster R-CNN says what is in the photo and also where: it draws a
        box around each object. Shaoqing Ren and his colleagues at Microsoft Research presented it in 2015. R-CNN stands for regions with
        convolutional neural network features.
      </p>
      <h2>Why it works in two steps</h2>
      <p>
        An object can be anywhere and have any size. Looking closely at every possible box would take far too long. So a small network first
        gives every anchor a quick score: something, or nothing. Only the best regions get the slower look that tells a cup from a bowl.
      </p>
      <p>
        Earlier versions got their regions from a separate program, which took longer than the network itself. The new idea here was that both
        steps read the same maps, so the regions cost almost nothing extra. This is what made it “faster”.
      </p>
      <h2>Why there are so many doubles</h2>
      <p>
        Several anchors lie close to every object, and all of them are allowed to find it. That makes it hard to miss, but the same cup is found
        many times. Removing doubles is a plain rule without weights. It can also go wrong: two objects of one class that really stand close
        together may be taken for one. Lower the overlap limit at the top to make the rule stricter, raise it to let doubles through.
      </p>
      <h2>What it gets wrong</h2>
      <p>
        Set the score limit to 0.05, the default in torchvision, and look at the weak answers. In the coffee photo the spoon is found with a low share, together
        with things that are not there. The flower is called an orange with a high share, because flowers are not in the list of 80 things this
        network was trained on. It can only choose from its list.
        {skipped.length > 0 && (
          <>
            {' '}
            In two other photos of this gallery it is sure of nothing:{' '}
            {skipped.map((s) => (s.best ? `for the ${s.id} the best guess is ${s.best[0]} with ${pct(s.best[1])}` : `for the ${s.id} there is no guess above 5%`)).join(', and ')}.
          </>
        )}
      </p>
      <h2>Small and large versions</h2>
      <Compare
        rows={compare}
        columns={[
          ['Weights', (r) => `${(r.params / 1e6).toFixed(1)} million`],
          ['Multiplications', (r) => `${r.ops.toFixed(1)} billion`],
          ['Box score', (r) => r.box_map.toFixed(1)],
        ]}
        note="As published by torchvision. The box score is the mean average precision on COCO val2017, from 0 to 100: it rises when more objects are found, with the right name and a well-fitting box."
      />
      <p>
        This page shows the smallest one. It reads the photo at only 320 pixels on the short side. That is quick, but small objects become too
        small to see.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo. Point at a box, a crop or a region to see its path. Click it to open the sums, and go through its six steps with the buttons
        in the card. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and
        Enter to open.
      </p>
      <p>
        Colours: <Key />, for shares <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's Faster R-CNN with MobileNet V3 and its COCO weights. The maps of the backbone and the pyramid and the results of the
        two dense layers were saved from PyTorch. Everything after them is calculated in your browser with torchvision's rules: the scores, the
        proposals, the crops, the shares, the boxes and the removal of doubles. The results were compared with PyTorch for all photos and several
        settings of the two limits. Large backbone maps are averaged to a smaller size for drawing.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="/mask-rcnn/">Mask R-CNN</a> adds the shape of each object, <a href="/keypoint-rcnn/">Keypoint R-CNN</a> the joints of each person. For
        detectors that skip the first step, see <a href="/retinanet/">RetinaNet</a> and <a href="/fcos/">FCOS</a>.
      </p>
      <p className="xp-source">Photo: {credit}.</p>
    </>
  );
}
