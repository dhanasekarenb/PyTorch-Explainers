import type { Pack } from '../../engine/pack';
import { Key } from '../../ui';
import { PhotoIntro, whole, type PhotoInfo } from '../ssd/parts';
import type { RetinaMeta } from './data';

export function Reading({ model, info }: { model: Pack<RetinaMeta>; info: PhotoInfo }) {
  const { published, sizes, limits } = model.meta;
  const levels = ['ResNet stage 2, and from above', 'ResNet stage 3, and from above', 'ResNet stage 4', 'map size 3', 'map size 4'];
  const rows: Array<[string, string]> = [
    ['RetinaNet', 'RetinaNet'],
    ['SSD', 'SSD300'],
    ['SSDlite', 'SSDlite'],
  ];
  return (
    <>
      <h2>What is RetinaNet?</h2>
      <PhotoIntro info={info}>
        <p>
          RetinaNet finds things in a photo and draws a box around each one. It was presented in 2017. Like <a href="/ssd/">SSD</a> it takes only one
          look, while networks such as <a href="/faster-rcnn/">Faster R-CNN</a> first pick promising places and then look again. One-look networks were
          fast but less exact. RetinaNet showed that a big part of the gap came from training.
        </p>
      </PhotoIntro>
      <h2>A pyramid where every map knows a lot</h2>
      <p>
        Inside a <a href="/resnet/">ResNet</a>, fine maps come early and know little about what they show. Coarse maps come late and know much more. A
        feature pyramid sends the late knowledge back: the coarse map is made twice as big and added to the finer one. Then the finer one is sent on in
        the same way.
      </p>
      <div className="sd-scroll">
        <table className="sd-table">
          <thead>
            <tr>
              <th scope="col">Map size</th>
              <th scope="col">Made from</th>
              <th scope="col">Its square preset boxes, in pixels</th>
            </tr>
          </thead>
          <tbody>
            {levels.map((from, k) => (
              <tr key={from}>
                <th scope="row">{k + 1}</th>
                <td>{from}</td>
                <td>{sizes[k].map((v) => `${v} × ${v}`).join(', ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>Each size also comes lying and standing, so every cell has nine preset boxes. Pixels are those of the picture the network reads.</p>
      <h2>Why most answers should not count</h2>
      <p>
        In training, every box is asked about every class. A photo has a few things in it and more than a hundred thousand boxes, so nearly all right
        answers are “no”, and nearly all of them are easy. The plain loss of one easy answer is tiny, but the sum of millions is not. It drowns the few
        answers that still teach something.
      </p>
      <p>
        Focal loss multiplies each loss by (1 − p) to the power of gamma. Here p is the share the network gives to the right answer. If p is close to
        100%, almost nothing is left. If p is small, the loss hardly changes. With gamma 0 it is the plain loss. The authors chose gamma 2, and so does
        torchvision.
      </p>
      <h2>Beside the other one-look networks</h2>
      <div className="sd-scroll">
        <table className="sd-table">
          <thead>
            <tr>
              <th scope="col">Network</th>
              <th scope="col">Box mAP on COCO</th>
              <th scope="col">Weights</th>
              <th scope="col">Billion multiplications</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, key]) => (
              <tr key={key}>
                <th scope="row">{name}</th>
                <td>{published[key].map}</td>
                <td>{(published[key].params / 1e6).toFixed(1)} million</td>
                <td>{published[key].ops.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Published by torchvision with the weights. Box mAP goes from 0 to 100. RetinaNet also reads much bigger pictures than the other two, so not all
        of the difference comes from the pyramid and the loss. <a href="/fcos/">FCOS</a> goes on from here and drops the preset boxes.
      </p>
      <h2>What the experiment shows</h2>
      <p>
        With the way down cut, map sizes 1 and 2 only get what their own ResNet stage knows. Small things are found on these maps, so small things
        suffer most. The filters behind them were trained with the full pyramid. So this shows what the finished network relies on, not how good a
        network would be that was trained without it.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo and move the two limits at the top. Click the pyramid to see two maps being added. Click the box at the bottom right to try the
        focal loss. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to
        open.
      </p>
      <p>
        Colours: <Key />, for shares <Key scale="share" />. Yellow boxes stay, red ones are doubles.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's RetinaNet with ResNet-50 and its COCO weights. PyTorch ran it on these five photos. The page has every box that
        reaches {limits.score * 100}% for some class, which is torchvision's own limit. For the rest it only has the best score and moves of each cell.
        Your browser adds the pyramid, moves the boxes, applies your limits, removes doubles and works out the focal loss. All of this was checked
        against PyTorch.
      </p>
      <p>
        For the loss, the right answers for these photos were drawn by hand for this page. In the temple and flower photos nothing is marked, not even
        the small boats. As in torchvision, a preset box should say yes if it overlaps a right answer by at least 50%. Boxes between 40% and 50% are
        left out, and all others should say no. You can explore these photos but not add your own. {whole(limits.topk)} boxes of each map size at most
        go on to the removal of doubles.
      </p>
    </>
  );
}
