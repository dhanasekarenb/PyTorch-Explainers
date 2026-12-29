import type { Pack } from '../../engine/pack';
import { Key } from '../../ui';
import type { SsdMeta } from './data';
import { PhotoIntro, whole, type PhotoInfo } from './parts';

const million = (v: number) => `${(v / 1e6).toFixed(1)} million`;

export function Reading({ model, info }: { model: Pack<SsdMeta>; info: PhotoInfo }) {
  const m = model.meta;
  const boxes = m.levels.map((l) => l.rows * l.cols * l.per);
  return (
    <>
      <h2>What is SSD?</h2>
      <PhotoIntro info={info}>
        <p>
          SSD finds things in a photo. For each it gives a box and a name. The letters stand for “single shot detector”. Wei Liu and his colleagues
          presented it in 2016. Earlier networks such as <a href="/faster-rcnn/">Faster R-CNN</a> first propose places and then look at each one
          again. SSD leaves out the second look. All boxes and names come out of one pass.
        </p>
      </PhotoIntro>
      <h2>The idea: one pass, six map sizes</h2>
      <p>
        A layer near the start has many small cells, and each sees a small part of the photo. A layer near the end has few cells, and each sees a lot.
        Most networks that name pictures only use the end. SSD reads the answer from six layers, so small and big things each have a map that suits them.
      </p>
      <div className="sd-scroll">
        <table className="sd-table">
          <thead>
            <tr>
              <th scope="col">Map</th>
              <th scope="col">Cells</th>
              <th scope="col">Boxes per cell</th>
              <th scope="col">Boxes</th>
              <th scope="col">Smallest square box</th>
            </tr>
          </thead>
          <tbody>
            {m.levels.map((l, k) => (
              <tr key={k}>
                <th scope="row">Map {k + 1}</th>
                <td>
                  {l.rows} × {l.cols}
                </td>
                <td>{l.per}</td>
                <td>{whole(boxes[k])}</td>
                <td>{Math.round(l.wh[0][0] * 300)} pixels wide</td>
              </tr>
            ))}
            <tr>
              <th scope="row">Together</th>
              <td />
              <td />
              <td>{whole(boxes.reduce((a, b) => a + b, 0))}</td>
              <td />
            </tr>
          </tbody>
        </table>
      </div>
      <h2>How well does it do?</h2>
      <p>
        torchvision's SSD300 has {million(m.published.params)} weights and needs {m.published.ops.toFixed(1)} billion multiplications for one photo. On
        the COCO validation photos it reaches {m.published.map} box mAP, a score from 0 to 100 for finding the right things with boxes that fit well. This is
        the number published with the weights. See <a href="/ssdlite/">SSDlite</a> for a version small enough for a phone, and{' '}
        <a href="/retinanet/">RetinaNet</a> and <a href="/fcos/">FCOS</a> for later detectors that also look once.
      </p>
      <h2>When it is wrong</h2>
      <p>
        SSD knows 80 kinds of things. A flower and a temple are not among them. It cannot say “something else”, so it picks the nearest thing it knows
        or stays silent. In the temple photo its best answer is a boat. The real boats on the lake are only a few pixels wide after the photo is
        squashed, and SSD gives them low scores.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo and move the two limits at the top. Point at an answer to see where it came from, and click it to see its numbers. Click a map, a
        preset box picture or a grid to open it. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the
        arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for shares <Key scale="share" />. Yellow boxes stay, red ones are doubles, dashed ones are preset boxes.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's SSD300 with its COCO weights. PyTorch ran it on these five photos, and the maps, scores and moves were saved. Your
        browser places the preset boxes, moves them, applies your limits and removes the doubles by torchvision's rules. This was checked against
        PyTorch's own answers. torchvision itself starts from a very low score limit of 1%, so this page opens with 30% to keep the picture clear. You
        can explore these photos but not add your own.
      </p>
      <p>
        Leaving out a map means that its boxes are dropped before the doubles are removed. PyTorch ran this for every map and photo. The network was
        not trained again, so this shows what the finished network relies on.
      </p>
    </>
  );
}
