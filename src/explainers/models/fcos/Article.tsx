import type { Pack } from '../../engine/pack';
import { Key } from '../../ui';
import { PhotoIntro, type PhotoInfo } from '../ssd/parts';
import type { FcosMeta } from './data';

export function Reading({ model, info }: { model: Pack<FcosMeta>; info: PhotoInfo }) {
  const { published, limits, sizes } = model.meta;
  const rows: Array<[string, string, string]> = [
    ['FCOS', 'FCOS', 'none'],
    ['RetinaNet', 'RetinaNet', '9 in every cell'],
    ['SSD', 'SSD300', '4 or 6 in every cell'],
  ];
  return (
    <>
      <h2>What is FCOS?</h2>
      <PhotoIntro info={info}>
        <p>
          FCOS finds things in a photo and draws a box around each one. It was presented in 2019. The name is short for “fully convolutional one-stage”:
          it is made of filters from start to end, and it takes only one look. <a href="#/ssd">SSD</a> and <a href="#/retinanet">RetinaNet</a> start
          from preset boxes and bend them into shape. FCOS showed that a one-look network does well without them.
        </p>
      </PhotoIntro>
      <h2>A box from one point</h2>
      <p>
        Preset boxes need many choices: how many, how big, which shapes. FCOS needs none of them. Each cell of a map stands for one point of the photo.
        If that point lies on a thing, the cell gives the distances to the four sides of the box around it. The numbers from the network are multiplied
        by {sizes.join(', ')} for the five map sizes, so each size measures in its own unit.
      </p>
      <p>
        One point can lie on two things, such as a cup on a table. The map sizes help here. In training, each size only takes care of things in its own
        range, small ones on the fine maps and big ones on the coarse maps.
      </p>
      <h2>Class and centre together</h2>
      <p>
        A point close to the side of a thing can know what the thing is and still draw a poor box. So FCOS has one more output, the centre score. The
        final score in torchvision is the square root of class share times centre share. Both must be high. If one is close to zero, so is the score.
      </p>
      <p>
        In the experiment PyTorch used 1 in place of every centre share. No score can go down then, so more boxes pass the limit. Click one to see which
        place it comes from and how central that place is.
      </p>
      <h2>Beside the other one-look networks</h2>
      <div className="sd-scroll">
        <table className="sd-table">
          <thead>
            <tr>
              <th scope="col">Network</th>
              <th scope="col">Preset boxes</th>
              <th scope="col">Box mAP on COCO</th>
              <th scope="col">Weights</th>
              <th scope="col">Billion multiplications</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, key, preset]) => (
              <tr key={key}>
                <th scope="row">{name}</th>
                <td>{preset}</td>
                <td>{published[key].map}</td>
                <td>{(published[key].params / 1e6).toFixed(1)} million</td>
                <td>{published[key].ops.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Published by torchvision with the weights. Box mAP goes from 0 to 100. The networks were trained with different recipes, and SSD reads much
        smaller pictures, so not all of the difference comes from the preset boxes.
      </p>
      <h2>How to use this page</h2>
      <p>
        Click the photo on the left, then point anywhere in the big photo. With “best”, you see the map size with the highest score at that point. Choose
        a number to stay on one map size. Move the two limits at the top to see more or fewer answers. Escape or a click on empty space brings you back.
        With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open. In the big photo, the arrow keys move from place to
        place.
      </p>
      <p>
        Colours: <Key />, for shares <Key scale="share" />. Yellow boxes stay, red ones are doubles.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's FCOS with ResNet-50 and its COCO weights. PyTorch ran it on these five photos. The page has the four distances, the
        centre score and the best class of every place, and every class that reaches torchvision's own limit of {limits.score * 100}%. Your browser adds
        the pyramid, draws the boxes, combines the scores, applies your limits and removes doubles. All of this was checked against PyTorch. You can
        explore these photos but not add your own.
      </p>
    </>
  );
}
