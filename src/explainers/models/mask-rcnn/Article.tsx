import type { Pack } from '../../engine/pack';
import { Key, pct } from '../../ui';
import type { ModelMeta } from './data';

export function Reading({ model, credit }: { model: Pack<ModelMeta>; credit: string }) {
  const { compare, skipped } = model.meta;
  return (
    <>
      <h2>What is Mask R-CNN?</h2>
      <p>
        <a href="#/faster-rcnn">Faster R-CNN</a> draws a box around each object. A box is a rough answer: it always holds some background too. Mask
        R-CNN also says which pixels belong to the object. Kaiming He and his colleagues at Facebook AI Research presented it in 2017. They
        changed little: they added one small head that draws a mask for each box.
      </p>
      <h2>Each object gets its own mask</h2>
      <p>
        Networks like <a href="#/fcn">FCN</a> give every pixel of a photo a class. Two spoons that touch would become one patch of “spoon”. Mask R-CNN
        draws every object alone, inside its own box, so they stay two spoons. This is called instance segmentation.
      </p>
      <h2>Why the drawing head has no dense layers</h2>
      <p>
        The part that names an object flattens its 7×7 crop into one long list. For a name that is fine. A shape is about places, and a list
        has none. The mask head therefore only uses filters: a cell at the top left stays at the top left until the end.
      </p>
      <h2>Why exact cutting matters</h2>
      <p>
        Older networks rounded a region to whole cells of the map. For a name, being half a cell off does no harm. For a mask it shifts the
        whole shape by many pixels. The authors replaced the rounding by RoIAlign, which reads between the cells. You can follow one such sum on
        the page of <a href="#/faster-rcnn">Faster R-CNN</a>, under “Crop”.
      </p>
      <h2>What it gets wrong</h2>
      <p>
        The mask can only be as good as the box and the name. For the temple, the network calls the whole building a boat and draws that “boat” with
        care. The flower becomes a potted plant with some oranges in it. Large objects also get soft, rounded edges, because 28×28 cells are
        stretched over hundreds of pixels.
        {skipped.map((s) => s.best && ` The rocket photo is left out, because the best guess there is ${s.best[0]} with only ${pct(s.best[1])}.`)}
      </p>
      <h2>Small, but not free</h2>
      <div className="fr-scroll">
        <table className="fr-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Box score</th>
              <th scope="col">Mask score</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((r) => (
              <tr key={r.name}>
                <th scope="row">{r.name}</th>
                <td>{(r.params / 1e6).toFixed(1)} million</td>
                <td>{r.box_map.toFixed(1)}</td>
                <td>{r.mask_map ? r.mask_map.toFixed(1) : 'none'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        As published by torchvision. Both scores are mean average precision on COCO val2017, from 0 to 100, for boxes and for masks.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo and then an object in the list. Its ten maps per layer are shown in the middle. Click any picture to see the sum behind it. The
        mask with the frame in the last column is the one that is used. Escape or a click on empty space brings you back. With a keyboard, use
        Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for shares <Key scale="share" />. The colours of the objects have no meaning, they only keep them apart.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's Mask R-CNN with ResNet-50 and its COCO weights. The maps, the final boxes and the masks were saved from PyTorch, and so
        were the runs without a level. Your browser calculates the sums in the cards and pastes every mask into the photo with torchvision's own
        rule. The pasted masks were compared with PyTorch. The layers of the mask head were saved for up to six objects per photo. Large backbone
        maps are averaged to a smaller size for drawing.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="#/faster-rcnn">Faster R-CNN</a> shows the first half in full. <a href="#/keypoint-rcnn">Keypoint R-CNN</a> uses the same idea to find joints.{' '}
        <a href="#/resnet">ResNet</a> is the backbone.
      </p>
      <p className="xp-source">Photo: {credit}.</p>
    </>
  );
}
