import type { Pack } from '../../engine/pack';
import { Key, pct } from '../../ui';
import type { ModelMeta } from './data';

export function Reading({ model, credit }: { model: Pack<ModelMeta>; credit: string }) {
  const { compare, skipped } = model.meta;
  const best = skipped.find((s) => s.best !== null);
  return (
    <>
      <h2>What is Keypoint R-CNN?</h2>
      <p>
        It finds people and shows how they stand. For each person it gives 17 places: nose, eyes, ears, shoulders, elbows, wrists, hips, knees
        and ankles. It comes from the same 2017 paper as <a href="/mask-rcnn/">Mask R-CNN</a>. The authors wanted to show that their idea is
        general: replace the mask by 17 maps with one hot cell each, and the network finds joints instead of shapes.
      </p>
      <h2>Why heat, and not two numbers?</h2>
      <p>
        A network could give x and y directly. But then all places have to be squeezed into two numbers, and a network that hesitates between
        two places would answer with the middle, where nothing is. A heatmap can be warm in both places. The hottest one wins, and the other
        stays visible.
      </p>
      <h2>Always an answer</h2>
      <p>
        Every map has a hottest cell, so every person gets 17 joints, even when the photo ends at the hips. The answer itself does not say that
        a joint is missing. Only the height of the peak gives a hint. In the photo of the astronaut the peaks of the face are above 15, while
        knees and ankles stay below 0 and sit at the lower edge of the box.
      </p>
      <h2>Joints help each other</h2>
      <p>
        In the experiment a grey square covers one joint and PyTorch runs everything again. For the astronaut most hidden joints stay close to
        their old place, because the cells of the last layer have seen the whole body. It does not always work. A hidden joint can also jump,
        above all when its peak was low from the start.
      </p>
      <h2>What it gets wrong</h2>
      <p>
        This model knows only one name, person. A strip at the left edge of the astronaut photo, with a flag and a sleeve, gets a box as a second
        person with 65%. Half of the cat's head is called a person with 85%, and the joints of a face appear beside its eye. In the flower
        photo a blurred blossom at the lower edge becomes a person too. Look at the peaks: for the strip all of them are low, but the cat has some
        high ones. The coffee, rocket and temple photos are left out, because no box passes 50% there
        {best && ` (the best guess, for the ${best.id}, has ${pct(best.best!)})`}.
      </p>
      <h2>The price</h2>
      <div className="fr-scroll">
        <table className="fr-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Box score</th>
              <th scope="col">Mask score</th>
              <th scope="col">Joint score</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((r) => (
              <tr key={r.name}>
                <th scope="row">{r.name}</th>
                <td>{(r.params / 1e6).toFixed(1)} million</td>
                <td>{r.box_map.toFixed(1)}</td>
                <td>{r.mask_map ? r.mask_map.toFixed(1) : 'none'}</td>
                <td>{r.kp_map ? r.kp_map.toFixed(1) : 'none'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        As published by torchvision, on COCO val2017, from 0 to 100. The box score of Keypoint R-CNN counts people only, the others count 80
        kinds of objects, so these box scores cannot be compared.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo and then a person in the list. Click a joint name to see its heatmap and its peak, or click a joint in the last photo. Any other
        picture opens the sum behind it. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the
        arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />. The colours of the people have no meaning, they only keep them apart. Left and right are always the person's own.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's Keypoint R-CNN with ResNet-50 and its COCO weights. The maps, the boxes, the small heatmaps and the joints were
        saved from PyTorch, and so were the 17 runs with a covered joint. Your browser calculates the sums in the cards, enlarges the heatmaps and
        finds the peaks with torchvision's own rule. All of it was compared with PyTorch. The layers of the head were saved for up to three
        people per photo. Large backbone maps are averaged to a smaller size for drawing.
      </p>
      <h2>Related explainers</h2>
      <p>
        <a href="/faster-rcnn/">Faster R-CNN</a> shows the first half in full. <a href="/mask-rcnn/">Mask R-CNN</a> draws shapes the same way.{' '}
        <a href="/resnet/">ResNet</a> is the backbone.
      </p>
      <p className="xp-source">Photo: {credit}.</p>
    </>
  );
}
