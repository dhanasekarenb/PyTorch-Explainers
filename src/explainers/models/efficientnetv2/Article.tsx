import type { Pack } from '../../engine/pack';
import { Key, num } from '../../ui';
import { PhotoCanvas } from '../mobilenet-v3/shared/board';
import { whole } from '../mobilenet-v3/shared/cards';
import { runsOf, wholes, type ModelMeta, type PhotoMeta } from './data';

export function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  const m = model.meta;
  const { compare, kept, blocks } = m;
  const w = wholes(m);
  // One row for each group: the blocks after the first of a group all have the same shape.
  const groups = m.outs.map((_, g) => runsOf(m).flatMap((r) => (blocks[r.ks[0]].group === g ? r.ks : [])));
  return (
    <>
      <h2>What is EfficientNetV2?</h2>
      <div className="m3-intro">
        {photo && (
          <div className="m3-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          EfficientNetV2 names what is in a picture. Researchers at Google presented it in 2021. The first version,{' '}
          <a href="#/efficientnet">EfficientNet V1</a>, was made to need few multiplications. But it turned out to be slow to train. V2 was made to
          train fast and still stay small.
        </p>
        <p>
          The main change is simple. In the early blocks, two cheap steps are joined into one normal 3×3 filter. That is more work on paper, and less
          time on real hardware. This page shows the small size, V2-S, which looks at pictures of 384 × 384 pixels.
        </p>
      </div>
      <h2>Fused and split</h2>
      <p>
        A split block, also called MBConv, first makes more maps with a 1×1 layer. Then each small filter reads one map. Dials turn whole maps down, and
        a last 1×1 layer makes the maps few again. A fused block, also called Fused-MBConv, replaces the first two steps with one normal 3×3 layer that
        reads all maps. In this network the fused blocks have no dials.
      </p>
      <p>
        Few multiplications do not always mean little time. A graphics card is built to do many multiplications of one kind at once. Many tiny filters
        that each touch a single map use it badly. We built every block of this network in both kinds and timed one training step on a laptop graphics
        card. All 10 early blocks were faster fused. Of the 30 later blocks, 28 were faster split.
      </p>
      <h2>Why the switch</h2>
      <p>
        The weights of a normal 3×3 layer grow with the maps that come in times the maps that go out. Early blocks have 24 to 64 maps, so this costs
        little. Late blocks have up to 256 maps and widen them to 1,536. With all 40 blocks fused, the blocks would hold {num(w.fused.weights / 1e6, 1)}{' '}
        million weights. The real mix holds {num(w.mixed.weights / 1e6, 1)} million. The place of the switch was found by an automatic search that looked
        at training speed, size and how often the network was right.
      </p>
      <div className="m3-scroll">
        <table className="m3-table">
          <thead>
            <tr>
              <th scope="col">Blocks</th>
              <th scope="col">Kind</th>
              <th scope="col">Maps out</th>
              <th scope="col">Map size</th>
              <th scope="col">Widens</th>
              <th scope="col">Dials</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((ks) => {
              const b = blocks[ks[0]];
              return (
                <tr key={ks[0]}>
                  <th scope="row">
                    {ks[0] + 1} to {ks.at(-1)! + 1}
                  </th>
                  <td>{b.fused ? 'fused' : 'split'}</td>
                  <td>{b.out}</td>
                  <td>
                    {b.side} × {b.side}
                  </td>
                  <td>{b.widen ? `${b.wide / b.in} times` : 'no'}</td>
                  <td>{b.squeeze ? 'yes' : 'no'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>
        V2 also differs from V1 in smaller ways. It uses 3×3 filters everywhere, where V1 has 5×5 filters in some blocks. And the paper trains with small
        pictures first and larger ones later, which saves more time. Torchvision trained the weights on this page with a recipe of its own.
      </p>
      <h2>What happens when parts are taken out</h2>
      <p>
        PyTorch ran the trained network again with changes, on all five photos. With one block left out, the answer stayed the same in {kept.skip[0]} of{' '}
        {kept.skip[1]} runs. That is no accident: in training, blocks with a shortcut were left out at random, and late ones more often than early ones.
        The first block was never left out, and without it the answer is lost. With every shortcut block left out at once, {kept.skip[2]} of 5 photos kept
        their answer.
      </p>
      <p>
        The dials matter more. With all dials of one block at 1, the answer stayed in {kept.open[0]} of {kept.open[1]} runs. The network was never trained
        for that change.
      </p>
      <h2>Sizes</h2>
      <div className="m3-scroll">
        <table className="m3-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Picture</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiplications</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {compare.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.link ? <a href={`#/${c.link}`}>{c.name}</a> : c.name}</th>
                <td>
                  {c.side} × {c.side}
                </td>
                <td>{num(c.params / 1e6, 1)} million</td>
                <td>{num(c.ops, 1)} billion</td>
                <td>{c.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Published with torchvision's first set of weights for each model. “Right first time” is the share of ImageNet validation photos where the best
        guess was correct. The weights of V1 and V2 were trained with different recipes, so not all of the difference comes from the design.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Click a thin block to open it, and click a picture or a dial to see how it was made. The two banners at the top and the
        buttons beside the bars compare the two kinds. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network,
        the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for dials <Key scale="share" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's EfficientNetV2-S with its ImageNet weights. In the early layers the maps are large, so the board shows smaller
        pictures of them, and the cards explain 36 exact spots of each map. In the later blocks your browser calculates the filters, the dials of the drawn
        maps and the shortcut sums for whole maps. The other values and every changed run were saved from PyTorch. So you can explore these five photos,
        but not add your own. Eight maps per layer are drawn. The real layers have 24 to {whole(1536)}. The training times come from one laptop graphics
        card and change a little from run to run. The model is not always right, and for some photos it is not sure.
      </p>
    </>
  );
}
