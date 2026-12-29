import type { Pack } from '../../engine/pack';
import { Key } from '../../ui';
import { PhotoIntro, whole, type PhotoInfo } from '../ssd/parts';
import type { LiteMeta } from './data';

const million = (v: number) => (v < 1e8 ? (v / 1e6).toFixed(1) : whole(Math.round(v / 1e6)));

export function Reading({ model, info }: { model: Pack<LiteMeta>; info: PhotoInfo }) {
  const { cost, published, levels } = model.meta;
  const { lite, ssd } = cost.whole;
  const h = cost.heads[1];
  const n = h.out[0] + h.out[1];
  const c = levels[1].channels;
  const sum = (k: 'lite' | 'normal' | 'ssd') => cost.heads.reduce((t, x) => t + x[k].mults, 0);
  return (
    <>
      <h2>What is SSDlite?</h2>
      <PhotoIntro info={info}>
        <p>
          SSDlite finds things in a photo and is small enough for a phone. It follows the plan of <a href="/ssd/">SSD</a>: one look, six map sizes and
          preset boxes. It was presented in 2018, in the same paper as <a href="/mobilenet-v2/">MobileNet V2</a>. The version on this page uses{' '}
          <a href="/mobilenet-v3/">MobileNet V3</a> to find the patterns.
        </p>
      </PhotoIntro>
      <h2>One big step or two small ones</h2>
      <p>
        A finding filter has two jobs. It must look around a cell to see a shape, and it must mix all maps to know what the shape is. SSD does both at
        once. Take map 2 with its {c} maps: a normal 3×3 filter reads 9 places in each, which is {c} × 9 = {whole(c * 9)} weights. The map needs {n}{' '}
        such filters, one for every class score and box move.
      </p>
      <p>
        SSDlite looks around first, with one 3×3 filter for each map. Then 1×1 filters mix the maps. For map 2 this takes {whole(h.lite.weights)}{' '}
        weights instead of {whole(h.normal.weights)}. There is a price: all scores share the same first step, so they cannot each look around in their
        own way.
      </p>
      <h2>Side by side with SSD</h2>
      <div className="sd-scroll">
        <table className="sd-table">
          <thead>
            <tr>
              <th scope="col">Finding on</th>
              <th scope="col">SSDlite</th>
              <th scope="col">With normal filters</th>
              <th scope="col">SSD</th>
            </tr>
          </thead>
          <tbody>
            {cost.heads.map((x, k) => (
              <tr key={k}>
                <th scope="row">Map {k + 1}</th>
                <td>{million(x.lite.mults)}</td>
                <td>{million(x.normal.mults)}</td>
                <td>{million(x.ssd.mults)}</td>
              </tr>
            ))}
            <tr>
              <th scope="row">All six</th>
              <td>{million(sum('lite'))}</td>
              <td>{million(sum('normal'))}</td>
              <td>{million(sum('ssd'))}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Millions of multiplications for one photo, counted by PyTorch. “With normal filters” means the same six maps of SSDlite. SSD also has bigger maps
        with more cells, so its column is higher still.
      </p>
      <p>
        The finding filters are only a part of the saving. The network in front matters more: {million(lite.backbone.mults)} million multiplications
        here, {whole(Math.round(ssd.backbone.mults / 1e6))} million in SSD. On the COCO validation photos SSDlite reaches {published.lite.map} box mAP and
        SSD {published.ssd.map}. This is a score from 0 to 100, as published with the weights. The two were trained with different recipes, so not all of
        the difference comes from the design.
      </p>
      <h2>What happens without neighbours</h2>
      <p>
        In the experiment every step 1 filter keeps only the weight in its middle, for scores and moves alike. PyTorch ran the network again like
        this. Each cell of a deep map already sees a big part of the photo, so clear things are still found. The filters were trained with all nine
        weights, so this shows what the finished network relies on. It does not show how good a network would be that was trained without them.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo and move the two limits at the top. Click a filtered map to see the two steps and their cost. Point at an answer to see where it
        came from. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to
        open.
      </p>
      <p>
        Colours: <Key />, for weights <Key scale="weight" />, for shares <Key scale="share" />. Yellow boxes stay, red ones are doubles.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's SSDlite with MobileNet V3 and its COCO weights. PyTorch ran it on these five photos. Your browser calculates step 1
        for the maps that are drawn, moves the boxes, applies your limits and removes doubles by torchvision's rules. All of this was checked against
        PyTorch. torchvision itself starts from a score limit of only {model.meta.limits.own * 100}%, which lets nearly every box through. This page
        saved the boxes above 1%. You can explore these photos but not add your own.
      </p>
    </>
  );
}
