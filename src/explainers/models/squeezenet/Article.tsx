import { useEffect, useRef } from 'react';
import { Key } from '../../ui';
import type { ModelMeta } from './data';

export function PhotoCanvas({ pixels, size = 224 }: { pixels: Float32Array; size?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const im = g.createImageData(224, 224);
    for (let i = 0; i < 224 * 224; i++) {
      for (let c = 0; c < 3; c++) im.data[i * 4 + c] = pixels[i * 3 + c];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels]);
  return <canvas ref={ref} width={224} height={224} style={{ width: size }} aria-hidden="true" />;
}

/** The reading below the network. */
export function Reading({ meta, pixels, credit, ms }: { meta: ModelMeta; pixels: Float32Array | null; credit: string | null; ms: number | null }) {
  const { sizes, layers, total } = meta;
  const [alex, , own] = sizes;
  const million = (n: number) => `${(n / 1e6).toFixed(n < 1e7 ? 2 : 1)} million`;
  const last = layers.at(-1)!;
  const fires = layers.filter((l) => l.plain);
  const sum = (k: 'weights' | 'plain') => fires.reduce((t, l) => t + l[k]!, 0);
  return (
    <>
      <div className="sq-lead">
        <h2>What is SqueezeNet?</h2>
        {pixels && (
          <div className="sq-photo-big">
            <PhotoCanvas pixels={pixels} size={144} />
            <p className="xp-source">{credit ? `Photo: ${credit}` : 'Your photo, as the network sees it'}</p>
          </div>
        )}
        <p>
          SqueezeNet is a network that names what is in a picture. It was made to be small. In 2016, Forrest Iandola and others showed that it
          reaches the accuracy of <a href="/alexnet/">AlexNet</a> on ImageNet with about 50 times fewer weights.
        </p>
        <p>
          Small networks are quicker to send to a car or a phone, and they fit on chips with little memory. This page is an example: your browser
          loaded all {million(total)} weights and runs the whole network itself.
        </p>
      </div>
      <h2>Three ideas</h2>
      <p>
        <strong>Use 1×1 filters where you can.</strong> A 3×3 filter has nine weights for each map it reads. A 1×1 filter has one.
      </p>
      <p>
        <strong>Give the 3×3 filters less to read.</strong> The cost of a layer is maps in, times maps out, times the filter size. So a few 1×1
        filters first squeeze the input to a small number of maps. This is the narrow waist in the picture.
      </p>
      <p>
        <strong>Shrink the maps late.</strong> Large maps keep more detail, and that tends to help accuracy. The first version, 1.0, pools late.
        Version 1.1, shown here, pools earlier again, because large maps also take more calculation.
      </p>
      <p>
        The first two ideas together make the fire module. The eight modules here have {sum('weights').toLocaleString('en')} weights. Plain 3×3
        layers with the same maps in and out would have {million(sum('plain'))}, about {(sum('plain') / sum('weights')).toFixed(0)} times as many.
      </p>
      <h2>Beside AlexNet</h2>
      <div className="sq-scroll">
        <table className="sq-table">
          <thead>
            <tr>
              <th scope="col">Network</th>
              <th scope="col">Weights</th>
              <th scope="col">Multiply-adds per photo</th>
              <th scope="col">Right first time</th>
              <th scope="col">In its best five</th>
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s.name}>
                <th scope="row">{s.name}</th>
                <td>{million(s.params)}</td>
                <td>{Math.round(s.ops * 1000)} million</td>
                <td>{s.top1.toFixed(1)}%</td>
                <td>{s.top5.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Sizes and results are the ones torchvision publishes with its weights. “Right first time” is the share of ImageNet validation photos where the
        best guess was correct.
      </p>
      <p>
        That is {(alex.params / own.params).toFixed(1)} times fewer weights than AlexNet. Version 1.1 also needs less than half the calculation of
        version 1.0, for about the same accuracy.
      </p>
      <h2>Two claims that are easy to mix up</h2>
      <p>
        The paper's title makes two promises. The first is <strong>50 times fewer weights</strong>. That comes from the design alone, and it is what
        you see on this page. With the usual 4 bytes per weight, such a network takes a little under 5 MB.
      </p>
      <p>
        The second is <strong>a model under 0.5 MB</strong>. The design alone does not do that. The authors also compressed the finished network: they
        removed small weights, stored the others with only 6 bits, and packed the result. That took it to 0.47 MB, about 510 times smaller than
        AlexNet without compression. This page does not use that compressed version. It stores each weight with 16 bits, which makes 2.5 MB.
      </p>
      <h2>Why is there no fully connected layer?</h2>
      <p>
        In AlexNet, 96% of the weights sit in three fully connected layers, where every neuron has its own weight for every input. If SqueezeNet
        ended with one such layer, from its last 13×13×512 values to 1,000 answers, that layer alone would need 86.5 million weights.
      </p>
      <p>
        Instead, conv10 uses 1×1 filters to make one map per answer, and each map is averaged. The average needs no weights. Even so, conv10 is the
        largest layer here: {last.weights.toLocaleString('en')} weights, or {Math.round((last.weights / total) * 100)}% of the network. The idea comes
        from an earlier design called Network in Network.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a photo or add your own. Point at a picture to see what feeds it, and click it to see how it was made. Click the name of a fire module to
        open it wide. Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and
        Enter to open.
      </p>
      <p>
        Colours: <Key /> and for filter weights <Key scale="weight" low="negative" high="positive" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's SqueezeNet 1.1 with its ImageNet weights. Every number is calculated in your browser
        {ms !== null && `, in ${ms < 950 ? `${(ms / 1000).toFixed(1)} seconds` : `about ${Math.max(1, Math.round(ms / 1000))} second${Math.round(ms / 1000) > 1 ? 's' : ''}`} for the last photo`}. The calculation was
        checked against PyTorch for the five sample photos, also with halves of modules switched off. The best answers were the same each time,
        and the shares differed by less than 0.1 percentage points. The small differences come from storing the weights with 16 bits.
      </p>
      <p>
        Ten maps are drawn per layer, and four per squeeze. They are the ones that change most over the sample photos. The real numbers of maps are
        written above each layer. The paper counts conv1 as layer 1, so the fire modules are numbered 2 to 9.
      </p>
      <p>
        <strong>Your own photo stays on your device.</strong> It is not uploaded or saved, and it is gone when you close or reload the page. It is
        prepared as torchvision does it: the shorter side becomes 256 pixels, then the middle 224 by 224 is cut out. Small differences from PyTorch are
        possible, because your browser opens the file in its own way. Photos over 16 million pixels are first made smaller, and see-through parts
        become white.
      </p>
      <p>
        SqueezeNet knows only 1,000 fixed names, and it is often wrong. It calls the rocket here a mosque and the flower a honeycomb. It has names for
        many animals and objects but very few for people, so a portrait often gets the name of a piece of clothing.
      </p>
    </>
  );
}
