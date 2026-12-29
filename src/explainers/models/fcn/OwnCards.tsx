import { useMemo } from 'react';
import type { Pack } from '../../engine/pack';
import { Card, useSweep } from '../../net';
import { Choice, maxAbs, num, pct } from '../../ui';
import { Coloured, Mark, fit, type AnswerState } from './Answer';
import { LEFT_CARD, MixTable, NineLines, NinePlaces, NineSum, PhotoPic, Pic, Shown, middleOf, under, usePaint } from './Cards';
import { SIDES, type ModelMeta, type Net, type PhotoMeta, type Side } from './data';
import { COLORS, best, finishMap, labels, mixAt, nineAt, softmax, type Cell } from './seg';

interface Part {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  a: AnswerState;
  src: string;
  setPixel: (c: Cell) => void;
  onClose: () => void;
}
export const LAYERS = ['First layer', 'Pooling', 'Stage 1', 'Stage 2', 'Stage 3', 'Stage 4'];

/** One map of the backbone next to the photo: which place does a cell stand for? */
export function StageCard({ model, photo, net, a, src, setPixel, onClose, col, row, x, onGap }: Part & { col: number; row: number; x: number; onGap: () => void }) {
  const c = net.columns[col];
  const [h, w] = photo.meta.size;
  const at = under(a, c.rows, c.cols);
  const [rh, rw] = photo.meta.sizes[col];
  const ids = [model.meta.first, model.meta.first, ...model.meta.stage][col];
  const total = [64, 64, 256, 512, 1024, 2048][col];
  const pick = (q: Cell) => setPixel(middleOf(q, c.rows, c.cols));
  const every = Math.round(rh / c.rows);
  return (
    <Card
      x={x}
      y={170}
      w={LEFT_CARD}
      title={`${LAYERS[col]}, map ${ids[row]}`}
      onClose={onClose}
      foot={`${total.toLocaleString('en')} maps of ${rh} × ${rw} cells. One cell stands for ${Math.round(h / rh)} × ${Math.round(h / rh)} pixels.${every > 1 ? ` The picture shows every ${every === 2 ? 'second' : every === 3 ? 'third' : `${every}th`} cell.` : ''} ${col < 2 ? 'These are the first steps of ResNet-50, the same as in the ResNet explainer.' : `This stage has ${model.meta.gap[col - 2].blocks} blocks like the ones in the ResNet explainer. Each block adds a change to its input.`}`}
    >
      <div className="fn-row">
        <Shown name="Place in the photo">
          <PhotoPic src={src} h={h} w={w} box={[250, 200]} at={at} rows={c.rows} cols={c.cols} onCell={pick}>
            <Mark {...at} rows={c.rows} cols={c.cols} />
          </PhotoPic>
        </Shown>
        <Shown name="Value in the map">
          <Pic data={c.maps[row]} rows={c.rows} cols={c.cols} box={[250, 200]} at={at} onCell={pick} label="Map" />
        </Shown>
      </div>
      <p className="fn-eq">
        value here = <b>{num(c.maps[row][at.row * c.cols + at.col])}</b>
      </p>
      {col >= 2 && (
        <p className="fn-more">
          <button type="button" className="xp-btn" onClick={onGap}>
            See how its filters are spaced
          </button>
        </p>
      )}
    </Card>
  );
}

/** The real 3×3 filter of the last block of a stage, with its spacing. */
export function GapCard({ model, photo, a, src, setPixel, onClose, stage, onStage }: Part & { stage: number; onStage: (s: number) => void }) {
  const g = model.meta.gap[stage];
  const input = photo.get(`gap${stage}.in`);
  const z = photo.get(`gap${stage}.z`).data;
  const [rows, cols] = input.shape;
  const [h, w] = photo.meta.size;
  const at = under(a, rows, cols);
  const line = model.get('gap.line').data.subarray(stage * 2, stage * 2 + 2);
  const sweep = useSweep(9, 650, stage);
  const nine = nineAt(input.data, z, model.get('gap.weight').data.subarray(stage * 9, stage * 9 + 9), rows, cols, g.gap, at);
  const out = useMemo(() => finishMap(z, line), [z, stage]); // eslint-disable-line react-hooks/exhaustive-deps
  const pick = (q: Cell) => setPixel(middleOf(q, rows, cols));
  const px = Math.round(h / rows);
  const reach = (2 * g.gap + 1) * px;
  return (
    <Card
      x={606}
      y={120}
      w={760}
      title={`A 3×3 filter in stage ${stage + 1}, ${g.gap === 1 ? 'no gaps' : g.gap === 2 ? 'every second cell' : `every ${g.gap}th cell`}`}
      onClose={onClose}
      playing={sweep.playing}
      onPlay={sweep.toggle}
      foot={
        stage < 2
          ? 'These stages work like ResNet-50. The nine cells touch each other.'
          : `In ResNet-50 this stage would halve the map again. Here the map keeps its size, so small things are not lost. To see as far as before, the filter reads every ${g.gap === 2 ? 'second' : `${g.gap}th`} cell. It has nine weights either way.`
      }
    >
      <div className="fn-tabs">
        <Choice label="Stage" value={stage} onChange={onStage} options={[0, 1, 2, 3].map((s) => ({ value: s, label: `${s + 1}: ${model.meta.gap[s].gap === 1 ? 'no gaps' : `step ${model.meta.gap[s].gap}`}` }))} />
      </div>
      <div className="fn-row">
        <Shown name="Nine places on the photo" note={`${reach} pixels wide`}>
          <PhotoPic src={src} h={h} w={w} box={[232, 200]} at={at} rows={rows} cols={cols} onCell={pick}>
            <NinePlaces nine={nine} rows={rows} cols={cols} />
          </PhotoPic>
        </Shown>
        <NineSum nine={nine} now={sweep.at} set={sweep.set} />
        <Shown name={`New map ${g.out}`} note={`(${rows}, ${cols})`}>
          <Pic data={out} rows={rows} cols={cols} box={[232, 200]} at={at} onCell={pick} label="New map" />
        </Shown>
      </div>
      <NineLines nine={nine} line={line} others={g.maps - 1} />
    </Card>
  );
}

/** The head's first layer: 3×3 filters from 2,048 maps to 512. */
export function HeadCard({ model, net, a, setPixel, onClose, row }: Part & { row: number }) {
  const m = model.meta;
  const { rows, cols } = net.columns[5];
  const at = under(a, rows, cols);
  const sweep = useSweep(9, 650, row);
  const input = net.columns[5].maps[m.pair[row]];
  const line = model.get('head.line').data.subarray(row * 2, row * 2 + 2);
  const nine = nineAt(input, net.headZ[row], model.get('head.weight').data.subarray(row * 9, row * 9 + 9), rows, cols, 1, at);
  const pick = (q: Cell) => setPixel(middleOf(q, rows, cols));
  return (
    <Card x={790} y={150} w={690} title={`3×3 filter, new map ${m.head[row]}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`Each of the 512 filters looks at a cell and its eight neighbours in all 2,048 maps. The nine cells are from map ${m.stage[3][m.pair[row]]}, the drawn map that matters most to this filter. Many other maps add a little each. Then come batch norm and ReLU.`}>
      <div className="fn-row">
        <Shown name={`Stage 4, map ${m.stage[3][m.pair[row]]}`} note={`(${rows}, ${cols})`}>
          <Pic data={input} rows={rows} cols={cols} box={[200, 180]} at={at} onCell={pick} label="Input map">
            <Mark row={at.row - 1} col={at.col - 1} h={3} w={3} rows={rows} cols={cols} />
          </Pic>
        </Shown>
        <NineSum nine={nine} now={sweep.at} set={sweep.set} />
        <Shown name={`New map ${m.head[row]}`} note={`(${rows}, ${cols})`}>
          <Pic data={net.head[row]} rows={rows} cols={cols} box={[200, 180]} at={at} onCell={pick} label="New map" />
        </Shown>
      </div>
      <NineLines nine={nine} line={line} others={2047} />
    </Card>
  );
}

/** The last layer: at one place, 512 values times 512 weights make the score of one class. */
export function ClassCard({ model, net, a, onClose, index }: Part & { index: number }) {
  const m = model.meta;
  const { rows, cols, data } = net.runs[520];
  const at = under(a, rows, cols);
  const k = at.row * cols + at.col;
  const sweep = useSweep(10, 500, index);
  const mix = mixAt(net.head, model.get('class.weight').data.subarray(index * 10, index * 10 + 10), model.get('class.bias').data[index], data[index * rows * cols + k], k);
  const limit = useMemo(() => Math.max(...net.head.map(maxAbs)), [net]);
  return (
    <Card x={86} y={110} w={520} title={`1×1 filter for “${m.classes[index]}”`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={`This is the score of cell (${at.row}, ${at.col}), the one under the chosen pixel. The same 512 weights are used at every cell, and every class has its own 512. There is no batch norm here, and a score may be negative. No single map decides: most of the 512 add a little.`}>
      <MixTable mix={mix} ids={m.head} others={502} maps={net.head} rows={rows} cols={cols} limit={limit} at={at} result={`Score for ${m.classes[index]}`} now={sweep.at} set={sweep.set} />
    </Card>
  );
}

/** The idea of the paper with real numbers: one answer for the photo, or one per place, from the same weights. */
export function IdeaCard({ model, net, a, src, setPixel, onClose }: Part) {
  const { rows, cols, data, h, w } = net.runs[520];
  const n = rows * cols;
  const paint = usePaint();
  const at = under(a, rows, cols);
  const mean = useMemo(() => Array.from({ length: 21 }, (_, k) => data.subarray(k * n, k * n + n).reduce((t, v) => t + v, 0) / n), [data, n]);
  const here = Array.from({ length: 21 }, (_, k) => data[k * n + at.row * cols + at.col]);
  const top = Math.max(maxAbs(mean), maxAbs(here));
  const list = (v: number[]) => {
    const p = softmax(v);
    return (
      <table className="fn-table">
        <tbody>
          {p
            .map((x, k) => ({ x, k }))
            .sort((q, r) => r.x - q.x)
            .slice(0, 4)
            .map(({ x, k }) => (
              <tr key={k}>
                <td>
                  <i className="fn-swatch" style={{ background: COLORS[k] }} /> {model.meta.classes[k]}
                </td>
                <td>
                  <span className="fn-tile" style={paint(v[k] / top, 'signed')}>
                    {num(v[k])}
                  </span>
                </td>
                <td>{pct(x)}</td>
              </tr>
            ))}
        </tbody>
      </table>
    );
  };
  const box = [250, 170] as const;
  return (
    <Card x={18} y={130} w={596} title="From one answer to an answer everywhere" onClose={onClose} foot={`A network that names photos averages its maps first and then uses its class weights once. If we do that here, the photo gets the one answer on the left. FCN uses the same weights at each of the ${rows} × ${cols} = ${n.toLocaleString('en')} cells and keeps all answers.`}>
      <div className="fn-two">
        <div>
          <h3>Average first: one answer</h3>
          <PhotoPic src={src} h={h} w={w} box={box} at={{ row: 0, col: 0 }} rows={1} cols={1}>
            <Mark row={0} col={0} rows={1} cols={1} />
          </PhotoPic>
          {list(mean)}
        </div>
        <div>
          <h3>1×1 filter: one for each cell</h3>
          <PhotoPic src={src} h={h} w={w} box={box} at={at} rows={rows} cols={cols} onCell={(q) => setPixel(middleOf(q, rows, cols))}>
            <Mark {...at} rows={rows} cols={cols} />
          </PhotoPic>
          {list(here)}
        </div>
      </div>
      <p className="fn-eq">
        whole photo: <b>{model.meta.classes[best(mean)]}</b> &nbsp; cell ({at.row}, {at.col}): <b>{model.meta.classes[best(here)]}</b>
      </p>
    </Card>
  );
}

/** The experiment: the same weights on the same photo at four sizes. */
export function SizeCard({ model, photo, net, src, side, onSide, onClose }: Omit<Part, 'a' | 'setPixel'> & { side: Side; onSide: (s: Side) => void }) {
  const names = model.meta.classes;
  const maps = useMemo(() => SIDES.map((s) => labels(net.runs[s]).map), [net]);
  return (
    <Card x={18} y={92} w={760} title="Experiment: the same photo at other sizes" onClose={onClose} foot="Each picture is one real run in PyTorch with the same weights. No layer has a fixed size, so any photo fits. The answer still depends on the size, because the filters look for things of the size they saw in training. Torchvision uses 520 for these weights.">
      <div className="fn-sizes">
        {photo.meta.runs.map((r, i) => {
          const [h, w] = r.size;
          const s = fit(h, w, [160, 160]);
          const all = h * w;
          const top = r.counts.map((n, k) => ({ n, k })).filter((c) => c.n / all >= 0.001).sort((p, q) => q.n - p.n);
          return (
            <button key={r.side} type="button" aria-pressed={side === r.side} onClick={() => onSide(r.side)}>
              <b>{r.side} pixels</b>
              <span>
                {h} × {w}, maps {r.map[0]} × {r.map[1]}
              </span>
              <span className="fn-frame" style={{ width: s.w, height: s.h }}>
                <Coloured src={src} map={maps[i]} h={h} w={w} />
              </span>
              {top.slice(0, 4).map(({ n, k }) => (
                <span key={k} className="fn-line">
                  <i className="fn-swatch" style={{ background: COLORS[k] }} /> {names[k]} <em>{pct(n / all)}</em>
                </span>
              ))}
            </button>
          );
        })}
      </div>
    </Card>
  );
}
