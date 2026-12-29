import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, pct, usePack } from '../../ui';
import { Answer, H, MIDDLE, Mark, Photos, Pick, TOP, W, fit, photoUrl, tenMid, useAnswer, type AnswerView } from '../fcn/Answer';
import { EnlargeCard, NinePlaces, SoftmaxCard, middleOf, under } from '../fcn/Cards';
import { nineAt, strongest, type Cell } from '../fcn/seg';
import { BodyCard, BranchCard, ClassCard, JoinCard, LastCard, OffCard } from './Cards';
import { BRANCHES, ROWS, buildNet, laneOf, placesInside, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import './deeplabv3.css';

type View = { at: 'home' } | { at: 'body'; col: number; row: number } | { at: 'branch'; row: number } | { at: 'join'; row: number } | { at: 'last'; row: number } | { at: 'off' } | AnswerView;

const TOUR: Array<TourStep & { view: View; cut?: Cut; photo?: string }> = [
  { view: { at: 'home' }, title: 'This is all of DeepLabV3', text: 'A photo goes in on the left, and on the right every pixel has a name. The coloured part in the middle is what makes this model special: five branches look at the same maps in five ways.' },
  { view: { at: 'body', col: 4, row: 3 }, title: 'A small body', text: 'MobileNet V3 turns the photo into 960 small maps. One cell stands for about 16 × 16 pixels. To name a cell well, the model must also see what is around it.' },
  { view: { at: 'branch', row: 0 }, title: 'Branch 1: one cell', left: true, text: 'The first branch is a 1×1 filter. It weighs all 960 maps at one single place. It sees no surroundings at all.' },
  { view: { at: 'branch', row: 2 }, title: 'Branch 2: a filter with gaps', left: true, text: 'This filter also has only nine weights per map. But it reads every 12th cell, so its places lie far apart. It sees wider and has no more weights. The boxes on the photo are the real places.' },
  { view: { at: 'branch', row: 6 }, photo: 'cat', title: 'Too wide?', left: true, text: 'With a step of 36 most places fall outside the map and count as 0. The map is only 33 cells high. Often just the middle place is left. Move the pointer over the photo to see it.' },
  { view: { at: 'branch', row: 8 }, title: 'Branch 5: the whole picture', left: true, text: 'The widest look of all: every map is averaged to one number. Each place then gets a hint about the whole photo.' },
  { view: { at: 'join', row: 2 }, title: 'Join the five', text: 'A 1×1 filter weighs the results of all branches. This table shows how much each branch adds at the chosen place. Point at the map to see it change.' },
  { view: { at: 'class', index: 15 }, title: 'A score for each class', text: 'After one more 3×3 filter, every class gets its own map of scores. From here on DeepLabV3 works like FCN.' },
  { view: { at: 'softmax' }, title: 'One winner per pixel', left: true, text: 'The small maps are enlarged 16 times. Softmax turns the 21 scores of each pixel into shares, and the largest one gives the name.' },
  { view: { at: 'off' }, photo: 'coffee', cut: 4, title: 'What if one branch is missing?', text: 'We switched off each branch and ran the model again. Without one of the filters with gaps, little changes in these photos. Without the average, most of the table is gone. Up close, one place alone may not show that it is a table.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('deeplabv3/model');
  return model.pack ? <DeepLab model={model.pack} /> : <>{model.gate}</>;
}

function DeepLab({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[0].id);
  const { pack, gate } = usePack<PhotoMeta>(`deeplabv3/${id}`);
  const last = useRef<{ id: string; pack: Pack<PhotoMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo.pack), [model, photo?.pack]); // eslint-disable-line react-hooks/exhaustive-deps
  const [view, setView] = useState<View>({ at: 'home' });
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="DeepLabV3 Explainer"
      tagline="See how filters with gaps look wider"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        setCut(t?.cut ?? null);
        if (t) setId(t.photo ?? 'astronaut');
      }}
      controls={
        <>
          <Photos folder="deeplabv3" photos={photos} value={id} onChange={setId} />
          <Choice label="Switch off" value={cut ?? -1} onChange={(v) => setCut(v < 0 ? null : v)} options={[{ value: -1, label: 'Nothing' }, ...BRANCHES.map((b, i) => ({ value: i, label: b }))]} />
          <button type="button" className="xp-btn" onClick={() => setView({ at: 'off' })}>
            Compare
          </button>
        </>
      }
      article={<Reading model={model} id={id} />}
    >
      {photo && net ? <Board key={photo.id} {...{ model, photo: photo.pack, id: photo.id, net, view, setView, cut, setCut }} /> : gate}
    </NetPage>
  );
}

const PHOTO_W = 104;
const BODY_X = [136, 183, 230, 277, 330];
const BODY_BOX = [40, 40] as const;
const PLACE_X = 432;
const PLACE_BOX = [84, 62] as const;
const BRANCH_X = 540;
const PILE_X = 603;
const JOIN_X = 640;
const LAST_X = 722;
const MIDS = Array.from({ length: ROWS }, (_, r) => tenMid(r));
const laneTop = (j: number) => TOP - 4 + j * 146;
const branchMid = (row: number) => laneTop(laneOf(row)) + 46 + (row % 2) * 50;
const laneMid = (j: number) => laneTop(j) + 71;
const PILE_H = 86;

function Board({ model, photo, id, net, view, setView, cut, setCut }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; id: string; net: Net; view: View; setView: (v: View) => void; cut: Cut; setCut: (c: Cut) => void }) {
  const m = model.meta;
  const [pixel, setPixel] = useState<Cell | null>(null);
  const a = useAnswer(net.runs[cut === null ? 0 : cut + 1], pixel);
  const src = photoUrl('deeplabv3', id);
  const { rows, cols } = net;
  const [h, w] = photo.meta.size;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const answer = view.at === 'class' || view.at === 'enlarge' || view.at === 'softmax' ? view : null;
  const limits = useMemo(() => {
    const top = (maps: Float32Array[]) => Math.max(...maps.map(maxAbs)) * 0.75;
    return { body: [...net.body.map((c) => top(c.maps)), top(net.deep)], branch: [0, 1, 2, 3, 4].map((j) => top(net.branch.slice(j * 2, j * 2 + 2))), join: top(net.project), last: top(net.last) };
  }, [net]);
  const small = fit(h, w, [PHOTO_W, 130]);
  const photoTop = MIDDLE - small.h / 2;
  const at = under(a, rows, cols);
  const sums = { model, photo, net, a, src, setPixel, onClose: back };
  // The sums belong to the full model.
  const open = (v: View) => {
    if (v.at === 'class' || v.at === 'branch' || v.at === 'join' || v.at === 'last') setCut(null);
    setView(v);
  };
  // A card opens where its map is strong. The branch cards keep the place, so the five can be compared.
  useEffect(() => {
    const map = view.at === 'join' ? net.project[view.row] : view.at === 'last' ? net.last[view.row] : null;
    if (map) setPixel(middleOf(strongest(map, rows, cols, 1), rows, cols));
  }, [view, net]); // eslint-disable-line react-hooks/exhaustive-deps
  const bodyLit = (col: number, row: number) => home || (view.at === 'body' && view.col === col && view.row === row) || (view.at === 'branch' && col === 4);
  const laneLit = (j: number) => home || view.at === 'off' || view.at === 'join' || (view.at === 'branch' && laneOf(view.row) === j);
  const joinLit = (r: number) => home || (view.at === 'join' && view.row === r) || (view.at === 'last' && m.pair[view.row] === r);
  const lastLit = (r: number) => home || view.at === 'class' || (view.at === 'last' && view.row === r);
  const all = [...net.body, { maps: net.deep, rows, cols }];
  const box = fit(rows, cols, [44, 40]);
  const place = fit(h, w, PLACE_BOX);
  const slot = (j: number) => MIDDLE - (5 * PILE_H) / 2 + (j + 0.5) * PILE_H;
  const columnOf = (maps: Float32Array[], x: number, limit: number, lit: (r: number) => boolean, active: (r: number) => boolean, name: (r: number) => string, onOpen: (r: number) => void) =>
    maps.map((map, r) => <Neuron key={`${x}-${r}`} x={x + 22 - box.w / 2} y={MIDS[r] - box.h / 2} size={box.w} height={box.h} data={map} rows={rows} cols={cols} limit={limit} label={name(r)} dim={!lit(r)} active={active(r)} window={at} onOpen={() => onOpen(r)} />);
  return (
    <Stage width={W} height={H} label="DeepLabV3, from photo to a name for every pixel" onBack={back}>
      <div className="fn-board dl-board">
        <Wires width={W} height={H}>
          {MIDS.map((y, r) => (
            <Wire key={r} d={curve(14 + PHOTO_W, MIDDLE, BODY_X[0], y)} state={home ? 'idle' : 'off'} />
          ))}
          {BODY_X.slice(1).flatMap((x, i) => MIDS.map((y, r) => <Wire key={`${i}-${r}`} d={`M${BODY_X[i] + 40} ${y}H${x}`} state={home ? 'idle' : 'off'} />))}
          {BRANCHES.map((_, j) => (
            <g key={j} className="dl-flow" data-faint={!laneLit(j) || undefined} data-off={cut === j || undefined} style={{ stroke: `var(--dl-${j})` }}>
              {MIDS.map((y, r) => (
                <path key={r} d={curve(BODY_X[4] + 40, y, PLACE_X, laneMid(j))} strokeWidth={0.9} opacity={0.5} />
              ))}
              {[0, 1].map((i) => (
                <g key={i}>
                  <path d={curve(PLACE_X + PLACE_BOX[0], laneMid(j), BRANCH_X, branchMid(j * 2 + i))} strokeWidth={2} />
                  <path d={curve(BRANCH_X + 44, branchMid(j * 2 + i), PILE_X, slot(j))} strokeWidth={3.5} />
                </g>
              ))}
              {MIDS.map((y, r) => (
                <path key={r} d={curve(PILE_X + 10, slot(j), JOIN_X, y)} strokeWidth={view.at === 'join' && view.row === r ? 2.2 : 0.8} opacity={view.at === 'join' ? (view.row === r ? 1 : 0) : 0.45} />
              ))}
            </g>
          ))}
          {MIDS.flatMap((y, i) => MIDS.map((z, r) => <Wire key={`${i}-${r}`} d={curve(JOIN_X + 44, y, LAST_X, z)} state={view.at === 'last' && view.row === r ? 'on' : home ? 'idle' : 'off'} />))}
        </Wires>

        <Label x={14 + PHOTO_W / 2} y={photoTop - 40} w={120} name="photo" size={`(${h}, ${w}, 3)`} strong dim={!home} />
        <At x={14 + (PHOTO_W - small.w) / 2} y={photoTop} dim={!home}>
          <Pick h={h} w={w} size={small} pixel={a.at} label="The photo">
            <img src={src} alt="" className="fn-fill" />
            <Mark {...at} rows={rows} cols={cols} />
          </Pick>
        </At>

        {all.map((c, col) => {
          const s = fit(c.rows, c.cols, BODY_BOX);
          const real = photo.meta.sizes[col];
          return (
            <div key={col}>
              <Label x={BODY_X[col] + 20} y={12} w={52} name={`1/${Math.round(h / real[0])}`} size={`${col === 4 ? 960 : m.bodyMaps[col]}${col ? '' : ' maps'}`} strong={col === 4} dim={!home && !(view.at === 'body' && view.col === col) && !(view.at === 'branch' && col === 4)} />
              {c.maps.map((map, r) => (
                <Neuron key={r} x={BODY_X[col] + 20 - s.w / 2} y={MIDS[r] - s.h / 2} size={s.w} height={s.h} data={map} rows={c.rows} cols={c.cols} limit={limits.body[col]} label={`Body, 1/${Math.round(h / real[0])} of the photo, map ${(col === 4 ? m.deep : m.body[col])[r]}`} dim={!bodyLit(col, r)} active={view.at === 'body' && view.col === col && view.row === r} window={under(a, c.rows, c.cols)} onOpen={() => open({ at: 'body', col, row: r })} />
              ))}
            </div>
          );
        })}
        <At x={136} y={TOP + 726} w={236} className="nx-note" dim={!home} style={{ textAlign: 'center' }}>
          Body: MobileNet V3. The numbers on top are the size next to the photo and the number of maps
        </At>

        {BRANCHES.map((name, j) => {
          const gap = j === 0 ? 0 : (m.gaps[j - 1] ?? 0);
          const nine = nineAt(net.deep[0], net.branchZ[0], new Float32Array(9), rows, cols, gap, at);
          const dim = !laneLit(j);
          return (
            <div key={name}>
              <At x={PLACE_X} y={laneTop(j)} w={190} className="dl-lane" dim={dim}>
                <i style={{ background: `var(--dl-${j})` }} />
                <b>{j === 0 ? '1×1' : j === 4 ? 'average' : '3×3'}</b> {j === 0 ? 'one cell' : j === 4 ? 'of the whole picture' : `every ${gap}th cell`}
              </At>
              <At x={PLACE_X} y={laneMid(j) - PLACE_BOX[1] / 2} dim={dim}>
                <button type="button" data-nav="" tabIndex={-1} className="dl-place" aria-label={`${name} branch: the places it reads`} title="The places this branch reads" style={{ width: PLACE_BOX[0], height: PLACE_BOX[1] }} onClick={() => open({ at: 'branch', row: j * 2 })}>
                  <span style={{ width: place.w, height: place.h }}>
                    <img src={src} alt="" className="fn-fill" />
                    {j === 4 ? <Mark row={0} col={0} rows={1} cols={1} /> : j === 0 ? <Mark {...at} rows={rows} cols={cols} /> : <NinePlaces nine={nine} rows={rows} cols={cols} />}
                  </span>
                </button>
              </At>
              {[0, 1].map((i) => {
                const r = j * 2 + i;
                return <Neuron key={i} x={BRANCH_X + 22 - box.w / 2} y={branchMid(r) - box.h / 2} size={box.w} height={box.h} data={net.branch[r]} rows={rows} cols={cols} limit={limits.branch[j]} label={`${name} branch, map ${m.branch[j][i]}`} dim={dim || cut === j} active={view.at === 'branch' && view.row === r} window={j === 4 ? undefined : at} onOpen={() => open({ at: 'branch', row: r })} />;
              })}
              {cut === j && (
                <At x={BRANCH_X - 6} y={laneTop(j) + 20} w={56} h={102} className="dl-gone">
                  off
                </At>
              )}
            </div>
          );
        })}
        <Label x={BRANCH_X - 28} y={12} w={150} name="five branches" size={`(${rows}, ${cols}, 256) each`} strong dim={!home && view.at !== 'branch' && view.at !== 'join' && view.at !== 'off'} />
        <At x={PILE_X} y={MIDDLE - (5 * PILE_H) / 2} w={10} h={5 * PILE_H} dim={!home && view.at !== 'join' && view.at !== 'off'}>
          <div className="dl-pile" role="img" aria-label="The branches in one pile, 1,280 maps">
            {BRANCHES.map((b, j) => (
              <i key={b} style={{ background: `var(--dl-${j})`, opacity: cut === j ? 0.2 : 1 }} />
            ))}
          </div>
        </At>
        <Label x={PILE_X + 5} y={TOP + 726} w={90} name="1,280 maps" size="in one pile" dim={!home && view.at !== 'join'} />

        <Label x={JOIN_X + 22} y={12} w={70} name="1×1" size="256" dim={!home && view.at !== 'join'} />
        {columnOf(net.project, JOIN_X, limits.join, joinLit, (r) => view.at === 'join' && view.row === r, (r) => `Joined map ${m.project[r]}`, (row) => open({ at: 'join', row }))}
        <Label x={LAST_X + 22} y={12} w={70} name="3×3" size="256" dim={!home && view.at !== 'last' && view.at !== 'class'} />
        {columnOf(net.last, LAST_X, limits.last, lastLit, (r) => view.at === 'last' && view.row === r, (r) => `Last 3×3, map ${m.last[r]}`, (row) => open({ at: 'last', row }))}

        <Answer a={a} src={src} names={m.classes} view={answer} dim={!home && !answer && view.at !== 'off'} setPixel={setPixel} open={open} from={LAST_X + 44} fromMids={MIDS} />

        {view.at === 'body' && <BodyCard {...sums} col={view.col} row={view.row} x={BODY_X[view.col] + 62} />}
        {view.at === 'branch' && <BranchCard {...sums} row={view.row} onBranch={(j) => setView({ at: 'branch', row: j * 2 })} />}
        {view.at === 'join' && <JoinCard {...sums} row={view.row} />}
        {view.at === 'last' && <LastCard {...sums} row={view.row} />}
        {view.at === 'off' && <OffCard {...sums} cut={cut} onCut={setCut} />}
        {view.at === 'class' && <ClassCard {...sums} index={view.index} />}
        {view.at === 'enlarge' && <EnlargeCard a={a} index={view.index} names={m.classes} setPixel={setPixel} onIndex={(index) => setView({ at: 'enlarge', index })} onClose={back} />}
        {view.at === 'softmax' && <SoftmaxCard a={a} names={m.classes} onClose={back} />}
      </div>
    </Stage>
  );
}

function Reading({ model, id }: { model: Pack<ModelMeta>; id: string }) {
  const m = model.meta;
  const million = (v: number) => `${(v / 1e6).toFixed(2)} million`;
  const wide = m.gaps.map((g) => placesInside(33, 49, g).toFixed(1));
  const square = m.gaps.map((g) => placesInside(33, 33, g).toFixed(1));
  return (
    <>
      <h2>What is DeepLabV3?</h2>
      <div className="fn-intro">
        <div className="fn-photo-big">
          <img src={photoUrl('deeplabv3', id)} alt="" />
          <p className="xp-source">Photo: {m.photos.find((p) => p.id === id)!.credit}</p>
        </div>
        <p>
          DeepLabV3 gives every pixel of a photo a name, like <a href="#/fcn">FCN</a>. Its own idea is in the head: it looks at each place with several
          filters at once, from very narrow to very wide.
        </p>
        <p>
          Liang-Chieh Chen, George Papandreou, Florian Schroff and Hartwig Adam at Google presented it in 2017 in “Rethinking Atrous Convolution
          for Semantic Image Segmentation”. “Atrous” comes from the French “à trous”, with holes. Most people say dilated.
        </p>
      </div>
      <h2>Why gaps?</h2>
      <p>
        To name a pixel, you often need its surroundings. There are three simple ways to see more. A larger filter needs more weights. A smaller map
        loses detail. A filter with gaps needs neither: a 3×3 filter with a step of 12 reaches over 25 cells and still has nine weights for each
        input map. A full 25×25 filter would have 625.
      </p>
      <p>
        The price is that it skips everything in between. That is why the model does not trust one step size but uses several, side by side.
        The paper calls this block atrous spatial pyramid pooling, or ASPP.
      </p>
      <h2>When the gaps are too wide</h2>
      <p>
        The maps of this model are 33 cells high. A filter with a step of 36 can never reach a row above or below. In a wide photo of 33 × 49 cells
        the three filters find {wide[0]}, {wide[1]} and {wide[2]} of their nine places inside the map, on average. In a square photo it is {square[0]}, {square[1]} and{' '}
        {square[2]}. So there the widest filter does the same as a 1×1.
      </p>
      <p>
        The authors saw this too. They write that a very wide filter shrinks to its middle weight, and that is one reason for the fifth branch, the
        average of the whole picture. They use steps of 6, 12 and 18 when maps are a 16th of the photo and double them for maps of an eighth.
        Torchvision uses 12, 24 and 36 here, although these maps are a 16th.
      </p>
      <h2>The numbers</h2>
      <div className="fn-scroll">
        <table className="fn-facts">
          <tbody>
            <tr>
              <th scope="row">Weights in use</th>
              <td>{million(m.cost.params)}</td>
            </tr>
            <tr>
              <th scope="row">Of these, in the head</th>
              <td>{million(m.headParams)}</td>
            </tr>
            <tr>
              <th scope="row">In each branch with gaps, whatever its step</th>
              <td>{million(m.branchParams[1])}</td>
            </tr>
            <tr>
              <th scope="row">In the 1×1 branch and in the average branch, each</th>
              <td>{million(m.branchParams[0])}</td>
            </tr>
            <tr>
              <th scope="row">Multiplications for a photo of 520 × 520</th>
              <td>{(m.cost.mults / 1e9).toFixed(1)} billion</td>
            </tr>
            <tr>
              <th scope="row">Pixels named correctly</th>
              <td>{m.metrics.pixel_acc}%</td>
            </tr>
            <tr>
              <th scope="row">Overlap with the true areas, averaged over the classes (mean IoU)</th>
              <td>{m.metrics.miou}%</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        The last two rows are published with torchvision's weights, measured on COCO val2017 photos with the 20 Pascal VOC classes. We counted the others in the model,
        without the small extra head that only helps during training.
      </p>
      <p>
        This version has a small body. <a href="#/fcn">FCN</a> with its ResNet-50 body scores about the same and needs about 14 times as many
        multiplications.
      </p>
      <h2>The experiment: one branch off</h2>
      <p>
        We set the maps of one branch to 0 and ran the model again, five times for each photo. Without the 1×1 branch or one of the branches with gaps, at least 94%
        of the pixels keep their name. Without the average it is {pct(0.932)} for the person, {pct(0.726)} for the cat and only {pct(0.303)} for the coffee, where most of the table
        turns into background.
      </p>
      <p>
        So in these photos the model leans on the simplest branch. All three show one large thing, so this says little about street scenes with many small things. And a model
        trained without the average might have learned to do without it.
      </p>
      <h2>How to use this page</h2>
      <p>
        Point at the coloured photo to read any pixel. The five small photos in the middle show at once which places each branch reads for it. Click any picture to see its sum.
        Escape or a click on empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to
        open. The coloured photo is one more Tab stop, and there the arrow keys move the pixel.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />. The branches and the classes have colours of their
        own, always with their name.
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's DeepLabV3 with a MobileNet V3 body and its published weights. Maps, scores and the runs with a branch switched off
        were saved from PyTorch. Your browser does the sums in the cards, enlarges the 21 maps and picks the winner of every pixel. We checked
        this against PyTorch. You can explore these three photos, but not add your own. In the flower, the rocket and the temple from the other explainers this
        model finds nothing it knows, or only a speck.
      </p>
      <p>
        The model is not always right. In the photo with the space suit it calls the model of a spacecraft a bottle, and so does <a href="#/lraspp">LRASPP</a>.
      </p>
    </>
  );
}
