import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { conv1Map } from '../../engine/conv';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, colorOf, css, maxAbs, num, pct, usePack, useTheme } from '../../ui';
import { BLOCK_CARD, BlockCard, ClassCard, ConvCard, PoolCard, ReluCard } from './Cards';
import { ROWS, STAGES, buildNet, stageOf, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import './resnet.css';

type View =
  | { at: 'home' }
  | { at: 'conv'; row: number; color: number }
  | { at: 'relu'; row: number }
  | { at: 'pool'; row: number }
  | { at: 'block'; block: number; row: number }
  | { at: 'class'; index: number };

/* Board geometry, in design pixels. */
const W = 1600;
const H = 752;
const S = 40;
const TOP = 84;
const GAP = 60;
const rowY = (r: number) => TOP + r * GAP;
const midY = (r: number) => rowY(r) + S / 2;
const INPUT_X = 40;
const HOME = { conv: 176, relu: 232, pool: 288 };
const BLOCK_X = (() => {
  const xs: number[] = [];
  let x = 396;
  STAGES.forEach((s) => {
    s.forEach((b, j) => {
      xs[b] = x + j * 56;
    });
    x += (s.length - 1) * 56 + 108;
  });
  return xs;
})();
const OUT_X = BLOCK_X[15] + 106;
const inputY = (c: number) => midY(1.5 + c * 3) - 24;

const TOUR: Array<TourStep & { view: View }> = [
  { view: { at: 'home' }, title: 'This is all of ResNet-50', text: 'A photo goes in on the left. Each column is a layer, each small picture is one neuron map, and the answer comes out on the right. Blue is positive, red is negative.' },
  { view: { at: 'conv', row: 0, color: 0 }, title: 'A filter slides over the photo', text: 'A small square of weights moves over each colour of the photo. At every stop it multiplies and adds. The three results are added into one map.' },
  { view: { at: 'relu', row: 0 }, title: 'Negative values become 0', text: 'The map is brought to a steady range. Then ReLU drops everything below 0. This simple bend is what lets a network learn more than straight lines.' },
  { view: { at: 'pool', row: 0 }, title: 'The map shrinks', text: 'Max pooling keeps the largest number of each small window. The map halves in size but keeps what stood out.' },
  { view: { at: 'block', block: 5, row: 3 }, title: 'The big idea: the shortcut', text: 'The input takes two paths. The shortcut carries it across untouched. The other path works out a change. The block adds them. So a block only has to learn what to change.' },
  { view: { at: 'block', block: 5, row: 3 }, left: true, title: 'Now break it', text: 'Untick Shortcut in the card and watch the answers on the right. Then tick it again and untick Change. PyTorch ran the whole network again for each case, so the answers are real.' },
  { view: { at: 'home' }, title: 'Four stages, 16 blocks', text: 'Maps get smaller from stage to stage, and there are more of them: 256, 512, 1,024, then 2,048. Inside a stage the shortcut keeps every channel in its row.' },
  { view: { at: 'class', index: 0 }, left: true, title: 'From maps to an answer', text: 'The last maps are averaged. Each class weighs them in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('resnet/model');
  return model.pack ? <ResNet model={model.pack} /> : <>{model.gate}</>;
}

function PhotoCanvas({ pixels, size = 224 }: { pixels: Float32Array; size?: number }) {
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
function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`resnet/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

function ResNet({ model }: { model: Pack<ModelMeta> }) {
  const { photos, names } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { pack, gate } = usePack<PhotoMeta>(`resnet/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="ResNet Explainer"
      tagline="See how shortcuts let very deep networks work"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view);
        setCut(null);
      }}
      controls={
        <>
          <div className="rn-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="rn-cut" role="status">
            {cut ? (
              <>
                <span>
                  Block {cut.block + 1} runs without its <strong>{cut.path}</strong>
                </span>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                  Switch it back on
                </button>
              </>
            ) : (
              <span className="xp-muted">Click any picture to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {photo && net ? <Board model={model} photo={photo} net={net} names={names} view={view} setView={setView} cut={cut} setCut={setCut} /> : gate}
    </NetPage>
  );
}

/** Light lines from every row to every row: this layer mixes all channels. */
const Fan = memo(function Fan({ x1, x2, from, to, row, off }: { x1: number; x2: number; from: number[]; to: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => to.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});
const ALL = Array.from({ length: ROWS }, (_, r) => r);
const MIDS = ALL.map(midY);

function Scale({ x, w, limit }: { x: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={H - 56} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--soft)' }}>
        <span>{num(-limit, 1)}</span>
        <span>{num(limit, 1)}</span>
      </div>
    </At>
  );
}

function Board({ model, photo, net, names, view, setView, cut, setCut }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; net: Net; names: Record<string, string>; view: View; setView: (v: View) => void; cut: Cut; setCut: (c: Cut) => void }) {
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const conv = view.at === 'conv' ? view : null;
  const back = () => setView({ at: 'home' });
  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);

  // Opening a filter makes room for the three in-between results, and the rest of the network moves over.
  const shift = (x: number) => (conv ? 380 + ((x - HOME.conv) * (OUT_X - 380)) / (OUT_X - HOME.conv) : x);
  const cx = { conv: shift(HOME.conv), relu: shift(HOME.relu), pool: shift(HOME.pool) };
  const bx = BLOCK_X.map(shift);

  const limits = useMemo(() => {
    const top = (maps: Float32Array[]) => Math.max(...maps.map(maxAbs));
    return { conv: top(net.conv), relu: top(net.relu), blocks: STAGES.map((s) => top(s.flatMap((b) => net.blocks[b].out)) * 0.7) };
  }, [net]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);
  const parts = useMemo(() => {
    if (!conv) return null;
    const f = model.meta.filters[conv.row];
    return [0, 1, 2].map((c) => {
      const only = new Float32Array(net.input.length);
      only.set(net.input.subarray(c * 224 * 224, (c + 1) * 224 * 224), c * 224 * 224);
      return conv1Map(only, 224, net.weight, f);
    });
  }, [conv?.row, net, model]); // eslint-disable-line react-hooks/exhaustive-deps
  const partTop = parts ? Math.max(...parts.map(maxAbs)) : 1;

  // What stays bright: the opened part and what feeds it.
  const lit = (col: string, row: number): boolean => {
    switch (view.at) {
      case 'home':
        return true;
      case 'conv':
        return col === 'input' || (col === 'conv' && row === view.row);
      case 'relu':
        return row === view.row && (col === 'conv' || col === 'relu');
      case 'pool':
        return row === view.row && (col === 'relu' || col === 'pool');
      case 'block': {
        const b = view.block;
        const stageStart = net.blocks[b].projection;
        const before = b === 0 ? 'pool' : `b${b - 1}`;
        return (col === `b${b}` && row === view.row) || (col === before && (stageStart || row === view.row)) || col === 'out';
      }
      case 'class':
        return col === 'b15' || col === 'out';
    }
  };
  const { classes } = photo.meta;
  const run = cut ? photo.meta.off[cut.path][cut.block] : null;
  const probs = run ? run.probs : photo.meta.probs;
  const best = names[classes[0]];
  const top = run ? run.best : [classes[0], photo.meta.probs[0]];
  const verdict = !run
    ? `With both paths on, ResNet says ${best}, ${pct(photo.meta.probs[0])}. Untick a path to run the network without it.`
    : top[0] === classes[0]
      ? `Without the ${cut!.path} it still says ${best}: ${pct(photo.meta.probs[0])} became ${pct(top[1])}.`
      : `Without the ${cut!.path} it now says ${names[top[0]]}, ${pct(top[1])}. ${best} fell to ${pct(probs[0])}.`;
  const cardX = (col: number, w: number) => (col + S + 26 + w < OUT_X - 4 ? col + S + 26 : Math.max(10, col - w - (view.at === 'block' && net.blocks[view.block].projection ? 130 : 76)));
  const size = (n: number, c: number) => `(${n}, ${n}, ${c})`;

  return (
    <Stage width={W} height={H} label="ResNet-50, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        {!conv && <Fan x1={INPUT_X + 48} x2={cx.conv} from={[0, 1, 2].map((c) => inputY(c) + 24)} to={MIDS} row={overRow('conv')} off={!home} />}
        {conv &&
          [0, 1, 2].map((c) => (
            <g key={c}>
              <Wire d={`M${INPUT_X + 48} ${inputY(c) + 24}H190`} state="on" flow />
              <Wire d={curve(238, inputY(c) + 24, 306, midY(conv.row))} state="on" flow />
            </g>
          ))}
        {conv && <Wire d={`M328 ${midY(conv.row)}H${cx.conv}`} state="on" flow />}
        {ALL.map((r) => (
          <g key={r}>
            <Wire d={`M${cx.conv + S} ${midY(r)}H${cx.relu}`} state={view.at === 'relu' && view.row === r ? 'on' : home ? (overRow('relu') === r ? 'on' : 'idle') : 'off'} />
            <Wire d={`M${cx.relu + S} ${midY(r)}H${cx.pool}`} state={view.at === 'pool' && view.row === r ? 'on' : home ? (overRow('pool') === r ? 'on' : 'idle') : 'off'} />
          </g>
        ))}
        {STAGES.map((s, k) => (
          <g key={k}>
            <Fan
              x1={(k === 0 ? cx.pool : bx[s[0] - 1]) + S}
              x2={bx[s[0]]}
              from={MIDS}
              to={MIDS}
              row={view.at === 'block' && view.block === s[0] ? view.row : home ? overRow(`b${s[0]}`) : null}
              off={!home}
            />
            {s.slice(1).map((b) =>
              ALL.map((r) => {
                const on = (view.at === 'block' && view.block === b && view.row === r) || (home && over === `b${b}:${r}`);
                return <Wire key={`${b}-${r}`} d={`M${bx[b - 1] + S} ${midY(r)}H${bx[b]}`} state={on ? 'on' : home ? 'idle' : 'off'} width={on ? 3 : 2} />;
              }),
            )}
          </g>
        ))}
        <Fan x1={bx[15] + S} x2={OUT_X} from={MIDS} to={MIDS} row={view.at === 'class' ? view.index : home ? overRow('out') : null} off={!home} />
      </Wires>

      <Label x={INPUT_X + 24} y={30} name="photo" size="(224, 224, 3)" strong={lit('input', 0) && !home} dim={!lit('input', 0)} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={48} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!lit('input', c)} active={conv?.color === c} onOpen={conv ? () => setView({ ...conv, color: c }) : undefined} />
          <Label x={INPUT_X + 24} y={inputY(c) + 52} w={70} name={name} dim={!lit('input', c)} />
        </div>
      ))}

      {conv && parts && (
        <>
          <Label x={214} y={30} name="in between" size="(112, 112, 3)" strong />
          {parts.map((m, c) => (
            <Neuron key={c} x={190} y={inputY(c)} size={48} data={m} rows={112} cols={112} limit={partTop} label={`Result for ${['red', 'green', 'blue'][c]}`} active={conv.color === c} onOpen={() => setView({ ...conv, color: c })} />
          ))}
          <At x={306} y={midY(conv.row) - 11}>
            <span className="rn-dot">+</span>
          </At>
          <Note x={130} y={H - 90} w={190} align="center">
            Add up the three results. Click one to see its sum.
          </Note>
        </>
      )}

      {(
        [
          ['conv', 'conv1', net.conv, 112, 64, limits.conv],
          ['relu', 'relu', net.relu, 112, 64, limits.relu],
          ['pool', 'max_pool', net.pool, 56, 64, limits.relu],
        ] as const
      ).map(([col, name, maps, side, count, limit]) => (
        <div key={col}>
          <Label x={cx[col] + S / 2} y={col === 'relu' ? 54 : 30} w={90} name={name} size={col === 'relu' ? undefined : size(side, count)} strong={!home && view.at === col} dim={!home && !ALL.some((r) => lit(col, r))} />
          {maps.map((m, r) => (
            <Neuron
              key={r}
              x={cx[col]}
              y={rowY(r)}
              size={S}
              data={m}
              rows={side}
              cols={side}
              limit={limit * 0.7}
              label={`${name}, filter ${model.meta.filters[r]}`}
              dim={!lit(col, r)}
              active={view.at === col && view.row === r}
              onOver={hover(`${col}:${r}`)}
              onOpen={() => setView(col === 'conv' ? { at: 'conv', row: r, color: 0 } : { at: col, row: r })}
            />
          ))}
        </div>
      ))}

      {STAGES.map((s, k) => (
        <div key={k}>
          <Label x={(bx[s[0]] + bx[s.at(-1)!] + S) / 2} y={8} w={220} name={`Stage ${k + 1}`} size={size(net.blocks[s[0]].side, net.blocks[s[0]].width)} dim={!home && !(view.at === 'block' && stageOf(view.block) === k)} />
          {s.map((b) => (
            <div key={b}>
              <Label x={bx[b] + S / 2} y={54} w={54} name={`block ${b + 1}`} strong={view.at === 'block' && view.block === b} dim={!home && !ALL.some((r) => lit(`b${b}`, r))} />
              {net.blocks[b].out.map((m, r) => (
                <Neuron
                  key={r}
                  x={bx[b]}
                  y={rowY(r)}
                  size={S}
                  data={m}
                  rows={net.blocks[b].side}
                  cols={net.blocks[b].side}
                  limit={limits.blocks[k]}
                  label={`Block ${b + 1}, channel ${model.meta.channels[k][r]}`}
                  dim={!lit(`b${b}`, r)}
                  active={view.at === 'block' && view.block === b && view.row === r}
                  onOver={hover(`b${b}:${r}`)}
                  onOpen={() => setView({ at: 'block', block: b, row: r })}
                />
              ))}
            </div>
          ))}
        </div>
      ))}

      <Label x={OUT_X + 60} y={30} name="answer" size="(1000)" strong={view.at === 'class'} dim={!lit('out', 0)} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 6} y={rowY(j) + 5} w={W - OUT_X - 20} dim={!lit('out', j)}>
          <button type="button" data-nav="" tabIndex={-1} className="rn-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} aria-label={`${names[c]}, ${pct(probs[j])}`}>
            <span>
              {names[c]} {(j === 0 || probs[j] > 0.02) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 120, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && top[0] !== classes[0] && (
        <At x={OUT_X + 6} y={H - 66} w={W - OUT_X - 16}>
          <strong>
            Now it says {names[top[0]]}, {pct(top[1])}
          </strong>
        </At>
      )}

      {home && (
        <>
          <Scale x={cx.conv} w={96} limit={limits.conv * 0.7} />
          {STAGES.map((s, k) => (
            <Scale key={k} x={bx[s[0]]} w={Math.min(bx[s.at(-1)!] + S - bx[s[0]], 152)} limit={limits.blocks[k]} />
          ))}
          <Note x={cx.conv - 10} y={H - 26} w={900}>
            Ten channels per layer are drawn. The real layers have 64 to 2,048. Straight lines inside a stage are the shortcuts.
          </Note>
        </>
      )}

      {conv && parts && <ConvCard x={cx.conv + 70} y={Math.min(340, Math.max(70, midY(conv.row) - 160))} net={net} filter={model.meta.filters[conv.row]} color={conv.color} part={parts[conv.color]} onClose={back} />}
      {view.at === 'relu' && <ReluCard x={cardX(cx.relu, 560)} y={Math.min(360, rowY(view.row))} net={net} row={view.row} model={model} onClose={back} />}
      {view.at === 'pool' && <PoolCard x={cardX(cx.pool, 560)} y={Math.min(360, rowY(view.row))} net={net} row={view.row} onClose={back} />}
      {view.at === 'block' && <BlockCard x={cardX(bx[view.block], BLOCK_CARD)} y={Math.min(300, Math.max(76, rowY(view.row) - 130))} net={net} index={view.block} row={view.row} channel={model.meta.channels[stageOf(view.block)][view.row]} cut={cut} onCut={setCut} verdict={verdict} onClose={back} />}
      {view.at === 'class' && <ClassCard x={bx[15] - 560} y={80} model={model} photo={photo} index={view.index} onClose={back} />}
    </Stage>
  );
}

function Reading({ model, photo, credit }: { model: Pack<ModelMeta>; photo: Pack<PhotoMeta> | null; credit: string }) {
  return (
    <>
      <h2>What is ResNet?</h2>
      <div className="rn-intro">
        {photo && (
          <div className="rn-photo-big">
            <PhotoCanvas pixels={photo.get('pixels').data} size={144} />
            <p className="xp-source">Photo: {credit}</p>
          </div>
        )}
        <p>
          ResNet is a network that names what is in a picture. Before it, very deep networks got worse as layers were added, because each layer
          had to pass on everything the next one needed. ResNet gives every block a shortcut: the input is carried across and added back at the
          end. A block that has nothing useful to add can simply add almost nothing.
        </p>
        <p>
          That is why the two switches behave so differently. Without its change, a block still passes its input on. Without its shortcut,
          everything the earlier blocks found is lost, and the answer usually falls apart.
        </p>
      </div>
      <h2>How to use this page</h2>
      <p>
        Pick a photo at the top. Point at a picture to see what feeds it, and click it to see how it was made. Escape or a click on empty space
        brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key /> and for filter weights <Key scale="weight" />
      </p>
      <h2>What is real here</h2>
      <p>
        The model is torchvision's ResNet-50 with its ImageNet weights. Your browser calculates the first three layers. The 16 blocks and every
        run with a path switched off were saved from PyTorch, because the full model is too big to load here. So you can explore these five photos,
        but not add your own.
      </p>
      <h2>Five sizes</h2>
      <div className="rn-scroll">
        <table className="rn-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Blocks per stage</th>
              <th scope="col">Weights</th>
              <th scope="col">Right first time</th>
            </tr>
          </thead>
          <tbody>
            {model.meta.sizes.map((s) => (
              <tr key={s.depth}>
                <th scope="row">ResNet-{s.depth}</th>
                <td>{s.blocks.join(', ')}</td>
                <td>{(s.params / 1e6).toFixed(1)} million</td>
                <td>{s.top1.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        “Right first time” is the share of ImageNet test photos where the best guess was correct, as published with torchvision's default
        weights. The sizes were not all trained the same way.
      </p>
    </>
  );
}
