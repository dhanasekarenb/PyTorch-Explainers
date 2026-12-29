import { memo, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type Cell, type TourStep } from '../../net';
import { Choice, Key, maxAbs, pct, usePack } from '../../ui';
import { BridgeCard, CARD, EnlargeCard, LayerCard, OutCard, PoolCard, RunsCard } from './Cards';
import { H, INPUT, OUT, T, W, bottom, gridW, gridX, mid, rowMid, tile, top } from './layout';
import { STEPS, countCells, overlap, runUNet, stepOf, type Meta, type Run, type Step } from './model';
import { mapOf } from './nn';
import { useLook, whole } from './parts';
import './unet.css';

type View =
  | { at: 'home' }
  | { at: 'layer'; key: string; map: number }
  | { at: 'pool'; level: number; map: number }
  | { at: 'enlarge'; level: number; map: number }
  | { at: 'bridge'; level: number; map: number }
  | { at: 'out' }
  | { at: 'runs' };

/** A tour step may name a drawn map by its place, because the network decides which maps are drawn. */
const TOUR: Array<TourStep & { view: (m: Meta) => View; cut?: string; look?: number }> = [
  { view: () => ({ at: 'home' }), look: 0, title: 'This is all of a U-Net', text: 'A picture goes in at the top left. It is squeezed on the way down, rebuilt on the way up, and an answer for every pixel comes out at the top right. Drawn like this, it looks like a U.' },
  { view: () => ({ at: 'home' }), look: 1110, title: 'The job', text: 'The network marks the inside of every cell and leaves a gap where two cells touch, so they can be counted. Small dark rings are dust, not cells. Everything runs live in your browser.' },
  { view: (m) => ({ at: 'layer', key: 'down0.one', map: m.drawn[0][1] }), title: 'Each step is a small filter', text: 'Nine weights slide over the picture. At every stop, nine products are added, rescaled, and turned to 0 if negative. Every level does this twice.' },
  { view: (m) => ({ at: 'pool', level: 0, map: m.drawn[1][0] }), title: 'The way down', text: 'Between two levels, every 2 by 2 cells become one. The maps get smaller and there are more of them. Each cell now sees more of the picture, so it can tell a cell from a speck of dust.' },
  { view: (m) => ({ at: 'layer', key: 'down3.two', map: m.drawn[7][0] }), left: true, title: 'The bottom of the U', text: 'Here the maps are only 12 by 12. They know roughly what is where. The fine lines are gone.' },
  { view: (m) => ({ at: 'enlarge', level: 2, map: m.drawn[8][0] }), title: 'The way up', text: 'Now each cell paints a 2 by 2 square with its own learned weights. The maps grow back to the full size in three steps.' },
  { view: (m) => ({ at: 'bridge', level: 0, map: m.drawn[1][0] }), title: 'The bridges', text: 'Growing alone has to guess where the lost lines were. So each level sends its maps straight across. They are laid next to the enlarged ones, and the next layer reads both. This is the idea that made U-Net famous.' },
  { view: () => ({ at: 'home' }), cut: '2', look: 1130, title: 'Cut one bridge', text: 'Here the third bridge brings only zeros. Look at the answer on the right: the network was trained with that bridge, and now it finds cells that are not there. Use the switches at the top to cut others.' },
  { view: () => ({ at: 'runs' }), cut: '012', title: 'Which one matters most?', text: 'PyTorch ran every way to cut the bridges on 500 new pictures. The last row is another network that was trained without bridges from the start, which is the fairer comparison.' },
  { view: () => ({ at: 'out' }), left: true, title: 'An answer for every pixel', text: 'At the end, eight maps are mixed into one score per pixel. The score becomes a share from 0 to 100%. Above 50% the pixel counts as inside a cell.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('unet/model');
  return pack ? <UNet pack={pack} /> : <>{gate}</>;
}

/** The picture with every found cell in its own colour. */
const HUES = ['#e8590c', '#1c7ed6', '#2b8a3e', '#c2255c', '#7048e8', '#0b7285', '#a16207', '#d6336c', '#4263eb', '#5c940d', '#ae3ec9', '#087f5b'].map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
const Found = memo(function Found({ pixels, score, side }: { pixels: Float32Array; score: ArrayLike<number>; side: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = ref.current!.getContext('2d')!;
    const { id, big } = countCells(score, side);
    const im = g.createImageData(side, side);
    let n = 0;
    const hue = big.map((b) => (b ? HUES[n++ % HUES.length] : [120, 120, 120]));
    for (let i = 0; i < side * side; i++) {
      const c = id[i] ? hue[id[i] - 1] : null;
      for (let k = 0; k < 3; k++) im.data[i * 4 + k] = c ? pixels[i] * 0.35 + c[k] * 0.65 : pixels[i];
      im.data[i * 4 + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }, [pixels, score, side]);
  return <canvas ref={ref} width={side} height={side} aria-hidden="true" />;
});
const Thumb = ({ pixels, side }: { pixels: Float32Array; side: number }) => {
  const none = useMemo(() => new Float32Array(side * side), [side]);
  return (
    <span className="un-answer">
      <Found pixels={pixels} score={none} side={side} />
    </span>
  );
};

function UNet({ pack }: { pack: Pack<Meta> }) {
  const m = pack.meta;
  const [example, setExample] = useState(0);
  const [cut, setCut] = useState('');
  const [view, setView] = useState<View>({ at: 'home' });
  const [look, setLook] = useState<number | null>(null);
  useLook(look, W);
  const pixels = pack.get(`x${example}`).data;
  const truth = pack.get(`y${example}`).data;
  const run = useMemo(() => runUNet(pack, pixels, new Set([...cut].map(Number))), [pack, pixels, cut]);
  const found = useMemo(() => countCells(run.score, m.side).count, [run, m.side]);
  const cells = m.examples[example].cells;
  const toggle = (k: number) => setCut((c) => (c.includes(String(k)) ? c.replace(String(k), '') : [...c, k].map(String).sort().join('')));
  return (
    <NetPage
      title="U-Net Explainer"
      tagline="See how a network answers for every single pixel"
      kind="live"
      tour={TOUR}
      onTour={(s) => {
        setView(s === null ? { at: 'home' } : TOUR[s].view(m));
        setCut((s !== null && TOUR[s].cut) || '');
        setLook(s === null ? null : (TOUR[s].look ?? null));
      }}
      controls={
        <>
          <div className="un-thumbs">
            <Choice label="Picture" hideLabel value={example} onChange={setExample} options={m.examples.map((_, i) => ({ value: i, title: `Picture ${i + 1}, never used for training`, label: <Thumb pixels={pack.get(`x${i}`).data} side={m.side} /> }))} />
          </div>
          <div className="un-switches" role="group" aria-label="Bridges">
            <span className="xp-label">Bridges</span>
            {['Top', 'Second', 'Third'].map((name, k) => (
              <label key={name}>
                <input type="checkbox" checked={!cut.includes(String(k))} onChange={() => toggle(k)} />
                {name}
              </label>
            ))}
          </div>
          <span className="un-found" role="status">
            Found <b>{found}</b> {found === 1 ? 'cell' : 'cells'}, really <b>{cells}</b>
          </span>
        </>
      }
      article={<Article m={m} />}
    >
      <Board {...{ pack, run, pixels, truth, view, setView, cut, setCut, toggle, found, cells }} />
    </NetPage>
  );
}

interface BoardProps {
  pack: Pack<Meta>;
  run: Run;
  pixels: Float32Array;
  truth: Float32Array;
  view: View;
  setView: (v: View) => void;
  cut: string;
  setCut: (c: string) => void;
  toggle: (k: number) => void;
  found: number;
  cells: number;
}
const STAGE_NAME: Record<Step['role'] | 'copy', string> = { one: '3×3', two: '3×3', up: 'enlarged', copy: 'bridge' };

function Board({ pack, run, pixels, truth, view, setView, cut, setCut, toggle, found, cells }: BoardProps) {
  const m = pack.meta;
  const [over, setOver] = useState<{ key: string; row: number } | null>(null);
  const [pixel, setPixel] = useState<Cell>({ row: 40, col: 40 });
  const home = view.at === 'home' || view.at === 'runs';
  const back = () => setView({ at: 'home' });
  const gray = useMemo(() => pixels.map((v) => v / 255), [pixels]);
  const share = useMemo(() => run.score.map((z) => 1 / (1 + Math.exp(-z))), [run]);
  const limits = useMemo(() => Object.fromEntries(STEPS.map((s) => [s.key, maxAbs(run.out[s.key].d) * 0.7])), [run]);
  const isCut = (k: number) => cut.includes(String(k));

  /** Stacks that stay bright: the one that is open and what it reads. */
  const reads = (key: string): string[] => {
    const s = STEPS[stepOf(key)];
    if (key === 'down0.one') return ['input'];
    if (s.role === 'two') return [`${s.side}${s.level}.one`];
    if (s.side === 'down') return [`down${s.level - 1}.two`];
    if (s.role === 'one') return [`up${s.level}.up`, `up${s.level}.copy`];
    return [s.level === 2 ? 'down3.two' : `up${s.level + 1}.two`];
  };
  const [target, bright] = ((): [string | null, string[]] => {
    if (view.at === 'layer') return [view.key, reads(view.key)];
    if (view.at === 'pool') return [`down${view.level + 1}.one`, [`down${view.level}.two`]];
    if (view.at === 'enlarge') return [`up${view.level}.up`, reads(`up${view.level}.up`)];
    if (view.at === 'bridge') return [`up${view.level}.copy`, [`down${view.level}.two`, `up${view.level}.up`, `up${view.level}.one`]];
    if (view.at === 'out') return ['out', ['up0.two']];
    return [null, []];
  })();
  const faint = (key: string) => !home && key !== target && !bright.includes(key);
  const lit = (to: string, row?: number) => {
    if (!home) return target === to || (view.at === 'bridge' && to === `up${view.level}.one`) ? (view.at === 'layer' && row !== undefined && row !== Math.floor(m.drawn[stepOf(to)].indexOf(view.map) / 2) ? 'off' : 'on') : 'off';
    return over && over.key === to && (row === undefined || over.row === row) ? 'on' : 'idle';
  };
  const fan = (from: string, x1: number, to: string, x2: number, k: number) =>
    [0, 1, 2, 3].flatMap((a) => [0, 1, 2, 3].map((b) => <Wire key={`${from}${to}${a}${b}`} d={curve(x1, rowMid(k, a), x2, rowMid(k, b))} state={lit(to, b)} />));

  const stack = (s: Step | (Omit<Step, 'role'> & { role: 'copy' })) => {
    const k = s.level;
    const copy = s.role === 'copy';
    const data = copy ? `down${k}.two` : s.key;
    const x = gridX(s as Step);
    const out = run.out[data];
    const open = (map: number) => {
      if (copy) return setView({ at: 'bridge', level: k, map });
      if (s.role === 'up') return setView({ at: 'enlarge', level: k, map });
      setView({ at: 'layer', key: s.key, map });
    };
    const mine = (map: number) => target === s.key && 'map' in view && view.map === map;
    const off = faint(s.key);
    return (
      <div key={s.key}>
        <At x={x - 20} y={top(k) - 19} w={gridW(k) + 40} dim={off} className="un-name">
          <span data-on={target === s.key || undefined}>{STAGE_NAME[s.role]}</span>
        </At>
        {m.drawn[stepOf(data)].map((map, i) => {
          const p = tile(k, i);
          return (
            <Neuron
              key={i}
              x={x + p.x}
              y={top(k) + p.y}
              size={T[k]}
              data={mapOf(out, map)}
              rows={out.h}
              cols={out.w}
              limit={limits[data]}
              label={`${copy ? 'Over the bridge' : `${s.side === 'down' ? 'Way down' : 'Way up'}, ${STAGE_NAME[s.role]}`}, map ${map} of ${out.c}`}
              dim={off || (copy && isCut(k)) || (!home && target === s.key && !mine(map))}
              active={mine(map)}
              onOpen={() => open(map)}
              onOver={(on) => setOver(on ? { key: s.key, row: Math.floor(i / 2) } : null)}
            />
          );
        })}
        <At x={x - 20} y={bottom(k) + 2} w={gridW(k) + 40} dim={off} className="un-size">
          {copy ? (isCut(k) ? 'zeros' : `${out.c} maps`) : `${out.h}×${out.w}, ${out.c}`}
        </At>
      </div>
    );
  };

  const cardAt = (k: number, side: 'down' | 'up', role: Step['role'] | 'copy') => {
    const x = gridX({ side, level: k, role } as Step);
    return { x: side === 'down' ? x + gridW(k) + 26 : Math.max(8, gridX({ side: 'up', level: k, role: role === 'two' ? 'one' : 'copy' }) - CARD - 26), y: Math.min(k === 0 ? 40 : 190, 260) };
  };
  const common = { pack, run, onClose: back };
  const endX = (key: string) => {
    const s = STEPS[stepOf(key)];
    return gridX(s) + gridW(s.level);
  };
  const judged = m.runs[cut];

  return (
    <Stage width={W} height={H} label="U-Net, from picture to an answer for every pixel" onBack={back}>
      <Wires width={W} height={H}>
        {[0, 1, 2, 3].map((r) => (
          <Wire key={r} d={curve(INPUT.x + INPUT.w, INPUT.y + INPUT.w / 2, gridX(STEPS[0]), rowMid(0, r))} state={lit('down0.one', r)} />
        ))}
        {[0, 1, 2, 3].map((k) => (
          <g key={k}>
            {fan(`down${k}.one`, endX(`down${k}.one`), `down${k}.two`, gridX({ side: 'down', level: k, role: 'two' }), k)}
            {k < 3 && (
              <>
                {fan(`up${k}.up`, endX(`up${k}.up`), `up${k}.one`, gridX({ side: 'up', level: k, role: 'one' }), k)}
                {fan(`up${k}.one`, endX(`up${k}.one`), `up${k}.two`, gridX({ side: 'up', level: k, role: 'two' }), k)}
                {[0, 1, 2, 3].map((r) => (
                  <Wire key={r} d={`M${endX(`down${k}.two`)} ${rowMid(k, r)}H${gridX({ side: 'up', level: k, role: 'copy' })}`} state={isCut(k) ? 'off' : lit(`up${k}.copy`)} flow={!isCut(k) && (view.at === 'bridge' ? view.level === k : home)} width={1.6} color="var(--focus)" />
                ))}
                <Wire d={`M${endX(`down${k}.two`) - gridW(k) / 2} ${bottom(k) + 18}C${endX(`down${k}.two`) - gridW(k) / 2} ${mid(k + 1)} ${gridX({ side: 'down', level: k + 1, role: 'one' }) - 40} ${mid(k + 1)} ${gridX({ side: 'down', level: k + 1, role: 'one' }) - 3} ${mid(k + 1)}`} state={lit(`down${k + 1}.one`)} width={3} />
              </>
            )}
          </g>
        ))}
        {[2, 1, 0].map((k) => {
          const from = k === 2 ? 'down3.two' : `up${k + 1}.two`;
          const x1 = k === 2 ? endX(from) + 3 : endX(from) - gridW(k + 1) / 2;
          const x2 = gridX({ side: 'up', level: k, role: 'up' }) + gridW(k) / 2;
          return <Wire key={k} d={k === 2 ? `M${x1} ${mid(3)}C${x2} ${mid(3)} ${x2} ${mid(3)} ${x2} ${bottom(k) + 18}` : `M${x1} ${top(k + 1) - 21}C${x1} ${bottom(k) + 32} ${x2} ${bottom(k) + 32} ${x2} ${bottom(k) + 18}`} state={lit(`up${k}.up`)} width={3} />;
        })}
        {[0, 1, 2, 3].map((r) => (
          <Wire key={r} d={curve(endX('up0.two'), rowMid(0, r), OUT.x, 122)} state={lit('out')} />
        ))}
        <Wire d={`M${OUT.x + OUT.w / 2} 180V214`} state={lit('out')} width={2} />
        <Wire d={`M${OUT.x + OUT.w / 2} 348V382`} state={lit('out')} width={2} />
      </Wires>

      <At x={INPUT.x} y={18} className="un-side" dim={!home}>
        Way down: what is there?
      </At>
      <At x={gridX({ side: 'up', level: 0, role: 'copy' })} y={18} className="un-side" dim={!home}>
        Way up: where exactly?
      </At>
      <Neuron x={INPUT.x} y={INPUT.y} size={INPUT.w} data={gray} rows={m.side} cols={m.side} scale="gray" limit={1} label="The picture" dim={faint('input')} />
      <At x={INPUT.x} y={INPUT.y + INPUT.w + 3} w={INPUT.w} dim={faint('input')} className="un-size">
        picture, {m.side}×{m.side}
      </At>

      {STEPS.map(stack)}
      {[0, 1, 2].map((k) => stack({ key: `up${k}.copy`, side: 'up', level: k, role: 'copy' }))}

      {[0, 1, 2].map((k) => (
        <At key={k} x={gridX({ side: 'down', level: k + 1, role: 'one' }) - 104} y={mid(k + 1) - 36 + (k === 0 ? 0 : -4)} w={92} className="un-op" dim={!home && !(view.at === 'pool' && view.level === k)}>
          <button type="button" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'pool', level: k, map: m.drawn[stepOf(`down${k}.two`)][0] })}>
            max pool
          </button>
        </At>
      ))}
      {[0, 1, 2].map((k) => {
        const [a, b] = [endX(`down${k}.two`), gridX({ side: 'up', level: k, role: 'copy' })];
        return (
          <At key={k} x={(a + b) / 2 - (k === 2 ? 42 : 60)} y={mid(k) - 14} w={k === 2 ? 84 : 120} className="un-bridge" dim={!home && !(view.at === 'bridge' && view.level === k)}>
            <button type="button" data-nav="" tabIndex={-1} data-cut={isCut(k) || undefined} aria-pressed={!isCut(k)} aria-label={`Bridge at level ${k + 1}, ${isCut(k) ? 'cut. Mend it' : 'open. Cut it'}`} onClick={() => toggle(k)}>
              {k === 2 ? (isCut(k) ? 'cut' : 'bridge') : isCut(k) ? 'bridge is cut' : 'bridge'}
            </button>
          </At>
        );
      })}

      <At x={OUT.x} y={47} w={OUT.w} className="un-name" dim={faint('out')}>
        <span data-on={target === 'out' || undefined}>score</span>
      </At>
      <Neuron x={OUT.x} y={66} size={OUT.w} data={run.score} rows={m.side} cols={m.side} limit={12} label="The score of every pixel" dim={faint('out')} active={target === 'out'} onOpen={() => setView({ at: 'out' })} />
      <At x={OUT.x} y={215} w={OUT.w} className="un-name" dim={faint('out')}>
        share
      </At>
      <Neuron x={OUT.x} y={234} size={OUT.w} data={share} rows={m.side} cols={m.side} scale="share" limit={1} label="The share: how sure it is that a pixel is inside a cell" dim={faint('out')} onOpen={() => setView({ at: 'out' })} />
      <At x={OUT.x - 30} y={383} w={OUT.w + 40} className="un-name" dim={!home}>
        answer: <b>{found}</b> found
      </At>
      <At x={OUT.x} y={402} w={OUT.w} dim={!home}>
        <span className="un-answer" role="img" aria-label={`The answer: ${found} cells, each in its own colour`}>
          <Found pixels={pixels} score={run.score} side={m.side} />
        </span>
      </At>
      <At x={OUT.x - 170} y={479} w={OUT.w + 40} className="un-name" dim={!home}>
        truth: <b>{cells}</b> cells
      </At>
      <At x={OUT.x - 140} y={498} w={OUT.w} dim={!home}>
        <span className="un-answer" role="img" aria-label={`The truth: ${cells} cells`}>
          <Found pixels={pixels} score={truth} side={m.side} />
        </span>
      </At>

      <At x={14} y={470} w={300} className="un-board" dim={!home}>
        <b>{cut ? 'With these bridges cut' : 'With all bridges'}</b>
        <dl>
          <dt>This picture: overlap with the truth</dt>
          <dd>{pct(overlap(run.score, truth))}</dd>
          <dt>{m.test} new pictures: overlap</dt>
          <dd>{pct(judged.overlap)}</dd>
          <dt>{m.test} new pictures: right count</dt>
          <dd>{judged.right}</dd>
        </dl>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => setView({ at: 'runs' })}>
          Compare all ways to cut
        </button>
      </At>
      <Note x={14} y={H - 74} w={300}>
        Eight maps per layer are drawn. Below each stack: size, and how many maps there really are.
      </Note>

      {view.at === 'layer' && <LayerCard key={view.key} {...common} {...cardAt(STEPS[stepOf(view.key)].level, STEPS[stepOf(view.key)].side, STEPS[stepOf(view.key)].role)} step={STEPS[stepOf(view.key)]} map={view.map} cut={isCut(STEPS[stepOf(view.key)].level)} />}
      {view.at === 'pool' && <PoolCard {...common} x={gridX({ side: 'down', level: view.level + 1, role: 'two' }) + gridW(view.level + 1) + 26} y={view.level === 0 ? 130 : 230} level={view.level} map={view.map} />}
      {view.at === 'enlarge' && <EnlargeCard key={view.level} {...common} {...cardAt(view.level, 'up', 'up')} level={view.level} map={view.map} />}
      {view.at === 'bridge' && <BridgeCard key={view.level} {...common} {...cardAt(view.level, 'up', 'copy')} step={STEPS[stepOf(`up${view.level}.one`)]} map={view.map} cut={isCut(view.level)} onCut={() => toggle(view.level)} />}
      {view.at === 'out' && <OutCard {...common} x={gridX({ side: 'up', level: 0, role: 'one' }) - CARD - 20} y={40} at={pixel} onAt={setPixel} />}
      {view.at === 'runs' && <RunsCard x={420} y={90} meta={m} now={cut} onPick={setCut} onClose={back} />}
    </Stage>
  );
}

function Article({ m }: { m: Meta }) {
  const all = m.runs[''];
  return (
    <>
      <h2>What is a U-Net?</h2>
      <p>
        A U-Net gives an answer for every pixel, not one answer for the whole picture. It was made in 2015 by Olaf Ronneberger, Philipp Fischer and
        Thomas Brox to find cells in microscope pictures. Networks of this shape are now used for many jobs where a picture goes in and a picture of the
        same size comes out.
      </p>
      <h2>Why go down and up again?</h2>
      <p>
        One small filter sees only a few pixels. That is enough to find an edge, but not to know if the edge belongs to a cell or to dust. On the way
        down the maps shrink, so each cell of a map covers more of the picture. On the way up the maps grow back, because the answer must have the size
        of the picture.
      </p>
      <h2>Why the bridges?</h2>
      <p>
        Shrinking throws away where things were exactly. Each bridge carries the maps from before the shrinking to the level of the same size on the way
        up. There they are laid next to the enlarged maps. <a href="#/densenet">DenseNet</a> joins maps in the same way, while{' '}
        <a href="#/resnet">ResNet</a> adds them.
      </p>
      <h2>Does it really need them?</h2>
      <p>
        If you cut a bridge in this trained network, the marked area always gets worse, because the network learned to count on it. The number of cells is
        another story: without the top bridge it counted {m.runs['0'].right} of {m.test} pictures right, with all bridges {all.right}. And a network that
        breaks when you cut something does not prove that the part is needed. So we trained a second network of the same shape without any bridge. On {m.test} new pictures the one with bridges overlaps{' '}
        {pct(all.overlap)} with the truth and counts {all.right} pictures right. The one without overlaps {pct(m.without.overlap)} and counts{' '}
        {m.without.right} right. Each was trained once, so small differences can be luck.
      </p>
      <p>
        The size matters too. Before this small network we tried a wider one, and there the bridges did not help with counting: without them it counted
        499 of 500 pictures right, with them 464. We then chose the smaller network for this page. So these pictures are easy enough that a big network
        can do without bridges, and this page does not prove that every U-Net needs them.
      </p>
      <h2>What is real here</h2>
      <p>
        We drew the pictures with a program: {whole(m.train)} for training and {m.test} for testing. They are not real microscope pictures. The network
        was trained for this page in PyTorch on {whole(m.steps)} batches of {m.batch} pictures, which took {m.seconds} seconds on a small
        graphics card. Your browser runs the whole network, and we checked its numbers against PyTorch. The table of cuts was made in PyTorch.
      </p>
      <div className="un-scroll">
        <table className="un-read">
          <thead>
            <tr>
              <td />
              <th scope="col">This network</th>
              <th scope="col">The paper's</th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ['Picture', `${m.side} × ${m.side}`, '572 × 572'],
                ['Levels', m.widths.length, 5],
                ['Maps per level', m.widths.join(', '), '64, 128, 256, 512, 1,024'],
                ['Bridges', 3, 4],
                ['Learned numbers', whole(m.params), 'about 31 million'],
              ] as const
            ).map(([n, a, b]) => (
              <tr key={n}>
                <th scope="row">{n}</th>
                <td>{a}</td>
                <td>{b}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Two details differ from the paper. Ours adds a border of zeros before each filter, so maps keep their size and nothing has to be cropped at a
        bridge. It also rescales after each filter with batch norm.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a picture and cut or mend bridges at the top. Click any small picture to see its sum. Escape or a click on empty space goes back. With a
        keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for weights <Key scale="weight" low="negative" high="positive" /> and for shares <Key scale="share" />
      </p>
      <p>
        More networks that answer for every pixel: <a href="#/fcn">FCN</a>, <a href="#/deeplabv3">DeepLabV3</a> and <a href="#/lraspp">LRASPP</a>. A
        very large U-Net sits inside <a href="#/stable-diffusion">Stable Diffusion</a>.
      </p>
    </>
  );
}
