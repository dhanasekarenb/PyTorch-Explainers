import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type NeuronProps, type TourStep } from '../../net';
import { Choice, colorOf, css, maxAbs, num, pct, reducedMotion, usePack, useTheme } from '../../ui';
import { Reading } from './Article';
import { BlockCard, ClassCard, PatchCard, ShrinkCard, cutName, type Tab } from './Cards';
import { FIRST, ROWS, buildNet, runOf, type Cut, type ModelMeta, type Net, type PhotoMeta } from './data';
import { AVG_X, BOTTOM, GAP, H, INPUT_X, OUT_X, PATCH_X, S, SMALL, TOP, W, cardX, hop, layout, mid } from './layout';
import { PhotoCanvas } from './PhotoCanvas';
import './convnext.css';

type View =
  | { at: 'home' }
  | { at: 'patch'; row: number }
  | { at: 'shrink'; index: number; row: number }
  | { at: 'block'; block: number; tab: Tab; row: number }
  | { at: 'class'; index: number };

const TOUR: Array<TourStep & { view: View; cut?: Cut }> = [
  { view: { at: 'home' }, title: 'This is all of ConvNeXt', text: 'A photo goes in on the left and the answer comes out on the right. In between are 18 blocks in four stages. It is made of filters only, but it borrows its plan from Transformers. Blue is positive, red is negative.' },
  { view: { at: 'patch', row: 3 }, title: 'Cut the photo into patches', text: 'The first idea from Transformers: no sliding window. The photo is cut into squares of 4 by 4 pixels, and each filter turns a square into one number.' },
  { view: { at: 'block', block: 1, tab: 'filter', row: 3 }, title: 'Look around with a large filter', text: 'Block 2 is open. A 7×7 filter slides over each map alone. This is the only step that lets a place see its neighbours. In a Transformer, attention does this job.' },
  { view: { at: 'block', block: 1, tab: 'norm', row: 3 }, title: 'Layer norm', text: 'At every place, the numbers of all 96 maps are brought to a steady range together. ResNet uses batch norm; Transformers use layer norm, and so does ConvNeXt, once per block.' },
  { view: { at: 'block', block: 1, tab: 'widen', row: 3 }, title: 'Mix the maps: widen', text: 'Now each place works on its own. Its 96 numbers become 384, and every new number is a sum over all 96. GELU then bends the result softly.' },
  { view: { at: 'block', block: 1, tab: 'narrow', row: 3 }, title: 'And narrow again', text: 'A second sum brings the 384 numbers back to 96. Widening by 4, a bend, narrowing: the second half of a Transformer block has the same plan.' },
  { view: { at: 'block', block: 1, tab: 'add', row: 3 }, title: 'Scale, then add', text: 'Each map has one learned number for how strongly it may change. Then the shortcut adds the input, as in ResNet. The lines over the top of the board are these shortcuts.' },
  { view: { at: 'block', block: 1, tab: 'compare', row: 3 }, left: true, title: 'Next to its relatives', text: 'Yellow steps let places see each other, grey ones mix maps. ResNet does both at once in its 3×3 filters. ConvNeXt keeps them apart, as a Transformer does.' },
  { view: { at: 'block', block: 1, tab: 'break', row: 3 }, cut: { block: 'all', mode: 'k3' }, left: true, title: 'Now make the filters small', text: 'PyTorch ran the network again with only the middle 3×3 of every 7×7 filter. The espresso survives this. Now pick the flower at the top: its answer changes.' },
  { view: { at: 'class', index: 0 }, left: true, title: 'From maps to an answer', text: 'The last 768 maps are averaged to one number each. Every class weighs these numbers in its own way, and softmax turns the scores into shares that add up to 100%.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('convnext/model');
  return model.pack ? <ConvNeXt model={model.pack} /> : <>{model.gate}</>;
}

function Thumb({ id }: { id: string }) {
  const { pack } = usePack<PhotoMeta>(`convnext/${id}`);
  return pack ? <PhotoCanvas pixels={pack.get('pixels').data} size={40} /> : <canvas width={40} height={40} aria-hidden="true" />;
}

function ConvNeXt({ model }: { model: Pack<ModelMeta> }) {
  const { photos } = model.meta;
  const [id, setId] = useState(photos[1].id);
  const { pack, gate } = usePack<PhotoMeta>(`convnext/${id}`);
  const last = useRef<Pack<PhotoMeta> | null>(null);
  if (pack) last.current = pack;
  const photo = last.current;
  const net = useMemo(() => photo && buildNet(model, photo), [model, photo]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [open, setOpen] = useState(1);
  const [cut, setCut] = useState<Cut>(null);
  return (
    <NetPage
      title="ConvNeXt Explainer"
      tagline="See a filter network rebuilt with ideas from Transformers"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setOpen(1);
        setCut(t?.cut ?? null);
      }}
      controls={
        <>
          <div className="cx-photos">
            <Choice label="Photo" hideLabel value={id} onChange={setId} options={photos.map((p) => ({ value: p.id, title: p.id, label: <Thumb id={p.id} /> }))} />
          </div>
          <div className="cx-cut" role="status">
            {cut ? (
              <>
                <span>{cutName(cut)}</span>
                <button type="button" className="xp-btn" onClick={() => setCut(null)}>
                  Repair it
                </button>
              </>
            ) : (
              <span className="xp-muted">Click a number to open that block. Click a picture to see how it was made</span>
            )}
          </div>
        </>
      }
      article={<Reading model={model} photo={photo} credit={photos.find((p) => p.id === id)!.credit} />}
    >
      {photo && net ? <Board {...{ model, photo, net, view, setView, open, setOpen, cut, setCut }} /> : gate}
    </NetPage>
  );
}

const MIDS = Array.from({ length: ROWS }, (_, r) => mid(r));
const inputY = (c: number) => mid(1.5 + c * 3) - 22;

/** Lines from every map to every map: the layer mixes all of them. */
const Fan = memo(function Fan({ x1, x2, from = MIDS, row, off }: { x1: number; x2: number; from?: number[]; row: number | null; off: boolean }) {
  return (
    <>
      {from.flatMap((a, i) => MIDS.map((b, j) => <Wire key={`${i}-${j}`} d={curve(x1, a, x2, b)} state={row === j ? 'on' : off || row !== null ? 'off' : 'idle'} />))}
    </>
  );
});
/** Straight lines: each map goes on alone. */
function Rows({ x1, x2, row, off }: { x1: number; x2: number; row: number | null; off: boolean }) {
  return (
    <>
      {MIDS.map((y, r) => (
        <Wire key={r} d={`M${x1} ${y}H${x2}`} state={row === r ? 'on' : off ? 'off' : 'idle'} width={row === r ? 3 : 1.5} />
      ))}
    </>
  );
}

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const all = maps.reduce((t, m) => t + m.length, 0);
  const step = Math.max(1, Math.floor(all / 20000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.985)] || 1;
}

function Scale({ x, w, limit }: { x: number; w: number; limit: number }) {
  const { dark } = useTheme();
  const stops = [-1, -0.5, 0, 0.5, 1].map((s) => css(colorOf(s, 'signed', dark))).join(', ');
  return (
    <At x={x} y={BOTTOM + 46} w={w}>
      <div style={{ height: 6, background: `linear-gradient(90deg, ${stops})` }} />
      <div className="cx-scale">
        <span>{num(-limit, limit < 10 ? 1 : 0)}</span>
        <span>{num(limit, limit < 10 ? 1 : 0)}</span>
      </div>
    </At>
  );
}

type Step = 'filter' | 'norm' | 'wide' | 'gelu' | 'narrow';
const STEP_TAB: Record<Step, Tab> = { filter: 'filter', norm: 'norm', wide: 'widen', gelu: 'gelu', narrow: 'narrow' };

interface BoardProps {
  model: Pack<ModelMeta>;
  photo: Pack<PhotoMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  open: number;
  setOpen: (k: number) => void;
  cut: Cut;
  setCut: (c: Cut) => void;
}
function Board({ model, photo, net, view, setView, open, setOpen, cut, setCut }: BoardProps) {
  const m = model.meta;
  const [over, setOver] = useState<string | null>(null);
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const here = view.at === 'block' ? view : null;
  const tab = here?.tab;
  const card = !!here;
  const places = useMemo(() => layout(m.blocks, open, card), [m, open, card]);

  // Opening a block with the keyboard moves the focus into it.
  const focusOn = useRef<string | null>(null);
  useEffect(() => {
    if (focusOn.current) document.querySelector<HTMLElement>(focusOn.current)?.focus({ preventScroll: true });
    focusOn.current = null;
  }, [open]);
  const openBlock = (k: number, focus: boolean) => {
    if (focus) focusOn.current = `[data-col="${k}.filter"] button`;
    setOpen(k);
    setView({ at: 'home' });
  };
  const openPart = (block: number, t: Tab, row: number) => {
    // A card can only change its own block, so opening another one repairs the network.
    if (cut && cut.block !== 'all' && cut.block !== block) setCut(null);
    setOpen(block);
    setView({ at: 'block', block, tab: t, row });
  };

  const limits = useMemo(() => {
    // The sums of one map share a scale through their whole stage, so a row can be compared from left to right.
    const stages = FIRST.map((_, s) => MIDS.map((_, r) => strong(net.blocks.filter((b) => b.stage === s).flatMap((b) => [b.input[r], b.out[r]]))));
    return {
      patch: net.patch.maps.map((map) => strong([map])),
      thin: stages,
      steps: net.blocks.map((b) => ({ filter: strong(b.filtered), norm: strong(b.norm), wide: strong(b.wideMaps), gelu: strong(b.active), narrow: strong(b.narrow) })),
    };
  }, [net]);
  const planes = useMemo(() => [0, 1, 2].map((c) => Float32Array.from({ length: 224 * 224 }, (_, i) => photo.get('pixels').data[i * 3 + c] / 255)), [photo]);

  const hover = (key: string) => (on: boolean) => setOver((o) => (on ? key : o === key ? null : o));
  const overRow = (col: string) => (home && over?.startsWith(`${col}:`) ? Number(over.split(':')[1]) : null);
  /** The column a block reads. */
  const fromCol = (k: number) => (k === 0 ? 'patch' : places[k].shrink !== null ? `s${m.blocks[k].stage - 1}` : `${k - 1}.out`);

  /** What stays bright: the opened part and what feeds it. */
  const lit = (col: string, row = -1): boolean => {
    if (view.at === 'home') return true;
    const mine = row < 0 || ('row' in view && row === view.row);
    switch (view.at) {
      case 'patch':
        return col === 'input' || (col === 'patch' && mine);
      case 'shrink':
        return col === `${FIRST[view.index + 1] - 1}.out` || (col === `s${view.index}` && mine);
      case 'class':
        return col === '17.out' || col === 'avg' || col === 'out';
      case 'block': {
        const k = view.block;
        const from = fromCol(k);
        const reads: Partial<Record<Tab, [all: string[], one: string[]]>> = {
          filter: [[], [from, `${k}.filter`]],
          norm: [[`${k}.filter`], [`${k}.norm`]],
          widen: [[`${k}.norm`], [`${k}.wide`]],
          gelu: [[], [`${k}.wide`, `${k}.gelu`]],
          narrow: [[`${k}.gelu`], [`${k}.narrow`]],
          add: [[], [from, `${k}.narrow`, `${k}.out`]],
        };
        const r = reads[view.tab];
        if (r) return r[0].includes(col) || (r[1].includes(col) && mine);
        return col === from || col.startsWith(`${k}.`) || (view.tab === 'break' && col === 'out');
      }
    }
  };

  /** The place a card explains, marked on the maps it reads and makes. */
  const mark = (col: string): NeuronProps['window'] => {
    if (view.at === 'shrink') {
      const s = net.shrinks[view.index];
      if (col === `s${view.index}`) return { row: s.row, col: s.col };
      if (col === `${FIRST[view.index + 1] - 1}.out`) return { row: s.row * 2, col: s.col * 2, h: 2, w: 2 };
    }
    if (!here) return undefined;
    const k = here.block;
    const [row, c] = photo.meta.spots[k];
    const on = { norm: ['filter', 'norm'], widen: ['norm', 'wide'], narrow: ['gelu', 'narrow'] }[here.tab as 'norm'];
    return on?.some((s) => col === `${k}.${s}`) ? { row, col: c } : undefined;
  };

  // On a screen that shows only part of the board, bring the open block into view. Cards do this for themselves.
  const anchor = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const stage = anchor.current?.closest('.nx-stage');
    if (!home || !stage || stage.scrollWidth <= stage.clientWidth + 1) return;
    stage.scrollTo({ left: open <= 1 ? 0 : ((places[open].from - 60) * stage.scrollWidth) / W, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps

  const { classes } = photo.meta;
  const run = runOf(photo.meta, cut);
  const probs = run ? run.probs : photo.meta.probs;
  const o = places[open].open!;
  const at = places[open];
  const right = (k: number) => places[k].out + SMALL;
  const rowOn = (tabs: Tab[], col: string) => (here && tabs.includes(here.tab) ? here.row : overRow(`${open}.${col}`));
  const outY = (r: number) => mid(r) - SMALL / 2;

  return (
    <Stage width={W} height={H} label="ConvNeXt, from photo to answer" onBack={back}>
      <Wires width={W} height={H}>
        <Fan x1={INPUT_X + 44} x2={PATCH_X} from={INPUTS} row={view.at === 'patch' ? view.row : overRow('patch')} off={!home} />
        {places.map((p, k) => {
          const s = m.blocks[k].stage - 1;
          return (
            <g key={k}>
              {p.shrink !== null && <Fan x1={right(k - 1)} x2={p.shrink} row={view.at === 'shrink' && view.index === s ? view.row : overRow(`s${s}`)} off={!home} />}
              {k !== open && <Rows x1={p.from} x2={p.out} row={overRow(`${k}.out`)} off={!home} />}
            </g>
          );
        })}
        {places.map((p, k) => {
          const x1 = k === 0 ? PATCH_X + S - 8 : p.from - SMALL / 2 + 4;
          const x2 = p.out + SMALL / 2 - 4;
          const on = here?.block === k && (tab === 'add' || tab === 'compare' || tab === 'break');
          const gone = cut?.mode === 'shortcut' && cut.block === k;
          return <path key={k} d={hop(x1, x2)} className="cx-hop" data-dim={(!home && !on) || undefined} data-gone={gone || undefined} data-on={(tab === 'add' && on) || undefined} />;
        })}
        <Rows x1={at.from} x2={o.filter} row={rowOn(['filter'], 'filter')} off={!home} />
        <Rows x1={o.filter + S} x2={o.norm} row={rowOn(['norm'], 'norm')} off={!home} />
        <Fan x1={o.norm + S} x2={o.wide} row={rowOn(['widen'], 'wide')} off={!home} />
        <Rows x1={o.wide + S} x2={o.gelu} row={rowOn(['gelu'], 'gelu')} off={!home} />
        <Fan x1={o.gelu + S} x2={o.narrow} row={rowOn(['narrow'], 'narrow')} off={!home} />
        <Rows x1={o.narrow + S} x2={at.out} row={rowOn(['add'], 'out')} off={!home} />
        <Rows x1={right(17)} x2={AVG_X} row={overRow('avg')} off={!home && view.at !== 'class'} />
        <Fan x1={AVG_X + 14} x2={OUT_X} row={view.at === 'class' ? view.index : overRow('out')} off={!home} />
      </Wires>
      <span ref={anchor} hidden className="cx-anchor" />

      <Label x={INPUT_X + 24} y={4} w={92} name="Photo" size="(224, 224, 3)" strong={view.at === 'patch'} dim={!lit('input')} />
      {['Red', 'Green', 'Blue'].map((name, c) => (
        <div key={name}>
          <Neuron x={INPUT_X} y={inputY(c)} size={44} data={planes[c]} rows={224} cols={224} scale="gray" limit={1} label={`${name} part of the photo`} dim={!lit('input')} />
          <Label x={INPUT_X + 22} y={inputY(c) + 46} w={60} name={name} dim={!lit('input')} />
        </div>
      ))}
      <Label x={PATCH_X + S / 2} y={4} w={84} name="Patches" size="(56, 56, 96)" strong={view.at === 'patch'} dim={!lit('patch')} />
      <Label x={PATCH_X + S / 2} y={BOTTOM + 5} w={76} name="4×4 filter" size="96 maps" dim={!lit('patch')} />
      {net.patch.maps.map((map, r) => (
        <Neuron key={r} x={PATCH_X} y={TOP + r * GAP} size={S} data={map} rows={56} cols={56} limit={limits.patch[r]} label={`Patch layer, map ${m.thin[0][r]}`} dim={!lit('patch', r)} active={view.at === 'patch' && view.row === r} onOver={hover(`patch:${r}`)} onOpen={() => setView({ at: 'patch', row: r })} />
      ))}

      {FIRST.map((first, s) => {
        const end = (FIRST[s + 1] ?? m.blocks.length) - 1;
        const x1 = s === 0 ? places[0].from + 6 : places[first].shrink!;
        const x2 = right(end);
        const { side, maps } = m.blocks[first];
        const mine = !!here && m.blocks[here.block].stage === s;
        return (
          <div key={s}>
            <Label x={(x1 + x2) / 2} y={4} w={100} name={`Stage ${s + 1}`} size={`(${side}, ${side}, ${maps})`} strong={mine} dim={!home && !mine} />
            <At x={x1} y={38} w={x2 - x1} h={5} className="cx-brace" dim={!home && !mine} />
          </div>
        );
      })}

      {net.shrinks.map((s, i) => {
        const x = places[FIRST[i + 1]].shrink!;
        return (
          <div key={i}>
            <Label x={x + SMALL / 2} y={BOTTOM + 5} w={52} name="shrink" dim={!lit(`s${i}`)} strong={view.at === 'shrink' && view.index === i} />
            {s.maps.map((map, r) => (
              <Neuron key={r} x={x} y={outY(r)} size={SMALL} data={map} rows={s.side} cols={s.side} limit={limits.thin[i + 1][r]} label={`Shrinking layer ${i + 1}, map ${m.thin[i + 1][r]}`} dim={!lit(`s${i}`, r)} active={view.at === 'shrink' && view.index === i && view.row === r} window={mark(`s${i}`)} onOver={hover(`s${i}:${r}`)} onOpen={() => setView({ at: 'shrink', index: i, row: r })} />
            ))}
          </div>
        );
      })}

      {net.blocks.map((b, k) => {
        const p = places[k];
        const isOpen = k === open;
        const name = `Block ${k + 1}`;
        const steps: Array<[Step, string, string, Float32Array[], number]> = isOpen
          ? [
              ['filter', '7×7 filter', `${b.maps} maps`, b.filtered, limits.steps[k].filter],
              ['norm', 'norm', '', b.norm, limits.steps[k].norm],
              ['wide', 'widen', `${b.wide.toLocaleString('en')} maps`, b.wideMaps, limits.steps[k].wide],
              ['gelu', 'GELU', '', b.active, limits.steps[k].gelu],
              ['narrow', 'narrow', `${b.maps} maps`, b.narrow, limits.steps[k].narrow],
            ]
          : [];
        return (
          <div key={k}>
            {isOpen ? (
              <Label x={(o.filter + p.out + SMALL) / 2} y={52} w={90} name={name} strong dim={!home && here?.block !== k} />
            ) : (
              <At x={p.out + SMALL / 2 - 16} y={50} w={32} className="nx-label cx-number" dim={!home}>
                <button type="button" data-nav="" tabIndex={-1} aria-label={`Open ${name.toLowerCase()}`} title={`Open ${name.toLowerCase()}`} onClick={(ev) => openBlock(k, ev.detail === 0)}>
                  <b>{k + 1}</b>
                </button>
              </At>
            )}
            {steps.map(([col, label, count, maps, limit]) => (
              <div key={col} data-col={`${k}.${col}`}>
                <Label x={o[col] + S / 2} y={BOTTOM + 5} w={74} name={label} size={count} strong={!home && lit(`${k}.${col}`)} dim={!lit(`${k}.${col}`)} />
                {maps.map((map, r) => (
                  <Neuron
                    key={r}
                    x={o[col]}
                    y={TOP + r * GAP}
                    size={S}
                    data={map}
                    rows={b.side}
                    cols={b.side}
                    limit={limit}
                    label={`${name}, ${label}, map ${col === 'wide' || col === 'gelu' ? b.wides[r] : b.channels[r]}`}
                    dim={!lit(`${k}.${col}`, r)}
                    active={here?.block === k && tab === STEP_TAB[col] && here.row === r}
                    window={mark(`${k}.${col}`)}
                    onOver={hover(`${k}.${col}:${r}`)}
                    onOpen={() => openPart(k, STEP_TAB[col], r)}
                  />
                ))}
              </div>
            ))}
            {isOpen && <Label x={p.out + SMALL / 2} y={BOTTOM + 5} w={44} name="sum" strong={!home && lit(`${k}.out`)} dim={!lit(`${k}.out`)} />}
            {b.out.map((map, r) => (
              <Neuron
                key={r}
                x={p.out}
                y={outY(r)}
                size={SMALL}
                data={map}
                rows={b.side}
                cols={b.side}
                limit={limits.thin[b.stage][r]}
                label={`${name}, sum, map ${b.channels[r]}`}
                dim={!lit(`${k}.out`, r)}
                active={here?.block === k && tab === 'add' && here.row === r}
                window={mark(`${k}.out`)}
                onOver={hover(`${k}.out:${r}`)}
                onOpen={() => openPart(k, 'add', r)}
              />
            ))}
          </div>
        );
      })}

      <Label x={AVG_X + 7} y={BOTTOM + 5} w={60} name="average" size="768" dim={!lit('avg')} />
      <Average values={net.average} dim={!lit('avg')} />
      <Label x={OUT_X + 62} y={4} w={90} name="Answer" size="(1000)" strong={view.at === 'class'} dim={!lit('out')} />
      {classes.map((c, j) => (
        <At key={c} x={OUT_X + 5} y={TOP + j * GAP} w={W - OUT_X - 9} dim={!lit('out')}>
          <button type="button" data-nav="" tabIndex={-1} className="cx-out" data-on={(view.at === 'class' && view.index === j) || undefined} onClick={() => setView({ at: 'class', index: j })} onPointerEnter={() => setOver(`out:${j}`)} onPointerLeave={() => setOver(null)} onFocus={() => setOver(`out:${j}`)} onBlur={() => setOver(null)} aria-label={`${m.names[c]}, ${pct(probs[j])}`}>
            <span>
              {m.names[c]} {(j === 0 || probs[j] >= 0.01) && <span className="xp-num">{pct(probs[j])}</span>}
            </span>
            <i style={{ width: 126, transform: `scaleX(${Math.max(0.006, probs[j])})` }} />
          </button>
        </At>
      ))}
      {run && run.best[0] !== classes[0] && (
        <At x={OUT_X + 5} y={BOTTOM + 8} w={W - OUT_X - 9} className="cx-now">
          Now it says {m.names[run.best[0]]}, {pct(run.best[1])}
        </At>
      )}

      {home && (
        <>
          {(['filter', 'norm', 'wide', 'gelu', 'narrow'] as const).map((col) => (
            <Scale key={col} x={o[col]} w={S} limit={limits.steps[open][col]} />
          ))}
          <Note x={PATCH_X} y={BOTTOM + 86} w={980}>
            Ten maps of every layer are drawn; the real counts stand next to the names. In the small columns a row is one map through a whole stage. Where no scale is given, each row has its own colour strength. A line over the top is a shortcut.
          </Note>
        </>
      )}

      {view.at === 'patch' && <PatchCard x={PATCH_X + S + 20} y={TOP - 2} net={net} row={view.row} filter={m.thin[0][view.row]} onClose={back} />}
      {view.at === 'shrink' && <ShrinkCard x={cardX({ ...places[FIRST[view.index + 1]], out: places[FIRST[view.index + 1]].shrink! }, false)} y={TOP - 2} net={net} index={view.index} row={view.row} channel={m.thin[view.index + 1][view.row]} limit={limits.thin[view.index + 1][view.row]} onClose={back} />}
      {here && (
        <BlockCard
          x={cardX(at, tab === 'break')}
          y={TOP - 2}
          {...{ model, photo, net, cut }}
          block={here.block}
          tab={here.tab}
          row={here.row}
          limits={{ ...limits.steps[here.block], thin: limits.thin[m.blocks[here.block].stage][here.row] }}
          onTab={(t) => setView({ ...here, tab: t })}
          onCut={setCut}
          onClose={back}
        />
      )}
      {view.at === 'class' && <ClassCard x={places[17].out - 14 - 520} y={62} model={model} photo={photo} index={view.index} cut={!!cut} onClose={back} />}
    </Stage>
  );
}
const INPUTS = [0, 1, 2].map((c) => inputY(c) + 22);

/** One number per map: the average, drawn as one cell. */
function Average({ values, dim }: { values: number[]; dim: boolean }) {
  const { dark } = useTheme();
  const top = maxAbs(values);
  return (
    <>
      {values.map((v, r) => (
        <At key={r} x={AVG_X} y={mid(r) - 7} w={14} h={14} dim={dim}>
          <span className="cx-avg" role="img" aria-label={`Average ${num(v)}`} title={num(v)} style={{ background: css(colorOf(v / top, 'signed', dark)) }} />
        </At>
      ))}
    </>
  );
}
