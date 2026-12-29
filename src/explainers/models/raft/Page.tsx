import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { At, Label, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, Player, maxAbs, num, usePack } from '../../ui';
import { BlockCard, ContextCard, EnlargeCard, ErrorBars, FilterCard, LookCard, MatchCard, PlaceCard, TryCard, UpdateCard, type LookTab, type TryTab } from './Cards';
import { CELL, COLS, FH, FIRST, FW, MAPS, PLACES, REACH, ROWS, SIDE, buildNet, centre, levelSize, longest, lookup, missed, trueField, truth, type ModelMeta, type Net, type PairMeta, type Place } from './data';
import { Arrows, Frame, Motion, Spot, Wheel, placeUnder } from './Pics';
import './raft.css';

type View =
  | { at: 'home' }
  | { at: 'place' }
  | { at: 'filter'; frame: number; row: number }
  | { at: 'block'; stage: number; frame: number; row: number }
  | { at: 'match' }
  | { at: 'look'; level: number; tab: LookTab }
  | { at: 'context' }
  | { at: 'update'; row: number }
  | { at: 'enlarge' }
  | { at: 'try'; tab: TryTab };

const TOUR: Array<TourStep & { view: View; step: number; id?: string }> = [
  { view: { at: 'home' }, step: 12, title: 'This is all of RAFT', text: 'Two frames go in on the left. On the right comes the motion of every pixel: how far it moved and in which direction. The colour is the direction, and a stronger colour is a longer way.' },
  { view: { at: 'place' }, step: 12, title: 'Follow one place', text: 'The marked square is followed through the whole picture. Click any other place in frame 1 to follow that one. We made frame 2 by moving frame 1, so the true motion is known.' },
  { view: { at: 'filter', frame: 0, row: 1 }, step: 12, title: 'Describe both frames', text: 'One encoder reads both frames with the same weights. It starts with 7×7 filters. At the end each square of 8 by 8 pixels is described by 128 numbers.' },
  { view: { at: 'match' }, step: 12, left: true, title: 'Compare everything with everything', text: 'Do two places look alike? Multiply their 128 numbers in pairs and add up. RAFT does this once for all pairs of places in the two frames. This is the match volume.' },
  { view: { at: 'look', level: 1, tab: 'halve' }, step: 12, left: true, title: 'The same scores at four sizes', text: 'The scores are averaged to smaller maps. A small window on a small map covers a large part of the frame, so big motion can be found too.' },
  { view: { at: 'home' }, step: 1, title: 'Start with “nothing moves”', text: 'The first guess is no motion at all. Then the box in the middle runs again and again. Press Next above the board, or Play, and watch the motion on the right get better.' },
  { view: { at: 'look', level: 0, tab: 'look' }, step: 2, left: true, title: 'Look around the guess', text: 'Each update reads the scores only near the current guess, 7 by 7 points in each of the four sizes. If the guess moves, the windows move with it.' },
  { view: { at: 'update', row: 0 }, step: 2, title: 'Improve the guess', text: 'A small memory with gates, as in a GRU, takes the scores in and answers with a change: move the guess a bit this way. The same weights are used in every update.' },
  { view: { at: 'enlarge' }, step: 12, title: 'One motion for every pixel', text: 'The guess is 8 times smaller than the frame. To get a motion for each pixel, the four nearest guesses are mixed. Compare the result with the true motion below.' },
  { view: { at: 'try', tab: 'steps' }, step: 12, title: 'How many updates are enough?', text: 'Move the slider. The first few updates do most of the work. After that the guess settles and hardly changes, even with twice as many updates.' },
  { view: { at: 'try', tab: 'far' }, step: 12, id: 'flower', title: 'How big may a motion be?', text: 'Here the whole photo moves further and further. These are real runs too. The network follows a surprisingly long way, and then it loses the flower. Try the smaller moves, or another photo.' },
];

export default function Page() {
  const model = usePack<ModelMeta>('raft/model');
  return model.pack ? <Raft model={model.pack} /> : <>{model.gate}</>;
}

function Raft({ model }: { model: Pack<ModelMeta> }) {
  const { pairs, usual } = model.meta;
  const [id, setId] = useState(pairs[0].id);
  const { pack, gate } = usePack<PairMeta>(`raft/${id}`);
  const last = useRef<{ id: string; pack: Pack<PairMeta> } | null>(null);
  if (pack) last.current = { id, pack };
  const pair = last.current?.pack ?? null;
  const net = useMemo(() => pair && buildNet(model, pair), [model, pair]);
  const [view, setView] = useState<View>({ at: 'home' });
  const [step, setStep] = useState(usual);
  const [places, setPlaces] = useState<Record<string, Place>>({});
  const shown = last.current?.id ?? id;
  const place = places[shown] ?? (pair ? { row: pair.meta.start[0], col: pair.meta.start[1] } : { row: 0, col: 0 });
  const thumbs = model.get('thumbs').data;
  const onStep = useCallback((s: number) => setStep(s + 1), []);
  return (
    <NetPage
      title="RAFT Explainer"
      tagline="See how the motion of every pixel is guessed and improved"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        if (t) setStep(t.step);
        if (t?.id) setId(t.id);
      }}
      controls={
        <>
          <div className="rf-pairs">
            <Choice label="Pair of frames" hideLabel value={id} onChange={setId} options={pairs.map((p, i) => ({ value: p.id, title: p.id, label: <Frame pixels={thumbs.subarray(i * 72 * 48 * 3, (i + 1) * 72 * 48 * 3)} w={72} h={48} /> }))} />
          </div>
          <Player step={step - 1} count={usual} onStep={onStep} name="Update" ms={800} />
          <span className="xp-muted rf-made">We made frame 2, so the true motion is known</span>
        </>
      }
      article={<Reading model={model} credit={pairs.find((p) => p.id === id)!.credit} />}
    >
      {pair && net ? <Board {...{ model, pair, net, view, setView, step, place }} id={shown} setPlace={(p) => setPlaces({ ...places, [shown]: p })} /> : gate}
    </NetPage>
  );
}

/* ---------------------------------------------------------------- geometry, in board pixels */
const W = 1600;
const H = 846;
const FRAME = { x: 18, w: 156, h: 104, y: [224, 560] };
const ENC = { x: [212, 284, 356, 428, 500], w: 51, h: 34, gap: 42 };
const laneY = (frame: number, row: number) => FRAME.y[frame] + FRAME.h / 2 - 80 + row * ENC.gap;
const VOL = { x: 622, y: [196, 368, 502, 612], w: [186, 132, 93, 62] };
const volH = (l: number) => (VOL.w[l] * 2) / 3;
const volMid = (l: number) => VOL.y[l] + volH(l) / 2;
const LOOP = { x: 868, y: 150, w: 404, h: 584 };
const LOOK = { x: 890, y: [208, 296, 384, 472], s: 66 };
const MEM = { x: 1052, y: [208, 278, 348, 418], w: 72, h: 48 };
const OUT = { x: 1306, w: 276, h: 184, y: 92 };
const CONTEXT_Y = 44;

interface BoardProps {
  model: Pack<ModelMeta>;
  pair: Pack<PairMeta>;
  net: Net;
  view: View;
  setView: (v: View) => void;
  step: number;
  id: string;
  place: Place;
  setPlace: (p: Place) => void;
}
function Board({ model, pair, net, view, setView, step, id, place, setPlace }: BoardProps) {
  const m = model.meta;
  const home = view.at === 'home';
  const back = useCallback(() => setView({ at: 'home' }), [setView]);
  const [over, setOver] = useState<number | null>(null);
  const scores = useMemo(() => net.scores(place), [net, place]);
  const top = maxAbs(scores[0]);
  const field = useMemo(() => trueField(pair.meta), [pair]);
  const far = longest(field);
  const before = net.guess(step - 1);
  const after = net.guess(step);
  const change = useMemo(() => net.change(step), [net, step]);
  const miss = useMemo(() => missed(after, field), [after, field]);
  const missTop = useMemo(() => Math.max(...missed(net.guess(0), field)), [net, field]);
  const looks = useMemo(() => scores.map((_, l) => lookup(scores, place, net.guessAt(step - 1, place), l)), [scores, place, net, step]);
  const context = useMemo(() => ({ memory: net.memory(0), context: net.raw.context.map((a) => a.map((v) => Math.max(0, v))) }), [net]);
  const [gx, gy] = net.guessAt(step - 1, place);
  const now = net.guessAt(step, place);
  const spot = { x: place.col * CELL, y: place.row * CELL };
  const real = truth(pair.meta, ...centre(place));
  const errors = pair.meta.errors.slice(0, m.usual + 1).map((e) => e[0]);

  // Pressing on frame 1 chooses a place; from the keyboard the button opens a card with a larger picture.
  const board = useRef<HTMLDivElement>(null);
  const shared = { model, pair, net, place, step, onClose: back };
  type Part = 'one' | 'two' | 'first' | 'stage' | 'feature' | 'volume' | 'look' | 'context' | 'memory' | 'guess' | 'out' | 'truth';
  const BRIGHT: Record<View['at'], Part[]> = {
    home: [],
    place: ['one', 'two'],
    filter: ['one', 'two', 'first'],
    block: ['stage'],
    match: ['one', 'two', 'feature', 'volume'],
    look: ['volume', 'look', 'guess'],
    context: ['one', 'context'],
    update: ['look', 'context', 'memory', 'guess'],
    enlarge: ['guess', 'out', 'truth'],
    try: ['out', 'truth'],
  };
  const dim = (p: Part) => !home && !BRIGHT[view.at].includes(p);
  const wire = (p: Part, on = false) => (home ? (on ? 'on' : 'idle') : dim(p) ? 'off' : 'on');
  useEffect(() => setOver(null), [view]);

  const encoder = [
    { name: 'first', title: '7×7 filters', size: '(96, 144, 32)', maps: net.first.map((f) => f.map((v) => v.out)), rows: FIRST.h, cols: FIRST.w },
    ...net.stages.map((s, i) => ({ name: 'stage', title: `stage ${i + 1}`, size: `(${s.rows}, ${s.cols}, ${[32, 64, 96][i]})`, maps: s.maps, rows: s.rows, cols: s.cols })),
    { name: 'feature', title: 'describe', size: '(24, 36, 128)', maps: net.features, rows: ROWS, cols: COLS },
  ] as Array<{ name: Part; title: string; size: string; maps: Float32Array[][]; rows: number; cols: number }>;
  const limits = useMemo(() => encoder.map((c) => Math.max(...c.maps.flat().map(maxAbs)) * 0.6), [net]); // eslint-disable-line react-hooks/exhaustive-deps
  const active = (c: number, frame: number, row: number) => (view.at === 'filter' && c === 0 && view.frame === frame && view.row === row) || (view.at === 'block' && c === view.stage + 1 && view.frame === frame && view.row === row);
  const openEncoder = (c: number, frame: number, row: number): View => (c === 0 ? { at: 'filter', frame, row } : c === 4 ? { at: 'match' } : { at: 'block', stage: c - 1, frame, row });
  const cardAt = (c: number) => ENC.x[c] + ENC.w + 22;

  return (
    <Stage width={W} height={H} label="RAFT, from two frames to the motion between them" onBack={back}>
      <div className="rf-board" ref={board}>
        <Wires width={W} height={H}>
          <Wire d={`M${FRAME.x + FRAME.w / 2} ${FRAME.y[0] - 50}V${CONTEXT_Y + 36}H${ENC.x[0]}`} state={wire('context')} />
          <Wire d={`M${ENC.x[4] + ENC.w} ${CONTEXT_Y + 36}H${VOL.x - 8}`} state={wire('context')} />
          <Wire d={`M${VOL.x + 326} ${CONTEXT_Y + 36}H${MEM.x + MEM.w / 2}V${MEM.y[0] - 6}`} state={wire('context')} />
          {[0, 1].map((f) =>
            encoder.map((c, i) => (
              <g key={`${f}${i}`}>
                {[0, 1, 2, 3].flatMap((a) =>
                  (i === 0 ? [0] : [0, 1, 2, 3]).map((b) => (
                    <Wire
                      key={`${a}${b}`}
                      d={curve(i === 0 ? FRAME.x + FRAME.w : ENC.x[i - 1] + ENC.w, i === 0 ? FRAME.y[f] + FRAME.h / 2 : laneY(f, b) + ENC.h / 2, ENC.x[i], laneY(f, a) + ENC.h / 2)}
                      state={wire(c.name)}
                    />
                  )),
                )}
              </g>
            )),
          )}
          {[0, 1].flatMap((f) => [0, 1, 2, 3].map((r) => <Wire key={`v${f}${r}`} d={curve(ENC.x[4] + ENC.w, laneY(f, r) + ENC.h / 2, VOL.x - 26, 404)} state={wire('volume')} />))}
          <Wire d={curve(VOL.x - 4, 404, VOL.x, volMid(0))} state={wire('volume')} />
          {[1, 2, 3].map((l) => (
            <Wire key={l} d={`M${VOL.x + 20} ${VOL.y[l - 1] + volH(l - 1)}V${VOL.y[l]}`} state={wire('volume')} />
          ))}
          {LOOK.y.map((y, l) => (
            <Wire key={l} d={curve(VOL.x + VOL.w[l], volMid(l), LOOK.x, y + LOOK.s / 2)} state={wire('look')} />
          ))}
          {LOOK.y.flatMap((y, l) => MEM.y.map((q, r) => <Wire key={`${l}${r}`} d={curve(LOOK.x + LOOK.s, y + LOOK.s / 2, MEM.x, q + MEM.h / 2)} state={wire('memory')} />))}
          {MEM.y.map((q, r) => (
            <Wire key={r} d={curve(MEM.x + MEM.w, q + MEM.h / 2, 1176, 300)} state={wire('memory')} />
          ))}
          <Wire d="M1216 326V392" state={wire('guess')} />
          <Wire d={`M1216 472V640H${LOOK.x + 80}`} state={wire('guess', true)} flow={home} />
          <Wire d={`M${LOOK.x + 33} 610V${LOOK.y[3] + LOOK.s + 24}`} state={wire('guess', true)} flow={home} />
          <Wire d={`M${LOOK.x + 80} 625H1088V${MEM.y[3] + MEM.h + 26}`} state={wire('guess')} />
          <Wire d={curve(1256, 432, OUT.x, OUT.y + OUT.h / 2)} state={wire('out')} />
        </Wires>

        <Label x={FRAME.x + FRAME.w / 2} y={FRAME.y[0] - 46} w={150} name="frame 1" size="click a place to follow" strong dim={dim('one')} />
        <At x={FRAME.x} y={FRAME.y[0]} dim={dim('one')}>
          <button
            type="button"
            data-nav=""
            tabIndex={-1}
            className="rf-frame"
            style={{ width: FRAME.w, height: FRAME.h }}
            aria-label={`Frame 1. Following the place at row ${place.row}, column ${place.col}. Press Enter to choose another place`}
            onClick={(ev) => (ev.detail === 0 ? setView({ at: 'place' }) : setPlace(placeUnder(ev)))}
          >
            <Frame pixels={pair.get('one').data} />
            <Spot {...spot} />
          </button>
        </At>
        <Label x={FRAME.x + FRAME.w / 2} y={FRAME.y[1] - 46} w={160} name="frame 2" size="where the guess is now" strong dim={dim('two')} />
        <At x={FRAME.x} y={FRAME.y[1]} dim={dim('two')}>
          <button type="button" data-nav="" tabIndex={-1} className="rf-frame" style={{ width: FRAME.w, height: FRAME.h }} aria-label="Frame 2, with the guess for the chosen place. Open both frames" onClick={() => setView({ at: 'place' })}>
            <Frame pixels={pair.get('two').data} />
            <Spot x={spot.x + real[0]} y={spot.y + real[1]} soft />
            <Spot x={spot.x + now[0] * CELL} y={spot.y + now[1] * CELL} />
          </button>
        </At>
        {home && (
          <Note x={FRAME.x} y={FRAME.y[1] + FRAME.h + 8} w={180}>
            solid: the guess after update {step}, dashed: the truth
          </Note>
        )}

        <At x={ENC.x[0]} y={CONTEXT_Y + 8} w={ENC.x[4] + ENC.w - ENC.x[0]} h={56} dim={dim('context')}>
          <button type="button" data-nav="" tabIndex={-1} className="rf-box" onClick={() => setView({ at: 'context' })}>
            <b>context encoder</b>
            <span>the same five steps with its own weights, only for frame 1</span>
          </button>
        </At>
        {[context.memory, context.context].map((maps, i) => (
          <div key={i}>
            {maps.map((map, r) => (
              <Neuron key={r} x={VOL.x + r * 50} y={CONTEXT_Y + i * 38} size={45} height={30} data={map} rows={ROWS} cols={COLS} limit={i ? 1.5 : 1} label={i ? `Context map ${m.context[r]}` : `Memory at the start, map ${m.memory[r]}`} dim={dim('context')} onOpen={() => setView({ at: 'context' })} />
            ))}
            <At x={VOL.x + 206} y={CONTEXT_Y + i * 38 - 2} w={200} className="rf-side" dim={dim('context')}>
              {i ? '64 context maps' : '96 maps: first memory'}
            </At>
          </div>
        ))}

        <Label x={(ENC.x[0] + ENC.x[4] + ENC.w) / 2} y={410} w={330} name="one encoder, the same weights for both frames" dim={!home && view.at !== 'filter' && view.at !== 'block' && view.at !== 'match'} />
        {encoder.map((c, i) => (
          <div key={i}>
            {[0, 1].map((f) => (
              <div key={f}>
                <Label x={ENC.x[i] + ENC.w / 2} y={laneY(f, 0) - (i % 2 ? 36 : 36)} w={74} name={c.title} dim={dim(c.name)} strong={!home && !dim(c.name)} />
                {c.maps[f].map((map, r) => (
                  <Neuron
                    key={r}
                    x={ENC.x[i]}
                    y={laneY(f, r)}
                    size={ENC.w}
                    height={ENC.h}
                    data={map}
                    rows={c.rows}
                    cols={c.cols}
                    limit={limits[i]}
                    label={`${c.title}, frame ${f + 1}, map ${i === 0 ? m.first[r] : i === 4 ? m.feature[r] : m.stage[i - 1][r]}`}
                    dim={dim(c.name) || (view.at === 'block' && view.stage !== i - 1)}
                    active={active(i, f, r)}
                    onOpen={() => setView(openEncoder(i, f, r))}
                  />
                ))}
              </div>
            ))}
            <Label x={ENC.x[i] + ENC.w / 2} y={laneY(1, MAPS) + 2 + (i % 2) * 15} w={96} name="" size={c.size} dim={dim(c.name)} />
          </div>
        ))}

        <At x={VOL.x - 26} y={393} dim={dim('volume')}>
          <span className="rf-times" aria-hidden="true">
            ×
          </span>
        </At>
        <Label x={VOL.x + VOL.w[0] / 2} y={VOL.y[0] - 48} w={220} name="match volume" size={`scores of the marked place with all ${PLACES}`} strong dim={dim('volume')} />
        {scores.map((map, l) => {
          const { rows, cols } = levelSize(l);
          return (
            <div key={l}>
              <Neuron
                x={VOL.x}
                y={VOL.y[l]}
                size={VOL.w[l]}
                height={volH(l)}
                data={map}
                rows={rows}
                cols={cols}
                limit={top}
                label={`Match scores at ${rows} by ${cols}. The window is where update ${step} looks`}
                dim={dim('volume')}
                active={over === l || (view.at === 'look' && view.level === l)}
                window={{ row: (place.row + gy) / 2 ** l - REACH, col: (place.col + gx) / 2 ** l - REACH, w: SIDE, h: SIDE }}
                onOpen={() => setView(l === 0 ? { at: 'match' } : { at: 'look', level: l, tab: 'halve' })}
                onOver={(on) => setOver(on ? l : null)}
              />
              <At x={VOL.x + (l ? 158 : 192)} y={l ? VOL.y[l] - 4 : VOL.y[l] + volH(l) - 16} w={60} className="rf-side" dim={dim('volume')}>
                {rows} × {cols}
              </At>
            </div>
          );
        })}

        <At x={LOOP.x} y={LOOP.y} w={LOOP.w} h={LOOP.h} className="rf-loop" dim={!home && view.at !== 'look' && view.at !== 'update'}>
          <b>
            Update {step} of {m.usual}
          </b>
          <span>the same weights every time</span>
        </At>
        {looks.map((v, l) => (
          <Neuron key={l} x={LOOK.x} y={LOOK.y[l]} size={LOOK.s} data={v} rows={SIDE} cols={SIDE} limit={top} label={`49 scores around the guess, from the ${levelSize(l).rows} by ${levelSize(l).cols} map`} dim={dim('look')} active={over === l || (view.at === 'look' && view.level === l)} onOpen={() => setView({ at: 'look', level: l, tab: 'look' })} onOver={(on) => setOver(on ? l : null)} />
        ))}
        <Label x={LOOK.x + LOOK.s / 2} y={LOOK.y[3] + LOOK.s + 3} w={110} name="look: 4 × 49" dim={dim('look')} />
        {net.memory(step).map((map, r) => (
          <Neuron key={r} x={MEM.x} y={MEM.y[r]} size={MEM.w} height={MEM.h} data={map} rows={ROWS} cols={COLS} limit={1} label={`Memory after update ${step}, map ${m.memory[r]}`} dim={dim('memory')} active={view.at === 'update' && view.row === r} onOpen={() => setView({ at: 'update', row: r })} />
        ))}
        <Label x={MEM.x + MEM.w / 2} y={MEM.y[3] + MEM.h + 3} w={110} name="memory: 96" dim={dim('memory')} />
        {(
          [
            { x: 1176, y: 272, f: change, name: 'change', label: `What update ${step} changes`, view: { at: 'update', row: 0 } },
            { x: 1176, y: 410, f: after, name: 'guess after', label: `Guess after update ${step}`, view: { at: 'enlarge' } },
            { x: LOOK.x - 4, y: 610, f: before, name: 'guess before', label: `Guess before update ${step}`, view: { at: 'look', level: 0, tab: 'look' } },
          ] as Array<{ x: number; y: number; f: Float32Array; name: string; label: string; view: View }>
        ).map((g) => (
          <div key={g.name}>
            <At x={g.x} y={g.y} dim={dim('guess')}>
              <button type="button" data-nav="" tabIndex={-1} className="rf-frame" style={{ width: 81, height: 54 }} aria-label={g.label} title={g.label} onClick={() => setView(g.view)}>
                <Motion field={g.f} top={far} />
              </button>
            </At>
            <Label x={g.x + 40} y={g.name === 'guess before' ? g.y + 56 : g.y - 20} w={100} name={g.name} dim={dim('guess')} />
          </div>
        ))}
        <At x={1206} y={352} dim={dim('guess')}>
          <span className="rf-times" aria-hidden="true">
            +
          </span>
        </At>
        {home && (
          <Note x={1010} y={650} w={190} align="center">
            and round again, with a better guess
          </Note>
        )}

        <Label x={OUT.x + OUT.w / 2} y={OUT.y - 46} w={270} name="motion of every pixel" size={`(${FH}, ${FW}, 2), after update ${step}`} strong dim={dim('out')} />
        <At x={OUT.x} y={OUT.y} dim={dim('out')}>
          <button type="button" data-nav="" tabIndex={-1} className="rf-frame" style={{ width: OUT.w, height: OUT.h }} aria-label={`Motion found after update ${step}. Open to see how it is enlarged`} onClick={() => setView({ at: 'enlarge' })}>
            <Motion field={after} top={far} full />
            <Arrows field={after} />
          </button>
        </At>
        {[
          { x: OUT.x, name: 'true motion', body: <Motion field={field} top={far} /> },
          { x: OUT.x + 142, name: 'error', body: <Neuron x={0} y={0} size={134} height={89} data={miss} rows={ROWS} cols={COLS} scale="share" limit={missTop} label={`Distance to the truth at every place after update ${step}`} /> },
        ].map((p) => (
          <div key={p.name}>
            <Label x={p.x + 67} y={296} w={130} name={p.name} dim={dim('truth')} />
            <At x={p.x} y={316} dim={dim('truth')}>
              <div className="rf-frame" style={{ width: 134, height: 89 }} role="img" aria-label={p.name}>
                {p.body}
              </div>
            </At>
          </div>
        ))}
        <Label x={OUT.x + OUT.w / 2} y={420} w={276} name="average error in pixels, after each update" dim={dim('truth')} />
        <At x={OUT.x} y={442} dim={dim('truth')}>
          <ErrorBars values={errors} at={step} w={OUT.w} h={96} usual={m.usual} />
        </At>
        <Label x={OUT.x + 68} y={568} w={136} name="More updates" dim={dim('truth')} onClick={() => setView({ at: 'try', tab: 'steps' })} />
        <Label x={OUT.x + 208} y={568} w={136} name="Bigger motion" dim={dim('truth')} onClick={() => setView({ at: 'try', tab: 'far' })} />
        <At x={OUT.x} y={612} w={OUT.w} className="rf-wheel" dim={dim('out')}>
          <Wheel size={62} />
          <span>
            colour is direction,
            <br />
            strength is distance (up to {num(far * CELL, 0)} pixels)
          </span>
        </At>

        {view.at === 'place' && <PlaceCard {...shared} x={200} y={196} onPlace={setPlace} />}
        {view.at === 'filter' && <FilterCard {...shared} x={cardAt(0)} y={150} frame={view.frame} row={view.row} />}
        {view.at === 'block' && <BlockCard {...shared} x={cardAt(view.stage + 1)} y={view.frame ? 330 : 190} stage={view.stage} frame={view.frame} row={view.row} />}
        {view.at === 'match' && <MatchCard key={`${id}-${place.row}-${place.col}-${step}`} {...shared} x={VOL.x + 206} y={90} scores={scores} />}
        {view.at === 'look' && <LookCard {...shared} x={970} y={120} scores={scores} level={view.level} tab={view.tab} onLevel={(level) => setView({ ...view, level })} onTab={(tab) => setView({ ...view, tab, level: tab === 'halve' ? Math.max(1, view.level) : view.level })} />}
        {view.at === 'context' && <ContextCard {...shared} x={VOL.x + 206} y={CONTEXT_Y + 90} />}
        {view.at === 'update' && <UpdateCard {...shared} x={196} y={128} row={view.row} onRow={(row) => setView({ ...view, row })} />}
        {view.at === 'enlarge' && <EnlargeCard key={`${id}-${place.row}-${place.col}`} {...shared} x={440} y={84} />}
        {view.at === 'try' && <TryCard key={id} {...shared} x={600} y={110} id={id} tab={view.tab} onTab={(tab) => setView({ at: 'try', tab })} />}
      </div>
    </Stage>
  );
}

function Reading({ model, credit }: { model: Pack<ModelMeta>; credit: string }) {
  const { models, parts, usual, steps, far } = model.meta;
  const [small, large] = models;
  const names = Object.keys(far);
  const sizes = far[names[0]].map((r) => r.size);
  const mean = sizes.map((_, i) => names.filter((n) => far[n][i].errors[usual] < 1).length);
  const lost = names.filter((n) => far[n].some((r) => r.errors[usual] >= 1));
  const share = Math.round((parts.update_block / small.params) * 100);
  const million = (v: number) => `${(v / 1e6).toFixed(1)} million`;
  return (
    <>
      <h2>What is RAFT?</h2>
      <p>
        RAFT looks at two frames of a film and finds where every pixel went. This is called optical flow. It is used to follow things in videos, to
        slow a film down and to notice what moves by itself in front of a moving camera.
      </p>
      <p>
        Zachary Teed and Jia Deng at Princeton University presented it in 2020. The name is short for Recurrent All-Pairs Field Transforms: all
        pairs of places are compared, and one guess for the whole field of motion is improved again and again.
      </p>
      <h2>Why improve one guess many times?</h2>
      <p>
        Matching alone makes mistakes. A piece of blue sky looks like every other piece of sky. So RAFT does not simply take the best score. It starts
        with a guess, looks at the scores near it, and changes the guess a little. Its memory lets places learn from their neighbours, so sky can
        move along with the tower in front of it.
      </p>
      <p>
        All updates share the same weights. That is why you can run as many as you like without a larger model. Here the update block holds{' '}
        {share}% of all weights and is used {usual} times for one pair.
      </p>
      <h2>The small and the large model</h2>
      <p>
        This page shows the small one. It reads 7 by 7 points around the guess and has one GRU with 3×3 filters. The large one reads 9 by 9 points, has a GRU in
        two halves, one across and one down, and learns how to enlarge the result.
      </p>
      <div className="rf-scroll">
        <table className="rf-facts">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Weights</th>
              <th scope="col">Numbers per place</th>
              <th scope="col">Memory maps</th>
              <th scope="col">Error, Sintel clean</th>
              <th scope="col">Error, Sintel final</th>
              <th scope="col">Error, KITTI</th>
            </tr>
          </thead>
          <tbody>
            {[small, large].map((r) => (
              <tr key={r.name}>
                <th scope="row">{r.name}</th>
                <td>{million(r.params)}</td>
                <td>{r.features}</td>
                <td>{r.memory}</td>
                <td>{r.clean.toFixed(2)}</td>
                <td>{r.final.toFixed(2)}</td>
                <td>{r.kitti.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="xp-source">
        Average error in pixels, as published with torchvision's weights. Sintel is an animated film, KITTI is filmed from a car. These weights were trained
        on neither of them, only on two sets of made scenes with flying chairs and other things.
      </p>
      <h2>How far can it follow?</h2>
      <p>
        We moved all five photos to the left in {sizes.length} sizes, from {sizes[0]} to {sizes.at(-1)} pixels. The frame is {FW} pixels wide. With {usual} updates the
        average error stays under one pixel for {mean[0]} of {names.length} photos at {sizes[0]} pixels, for {mean[5]} at {sizes[5]} and for {mean.at(-1)} at {sizes.at(-1)}. Lost at some
        size: {lost.join(' and ') || 'none'}. More updates, up to {steps}, are shown in the card.
      </p>
      <p>
        This is an easy kind of motion, since everything moves the same way. Real films have blur, changing light and things that cover each other. So
        please do not read it as a general limit.
      </p>
      <h2>How to use this page</h2>
      <p>
        Pick a pair at the top and step through the updates. Click a place in frame 1 to follow it. Click any picture to see how it was made. Escape or a click on
        empty space brings you back. With a keyboard, use Tab to enter the network, the arrow keys to move and Enter to open.
      </p>
      <p>
        Colours: <Key />, for filter weights <Key scale="weight" low="negative" high="positive" /> and for shares and errors <Key scale="share" />. Motion has its own colours: the wheel on
        the board shows which colour is which direction.
      </p>
      <h2>What is real here</h2>
      <p>
        The pairs are made, not filmed. Frame 1 is a piece of a photo. Frame 2 is the same photo moved, turned or zoomed by us. In the coffee pair a round piece is cut out and turned, while the
        rest moves left. Because we made the motion, we know it exactly for every pixel.
      </p>
      <p>
        The model is torchvision's small RAFT with its own weights, and it only ever gets the two frames. Your browser calculates the first layer, all match scores, the look around the guess, the
        memory from its gates, and the enlarged motion. The other maps, the gates and the guesses were saved from PyTorch.
      </p>
      <p>
        More to explore: <a href="/gru/">GRU</a> explains the gates, <a href="/resnet/">ResNet</a> the shortcuts in the encoder.
      </p>
      <p className="xp-source">Photo of the chosen pair: {credit}</p>
    </>
  );
}
