import { useMemo, useState, type KeyboardEvent } from 'react';
import type { Pack } from '../../engine/pack';
import { At, NetPage, Neuron, Note, Stage, Wire, Wires, curve, type TourStep } from '../../net';
import { Choice, Key, maxAbs, num, pct, usePack } from '../../ui';
import { useLook, whole } from '../unet/parts';
import { CodeCard, LayerCard, LookCard, MemoryCard, NotCard, PatchCard, PixelCard, ScoreCard } from './Cards';
import { areaOf, bestOf, codeAll, inside, maskAt, pairAt, part, type Meta, type Shot } from './model';
import { Mask, Photo, Point, url } from './parts';
import '../unet/unet.css';
import './sam.css';

type View = { at: 'home' } | { at: 'patch' | 'layer' | 'pixel' | 'score'; i: number } | { at: 'look'; layer: number; mask: number } | { at: 'memory' | 'code' | 'not' };
interface Step extends TourStep {
  view: View;
  photo?: string;
  look?: number;
  /** Put a second point somewhere useful. */
  second?: boolean;
}
const TOUR: Step[] = [
  { view: { at: 'home' }, look: 0, title: 'What is SAM?', text: 'SAM means Segment Anything Model. You point at something, and it cuts it out. It does not say what the thing is. Click anywhere on the photo to try it.' },
  { view: { at: 'patch', i: 2 }, title: 'Small patches', text: 'The photo is cut into patches of 16×16 pixels. Filters turn each patch into a list of numbers.' },
  { view: { at: 'layer', i: 1 }, left: true, title: 'Look in a window', text: 'Twelve layers of attention follow. In most of them a patch looks only at its neighbours in one window, because that is cheap.' },
  { view: { at: 'layer', i: 5 }, left: true, title: 'Look everywhere', text: 'In four layers a patch may look at the whole photo. That is where far parts of one thing can find each other.' },
  { view: { at: 'memory' }, left: true, title: 'Think once', text: 'This big part runs only once per photo. Its result is kept as a memory, and every new point uses it again.' },
  { view: { at: 'code' }, title: 'The point', text: 'Your point becomes 256 numbers as well, so the network can compare it with the photo.' },
  { view: { at: 'look', layer: 1, mask: 0 }, left: true, title: 'Search the photo', text: 'A small decoder brings the point and the memory together. Each of the three masks collects from its own places.' },
  { view: { at: 'pixel', i: 1 }, title: 'Draw the mask', text: 'Every pixel is a sum of 32 products. Above 0 means “inside”. This last step is that simple.' },
  { view: { at: 'home' }, look: 900, left: true, title: 'Three answers', text: 'One point is not clear. Do you mean the eye or the whole face? So SAM gives three masks, and a score for each.' },
  { view: { at: 'score', i: 1 }, left: true, title: 'Its own mark', text: 'SAM also guesses how good each mask is. We use the mask with the highest guess on the big photo.' },
  { view: { at: 'not' }, photo: 'temple', second: true, title: 'Say “not this”', text: 'A second point can take something away. Click in the right photo to move it. Often the mask gives up that place, but not always.' },
  { view: { at: 'home' }, look: 0, title: 'Your turn', text: 'Choose a photo, point anywhere, and open any part.' },
];

export default function Page() {
  const { pack, gate } = usePack<Meta>('sam/model');
  const [id, setId] = useState('cat');
  const shot = usePack<Shot>(`sam/${id}`);
  // Keep the last photo on the board while the next one loads.
  const [last, setLast] = useState<{ id: string; pack: Pack<Shot> } | null>(null);
  if (shot.pack && last?.id !== id) setLast({ id, pack: shot.pack });
  const now = shot.pack ? { id, pack: shot.pack } : last;
  if (!pack) return gate;
  if (!now) return shot.gate;
  return <Sam model={pack} shot={now.pack} id={now.id} onPhoto={setId} />;
}

/** A second point inside the first mask that SAM gives up, as far from the first point as possible. */
function useful(shot: Pack<Shot>) {
  const s = shot.meta;
  const alone = pairAt(shot, s.first);
  const far = (i: number) => (s.points[i][0] - s.points[s.first][0]) ** 2 + (s.points[i][1] - s.points[s.first][1]) ** 2;
  const works = (i: number) => {
    const m = pairAt(shot, i);
    return !inside(shot, m, i) && inside(shot, m, s.first);
  };
  const all = s.points.map((_, i) => i).filter((i) => i !== s.first && inside(shot, alone, i) && works(i));
  return all.sort((a, b) => far(b) - far(a))[0] ?? s.first + 1;
}

function Sam({ model, shot, id, onPhoto }: { model: Pack<Meta>; shot: Pack<Shot>; id: string; onPhoto: (id: string) => void }) {
  const [point, setPoint] = useState<{ id: string; i: number } | null>(null);
  /** Set while the second point is in use. With another photo's id it stands for a useful place. */
  const [second, setSecond] = useState<{ id: string; i: number } | null>(null);
  const [view, setView] = useState<View>({ at: 'home' });
  const [look, setLook] = useState<number | null>(null);
  useLook(look, W);
  const suggested = useMemo(() => useful(shot), [shot]);
  const no = second === null ? null : second.id === id ? second.i : suggested;
  const useNot = (on: boolean) => (setPoint(null), setSecond(on ? { id: '', i: 0 } : null));
  const change = (p: string) => (onPhoto(p), setPoint(null));
  return (
    <NetPage
      title="SAM Explainer"
      tagline="Point at something and it is cut out"
      kind="recorded"
      tour={TOUR}
      onTour={(s) => {
        const t = s === null ? null : TOUR[s];
        setView(t?.view ?? { at: 'home' });
        change(t?.photo ?? 'cat');
        useNot(!!t?.second);
        setLook(t?.look ?? null);
      }}
      controls={
        <>
          <div className="un-thumbs">
            <Choice label="Photo" hideLabel value={id} onChange={change} options={model.meta.photos.map((p) => ({ value: p.id, title: p.id, label: <img src={url(p.id)} width={48} height={38} alt="" style={{ objectFit: 'cover' }} /> }))} />
          </div>
          <Choice label="Your click means" value={no === null ? 'this' : 'not'} onChange={(v) => useNot(v === 'not')} options={[{ value: 'this', label: 'this' }, { value: 'not', label: 'not this' }]} />
        </>
      }
      article={<Article m={model.meta} />}
    >
      <Board
        {...{ model, shot, id, view, setView, no }}
        // A point belongs to its photo.
        point={no === null && point?.id === id ? point.i : shot.meta.first}
        onPoint={(i) => (no === null ? setPoint({ id, i }) : setSecond({ id, i }))}
        onNot={(i) => setSecond({ id, i })}
        onFirst={() => useNot(false)}
        useNot={() => useNot(true)}
      />
    </NetPage>
  );
}

const W = 1560;
const H = 768;
const PHOTO = { x: 14, y: 250, w: 348 };
const X = { patch: 432, layer: 590, memory: 1158, code: 432, looks: 610, weights: 838, masks: 990, score: 1170, says: 1316 };
const ENC = { y: 82, mid: 146 };
const ROWS = [448, 562, 676];

interface BoardProps {
  model: Pack<Meta>;
  shot: Pack<Shot>;
  id: string;
  point: number;
  no: number | null;
  onPoint: (i: number) => void;
  onNot: (i: number) => void;
  onFirst: () => void;
  useNot: () => void;
  view: View;
  setView: (v: View) => void;
}
function Board({ model, shot, id, point, no, onPoint, onNot, onFirst, useNot, view, setView }: BoardProps) {
  const m = model.meta;
  const s = shot.meta;
  const home = view.at === 'home';
  const back = () => setView({ at: 'home' });
  const ph = (PHOTO.w * s.h) / s.w;
  const mid = PHOTO.y + ph / 2;
  const two = no !== null;
  const masks = useMemo(() => [0, 1, 2].map((k) => maskAt(shot, point * 3 + k)), [shot, point]);
  const areas = useMemo(() => masks.map(areaOf), [masks]);
  const pair = useMemo(() => (no === null ? null : pairAt(shot, no)), [shot, no]);
  const scores = part(shot, 'scores', point);
  const best = bestOf(scores);
  const shown = pair ?? masks[best];
  const code = useMemo(() => codeAll(model, s.points[point], 'yes'), [model, s, point]);
  const layers = useMemo(() => Array.from({ length: 12 }, (_, l) => part(shot, 'shares', l)), [shot]);
  const patches = useMemo(() => m.filters.map((_, k) => part(shot, 'patch', k)), [shot, m]);
  const maps = useMemo(() => m.maps.map((_, k) => part(shot, 'maps', k)), [shot, m]);
  const looks = useMemo(() => [0, 1].map((l) => [0, 1, 2].map((k) => part(shot, 'looks', l, k))), [shot]);
  const weights = useMemo(() => [0, 1, 2].map((k) => part(shot, 'hyper', point, k)), [shot, point]);
  const READS: Record<string, string[]> = { patch: ['photo'], layer: ['patch', 'photo'], memory: ['layer'], code: ['photo'], look: ['code', 'memory'], pixel: ['look'], score: ['look'], not: ['photo'] };
  const off = (key: string) => !home && key !== view.at && !READS[view.at]?.includes(key);
  const wire = (to: string) => (home ? 'idle' : to === view.at ? 'on' : 'off');
  const h = (w: number) => (w * s.mapRows) / 64;
  const open = (v: View) => {
    // Some parts are written down only for the first point of each photo.
    if (v.at === 'look' || v.at === 'pixel' || v.at === 'score') onFirst();
    if (v.at === 'not' && !two) useNot();
    setView(v);
  };
  const move = (ev: KeyboardEvent) => {
    const d = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: s.cols, ArrowUp: -s.cols }[ev.key];
    // Plain arrow keys go on to the next part of the board.
    if (!d || !ev.shiftKey) return;
    ev.preventDefault();
    ev.stopPropagation();
    const n = (no ?? point) + d;
    if (n >= 0 && n < s.points.length) onPoint(n);
  };
  return (
    <Stage width={W} height={H} label="SAM: a big photo encoder, and a small decoder that answers a point" onBack={back}>
      <Wires width={W} height={H}>
        {[0, 1, 2, 3].map((r) => (
          <Wire key={`a${r}`} d={curve(PHOTO.x + PHOTO.w, mid - 30, X.patch, ENC.y + 20 + r * 40)} state={wire('patch')} />
        ))}
        {[0, 1].flatMap((a) => [0, 1].map((b) => <Wire key={`b${a}${b}`} d={curve(X.patch + 111, ENC.y + 40 + a * 80, X.layer, ENC.y + 27 + b * 84)} state={wire('layer')} />))}
        {[0, 1].map((r) => (
          <Wire key={`c${r}`} d={curve(X.layer + 528, ENC.y + 27 + r * 84, X.memory, ENC.mid)} state={wire('memory')} width={2} />
        ))}
        <Wire d={curve(PHOTO.x + PHOTO.w, mid + 30, X.code, ROWS[1])} state={wire('code')} width={3} />
        {ROWS.map((y) => (
          <Wire key={`d${y}`} d={curve(X.code + 112, ROWS[1], X.looks, y)} state={wire('look')} />
        ))}
        <Wire d={`M${X.memory + 175} ${ENC.y + 150}V312H${X.looks + 103}V${ROWS[0] - 60}`} state={wire('look')} width={3} />
        {!two && ROWS.map((y) => <Wire key={`e${y}`} d={`M${X.looks + 206} ${y}H${X.weights}`} state={wire('pixel')} />)}
        {!two && ROWS.map((y) => <Wire key={`f${y}`} d={`M${X.weights + 128} ${y}H${X.masks}`} state={wire('pixel')} width={2} />)}
        {!two && ROWS.map((y) => <Wire key={`g${y}`} d={`M${X.masks + 160} ${y}H${X.score}`} state={wire('score')} />)}
      </Wires>

      <At x={PHOTO.x} y={PHOTO.y - 30} w={PHOTO.w} dim={off('photo')} className="un-side">
        {two ? 'Click: “not this”' : 'Click on the photo'}
      </At>
      <At x={PHOTO.x} y={PHOTO.y} dim={off('photo')}>
        <div className="sa-board" data-nav="" tabIndex={-1} role="application" aria-label={`Photo: ${id}. Shift and an arrow key move the point.`} onKeyDown={move}>
          <Photo pack={shot} id={id} w={PHOTO.w} label={`Photo: ${id}, with the best mask`} onPoint={onPoint}>
            <Mask mask={shown} rows={s.maskRows} />
            <Point pack={shot} i={point} />
            {no !== null && no !== s.first && <Point pack={shot} i={no} no />}
          </Photo>
        </div>
      </At>
      <At x={PHOTO.x} y={PHOTO.y + ph + 6} w={PHOTO.w} dim={off('photo')} className="un-size">
        {two ? 'one mask for two points' : `best of three: mask ${best + 1}`}, {pct(areaOf(shown))} of the photo
      </At>

      <At x={X.patch - 22} y={26} w={1140} h={256} className="sa-frame" dim={!home}>
        {null}
      </At>
      <At x={X.patch} y={14} className="sa-tag" dim={!home}>
        Encoder: runs once per photo, <b>{num(m.ms.encoder, 0)} ms</b>
      </At>
      <At x={X.patch - 10} y={ENC.y - 22} w={132} className="un-name" dim={off('patch')}>
        patches to numbers
      </At>
      {patches.map((d, k) => {
        const mine = view.at === 'patch' && view.i === k;
        return <Neuron key={k} x={X.patch + (k % 2) * 57} y={ENC.y + Math.floor(k / 2) * 40} size={54} height={h(54)} data={d} rows={s.mapRows} cols={64} limit={maxAbs(d) * 0.7} label={`Patch filter ${m.filters[k]} of 768`} dim={off('patch') || (view.at === 'patch' && !mine)} active={mine} onOpen={() => open({ at: 'patch', i: k })} />;
      })}
      <At x={X.patch - 10} y={ENC.y + 162} w={132} className="un-size" dim={off('patch')}>
        64×64, 768 filters
      </At>
      <At x={X.layer} y={ENC.y - 22} w={528} className="un-name" dim={off('layer')}>
        12 layers: where the patch under the first point looks
      </At>
      {layers.map((d, l) => {
        const mine = view.at === 'layer' && view.i === l;
        const [x, y] = [X.layer + (l % 6) * 90, ENC.y + Math.floor(l / 6) * 84];
        return (
          <div key={l}>
            <Neuron x={x} y={y} size={78} height={h(78)} data={d} rows={s.mapRows} cols={64} scale="share" limit={maxAbs(d)} label={`Encoder layer ${l + 1}`} dim={off('layer') || (view.at === 'layer' && !mine)} active={mine} onOpen={() => open({ at: 'layer', i: l })} />
            <At x={x - 4} y={y + h(78) + 2} w={86} className="un-size" dim={off('layer')}>
              {l + 1}: {m.everywhere.includes(l) ? <b>everywhere</b> : 'window'}
            </At>
          </div>
        );
      })}
      <At x={X.memory} y={ENC.y - 22} w={354} className="un-name" dim={off('memory')}>
        the memory of the photo
      </At>
      {maps.map((d, k) => (
        <Neuron key={k} x={X.memory + (k % 4) * 90} y={ENC.y + Math.floor(k / 4) * 64} size={84} height={h(84)} data={d} rows={s.mapRows} cols={64} limit={maxAbs(d) * 0.7} label={`Memory map ${m.maps[k]} of 256`} dim={off('memory')} active={view.at === 'memory'} onOpen={() => open({ at: 'memory' })} />
      ))}
      <At x={X.memory} y={ENC.y + 128} w={354} className="un-size" dim={off('memory')}>
        64×64, 256 maps
      </At>

      <At x={X.patch - 22} y={348} w={1140} h={410} className="sa-frame" dim={!home}>
        {null}
      </At>
      <At x={X.patch} y={336} className="sa-tag" dim={!home}>
        Decoder: runs for every point, <b>{num(m.ms.point, 0)} ms</b>
      </At>
      <At x={X.code - 10} y={ROWS[1] - 78} w={132} className="un-name" dim={off('code')}>
        the point
      </At>
      <Neuron x={X.code} y={ROWS[1] - 56} size={112} data={code} rows={16} cols={16} label="The point as 256 numbers" dim={off('code')} active={view.at === 'code'} onOpen={() => open({ at: 'code' })} />
      <At x={X.code - 10} y={ROWS[1] + 59} w={132} className="un-size" dim={off('code')}>
        256 numbers
      </At>
      <At x={X.looks - 10} y={ROWS[0] - 57} w={226} className="un-name" dim={off('look')}>
        2 layers: where each mask looks
      </At>
      {point === s.first && !two ? (
        looks.map((ls, l) =>
          ls.map((d, k) => {
            const mine = view.at === 'look' && view.layer === l && view.mask === k;
            return <Neuron key={`${l}${k}`} x={X.looks + l * 108} y={ROWS[k] - h(98) / 2} size={98} height={h(98)} data={d} rows={s.mapRows} cols={64} scale="share" limit={maxAbs(d)} label={`Decoder layer ${l + 1}, mask ${k + 1}`} dim={off('look') || (view.at === 'look' && !mine)} active={mine} onOpen={() => open({ at: 'look', layer: l, mask: k })} />;
          }),
        )
      ) : (
        <At x={X.looks} y={ROWS[1] - 60} w={206} className="sa-away" dim={off('look')}>
          These maps are recorded only for the first point of each photo.
          <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={onFirst}>
            Back to the first point
          </button>
        </At>
      )}
      {!two && (
        <>
          <At x={X.weights - 10} y={ROWS[0] - 57} w={148} className="un-name" dim={off('pixel')}>
            32 weights
          </At>
          <At x={X.masks} y={ROWS[0] - 76} w={160} className="un-name" dim={off('pixel')}>
            three masks
          </At>
          {ROWS.map((y, k) => {
            const dim = off('pixel') || (view.at === 'pixel' && view.i !== k);
            return (
              <div key={k}>
                <Neuron x={X.weights} y={y - 32} size={128} height={64} data={weights[k]} rows={4} cols={8} scale="weight" label={`The 32 weights of mask ${k + 1}`} dim={dim} active={view.at === 'pixel' && view.i === k} onOpen={() => open({ at: 'pixel', i: k })} />
                <At x={X.masks} y={y - (80 * s.h) / s.w} dim={dim}>
                  <button type="button" data-nav="" tabIndex={-1} className="sa-small" data-best={k === best || undefined} aria-label={`Mask ${k + 1}: ${pct(areas[k])} of the photo`} onClick={() => open({ at: 'pixel', i: k })}>
                    <Photo pack={shot} id={id} w={160} label={`Mask ${k + 1}`}>
                      <Mask mask={masks[k]} rows={s.maskRows} />
                    </Photo>
                  </button>
                </At>
                <At x={X.score} y={y - 36} w={118} dim={off('score')}>
                  <button type="button" data-nav="" tabIndex={-1} className="sa-score" data-active={(view.at === 'score' && view.i === k) || undefined} onClick={() => open({ at: 'score', i: k })}>
                    <span>score{k === best ? ', best' : ''}</span>
                    <strong>{num(scores[k])}</strong>
                    <small>{pct(areas[k])} of photo</small>
                  </button>
                </At>
              </div>
            );
          })}
        </>
      )}
      {no !== null && (
        <>
          <At x={X.weights + 10} y={ROWS[0] - 57} w={430} className="un-name" dim={!home}>
            one mask for two points
          </At>
          <At x={X.weights + 10} y={ROWS[0] - 36} dim={!home}>
            <button type="button" data-nav="" tabIndex={-1} className="sa-small" aria-label="The mask for both points" onClick={() => open({ at: 'not' })}>
              <Photo pack={shot} id={id} w={430} label="The mask for both points">
                <Mask mask={shown} rows={s.maskRows} />
                <Point pack={shot} i={s.first} />
                {no !== s.first && <Point pack={shot} i={no} no />}
              </Photo>
            </button>
          </At>
        </>
      )}
      <At x={X.says} y={390} w={222} className="sa-says" dim={!home}>
        <p>
          {no !== null
            ? `Score ${num(shot.get('pairScores').data[no])}. The first point alone gave ${pct(areaOf(pairAt(shot, s.first)))} of the photo. Now it is ${pct(areaOf(shown))}.`
            : 'A single point can mean a part or the whole thing. So SAM gives three masks, often of different sizes, and a score for each.'}
        </p>
        <button type="button" className="xp-btn" data-nav="" tabIndex={-1} onClick={() => open({ at: 'not' })}>
          What if we add “not this”?
        </button>
        <p>Blue is inside the mask, yellow is its edge.</p>
      </At>
      <Note x={PHOTO.x} y={PHOTO.y + ph + 32} w={340}>
        {s.cols} × {s.rows} points per photo are recorded. Your click uses the nearest one.
      </Note>

      {view.at === 'patch' && <PatchCard x={X.layer - 20} y={40} {...{ model, shot, id }} k={view.i} onClose={back} />}
      {view.at === 'layer' && <LayerCard x={X.layer + 60} y={272} {...{ model, shot, id }} layer={view.i} onLayer={(i) => setView({ at: 'layer', i })} onClose={back} />}
      {view.at === 'memory' && <MemoryCard x={X.memory - 230} y={262} {...{ model, shot }} onClose={back} />}
      {view.at === 'code' && <CodeCard x={X.looks - 60} y={195} {...{ model, shot, id, point }} onClose={back} />}
      {view.at === 'look' && <LookCard x={X.weights + 10} y={372} {...{ shot, id }} layer={view.layer} mask={view.mask} onClose={back} />}
      {view.at === 'pixel' && <PixelCard x={X.weights - 684} y={120} shot={shot} mask={view.i} onMask={(i) => setView({ at: 'pixel', i })} onClose={back} />}
      {view.at === 'score' && <ScoreCard x={X.score - 590} y={210} {...{ model, shot }} mask={view.i} onClose={back} />}
      {view.at === 'not' && no !== null && <NotCard x={X.patch - 50} y={20} {...{ shot, id }} totals={m.totals} second={no} onSecond={onNot} onClose={back} />}
    </Stage>
  );
}

function Article({ m }: { m: Meta }) {
  const { counts: c, totals: t } = m;
  return (
    <>
      <h2>What is SAM?</h2>
      <p>
        SAM stands for Segment Anything Model. Meta AI published it in 2023. To segment means to cut out a thing exactly along its edge. Older models such as{' '}
        <a href="/mask-rcnn/">Mask R-CNN</a> cut out only the kinds of things they were trained for. SAM cuts out whatever you point at, but it does not name it.
      </p>
      <h2>One big part, one small part</h2>
      <p>
        The encoder is a <a href="/vit/">Vision Transformer</a> with {whole(c.encoder)} numbers. It runs once per photo. The decoder has {whole(c.decoder)} numbers and runs for
        every point. That is why SAM feels fast: after the first moment, only the small part works.
      </p>
      <h2>Why three masks?</h2>
      <p>
        A point on an eye can mean the eye or the whole face. If the network had to give one mask, it would learn a bad average of all meanings. So it gives three, and in
        training only the best of the three was corrected.
      </p>
      <h2>What we tried</h2>
      <p>
        We kept the first point and put “not this” at every other recorded place. {t.asked} of these places lay inside the first mask. SAM gave up that place in {t.obeyed} of
        them. In {t.asked - t.keptFirst} of them it also lost the first point. For the cat and the flower no recorded place lay inside the first mask, so they add nothing here. It is a small look and not a full test.
      </p>
      <h2>What you should know</h2>
      <p>
        This is ViT-B, the smallest of the three SAM models. Some masks have dotted holes or rough edges. We show the masks at the size the network makes them, 256 × 256
        for the square around the photo. Usually they are enlarged and smoothed afterwards. The score is only a guess of the network, and sometimes it is a little above 1.
      </p>
      <h2>What is real here</h2>
      <p>
        All masks, scores and shares were recorded from Meta’s published weights in PyTorch. Your browser calculates the numbers of the point, the pixels of the mask and the
        score again from recorded values, and we checked them against PyTorch.
      </p>
      <div className="un-scroll">
        <table className="un-read">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Runs</th>
              <th scope="col">Learned numbers</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Photo encoder</th>
              <td>once per photo</td>
              <td>{whole(c.encoder)}</td>
            </tr>
            <tr>
              <th scope="row">Points, boxes and rough masks to numbers</th>
              <td>for every point</td>
              <td>{whole(c.prompt)}</td>
            </tr>
            <tr>
              <th scope="row">Mask decoder</th>
              <td>for every point</td>
              <td>{whole(c.decoder)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>SAM can also start from a box or a rough mask. This page shows only points. The table of waves for places is random and was never trained, so it is not counted.</p>
      <p className="xp-source">
        Model: SAM ViT-B by Meta AI, Apache 2.0. Photos: {m.photos.map((p) => `${p.id}: ${p.credit}`).join('; ')}.
      </p>
      <h2>How to use this page</h2>
      <p>
        Click or drag on the photo. Choose “not this” to add a second point. Click any small picture to see its maths. Escape or a click on empty space goes back. With a
        keyboard, use Tab to enter the network and the arrow keys to move. On the photo, Shift and an arrow key move the point.
      </p>
      <p>
        Colours: <Key />, shares <Key scale="share" low="small" high="large" />, and for weights <Key scale="weight" low="negative" high="positive" />
      </p>
    </>
  );
}
