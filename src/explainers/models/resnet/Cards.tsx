import { useMemo } from 'react';
import { CONV1 } from '../../engine/conv';
import type { Pack } from '../../engine/pack';
import { Card, Pixels, Wire, Wires, curve, useSweep, type Cell } from '../../net';
import { colorOf, css, inkOn, maxAbs, num, pct, useTheme, type Scale } from '../../ui';
import type { Cut, ModelMeta, Net, PhotoMeta } from './data';

/** A map inside a card. Point at it to choose a cell. */
function Pic({ data, side, size, scale, limit, at, win, onCell, label }: { data: Float32Array; side: number; size: number; scale?: Scale; limit?: number; at?: Cell; win?: number; onCell?: (c: Cell) => void; label: string }) {
  const pick = (ev: React.PointerEvent) => {
    const b = ev.currentTarget.getBoundingClientRect();
    const f = (v: number, s: number) => Math.min(side - 1, Math.max(0, Math.floor((v / s) * side)));
    onCell?.({ row: f(ev.clientY - b.top, b.height), col: f(ev.clientX - b.left, b.width) });
  };
  return (
    <div className="nx-neuron" role="img" aria-label={label} style={{ width: size, height: size, cursor: onCell && 'crosshair' }} onPointerMove={onCell && pick} onPointerDown={onCell && pick}>
      <Pixels data={data} rows={side} cols={side} scale={scale} limit={limit} />
      {at && <span className="nx-window" style={{ left: `${(at.col / side) * 100}%`, top: `${(at.row / side) * 100}%`, width: `${((win ?? 1) / side) * 100}%`, height: `${((win ?? 1) / side) * 100}%` }} />}
    </div>
  );
}
const COLORS = ['red', 'green', 'blue'];

/** One colour of the photo times one 7×7 kernel, sliding. */
export function ConvCard({ x, y, net, filter, color, part, onClose }: { x: number; y: number; net: Net; filter: number; color: number; part: Float32Array; onClose: () => void }) {
  const { dark } = useTheme();
  // The kernel visits every 7th place, so a full pass stays short. Pointing at a picture picks any place.
  const n = 16;
  const sweep = useSweep(n * n, 160, `${filter}-${color}`);
  const at = { row: Math.floor(sweep.at / n) * 7, col: (sweep.at % n) * 7 };
  const [K, S, P] = [CONV1.size, CONV1.stride, CONV1.pad];
  const kernel = net.weight.subarray((filter * 3 + color) * 49, (filter * 3 + color) * 49 + 49);
  const wTop = maxAbs(kernel);
  const plane = net.input.subarray(color * 224 * 224, (color + 1) * 224 * 224);
  const pixels = Array.from({ length: 49 }, (_, i) => {
    const r = at.row * S - P + Math.floor(i / K);
    const c = at.col * S - P + (i % K);
    return r < 0 || c < 0 || r > 223 || c > 223 ? 0 : plane[r * 224 + c];
  });
  const choose = (c: Cell, side: number) => sweep.set(Math.min(n - 1, Math.floor(((c.row / side) * 112) / 7)) * n + Math.min(n - 1, Math.floor(((c.col / side) * 112) / 7)));
  const paint = (v: number, s: Scale) => {
    const c = colorOf(v, s, dark);
    return { background: css(c), color: inkOn(c) };
  };
  return (
    <Card x={x} y={y} w={760} title="Convolution" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="Point at a picture to move the window. In each cell the top number is the pixel and the bottom number is the kernel weight. Outside the photo counts as 0.">
      <div className="rn-row">
        <div className="rn-col">
          <span className="rn-cap">
            <b>Photo, {COLORS[color]}</b> (224, 224)
          </span>
          <Pic data={plane as Float32Array} side={224} size={170} at={{ row: at.row * S - P, col: at.col * S - P }} win={7} onCell={(c) => choose(c, 224)} label="Input" />
        </div>
        <div className="rn-kernel" role="img" aria-label="49 pixels, each times its weight">
          {pixels.map((v, i) => (
            <span key={i}>
              <i style={{ ...paint(v / 2.7, 'signed'), fontStyle: 'normal' }}>{num(v)}</i>
              <i style={{ ...paint(kernel[i] / wTop, 'weight'), fontStyle: 'normal' }}>×{num(kernel[i])}</i>
            </span>
          ))}
        </div>
        <div className="rn-col">
          <span className="rn-cap">
            <b>Result</b> (112, 112)
          </span>
          <Pic data={part} side={112} size={170} at={at} onCell={(c) => choose(c, 112)} label="Output" />
        </div>
      </div>
      <p className="rn-eq">
        49 products added up = <b>{num(part[at.row * 112 + at.col], 3)}</b>
      </p>
    </Card>
  );
}

export function ReluCard({ x, y, net, row, model, onClose }: { x: number; y: number; net: Net; row: number; model: Pack<ModelMeta>; onClose: () => void }) {
  const n = 14;
  const sweep = useSweep(n * n, 220, row);
  const at = { row: Math.floor(sweep.at / n) * 8 + 4, col: (sweep.at % n) * 8 + 4 };
  const k = at.row * 112 + at.col;
  const f = model.meta.filters[row];
  const [w, b, mean, vari] = ['weight', 'bias', 'mean', 'var'].map((s) => model.get(`bn1.${s}`).data[f]);
  const slope = w / Math.sqrt(vari + 1e-5);
  const v = net.conv[row][k];
  const z = (v - mean) * slope + b;
  const choose = (c: Cell) => sweep.set(Math.floor(c.row / 8) * n + Math.floor(c.col / 8));
  return (
    <Card x={x} y={y} w={560} title="Rescale, then ReLU" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="Batch norm shifts and stretches each map to a steady range. ReLU then keeps what is above 0 and turns the rest into 0.">
      <div className="rn-row">
        <div className="rn-col">
          <span className="rn-cap">
            <b>Before</b>
          </span>
          <Pic data={net.conv[row]} side={112} size={180} at={at} onCell={choose} label="Before" />
        </div>
        <div className="rn-eq" style={{ margin: 0 }}>
          ({num(v)} − {num(mean)})
          <br />× {num(slope)} + {num(b)}
          <br />= {num(z)}
          <br />
          max(0, {num(z)})
          <br />= <b>{num(net.relu[row][k])}</b>
        </div>
        <div className="rn-col">
          <span className="rn-cap">
            <b>After</b>
          </span>
          <Pic data={net.relu[row]} side={112} size={180} at={at} onCell={choose} label="After" />
        </div>
      </div>
    </Card>
  );
}

export function PoolCard({ x, y, net, row, onClose }: { x: number; y: number; net: Net; row: number; onClose: () => void }) {
  const { dark } = useTheme();
  const n = 14;
  const sweep = useSweep(n * n, 260, row);
  const at = { row: Math.floor(sweep.at / n) * 4 + 2, col: (sweep.at % n) * 4 + 2 };
  const map = net.relu[row];
  const top = maxAbs(map);
  const cells = Array.from({ length: 9 }, (_, i) => map[(at.row * 2 - 1 + Math.floor(i / 3)) * 112 + at.col * 2 - 1 + (i % 3)]);
  const max = Math.max(...cells);
  const choose = (c: Cell, side: number) => sweep.set(Math.min(n - 1, Math.floor((c.row / side) * n)) * n + Math.min(n - 1, Math.floor((c.col / side) * n)));
  return (
    <Card x={x} y={y} w={560} title="Max pooling" onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot="Of every 3 by 3 window only the largest number is kept. The window moves 2 cells at a time, so the map halves in size.">
      <div className="rn-row">
        <div className="rn-col">
          <span className="rn-cap">
            <b>Input</b> (112, 112)
          </span>
          <Pic data={map} side={112} size={180} at={{ row: at.row * 2 - 1, col: at.col * 2 - 1 }} win={3} onCell={(c) => choose(c, 112)} label="Input" />
        </div>
        <div className="rn-col">
          <div className="rn-three">
            {cells.map((v, i) => {
              const c = colorOf(v / top, 'signed', dark);
              return (
                <span key={i} data-max={(v === max && max > 0) || undefined} style={{ background: css(c), color: inkOn(c) }}>
                  {num(v)}
                </span>
              );
            })}
          </div>
          <span className="rn-eq" style={{ margin: 0 }}>
            max = <b>{num(net.pool[row][at.row * 56 + at.col])}</b>
          </span>
        </div>
        <div className="rn-col">
          <span className="rn-cap">
            <b>Output</b> (56, 56)
          </span>
          <Pic data={net.pool[row]} side={56} size={180} limit={top} at={at} onCell={(c) => choose(c, 56)} label="Output" />
        </div>
      </div>
    </Card>
  );
}

export const BLOCK_CARD = 684;
/** The heart of ResNet: shortcut + change = output, with a switch on each path. */
export function BlockCard({ x, y, net, index, row, channel, cut, onCut, verdict, onClose }: { x: number; y: number; net: Net; index: number; row: number; channel: number; cut: Cut; onCut: (c: Cut) => void; verdict: string; onClose: () => void }) {
  const b = net.blocks[index];
  const side = b.side;
  const n = Math.min(14, side);
  const step = side / n;
  const sweep = useSweep(n * n, 240, `${index}-${row}`);
  const at = { row: Math.floor(sweep.at / n) * step, col: (sweep.at % n) * step };
  const k = at.row * side + at.col;
  const [skip, change] = [b.skip[row], b.change[row]];
  const off = cut?.block === index ? cut.path : null;
  const out = useMemo(() => skip.map((v, i) => Math.max(0, (off === 'shortcut' ? 0 : v) + (off === 'change' ? 0 : change[i]))), [skip, change, off]);
  const limit = Math.max(maxAbs(skip), maxAbs(change), maxAbs(b.out[row]));
  const input = b.projection ? null : skip;
  const choose = (c: Cell) => sweep.set(Math.floor(c.row / step) * n + Math.floor(c.col / step));
  const s = 96;
  const sum = (off === 'shortcut' ? 0 : skip[k]) + (off === 'change' ? 0 : change[k]);
  const pic = (left: number, top: number, data: Float32Array, name: string, note: string, faint = false) => (
    <div className="rn-col" style={{ position: 'absolute', left: left - 14, top, opacity: faint ? 0.25 : 1 }}>
      <Pic data={data} side={side} size={s} limit={limit} at={at} onCell={choose} label={name} />
      <span className="rn-cap" style={{ width: s + 28 }}>
        <b>{name}</b>
        <br />
        {note}
      </span>
    </div>
  );
  const a = off === 'shortcut' ? 'off' : 'on';
  const c = off === 'change' ? 'off' : 'on';
  return (
    <Card x={x} y={y} w={BLOCK_CARD} title={`Block ${index + 1}, channel ${channel}`} onClose={onClose} playing={sweep.playing} onPlay={sweep.toggle} foot={verdict}>
      <div className="rn-block">
        <Wires width={648} height={300}>
          <Wire d={curve(84, 140, 200, 48)} state={a} flow={sweep.playing && a === 'on'} />
          <Wire d="M200 48H330" state={a} flow={sweep.playing && a === 'on'} />
          <Wire d={curve(84, 140, 130, 214)} state={c} flow={sweep.playing && c === 'on'} />
          <Wire d="M130 214H330" state={c} flow={sweep.playing && c === 'on'} />
          <Wire d={curve(426, 48, 476, 132)} state={a} flow={sweep.playing && a === 'on'} />
          <Wire d={curve(426, 214, 476, 142)} state={c} flow={sweep.playing && c === 'on'} />
          <Wire d="M498 137H540" state="on" flow={sweep.playing} />
        </Wires>
        {input ? (
          pic(0, 92, input, 'Input', `from block ${index}`)
        ) : (
          <span className="rn-cap" style={{ position: 'absolute', left: 0, top: 108, width: 84 }}>
            <b>Input</b>
            <br />
            all {b.in.toLocaleString('en')} maps of the layer before
          </span>
        )}
        <label className="rn-switch" style={{ position: 'absolute', left: 206, top: 18 }}>
          <input type="checkbox" checked={off !== 'shortcut'} onChange={(ev) => onCut(ev.target.checked ? null : { block: index, path: 'shortcut' })} />
          Shortcut
        </label>
        {pic(330, 0, skip, 'Shortcut', input ? 'the input, untouched' : 'the input, resized', off === 'shortcut')}
        <label className="rn-switch" style={{ position: 'absolute', left: 206, top: 162 }}>
          <input type="checkbox" checked={off !== 'change'} onChange={(ev) => onCut(ev.target.checked ? null : { block: index, path: 'change' })} />
          Change
        </label>
        <div className="rn-steps" style={{ position: 'absolute', left: 130, top: 194, opacity: off === 'change' ? 0.3 : 1 }}>
          {[
            ['1×1', b.in, b.mid],
            ['3×3', b.mid, b.mid],
            ['1×1', b.mid, b.width],
          ].map(([kind, from, to], i) => (
            <span key={i} title={`${kind} filters, ${from} to ${to} channels`}>
              <b>{kind}</b>
              <br />
              {from}→{to}
            </span>
          ))}
        </div>
        {pic(330, 166, change, 'Change', 'what this block learned', off === 'change')}
        <span className="rn-dot" style={{ position: 'absolute', left: 476, top: 126 }}>
          +
        </span>
        {pic(540, 89, out, 'Output', 'sum, then ReLU')}
      </div>
      <p className="rn-eq">
        {off === 'shortcut' ? '0' : num(skip[k])} + {off === 'change' ? '0' : num(change[k])} = {num(sum)}, max(0, {num(sum)}) = <b>{num(out[k])}</b>
      </p>
    </Card>
  );
}

/** Average each map, times a weight, add up, softmax. */
export function ClassCard({ x, y, model, photo, index, onClose }: { x: number; y: number; model: Pack<ModelMeta>; photo: Pack<PhotoMeta>; index: number; onClose: () => void }) {
  const { why, classes, expSum, probs } = photo.meta;
  const w = why[index];
  const maps = photo.get(`why${index}`).data;
  const name = model.meta.names[classes[index]];
  const shown = w.average.reduce((t, v, i) => t + v * w.weight[i], 0);
  return (
    <Card x={x} y={y} w={470} title={`Why “${name}”?`} onClose={onClose} foot="Each of the last 2,048 maps is averaged to one number. Every class has its own weight for each of them. These ten maps added the most.">
      <table className="rn-why">
        <thead>
          <tr>
            <th scope="col">Map</th>
            <th scope="col">Average</th>
            <th scope="col">Weight</th>
            <th scope="col">Adds</th>
          </tr>
        </thead>
        <tbody>
          {w.channels.map((c, i) => (
            <tr key={c}>
              <td>
                <span className="rn-mini">
                  <Pixels data={maps.subarray(i * 49, i * 49 + 49)} rows={7} cols={7} />
                </span>{' '}
                {c}
              </td>
              <td>{num(w.average[i], 3)}</td>
              <td>× {num(w.weight[i], 3)}</td>
              <td>{num(w.average[i] * w.weight[i], 3)}</td>
            </tr>
          ))}
          <tr data-sum="">
            <td colSpan={3}>These ten</td>
            <td>{num(shown, 3)}</td>
          </tr>
          <tr>
            <td colSpan={3}>The other 2,038 maps</td>
            <td>{num(w.rest, 3)}</td>
          </tr>
          <tr>
            <td colSpan={3}>Bias</td>
            <td>{num(w.bias, 3)}</td>
          </tr>
          <tr data-sum="">
            <td colSpan={3}>Score</td>
            <td>{num(w.score, 3)}</td>
          </tr>
        </tbody>
      </table>
      <p className="rn-eq">
        softmax: e<sup>{num(w.score)}</sup> ÷ sum over all 1,000
        <br />= {num(Math.exp(w.score))} ÷ {num(expSum)} = <b>{pct(probs[index])}</b>
      </p>
    </Card>
  );
}
