import type { ReactNode } from 'react';

/** Small parts for the cards of the sound explainers. */

export interface Line {
  sign?: string;
  value: ReactNode;
  name: ReactNode;
  /** The answer of the sum so far. */
  result?: boolean;
}
/** A written sum: sign, value, what it is. Lines after `at` are still to come. */
export function Sum({ lines, at = Infinity }: { lines: Line[]; at?: number }) {
  return (
    <table className="snd-sum">
      <tbody>
        {lines.map((l, i) => (
          <tr key={i} data-off={i > at || undefined} data-now={i === at || undefined} data-result={l.result || undefined}>
            <td>{l.sign}</td>
            <td>{l.value}</td>
            <th scope="row">{l.name}</th>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Picks one of many inside a card. */
export function Pick({ name, value, count, onChange, show }: { name: string; value: number; count: number; onChange: (v: number) => void; show?: (v: number) => string }) {
  const text = show ? show(value) : `${value + 1} of ${count}`;
  return (
    <label className="snd-pick">
      <span>{name}</span>
      <input type="range" min={0} max={count - 1} value={value} aria-valuetext={text} onChange={(ev) => onChange(Number(ev.target.value))} />
      <b>{text}</b>
    </label>
  );
}

/** One line of a small chart. */
export interface Series {
  data: ArrayLike<number>;
  color: string;
  name?: string;
}
/** A small line chart with one marked place. */
export function Chart({ series, w, h, low, high, at, line, label }: { series: Series[]; w: number; h: number; low: number; high: number; at?: number; line?: { value: number; name: string }; label: string }) {
  const n = series[0].data.length;
  const x = (i: number) => ((i + 0.5) / n) * w;
  const y = (v: number) => h - 2 - ((Math.max(low, Math.min(high, v)) - low) / (high - low)) * (h - 4);
  return (
    <svg className="snd-chart" width={w} height={h} viewBox={`0 0 ${w} ${h}`} role="img" aria-label={label}>
      {line && (
        <>
          <path d={`M0 ${y(line.value)}H${w}`} className="snd-chart-line" />
          <text x={3} y={y(line.value) - 3}>
            {line.name}
          </text>
        </>
      )}
      {series.map((s, k) => (
        <polyline key={k} points={Array.from(s.data, (v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ')} style={{ stroke: s.color }} />
      ))}
      {at !== undefined && at < n && series.map((s, k) => <circle key={k} cx={x(at)} cy={y(s.data[at])} r="4" style={{ fill: s.color }} />)}
    </svg>
  );
}
