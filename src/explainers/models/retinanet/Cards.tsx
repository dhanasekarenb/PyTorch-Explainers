import { useMemo } from 'react';
import type { Pack } from '../../engine/pack';
import { Card } from '../../net';
import { num, pct } from '../../ui';
import { place, type Candidate } from '../ssd/boxes';
import { PartsLine } from '../ssd/Cards';
import { CARD, CandidateCard, Move, Photo, Rect, Scores, fitIn, whole, type CandidateTab } from '../ssd/parts';
import { lossOf, type Retina, type RetinaMeta, type RetinaPhoto, type Run } from './data';

export function AnswerCard({ x, y, model, photo, s, run, c, tab, onTab, onClose }: { x: number; y: number; model: Pack<RetinaMeta>; photo: Pack<RetinaPhoto>; s: Retina; run: Run; c: Pick<Candidate, 'anchor' | 'label'>; tab: CandidateTab; onTab: (t: CandidateTab) => void; onClose: () => void }) {
  const m = model.meta;
  const p = place(s.levels, c.anchor);
  const i = photo.get(`${run}.pick.anchor`).data.indexOf(c.anchor);
  const here = s[run].all.filter((o) => o.anchor === c.anchor);
  return (
    <CandidateCard
      x={x}
      y={y}
      title={`${m.names[c.label]}: map ${p.level + 1}, row ${p.row}, column ${p.col}, box ${p.slot + 1} of 9`}
      tab={tab}
      tabs={[
        { value: 'score', label: 'Class scores' },
        { value: 'move', label: 'Move the box' },
      ]}
      onTab={(t) => onTab(t as CandidateTab)}
      onClose={onClose}
      foot={
        tab === 'score'
          ? 'There is no class for “background” and no softmax. Each class is its own yes or no question, so the shares do not add up to 100%. When every answer is low, there is nothing here. For most boxes that is the case.'
          : 'The box starts as one of nine preset boxes of its cell: three sizes, and each lying, square and standing. Two numbers move it and two stretch it. Unlike in SSD, nothing is divided first.'
      }
    >
      {tab === 'move' ? (
        <Move info={s.info} preset={s.preset(c.anchor)} move={s[run].moveOf(c.anchor)} coder={m.coder} squash={false} />
      ) : i < 0 ? (
        <p>
          {here.map((o) => `${m.names[o.label]} ${pct(o.score)}`).join(', ')}. All class scores were saved only for the 150 strongest boxes.
        </p>
      ) : (
        <>
          <Scores logits={photo.get(`${run}.pick.logits`).data.subarray(i * 91, i * 91 + 91)} names={m.names} label={c.label} how="sigmoid" />
          {run === 'run' && here[0]?.label === c.label && <PartsLine parts={photo.get('run.pick.parts').data.subarray(i * 10, i * 10 + 10)} maps={256} />}
        </>
      )}
    </CandidateCard>
  );
}

const PLOT = { w: 292, h: 150, top: 4 };
const plotX = (p: number) => p * PLOT.w;
const plotY = (v: number) => PLOT.h - (Math.min(PLOT.top, v) / PLOT.top) * PLOT.h;
/** The loss of one answer against how right it is, without the quarter and three quarters. */
function line(gamma: number) {
  let d = '';
  for (let i = 1; i <= 100; i++) {
    const p = i / 100;
    d += `${d ? 'L' : 'M'}${plotX(p).toFixed(1)} ${plotY(-Math.log(p) * (1 - p) ** gamma).toFixed(1)}`;
  }
  return d;
}

const small = (v: number) => (v === 0 ? '0' : v >= 100 ? whole(Math.round(v)) : v >= 0.01 ? num(v, 2) : v >= 0.0001 ? num(v, 4) : 'under 0.0001');
/** Focal loss: turn gamma and see which answers the network would learn from. */
export function LossCard({ x, y, model, photo, s, gamma, onGamma, onClose }: { x: number; y: number; model: Pack<RetinaMeta>; photo: Pack<RetinaPhoto>; s: Retina; gamma: number; onGamma: (g: number) => void; onClose: () => void }) {
  const truth = photo.meta.loss.truth;
  const plain = useMemo(() => lossOf(photo, 0), [photo]);
  const now = useMemo(() => lossOf(photo, gamma), [photo, gamma]);
  const f = fitIn(s.info, 180, 132);
  const rows: Array<[string, { count: number; loss: number }, { count: number; loss: number }]> = [
    ['should be no, share up to 1%', plain.no[0], now.no[0]],
    ['should be no, 1% to 10%', plain.no[1], now.no[1]],
    ['should be no, above 10%', plain.no[2], now.no[2]],
    ['should be yes', plain.yes, now.yes],
  ];
  return (
    <Card x={x} y={y} w={CARD} title="Focal loss: do not count what is easy" onClose={onClose} foot="Only training needs this. The loss says how wrong each answer is, and the network learns from it. The network here is already trained with gamma 2, and these are its real answers. Yes answers count 25% and no answers 75%, as in torchvision.">
      <div className="sd-row">
        <div className="sd-shown">
          <Photo info={s.info} w={f.w} h={f.h} label="The right answers for this photo">
            {truth.map((t, i) => (
              <Rect key={i} box={[t[1], t[2], t[3], t[4]]} kind="pick" />
            ))}
          </Photo>
          <b>{truth.length ? truth.map((t) => model.meta.names[t[0]]).join(', ') : 'nothing marked'}</b>
          <span>right answers, drawn by hand for this page</span>
        </div>
        <div className="rt-plot">
          <label>
            gamma <output>{gamma.toFixed(1)}</output>
            <input type="range" min={0} max={5} step={0.1} value={gamma} onChange={(ev) => onGamma(Number(ev.target.value))} />
          </label>
          <svg viewBox={`-26 -6 ${PLOT.w + 34} ${PLOT.h + 32}`} role="img" aria-label={`Loss of one answer. With gamma ${gamma.toFixed(1)}, an answer that is 90% right counts ${pct(0.1 ** gamma)} of what it counts in the plain loss`}>
            <path d={`M0 0V${PLOT.h}H${PLOT.w}`} className="rt-axis" />
            {[0, 2, 4].map((v) => (
              <text key={v} x={-8} y={plotY(v) + 4} textAnchor="end">
                {v}
              </text>
            ))}
            {[0, 0.5, 1].map((v) => (
              <text key={v} x={plotX(v)} y={PLOT.h + 13} textAnchor={v === 1 ? 'end' : 'middle'}>
                {v * 100}%
              </text>
            ))}
            <text x={PLOT.w / 2} y={PLOT.h + 25} textAnchor="middle">
              share given to the right answer
            </text>
            <path d={line(0)} className="rt-plain" />
            <path d={line(gamma)} className="rt-focal" />
            <text x={plotX(0.3)} y={16}>
              dashed: plain loss. line: with gamma {gamma.toFixed(1)}
            </text>
          </svg>
        </div>
      </div>
      <table className="rt-table">
        <thead>
          <tr>
            <th scope="col">Answers for this photo</th>
            <th scope="col">how many</th>
            <th scope="col">plain loss</th>
            <th scope="col">with gamma {gamma.toFixed(1)}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, a, b]) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              <td>{whole(a.count)}</td>
              {[
                [a, plain.total],
                [b, now.total],
              ].map(([g, total], i) => (
                <td key={i}>
                  {small((g as { loss: number }).loss)}
                  <i className="rt-bar" style={{ transform: `scaleX(${(g as { loss: number }).loss / (total as number)})` }} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="sd-fact">
        An answer that is 90% right counts (1 − 0.9)
        <sup>{gamma.toFixed(1)}</sup> = <strong>{pct(0.1 ** gamma)}</strong> of its plain loss.
        {truth.length ? '' : ' Nothing here is marked, so every answer should be no.'}
      </p>
    </Card>
  );
}
