import { useMemo, useState } from 'react';
import type { Pack } from '../../engine/pack';
import { NetPage, type TourStep } from '../../net';
import { num, pct, reducedMotion, usePack } from '../../ui';
import { Net, type Node, type Zoom } from './Net';
import { AnswerCard, BestCard, LookupCard, NodeCard, NumbersCard, OffCard, PairCard, ResultCard, decadeName, stars } from './cards';
import { guess, title, type Meta } from './run';
import './dr.css';

const whole = (n: number) => n.toLocaleString('en');
/** Person 7 and “Memento”. */
const FIRST = { person: 6, film: 96 };
const SHORT = ['film’s mean', 'film’s ratings', 'person’s mean', 'person’s ratings', 'year'];

export default function Page() {
  const { pack, gate } = usePack<Meta>('dlrm/model');
  return pack ? <Explainer model={pack} /> : <div className="xp-page">{gate}</div>;
}

const TOUR: Array<TourStep & { zoom: Zoom; person?: number; input?: number; pair?: number; node?: Node; far?: boolean }> = [
  { zoom: null, title: 'Will this person like this film?', text: 'DLRM is a network that recommends. On the left stands what we know about a person and a film. On the right comes one chance: will they give 4 stars or more?' },
  { zoom: 'lookup', input: 0, title: 'A person is a row in a table', text: 'We know nothing about Person 7 except their ratings. So they get a row of 16 numbers. Training has set these numbers.' },
  { zoom: 'lookup', input: 2, title: 'So are films, genres and decades', text: 'Each kind has a table of its own. “Memento” has two genres, so their two rows are averaged. In the end each fact is a vector of 16 numbers.' },
  { zoom: 'numbers', title: 'Plain numbers go another way', text: 'Means and counts need no table. A small network turns five of them into 16 numbers too. Now all five vectors have the same length and can be compared.' },
  { zoom: null, pair: 3, title: 'Every pair is multiplied', text: 'Five vectors make ten pairs. Each pair gives one number that tells how well the two fit. Hover over a pair, or over an input, to follow its lines.' },
  { zoom: 'pair', pair: 3, title: 'One product in detail', text: 'Person times numbers gives −0.531, the largest product here. The one of person times film is almost 0. With so few ratings the network found little there.' },
  { zoom: 'node', title: 'The second network weighs it all', text: 'It reads the 16 numbers and the ten products. Blue lines push a neuron up, red lines push it down. Thicker lines push more.' },
  { zoom: 'answer', left: true, title: 'One chance', text: 'The last sum is the score 1.55. Sigmoid makes 82.4% of it. Person 7 really gave 4 stars. The network never saw this rating.' },
  { zoom: null, person: 1, left: true, far: true, title: 'Another person, same film', text: 'Person 2 is strict: 2.5 stars on average. The chance falls to 37%. But Person 2 gave 4 stars too, so this guess was wrong.' },
  { zoom: 'result', left: true, title: 'How good is it?', text: 'Take one film that was liked and one that was not. DLRM gives the liked one the higher chance 78.3% of the time. A simple rule with two means gets 75.5%. The gain is real but small.' },
  { zoom: 'off', left: true, title: 'Switch off a part', text: 'Without the plain numbers it gets much worse. Without the film’s own row almost nothing changes. Choose a part to see what happens to this guess.' },
];

function Explainer({ model }: { model: Pack<Meta> }) {
  const m = model.meta;
  const [person, setPerson] = useState(FIRST.person);
  const [film, setFilm] = useState(FIRST.film);
  const [zoom, setZoom] = useState<Zoom>(null);
  const [input, setInput] = useState(0);
  const [pair, setPair] = useState(3);
  const [picked, setNode] = useState<Node | null>(null);
  const g = useMemo(() => guess(model, person, film), [model, person, film]);
  const f = m.films[film];
  const order = useMemo(() => m.films.map((x, i) => ({ i, name: title(x.title) })).sort((a, b) => a.name.localeCompare(b.name)), [m]);
  const node = picked ?? { layer: 1 as const, i: g.h1.indexOf(Math.max(...g.h1)) };
  const at = person * m.films.length + film;
  const gave = model.get('given').data[at];
  const part = model.get('kept').data[at];
  const close = () => setZoom(null);
  const toggle = (z: Zoom) => setZoom(zoom === z ? null : z);
  const open = (i: number) => {
    setInput(i);
    setZoom(i === 4 ? 'numbers' : 'lookup');
  };

  return (
    <NetPage
      title="DLRM Explainer"
      tagline="How a person and a film become a guess"
      kind="recorded"
      tour={TOUR}
      onTour={(i) => {
        const s = i === null ? null : TOUR[i];
        if (!s) {
          close();
          return;
        }
        setPerson(s.person ?? FIRST.person);
        setFilm(FIRST.film);
        setInput(s.input ?? 0);
        setPair(s.pair ?? 3);
        setNode(s.node ?? null);
        setZoom(s.zoom);
        // On a phone the board is wider than the screen: show the chance that this step is about.
        if (s.far) setTimeout(() => document.querySelector('.nx-stage')?.scrollTo({ left: 9999, behavior: reducedMotion() ? 'auto' : 'smooth' }), 0);
      }}
      controls={
        <>
          <label className="gp-select gp-select--short">
            <select aria-label="Person" value={person} onChange={(ev) => setPerson(Number(ev.target.value))}>
              {m.people.map((_, i) => (
                <option key={i} value={i}>
                  Person {i + 1}
                </option>
              ))}
            </select>
          </label>
          <label className="gp-select">
            <select aria-label="Film" value={film} onChange={(ev) => setFilm(Number(ev.target.value))}>
              {order.map((x) => (
                <option key={x.i} value={x.i}>
                  {x.name}
                </option>
              ))}
            </select>
          </label>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'best'} onClick={() => toggle('best')}>
            Best films
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'result'} onClick={() => toggle('result')}>
            How good is it?
          </button>
          <button type="button" className="xp-btn" aria-pressed={zoom === 'off'} onClick={() => toggle('off')}>
            Switch off a part
          </button>
        </>
      }
      article={<Article m={m} />}
    >
      <Net
        model={model}
        g={g}
        person={person}
        film={film}
        facts={[
          <span key="p">Person {person + 1}</span>,
          <span key="f">{title(f.title)}</span>,
          <span key="g">{f.genres.map((x) => m.genres[x]).join(', ')}</span>,
          <span key="d">{decadeName(m.decades[f.decade])}</span>,
          <dl key="n">
            {SHORT.map((n, i) => [<dt key={n}>{n}</dt>, <dd key={`${n}v`}>{i === 1 || i === 3 ? Math.round(Math.expm1(g.raw[i])) : num(g.raw[i], i === 4 ? 0 : 2)}</dd>])}
          </dl>,
        ]}
        zoom={zoom}
        pair={pair}
        node={node}
        gave={
          gave ? (
            <>
              Really gave <b>{stars(gave)}</b>. {part === 2 ? 'This rating was kept back.' : part === 1 ? 'This rating helped to choose when to stop.' : 'This rating was in the training.'}
            </>
          ) : (
            'This person has not rated the film.'
          )
        }
        onInput={open}
        onPair={(i) => (setPair(i), setZoom('pair'))}
        onNode={(n) => (setNode(n), setZoom('node'))}
        onZoom={setZoom}
      >
        {zoom === 'lookup' && <LookupCard model={model} g={g} person={person} film={film} input={input} onInput={open} onPerson={setPerson} onFilm={setFilm} onClose={close} />}
        {zoom === 'numbers' && <NumbersCard model={model} g={g} onInput={open} onClose={close} />}
        {zoom === 'pair' && <PairCard m={m} g={g} pair={pair} onPair={setPair} onClose={close} />}
        {zoom === 'node' && <NodeCard model={model} g={g} node={node} onNode={setNode} onClose={close} />}
        {zoom === 'answer' && <AnswerCard model={model} g={g} onClose={close} />}
        {zoom === 'result' && <ResultCard m={m} onClose={close} />}
        {zoom === 'off' && <OffCard model={model} g={g} person={person} film={film} onClose={close} />}
        {zoom === 'best' && <BestCard model={model} person={person} film={film} onFilm={setFilm} onClose={close} />}
      </Net>
    </NetPage>
  );
}

function Article({ m }: { m: Meta }) {
  const [a, , two] = m.results;
  return (
    <>
      <h2>What is DLRM?</h2>
      <p>
        DLRM stands for “deep learning recommendation model”. Facebook published it in 2019. It answers one question: how likely is it that this person will click on this thing? The same plan can
        guess if somebody will like a film.
      </p>
      <h2>Two kinds of facts</h2>
      <p>
        Some facts are numbers, such as a mean of stars. They can go straight into a network. Others are kinds, such as which film it is. Film 50 is not ten times film 5. So each kind gets a table
        with a learned row for every possible value. In large systems these tables are by far the largest part. Here they hold {whole(m.sizes.reduce((x, y) => x + y, 0) * m.dim)} of the{' '}
        {whole(m.info.params)} learned numbers.
      </p>
      <h2>Why multiply pairs?</h2>
      <p>
        A film is not good or bad for everybody. What counts is how well person and film fit together. The product of two vectors measures such a fit with one number. DLRM works out all pairs and
        lets a second network weigh them. In our small network the products with the plain numbers do most of this work. Person times film stays close to 0, because each film has too few ratings
        to learn a good row.
      </p>
      <h2>What is real on this page</h2>
      <p>
        We trained this small DLRM ourselves with PyTorch, in {num(m.info.seconds, 0)} seconds. It is far smaller than those in use. After {m.info.epochs} rounds through the ratings it stopped getting
        better on ratings outside the training. The saved weights run in your browser for every person and film you choose, and the results match PyTorch.
      </p>
      <div className="tf-scroll">
        <table className="tf-table">
          <tbody>
            {(
              [
                ['Ratings to learn from', whole(m.counts[0])],
                ['Ratings to choose when to stop', whole(m.counts[1])],
                ['Ratings kept back for the test', whole(m.counts[2])],
                ['Rows in the table of people', whole(m.sizes[0])],
                ['Rows in the table of films', whole(m.sizes[1])],
                ['Rows for genres and decades', `${m.sizes[2]} and ${m.sizes[3]}`],
                ['Numbers per row', m.dim],
                ['Products of pairs', m.pairs.length],
                ['Learned numbers in total', whole(m.info.params)],
                ['Right order on the test', pct(a.auc)],
                ['Right order of the simple rule', pct(two.auc)],
              ] as const
            ).map(([x, y]) => (
              <tr key={x}>
                <th scope="row">{x}</th>
                <td>{y}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>Trained and tested with PyTorch {m.torch.split('+')[0]}.</p>
      <h2>Be careful with such a network</h2>
      <p>
        It repeats what was popular. A film with few ratings has little chance to be shown, so it gets few new ones. It also learns only from people who chose to rate, and from films they chose to
        watch. And a table row says a lot about a person, even without a name.
      </p>
      <h2>The data</h2>
      <p>
        MovieLens ml-latest-small, by GroupLens at the University of Minnesota: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on
        Interactive Intelligent Systems 5, 4: 19:1–19:19. <a href="https://doi.org/10.1145/2827872">doi.org/10.1145/2827872</a>. The people in it have no names. We show {m.people.length} of them
        under new numbers.
      </p>
      <p>
        The numbers shown here come from that data set and may be passed on only under its terms: name the source, no commercial use without permission, and no hint that the University of Minnesota
        or GroupLens supports this page. The full terms are in the <a href="https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html">README of the data set</a>.
      </p>
      <h2>Go on from here</h2>
      <p>
        Tables of learned rows are also the first step in <a href="#/gpt2">GPT-2</a>. There each row stands for a piece of text.
      </p>
    </>
  );
}
