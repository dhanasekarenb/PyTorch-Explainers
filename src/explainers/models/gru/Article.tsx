import { useEffect, useState } from 'react';
import { pct } from '../../ui';
import type { GruMeta } from './gru';

const whole = (n: number) => n.toLocaleString('en');
type Sister = Pick<GruMeta, 'params' | 'top1' | 'top3'>;

/** The LSTM page's own numbers, from its data file, so the two pages can never disagree. */
function useLstm(): Sister | null {
  const [meta, setMeta] = useState<Sister | null>(null);
  useEffect(() => {
    let on = true;
    fetch('/explainers-data/lstm/model.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => on && j && setMeta(j.meta))
      .catch(() => {}); // The article reads well without the comparison.
    return () => {
      on = false;
    };
  }, []);
  return meta;
}

export function Article({ meta }: { meta: GruMeta }) {
  const lstm = useLstm();
  const { hidden: H, embed: E } = meta;
  const block = H * E + H * H + 2 * H;
  return (
    <>
      <h2>What is a GRU?</h2>
      <p>
        GRU means gated recurrent unit. It is a network for things that come in order, such as text, sound or prices. It reads one piece at a
        time and passes a memory on to the next step. It was introduced in 2014, many years after the LSTM, as a simpler cell with gates.
      </p>
      <p>
        At every step the cell makes a new idea from the letter and the old memory. Then it blends the two. The reset gate says how much of
        the past the new idea may hear. The update gate says how much of the old memory stays. A gate is just {H} numbers between 0 and 1.
      </p>
      <h2>How it differs from an LSTM</h2>
      <p>
        An <a href="#/lstm">LSTM</a> has three gates and carries two things: a memory and an output. A GRU has two gates and carries one
        thing. Its memory is also its output. An LSTM decides separately what to forget and what to store. In a GRU these are one choice:
        whatever is not kept is filled with the new idea. That is why its memory always stays between −1 and 1.
      </p>
      <p>
        So a GRU cell needs three blocks of weights where an LSTM needs four. Here each block has {whole(block)} numbers. That is{' '}
        {whole(3 * block)} for the GRU cell and {whole(4 * block)} for the LSTM cell of the same size.
      </p>
      {lstm && (
        <div className="gru-compare">
          <table>
            <caption>Both models, tested on the same {whole(meta.valChars)} characters they had never seen</caption>
            <thead>
              <tr>
                <td />
                <th scope="col">GRU</th>
                <th scope="col">LSTM</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Learned numbers, whole model</th>
                <td>{whole(meta.params)}</td>
                <td>{whole(lstm.params)}</td>
              </tr>
              <tr>
                <th scope="row">First guess right</th>
                <td>{pct(meta.top1)}</td>
                <td>{pct(lstm.top1)}</td>
              </tr>
              <tr>
                <th scope="row">Right letter in the first three</th>
                <td>{pct(meta.top3)}</td>
                <td>{pct(lstm.top3)}</td>
              </tr>
            </tbody>
          </table>
          <p>
            Both had the same text, letters, memory size and number of training steps. Each was trained once, so a small gap does not show
            that one is better.
          </p>
        </div>
      )}
      <h2>Two details of PyTorch</h2>
      <p>
        This page follows PyTorch’s own nn.GRU. There, an update gate near 1 keeps the old memory, and one near 0 takes the new idea. Many
        texts write it the other way round. Both are the same idea, but check which one you are reading.
      </p>
      <p>
        PyTorch also uses the reset gate late. It first multiplies the old memory by its weights, and only then applies the gate. The first
        GRU paper applies the gate to the memory before the weights. That is why this page shows the mixed memory as its own square.
      </p>
      <h2>How to use this page</h2>
      <p>
        Type in the box, or press Add letter to let the model write. Click a letter to open the cell there. Point at any small square to see
        the same cell number in every part. Click a part to see its sum. The width of a coloured band after a gate is the average of that
        gate. Where the kept memory and the new idea meet, their widths always add up to the full band.
      </p>
      <p>
        Then hold a gate at 0 or 1 and count the right guesses. The model was not trained that way, so this shows how much it relies on the
        gate. It does not show how good a model built without that gate would be.
      </p>
      <h2>When do people pick which?</h2>
      <p>
        A GRU is a good choice when you want a gated memory with fewer weights, for example on a small device. An LSTM has a separate memory
        that can grow past 1, which can help, but costs more weights. Which one scores better depends on the task, so people often try both.
        A plain <a href="#/rnn">RNN</a> is smaller still, but it has no gates and finds it harder to learn from things far back in the text.
        For large language models, most people now use Transformers.
      </p>
      <h2>What this small model is</h2>
      <p>
        It is nn.GRU with {H} memory cells, and it runs in your browser. It was trained on {whole(meta.trainChars)} characters of English help
        text from Python’s standard library, which is why it likes words such as “return” and “default”. It is far too small to understand
        meaning, and it will probably do worse on other kinds of writing. We do not say what a single memory cell means, because the numbers
        alone do not show it.
      </p>
    </>
  );
}
