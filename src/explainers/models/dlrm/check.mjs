// The page's sums against values saved from PyTorch. Run: node <this file>
import { checker, load } from '../gpt2/checking.mjs';
import { guess, relu, title } from './run.ts';

const { say, same, done } = checker();
const m = load('dlrm/model');
const ref = load('dlrm/check');
const all = [];
m.meta.people.forEach((_, i) => m.meta.films.forEach((_, j) => all.push(guess(m, i, j))));
same('five vectors', all.flatMap((g) => g.vectors), ref.get('vectors').data, 1e-5);
same('input of the second network', all.map((g) => g.top), ref.get('top').data, 1e-4);
same('its first layer after ReLU', all.map((g) => relu(g.h1)), ref.get('h1').data, 1e-4);
same('its second layer after ReLU', all.map((g) => relu(g.h2)), ref.get('h2').data, 1e-4);
same('chances', Float32Array.from(all, (g) => g.p), ref.get('p').data, 1e-5);
const names = m.meta.films.map((f) => title(f.title));
say(new Set(names).size === names.length, `${names.length} titles, all different`);
say(m.meta.pairs.length === 10 && m.meta.off.length === 15, '10 products, 15 runs with a part off');
done();
