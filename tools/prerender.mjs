// The last step of `npm run build`. Writes one HTML file for each explainer into dist, with its words, title and
// description, so search engines, AI assistants and link previews can read it. Also writes sitemap.xml and llms.txt.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const dist = join(root, 'dist');

// The pages expect a browser. While building they only need this much of one.
process.env.NODE_ENV = 'production';
const pen = new Proxy({}, { get: (_, name) => (name === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }) : () => {}), set: () => true });
globalThis.document = {
  documentElement: { hasAttribute: () => false, getAttribute: () => null },
  createElement: () => ({ getContext: () => pen, toDataURL: () => 'data:,' }),
};
globalThis.fetch = async (path) => new Response(readFileSync(join(root, 'public', path)));

/** Width and height from the header of a JPEG file. */
function jpegSize(file) {
  const b = readFileSync(file);
  for (let i = 2; i < b.length; i += 2 + b.readUInt16BE(i + 2)) {
    if (b[i + 1] >= 0xc0 && b[i + 1] <= 0xc3) return [b.readUInt16BE(i + 7), b.readUInt16BE(i + 5)];
  }
  throw new Error(`No size in ${file}`);
}

const { pages, sitemap, llms } = await import(pathToFileURL(join(root, 'node_modules/.cache/prerender/prerender.js')));
const shell = readFileSync(join(dist, 'index.html'), 'utf8');
const HEAD = /<!--head-->[\s\S]*<!--\/head-->/;
const BODY = '<div id="root"></div>';
if (!HEAD.test(shell) || !shell.includes(BODY)) throw new Error('index.html has lost the places for the head or the body');

const built = await pages((id) => jpegSize(join(root, `public/explainers-data/covers/${id}.jpg`)));
for (const { path, head, body } of built) {
  const text = body.replace(/<[^>]*>/g, ' ').split(/\s+/).length;
  if (text < 200) throw new Error(`${path} has only ${text} words`);
  mkdirSync(join(dist, path), { recursive: true });
  // Replace with functions: a "$" in the text must stay a "$".
  writeFileSync(join(dist, path, 'index.html'), shell.replace(HEAD, () => head).replace(BODY, () => `<div id="root">${body.replace(/<img[^>]*src="data:,"[^>]*>/g, '')}</div>`));
}
writeFileSync(join(dist, 'sitemap.xml'), sitemap());
writeFileSync(join(dist, 'llms.txt'), llms());
console.log(`Wrote ${built.length} pages, sitemap.xml and llms.txt`);
