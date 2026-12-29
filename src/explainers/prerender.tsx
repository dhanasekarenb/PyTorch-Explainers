import type { ReactNode } from 'react';
import { prerenderToNodeStream } from 'react-dom/static';
import { GROUPS, READY, type Entry } from './catalog';
import { loadPack, missing } from './engine/pack';
import { Gallery } from './Gallery';
import { AUTHOR, HOME_ABOUT, HOME_TITLE, REPO, SITE, aboutOf, pathOf, titleOf } from './seo';
import { Footer } from './ui';

/** Used only while building (tools/prerender.mjs): the words of every page as plain HTML, and the files that list the pages. */

async function html(node: ReactNode): Promise<string> {
  // A page asks for its numbers while it is drawn. Load what it asked for and draw it again, until nothing is missing.
  for (let i = 0; i < 5; i++) {
    missing.clear();
    let failed: unknown;
    const { prelude } = await prerenderToNodeStream(node, { onError: (error) => void (failed ??= error) });
    if (failed) throw failed;
    const out = await new Response(prelude as unknown as BodyInit).text();
    if (!missing.size) return out;
    await Promise.all([...missing].map((path) => loadPack(path)));
  }
  throw new Error(`Still missing: ${[...missing].join(', ')}`);
}

const esc = (s: string) => s.replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;');
const person = { '@type': 'Person', name: AUTHOR.name, url: AUTHOR.url, sameAs: [AUTHOR.url] };
const site = { '@type': 'WebSite', '@id': `${SITE}/#site`, name: 'PyTorch Explainers', url: `${SITE}/` };

function head({ title, about, path, image, size, alt, data }: { title: string; about: string; path: string; image: string; size: [number, number]; alt: string; data: object[] }) {
  const og = { type: 'website', site_name: 'PyTorch Explainers', title, description: about, url: SITE + path, image: SITE + image, 'image:width': size[0], 'image:height': size[1], 'image:alt': alt };
  return [
    `<title>${esc(title)}</title>`,
    `<meta name="description" content="${esc(about)}" />`,
    `<link rel="canonical" href="${SITE}${path}" />`,
    `<meta name="robots" content="index, follow, max-image-preview:large" />`,
    `<meta name="author" content="${esc(AUTHOR.name)}" />`,
    ...Object.entries(og).map(([k, v]) => `<meta property="og:${k}" content="${esc(String(v))}" />`),
    `<meta name="twitter:card" content="summary_large_image" />`,
    `<script type="application/ld+json">${JSON.stringify({ '@context': 'https://schema.org', '@graph': data }).replaceAll('<', '\\u003c')}</script>`,
  ].join('\n    ');
}

export interface Built {
  path: string;
  head: string;
  body: string;
}

async function explainer(x: Entry, coverSize: [number, number]): Promise<Built> {
  const Page = x.page!;
  const group = GROUPS.find((g) => g.entries.includes(x))!;
  const image = `/explainers-data/covers/${x.id}.jpg`;
  const alt = `Diagram of the ${x.name} network from its interactive explainer`;
  const near = group.entries.filter((o) => o.page && o !== x);
  const body = await html(
    <>
      <header className="xp-top">
        <nav aria-label="Home">
          <a href="/" className="xp-home">
            PyTorch Explainers
          </a>
        </nav>
      </header>
      <main className="xp-page">
        <Page />
        <img src={image} alt={alt} width={coverSize[0]} height={coverSize[1]} loading="lazy" className="xp-cover" />
        {near.length > 0 && (
          <section className="xp-group">
            <h2>More explainers: {group.name.toLowerCase()}</h2>
            <ul>
              {near.map((o) => (
                <li key={o.id}>
                  <a href={pathOf(o.id)}>{o.name}</a>
                  <span className="xp-muted">{o.about}</span>
                </li>
              ))}
            </ul>
          </section>
        )}
        <Footer />
      </main>
    </>,
  );
  const url = SITE + pathOf(x.id);
  return {
    path: pathOf(x.id),
    body,
    head: head({
      title: titleOf(x),
      about: aboutOf(x),
      path: pathOf(x.id),
      image,
      size: coverSize,
      alt,
      data: [
        site,
        {
          '@type': 'LearningResource',
          '@id': url,
          url,
          name: `${x.name} Explainer`,
          description: aboutOf(x),
          image: SITE + image,
          inLanguage: 'en',
          isAccessibleForFree: true,
          learningResourceType: 'Interactive visualization',
          about: [x.name, 'Neural network', 'Deep learning', 'PyTorch'],
          author: person,
          isPartOf: { '@id': site['@id'] },
        },
        {
          '@type': 'BreadcrumbList',
          itemListElement: [
            { '@type': 'ListItem', position: 1, name: 'PyTorch Explainers', item: `${SITE}/` },
            { '@type': 'ListItem', position: 2, name: x.name, item: url },
          ],
        },
      ],
    }),
  };
}

async function home(): Promise<Built> {
  return {
    path: '/',
    body: await html(
      <main>
        <Gallery />
      </main>,
    ),
    head: head({
      title: HOME_TITLE,
      about: HOME_ABOUT,
      path: '/',
      image: '/preview.jpg',
      size: [1200, 630],
      alt: 'PyTorch Explainers: pictures of six neural networks, with every part open to click',
      data: [
        { ...site, description: HOME_ABOUT, inLanguage: 'en', author: person },
        {
          '@type': 'ItemList',
          name: 'Interactive neural network explainers',
          numberOfItems: READY.length,
          itemListElement: READY.map((x, i) => ({ '@type': 'ListItem', position: i + 1, name: x.name, url: SITE + pathOf(x.id) })),
        },
      ],
    }),
  };
}

export async function pages(coverSize: (id: string) => [number, number]): Promise<Built[]> {
  const out = [await home()];
  const failed: string[] = [];
  for (const x of READY) {
    try {
      out.push(await explainer(x, coverSize(x.id)));
    } catch (error) {
      failed.push(`${x.id}: ${error instanceof Error ? error.stack : error}`);
    }
  }
  if (failed.length) throw new Error(`Could not write ${failed.length} pages\n${failed.join('\n')}`);
  return out;
}

export const sitemap = () =>
  `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${['/', ...READY.map((x) => pathOf(x.id))]
    .map((p) => `  <url><loc>${SITE}${p}</loc></url>`)
    .join('\n')}\n</urlset>\n`;

/** A short map of the site for AI assistants. See llmstxt.org. */
export const llms = () =>
  `# PyTorch Explainers

> ${READY.length} free interactive web pages that show how neural networks work. Each page draws one network on one screen. Click a part to see the calculation behind it with real numbers.

Made by ${AUTHOR.name} (${AUTHOR.url}). Source code: ${REPO} (MIT licence). Independent project, inspired by CNN Explainer and Transformer Explainer from the Polo Club of Data Science at Georgia Tech. Not made by them, and not connected to them or to PyTorch.

Labels: "live" means that the model runs in the browser. "recorded" means that the page shows values saved from a real PyTorch run. "structure" means real layers and sizes, but no values.

${GROUPS.map(
  (g) =>
    `## ${g.name} (${g.source})\n\n${g.entries
      .filter((x) => x.page)
      .map((x) => `- [${x.name}](${SITE}${pathOf(x.id)}): ${x.about}. Label: ${x.kind}.`)
      .join('\n')}`,
).join('\n\n')}
`;
