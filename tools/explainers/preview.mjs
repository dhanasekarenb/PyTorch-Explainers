// Makes public/preview.jpg, the picture that shows when someone shares the start page. Run from the project root: node tools/explainers/preview.mjs
// Set CHROMIUM to the browser's path if it is not /usr/bin/chromium.
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright-core';
const img = (id) => `<img src="data:image/jpeg;base64,${readFileSync(`public/explainers-data/covers/${id}.jpg`, 'base64')}">`;
const font = readFileSync('node_modules/@fontsource-variable/atkinson-hyperlegible-next/files/atkinson-hyperlegible-next-latin-wght-normal.woff2', 'base64');
const b = await chromium.launch({ executablePath: process.env.CHROMIUM || '/usr/bin/chromium' });
const p = await b.newPage({ viewport: { width: 1200, height: 630 } });
await p.setContent(`<style>
@font-face { font-family: A; src: url(data:font/woff2;base64,${font}); font-weight: 200 800; }
body { margin: 0; width: 1200px; height: 630px; box-sizing: border-box; padding: 40px 48px; background: #eceff2; color: #14181f; font-family: A; display: grid; grid-template-rows: auto 1fr; gap: 26px; }
h1 { margin: 0; font-size: 60px; line-height: 1; font-weight: 750; } p { margin: 12px 0 0; font-size: 29px; }
div { display: grid; grid-template: 1fr 1fr / repeat(3, 1fr); gap: 16px; min-height: 0; } img { width: 100%; height: 100%; object-fit: cover; border-radius: 10px; min-height: 0; }
</style><header><h1>PyTorch Explainers</h1><p>See inside 67 neural networks. Click any part to see its real numbers.</p></header>
<div>${['resnet', 'gpt2', 'transformer', 'lstm', 'mask-rcnn', 'vit'].map(img).join('')}</div>`);
await p.evaluate(() => document.fonts.ready);
await p.screenshot({ path: 'public/preview.jpg', type: 'jpeg', quality: 86 });
await b.close();
