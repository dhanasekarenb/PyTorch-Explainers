// Makes the gallery pictures from the explainers themselves.
// Start the dev server, then run from the project root: npm run covers -- http://localhost:5200 [id ...]
// Set CHROMIUM to the browser's path if it is not /usr/bin/chromium.
import { createRequire } from 'node:module';
import { mkdirSync } from 'node:fs';
const { chromium } = createRequire(process.cwd() + '/')('playwright-core');
const out = 'public/explainers-data/covers';
mkdirSync(out, { recursive: true });
const b = await chromium.launch({ executablePath: process.env.CHROMIUM || '/usr/bin/chromium' });
// The part of each board to show, 16:10.
const crop = { wav2vec2: [0.38, 0.02, 0.46], hubert: [0.3, 0, 0.5], rnnt: [0.54, 0.02, 0.45], emformer: [0.15, 0.05, 0.44], wav2letter: [0.2, 0.34, 0.5], deepspeech: [0.31, 0.02, 0.39], conformer: [0.18, 0.03, 0.42], raft: [0.36, 0.08, 0.64], 'video-resnet': [0, 0.1, 0.62], s3d: [0, 0.1, 0.62], mvit: [0, 0.08, 0.6], swin3d: [0, 0.04, 0.62], unet: [0, 0, 0.62], vae: [0.3, 0.05, 0.6], gan: [0, 0, 0.62], clip: [0.55, 0, 0.45], sam: [0.4, 0.33, 0.5], yolo: [0.55, 0.04, 0.45], 'stable-diffusion': [0.17, 0.03, 0.6], tacotron2: [0, 0.03, 0.55], wavernn: [0.5, 0.02, 0.5], 'conv-tasnet': [0.2, 0.02, 0.57], hdemucs: [0.1, 0, 0.6], 'squim-objective': [0.5, 0, 0.5], 'squim-subjective': [0.11, 0, 0.64], gpt2: [0.02, 0, 0.62], bert: [0.02, 0, 0.62], t5: [0.08, 0.33, 0.6], llama: [0.02, 0, 0.62], moe: [0.06, 0.1, 0.56], whisper: [0.28, 0, 0.47], dlrm: [0.4, 0.06, 0.6], fcn: [0.38, 0, 0.62], deeplabv3: [0.23, 0, 0.42], lraspp: [0.25, 0, 0.42], swin: [0, 0.02, 0.62], maxvit: [0.115, 0.07, 0.55], 'faster-rcnn': [0.49, 0.05, 0.51], 'mask-rcnn': [0.44, 0.08, 0.56], 'keypoint-rcnn': [0.49, 0.12, 0.51], ssd: [0.27, 0, 0.73], ssdlite: [0.25, 0, 0.75], retinanet: [0.25, 0, 0.75], fcos: [0.62, 0.03, 0.38], 'mobilenet-v3': [0, 0, 0.62], mnasnet: [0, 0, 0.62], efficientnetv2: [0, 0, 0.62], vgg: [0, 0.1, 0.62], 'inception-v3': [0.26, 0.15, 0.56], resnext: [0.14, 0.08, 0.5], 'wide-resnet': [0.12, 0.05, 0.42], regnet: [0.12, 0.08, 0.5], convnext: [0, 0, 0.62], quantization: [0, 0, 0.62], resnet: [0, 0, 0.56], vit: [0.015, 0.115, 0.6], lstm: [0.008, 0.02, 0.8], alexnet: [0, 0.028, 0.62], densenet: [0.125, 0.07, 0.52], rnn: [0.008, 0.02, 0.8], gru: [0.008, 0.02, 0.8], transformer: [0, 0, 0.76], squeezenet: [0, 0.03, 0.62], 'mobilenet-v2': [0, 0, 0.62], 'shufflenet-v2': [0.2, 0.1, 0.56], googlenet: [0.258, 0.085, 0.63], efficientnet: [0, 0.07, 0.6] };
const only = process.argv.slice(2);
const base = only[0]?.startsWith('http') ? only.shift().replace(/\/$/, '') : 'http://localhost:5200';
const todo = Object.entries(crop).filter(([id]) => !only.length || only.includes(id));
const shoot = async ([id, [x, y, w]]) => {
    const p = await b.newPage({ viewport: { width: 1440, height: 900 }, colorScheme: 'light' });
    await p.goto(`${base}/#/${id}`);
    await p.getByRole('button', { name: 'Close the tour' }).click();
    await p.waitForTimeout(1200);
    const r = await p.locator('.nx-stage-size').boundingBox();
    const width = r.width * w;
    await p.screenshot({ path: `${out}/${id}.jpg`, quality: 86, type: 'jpeg', clip: { x: r.x + r.width * x, y: r.y + r.height * y, width, height: Math.min(width * 0.625, r.height * (1 - y)) } });
};
await Promise.all([0, 1, 2].map(async () => {
  for (let next; (next = todo.shift()); ) await shoot(next);
}));
await b.close();
