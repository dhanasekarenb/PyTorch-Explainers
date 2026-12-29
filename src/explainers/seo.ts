import type { Entry } from './catalog';

/** Names, titles and descriptions that search engines, AI assistants and link previews read. */
export const SITE = 'https://pytorch-explainers.pages.dev';
export const AUTHOR = { name: 'Dhanasekaren', url: 'https://github.com/dhanasekarenb' };
export const REPO = 'https://github.com/dhanasekarenb/PyTorch-Explainers';

export const HOME_TITLE = 'PyTorch Explainers: interactive neural network visualizations';
export const HOME_ABOUT =
  '67 free interactive explainers for neural networks: ResNet, Transformer, GPT-2, LSTM, YOLO, CLIP and more. Click any layer to see how it works.';

export const pathOf = (id: string) => `/${id}/`;
export const titleOf = (x: Entry) => `${x.name} Explainer: interactive visualization`;

/** Says only what the page can do: a structure page has no values to show. */
export const aboutOf = (x: Entry) =>
  `Interactive ${x.name} explainer. ${x.about}. ${
    x.kind === 'structure' ? 'Explore its real layers and sizes, step by step.' : 'Click a part to see the real numbers and the maths behind it.'
  }`;
