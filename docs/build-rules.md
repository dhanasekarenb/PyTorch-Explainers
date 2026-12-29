# Build rules

For anyone adding an explainer to PyTorch Explainers.

Each explainer shows one network as **one full-screen picture** that flows from left to right, in the manner of Polo Club's CNN
Explainer and Transformer Explainer. Click a part and the rest fades while a card plays the real sum. A guided tour and a short
article go with it. Do not build an article page cut into sections.

## Read first

- `src/explainers/net/`: the shared full-screen view. Use it.
- `src/explainers/ui/` and `src/explainers/engine/`: shared controls, colours and sums.
- One or two finished models in `src/explainers/models/` that are close to yours. Copy their form and their quality.
- `tools/explainers/common.py` and the exporters of those models.

## Every page

- The whole network is on the board, with one block open wide and the others thin where that helps.
- Draw about 10 channels per layer, chosen well, and state the real counts.
- Cards show real numbers. Every sum shown must add up, so include batch norm and bias. End with the class score and the softmax
  where the model has them.
- Include one experiment that PyTorch really ran, and report it honestly, even when little changes.
- A tour of 8 to 12 steps.
- A short article: what the model is, what is real on this page, a table from the library's own data and links to related
  explainers. The shared page view adds the credit to Polo Club under it.
- The page teaches its own idea. It must not feel like a copy of its relatives.
- Recorded picture models use the same five photos and credits as ResNet, with the transform that belongs to the weights.

## Sound models

- The sound is the picture: a wave or a spectrogram takes the place of the photo, with time running from left to right.
- Visitors can play every sound they see. Nothing plays by itself, one sound plays at a time, there is a volume limit and a
  marker moves over the picture while it plays.
- Store short clips as small WAV or Ogg files next to the model's data.
- Everything must also make sense without hearing it: show the words, the wave and the numbers.
- Say where each recording comes from and what its licence is. If a model was trained for this project, say on what, for how long
  and how well it does.

## Honesty and data

- Every number comes from PyTorch or is computed from its values, and is checked against PyTorch. Never invent values.
- State only facts you are sure of.
- Label the page truthfully: **Live** runs in the browser, **Recorded** shows values saved from a real run and **Structure only**
  shows how a model is built when it is too heavy to run.
- Only use pictures, sounds, weights and data whose licence allows it, and credit them on the page.
- Keep one model's data under about 5 MB. No file may be over 25 MB. Store 16 bits where shown sums must add up.

## Look and words

- Blue is positive, red is negative, teal and brown are weights and purple is a share (`src/explainers/ui/color.ts`).
- Plain simple English. No em dashes.
- Give your CSS classes a short prefix of their own, so pages do not affect each other.
- View and interact only: nothing is edited or saved.
- On a phone a card may be wider than the screen, but its title and close button stay reachable without a sideways scroll.

## Where things go

| What | Where |
| --- | --- |
| Page, cards, styles and check | `src/explainers/models/<id>/` |
| Saved data | `public/explainers-data/<id>/` |
| Exporter | `tools/explainers/<id with underscores>.py` |
| Entry in the list | `src/explainers/catalog.ts` |
| One line of invitation on the start page | `INVITE` in `src/explainers/Gallery.tsx` |
| Cover crop | `crop` in `tools/explainers/covers.mjs` |

Import from shared code and from other models freely. If you change shared code, check the other pages that use it.

The exporters need Python with PyTorch, torchvision and the other packages their imports name. They read weights from the usual
PyTorch cache (`~/.cache/torch/hub/checkpoints/`) or from the folders named at the top of each file.

## Check before you finish

- `src/explainers/models/<id>/check.mjs` proves that the page's sums match the saved PyTorch values for every example.
- `npm run check`, `npm run typecheck` and `npm run build` all pass.
- Start the site with `npm run dev` and look at real screenshots at 1440 x 900 light, 1280 x 800 dark and
  375 x 812 with reduced motion: the whole page, every card and every tour step. Fix overlaps, clipped or crowded labels, text
  that is hard to read and tour cards that hide what they describe (`left: true` on a step moves the card to the left).
- There are no console errors and the page does not overflow sideways.
- Arrow keys, Enter and Escape work.

## Cover picture

The start page shows a 16:10 picture of each explainer. Add a crop to `tools/explainers/covers.mjs` as `[x, y, width]`, each a
fraction of the board. Then, with the site running on port 5200:

```
npm run covers -- http://localhost:5200 <id>
```
