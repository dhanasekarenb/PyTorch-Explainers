# How to add an explainer

Thank you for helping. Please read these first:

- [docs/build-rules.md](docs/build-rules.md): the rules every page follows
- [docs/architecture.md](docs/architecture.md): how the site works
- [docs/numbers-and-checks.md](docs/numbers-and-checks.md): how the numbers are saved and checked

## The idea

One network fills one screen, from left to right. A click on a part opens a card with the real calculation, and the rest fades. A tour and a short article go with it.

Every page teaches its own idea. It should not feel like a copy of a related page.

## Before you start

1. Install Node 24 and run `npm install`.
2. Run `npm run dev` and open http://localhost:5200.
3. Look at some finished pages. [ResNet](src/explainers/models/resnet) is a recorded model. [ViT](src/explainers/models/vit) and [LSTM](src/explainers/models/lstm) are live models.
4. Choose an id in small letters, for example `my-model`. The same id is used for the page, the data folder and the cover. The Python file uses underscores: `my_model.py`.

## Step by step

### 1. Choose the kind

- `live`: the model is small enough to run in the browser.
- `recorded`: you run it once in Python and save the values.
- `structure`: it is too heavy to run. You show only its real layers and sizes.

### 2. Check the licences

Check the model, the data and every photo, sound and clip **before** you use them. The licence must allow you to publish them in a public repository. If you cannot find a licence, say so. Do not guess.

### 3. Save the numbers

Write `tools/explainers/my_model.py`. Use `write_pack` and `quantize` from [common.py](tools/explainers/common.py). The files go to `public/explainers-data/my-model/`.

- Save about 10 channels for each layer, not all of them. State the real number on the page.
- Also save reference values from PyTorch for the check.
- Use 16 bits or 32-bit decimals where a shown sum must add up.
- Keep the data of one model under about 5 MB.
- Run one experiment for real, and report it honestly, even when little changes.

### 4. Build the page

Make `src/explainers/models/my-model/Page.tsx` with a default export. Load the data with `usePack` and put everything into `NetPage`:

- `title`, `tagline` and `kind`
- `controls`: the inputs above the network
- a `Stage` as the child: the drawing board with the network
- `tour`: 8 to 12 steps
- `article`: what the model is, what is real on the page, and the credits with their licences

Put the sums in plain `.ts` files without React. Then the page and the check use the same code. Give your CSS classes their own short prefix.

You may import from the shared folders and from other models. If a shared part needs a change, make it a separate change and check the pages that use it.

### 5. Write the check

Write `src/explainers/models/my-model/check.mjs`. It must:

- load the saved files and do the page's sums with the page's own code
- compare the results with the values saved from PyTorch, for every example
- print a line for each comparison. A check that prints nothing counts as failed
- end with exit code 1 when something does not match

`npm run check` finds the file by its name. You do not need to add it to a list.

### 6. Add it to the gallery

- Add an entry with its `kind` and `page` to [catalog.ts](src/explainers/catalog.ts).
- Add one inviting line to `INVITE` in [Gallery.tsx](src/explainers/Gallery.tsx).
- Add the part of the board for the cover to `crop` in [covers.mjs](tools/explainers/covers.mjs). Then, with the site running, make the picture: `npm run covers -- http://localhost:5200 my-model`

### 7. Add the licences

Add a row for your folder to [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Add your model to the list in the [README](README.md).

## Before you send it

```bash
npm run typecheck
npm run check
npm run build
```

Then look at the real page:

- 1440 by 900 in the light theme, 1280 by 800 in the dark theme, and 375 by 812 with reduced motion
- every card and every tour step
- arrow keys, Enter and Escape
- no errors in the console, and no sideways scroll of the whole page

## Rules that matter most

- Every number comes from PyTorch or is calculated from its values. Never invent a value.
- Say only what you are sure of.
- Sounds never play by themselves. The page must make sense without hearing them.
- Write plain, simple English.
- The start page and the shared network view credit the Polo Club of Data Science. Keep that credit.

## Licence of your work

The project's own code is under the [MIT licence](LICENSE). Send only work that you may share under it. Data keeps its own licence.
