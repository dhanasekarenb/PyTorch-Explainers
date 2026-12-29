# How the site is built

The site is a set of plain files made with React, TypeScript and Vite. There is no server part and no database. All code is in [src/explainers](../src/explainers).

## The list of explainers

[catalog.ts](../src/explainers/catalog.ts) holds every explainer in groups. An entry has an id, a name, one line about it, a kind (`live`, `recorded` or `structure`) and a `page`.

`page` loads the code of that explainer only when someone opens it. [Gallery.tsx](../src/explainers/Gallery.tsx) draws the start page from the same list.

## Addresses

[App.tsx](../src/explainers/App.tsx) reads the path of the address:

- `/` is the gallery
- `/resnet/` is the explainer with the id `resnet`
- an unknown id shows a short message with a link back

Old addresses such as `/#/resnet` still work: the page changes them to the new form. The build writes a real HTML file for each address, so a host needs no special rules. If the code of a page does not load, a message with a "Try again" button appears.

## What search engines and AI assistants read

The network is drawn by JavaScript, and many crawlers do not run it. So the last step of the build, [prerender.mjs](../tools/prerender.mjs), draws the words of each page (the article and the tour) with [prerender.tsx](../src/explainers/prerender.tsx) and saves them as `dist/<id>/index.html`. When the app has loaded, it takes the place of these words.

Each file also gets its own title, description, address, link preview and structured data. The texts come from the catalog through [seo.ts](../src/explainers/seo.ts), which also holds the address of the site. If the site moves to another domain, change it there and in `public/robots.txt`.

The same step writes `sitemap.xml` and `llms.txt` from the catalog, so a new explainer is listed without extra work. The build stops if a page cannot be drawn or has fewer than 200 words. While drawing there is no real browser: code that runs before the first paint may not use `window`.

`public/preview.jpg` is the picture of the start page in link previews. `node tools/explainers/preview.mjs` makes it again.

## The data

Each explainer has a folder in `public/explainers-data/`. Most values are in packs. A pack is two files with the same name:

- `<name>.bin`: arrays of numbers, one after the other
- `<name>.json`: where each array starts, its shape and type, and a `meta` part with names and settings

There are three types:

| Type | Stored as | How it is read |
|---|---|---|
| `f32` | 32-bit decimals | as they are |
| `u16` | whole numbers from 0 to 65,535 | with `lo` and `hi`: `lo + stored / 65535 * (hi - lo)` |
| `u8` | whole numbers from 0 to 255 | with `lo` and `hi`: `lo + stored / 255 * (hi - lo)` |

Without `lo` and `hi`, whole numbers stay as they are. Each array starts at a multiple of 4 bytes.

[pack.ts](../src/explainers/engine/pack.ts) reads packs. `loadPack` fetches both files once and keeps them. If loading fails, it forgets the try, so the visitor can try again. `usePack` in [ui](../src/explainers/ui/index.tsx) is the React version. It also gives the loading and error messages.

The files are loaded from `/explainers-data/`, from the root of the domain. This is why the site does not work in a subfolder without changes.

## The engine

[engine](../src/explainers/engine) holds maths without React: softmax, linear layers, layer norm, convolution at one place, an LSTM and a small Vision Transformer. Other models keep their own maths in their own folder, for example `models/unet/nn.ts`.

SqueezeNet is the largest live model. It runs in a [worker](../src/explainers/models/squeezenet/worker.ts), so the page can still react.

Because these files have no React in them, Node can run them too. The checks use this.

## The network view

[net](../src/explainers/net/index.tsx) is shared by all pages. The main parts are:

- `NetPage`: the title bar, the controls, the network, the article, the credit and the tour
- `Stage`: the drawing board. It has a fixed size in design pixels and is scaled to the window. On narrow screens it keeps a readable size and scrolls sideways
- `At`: puts something at a place on the board. It can also fade it
- `Neuron` and `Pixels`: draw a map of values, one pixel for each value
- `Wires` and `Wire`: the lines between the parts
- `Card`: the zoom card with the calculation
- `useSweep`: walks through the steps of an animation

The whole network is one Tab stop. The arrow keys move between its parts, Enter opens one, and Escape goes back.

## Tours

A tour is a list of steps with a title and a text. It opens at step 1 when the page opens. When the step changes, `NetPage` calls `onTour`, and the page opens the part that the step talks about. `left: true` moves the tour card to the left side, so it does not hide that part.

## Colours and theme

One rule holds on all pages ([color.ts](../src/explainers/ui/color.ts)): blue is positive, red is negative, teal and brown are weights, purple is a share from 0 to 1. A stronger colour is further from zero.

A small script in [index.html](../index.html) sets light or dark before the first paint. It uses the saved choice, or else the setting of the device. The button on each page changes it and saves the choice in the browser. This is the only thing the site saves.

## Reduced motion

The same script looks at the "reduced motion" setting of the device. If it is on, moving lines and transitions stop, and animations start paused on their last step. You can still play them with the button. The site has no switch of its own for this.

## Sound

The sound pages share one player in [models/tacotron2/sound](../src/explainers/models/tacotron2/sound). Nothing plays by itself. A new sound stops the last one, and there is a limit on how loud a sound can be.
