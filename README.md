# PyTorch Explainers

**Try it online: [pytorch-explainers.pages.dev](https://pytorch-explainers.pages.dev)**

<a href="https://pytorch-explainers.pages.dev"><img src="docs/demo.gif" alt="Demo: clicking a ResNet filter and block to see their real numbers, then GPT-2 writing a text one piece at a time" width="900"></a>

67 interactive pages that open up neural networks: most of them are models from torchvision and torchaudio or layers from `torch.nn`, and 14 are famous models from elsewhere. Each page draws one network on one screen, and you click a part to see the real numbers behind it.

<img src="public/explainers-data/covers/resnet.jpg" alt="ResNet: a photo of a cup flows from left to right through the layers" width="400"> <img src="public/explainers-data/covers/gpt2.jpg" alt="GPT-2: attention inside one block" width="400">
<img src="public/explainers-data/covers/mask-rcnn.jpg" alt="Mask R-CNN: maps on the left, the found cup on the right" width="400"> <img src="public/explainers-data/covers/lstm.jpg" alt="LSTM: the gates of one step" width="400">

Inspired by CNN Explainer and Transformer Explainer from the Polo Club of Data Science at Georgia Tech. This project is not made by them and is not connected to them.

## Quick start

You need Node 24 (see [.node-version](.node-version)).

```bash
npm install
npm run dev
```

Open http://localhost:5200. The gallery is at `/`. Each explainer is at `/<id>/`, for example `/resnet/`.

| Command | What it does |
|---|---|
| `npm run dev` | Starts the site on port 5200 |
| `npm run build` | Checks the types and builds the site into `dist`, with one HTML file for each explainer |
| `npm run preview` | Shows the built site |
| `npm run typecheck` | Checks the types only |
| `npm run check` | Runs every maths check. It needs only Node |
| `npm run covers -- <address>` | Makes the gallery pictures again. It needs the site running and Chromium. Without an address it uses http://localhost:5200. Set `CHROMIUM` if the browser is not at `/usr/bin/chromium` |

## What you can do on a page

- **Click a part to zoom in.** The rest fades, and a card shows the real calculation with real numbers.
- **Take the tour.** It opens with the page and goes through the network step by step. You can close it and start it again.
- **Read the article below.** It says what the model is, what is real on the page, and where the data comes from.
- **Change the input.** Pick another photo, clip, sound or sentence. On some live pages you can type, draw, or add your own photo.
- **Use the keyboard.** Tab enters the network, the arrow keys move, Enter opens a part, Escape goes back.

There is a light and a dark theme. If your device asks for reduced motion, the pages keep still.

## Live, recorded, structure only

Every page carries one of three labels.

- **Live** (9 pages): the model runs in your browser. Most of these are small models trained for this project. SqueezeNet is the full torchvision model.
- **Recorded** (57 pages): the model ran once in Python, and the values were saved. You explore those values. A new input is not possible, and only a chosen part of the channels is saved and drawn.
- **Structure only** (1 page, Stable Diffusion): the model was never run here. You see its real layers and sizes, but no values.

"Recorded" does not always mean a downloaded model. Wav2Letter, DeepSpeech, Conformer, Mixture of experts and DLRM were trained here, on small data sets, and then recorded. Their pages say so.

## The 67 explainers

### Naming what is in a picture

Source: torchvision

| Model | Id | Kind | In one line |
|---|---|---|---|
| AlexNet | `alexnet` | Recorded | The network that started the deep learning boom |
| ConvNeXt | `convnext` | Recorded | A convolution network rebuilt with Transformer ideas |
| DenseNet | `densenet` | Recorded | Every layer sees the output of all layers before it |
| EfficientNet | `efficientnet` | Recorded | Grows depth, width and picture size together |
| EfficientNetV2 | `efficientnetv2` | Recorded | EfficientNet made faster to train |
| GoogLeNet | `googlenet` | Recorded | Looks at several scales side by side |
| Inception V3 | `inception-v3` | Recorded | Splits big filters into cheaper small ones |
| MaxViT | `maxvit` | Recorded | Attention in local blocks, then across a wide grid |
| MNASNet | `mnasnet` | Recorded | A phone-sized design found by automatic search |
| MobileNet V2 | `mobilenet-v2` | Recorded | Thin layers with wide, cheap middles |
| MobileNet V3 | `mobilenet-v3` | Recorded | MobileNet tuned by search, with channel attention |
| RegNet | `regnet` | Recorded | A whole family drawn from one simple rule |
| ResNet | `resnet` | Recorded | Shortcuts that let very deep networks work |
| ResNeXt | `resnext` | Recorded | ResNet blocks split into parallel groups |
| ShuffleNet V2 | `shufflenet-v2` | Recorded | Shuffles channels so cheap groups can share |
| SqueezeNet | `squeezenet` | Live | AlexNet accuracy with 50 times fewer weights |
| Swin Transformer | `swin` | Recorded | Attention inside windows that shift |
| VGG | `vgg` | Recorded | Only small filters, stacked deep |
| Vision Transformer | `vit` | Live | Cuts a picture into patches and lets them talk |
| Wide ResNet | `wide-resnet` | Recorded | Fewer layers, more channels |

### Finding and outlining things

Source: torchvision

| Model | Id | Kind | In one line |
|---|---|---|---|
| Faster R-CNN | `faster-rcnn` | Recorded | Proposes regions, then names each one |
| FCOS | `fcos` | Recorded | Boxes from every point, with no preset shapes |
| RetinaNet | `retinanet` | Recorded | Learns more from the hard examples |
| SSD | `ssd` | Recorded | Finds objects at many sizes in one pass |
| SSDlite | `ssdlite` | Recorded | SSD made small enough for a phone |
| Mask R-CNN | `mask-rcnn` | Recorded | Boxes, plus the exact shape of each object |
| Keypoint R-CNN | `keypoint-rcnn` | Recorded | Finds the joints of each person |
| FCN | `fcn` | Recorded | Labels every pixel using only convolutions |
| DeepLabV3 | `deeplabv3` | Recorded | Filters with gaps, to see wider |
| LRASPP | `lraspp` | Recorded | Fast pixel labels for phones |

### Video and motion

Source: torchvision

| Model | Id | Kind | In one line |
|---|---|---|---|
| Video ResNet | `video-resnet` | Recorded | Filters that also move through time |
| S3D | `s3d` | Recorded | Handles space and time in separate steps |
| MViT | `mvit` | Recorded | A Transformer that shrinks space as it deepens |
| Video Swin Transformer | `swin3d` | Recorded | Shifting windows across frames |
| RAFT | `raft` | Recorded | Refines the motion of every pixel again and again |

### Speech and sound

Source: torchaudio

| Model | Id | Kind | In one line |
|---|---|---|---|
| Wav2Letter | `wav2letter` | Recorded | Speech to letters with convolutions only |
| DeepSpeech | `deepspeech` | Recorded | An early end-to-end speech reader |
| Wav2Vec2 | `wav2vec2` | Recorded | Learns speech by filling in hidden parts |
| HuBERT | `hubert` | Recorded | Learns by guessing its own sound groups |
| Conformer | `conformer` | Recorded | Convolution and attention in one block |
| Emformer | `emformer` | Recorded | Attention for speech as it streams in |
| RNN-T | `rnnt` | Recorded | Writes words while you are still talking |
| Tacotron2 | `tacotron2` | Recorded | Turns text into a picture of sound |
| WaveRNN | `wavernn` | Recorded | Builds a sound wave one sample at a time |
| Conv-TasNet | `conv-tasnet` | Recorded | Pulls mixed voices apart |
| Hybrid Demucs | `hdemucs` | Recorded | Splits a song into its instruments |
| SQUIM Objective | `squim-objective` | Recorded | Scores sound quality without the original |
| SQUIM Subjective | `squim-subjective` | Recorded | Guesses how a listener would rate a sound |

### Text and sequences

Source: torch.nn

| Model | Id | Kind | In one line |
|---|---|---|---|
| RNN | `rnn` | Live | The simplest network with a memory |
| LSTM | `lstm` | Live | Gates decide what to forget, store and show |
| GRU | `gru` | Live | LSTM with fewer gates |
| Transformer | `transformer` | Live | Encoder and decoder joined by attention |

### Making models smaller

Source: torchvision

| Model | Id | Kind | In one line |
|---|---|---|---|
| Quantized models | `quantization` | Recorded | The same networks with 8-bit numbers |

### Famous models

Source: not part of PyTorch

| Model | Id | Kind | In one line |
|---|---|---|---|
| GPT-2 | `gpt2` | Recorded | Writes text one piece at a time |
| BERT | `bert` | Recorded | Reads a sentence in both directions |
| T5 | `t5` | Recorded | Treats every task as text in, text out |
| Llama | `llama` | Recorded | What changed since GPT-2, shown on a small open model |
| Mixture of experts | `moe` | Recorded | Sends each letter to a few specialists |
| U-Net | `unet` | Live | Squeezes a picture down, then rebuilds it |
| Stable Diffusion | `stable-diffusion` | Structure only | Turns noise into a picture from words |
| GAN | `gan` | Live | A forger and a detective train each other |
| VAE | `vae` | Live | Squeezes data into a smooth map you can walk |
| YOLO | `yolo` | Recorded | Finds objects in one fast look |
| CLIP | `clip` | Recorded | Puts pictures and words on the same map |
| Whisper | `whisper` | Recorded | Speech to text in many languages |
| SAM | `sam` | Recorded | Cuts out whatever you point at |
| DLRM | `dlrm` | Recorded | Recommends what you might click next |

## How the numbers are made and checked

Python scripts in [tools/explainers](tools/explainers) run each model with PyTorch and save the values the page needs. The page then does its own sums in the browser. The check scripts do the same sums in Node and compare the results with values saved from PyTorch.

The Python scripts do **not** run out of the box. They read weights, sounds and clips from folders on the computer where they were made. You do not need them for the site or for the checks: all saved values are in this repository.

More: [docs/numbers-and-checks.md](docs/numbers-and-checks.md).

## Project structure

```text
index.html                    the frame of every page, with the theme script
src/explainers/
  catalog.ts                  the list of all explainers
  App.tsx, Gallery.tsx        routing and the start page
  seo.ts, prerender.tsx       titles, descriptions and the HTML that search engines read
  engine/                     reading the data, and shared maths
  net/                        the full-screen network view, cards and tour
  ui/                         colours, theme and small parts
  models/<id>/                one folder for each explainer
public/explainers-data/<id>/  saved values, photos and sounds
public/explainers-data/covers the gallery pictures
tools/explainers/             the Python scripts and the cover script
tools/check-all.mjs           runs every check
tools/prerender.mjs           the last step of the build: writes the HTML pages
docs/                         how it all works
```

- [docs/architecture.md](docs/architecture.md): how the site is built
- [docs/numbers-and-checks.md](docs/numbers-and-checks.md): where the numbers come from
- [docs/build-rules.md](docs/build-rules.md): the rules every page follows
- [CONTRIBUTING.md](CONTRIBUTING.md): how to add an explainer

## Put it online

The build is a folder of plain files. There is no server part.

On Cloudflare Pages, connect the repository and use these settings:

| Setting | Value |
|---|---|
| Root directory | leave empty |
| Build command | `npm run build` |
| Build output directory | `dist` |

Any other static host works too, as long as the site sits at the root of a domain. The pages load their data from `/explainers-data/`, so a subfolder such as `example.com/explainers/` does not work without changes. [public/_headers](public/_headers) sets security headers on Cloudflare Pages. Other hosts may ignore that file.

Before you put it online, read [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Some data may not be used for commercial purposes.

## Limits

- The pages are for looking and trying. Nothing you do is saved, except the theme.
- The repository is large: the data takes about 250 MB. One page loads only its own files.
- Recorded pages show fixed examples and a chosen part of the channels, not the whole model.
- Stable Diffusion was not run at all.
- The checks compare sums. They do not test how a page looks, and they do not run PyTorch again.
- The sound pages and small phone screens were tested less than the rest. On a phone the network scrolls sideways.

## Credits

Inspired by CNN Explainer and Transformer Explainer from the Polo Club of Data Science at Georgia Tech. This project is not made by them and is not connected to them. Their work: [CNN Explainer](https://poloclub.github.io/cnn-explainer/) and [Transformer Explainer](https://poloclub.github.io/transformer-explainer/).

This project is also not connected to, or endorsed by, PyTorch or its owners. PyTorch is a trademark of its owner.

The models, photos, sounds and clips come from many people. They are all named in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Licence

The code is MIT. Data, sounds, clips, photos and values taken from models keep their own licences: see THIRD_PARTY_LICENSES.md.

- [LICENSE](LICENSE)
- [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
