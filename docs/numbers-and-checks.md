# Where the numbers come from, and how they are checked

There are two steps. Python runs a model with PyTorch and saves values. Then the page calculates in the browser with those values, and a check in Node compares the page's results with PyTorch's.

**You need only Node for the site and for the checks.** All saved values are in this repository.

## The Python scripts do not run out of the box

The scripts in [tools/explainers](../tools/explainers) are here so that you can read exactly how each number was made. They expect files on the computer: weights, sounds, clips and data sets. These files are not in this repository, and most scripts stop when one is missing. A few use torchvision's own loader, which downloads missing weights.

### Packages

The saved values were made with Python 3.12, torch 2.15.0, torchvision 0.29.2 and torchaudio 2.11.1.

- For all: `torch`, `numpy`
- For the picture and video models: `torchvision`, `Pillow`, `scikit-image` and `scikit-learn` (they bring the photos), `opencv-python` for the clips
- For the sound models: `torchaudio`, `scipy`
- For GPT-2, BERT, T5, SmolLM2, Whisper, CLIP, SAM and Stable Diffusion: `transformers`, `tokenizers`, `safetensors`, `diffusers`

Some training scripts, such as `moe.py`, need a graphics card with CUDA.

### Folders

All are in `~/.cache/` in your home folder:

| Folder | What it holds |
|---|---|
| `torch/hub/checkpoints/` | weights from torchvision, and some from torchaudio (Wav2Vec2, HuBERT, Tacotron2, WaveRNN) |
| `torch/hub/torchaudio/` | the other torchaudio weights (Conv-TasNet, Hybrid Demucs, Emformer RNN-T, SQUIM) and the word pieces of RNN-T |
| `explainer-models/gpt2`, `bert`, `t5`, `llama`, `whisper`, `clip`, `sam` | weights, settings and tokenizer files from Hugging Face |
| `explainer-models/stable-diffusion` | the config and tokenizer files only |
| `explainer-models/yolox_tiny.pth` | the weights of YOLOX-Tiny |
| `explainer-models/data/` | `ml-latest-small.zip`, `shakespeare.txt` and the folder `fashion-mnist` |
| `explainer-models/moe/` | written by `moe.py` when it trains |
| `explainer-sounds/` | `bully/song.wav`, `digits.zip`, `speech-voices.wav`, `speech-librispeech.wav` |
| `explainer-clips/ready/` | `horse-1.mp4`, `horse-2.mp4`, `surfing.mp4` |
| `explainer-digits/` | written by `wav2letter.py`, `deepspeech.py` and `conformer.py` when they train |

Where these files come from and their licences: [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md).

Some comments in the scripts name two Python environments, `aiml` and `explainer-venv`. They are the author's own. Any environment with the packages above does the same job.

### Running one

```bash
python tools/explainers/resnet.py
```

The three spoken digit models have a training step first:

```bash
python tools/explainers/wav2letter.py train
python tools/explainers/wav2letter.py
```

A script writes over the files in `public/explainers-data/<id>/`. Run the checks afterwards.

[queue.sh](../tools/explainers/queue.sh) helps when memory is short. It runs a command when one of two places is free, so at most two heavy commands run at once: `bash tools/explainers/queue.sh <command>`. It needs Linux with `flock`.

## The pack files

[common.py](../tools/explainers/common.py) has two helpers:

- `write_pack(folder, name, arrays, meta)` writes `<name>.bin` and `<name>.json`
- `quantize(array)` stores values in 8 or 16 bits with their lowest and highest value

The format is described in [architecture.md](architecture.md#the-data).

8 bits are enough for a picture. Where the page shows a sum that must add up, 16 bits or 32-bit decimals are used. This still leaves small differences, so each check allows a small gap.

Names that start with `ref.` are values from PyTorch for comparing. Packs with "check" in their name are only for the checks. The page does not load them.

## The checks

```bash
npm run check
```

This runs all 68 check files. On our computer it takes less than a minute. To run one: `node src/explainers/models/bert/check.mjs`

What they compare depends on the kind of page:

| Kind | What the check does |
|---|---|
| Live models | Runs the whole model with the browser's code in Node and compares the results with PyTorch's |
| Recorded models | Does the sums that the page shows, from the saved parts, and compares them with the results PyTorch saved. For example: input times weights plus the rest gives the saved value, or a block plus its shortcut gives the saved output |
| Experiments | Checks saved answers, such as the best answer after a part was switched off |
| Structure only (Stable Diffusion) | Checks that the numbers of weights follow from the shapes. There are no values to compare |
| Rules | RegNet's page draws networks from a rule. The check compares the page's rule with torchvision's for many random settings |

[engine.check.mjs](../src/explainers/engine/engine.check.mjs) covers the shared maths, and also ResNet, which has no check file of its own.

## What the checks do not show

- They do not run PyTorch. They compare with values that the Python scripts saved earlier.
- For recorded models they cover the saved channels and places, not the whole network.
- They do not show that a model is good, only that the page calculates as PyTorch does.
- They do not test how a page looks. That was done by hand with screenshots.
