# Does attention over spectral bands help?

**DATA 255, Group 1, San José State University.** Scott Nelson, Surya Reddy, Tim Wada, Prakhar Kumar Singh, Yash Shevkar.

We segment waste objects on a recycling line with the SpectralWaste hyperspectral dataset ([Casao et al., IROS 2024](https://arxiv.org/abs/2403.18033)): 224 bands from 900 to 1700 nm, six object classes plus background, and the official 514 / 167 / 171 split. The question is whether self-attention over groups of spectral bands, applied before attention over space, helps a small segmentation model trained from scratch.

We built three models to answer it:

- **Band-token transformer** (488,487 parameters). It splits the 224 bands into 14 groups of 16, embeds each group of each 8 × 8 tile as a token, attends across the 14 tokens of a tile, averages them, and then attends across the 1,024 tiles. Attention is written from `nn.Linear` and softmax in `src/sw/attention.py`. No pretrained weights.
- **Band-collapsed control** (491,191 parameters). It mixes all bands with a 1 × 1 convolution first and has no spectral attention. It is matched to the band-token model in parameter count, head, position code, data and recipe.
- **CNN control** (571,879 parameters). `MiniNetSeg`, a small MiniNet-style convolutional encoder-decoder. It is not the published MiniNet-v2.

## Result

Validation split, full resolution, 60 epochs, one seed per run. Values are fractions of foreground mean IoU over the six object classes.

| Model | Parameters | Best epoch | Mean of last 10 epochs | Filament |
|---|---|---|---|---|
| Band-token | 488,487 | 0.321 | 0.299 | 0.000 |
| Band-collapsed control | 491,191 | 0.332 | 0.320 | 0.000 |
| Band-token + head skip | 492,599 | 0.328 | 0.307 | 0.000 |
| Control + head skip | 495,303 | 0.343 | 0.303 | 0.000 |
| CNN control (learning rate 1e-3) | 571,879 | 0.463 | 0.408 | 0.212 |

The band-token model scored below its control in three of four readings, by one to two points. With one seed we cannot separate that from noise, so we read it as no measured gain from spectral attention at this size and schedule.

The CNN control scored higher, but it is not a matched comparison: it trained at learning rate 1e-3 against 3e-4 for the transformers, has 15 to 17 percent more parameters, and its last ten epochs range from 0.270 to 0.463.

These numbers are not comparable to the published 52.8 (MiniNet-v2) and 54.3 (SegFormer-B0). Those come from 200 epochs with rotations, and the released code scores the test split. We did not score the test split.

Every run is in [`docs/RESULTS.md`](docs/RESULTS.md) with its caveats and, where one was kept, its notebook or log.

## Run it

Python 3.11 or later.

```bash
git clone https://github.com/scottn66/255-final-project.git
cd 255-final-project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q
```

The tests use synthetic cubes and need no data. To train, download the dataset (about 24 GB unpacked) and point `SW_ROOT` at it:

```bash
bash scripts/get_data.sh
export SW_ROOT="$PWD/data/spectralwaste_segmentation"
PYTHONPATH=src python -m sw.train --smoke
```

The full-resolution runs in the table were launched from `notebooks/09_fullres_fused_vs_control.ipynb` and `notebooks/10_fullres_head_skip.ipynb` on Colab. Setup, the exact commands and resume are in [`docs/COLAB.md`](docs/COLAB.md).

## Repo map

- `src/sw/` — dataset loader, foreground mIoU, from-scratch attention, band tokenizer, transformer, CNN control, training harness, skip probe
- `tests/` — `pytest -q`
- `notebooks/` — data walk-through (01, 02), model figures (05), training gates (06, 07), the three-model screen (08), the full-resolution runs (09, 10), and Yash's two Colab screening notebooks
- [`docs/RESULTS.md`](docs/RESULTS.md) — every run and its caveats
- [`docs/RECIPE.md`](docs/RECIPE.md) — the training recipe and the sources behind it
- [`docs/COLAB.md`](docs/COLAB.md) — how to run on Colab
- [`docs/INPUT-BLIND.md`](docs/INPUT-BLIND.md) — why the first transformer runs predicted background only, and the fix
- `docs/logs/` — run logs that are not stored in a notebook

## Data notes

- Masks are named `<stem>.png` next to `<stem>.tiff`. Pair cubes and masks by sorted stem.
- Classes, from `meta.json`: 0 background, 1 film, 2 basket, 3 cardboard, 4 video_tape, 5 filament, 6 bag.
- Cubes are uint16, band-first `(224, 256, 256)`. The loader scales them to float32 in [0, 1].
- Class weights use the hyperspectral training pixel counts, not the RGB-label counts in `meta.json`.
- The dataset is CC BY 4.0, from [Zenodo record 10880544](https://zenodo.org/records/10880544). It is not in this repository.

## Contributions

- **Scott Nelson** — data loader and metric, attention module, training harness and its checks, CNN control, spatial attention blocks and segmentation head, input standardization, band-collapsed control, head skip and its probe, the full-resolution experiments, and merging the team's pull requests.
- **Tim Wada** — first version of the band tokenizer and its test, the spectral attention block and spectral pooling.
- **Yash Shevkar** — half-resolution transformer screening runs, the warmup and gradient-clipping test with a second seed, and the run logs for those rows.
- **Surya Reddy** — the problem and dataset part of the presentation.
- **Prakhar Kumar Singh** — the part of the presentation comparing our design with the published models.

Much of the code, tests and documentation was drafted with AI coding assistants (Cursor and Claude Code) under the team's direction, then reviewed, tested and run by the team. The commit history marks those commits.
