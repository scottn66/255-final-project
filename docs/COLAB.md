# Training on Colab

The unpacked SpectralWaste set is about 24 GB, and each epoch reads every cube from disk. Keep the cubes on the Colab local disk (`/content`). Google Drive is a poor place for those reads. Drive is the right place for checkpoints: a Colab GPU session can die, and the local disk dies with it.

## Setup

1. Runtime → Change runtime type → GPU.
2. Mount Drive for the run directory only:

```python
from google.colab import drive
drive.mount("/content/drive")
```

3. Clone, install, and download onto local disk. Colab already has a current torch; do not pin an older one.

```bash
git clone https://github.com/scottn66/255-final-project.git
cd 255-final-project
pip install -q -r requirements.txt
bash scripts/get_data.sh /content/data
export SW_ROOT=/content/data/spectralwaste_segmentation
```

`SW_ROOT` is the folder that contains `hyper/` and `labels_hyper_lt/`. If the set is already unpacked somewhere else, copy that folder to `/content`. Do not train against a Drive path.

## Recommended run

`--num-workers 2` overlaps the tiff reads with the GPU step. Checkpoints and the metrics log go to Drive.

```bash
PYTHONPATH=src python -m sw.train --epochs 30 --batch-size 4 --num-workers 2 --device cuda --patience 8 --out-dir /content/drive/MyDrive/sw_runs/cnn
```

That command is full resolution (256). A faster first score keeps every other pixel, so 256 becomes 128:

```bash
PYTHONPATH=src python -m sw.train --epochs 30 --batch-size 4 --num-workers 2 --device cuda --patience 8 --downsample 2 --out-dir /content/drive/MyDrive/sw_runs/cnn_ds2
```

The learning rate follows cosine annealing over `--epochs`. `--no-cosine` keeps it constant. `--amp` turns on mixed precision (`torch.autocast` and `GradScaler`) on CUDA only.

## Optimiser recipe

Three flags, all off by default, so a command without them trains exactly as before:

- `--warmup-steps W` (default 0): linear warmup. Optimizer step k, counted from 1 over the whole run, uses the scheduled rate times `min(1, k / W)`. W is in optimizer steps, not epochs: at batch 4 an epoch of the full training split is 129 steps. With cosine on, the two multiply: cosine sets the rate once per epoch, warmup scales it per step. The step count is in `last.pt`, so a resumed run continues the ramp.
- `--clip-grad-norm C` (default: no clipping): `torch.nn.utils.clip_grad_norm_` on all model parameters before each optimizer step (after `scaler.unscale_` under `--amp`). Each `metrics.jsonl` row then has `grad_norm_max`, the largest norm of that epoch before clipping.
- `--cosine-floor F` (default 0): with cosine on, the rate anneals from `--lr` down to `--lr` times F, not to 0. It bounds the cosine schedule, not the warmup ramp. With `--no-cosine` it is ignored and a line says so.

Measured on Nov 18 on the four overfit cubes of Gate 2 (Apple MPS, the Gate 2 flags, 800 epochs of one step, seeds 0, 1, 2), without the flags and with `--clip-grad-norm 1.0 --warmup-steps 20`. A wiring check on four training images, not a result.

| seed | first epoch with all four large classes above 0.9: no flags / recipe | largest one-epoch loss increase: no flags / recipe |
| --- | --- | --- |
| 0 | 337 / 382 | +6.64 at epoch 762 (0.52 to 7.16) / +0.14 at epoch 160 |
| 1 | 447 / 378 | +0.37 at epoch 115 / +0.18 at epoch 119 |
| 2 | 433 / 442 | +0.24 at epoch 155 / +0.46 at epoch 137 |

- Without the flags, seed 0 fell apart at epoch 760 (loss 0.07 to 7.16 in three epochs) and had not recovered by epoch 800 (training FG mIoU 0.04). Continuing that same run from its epoch-755 checkpoint with `--clip-grad-norm 1.0` gave no spike (loss at most 0.076 through epoch 800); continuing it without the flag gave the same collapse again.
- The recipe did not make the fit faster or slower in any one direction: later for seeds 0 and 2, earlier for seed 1. All six runs pass Gate 2 within 600 epochs.
- Clipping does not remove the loss jumps of 0.1 to 0.5 in epochs 100 to 200, while the model leaves the all-background stage. After the first passing epoch, no recipe run rose by more than 0.04 in one epoch.

A run that `sw.gates` started without these flags resumes as before. Adding one to a run already started is a different run: `sw.gates` refuses it, so use a new folder.

## Transformer: first runs, in order

`notebooks/06_transformer_gates.ipynb` runs everything in this section in order with Runtime → Run all: setup, data, smoke, memory, overfit, and the half-resolution screening runs. It stops at the first failed gate.

If the transformer stays background-only on more than a handful of cubes, see [`docs/INPUT-BLIND.md`](INPUT-BLIND.md) and `notebooks/07_input_blind_ab.ipynb`: per-band `--standardize` from the training split only, `--lr 3e-4`, and optionally `--pe-init-std 0.02`.

Run all asks once for the Drive sign-in. Keep its monitor cell running: an idle notebook can be recycled. After a disconnect, Run all again:
- Gates 1 and 2 are skipped once `gates.json` on Drive records them for the commit.
- Screening runs resume from `last.pt`.

The steps below are the same gates by hand.

Train in full precision first (no `--amp`).

1. Smoke. It must print `BandTransformer parameters: 488,487 (0.488M)`.

```bash
PYTHONPATH=src python -m sw.train --model transformer --smoke --device cuda --out-dir /content/sw_smoke
```

2. Memory and time at full resolution, batch 8, in a notebook cell so the peak is readable. Run it from the repo folder with `SW_ROOT` set in the notebook's environment. If it runs out of memory, try batch 4.

```python
import os, sys, json, torch
os.chdir("/content/255-final-project"); sys.path.insert(0, "src")
os.environ["SW_ROOT"] = "/content/data/spectralwaste_segmentation"
from sw.train import main
torch.cuda.reset_peak_memory_stats()
main(["--model", "transformer", "--device", "cuda", "--batch-size", "8", "--epochs", "1",
      "--max-train-steps", "25", "--max-train-images", "200", "--max-val-images", "8",
      "--out-dir", "/content/sw_memcheck"])
print("peak allocated", torch.cuda.max_memory_allocated() / 2**30, "GiB;",
      "peak reserved", torch.cuda.max_memory_reserved() / 2**30, "GiB")
row = json.loads(open("/content/sw_memcheck/metrics.jsonl").read().splitlines()[-1])
print("seconds per step (upper bound)", row["train_seconds"] / 25)
```

`train_seconds` includes the data loader's start-up and the first batches' reads, so with few steps it overstates the per-step time; 25 steps keeps that small. A full epoch at batch 8 is 65 steps (514 training images) plus validation. "Reserved" is what the allocator holds and is closer to what `nvidia-smi` shows; the CUDA context adds a few hundred MB on top.

3. Overfit four training cubes: no augmentation, a constant learning rate, half resolution, one optimizer step per epoch. No 30-epoch run before this passes.

   The four cubes are `sw.gates.OVERFIT_STEMS`; together they hold all six object classes. Link them into a small `SW_ROOT` first. `--max-train-images 4` alone takes the first four training images, which hold only background, film and bag, so basket and cardboard could not be judged.

```python
import sys; sys.path.insert(0, "src")
from sw import gates
gates.build_subset_root("/content/data/spectralwaste_segmentation", "/content/sw_overfit_root")
```

```bash
PYTHONPATH=src python -m sw.train --model transformer --data-root /content/sw_overfit_root --downsample 2 \
  --no-aug --no-cosine --max-train-images 4 --max-val-images 4 --batch-size 4 --epochs 600 --num-workers 0 \
  --device cuda --out-dir /content/sw_gates/tf_overfit
```

   Judge it with `gates.judge_overfit(gates.read_metrics("/content/sw_gates/tf_overfit/metrics.jsonl"), pixels=gates.class_pixels("/content/sw_overfit_root"))`:

   - **Pass (without `--head-skip`, the default):** within 600 epochs, at least one epoch has film, basket, cardboard and bag *all* above 0.9 training IoU. The first such epoch counts, so a later loss spike does not hide a pass. Filament and video tape are reported but not judged: they are 1 to 2 pixels wide and the head blurs boundaries by about a pixel, so they can stay low without anything being wrong.
   - **Pass (with `--head-skip`; no run of this rule is recorded in the repo):** `train_fg_miou` above 0.95, all six object classes included.
   - **Still rising at epoch 600:** resume to 900 (`--resume /content/sw_gates/tf_overfit/last.pt --epochs 900`) before calling it a failure.
   - **Fail:** the loss is flat, or no epoch has all four large classes above 0.9. Run the CNN (`--model cnn`) on the same cubes and flags. If the CNN fits, look at the transformer (token order, tokenizer input scale, the head). If it does not fit either, look at the labels, the class weights and the loss.

   Why 600 epochs: measured on real cubes on Nov 16, on Apple MPS (so not a Colab number). The transformer first passed at epochs 337, 447 and 433 (seeds 0, 1, 2); MiniNetSeg (one seed) passed at epoch 43. Training FG mIoU stayed under 0.1 for the first 94 to 131 epochs, while the model predicted almost only background; that is expected. Learning rates 3e-4 and 3e-3 were both slower than 1e-3. One seed's loss spiked around epoch 550 (0.10 to 1.13) at the constant learning rate, then recovered. That spike is the reason for the `--clip-grad-norm` and `--warmup-steps` flags above. The earlier rule (above 0.9 at 200 or 400 epochs on the first four images) came from synthetic data. On the real images it could judge only two classes, and whether it passed depended on the seed.

Each `metrics.jsonl` row has `train_fg_miou` and `train_per_class_iou` (from the predictions the training steps already make: train mode, before each step's update, so they lag a little), `train_seconds` (the training pass) and `epoch_seconds` (training plus validation). `metrics.csv` keeps its original columns. The transformer may use `--batch-size 1`; the CNN needs 2 or more (BatchNorm). A transformer `--crop-size` must be a multiple of the patch (8).

## Head skip

`--head-skip` (transformer only, off by default) adds the head's spectral skip from `docs/RECIPE.md`: a 1x1 conv from the 224 bands of the model's input to 16 channels, at the input's own size (full resolution unless `--downsample` is set), joined to the decoder map before the head's last two convs. It adds 4,112 parameters: 492,599 for the fused model and 495,303 for the control. The log prints a `head skip  on ...` line when it is on, and nothing new when it is off. A checkpoint resumes only with the setting it was trained with, so give a head-skip run its own `--out-dir`. `notebooks/10_fullres_head_skip.ipynb` trains both models with it at full resolution and reads notebook 09's two runs as the no-skip reference.

The full-resolution rows in `docs/RESULTS.md` were launched by notebooks 09 and 10 with the commands below, one `--out-dir` per run. There is no `--downsample`, so training is at 256×256. The seed is the default (0), and each run computes its own band statistics in its folder. The learning rate is constant, so a finished run can be resumed to more epochs.

```bash
# tf_fused_full
PYTHONPATH=src python -m sw.train --model transformer --lr 3e-4 --batch-size 8 --no-cosine --standardize --epochs 60 --num-workers 2 --device cuda --out-dir /content/drive/MyDrive/sw_runs/fullres/tf_fused_full
# tf_collapsed_full, the control
PYTHONPATH=src python -m sw.train --model transformer --tokenizer collapsed --depth-spectral 0 --depth-spatial 8 --lr 3e-4 --batch-size 8 --no-cosine --standardize --epochs 60 --num-workers 2 --device cuda --out-dir /content/drive/MyDrive/sw_runs/fullres/tf_collapsed_full
# cnn_full
PYTHONPATH=src python -m sw.train --model cnn --lr 1e-3 --batch-size 8 --no-cosine --standardize --epochs 60 --num-workers 2 --device cuda --out-dir /content/drive/MyDrive/sw_runs/fullres/cnn_full
```

`tf_fused_full_skip` and `tf_collapsed_full_skip` are the first two commands with `--head-skip` added and their own `--out-dir`.

The skip is a path from a pixel's spectrum to its logits that does not pass through the transformer, so a gain could come from the skip alone. To measure that on a finished run:

```bash
PYTHONPATH=src python -m sw.skip_probe --checkpoint /content/drive/MyDrive/sw_runs/fullres/tf_fused_full_skip/best.pt --device cuda
```

It scores the validation split three ways: as trained, with the skip zeroed (transformer path only), and with the token path zeroed (skip path only). It uses the run's own settings and its `band_stats.pt`, and stops if that file is missing or if the first row does not reproduce the logged score. Zeroing a path of a jointly trained model is an ablation at test time, not a retrained model. A row with one path off can read lower or higher than the first row. A high skip-only row for a class means the skip alone carries it; a low one does not show that the transformer is needed. Do not compare the skip-zeroed row with a run trained without the skip.

Two things to keep in mind when reading a run with the skip:

- Skip against no skip compares two separate runs. With the skip, the head's last two layers (`fuse` and the classifier) start from different random weights, because `fuse` changes shape; everything before them starts the same at the same seed. With one seed there is no measure of run-to-run spread, so a difference of a few points in FG mIoU is not evidence of an effect.
- The skip is the same on the fused model and the control, so fused minus control still compares the two encoders. But with the skip both heads read each pixel's 224 bands directly through a 1x1 conv, which is what the control's tokenizer does. On a class where the skip-only row is high, fused minus control says little about band tokens.

The head in the code has dropout 0; `docs/RECIPE.md` lists 0.1.

## Resume

`last.pt` is written at the end of every epoch. It holds the model, the AdamW state, the scheduler, the finished epoch, and the best validation foreground mIoU. `best.pt` is the best weights only, so resume from `last.pt`.

`--epochs` is the total budget, not a count of extra epochs. `last.pt` records the last epoch that finished, and resume starts at the next one. A checkpoint whose epoch is 12, resumed with `--epochs 30`, runs epochs 13 through 30. The metrics files in `--out-dir` are appended.

```bash
PYTHONPATH=src python -m sw.train --resume /content/drive/MyDrive/sw_runs/cnn/last.pt --epochs 30 --batch-size 4 --num-workers 2 --device cuda --patience 8 --out-dir /content/drive/MyDrive/sw_runs/cnn
```
