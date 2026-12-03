# Working in this repo

DATA 255 Group 1: Scott Nelson, Surya Reddy, Tim Wada, Prakhar Kumar Singh, Yash Shevkar.

The project description and results are in [`README.md`](README.md). Every run is recorded in [`docs/RESULTS.md`](docs/RESULTS.md).

## Layout

- `README.md` — start here
- `docs/` — results, training recipe, Colab guide
- `notebooks/` — data walk-through, figures, and the runs behind the results
- `scripts/get_data.sh` — download the zip and check md5
- `src/sw/` — dataset, metric, models, training harness
- `tests/` — `pytest -q`

## Rules

- Never commit data, zips, tiffs, or checkpoints. The loader reads `SW_ROOT`.
- One branch per piece of work. Small pull requests. One teammate reviews.
- Use the official split only. No pretrained weights.
- Attention stays from scratch (`nn.Linear` and softmax). Do not drop in `nn.MultiheadAttention` or a library ViT block.
