# Balfolk dance classifier

Feed a (part of a) music track in, get back which balfolk dance it is. Data is a
large subset of [balfolk-db.eu](https://balfolk-db.eu).

**Approach:** transfer learning — a pretrained audio backbone gives robust
embeddings and we train a small classifier head on top. Tracks are chopped into
overlapping ~20s clips; clip predictions are averaged per track. Because balfolk
dances are defined mostly by **meter + tempo**, a rich librosa rhythm block is
concatenated onto the deep embedding — and **time-stretch augmentation is avoided**,
since it would destroy the tempo signal that *is* the label.

Two backbones are cached and selectable (`--backbone panns|mert|both`):
- **MERT-v1-95M** (music-pretrained, 768-d) — the primary; beats PANNs on the
  confusable dances (Wals, Mazurka).
- **PANNs CNN14** (AudioSet, 2048-d) — the original baseline, still available.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # installs torch/torchaudio from PyPI
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

A GPU is strongly recommended for the backbone embeddings but not required; CPU
works, just slowly. If `cuda.is_available()` is `False` on a machine with a GPU,
install a torch build matching your CUDA version — e.g. newer NVIDIA cards
(Blackwell / sm_120, such as the RTX 50-series) need the CUDA 12.8 wheels:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

## Data

Labels live in each file's **genre tag**. Scan an audio tree into an index:

```bash
python src/data.py --scan /path/to/audio [more-sources...] --out data/tracks.csv
```

Single-dance tracks go to `tracks.csv`; medleys/suites (multi-dance tags) go to
`combos.csv`. Untagged files are skipped. `src/merge_source.py` folds a new source
into the existing index, deduping by title+dance.

`--index` also accepts a CSV/JSON with a path-ish column (`path`/`file`/…) and a
label-ish column (`dance`/`label`/`tag`/…), or a directory laid out
`<root>/<dance>/*.mp3` (subfolder = label). See `data.load_index`.

Domain label logic lives in `src/dances.py` (aliases, musically-equivalent
groups, and specific→general subsumption) — edit it as you learn the repertoire.

Put audio and the index under `data/` (gitignored).

## Train

```bash
# Stage 0 — LogisticRegression head (fast baseline)
python src/train.py --index data/tracks.csv --cache-dir data/cache --out data/model.joblib

# Stage 1 — MLP head, class-weighted; same split + track-level eval, directly comparable
python src/train_mlp.py --index data/tracks.csv --backbone mert --out data/model_mlp.joblib

# Fine-tune the backbone end-to-end (reads raw audio, pause/resume via --max-minutes/--resume)
python src/finetune.py --index data/tracks.csv --out data/ft --max-minutes 60
```

Features are cached per track in `--cache-dir` (embedding and rhythm blocks
cached separately), so re-runs and later experiments skip recomputation. All
training uses a leakage-safe track-level split; grouped-by-artist variants exist
for honest eval (see Diagnostics).

## Predict

```bash
# one file -> JSON       (abstains as "unknown" below --tau, i.e. likely non-dance/listening)
python src/predict.py --model data/model_mlp.joblib some_track.mp3

# a directory -> CSV     (path, predicted, confidence, top3, existing genre tag, agrees)
python src/predict.py --model data/model_mlp.joblib /path/to/audio --out data/predictions.csv

# write predictions back into files' genre tags (dry-run by default; --apply to write)
python src/write_tags.py --predictions data/predictions.csv [--apply]
```

## Verify / clean labels

The training data is noisy (mislabels, listening-only tracks, medleys). The
listen-and-relabel loop turns the model's own disagreements into a review queue:

```bash
# build a queue from a predictions CSV — e.g. tracks the model confidently disagrees with
python src/build_queue.py --disagree --predictions data/predictions.csv --out data/queue.csv

# review it: mpv playback + keys to confirm / relabel / skip
python src/verify.py data/queue.csv
```

Confirmed decisions upsert into `data/verified.csv` and (unless `--no-tags`) into
the file's genre tag in place. Verified tracks are hidden from future queues.

## Diagnostics

| script | question it answers |
|--------|---------------------|
| `src/confmat.py`        | confusion matrix (CSV + HTML heatmap) on the held-out split |
| `src/leakage_check.py`  | does the score survive a group-by-artist split? (style leakage) |
| `src/backbone_honest.py`| which feature block generalizes to unseen artists? |
| `src/learning_curve.py` | data-limited vs intrinsically confusable classes |
| `src/artist_curve.py`   | how many distinct artists a dance needs before it plateaus |
| `src/scope_sweep.py`    | accuracy-vs-coverage frontier over the min-per-class threshold |

## Self-checks (no audio deps needed)

```bash
python src/audio.py    # clip chopping
python src/data.py     # metadata parsing + leakage-safe track split
```

## Layout

| file | role |
|------|------|
| `src/audio.py`      | load + chop tracks into overlapping clips |
| `src/data.py`       | genre-tag scan, tolerant index, leakage-safe track split |
| `src/dances.py`     | domain label config: aliases, equivalence, subsumption |
| `src/features.py`   | PANNs/MERT embedding + librosa rhythm block, disk-cached |
| `src/model.py`      | MLP classifier head (shared by train_mlp + predict) |
| `src/train.py`      | Stage 0: features → LogisticRegression, track-level eval |
| `src/train_mlp.py`  | Stage 1: MLP head, class-weighted |
| `src/finetune.py`   | end-to-end backbone fine-tune, pause/resume |
| `src/predict.py`    | inference on a file or directory, with abstain threshold |
| `src/build_queue.py`| build a verification queue from predictions |
| `src/verify.py`     | interactive listen/confirm/relabel; writes tags + ledger |
| `src/write_tags.py` | write predicted labels back into genre tags |
| `src/merge_source.py`| fold a new audio source into the index |


## TODO Find extra tracks for
- Rond de Barbâtre
- Carnaval de Lantz
- Sept Saut
- Drumul Dracului

Galop Nantais (Esquise)