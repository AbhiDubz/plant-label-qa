# plant-label-qa: CLAUDE.md

## What this project is

A portfolio project. It checks the quality of **few-shot crop/weed examples ("tags")** before a plant classifier runs on them.

Setting: an ag-robotics weeder uses a few-shot plant model. A farmer taps a few plants on a tablet and marks each one "crop" or "weed". The model then labels every other plant by comparing it with those examples in embedding space, with no retraining. If the tags are bad (too few, unrepresentative, or crop and weed tags that look alike), the machine kills crop or leaves weeds. This tool scores the tags **before** the machine runs and tells the farmer what to fix.

## Hard rules

1. **No invented numbers.** Every number in the README, figures, captions, commit messages or chat summaries must come from a real run of a script in this repo, and from an output file under `results/` that records the command, seed and config. If a number hasn't been produced yet, write `TBD`. Do not estimate it, and do not reuse numbers from papers or memory as if they were ours.
2. **No company names or logos** in code, README, figures, notebooks or commit messages. Describe the setting generically ("a few-shot plant model on a laser/robotic weeder").
3. **Laptop-only compute.** Everything must run on a laptop CPU or Apple MPS. No CUDA-only code, no training of the backbone.
4. **Report crop-kill and weed-miss separately.** Never report a single blended accuracy without the split. Crop-kill is the costly error.
5. **Uncertainty with every number.** Results come from many random trials. Report the mean with a 95% interval (bootstrap or percentile over trials) and the number of trials.
6. **No tuning on the evaluation set.** Thresholds (look-alike cut-off, readiness bands) are chosen on calibration trials or species that are separate from the trials we report on. Say which in the results.

## Stack

- Python 3.12, managed with `uv` (`pyproject.toml` + `uv.lock`)
- PyTorch with MPS when available (`torch.backends.mps.is_available()`), else CPU
- DINOv2 ViT-S/14 via Hugging Face `transformers` (`facebook/dinov2-small`, 384-d). We use this, not `torch.hub`, so that weights load from safetensors at a fixed revision and no remote code runs.
- NumPy, scikit-learn, Matplotlib, pandas (results tables), tqdm
- Streamlit for the demo (weekend 2)
- pytest for tests

## Dataset

Plant Seedlings Dataset, Aarhus University / University of Southern Denmark. Page: https://vision.eng.au.dk/plant-seedlings-dataset/
- License: CC BY-SA 4.0. Use requires citing Giselsson et al. 2017, "A Public Image Database for Benchmark of Plant Seedling Classification Algorithms", arXiv:1711.05458. The README must include this citation.
- We use **V2 nonsegmented single plants** (V1 had some multi-plant samples, which V2 removed). V1 is the Kaggle-competition version and is an acceptable fallback; record which version was used.
- 12 species. **Crops:** Maize, Common wheat, Sugar beet. **Weeds:** Black-grass, Charlock, Cleavers, Common Chickweed, Fat Hen, Loose Silky-bent, Scentless Mayweed, Shepherd's Purse, Small-flowered Cranesbill.
- Expected layout: `data/raw/plant-seedlings/<Species>/*.png`. Folder names vary by version, so `src/plant_label_qa/config.py` matches them after normalising (lowercase, letters only). Run `uv run python scripts/check_dataset.py` to validate.
- **Leakage caveat:** the dataset has about 960 unique plants imaged at several growth stages, so the same physical plant can appear in several images. We know of no plant-ID metadata. A tag and a query may therefore be the same plant, which would inflate accuracy. This must be stated as a limitation unless we find a way to group images by plant (check filenames/metadata in the archive first).
- `data/` is gitignored. Never commit images or embeddings.

## Pipeline (weekend 1)

1. **Embed once.** `scripts/embed_dataset.py`: run every image through DINOv2, L2-normalise and save to `data/embeddings/` (`.npz` with `emb` = L2-normalised CLS token, raw `cls` and `patch_mean`, `species`, `paths`, and run metadata; a `.json` sidecar repeats the metadata). The model revision is pinned in `embed.py`. Preprocessing resizes the whole image to 224×224 with no centre crop. Load with `plant_label_qa.embed.load_embeddings`. Everything downstream reads this file and never touches images.
2. **Few-shot baseline.** Pick one crop species and treat all 11 others as "weed" (the other two crops included). Tag k crop and k weed images at random and classify the rest by cosine similarity with two rules: `nearest` (1-NN to any tag) and `prototype` (nearest class mean). Sweep k (e.g. 1, 2, 3, 5, 10, 20).
3. **Evaluation.** Hundreds of seeded random trials per (crop, k, rule). Per trial:
   - crop-kill rate = true crop predicted weed / true crop
   - weed-miss rate = true weed predicted crop / true weed
   Tagged images are excluded from scoring.
4. **Checks**
   - **a. Look-alike warning:** flag crop/weed tag pairs whose cosine similarity is too high. Show that flagged tag sets have higher crop-kill than unflagged ones, using a threshold set on calibration trials.
   - **b. Tag-next suggestions (headline chart):** suggest the untagged plants the model is least sure of (smallest margin between crop and weed similarity). Run 10 rounds of adding the suggested tag vs adding a random tag, paired on the same starting tags. Plot crop-kill and weed-miss per round with intervals.
   - **c. Readiness score:** estimate quality from the tags alone (no ground truth on untagged plants), e.g. leave-one-out accuracy among tags and crop-vs-weed separation. Plot it against actual accuracy across trials and report rank correlation (Spearman) with an interval.
   - **Bonus, missing-weed detector:** leave one weed species out of the tags entirely and flag clusters of untagged plants unlike every tag. Report how well the flagged group recovers the held-out species.

## Weekend 2

- Streamlit tap-to-tag demo (`app/`), using precomputed embeddings
- README with charts, method, results (from `results/` only), limitations and dataset citation
- A short demo video

## Repo layout

```
src/plant_label_qa/   library code (importable, tested)
  config.py           paths, species list, crop set, name normalisation
  data.py             dataset index: image paths + species labels
  embed.py            DINOv2 loading + batch embedding (MPS/CPU)
  fewshot.py          tag sampling + nearest / prototype classifiers
  metrics.py          crop-kill, weed-miss, intervals
  runinfo.py          provenance for output sidecars (commit, hashes, args)
  checks/             lookalike.py, suggest.py, readiness.py, novelty.py
  plots.py            shared Matplotlib style + figure helpers
scripts/              thin CLI entry points; each writes to results/
app/                  Streamlit demo (weekend 2)
tests/                pytest; use small synthetic embeddings, never real data
data/                 gitignored: raw images, embeddings
results/              JSON/CSV outputs + figures; every README number traces here
```

## Conventions

- Library code goes in `src/plant_label_qa`. Scripts parse args, call library functions and write outputs. No logic lives only in a script.
- Every script takes `--seed` and writes a JSON sidecar with its args, git commit, dataset version, embedding file hash and timestamp next to its output.
- Use `numpy.random.Generator` passed explicitly. No global `np.random.seed`.
- Vectorise the trial loops with NumPy. Embeddings are small (~5k × 384), so hundreds of trials should take seconds, not minutes.
- Figures: save PNG (and SVG for the README) to `results/figures/`, and label axes with units/definitions (e.g. "crop-kill rate (crop predicted weed)").

## Commands

```bash
uv sync                                   # install deps into .venv
uv run python scripts/check_dataset.py    # validate the download
uv run pytest                             # tests
uv run python scripts/embed_dataset.py --dataset-version v2                  # step 1: embed all images
uv run python scripts/embed_dataset.py --dataset-version v2 --per-species 5  # quick smoke run
```
