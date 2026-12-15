# plant-label-qa
Checks the quality of few-shot crop/weed examples before a plant classifier runs: look-alike warnings, tag-next suggestions, and a readiness score.

> Work in progress. Results will be added here only after they come from real runs.

## Setup

```bash
uv sync
uv run pytest
```

## Data

This project uses the **Plant Seedlings Dataset** (Aarhus University / University of Southern Denmark), specifically the **V2 nonsegmented single plants** archive (about 1.7 GB, 12 species).

1. Open https://vision.eng.au.dk/plant-seedlings-dataset/ in a browser and download **"V2: Nonsegmented single plants"**.
2. Unzip it into `data/raw/plant-seedlings/`:
   ```bash
   mkdir -p data/raw/plant-seedlings
   unzip -q ~/Downloads/NonsegmentedV2.zip -d data/raw/plant-seedlings
   ```
   A wrapper folder inside the zip is fine, because the loader looks for the species folders.
3. Validate:
   ```bash
   uv run python scripts/check_dataset.py
   ```

**Fallback (V1, Kaggle competition version):** accept the rules for the *Plant Seedlings Classification* competition on Kaggle and set up a Kaggle API token. Then run:
```bash
uvx kaggle competitions download -c plant-seedlings-classification -p data/raw
unzip -q data/raw/plant-seedlings-classification.zip -d data/raw/plant-seedlings
```
Only the labelled `train/` folder is used. Record which version you used.

### Citation and license

The images are licensed CC BY-SA 4.0. Any use requires citing:

> T. M. Giselsson, M. Dyrmann, R. N. Jørgensen, P. K. Jensen, H. S. Midtiby. *A Public Image Database for Benchmark of Plant Seedling Classification Algorithms.* arXiv:1711.05458, 2017.
