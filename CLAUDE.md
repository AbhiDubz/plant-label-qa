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
- We use **V2 nonsegmented single plants** (V1 had some multi-plant samples, which V2 removed). The official download links were broken in December 2026, so the images come from the AgML copy on Hugging Face (`Project-AgML/plant_seedlings_aarhus`, 5,539 images, same count as V2), unpacked by `scripts/unpack_hf_parquet.py`. Dataset version string: `v2-agml-hf`.
- 12 species. **Crops:** Maize, Common wheat, Sugar beet. **Weeds:** Black-grass, Charlock, Cleavers, Common Chickweed, Fat Hen, Loose Silky-bent, Scentless Mayweed, Shepherd's Purse, Small-flowered Cranesbill.
- Expected layout: `data/raw/plant-seedlings/<Species>/*.png`. Folder names vary by version, so `src/plant_label_qa/config.py` matches them after normalising (lowercase, letters only). Run `uv run python scripts/check_dataset.py` to validate.
- **Leakage caveat:** the dataset has about 960 unique plants imaged at several growth stages, so the same physical plant can appear in several images. We know of no plant-ID metadata. A tag and a query may therefore be the same plant, which would inflate accuracy. This must be stated as a limitation unless we find a way to group images by plant (check filenames/metadata in the archive first).
- `data/` is gitignored. Never commit images or embeddings.

## Status (15 December 2026)

Weekend 1 and the demo are built and run on real data. Full tables: `results/RESULTS.md`. What the runs showed:

- **Baseline:** nearest tag is the default classifier (crop-kill keeps falling with more tags; class average stalls for maize and sugar beet). It was the provisional default when the scripts were written and was kept after the baseline run.
- **Tag-next:** the crop/weed mix of the tags matters far more than which plant is picked. Least-sure suggestions are almost all weeds; they give small ranking gains and no consistent gain once every other tag is a crop.
- **Cut-off (tag-next follow-up):** the tag-mix gain is not just a moved cut-off. With the cut-off moved to match crop-kill, random tagging misses many more weeds. The gain is at low crop-kill; the trade-off lines meet at high crop-kill.
- **Look-alike:** flagged sets are not clearly worse when tags are correct. The check is useful for catching a crop plant mis-tapped as weed.
- **Readiness:** for nearest tag the score is no better than counting tags; for class average it adds signal.
- **Missing-weed detector (bonus):** does not work (alerts in every control trial).

The README uses `docs/demo.jpg` (screenshot) and `docs/demo.mp4` and `docs/demo_narrated.mp4` (videos). If the page or results change, retake the screenshot and rerun `uv run python scripts/record_demo.py`, with and without `--voice docs/narration`, with the server running (macOS only: it needs Chrome and Swift). The recorder reads every number from the demo or `results/` and saves what it showed in `results/demo_video/` and `results/demo_video_narrated/`. The video's second step adds the next two wheat plants in field order; do not swap in plants or a field that give a nicer result. The narration is a computer-generated voice (details in `docs/narration/lines.json`) and is labelled that way in the README. If a spoken number changes, the recorder stops until that line is made again.

## Pipeline

1. **Embed once.** `scripts/embed_dataset.py` writes `data/embeddings/dinov2-small_v2-agml-hf_224.npz` (`emb` = L2-normalised CLS token, raw `cls` and `patch_mean`, `species`, `paths`, run metadata) plus a `.json` sidecar. The model revision is pinned in `embed.py`. Preprocessing resizes the whole image to 224×224 with no centre crop. Load with `plant_label_qa.embed.load_embeddings`.
2. **Baseline** (`run_baseline.py`, seed 0): one crop vs the 11 other species; k crop + k weed random tags; `nearest` and `prototype` (shown to readers as "class average") rules; k in 1, 2, 3, 5, 10, 20; 500 trials each.
3. **Tag-next** (`run_tagnext.py`, seed 606): half the plants held out for scoring; start from 2+2 tags; 10 rounds; five strategies (see `checks/suggest.py`); records crop-kill, weed-miss and AUROC. Seeds 404 and 505 were pilots used while designing the strategies. Do not report from them, and do not redesign against seed 606.
   **Cut-off follow-up** (`run_cutoff.py`, calibration seed 1010, evaluation seed 1111): the same trials scored at a moved cut-off (matched crop-kill, or best balanced accuracy), chosen on the calibration trials with true species. Do not redesign against seed 1111.
4. **Look-alike** (`run_lookalike.py`, calibration seed 101, evaluation seed 202) and **mis-tap** (`run_mistap.py`, seed 707).
5. **Readiness** (`run_readiness.py`, seed 909): leave-one-crop-out linear score; always compare against the "k only" control and report same-size correlations. Seed 303 was the first run, before the control and the "tags + unlabeled" score were added. Do not report from it.
6. **Missing-weed detector** (`run_novelty.py`, seed 808; 10-tag sensitivity run seed 809).
7. **Report** (`make_report.py`): formats `results/**` into `results/RESULTS.md`. The README quotes only numbers that appear there.

If a method is changed after seeing results, rerun the reported numbers on a seed that the change never looked at, and say so in the README.

## Demo

The main demo is a hand-built page in `web/` (`index.html`, `app.css`, `app.js`; no build step, no frameworks), served by `src/plant_label_qa/server.py` (Starlette). Run `uv run python -m plant_label_qa.server` and open http://127.0.0.1:8765.

- The page keeps the tags (and saves them in the browser); the server is stateless. Request parsing and JSON payloads live in `webapi.py` and are unit tested; the checks themselves come from `demo.py` (`assess`).
- The answer key is the only endpoint that uses true species (`/api/truth`). Everything else must stay label-free.
- Restart the server after changing Python code. Changes under `web/` only need a page reload.

Design of the page (keep to it):
- Photos edge to edge on black, like a contact sheet. Tool surfaces are white with black text. Flat: no cards, shadows, gradients or icon sets.
- **Tokens:** `web/app.css` starts with three layers of CSS variables: primitive values, semantic roles (`--crop`, `--weed`, `--check`, `--text-quiet`, `--touch` ...), and component settings (`--tile-gap`, `--mode-height` ...). Rules below the `:root` block use only semantic and component tokens: no raw hex, and sizes from the scale. Add a token before adding a new value.
- **Colour only carries meaning:** blue = crop, orange = weed, yellow = look at this tag. A tag is a frame plus a stake label; crop is a solid frame with a square label, weed a dashed frame with a notched label, so it never rests on colour alone. Text on colour is at least 7:1 (white on `--blue-600`, black on orange and yellow); `--blue-500` is only for marks on photos.
- **Type:** Avenir Next, with Avenir Next Condensed for labels and large numbers (both ship with macOS and iPadOS; no font files are bundled). Sentence case, no all-caps labels.
- **Touch:** targets are at least 44 px, and plant tiles sit 8 px apart, because a mis-tap is a wrong tag. Mode buttons sit on the left edge (bottom on narrow screens).
- **Feedback:** every tap confirms itself (the label slides in), "Checking" shows only when the server is slow, and a status line (tag counts and the estimate) is always in view: in the panel on wide screens, above the buttons on narrow ones. It is also announced to screen readers.
- **Stable layout:** panel sections keep their place when empty (for example "No tag stands out") so content does not jump after a tap.
- **The estimate is balanced accuracy** and is always labelled so, never just "accuracy", with a note that it can hide a high crop-kill rate.
- **Words** are short and from the operator's side: Crop, Weed, Erase, Before you run, Tag next.

`app/streamlit_app.py` is the earlier Streamlit version, kept as a fallback. Its theme is in `.streamlit/config.toml`. Each check in both versions states what the experiments found about it; if results change, update that text in `web/index.html`, `web/app.js` and the Streamlit app.

## Repo layout

```
src/plant_label_qa/   library code (importable, tested)
  config.py           paths, species list, crop set, name normalisation
  data.py             dataset index: image paths + species labels
  embed.py            DINOv2 loading, batch embedding, save/load
  fewshot.py          tag sampling + nearest / prototype margins
  metrics.py          crop-kill, weed-miss, AUROC, bootstrap intervals
  experiments.py      shared trial runner, summaries, run.json writer
  runinfo.py          provenance (commit, hashes, args)
  checks/             lookalike.py, suggest.py, cutoff.py, readiness.py, novelty.py
  demo.py             everything the demo shows, computed from a tag set
  webapi.py           request parsing and JSON payloads for the web demo
  server.py           web demo server (Starlette)
  plots.py            Matplotlib style, palette, figure header
scripts/              one CLI per experiment; each writes to results/
web/                  demo page: index.html, app.css, app.js
app/                  earlier Streamlit version of the demo
tests/                pytest on synthetic embeddings, never real data
data/                 gitignored: raw images, embeddings
docs/                 demo screenshot, videos and narration audio
results/              per-trial data, summaries, figures, RESULTS.md
```

## Conventions

- Library code goes in `src/plant_label_qa`. Scripts parse args, call library functions and write outputs.
- Every script takes `--seed` and writes `run.json` (args, git commit, dataset version, embedding hash, timestamp) next to its outputs.
- Use `numpy.random.Generator` passed explicitly (`experiments.trial_rng`). No global seeding.
- Charts: `plots.apply_style()`, `plots.header()` for title, subtitle and legend; at most three colours (blue, orange, aqua) plus line style or marker for a fourth series; PNG to `results/figures/`. Look at every figure after generating it.
- Reader-facing names: "nearest tag" and "class average" for the rules; "crop-kill" and "weed-miss" for the errors.

## Commands

```bash
uv sync                                                              # install deps
uv run pytest                                                        # tests (no dataset needed)
uv run python -I scripts/unpack_hf_parquet.py --src data/raw/hf-agml  # parquet -> species folders
uv run python scripts/check_dataset.py --open-all                    # validate images
uv run python scripts/embed_dataset.py --dataset-version v2-agml-hf  # embed all images
uv run python scripts/run_baseline.py                                # then run_tagnext, run_cutoff, run_lookalike,
                                                                     # run_mistap, run_readiness, run_novelty
uv run python scripts/make_report.py                                 # rebuild results/RESULTS.md
uv run python -m plant_label_qa.server                                # demo at http://127.0.0.1:8765
uv run streamlit run app/streamlit_app.py                            # earlier Streamlit demo
```
