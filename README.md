# plant-label-qa

Checks the quality of few-shot crop/weed examples before a plant classifier runs.

**The setting.** Some robotic weeders use a few-shot plant model: a farmer taps a few plants on a tablet, marks each "crop" or "weed", and the model labels every other plant by comparing it with those examples. Nothing is retrained. If the examples ("tags") are poor, the machine kills crop or leaves weeds. This project asks: **can we tell how good the tags are before the machine runs, and tell the farmer what to fix?**

It builds the few-shot classifier on a public seedling dataset, measures its two errors separately, and tests three checks plus one bonus. Some checks worked, some did not, and the results below say which.

- **Crop-kill rate**: crop predicted as weed. This is the costly error.
- **Weed-miss rate**: weed predicted as crop.

Every number in this README comes from a script in this repo. The full tables, with the command, seed and commit behind each, are in [results/RESULTS.md](results/RESULTS.md). Square brackets are 95% bootstrap intervals over random trials.

## What I found

1. **Which class you tag matters more than which plant you tag.** Starting from 2 crop and 2 weed tags and adding 10 more, tagging "the plant the model is least sure about" every time left crop-kill at 35.2% (maize), 53.4% (wheat) and 22.0% (sugar beet), because almost every suggested plant is a weed. Making every other tag a crop gave 12.3%, 13.7% and 7.4%.
2. **Least-sure suggestions help a little, and mainly on weeds.** They lowered weed-miss by 1.9 to 3.8 points compared with random tagging, and improved the model's ranking of crop above weed slightly. Once every other tag was a crop, the suggestions made no consistent difference.
3. **The look-alike warning does not flag worse tag sets when the tags are correct.** Flagged and unflagged sets differed by a few points, in both directions. Its real use is catching a mis-tap: when a crop plant was wrongly tagged as weed, the closest crop/weed pair pointed at the wrong tag in 52.4% to 70.4% of cases.
4. **The readiness score mostly counts tags.** For the nearest-tag classifier it was no better than a score built from the number of tags alone. For the class-average classifier it added real signal.
5. **The bonus check (spotting a weed species nobody tagged) did not work.** It raised an alert in every trial, including the control where no species was left out.

![Tag-next chart](results/figures/tagnext_nearest.png)

*Headline chart. Blue lines use least-sure suggestions; orange lines tag at random. Solid lines make every other tag a crop; dashed lines take whatever plant comes. The gap between solid and dashed is far larger than the gap between blue and orange.*

## Setup

- **Data:** Plant Seedlings Dataset (Aarhus University and University of Southern Denmark), V2 nonsegmented single plants: 5,539 images of 12 species. Crops: maize, common wheat, sugar beet. The other nine species are weeds.
- **Embeddings:** DINOv2 ViT-S/14 (`facebook/dinov2-small`, pinned revision), 384 numbers per image, computed once and saved. No training. It runs on a laptop.
- **Task:** pick one crop; all 11 other species count as "weed" (including the other two crops). Tag k crop plants and k weeds, then label every other plant by cosine similarity, in one of two ways:
  - **nearest tag**: a plant takes the label of its most similar tag;
  - **class average**: a plant is compared with the average crop tag and the average weed tag.
- **Evaluation:** hundreds of seeded random trials per setting. Tagged plants are never scored.

## Results

### 1. Baseline: errors are high with a handful of random tags

Nearest-tag classifier, 500 random tag sets per row:

| crop | tags per class | crop-kill | weed-miss |
|---|---|---|---|
| Maize | 5 | 16.6% [15.7%, 17.5%] | 21.4% [20.3%, 22.5%] |
| Maize | 20 | 7.4% [7.1%, 7.7%] | 11.8% [11.4%, 12.2%] |
| Common wheat | 5 | 16.8% [15.8%, 17.9%] | 35.7% [34.8%, 36.6%] |
| Common wheat | 20 | 8.8% [8.4%, 9.3%] | 23.8% [23.4%, 24.3%] |
| Sugar beet | 5 | 8.3% [7.7%, 8.9%] | 44.5% [43.3%, 45.7%] |
| Sugar beet | 20 | 4.8% [4.6%, 5.0%] | 30.8% [30.2%, 31.4%] |

![Baseline errors by number of tags](results/figures/baseline_errors_vs_k.png)

- With the nearest-tag classifier, crop-kill keeps falling as tags are added. With the class-average classifier it stalls for maize (20.4% at 20 tags per class) and sugar beet (17.4%). I therefore used nearest tag as the default classifier for the checks below. That choice was made from this baseline run, before the other experiments ran.
- Weed-miss stays high because a few random weed tags cannot cover nine weed species.

Which species get mistaken for the crop (5 tags per class, nearest tag):

![Species mistaken for the crop](results/figures/baseline_weed_miss_by_species.png)

For wheat, the two grass weeds are the problem: 73.0% of black-grass and 61.7% of loose silky-bent plants were predicted as crop.

### 2. Tag-next suggestions

Each trial holds out half the plants for scoring, starts every strategy from the same 2 crop + 2 weed tags, and adds one tag per round for 10 rounds. 300 trials per crop. The chart is at the top of this page.

Nearest-tag classifier, after 10 added tags:

| crop | strategy | crop-kill | weed-miss |
|---|---|---|---|
| Maize | random plant every time | 40.5% | 5.0% |
| Maize | least-sure plant every time | 35.2% | 3.1% |
| Maize | a crop, then a random weed | 13.3% | 19.2% |
| Maize | a crop, then the least-sure plant | 12.3% | 16.5% |
| Common wheat | random plant every time | 49.2% | 11.8% |
| Common wheat | least-sure plant every time | 53.4% | 8.1% |
| Common wheat | a crop, then a random weed | 14.1% | 32.6% |
| Common wheat | a crop, then the least-sure plant | 13.7% | 32.2% |
| Sugar beet | random plant every time | 22.9% | 17.8% |
| Sugar beet | least-sure plant every time | 22.0% | 15.3% |
| Sugar beet | a crop, then a random weed | 8.1% | 40.3% |
| Sugar beet | a crop, then the least-sure plant | 7.4% | 41.5% |

- **Adding tags without adding crop tags makes crop-kill worse.** Maize started at 26.1% crop-kill with 4 tags and rose to 40.5% after 10 random tags, because the crop is a small share of the plants and nearly every added tag is a weed. The extra weed tags pull nearby crop plants over to "weed".
- **Each strategy moves along a trade-off; none wins on both errors.** To compare strategies without that trade-off I also measured AUROC: the chance that a random crop plant scores above a random weed, which does not depend on where the crop/weed cut-off sits.
  - Least-sure vs random, any class: AUROC improved by +0.033 [+0.024, +0.041] for maize, +0.012 [+0.004, +0.020] for wheat and +0.010 [+0.003, +0.017] for sugar beet.
  - Least-sure vs random, when every other tag is a crop: +0.012 [+0.006, +0.018] for maize, +0.002 [-0.005, +0.009] for wheat and -0.009 [-0.016, -0.003] for sugar beet. No consistent gain.
  - With the class-average classifier the gains were larger: +0.066, +0.037 and +0.038 in the any-class comparison.
- **The least-sure list is almost all weeds.** To find a crop plant in it, a farmer would have to look through a median of 42 to 52 plants (nearest tag). The first weed is almost always the first plant in the list. A fifth strategy that does this scanning is in the full tables; it cut crop-kill further but is not practical.

**What the tool should say, given this:** "make every other tag a crop plant" is the advice that most reduces the costly error. The least-sure list is a reasonable way to choose the weed tags.

This experiment was redesigned twice after pilot runs (I added the alternating strategies and AUROC after seeing that plain least-sure tagging raised crop-kill). The pilots used seeds 404 and 505. The numbers above come from a run with a fresh seed (606), with the strategies fixed before it ran.

### 3. Look-alike warning

A tag set is flagged when its most similar crop/weed tag pair is above a threshold. The threshold is the 80th percentile from separate calibration trials; flagged and unflagged sets are compared on 1,000 other trials per setting.

![Errors by look-alike similarity](results/figures/lookalike_errors_by_similarity.png)

**Flagged sets were not clearly worse.** With 5 tags per class and the nearest-tag classifier (flagged minus unflagged, in percentage points):

| crop | crop-kill difference | weed-miss difference |
|---|---|---|
| Maize | -2.0 [-3.5, -0.6] | +1.9 [+0.2, +3.8] |
| Common wheat | +1.9 [+0.2, +3.7] | -5.5 [-7.1, -3.9] |
| Sugar beet | -1.6 [-2.4, -0.9] | +2.6 [+1.1, +4.3] |

A close crop/weed pair often means the farmer has tagged the hard weed (for wheat, a grass weed), which helps as much as it hurts. So I ran a second test of what the warning is more plausibly for: catching a mis-tap. One tag per set was given the wrong label (500 trials per setting, 5 and 10 tags per class):

| wrong tag | damage (nearest tag) | closest pair points at the wrong tag | set flagged, after vs before the mis-tap |
|---|---|---|---|
| crop tagged as weed | crop-kill up 6.5 to 13.0 points | 52.4% to 70.4% | 39.4% to 62.2% vs 17.0% to 24.0% |
| weed tagged as crop | weed-miss up 2.5 to 7.7 points | 15.6% to 51.4% | 17.6% to 42.6% vs 15.6% to 26.4% |

The warning is useful for the costly mistake (a crop plant tagged as weed) and weak for the other one. A second signal, "the other tags would label this tag the opposite way", fired on 60.8% to 94.4% of wrong tags but also on 18.8% to 38.8% of correct ones, so it is a prompt to look, not a verdict.

### 4. Readiness score

The score predicts balanced accuracy (the average of the crop and weed accuracies) from the tags alone: how well each tag is labelled by the other tags, and how close the closest crop/weed pair is. It is fitted on two crops and tested on the third, over 1,500 tag sets per crop with 2 to 20 tags per class.

![Readiness vs actual, nearest tag](results/figures/readiness_vs_actual_nearest.png)

| classifier | score | rank correlation with actual accuracy (three held-out crops) | among tag sets of the same size, k = 5 |
|---|---|---|---|
| nearest tag | number of tags only | 0.78, 0.80, 0.73 | not defined |
| nearest tag | tags only | 0.77, 0.77, 0.73 | 0.17, -0.02, 0.18 |
| class average | number of tags only | 0.58, 0.67, 0.62 | not defined |
| class average | tags only | 0.68, 0.69, 0.66 | 0.55, 0.42, 0.31 |

- The pooled correlation looks good, but for the nearest-tag classifier it is the same as a score that only counts tags. Among tag sets of the same size it barely separates good from bad.
- For the class-average classifier the score does add signal, and more so with more tags (0.82, 0.47 and 0.58 at 20 tags per class).
- The mean absolute error was 4.7 to 8.6 points of balanced accuracy.
- Adding label-free information from the untagged plants (how confident the classifier is on them) did not help.

![Readiness vs actual, class average](results/figures/readiness_vs_actual_prototype.png)

### 5. Bonus: spotting a weed species nobody tagged

Each trial tags 5 crop plants and 3 plants of every other species except one weed. Untagged plants far from every tag are flagged, and flagged plants that sit close together form an "unknown group".

![Missing-weed detector](results/figures/novelty_by_species.png)

This did not work:

- It raised an alert in 100% of the 60 control trials where no species was left out.
- It caught 11.9% to 13.1% of the left-out species, while wrongly grouping 4.9% to 5.3% of plants from tagged species.
- Distance to the nearest tag separated the left-out species from the rest with an AUROC of only 0.63 to 0.64 (0.5 is chance). Small-flowered cranesbill was the easiest (0.83); common chickweed was at chance (0.46).
- With 10 tags per species instead of 3, AUROC rose only to 0.68.

In this embedding, plants of one species at different growth stages are as far apart as plants of different species, so "far from every tag" is not a reliable sign of a new species.

## Demo

A tap-to-tag page built for a tablet. Start it, then open http://127.0.0.1:8765.

```bash
uv run python -m plant_label_qa.server
```

- **Tag:** pick Crop, Weed or Erase on the left (or press C, W, E), then tap plants. A tagged plant gets a frame and a label. Tags survive a page reload.
- **Before you run:** the panel on the right updates after every tap: tag counts, an accuracy estimate, tags worth a second look, and the plants to tag next.
- **Show what the machine would do:** marks every untagged plant as "Keep" or "Weed". This uses no answer key, so it would work in a real field.
- **Answer key (demo only):** the actual crop-kill and weed-miss for your tags, which only a labelled dataset can show.
- **How reliable are these checks?** states what the experiments above found about each check.

The page is plain HTML, CSS and JavaScript in `web/`, served by a small Python server that reuses the same check code as the experiments. It listens on this computer only; add `--host 0.0.0.0` to open it from a tablet on the same network.

An earlier Streamlit version of the demo is still in the repo:

```bash
uv run streamlit run app/streamlit_app.py
```

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Everything runs on a laptop CPU or Apple MPS; embedding the 5,539 images took 39 seconds on an Apple M5 Pro.

```bash
uv sync
uv run pytest
```

**Data.** The official page is https://vision.eng.au.dk/plant-seedlings-dataset/ ("V2: Nonsegmented single plants"). Its download links did not work when I built this, so I used the copy published by the AgML project on Hugging Face ([Project-AgML/plant_seedlings_aarhus](https://huggingface.co/datasets/Project-AgML/plant_seedlings_aarhus), 5,539 images, the same count as V2). Download its three `data/*.parquet` files into `data/raw/hf-agml/`, then:

```bash
uv run python -I scripts/unpack_hf_parquet.py --src data/raw/hf-agml
uv run python scripts/check_dataset.py --open-all
```

If you have the official zip instead, unzip it into `data/raw/plant-seedlings/` and pass `--dataset-version v2` below. The experiment scripts read `data/embeddings/dinov2-small_v2-agml-hf_224.npz` by default; pass `--embeddings` to point them at another file.

**Run.** Each script is seeded and writes its outputs, plus a `run.json` with the command and commit, under `results/`.

```bash
uv run python scripts/embed_dataset.py --dataset-version v2-agml-hf
uv run python scripts/run_baseline.py
uv run python scripts/run_tagnext.py
uv run python scripts/run_lookalike.py
uv run python scripts/run_mistap.py
uv run python scripts/run_readiness.py
uv run python scripts/run_novelty.py
uv run python scripts/run_novelty.py --tags-per-species 10 --seed 809 --name novelty_10tags
uv run python scripts/make_report.py
```

## Limitations

- **Possible leakage between tags and scored plants.** The dataset has about 960 plants photographed at several growth stages, with no plant ID, so a tag and a scored image can be the same plant. This probably makes every accuracy here look better than it would in a field.
- **Lab images, not field images.** Each image is one plant, cropped, under controlled lighting, often with a barcode strip or ruler in view. Real field images have overlapping plants, soil variation and motion blur.
- **A stand-in model.** DINOv2 ViT-S is a small general-purpose model, not a model trained on plants. The conclusions are about this embedding and may not transfer to a production plant model.
- **Plant size is thrown away.** Every image is resized to 224×224, so a seedling and a larger plant look the same size.
- **The crop/weed task is synthetic.** "Weed" means the 11 other species, including two other crops. Tags are drawn at random and in equal numbers per class; farmers do neither.
- **A fixed cut-off.** A plant is called crop when it is more similar to the crop tags than the weed tags. The mix of crop and weed tags shifts that cut-off, which drives much of the tag-next result. I did not try to calibrate it.
- **Thresholds are tuned to this dataset.** The look-alike threshold is set per crop from calibration trials on the same images (with different seeds), and the readiness score is tested across only three crops.
- **Dataset source.** The official download was unreachable, so the images come from a third-party copy whose image count matches V2. I could not compare it file by file with the original.
- **The demo is untested with real users.**

## Dataset license and citation

The images are licensed CC BY-SA 4.0. Any use requires citing:

> T. M. Giselsson, M. Dyrmann, R. N. Jørgensen, P. K. Jensen, H. S. Midtiby. *A Public Image Database for Benchmark of Plant Seedling Classification Algorithms.* arXiv:1711.05458, 2017.

DINOv2 (`facebook/dinov2-small`) is released under Apache 2.0.

## Repo layout

```
src/plant_label_qa/   library: embedding, classifiers, metrics, the checks, demo logic
scripts/              one script per experiment; each writes to results/
web/                  demo page (HTML, CSS, JavaScript)
app/                  earlier Streamlit version of the demo
tests/                tests on synthetic embeddings (no dataset needed)
results/              tables, per-trial data, figures, RESULTS.md
data/                 images and embeddings (not committed)
```
