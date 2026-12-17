# plant-label-qa

Checks the quality of few-shot crop/weed examples before a plant classifier runs.

![The demo: tagged plant photos on the left, checks on the tags on the right](docs/demo.jpg)

*One example tag set, not a result from the experiments. Plant photos: Plant Seedlings Dataset, Aarhus University, CC BY-SA 4.0.*

**Watch the demo video:** [narrated](docs/demo_narrated.mp4) (computer-generated voice) or [silent](docs/demo.mp4), both with captions.

**The setting.** Some robotic weeders use a few-shot plant model: a farmer taps a few plants on a tablet, marks each "crop" or "weed", and the model labels every other plant by comparing it with those examples. Nothing is retrained. If the examples ("tags") are poor, the machine kills crop or leaves weeds. This project asks: **can we tell how good the tags are before the machine runs, and tell the farmer what to fix?**

It builds the few-shot classifier on a public seedling dataset, measures its two errors separately, and tests three checks plus one bonus. Some checks worked, some did not, and the results below say which.

- **Crop-kill rate**: crop predicted as weed. This is the costly error.
- **Weed-miss rate**: weed predicted as crop.

Every number in this README comes from a script in this repo. The full tables, with the command, seed and commit behind each, are in [results/RESULTS.md](results/RESULTS.md). Square brackets are 95% bootstrap intervals over random trials. Where the text gives a range ("2.5 to 7.7 points"), it runs from the lowest to the highest average across crops and settings; the interval for each one is in the tables.

## What I found

1. **Which class you tag matters more than which plant you tag.** Each trial starts from 2 crop and 2 weed tags and adds 10 more. Tagging "the plant the model is least sure about" every time left crop-kill at 35.2% [33.5%, 36.9%] for maize, 53.4% [51.4%, 55.5%] for wheat and 22.0% [20.5%, 23.6%] for sugar beet. Making every other tag a crop gave 12.3% [11.4%, 13.3%], 13.7% [12.6%, 14.8%] and 7.4% [6.7%, 8.1%]. The price is a higher weed-miss rate. A follow-up test showed this is not just a moved crop/weed cut-off: with the cut-off moved so that random tagging killed as little crop, random tagging missed more weeds by 14.7 to 32.3 points.
2. **Least-sure suggestions help a little, and mainly on weeds.** With the nearest-tag classifier they lowered weed-miss by 1.9 to 3.8 points compared with random tagging, and slightly improved how well the model ranks crop above weed. Once every other tag was a crop, they made no consistent difference.
3. **The look-alike warning does not flag worse tag sets when the tags are correct.** Flagged and unflagged sets differed by a few points, in both directions. It is more useful for catching a mis-tap: when a crop plant was wrongly tagged as weed, the closest crop/weed pair included the wrong tag in 52.4% to 70.4% of cases.
4. **The readiness score mostly counts tags.** For the nearest-tag classifier it was no better overall than a score built from the number of tags alone. For the class-average classifier it added real signal.
5. **The bonus check (spotting a weed species nobody tagged) did not work.** It raised an alert in all 60 control trials, where no species had been left out.

![Tag-next chart](results/figures/tagnext_nearest.png)

*Headline chart. Blue lines use least-sure suggestions; orange lines tag at random. Solid lines make every other tag a crop; dashed lines take whatever plant comes. On both error rates, the gap between solid and dashed is far larger than the gap between blue and orange.*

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

- With the nearest-tag classifier, crop-kill keeps falling as tags are added. With the class-average classifier it stalls for maize (20.4% [19.6%, 21.3%] at 20 tags per class) and sugar beet (17.4% [17.0%, 17.8%]). Nearest tag was my provisional default when I wrote the experiments, and I kept it after seeing this baseline. Results for both classifiers are in the full tables.
- Weed-miss stays high. A likely reason, which I did not test, is that a few random weed tags cannot cover every other species.

Which species get mistaken for the crop (5 tags per class, nearest tag):

![Species mistaken for the crop](results/figures/baseline_weed_miss_by_species.png)

For wheat, the two grass weeds are the problem: 73.0% [71.4%, 74.6%] of black-grass and 61.7% [59.6%, 63.6%] of loose silky-bent plants were predicted as crop.

### 2. Tag-next suggestions

Each trial holds out half the plants for scoring, starts every strategy from the same 2 crop + 2 weed tags, and adds one tag per round for 10 rounds. 300 trials per crop. The chart is at the top of this page.

Nearest-tag classifier, after 10 added tags:

| crop | strategy | crop-kill | weed-miss |
|---|---|---|---|
| Maize | random plant every time | 40.5% [38.8%, 42.3%] | 5.0% [4.5%, 5.5%] |
| Maize | least-sure plant every time | 35.2% [33.5%, 36.9%] | 3.1% [2.7%, 3.6%] |
| Maize | a crop, then a random weed | 13.3% [12.3%, 14.3%] | 19.2% [18.0%, 20.4%] |
| Maize | a crop, then the least-sure plant | 12.3% [11.4%, 13.3%] | 16.5% [15.3%, 17.6%] |
| Common wheat | random plant every time | 49.2% [47.1%, 51.5%] | 11.8% [11.1%, 12.5%] |
| Common wheat | least-sure plant every time | 53.4% [51.4%, 55.5%] | 8.1% [7.5%, 8.8%] |
| Common wheat | a crop, then a random weed | 14.1% [13.0%, 15.3%] | 32.6% [31.5%, 33.6%] |
| Common wheat | a crop, then the least-sure plant | 13.7% [12.6%, 14.8%] | 32.2% [31.0%, 33.4%] |
| Sugar beet | random plant every time | 22.9% [21.4%, 24.5%] | 17.8% [16.6%, 19.1%] |
| Sugar beet | least-sure plant every time | 22.0% [20.5%, 23.6%] | 15.3% [14.2%, 16.5%] |
| Sugar beet | a crop, then a random weed | 8.1% [7.5%, 8.7%] | 40.3% [39.0%, 41.8%] |
| Sugar beet | a crop, then the least-sure plant | 7.4% [6.7%, 8.1%] | 41.5% [39.8%, 43.1%] |

- **Adding tags at random makes crop-kill worse.** Maize started at 26.1% [24.1%, 28.0%] crop-kill with 4 tags and rose to 40.5% [38.8%, 42.3%] after 10 random ones. The crop is a small share of the plants, so most randomly added tags are weeds. My reading is that the extra weed tags pull nearby crop plants over to "weed", which fits the crop-kill drop when every other tag is a crop.
- **No strategy is best on both errors.** Those that cut crop-kill most leave more weeds. To compare strategies without that trade-off I also measured AUROC: the chance that a random crop plant scores above a random weed, which does not depend on where the crop/weed cut-off sits.
  - Least-sure vs random, any class: AUROC improved by +0.033 [+0.024, +0.041] for maize, +0.012 [+0.004, +0.020] for wheat and +0.010 [+0.003, +0.017] for sugar beet.
  - Least-sure vs random, when every other tag is a crop: +0.012 [+0.006, +0.018] for maize, +0.002 [-0.005, +0.009] for wheat and -0.009 [-0.016, -0.003] for sugar beet. No consistent gain.
  - With the class-average classifier the gains in the any-class comparison were larger: +0.066 [+0.057, +0.075], +0.037 [+0.028, +0.046] and +0.038 [+0.029, +0.047].
- **The least-sure list is almost all weeds.** To find a crop plant in it, a farmer would have to look through a median of 46 [40, 52] plants for maize, 42 [38, 46] for wheat and 52 [46, 58] for sugar beet (nearest tag). The first weed is almost always the first plant in the list. A fifth strategy that does this scanning is in the full tables; it cut crop-kill further but is not practical.

**What the tool should say, given this:** "make every other tag a crop plant" is the practical advice that most reduces the costly error, at the price of more missed weeds. The least-sure list is one way to choose the weed tags, with little evidence that it beats picking weeds at random.

#### Is that just a moved cut-off?

A plant is called crop when it is more similar to the crop tags than to the weed tags. The mix of crop and weed tags shifts where that cut-off falls, so "every other tag a crop" could look better on crop-kill only because it sits at a different point of the same trade-off. To test this, I reran the trials on new seeds and moved each strategy's cut-off until its crop-kill matched that of "a crop, then a random weed". The cut-offs were chosen on 300 calibration trials per crop and scored on 300 others.

Nearest-tag classifier, after 10 added tags:

| crop | strategy and cut-off | crop-kill | weed-miss |
|---|---|---|---|
| Maize | a crop, then a random weed; cut-off unchanged | 11.5% [10.7%, 12.3%] | 20.5% [19.2%, 21.8%] |
| Maize | random plant every time; cut-off moved to match | 12.0% [10.4%, 13.6%] | 52.8% [50.3%, 55.2%] |
| Common wheat | a crop, then a random weed; cut-off unchanged | 14.0% [12.8%, 15.2%] | 33.3% [32.3%, 34.4%] |
| Common wheat | random plant every time; cut-off moved to match | 15.2% [13.4%, 16.9%] | 50.8% [49.1%, 52.4%] |
| Sugar beet | a crop, then a random weed; cut-off unchanged | 7.2% [6.6%, 7.9%] | 41.2% [39.9%, 42.7%] |
| Sugar beet | random plant every time; cut-off moved to match | 6.8% [5.9%, 7.7%] | 55.9% [53.8%, 57.9%] |

![Trade-off of each strategy as the cut-off moves](results/figures/cutoff_tradeoff_nearest.png)

- **It is not just the cut-off.** At the same crop-kill, random tagging missed more weeds: by 32.3 points [29.9, 34.9] for maize, 17.5 [15.7, 19.3] for wheat and 14.7 [12.4, 17.0] for sugar beet (paired differences within a trial). With the class-average classifier the gaps were 13.7 [11.8, 15.6], 16.2 [14.2, 18.3] and 8.2 [6.1, 10.1] points.
- **The advantage is at low crop-kill.** In the chart the lines meet at high crop-kill, and for sugar beet the strategies that take whatever plant comes are slightly lower there.
- **Least-sure tagging without the crop rule is mixed.** At the matched cut-off, "least-sure plant every time" missed more weeds than "a crop, then a random weed" by 14.2 points [12.3, 16.1] for maize and 17.0 [15.2, 18.9] for wheat, but for sugar beet the difference was 0.6 [-1.6, 2.6].
- **Moving the cut-off for the best balanced accuracy** left random tagging with more crop-kill: by 12.7 points [10.8, 14.8] for maize, 14.9 [12.7, 17.1] for wheat and 5.8 [4.2, 7.6] for sugar beet, with 2.0 to 4.9 points fewer missed weeds.

These cut-offs were set using the true species of the calibration plants, which a farmer in a field does not have. The test shows what a moved cut-off could do at best, not a setting the tool can offer.

This experiment was redesigned twice after pilot runs (I added the alternating strategies and AUROC after seeing that plain least-sure tagging raised crop-kill). The pilots used seeds 404 and 505. The numbers above come from a run with a fresh seed (606), with the strategies fixed before it ran. The cut-off test was added after seeing those numbers. Its design was fixed before it ran, and it uses seeds that no earlier run used (1010 for calibration, 1111 for the reported trials).

### 3. Look-alike warning

A tag set is flagged when its most similar crop/weed tag pair is above a threshold. The threshold is the 80th percentile from separate calibration trials; flagged and unflagged sets are compared on 1,000 other trials per setting.

![Errors by look-alike similarity](results/figures/lookalike_errors_by_similarity.png)

**Flagged sets were not clearly worse.** With 5 tags per class and the nearest-tag classifier (flagged minus unflagged, in percentage points):

| crop | crop-kill difference | weed-miss difference |
|---|---|---|
| Maize | -2.0 [-3.5, -0.6] | +1.9 [+0.2, +3.8] |
| Common wheat | +1.9 [+0.2, +3.7] | -5.5 [-7.1, -3.9] |
| Sugar beet | -1.6 [-2.4, -0.9] | +2.6 [+1.1, +4.3] |

One possible reason, which I did not test: a close crop/weed pair can mean the farmer has tagged a hard weed (for wheat, a grass weed), and that example may help as well as hurt.

After seeing this result I ran a second test of what the warning is more plausibly for: catching a mis-tap. One tag per set was given the wrong label (500 trials per row, 5 tags per class, nearest-tag classifier):

| crop | wrong tag | crop-kill change (points) | weed-miss change (points) | closest pair includes the wrong tag |
|---|---|---|---|---|
| Maize | crop tagged as weed | +10.2 [+9.4, +11.0] | +3.4 [+2.8, +4.0] | 62.6% [58.2%, 66.8%] |
| Common wheat | crop tagged as weed | +10.4 [+9.6, +11.3] | +0.6 [+0.0, +1.2] | 60.6% [56.4%, 65.2%] |
| Sugar beet | crop tagged as weed | +13.0 [+12.0, +13.9] | -0.2 [-0.9, +0.5] | 70.4% [66.2%, 74.4%] |
| Maize | weed tagged as crop | +2.1 [+1.5, +2.8] | +7.7 [+7.0, +8.6] | 51.4% [47.0%, 55.8%] |
| Common wheat | weed tagged as crop | +3.2 [+2.6, +3.8] | +4.2 [+3.6, +4.9] | 27.6% [23.8%, 31.6%] |
| Sugar beet | weed tagged as crop | +1.1 [+0.7, +1.4] | +2.7 [+2.1, +3.3] | 22.8% [19.2%, 26.4%] |

With 10 tags per class the pattern is the same (see the full tables). Across both sizes, the closest pair included the wrong tag in 52.4% to 70.4% of sets when a crop was tagged as weed, and in 15.6% to 51.4% when a weed was tagged as crop. So the warning is useful for the costly mistake and weak for the other one.

A second signal, "the other tags would label this tag the opposite way", fired on 60.8% to 94.4% of wrong tags but also on 18.8% to 38.8% of correct ones. It is a prompt to look, not a verdict.

### 4. Readiness score

The score predicts balanced accuracy (the average of two rates: crop kept and weeds caught) from the tags alone: how many there are, how well each one is labelled by the others, and how close the closest crop/weed pair is. It is fitted on two crops and tested on the third, over 1,500 tag sets per crop with 2 to 20 tags per class.

![Readiness vs actual, nearest tag](results/figures/readiness_vs_actual_nearest.png)

Rank correlation with the actual balanced accuracy (1 = perfect order, 0 = none):

| classifier | held-out crop | tag count only | readiness score | gain over tag count | among sets of the same size |
|---|---|---|---|---|---|
| nearest tag | Maize | 0.79 [0.77, 0.81] | 0.77 [0.75, 0.79] | -0.02 [-0.02, -0.01] | 0.04 [-0.01, 0.09] |
| nearest tag | Common wheat | 0.79 [0.77, 0.81] | 0.76 [0.74, 0.78] | -0.03 [-0.04, -0.02] | -0.03 [-0.08, 0.02] |
| nearest tag | Sugar beet | 0.74 [0.71, 0.76] | 0.74 [0.72, 0.77] | +0.01 [+0.00, +0.02] | 0.17 [0.12, 0.22] |
| class average | Maize | 0.58 [0.54, 0.61] | 0.68 [0.65, 0.71] | +0.10 [+0.08, +0.12] | 0.48 [0.44, 0.51] |
| class average | Common wheat | 0.68 [0.65, 0.70] | 0.72 [0.69, 0.74] | +0.04 [+0.03, +0.05] | 0.39 [0.34, 0.43] |
| class average | Sugar beet | 0.67 [0.64, 0.69] | 0.71 [0.68, 0.73] | +0.04 [+0.03, +0.05] | 0.38 [0.33, 0.42] |

- For the nearest-tag classifier the overall correlation looks good, but a score that only counts tags does as well: slightly better for maize and wheat, about the same for sugar beet. Among tag sets of the same size, the score barely separates good from bad.
- For the class-average classifier the score adds signal for all three crops. The signal is weak with 2 or 3 tags per class and strongest with 20 (0.82 [0.77, 0.85] for maize, 0.65 [0.58, 0.72] for wheat, 0.73 [0.67, 0.78] for sugar beet).
- The mean absolute error was 4.7 [4.4, 4.9] points of balanced accuracy at best and 8.6 [8.4, 8.9] at worst.
- Adding label-free information from the untagged plants (how confident the classifier is on them) gave no consistent improvement.

Balanced accuracy hides the split between the two errors, so a good score does not rule out a high crop-kill rate.

I changed this experiment after its first run (seed 303), adding the tag-count control and the untagged-plant version. The numbers above come from a rerun on a fresh seed (909), with the scores fixed beforehand. The conclusions did not change.

![Readiness vs actual, class average](results/figures/readiness_vs_actual_prototype.png)

### 5. Bonus: spotting a weed species nobody tagged

Each trial tags 5 crop plants and 3 plants of every other species except one weed. Untagged plants far from every tag are flagged, and flagged plants that sit close together form an "unknown group".

![Missing-weed detector](results/figures/novelty_by_species.png)

This did not work:

- It raised an alert in all 60 control trials, where no species was left out.
- It caught only a small part of the left-out species: 13.1% [11.3%, 14.9%] with maize as the crop, 11.9% [10.0%, 13.9%] with wheat and 12.5% [10.5%, 14.5%] with sugar beet. It also wrongly grouped about 5% of plants from tagged species.
- Distance to the nearest tag barely separated the left-out species from the rest: AUROC 0.64 [0.62, 0.65], 0.63 [0.61, 0.65] and 0.64 [0.62, 0.66], where 0.5 is chance. Small-flowered cranesbill was the easiest to spot (0.83 [0.82, 0.85]); common chickweed was slightly worse than chance (0.46 [0.45, 0.47]).
- With 10 tags per species instead of 3, AUROC rose only to 0.68 [0.66, 0.70] for maize and wheat and 0.68 [0.66, 0.69] for sugar beet.

One possible reason is that plants of one species look very different at different growth stages. I could not test that, because the dataset copy has no growth-stage labels.

## Demo

A tap-to-tag page built for a tablet. The screenshot and videos are at the top of this page.

To run it yourself, start the server, then open http://127.0.0.1:8765.

```bash
uv run python -m plant_label_qa.server
```

- **Tag:** pick Crop, Weed or Erase on the left (or press C, W, E), then tap plants. A tagged plant gets a frame and a label. Tags survive a page reload.
- **Before you run:** the panel on the right updates after every tap: tag counts, an estimate of balanced accuracy, tags worth a second look, and the plants to tag next.
- **Show what the machine would do:** marks every untagged plant as "Keep" or "Weed". This uses no answer key, so it would work in a real field.
- **Answer key (demo only):** the actual crop-kill and weed-miss for your tags, which only a labelled dataset can show.
- **How reliable are these checks?** states what the experiments above found about each check.

The page is plain HTML, CSS and JavaScript in `web/`, served by a small Python server that reuses the same check code as the experiments. It listens on this computer only; add `--host 0.0.0.0` to open it from a tablet on the same network.

An earlier Streamlit version of the demo is still in the repo:

```bash
uv run streamlit run app/streamlit_app.py
```

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Everything runs on a laptop CPU or Apple MPS.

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
uv run python scripts/run_cutoff.py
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
- **No cut-off a farmer could set.** A plant is called crop when it is more similar to the crop tags than the weed tags, and the mix of crop and weed tags shifts where that cut-off falls. The cut-off test in section 2 shows this does not explain the tag-next result, but it chose its cut-offs with true species labels. I did not build a way to set the cut-off from the tags alone.
- **Thresholds are tuned to this dataset.** The look-alike threshold is set per crop from calibration trials on the same images (with different seeds), and the readiness score is tested across only three crops.
- **Dataset source.** The official download was unreachable, so the images come from a third-party copy whose image count matches V2. I could not compare it file by file with the original.
- **The demo is untested with real users.**

## License and citation

The code is released under the [MIT License](LICENSE).

The dataset images are licensed CC BY-SA 4.0, and so are the demo screenshot and videos in `docs/`, which show them. Any use requires citing:

> T. M. Giselsson, M. Dyrmann, R. N. Jørgensen, P. K. Jensen, H. S. Midtiby. *A Public Image Database for Benchmark of Plant Seedling Classification Algorithms.* arXiv:1711.05458, 2017.

DINOv2 (`facebook/dinov2-small`) is released under Apache 2.0.

## Repo layout

```
src/plant_label_qa/   library: embedding, classifiers, metrics, the checks, demo logic
scripts/              one script per experiment; each writes to results/
web/                  demo page (HTML, CSS, JavaScript)
app/                  earlier Streamlit version of the demo
tests/                tests on synthetic embeddings (no dataset needed)
docs/                 demo screenshot, videos and narration audio
results/              tables, per-trial data, figures, RESULTS.md
data/                 images and embeddings (not committed)
```
