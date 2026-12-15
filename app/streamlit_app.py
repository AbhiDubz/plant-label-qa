"""Tap-to-tag demo: tag a few plants, see what the checks say before the machine runs.

Run: uv run streamlit run app/streamlit_app.py
Needs the dataset images and the embeddings file (see README).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from plant_label_qa.config import CROPS, RAW_DIR
from plant_label_qa.data import find_species_root
from plant_label_qa.demo import (assess, load_lookalike_thresholds, load_readiness_model,
                                 true_errors)
from plant_label_qa.embed import load_embeddings
from plant_label_qa.experiments import DEFAULT_EMBEDDINGS
from plant_label_qa.fewshot import crop_labels

st.set_page_config(page_title="Tag check", layout="wide")
THUMB = 220
RULE_NAMES = {"nearest": "Nearest tag", "prototype": "Class average"}


@st.cache_resource
def load():
    emb = load_embeddings(DEFAULT_EMBEDDINGS)
    return emb, find_species_root(RAW_DIR)


@st.cache_data(max_entries=4000, show_spinner=False)
def thumb(path: str) -> Image.Image:
    """A square thumbnail, so the grid lines up (the plant crops are near-square already)."""
    with Image.open(path) as im:
        return im.convert("RGB").resize((THUMB, THUMB), Image.Resampling.BILINEAR)


if not DEFAULT_EMBEDDINGS.exists() or not RAW_DIR.exists():
    st.error("Dataset or embeddings not found. Follow the Data and Run steps in README.md first.")
    st.stop()
emb, image_root = load()
E, species, paths = emb.emb, emb.species, emb.paths

# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("tags", {})        # plant index -> True (crop) / False (weed)
ss.setdefault("page", 0)


def set_tag(i: int, is_crop: bool) -> None:
    ss.tags[int(i)] = is_crop


def remove_tag(i: int) -> None:
    ss.tags.pop(int(i), None)


def reset() -> None:
    ss.tags, ss.page = {}, 0


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Field setup")
    crop = st.selectbox("Crop in this field", CROPS, on_change=reset)
    rule = st.radio("Classify plants by", list(RULE_NAMES), format_func=RULE_NAMES.get,
                    help="Nearest tag: each plant takes the label of its most similar tag. "
                         "Class average: compare with the average crop tag and average weed tag.")
    field_size = st.select_slider("Plants in the field", [300, 600, 1200, len(species)], value=600,
                                  on_change=reset)
    seed = st.number_input("Field seed", 0, 9999, 7, on_change=reset)
    st.button("Clear all tags", on_click=reset, width="stretch")
    st.caption("Images: Plant Seedlings Dataset (Aarhus University), CC BY-SA 4.0.")

y = crop_labels(species, crop)
rng = np.random.default_rng(int(seed))
field_idx = np.sort(rng.choice(len(species), size=field_size, replace=False))
browse_order = rng.permutation(field_idx)

a = assess(E, field_idx, ss.tags, rule, crop=crop,
           readiness_model=load_readiness_model(rule),
           thresholds=load_lookalike_thresholds())


def plant_card(i: int, key: str, caption: str | None = None) -> None:
    """One plant with Crop / Weed buttons under it."""
    st.image(thumb(str(image_root / paths[i])), width="stretch")
    if caption:
        st.caption(caption)
    tagged = ss.tags.get(int(i))
    # Stacked, not side by side: two buttons do not fit under a narrow thumbnail.
    st.button("Crop", key=f"{key}-c-{i}", on_click=set_tag, args=(i, True), width="stretch",
              type="primary" if tagged is True else "secondary")
    st.button("Weed", key=f"{key}-w-{i}", on_click=set_tag, args=(i, False), width="stretch",
              type="primary" if tagged is False else "secondary")


def grid(indices, key: str, captions=None, per_row: int = 6) -> None:
    for start in range(0, len(indices), per_row):
        cols = st.columns(per_row)
        for j, i in enumerate(indices[start:start + per_row]):
            with cols[j]:
                plant_card(int(i), key, captions[start + j] if captions else None)


# ---------------------------------------------------------------- header
st.title("Tag check")
st.write(f"Tag a few plants as **{crop}** (crop) or **weed**. The checks below tell you how "
         "good the tags are before the machine runs.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Crop tags", a.n_crop)
m2.metric("Weed tags", a.n_weed)
m3.metric("Readiness (estimate)", "n/a" if a.readiness is None else f"{a.readiness:.0%}",
          help="Predicted balanced accuracy, from the tags alone. In our tests this estimate was "
               "off by about 5 to 9 points on average, and for the nearest-tag classifier it was "
               "no better than counting tags.")
m4.metric("Warnings", len(a.lookalikes) + len(a.suspicious_tags))
for line in a.advice:
    st.info(line)

tab_tag, tab_next, tab_checks, tab_tags, tab_truth = st.tabs(
    ["Tag plants", "Suggested next", "Checks", f"My tags ({len(ss.tags)})", "Reveal truth"])

# ---------------------------------------------------------------- tag plants
with tab_tag:
    per_page = 18
    pages = int(np.ceil(len(browse_order) / per_page))
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("Previous plants", disabled=ss.page == 0, width="stretch"):
        ss.page -= 1
        st.rerun()
    if c2.button("More plants", disabled=ss.page >= pages - 1, width="stretch"):
        ss.page += 1
        st.rerun()
    st.caption(f"Plants {ss.page * per_page + 1} to {min((ss.page + 1) * per_page, len(browse_order))} "
               f"of {len(browse_order)} in this field, in random order.")
    grid(browse_order[ss.page * per_page:(ss.page + 1) * per_page], "browse")

# ---------------------------------------------------------------- suggested next
with tab_next:
    if not a.ready:
        st.write("Tag at least one crop plant and one weed first.")
    else:
        st.write("These are the untagged plants the classifier is **least sure** about. "
                 "Tagging them fixes mistakes near the crop/weed boundary.")
        st.caption("What our tests found: these suggestions are almost always weeds. They lower "
                   "weed-miss, but a tag set that fills up with weeds kills more crop. Keep adding "
                   "crop tags from the Tag plants tab as well.")
        order = np.argsort(np.abs(a.margin), kind="stable")[:len(a.suggestions)]
        caps = [f"leaning {'crop' if a.margin[o] > 0 else 'weed'} by {abs(a.margin[o]):.3f}"
                for o in order]
        grid(a.suggestions, "next", caps, per_row=4)

# ---------------------------------------------------------------- checks
with tab_checks:
    st.subheader("Look-alike tags")
    if a.lookalike_threshold is None:
        st.write("Tag at least one crop plant and one weed first.")
    elif not a.lookalikes:
        st.success(f"No crop tag and weed tag are closer than the warning level "
                   f"(similarity {a.lookalike_threshold:.2f}).")
    else:
        n = len(a.lookalikes)
        st.warning(f"{n} crop/weed tag pair{' looks' if n == 1 else 's look'} alike (similarity "
                   f"above {a.lookalike_threshold:.2f}). Check that neither was tapped by mistake.")
        st.caption("What our tests found: when every tag is correct, look-alike pairs did not make "
                   "results clearly worse. Their value is catching a mis-tap, mainly a crop "
                   "plant tagged as weed.")
        for c, w, s in a.lookalikes[:4]:
            cols = st.columns([1, 1, 3])
            cols[0].image(thumb(str(image_root / paths[c])), caption="tagged crop")
            cols[1].image(thumb(str(image_root / paths[w])), caption="tagged weed")
            with cols[2]:
                st.write(f"Similarity **{s:.3f}**")
                st.button("Remove the crop tag", key=f"la-c-{c}-{w}", on_click=remove_tag, args=(c,))
                st.button("Remove the weed tag", key=f"la-w-{c}-{w}", on_click=remove_tag, args=(w,))

    st.subheader("Tags that disagree with the others")
    if a.n_crop < 2 or a.n_weed < 2:
        st.write("Needs at least 2 crop tags and 2 weed tags.")
    elif not a.suspicious_tags:
        st.success("Every tag would be labelled the same way by the other tags.")
    else:
        n = len(a.suspicious_tags)
        st.warning(f"{n} tag{'' if n == 1 else 's'} would be labelled the other way by the rest "
                   "of your tags. Either a mis-tap, or a plant type you have tagged only once.")
        st.caption("What our tests found (nearest-tag classifier): this catches most mis-taps, but "
                   "19% to 39% of correct tags also trip it, so treat it as a prompt to look, "
                   "not a verdict.")
        cols = st.columns(6)
        for j, (i, m) in enumerate(a.suspicious_tags[:6]):
            with cols[j]:
                st.image(thumb(str(image_root / paths[i])),
                         caption=f"tagged {'crop' if ss.tags[i] else 'weed'}")
                st.button("Remove tag", key=f"sus-{i}", on_click=remove_tag, args=(i,))

    st.subheader("Plants unlike any tag (experimental)")
    if not a.unknown_groups:
        st.write("No group found yet. Needs at least 2 tags per class and 6 tags in total.")
    else:
        g = a.unknown_groups[0]
        st.info(f"{sum(len(x) for x in a.unknown_groups)} untagged plants are unlike every tag. "
                f"The largest group has {len(g)} plants. Is this a weed you have not tagged?")
        st.caption("What our tests found: this check is weak. It raised a group in every trial, "
                   "even when every species had been tagged, and caught only about 12% to 13% of "
                   "a truly forgotten species.")
        grid(g[:6], "unk")

# ---------------------------------------------------------------- my tags
with tab_tags:
    if not ss.tags:
        st.write("No tags yet.")
    for label, want in (("Crop tags", True), ("Weed tags", False)):
        idx = [i for i, v in ss.tags.items() if v is want]
        if idx:
            st.subheader(f"{label} ({len(idx)})")
            for start in range(0, len(idx), 8):
                cols = st.columns(8)
                for j, i in enumerate(idx[start:start + 8]):
                    with cols[j]:
                        st.image(thumb(str(image_root / paths[i])), width="stretch")
                        st.button("Remove", key=f"rm-{i}", on_click=remove_tag, args=(i,))

# ---------------------------------------------------------------- truth
with tab_truth:
    st.write("Only possible in this demo, because the dataset knows every plant's species. "
             "In a real field there is no answer key, which is why the checks exist.")
    errs = true_errors(a, y)
    if errs is None:
        st.write("Tag at least one crop plant and one weed first.")
    elif st.toggle("Show what would actually happen in this field"):
        ck, wm = errs
        n_crop_left, n_weed_left = int(y[a.untagged].sum()), int((~y[a.untagged]).sum())
        c1, c2 = st.columns(2)
        c1.metric("Crop-kill rate (crop treated as weed)", f"{ck:.1%}",
                  help=f"{round(ck * n_crop_left)} of {n_crop_left} untagged crop plants")
        c2.metric("Weed-miss rate (weed treated as crop)", f"{wm:.1%}",
                  help=f"{round(wm * n_weed_left)} of {n_weed_left} untagged weeds")
        pred = a.margin > 0
        table = (pd.DataFrame({"species": species[a.untagged], "treated as crop": pred})
                 .groupby("species")["treated as crop"].agg(["size", "mean"])
                 .rename(columns={"size": "untagged plants", "mean": "share treated as crop"}))
        table["tags"] = pd.Series(species[list(ss.tags)]).value_counts().reindex(table.index).fillna(0).astype(int)
        table["share treated as crop"] = table["share treated as crop"].map("{:.0%}".format)
        st.dataframe(table.sort_values("untagged plants", ascending=False), width="stretch")
