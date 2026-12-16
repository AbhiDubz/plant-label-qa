"""Tap-to-tag demo: tag a few plants, see what the checks say before the machine runs.

Run: uv run streamlit run app/streamlit_app.py
Needs the dataset images and the embeddings file (see README).
Colours and radius come from .streamlit/config.toml.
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

st.set_page_config(page_title="Tag check", page_icon=":material/psychiatry:", layout="wide")

THUMB = 320
PER_ROW = 4          # large thumbnails: judging the plant is the task
PER_PAGE = 16
RULE_NAMES = {"nearest": "Nearest tag", "prototype": "Class average"}
TAG_LABEL = {True: "Crop", False: "Weed"}

# Small layout fixes the theme file cannot express.
st.html("""
<style>
  .block-container { padding-top: 4rem; max-width: 1180px; }
  [data-testid="stImage"] img { border-radius: 10px; }
  /* Thumbnails do not need the hover "fullscreen" button. */
  [data-testid="stFullScreenFrame"]:has([data-testid="stImage"]) [data-testid="stElementToolbar"] {
    display: none;
  }
  /* The Crop / Weed control. Every segmented control in this app is [Crop | Weed], so the
     first option is Crop (green) and the last is Weed (gold). The chosen option is solid,
     bold and gets a check mark, so the tag never depends on colour alone. */
  button[data-variant="segmented_control"] { min-height: 44px; font-weight: 500; }
  button[data-variant="segmented_control"][aria-checked="true"] {
    background: #15803D !important; border-color: #15803D !important;
    color: #FFFFFF !important; font-weight: 700;
  }
  button[data-variant="segmented_control"][aria-checked="true"]:last-child {
    background: #A16207 !important; border-color: #A16207 !important;
  }
  button[data-variant="segmented_control"][aria-checked="true"] * { color: #FFFFFF !important; }
  button[data-variant="segmented_control"][aria-checked="true"]::before {
    content: "✓"; margin-right: 6px;
  }
  button[data-variant="segmented_control"]:focus-visible {
    outline: 3px solid #14532D; outline-offset: 2px;
  }
</style>
""")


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


def on_tag(i: int, widget_key: str) -> None:
    """The Crop / Weed control under a plant changed. Tapping the active choice untags."""
    choice = ss[widget_key]
    if choice is None:
        ss.tags.pop(int(i), None)
    else:
        ss.tags[int(i)] = choice == "Crop"


def remove_tag(i: int) -> None:
    ss.tags.pop(int(i), None)


def reset() -> None:
    ss.tags, ss.page = {}, 0


def turn_page(step: int) -> None:
    ss.page += step


def image_of(i: int) -> Image.Image:
    return thumb(str(image_root / paths[i]))


def note(text: str) -> None:
    """Secondary text at full contrast (captions are too faint for content that matters)."""
    st.markdown(f":small[{text}]")


def finding(text: str) -> None:
    note(f":material/science: **What the tests found:** {text}")


def plant_card(i: int, key: str, caption: str | None = None) -> None:
    """One plant with a Crop / Weed control. The control shows the current tag."""
    st.image(image_of(i), width="stretch")
    widget_key = f"{key}-tag-{i}"
    ss[widget_key] = TAG_LABEL.get(ss.tags.get(int(i)))  # keep every copy of a plant in sync
    st.segmented_control("Tag this plant", ["Crop", "Weed"], key=widget_key,
                         label_visibility="collapsed", on_change=on_tag, args=(i, widget_key),
                         width="stretch")
    if caption:
        note(caption)


def grid(indices, key: str, captions=None, per_row: int = PER_ROW) -> None:
    for start in range(0, len(indices), per_row):
        cols = st.columns(per_row)
        for j, i in enumerate(indices[start:start + per_row]):
            with cols[j]:
                plant_card(int(i), key, captions[start + j] if captions else None)


# ---------------------------------------------------------------- header
title_col, crop_col = st.columns([3, 2], vertical_alignment="bottom")
with crop_col:
    crop = st.selectbox("Crop in this field", CROPS, on_change=reset,
                        help="Every other species counts as a weed. Changing this clears your tags.")
with title_col:
    st.title("Tag check")
st.write(f"Tap a few plants as **{crop}** or **weed**. The checks tell you how good the tags are "
         "before the machine runs.")

with st.sidebar:
    st.header("Settings")
    rule = st.radio("Classify plants by", list(RULE_NAMES), format_func=RULE_NAMES.get,
                    help="Nearest tag: each plant takes the label of its most similar tag. "
                         "Class average: compare with the average crop tag and average weed tag.")
    field_size = st.select_slider("Plants in the field", [300, 600, 1200, len(species)], value=600,
                                  on_change=reset)
    seed = st.number_input("Field seed", 0, 9999, 7, on_change=reset,
                           help="Picks which plants are in the field.")
    st.button("Clear all tags", icon=":material/delete:", on_click=reset, width="stretch")
    st.divider()
    note("Images: Plant Seedlings Dataset (Aarhus University), CC BY-SA 4.0.")

y = crop_labels(species, crop)
rng = np.random.default_rng(int(seed))
field_idx = np.sort(rng.choice(len(species), size=field_size, replace=False))
browse_order = rng.permutation(field_idx)

a = assess(E, field_idx, ss.tags, rule, crop=crop,
           readiness_model=load_readiness_model(rule),
           thresholds=load_lookalike_thresholds())
n_warnings = len(a.lookalikes) + len(a.suspicious_tags)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Crop tags", a.n_crop, border=True)
m2.metric("Weed tags", a.n_weed, border=True)
m3.metric("Balanced accuracy (est.)", "n/a" if a.readiness is None else f"{a.readiness:.0%}", border=True,
          help="The average of crop kept and weeds caught, estimated from the tags alone. It can "
               "hide a high crop-kill rate. In our tests it was "
               "off by about 5 to 9 points on average, and for the nearest-tag classifier it was "
               "no better than counting tags.")
m4.metric("Warnings", n_warnings, border=True, help="Look-alike tag pairs plus tags that "
                                                    "disagree with the others. See the Checks tab.")

if not ss.tags:
    st.info("**Start here.** Tap **Crop** under two or three crop plants and **Weed** under a "
            "few weeds. Then open **Checks** to see what the tags are missing.",
            icon=":material/touch_app:")
if ss.tags and a.advice:
    # One message at a time: a lopsided tag mix matters more than a "tag more" hint.
    mix = [line for line in a.advice if line.startswith("You have")]
    if mix:
        st.warning(mix[0], icon=":material/balance:")
    else:
        st.info(a.advice[0], icon=":material/touch_app:")

tab_tag, tab_next, tab_checks, tab_tags, tab_truth = st.tabs([
    ":material/touch_app: Tag plants",
    ":material/target: Suggested next",
    f":material/fact_check: Checks ({n_warnings})",
    f":material/sell: My tags ({len(ss.tags)})",
    ":material/visibility: Reveal truth",
])

# ---------------------------------------------------------------- tag plants
with tab_tag:
    pages = int(np.ceil(len(browse_order) / PER_PAGE))
    first, last = ss.page * PER_PAGE + 1, min((ss.page + 1) * PER_PAGE, len(browse_order))
    nav_l, nav_mid, nav_r = st.columns([1, 2, 1], vertical_alignment="center")
    nav_l.button("Previous", icon=":material/chevron_left:", disabled=ss.page == 0,
                 on_click=turn_page, args=(-1,), width="stretch")
    nav_mid.markdown(f"<div style='text-align:center'>Plants <b>{first} to {last}</b> of "
                     f"{len(browse_order)}, in random order</div>", unsafe_allow_html=True)
    nav_r.button("Next", icon=":material/chevron_right:", icon_position="right",
                 disabled=ss.page >= pages - 1, on_click=turn_page, args=(1,), width="stretch")
    grid(browse_order[first - 1:last], "browse")

# ---------------------------------------------------------------- suggested next
with tab_next:
    if not a.ready:
        st.info("Tag at least one crop plant and one weed to get suggestions.",
                icon=":material/touch_app:")
    else:
        st.subheader("Plants the classifier is least sure about")
        st.write("Tagging these fixes mistakes near the crop/weed boundary.")
        finding("these suggestions are almost always weeds. They lower weed-miss, but a tag set "
                "that fills up with weeds kills more crop. Keep adding crop tags from the "
                "Tag plants tab as well.")
        order = np.argsort(np.abs(a.margin), kind="stable")[:len(a.suggestions)]
        caps = [f"Leans **{'crop' if a.margin[o] > 0 else 'weed'}** by {abs(a.margin[o]):.3f}"
                for o in order]
        grid(a.suggestions, "next", caps)

# ---------------------------------------------------------------- checks
with tab_checks:
    st.subheader("Look-alike tags")
    if a.lookalike_threshold is None:
        st.info("Tag at least one crop plant and one weed to run this check.",
                icon=":material/touch_app:")
    elif not a.lookalikes:
        st.success(f"No crop tag and weed tag are closer than the warning level "
                   f"(similarity {a.lookalike_threshold:.2f}).", icon=":material/check_circle:")
    else:
        n = len(a.lookalikes)
        st.warning(f"{n} crop/weed tag pair{' looks' if n == 1 else 's look'} alike (similarity "
                   f"above {a.lookalike_threshold:.2f}). Check that neither was tapped by mistake.",
                   icon=":material/warning:")
        finding("when every tag is correct, look-alike pairs did not make results clearly worse. "
                "Their value is catching a mis-tap, mainly a crop plant tagged as weed.")
        for c, w, s in a.lookalikes[:4]:
            with st.container(border=True):
                img_c, img_w, info = st.columns([1, 1, 2], vertical_alignment="center")
                with img_c:
                    st.image(image_of(c), width="stretch")
                    st.badge("Tagged crop", icon=":material/grass:", color="green")
                with img_w:
                    st.image(image_of(w), width="stretch")
                    st.badge("Tagged weed", icon=":material/block:", color="orange")
                with info:
                    st.metric("Similarity", f"{s:.3f}")
                    st.button("Remove the crop tag", key=f"la-c-{c}-{w}", on_click=remove_tag,
                              args=(c,), width="stretch")
                    st.button("Remove the weed tag", key=f"la-w-{c}-{w}", on_click=remove_tag,
                              args=(w,), width="stretch")

    st.subheader("Tags that disagree with the others")
    if a.n_crop < 2 or a.n_weed < 2:
        st.info("Needs at least 2 crop tags and 2 weed tags.", icon=":material/touch_app:")
    elif not a.suspicious_tags:
        st.success("Every tag would be labelled the same way by the other tags.",
                   icon=":material/check_circle:")
    else:
        n = len(a.suspicious_tags)
        st.warning(f"{n} tag{'' if n == 1 else 's'} would be labelled the other way by the rest "
                   "of your tags. Either a mis-tap, or a plant type you have tagged only once.",
                   icon=":material/warning:")
        finding("with the nearest-tag classifier this catches most mis-taps, but 19% to 39% of "
                "correct tags also trip it. Treat it as a prompt to look, not a verdict.")
        cols = st.columns(PER_ROW)
        for j, (i, _) in enumerate(a.suspicious_tags[:PER_ROW]):
            with cols[j]:
                st.image(image_of(i), width="stretch")
                is_crop = ss.tags[i]
                st.badge(f"Tagged {'crop' if is_crop else 'weed'}",
                         icon=":material/grass:" if is_crop else ":material/block:",
                         color="green" if is_crop else "orange")
                st.button("Remove tag", key=f"sus-{i}", icon=":material/delete:",
                          on_click=remove_tag, args=(i,), width="stretch")

    st.subheader("Plants unlike any tag")
    st.badge("Experimental", icon=":material/science:", color="gray")
    if not a.unknown_groups:
        st.info("No group found yet. Needs at least 2 tags per class and 6 tags in total.",
                icon=":material/touch_app:")
    else:
        g = a.unknown_groups[0]
        st.info(f"{sum(len(x) for x in a.unknown_groups)} untagged plants are unlike every tag. "
                f"The largest group has {len(g)} plants. Is this a weed you have not tagged?",
                icon=":material/help:")
        finding("this check is weak. It raised a group in all 60 test runs where every species "
                "had been tagged, and caught only about 12% to 13% of a truly forgotten species.")
        grid(g[:PER_ROW], "unk")

# ---------------------------------------------------------------- my tags
with tab_tags:
    if not ss.tags:
        st.info("No tags yet. Tag plants from the first tab.", icon=":material/touch_app:")
    for label, want, color, icon in (("Crop tags", True, "green", ":material/grass:"),
                                     ("Weed tags", False, "orange", ":material/block:")):
        idx = [i for i, v in ss.tags.items() if v is want]
        if idx:
            st.subheader(label)
            st.badge(f"{len(idx)} tagged", icon=icon, color=color)
            for start in range(0, len(idx), 5):
                cols = st.columns(5)
                for j, i in enumerate(idx[start:start + 5]):
                    with cols[j]:
                        st.image(image_of(i), width="stretch")
                        st.button("Remove", key=f"rm-{i}", on_click=remove_tag, args=(i,),
                                  width="stretch")

# ---------------------------------------------------------------- truth
with tab_truth:
    st.write("Only possible in this demo, because the dataset knows every plant's species. "
             "In a real field there is no answer key, which is why the checks exist.")
    errs = true_errors(a, y)
    if errs is None:
        st.info("Tag at least one crop plant and one weed first.", icon=":material/touch_app:")
    elif st.toggle("Show what would actually happen in this field"):
        ck, wm = errs
        n_crop_left, n_weed_left = int(y[a.untagged].sum()), int((~y[a.untagged]).sum())
        c1, c2 = st.columns(2)
        c1.metric("Crop-kill rate", f"{ck:.1%}", border=True,
                  help="Crop treated as weed. This is the costly error.")
        c2.metric("Weed-miss rate", f"{wm:.1%}", border=True, help="Weed treated as crop.")
        note(f"{round(ck * n_crop_left)} of {n_crop_left} untagged crop plants would be treated "
             f"as weed, and {round(wm * n_weed_left)} of {n_weed_left} untagged weeds would be "
             "left standing.")
        pred = a.margin > 0
        table = (pd.DataFrame({"species": species[a.untagged], "treated as crop": pred})
                 .groupby("species")["treated as crop"].agg(["size", "mean"])
                 .rename(columns={"size": "Untagged plants", "mean": "Share treated as crop"}))
        table["Share treated as crop"] *= 100  # shown as whole percentages
        table["Your tags"] = (pd.Series(species[list(ss.tags)]).value_counts()
                              .reindex(table.index).fillna(0).astype(int))
        table.index = [f"{s} (the crop)" if s == crop else s for s in table.index]
        table.index.name = "Species"
        st.dataframe(
            table.sort_values("Untagged plants", ascending=False), width="stretch",
            column_config={"Share treated as crop": st.column_config.ProgressColumn(
                "Share treated as crop", format="%.0f%%", min_value=0, max_value=100)})
