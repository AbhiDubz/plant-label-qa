"""Tests on synthetic embeddings: tight, well-separated clusters on the unit sphere."""

import numpy as np
import pytest

from plant_label_qa.checks.cutoff import (cutoff_for_balanced, cutoff_for_crop_kill, rates_at,
                                          tradeoff)
from plant_label_qa.checks.lookalike import lookalike_pairs, max_cross_similarity
from plant_label_qa.checks.novelty import find_unknown_groups, novelty_scores
from plant_label_qa.checks.readiness import loo_margins, readiness_features
from plant_label_qa.checks.suggest import ARMS, run_tagging_trial, suggest_next
from plant_label_qa.fewshot import RULES, crop_labels, margins, sample_tags
from plant_label_qa.metrics import auroc, diff_ci, error_rates, mean_ci, spearman_ci


def make_clusters(rng, n_per=60, d=16, n_species=4, noise=0.15):
    centres = np.linalg.qr(rng.normal(size=(d, d)))[0][:n_species]
    E = np.concatenate([c + noise * rng.normal(size=(n_per, d)) / np.sqrt(d) for c in centres])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    species = np.repeat([f"s{i}" for i in range(n_species)], n_per)
    return E.astype(np.float32), species


@pytest.fixture()
def data():
    return make_clusters(np.random.default_rng(0))


def test_error_rates_definitions():
    y = np.array([True, True, True, True, False, False])
    pred = np.array([True, False, False, False, True, False])
    assert error_rates(pred, y) == (0.75, 0.5)


@pytest.mark.parametrize("rule", RULES)
def test_classifier_separates_easy_clusters(data, rule):
    E, species = data
    y = crop_labels(species, "s0")
    rng = np.random.default_rng(1)
    idx, tag_y = sample_tags(rng, y, 3, 9)
    assert tag_y.sum() == 3 and len(set(idx)) == 12
    m = margins(E, E[idx], tag_y, rule)
    crop_kill, weed_miss = error_rates(m > 0, y)
    # One averaged weed prototype can lose a weed species with few tags; nearest cannot.
    assert crop_kill == 0.0 and weed_miss <= (0.0 if rule == "nearest" else 0.05)


def test_sample_tags_respects_candidates(data):
    E, species = data
    y = crop_labels(species, "s0")
    cand = np.arange(0, len(y), 2)
    idx, _ = sample_tags(np.random.default_rng(0), y, 2, 2, candidates=cand)
    assert set(idx) <= set(cand)


def test_lookalike_flags_a_planted_near_duplicate(data):
    E, species = data
    y = crop_labels(species, "s0")
    idx, tag_y = sample_tags(np.random.default_rng(2), y, 3, 3)
    E_tags = E[idx].copy()
    assert max_cross_similarity(E_tags, tag_y) < 0.5
    E_tags[4] = E_tags[1]  # a weed tag identical to a crop tag
    assert max_cross_similarity(E_tags, tag_y) == pytest.approx(1.0, abs=1e-5)
    pairs = lookalike_pairs(E_tags, tag_y, threshold=0.9)
    assert pairs[0][:2] == (1, 4) and pairs[0][2] == pytest.approx(1.0, abs=1e-5)
    assert {w for _, w, _ in pairs} == {4}  # only the planted weed tag is involved


def test_suggest_next_picks_the_most_ambiguous_plant(data):
    E, species = data
    y = crop_labels(species, "s0")
    idx, tag_y = sample_tags(np.random.default_rng(3), y, 3, 9)
    ambiguous = E[idx[0]] + E[idx[5]]
    E2 = np.vstack([E, ambiguous / np.linalg.norm(ambiguous)])
    cand = np.setdiff1d(np.arange(len(E2)), idx)
    assert suggest_next(E2, idx, tag_y, cand, "nearest")[0] == len(E2) - 1


@pytest.mark.parametrize("rule", RULES)
def test_tagging_trial_shapes_and_shared_start(data, rule):
    E, species = data
    y = crop_labels(species, "s0")
    out, depth = run_tagging_trial(E, y, np.random.default_rng(4), rule, start_k=2, rounds=5)
    assert set(out) == set(ARMS) and depth.shape == (5,) and (depth >= 1).all()
    for arm in ARMS:
        assert out[arm].shape == (6, 3)
        assert ((0 <= out[arm]) & (out[arm] <= 1)).all()
    # every arm starts from the same tags, so round 0 is identical
    for arm in ARMS:
        np.testing.assert_array_equal(out["suggested"][0], out[arm][0])


def test_loo_margins_sign_and_requirements(data):
    E, species = data
    y = crop_labels(species, "s0")
    idx, tag_y = sample_tags(np.random.default_rng(5), y, 3, 6)
    assert (loo_margins(E[idx], tag_y, "nearest") > 0).all()
    f = readiness_features(E[idx], tag_y, "prototype")
    assert f["loo_accuracy"] == 1.0 and f["loo_margin_min"] > 0
    flipped = tag_y.copy()
    flipped[0] = False  # a crop plant tagged as weed is caught by leave-one-out
    assert loo_margins(E[idx], flipped, "nearest")[0] < 0
    with pytest.raises(ValueError):
        loo_margins(E[idx[:4]], tag_y[:4], "nearest")  # only 1 weed tag


def test_unknown_group_recovers_an_untagged_species(data):
    E, species = data
    rng = np.random.default_rng(6)
    known = np.flatnonzero(species != "s3")
    tags = rng.choice(known, 30, replace=False)
    query = np.setdiff1d(np.arange(len(E)), tags)
    res = find_unknown_groups(E[query], E[tags], min_size=10)
    assert len(res.groups) == 1
    group_species = species[query[res.groups[0]]]
    assert (group_species == "s3").all() and len(group_species) >= 55  # of 60
    assert novelty_scores(E[tags], E[tags]).max() < 1e-5


def test_no_unknown_group_when_every_species_is_tagged(data):
    E, species = data
    tags = np.random.default_rng(7).choice(len(E), 60, replace=False)
    query = np.setdiff1d(np.arange(len(E)), tags)
    assert find_unknown_groups(E[query], E[tags], min_size=10).groups == []


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.1
    m = rng.normal(size=300) + y
    assert auroc(m, y) == pytest.approx(roc_auc_score(y, m))
    assert auroc(y.astype(float), y) == 1.0


def test_interval_helpers():
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 1.0, 400)
    m, lo, hi = mean_ci(x, rng)
    assert lo < m < hi and lo < 1.0 < hi
    d, dlo, dhi = diff_ci(x + 1, x, rng)
    assert d == pytest.approx(1.0) and dlo > 0.5
    rho, rlo, rhi = spearman_ci(x, 2 * x + rng.normal(0, 0.1, 400), rng, n_boot=200)
    assert rho > 0.95 and rlo <= rho <= rhi


def test_demo_assessment_end_to_end(data):
    from plant_label_qa.demo import assess, predict_readiness, true_errors
    E, species = data
    y = crop_labels(species, "s0")
    field_idx = np.arange(len(E))
    assert not assess(E, field_idx, {0: True}, "nearest").ready

    rng = np.random.default_rng(8)
    idx, tag_y = sample_tags(rng, y, 3, 6)
    tags = {int(i): bool(v) for i, v in zip(idx, tag_y)}
    model = {"features": ["loo_margin_mean", "log2_k"], "coef": [0.5, 0.01], "intercept": 0.6}
    a = assess(E, field_idx, tags, "nearest", readiness_model=model)
    assert a.ready and len(a.untagged) == len(E) - 9 and len(a.suggestions) == 8
    assert not set(a.suggestions) & set(tags)
    assert 0 <= a.readiness <= 1 and a.suspicious_tags == []
    assert true_errors(a, y) == (0.0, 0.0)
    assert predict_readiness(model, {"loo_margin_mean": 10.0}, 4) == 1.0  # clipped

    tags[int(idx[0])] = False  # mis-tap: a crop tagged as weed shows up as suspicious
    a = assess(E, field_idx, tags, "nearest")
    assert a.suspicious_tags and a.suspicious_tags[0][0] == int(idx[0])
    assert any("more crop" in s for s in a.advice)


def test_web_request_validation():
    from plant_label_qa.webapi import parse_request
    ok = parse_request({"crop": "Maize", "tags": {"3": "crop", "9": "weed"}}, n_total=100)
    assert ok.tags == {3: True, 9: False} and ok.rule == "nearest" and ok.size == 600
    for bad in ({"crop": "Rice"}, {"crop": "Maize", "rule": "magic"},
                {"crop": "Maize", "size": 601}, {"crop": "Maize", "seed": -1},
                {"crop": "Maize", "tags": {"100": "crop"}}, {"crop": "Maize", "tags": {"1": "tree"}},
                {"crop": "Maize", "tags": {"x": "crop"}}, {"crop": "Maize", "tags": [1, 2]}):
        with pytest.raises(ValueError):
            parse_request(bad, n_total=100)


def test_web_payloads(data, monkeypatch):
    from plant_label_qa import webapi
    E, species = data
    species = np.where(species == "s0", "Maize", species)
    y = crop_labels(species, "Maize")
    monkeypatch.setattr(webapi, "FIELD_SIZES", (120,))
    req0 = webapi.parse_request({"crop": "Maize", "size": 120, "tags": {}}, len(E))
    empty = webapi.assess_payload(E, req0, None, None)
    assert not empty["ready"] and empty["predictions"] == {}
    assert webapi.truth_payload(E, species, req0) == {"ready": False}

    field, order = webapi.field_plants(len(E), 120, 7)
    assert sorted(order) == list(field) and len(set(order)) == 120
    crop = [int(i) for i in field if y[i]][:3]
    weeds = [int(i) for i in field if not y[i]]
    weed = weeds[:: len(weeds) // 6][:6]  # spread over every weed species
    tags = {str(i): "crop" for i in crop} | {str(i): "weed" for i in weed}
    req = webapi.parse_request({"crop": "Maize", "size": 120, "tags": tags}, len(E))
    out = webapi.assess_payload(E, req, None, None)
    assert out["ready"] and (out["n_crop"], out["n_weed"]) == (3, 6)
    assert len(out["predictions"]) == 120 - 9
    assert out["predicted_crop"] + out["predicted_weed"] == 120 - 9
    assert len(out["suggestions"]) == 6 and not {s["id"] for s in out["suggestions"]} & set(map(int, tags))
    import json
    json.dumps(out)  # every value must be plain JSON

    truth = webapi.truth_payload(E, species, req)
    assert truth["ready"] and truth["crop_kill"] == 0.0 and truth["weed_miss"] == 0.0
    assert sum(r["plants"] for r in truth["species"]) == 120 - 9
    assert sum(r["tags"] for r in truth["species"]) <= 9
    json.dumps(truth)


def test_tradeoff_matches_direct_rates_and_handles_ties():
    rng = np.random.default_rng(11)
    margins, labels = [], []
    for n in (40, 55, 70):  # trials of different sizes: rates are averaged per trial
        y = rng.random(n) < 0.3
        y[:2] = [True, False]
        margins.append(np.round(rng.normal(size=n) + y, 1))  # rounding creates ties
        labels.append(y)
    c, kill, miss = tradeoff(margins, labels)
    assert (np.diff(c) > 0).all() and (np.diff(kill) >= 0).all() and (np.diff(miss) <= 0).all()
    assert kill[-1] == pytest.approx(1.0) and miss[-1] == pytest.approx(0.0)
    for i in (0, len(c) // 3, len(c) // 2, len(c) - 1):
        ck, wm = rates_at(margins, labels, c[i])
        assert kill[i] == pytest.approx(ck.mean()) and miss[i] == pytest.approx(wm.mean())


def test_cutoffs_hit_their_targets():
    rng = np.random.default_rng(12)
    labels = [rng.random(400) < 0.5 for _ in range(5)]
    # crop margins centred on 1.0, weed on 0.0: the best cut-off is near 0.5, not 0
    margins = [np.where(y, 1.0, 0.0) + 0.2 * rng.normal(size=len(y)) for y in labels]
    assert cutoff_for_balanced(margins, labels) == pytest.approx(0.5, abs=0.15)
    c = cutoff_for_crop_kill(margins, labels, 0.25)
    assert rates_at(margins, labels, c)[0].mean() == pytest.approx(0.25, abs=0.01)


def test_keep_margins_does_not_change_the_trial(data):
    E, species = data
    y = crop_labels(species, "s0")
    out, depth = run_tagging_trial(E, y, np.random.default_rng(4), "nearest", rounds=4)
    out2, depth2, final = run_tagging_trial(E, y, np.random.default_rng(4), "nearest", rounds=4,
                                            keep_margins=True)
    np.testing.assert_array_equal(depth, depth2)
    for arm in ARMS:
        np.testing.assert_array_equal(out[arm], out2[arm])
        assert error_rates(final[arm] > 0, final["y"]) == tuple(out[arm][-1][:2])
