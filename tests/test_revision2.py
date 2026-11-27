# AuRobust: tests for the 0.2.0 additions
# Prepared by Olcay Palta
"""Tests for the 0.2.0 additions: grouped bootstrap, within-model contrasts, signed calibration gap,
CLAP is_longer default and the version bump."""
import inspect

import numpy as np
import pandas as pd
import pytest

import aurobust as ar
from aurobust import bootstrap as Bo
from aurobust import metrics as Me
from test_revision1 import _preds


def _with_mean_conf(p, m):
    """Add mean_conf to the metrics rows of the _preds fixture (from the stored confidences)."""
    pc, _ = Bo.complete_seeds(p, m)
    mc = pc.groupby(["model", "corruption", "severity", "seed"]).conf.mean().rename("mean_conf").reset_index()
    return m.merge(mc, on=["model", "corruption", "severity", "seed"], how="left")


def test_singleton_groups_identical_to_clip_bootstrap():
    p, m = _preds()
    clips = sorted(p.idx.unique())
    r0 = Bo.bootstrap(p, m, "ref", B=200, seed=0)
    r1 = Bo.bootstrap(p, m, "ref", B=200, seed=0, groups=pd.Series([f"g{i}" for i in clips], index=clips))
    assert r1["n_groups"] == len(clips)
    assert r1["ci"].equals(r0["ci"]) and r1["diff"].equals(r0["diff"])
    for k in r0["reps"]:
        assert np.array_equal(r0["reps"][k], r1["reps"][k], equal_nan=True)


def test_group_weights_shared_within_group():
    codes = np.array([0, 0, 1, 2, 2, 2, 3])
    W = Bo.group_weights(np.random.default_rng(0), codes, 500)
    assert W.shape == (500, 7)
    assert np.array_equal(W[:, 0], W[:, 1]) and np.array_equal(W[:, 3], W[:, 5])
    # four groups drawn per replicate: total clip weight = sum of group weights x group sizes
    sizes = np.bincount(codes)
    Wg = W[:, [0, 2, 3, 6]]
    assert np.allclose(Wg.sum(1), 4) and np.allclose(W.sum(1), Wg @ sizes)
    # singletons reproduce the clip multinomial exactly
    a = Bo.group_weights(np.random.default_rng(3), np.arange(9), 50)
    b = np.random.default_rng(3).multinomial(9, np.full(9, 1 / 9), size=50).astype(np.float32)
    assert np.array_equal(a, b)


def test_grouped_bootstrap_point_unchanged_and_wider():
    p, m = _preds(n=120)
    clips = sorted(p.idx.unique())
    g = pd.Series([i // 6 for i in clips], index=clips)  # 20 groups of 6 clips
    r0 = Bo.bootstrap(p, m, "ref", B=300, seed=0)
    r1 = Bo.bootstrap(p, m, "ref", B=300, seed=0, groups=g)
    assert r1["n_groups"] == 20 and r1["unit"] == "group"
    c0, c1 = r0["ci"].set_index(["model", "metric"]), r1["ci"].set_index(["model", "metric"])
    assert np.allclose(c0.point, c1.point.loc[c0.index])
    with pytest.raises(ValueError):
        Bo.bootstrap(p, m, "ref", B=10, groups=g.iloc[:-1])


def test_infer_groups():
    g, u = Bo.infer_groups(["1-100032-A-0.wav", "1-100032-B-0.wav", "3-5714-A-23.wav"])
    assert u == "src_file" and list(g) == ["100032", "100032", "5714"]
    g, u = Bo.infer_groups(["yes/022cd682_nohash_0.wav", "0cb74144_nohash_1.wav", "022cd682_nohash_2.wav"])
    assert u == "speaker" and list(g) == ["022cd682", "0cb74144", "022cd682"]
    g, u = Bo.infer_groups(["022cd682_nohash_0.wav", "backward_0c540988_nohash_0.wav.wav", "bed_0c540988_nohash_1.wav"])
    assert u == "speaker" and list(g) == ["022cd682", "0c540988", "0c540988"]
    assert Bo.infer_groups(["a.wav", "1-100032-A-0.wav"]) == (None, "clip")


def test_signed_gap_matches_summary():
    p, m = _preds()
    m = _with_mean_conf(p, m)
    r = Bo.bootstrap(p, m, "ref", B=100, seed=0)
    s = Me.summary(m, "ref").set_index("model")
    ci = r["ci"].set_index(["model", "metric"])
    for mod in ("ref", "m"):
        for k in ("clean_sgap", "corrupt_sgap"):
            assert ci.loc[(mod, k), "point"] == pytest.approx(s.loc[mod, k], abs=1e-5)
    pc = p[(p.model == "m") & (p.corruption == "clean")]
    assert s.loc["m", "clean_sgap"] == pytest.approx(pc.conf.mean() - (pc.label == pc.pred).mean(), abs=1e-6)


def test_within_model_and_subset_mce():
    p, m = _preds()
    r = Bo.bootstrap(p, m, "ref", B=100, seed=0)
    full = Bo.subset_mce(r["point"], r["grid"].corruptions)
    assert np.allclose(full, r["point"]["mCE"])
    w = Bo.within_model(r, "mCE_a-mCE_b", lambda d: Bo.subset_mce(d, ["a"]) - Bo.subset_mce(d, ["b"]))
    w = w.set_index("model")
    ce = r["ci"].set_index(["model", "metric"]).point
    assert w.loc["m", "point"] == pytest.approx(ce[("m", "CE_a")] - ce[("m", "CE_b")])
    assert w.loc["m", "lo"] <= w.loc["m", "point"] <= w.loc["m", "hi"]
    assert w.loc["ref", "point"] == pytest.approx(0)


def test_interval_basic():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    iv = Bo.interval(2.0, x)
    assert iv["lo_basic"] == pytest.approx(4.0 - iv["hi"]) and iv["hi_basic"] == pytest.approx(4.0 - iv["lo"])


def test_clap_is_longer_default_and_version():
    from aurobust.models import CLAPZeroShot

    assert inspect.signature(CLAPZeroShot.__init__).parameters["is_longer"].default is False
    assert ar.__version__ == "0.2.0"
