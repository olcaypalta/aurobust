# AuRobust: tests for bootstrap, references and sample hashes
# Prepared by Olcay Palta
"""Tests for the revision-1 additions: optional corruption behaviour, relative-CE floor,
paired bootstrap, canonical references, sample hashes and the source-tree hash."""
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import aurobust as ar
from aurobust import bootstrap as Bo
from aurobust import corruptions as C
from aurobust import metrics as Me
from aurobust.corruptions.families import gilbert_elliott_losses
from aurobust.datasets import folder
from aurobust.generator import audio_sha256, generate, verify_manifest


@pytest.fixture(autouse=True)
def _defaults():
    C.reset_options()
    yield
    C.reset_options()


def _x(n=16000, seed=0):
    return (0.1 * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)


def test_default_options_unchanged():
    assert C.get_options() == C.DEFAULT_OPTIONS
    assert C.non_default_options() == {}
    with pytest.raises(KeyError):
        C.set_options(nope=1)
    with pytest.raises(ValueError):
        C.set_options(packet_loss_model="markov")


def test_bernoulli_loss_matches_v010_formula():
    x = _x()
    y = ar.corrupt(x, 16000, "packet_loss", 4, seed=2, key="k")
    rng = C.make_rng("packet_loss", 4, 2, "k")
    lost = rng.random(int(np.ceil(16000 / 320))) < 0.20
    assert np.array_equal(y, x * np.repeat(~lost, 320)[:16000])


def test_gilbert_elliott_rate_and_bursts():
    rng = np.random.default_rng(0)
    lost = gilbert_elliott_losses(200000, 0.1, 4.0, rng)
    assert lost.mean() == pytest.approx(0.1, abs=0.01)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, lost.astype(int), 0])))[::2]
    assert runs.mean() == pytest.approx(4.0, rel=0.1)


def test_gilbert_elliott_option_changes_pattern_not_rate():
    x = np.ones(16000 * 20, np.float32)
    a = ar.corrupt(x, 16000, "packet_loss", 5, seed=0)
    C.set_options(packet_loss_model="gilbert_elliott", packet_loss_burst=5)
    b = ar.corrupt(x, 16000, "packet_loss", 5, seed=0)
    assert not np.array_equal(a, b)
    assert (b == 0).mean() == pytest.approx(0.30, abs=0.06)


def test_active_snr():
    x = _x(16000)
    x[8000:] = 0.0  # half of the clip silent
    y_clip = ar.corrupt(x, 16000, "gaussian_noise", 3, seed=0)  # 10 dB vs whole-clip RMS
    C.set_options(snr_mode="active")
    y_act = ar.corrupt(x, 16000, "gaussian_noise", 3, seed=0)  # 10 dB vs active-frame RMS
    n_clip, n_act = y_clip - x, y_act - x
    snr_act = 10 * np.log10(np.mean(x[:8000] ** 2) / np.mean(n_act ** 2))
    assert snr_act == pytest.approx(10, abs=0.3)
    assert 10 * np.log10(np.mean(n_act ** 2) / np.mean(n_clip ** 2)) == pytest.approx(3.0, abs=0.3)


def test_gain_quantisation_option():
    x = _x()
    a = ar.corrupt(x, 16000, "gain", 5)
    assert np.allclose(a, x * 10 ** (-50 / 20), atol=1e-9)
    C.set_options(gain_quantize_bits=16)
    b = ar.corrupt(x, 16000, "gain", 5)
    assert np.allclose(b * 32768, np.round(b * 32768), atol=1e-3)
    assert len(np.unique(b)) < len(np.unique(a))


def test_severity_table_unit_kind():
    t = ar.severity_table()
    k = t.drop_duplicates("corruption").set_index("corruption")
    assert k.loc["bit_depth", "unit_kind"] == "peak-relative"
    assert k.loc["opus", "unit_kind"] == "nominal" and k.loc["gaussian_noise", "unit_kind"] == "clip-RMS"
    assert bool(k.loc["time_stretch", "crops"]) and bool(k.loc["jitter", "crops"])


def _df(ref_drop=0.005):
    rows = []
    spec = {"ref": (0.2, {"a": [0.3, 0.4, 0.5, 0.6, 0.7], "b": [0.2 + ref_drop] * 5}),
            "m": (0.1, {"a": [0.15, 0.2, 0.25, 0.3, 0.35], "b": [0.3] * 5})}
    for m, (ec, cs) in spec.items():
        rows.append(dict(model=m, corruption="clean", family="clean", split="clean", severity=0, seed=0, err=ec,
                         acc=1 - ec, ece=0.0, n=100))
        for c, es in cs.items():
            for s, e in enumerate(es, 1):
                for seed in (0, 1):
                    rows.append(dict(model=m, corruption=c, family="noise", split="core", severity=s, seed=seed,
                                     err=e, acc=1 - e, ece=0.0, n=100))
    return pd.DataFrame(rows)


def test_rel_floor_and_median():
    s1 = Me.summary(_df(), "ref").set_index("model")
    s0 = Me.summary(_df(), "ref", rel_floor=0).set_index("model")
    assert s1.loc["m", "n_rel_undefined"] == 1 and s0.loc["m", "n_rel_undefined"] == 0
    assert s1.loc["m", "rel_mCE"] == pytest.approx((1.25 - 0.5) / (2.5 - 1.0))
    assert s0.loc["m", "rel_mCE"] > 10  # near-zero denominator blows up without the floor
    assert "rel_mCE_median" in s1.columns and "corrupt_err" in s1.columns


def _preds(n=60, seed=0):
    """Per-clip predictions for two models, clean + 2 corruptions x 2 severities x 2 seeds."""
    rng = np.random.default_rng(seed)
    prows, mrows = [], []
    y = rng.integers(0, 3, n)
    conds = [("clean", 0, 0)] + [(c, s, sd) for c in ("a", "b") for s in (1, 2) for sd in (0, 1)]
    for m, base in (("ref", 0.8), ("m", 0.9)):
        for c, s, sd in conds:
            if c == "b" and sd == 1:  # deterministic corruption: only the first seed is stored
                continue
            pc = base - 0.15 * s
            ok = rng.random(n) < pc
            pred = np.where(ok, y, (y + 1) % 3)
            conf = np.round(rng.uniform(0.51, 1.0, n), 5)
            prows += [dict(model=m, corruption=c, severity=s, seed=sd, idx=i, label=int(y[i]), pred=int(pred[i]),
                           conf=conf[i]) for i in range(n)]
            pr = np.zeros((n, 3))
            pr[np.arange(n), pred] = conf
            pr[np.arange(n), (pred + 1) % 3] = 1 - conf
            for sd2 in ((0, 1) if c == "b" else (sd,)):
                mrows.append(dict(model=m, corruption=c, family="clean" if c == "clean" else "noise",
                                  split="clean" if c == "clean" else "core", severity=s, seed=sd2, n=n,
                                  acc=float(ok.mean()), err=1 - float(ok.mean()), ece=Me.ece(pr, y),
                                  copied=int(c == "b" and sd2 == 1)))
    return pd.DataFrame(prows), pd.DataFrame(mrows)


def test_bootstrap_point_matches_summary_and_seed_fill():
    p, m = _preds()
    r = Bo.bootstrap(p, m, "ref", B=200, seed=0)
    assert r["check_acc"] == pytest.approx(0, abs=1e-12) and r["check_ece"] < 1e-6
    assert len(r["filled"]) == 2  # corruption b, severities 1 and 2, seed 1
    s = Me.summary(m, "ref").set_index("model")
    ci = r["ci"].set_index(["model", "metric"])
    for k in ("mCE", "corrupt_acc", "clean_ece", "gap"):
        assert ci.loc[("m", k), "point"] == pytest.approx(s.loc["m", k], abs=1e-6)
    assert ci.loc[("m", "corrupt_acc"), "lo"] <= ci.loc[("m", "corrupt_acc"), "point"] <= ci.loc[("m", "corrupt_acc"), "hi"]
    d = r["diff"].set_index(["model_a", "model_b", "metric"]).loc[("ref", "m", "corrupt_acc")]
    assert d["diff"] == pytest.approx(s.loc["ref", "corrupt_acc"] - s.loc["m", "corrupt_acc"], abs=1e-6)
    r2 = Bo.bootstrap(p, m, "ref", B=200, seed=0)
    assert r2["ci"].equals(r["ci"])  # fixed seed -> identical intervals


def test_metrics_from_predictions_subset():
    p, m = _preds()
    full = Bo.metrics_from_predictions(p, m)
    mm = m.set_index(["model", "corruption", "severity", "seed"])
    for _, r in full.iterrows():
        assert r.acc == pytest.approx(mm.loc[(r.model, r.corruption, r.severity, r.seed), "acc"])
    sub = Bo.metrics_from_predictions(p, m, clips=np.arange(30))
    assert set(sub.n) == {30}


def test_canonical_references():
    from aurobust.references import index, load_reference

    idx = index()
    assert set(idx) == {"esc50", "speech_commands"}
    for k, meta in idx.items():
        df, meta2 = load_reference(k)
        assert len(df) == meta["rows"] and set(df.model) == {meta["model"]}
        assert df[df.corruption == "clean"].n.iloc[0] == meta["dataset"]["n_clips"]


def test_source_tree_hash_and_environment():
    from aurobust.utils import environment, source_tree_hash

    h = source_tree_hash()
    assert "bootstrap.py" in h["files"] and len(h["combined"]) == 64
    assert environment()["source_tree_sha256"]["combined"] == h["combined"]


def test_sample_hash_regeneration(tmp_path):
    rng = np.random.default_rng(1)
    for c in ("a", "b"):
        (tmp_path / "d" / c).mkdir(parents=True)
        sf.write(str(tmp_path / "d" / c / f"{c}.wav"), (0.1 * rng.standard_normal(4000)).astype(np.float32), 8000)
    ds = folder(tmp_path / "d", sample_rate=8000)
    out = generate(ds, tmp_path / "set", ["pink_noise", "gain"], severities=(2,), seeds=(0,))
    man = json.loads((out / "manifest.json").read_text())
    assert all(len(r["audio_sha256"]) == 64 for r in man["files"])
    assert man["corruption_options"] == C.DEFAULT_OPTIONS
    res = verify_manifest(out, regenerate_from=ds, atol=0.0, check_files=False)
    assert res["ok"] and not res["regen_hash_mismatch"]
    # with a non-default option active, verify still regenerates with the manifest's options
    C.set_options(gain_quantize_bits=16)
    assert verify_manifest(out, regenerate_from=ds, atol=0.0)["ok"]
    assert C.get_options()["gain_quantize_bits"] == 16  # caller's options restored
    x = np.arange(4, dtype=np.float32)
    assert audio_sha256(x) == audio_sha256(x.astype(np.float64))
