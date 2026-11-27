# AuRobust: tests for the metrics and the set generator
# Prepared by Olcay Palta
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from aurobust import metrics as Me
from aurobust import models as Mo
from aurobust.datasets import folder
from aurobust.generator import generate, verify_manifest


def _df():
    rows = []
    errs = {"ref": (0.2, [0.3, 0.4, 0.5, 0.6, 0.7]), "good": (0.1, [0.15, 0.2, 0.25, 0.3, 0.35])}
    for m, (ec, es) in errs.items():
        rows.append(dict(model=m, corruption="clean", family="clean", split="clean", severity=0, seed=0, err=ec,
                         acc=1 - ec, ece=0.05, n=100))
        for c, fam, sp in [("a", "noise", "core"), ("b", "channel", "held_out")]:
            for s, e in enumerate(es, 1):
                for seed in (0, 1, 2):
                    rows.append(dict(model=m, corruption=c, family=fam, split=sp, severity=s, seed=seed, err=e,
                                     acc=1 - e, ece=0.1, n=100))
    return pd.DataFrame(rows)


def test_ce_definitions():
    ce = Me.corruption_errors(_df(), "ref")
    g = ce[(ce.model == "good") & (ce.corruption == "a")].iloc[0]
    assert g.CE == pytest.approx(1.25 / 2.5)
    assert g.rel_CE == pytest.approx((1.25 - 0.5) / (2.5 - 1.0))
    r = ce[ce.model == "ref"]
    assert np.allclose(r.CE, 1) and np.allclose(r.rel_CE, 1)


def test_summary_card():
    s = Me.summary(_df(), "ref").set_index("model")
    assert s.loc["ref", "mCE"] == pytest.approx(1.0)
    assert s.loc["good", "mCE_core"] == pytest.approx(0.5)
    assert s.loc["good", "gap"] == pytest.approx(0.9 - 0.75)
    fm = Me.family_mce(_df(), "ref")
    assert set(fm.family) == {"noise", "channel"}


def test_ece_perfect_and_bad():
    y = np.array([0, 1, 0, 1])
    assert Me.ece(np.eye(2)[y], y) == pytest.approx(0)
    assert Me.ece(np.eye(2)[1 - y], y) == pytest.approx(1)


def test_class_map_unknown_and_sum():
    M = Mo.class_map(["yes", "no", "bed", "cat"], ["yes", "no", "_unknown_"], unmapped_to="_unknown_")
    q = Mo.to_dataset_proba(np.array([[0.1, 0.2, 0.3, 0.4]]), M)
    assert np.allclose(q, [[0.1, 0.2, 0.7]])


def test_torch_callable():
    torch = pytest.importorskip("torch")
    m = Mo.TorchCallable(lambda x: torch.stack([x.mean(1), -x.mean(1)], 1), ["pos", "neg"], 16000)
    p = m.predict_proba([np.ones(8000, np.float32), -np.ones(8000, np.float32)], 16000)
    assert p.argmax(1).tolist() == [0, 1]


def _tiny_folder(root):
    rng = np.random.default_rng(0)
    for c in ("a", "b"):
        (root / c).mkdir(parents=True)
        for i in range(2):
            sf.write(str(root / c / f"{c}{i}.wav"), (0.1 * rng.standard_normal(4000)).astype(np.float32), 8000)
    return folder(root, sample_rate=8000)


def test_generate_and_verify(tmp_path):
    ds = _tiny_folder(tmp_path / "data")
    out = generate(ds, tmp_path / "set", ["gaussian_noise", "packet_loss"], severities=(1, 5), seeds=(0, 1))
    res = verify_manifest(out, regenerate_from=ds)
    assert res["ok"] and res["n_files"] == 4 * 2 * 2 * 2
    f = next((out / "gaussian_noise" / "s1" / "seed0").glob("*.wav"))
    f.write_bytes(f.read_bytes()[:-8] + b"\0" * 8)  # tamper with one file
    assert not verify_manifest(out)["ok"]


def test_benchmark_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    from aurobust.benchmark import run
    from aurobust.report import report

    _tiny_folder(tmp_path / "data")
    cfg = dict(dataset=dict(type="folder", root=str(tmp_path / "data"), sample_rate=8000),
               corruptions=["gaussian_noise", "lowpass"], severities=[1, 2, 3, 4, 5], seeds=[0, 1, 2], workers=1,
               reference_model="m1")
    m1 = Mo.TorchCallable(lambda x: torch.stack([x.std(1), x.abs().mean(1)], 1), ["a", "b"], 8000, name="m1")
    m2 = Mo.TorchCallable(lambda x: torch.stack([x.abs().max(1).values, x.std(1)], 1), ["a", "b"], 8000, name="m2")
    out = run(cfg, tmp_path / "res", models=[m1, m2])
    df = pd.read_csv(out / "metrics.csv")
    assert len(df) == 2 * (1 + 2 * 5 * 3)
    assert df[df.corruption == "lowpass"].copied.sum() == 2 * 5 * 2
    run(cfg, tmp_path / "res", models=[m1, m2])  # resume: nothing new is appended
    assert len(pd.read_csv(out / "metrics.csv")) == len(df)
    assert report(out).exists() and (out / "report_summary.csv").exists()
