# AuRobust: CE, mCE, relative mCE and calibration metrics
# Prepared by Olcay Palta
"""Robustness metrics following Hendrycks & Dietterich (ICLR 2019).

For model f, corruption c and severities s = 1..5 with top-1 error E:

    CE_c^f         = sum_s E^f_{s,c} / sum_s E^ref_{s,c}
    relative CE_c^f = sum_s (E^f_{s,c} - E^f_clean) / sum_s (E^ref_{s,c} - E^ref_clean)
    mCE            = mean_c CE_c^f        (also per family and per core / held-out split)

The reference model has CE = 1 (100 %) on every corruption by construction.
Relative CE is undefined when the reference barely degrades on c: its mean accuracy drop over
the severities (averaged over seeds) must be at least ``rel_floor`` (default 0.01, i.e. one
accuracy point), otherwise the ratio of two near-zero numbers would dominate relative mCE.
Such corruptions are dropped from relative mCE and counted in ``n_rel_undefined``; the median
over corruptions (``rel_mCE_median``) is reported next to the mean. ``rel_floor=0`` restores
the 0.1.0 rule (undefined only when the denominator is <= 0).
Also: expected calibration error (15 equal-width bins) and the clean-to-corrupt gap
(clean accuracy minus mean accuracy over all corruptions and severities).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def accuracy(proba: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(proba, 1) == y))


def ece(proba: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def nll(proba: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, None))))


def condition_metrics(proba: np.ndarray, y: np.ndarray) -> dict:
    acc = accuracy(proba, y)
    return dict(n=len(y), acc=acc, err=1 - acc, ece=ece(proba, y), nll=nll(proba, y),
                mean_conf=float(proba.max(1).mean()))


def _per_seed_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows of corrupted conditions with the clean error of the same model attached."""
    clean = df[df.corruption == "clean"].groupby("model").err.mean().rename("err_clean")
    cor = df[df.corruption != "clean"].merge(clean, left_on="model", right_index=True)
    return cor


REL_FLOOR = 0.01


def _exclude(df: pd.DataFrame, exclude_corruptions=(), exclude_families=()) -> pd.DataFrame:
    if not exclude_corruptions and not exclude_families:
        return df
    return df[~df.corruption.isin(list(exclude_corruptions)) & ~df.family.isin(list(exclude_families))]


def corruption_errors(df: pd.DataFrame, reference: str, rel_floor: float = REL_FLOOR) -> pd.DataFrame:
    """CE and relative CE per (model, corruption, seed).

    ``ref_mean_drop`` is the reference's mean accuracy drop over severities (seed average);
    ``rel_defined`` is True when it is >= ``rel_floor`` (and the per-seed denominator is > 0).
    """
    cor = _per_seed_errors(df)
    g = cor.groupby(["model", "corruption", "family", "split", "seed"])
    agg = g.agg(sum_err=("err", "sum"), err_clean=("err_clean", "first"), n_sev=("err", "size")).reset_index()
    agg["sum_rel"] = agg.sum_err - agg.n_sev * agg.err_clean
    ref = agg[agg.model == reference][["corruption", "seed", "sum_err", "sum_rel"]].rename(
        columns={"sum_err": "ref_sum_err", "sum_rel": "ref_sum_rel"})
    if ref.empty:
        raise ValueError(f"reference model {reference!r} not in results")
    out = agg.merge(ref, on=["corruption", "seed"])
    out["CE"] = out.sum_err / out.ref_sum_err.where(out.ref_sum_err > 0)  # undefined if the reference makes no error
    drop = (out[out.model == reference].assign(d=lambda t: t.ref_sum_rel / t.n_sev)
            .groupby("corruption").d.mean().rename("ref_mean_drop"))
    out = out.merge(drop, left_on="corruption", right_index=True)
    out["rel_defined"] = (out.ref_sum_rel > 0) & ((out.ref_mean_drop >= rel_floor) if rel_floor > 0 else True)
    out["rel_CE"] = np.where(out.rel_defined, out.sum_rel / out.ref_sum_rel.where(out.ref_sum_rel > 0), np.nan)
    return out


def _mean_std(x: pd.Series) -> tuple:
    x = x.dropna()
    return float(x.mean()) if len(x) else np.nan, float(x.std(ddof=1)) if len(x) > 1 else 0.0


def summary(df: pd.DataFrame, reference: str, rel_floor: float = REL_FLOOR, exclude_corruptions=(),
            exclude_families=()) -> pd.DataFrame:
    """Report card: one row per model with mean and std over corruption seeds
    (``*_std`` is the corruption-seed std, not a sampling interval; see :mod:`aurobust.bootstrap`)."""
    df = _exclude(df, exclude_corruptions, exclude_families)
    ce = corruption_errors(df, reference, rel_floor)
    rows = []
    for model, d in df.groupby("model", sort=False):
        clean = d[d.corruption == "clean"]
        cor = d[d.corruption != "clean"]
        per_seed = cor.groupby("seed").agg(acc=("acc", "mean"), ece=("ece", "mean"))
        c = ce[ce.model == model]
        mce = c.groupby("seed").CE.mean()
        rmce = c.groupby("seed").rel_CE.mean()
        rmed = c.groupby("seed").rel_CE.median()
        core = c[c.split == "core"].groupby("seed").CE.mean()
        held = c[c.split == "held_out"].groupby("seed").CE.mean()
        r = dict(model=model, reference=(model == reference), clean_acc=float(clean.acc.mean()),
                 clean_ece=float(clean.ece.mean()))
        for k, s in [("corrupt_acc", per_seed.acc), ("corrupt_ece", per_seed.ece), ("mCE", mce),
                     ("rel_mCE", rmce), ("rel_mCE_median", rmed), ("mCE_core", core), ("mCE_held_out", held)]:
            r[k], r[k + "_std"] = _mean_std(s)
        if "mean_conf" in d.columns and d.mean_conf.notna().all():
            # signed calibration gap: mean confidence - accuracy, per condition, then averaged like ECE
            r["clean_sgap"] = float((clean.mean_conf - clean.acc).mean())
            sg = (cor.mean_conf - cor.acc).groupby(cor.seed).mean()
            r["corrupt_sgap"], r["corrupt_sgap_std"] = _mean_std(sg)
        gap = r["clean_acc"] - per_seed.acc
        r["gap"], r["gap_std"] = _mean_std(gap)
        r["corrupt_err"] = 1 - r["corrupt_acc"]
        r["n_rel_undefined"] = int(c[c.seed == c.seed.min()].rel_CE.isna().sum())
        r["rel_floor"] = rel_floor
        rows.append(r)
    return pd.DataFrame(rows)


def family_mce(df: pd.DataFrame, reference: str, rel_floor: float = REL_FLOOR) -> pd.DataFrame:
    ce = corruption_errors(df, reference, rel_floor)
    per = ce.groupby(["model", "family", "split", "seed"]).agg(mCE=("CE", "mean"), rel_mCE=("rel_CE", "mean"))
    out = per.groupby(["model", "family", "split"]).agg(mCE=("mCE", "mean"), mCE_std=("mCE", "std"),
                                                        rel_mCE=("rel_mCE", "mean"), rel_mCE_std=("rel_mCE", "std"))
    return out.reset_index()


def ce_table(df: pd.DataFrame, reference: str, rel_floor: float = REL_FLOOR) -> pd.DataFrame:
    ce = corruption_errors(df, reference, rel_floor)
    return ce.groupby(["model", "family", "split", "corruption"]).agg(
        CE=("CE", "mean"), CE_std=("CE", "std"), rel_CE=("rel_CE", "mean"), rel_CE_std=("rel_CE", "std"),
        ref_mean_drop=("ref_mean_drop", "first"), rel_defined=("rel_defined", "all")).reset_index()


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["model", "family", "split", "corruption", "severity"], dropna=False).agg(
        acc=("acc", "mean"), acc_std=("acc", "std"), ece=("ece", "mean"), n_seeds=("seed", "nunique"),
        n=("n", "first")).reset_index()


def family_curves(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy vs severity averaged over the corruptions of each family (mean/std over seeds)."""
    cor = df[df.corruption != "clean"]
    per = cor.groupby(["model", "family", "severity", "seed"]).acc.mean().reset_index()
    out = per.groupby(["model", "family", "severity"]).acc.agg(["mean", "std"]).reset_index()
    clean = df[df.corruption == "clean"].groupby("model").acc.mean()
    zero = [dict(model=m, family=f, severity=0, mean=clean[m], std=0.0) for m in out.model.unique()
            for f in out.family.unique()]
    return pd.concat([pd.DataFrame(zero), out]).sort_values(["model", "family", "severity"]).reset_index(drop=True)


__all__ = ["REL_FLOOR", "accuracy", "ece", "nll", "condition_metrics", "corruption_errors", "summary", "family_mce", "ce_table",
           "accuracy_table", "family_curves"]
