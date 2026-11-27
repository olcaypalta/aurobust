# AuRobust: paired, grouped bootstrap intervals for the report card
# Prepared by Olcay Palta
"""Paired (grouped) bootstrap for the report card.

Every replicate draws the resampling units of the test set with replacement (one multinomial
draw of unit weights) and applies the same weights to every model and every condition, so model
differences are paired. The unit is a clip by default; with ``groups`` (e.g. the speaker of a
Speech Commands clip or the ``src_file`` of an ESC-50 clip, see :func:`infer_groups`) all clips of
a group get the weight of their group, because clips cut from one recording or spoken by one
person are correlated. With one clip per group the replicate weights are bit-identical to the
clip bootstrap. Within a replicate all report-card quantities are recomputed
exactly as in :mod:`aurobust.metrics` (sums over severities, ratio to the reference, means
over corruptions and then over corruption seeds), and percentile intervals are taken over
replicates (``lo``/``hi``). The bootstrap distribution of ECE is shifted upwards (ECE is a
biased, small-sample-sensitive estimator and resampling duplicates clips), so the percentile
interval can miss the point estimate; ``lo_basic``/``hi_basic`` give the basic (reverse
percentile) interval 2*point - q, and ``bias`` = bootstrap mean - point. Use the basic interval
for ECE levels; paired ECE differences are much less affected. The clip bootstrap measures test-set sampling error; corruption-seed variation is
kept inside each replicate by averaging over seeds, as in the point estimate.

Input is ``predictions.csv`` (one row per model, condition and clip). The benchmark writes
deterministic corruptions (``stochastic=False``) only for the first seed and copies the
metric row to the other seeds (``copied=1`` in ``metrics.csv``); :func:`complete_seeds`
reuses the first-seed predictions for those seeds in the same way.

Relative CE: a corruption counts in relative mCE only if the reference model's mean accuracy
drop over the severities (averaged over seeds) is at least ``rel_floor`` (default 0.01, one
accuracy point) on the full test set. This set is fixed before resampling so that every
replicate estimates the same quantity; inside a replicate a corruption whose reference drop is
not positive is skipped for that replicate.
"""
from __future__ import annotations

import re
import warnings
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

N_BINS = 15

_ESC50 = re.compile(r"^(\d+)-(\w+)-([A-Z])-(\d+)\.wav$")
_SPEECH_COMMANDS = re.compile(r"(?:^|_)([0-9a-f]{8})_nohash_\d+\.wav(?:\.wav)?$")


def infer_groups(files: Sequence[str]) -> tuple:
    """Resampling groups from file names: ``(groups, unit)``.

    ESC-50 names ``{fold}-{src_file}-{take}-{target}.wav`` give ``src_file`` (clips cut from one
    Freesound recording); Speech Commands names ``{speaker}_nohash_{k}.wav`` give the speaker hash (also
    with a word prefix, as in the v0.02 test set's ``_unknown_`` clips ``backward_{speaker}_nohash_{k}.wav.wav``).
    Any other naming (or a mix) returns ``(None, "clip")``: the bootstrap then resamples clips.
    """
    names = [str(f).replace("\\", "/").split("/")[-1] for f in files]
    m = [_ESC50.match(f) for f in names]
    if names and all(m):
        return np.array([x.group(2) for x in m], dtype=object), "src_file"
    m = [_SPEECH_COMMANDS.search(f) for f in names]
    if names and all(m):
        return np.array([x.group(1) for x in m], dtype=object), "speaker"
    return None, "clip"


def group_weights(rng: np.random.Generator, codes: np.ndarray, B: int) -> np.ndarray:
    """Replicate weights [B, n] for clips with group codes 0..G-1 (one multinomial draw of the G groups).

    With ``codes = arange(n)`` this is exactly ``rng.multinomial(n, 1/n, size=B)`` (clip bootstrap)."""
    G = int(codes.max()) + 1
    Wg = rng.multinomial(G, np.full(G, 1.0 / G), size=B).astype(np.float32)
    return Wg[:, codes]


def complete_seeds(pred: pd.DataFrame, metrics: Optional[pd.DataFrame] = None) -> tuple:
    """Add the missing seed rows of deterministic corruptions by copying the first seed.

    Returns (predictions, list of (corruption, severity, seed) that were filled in).
    """
    cor = pred[pred.corruption != "clean"]
    seeds = sorted(cor.seed.unique())
    if metrics is not None and len(metrics):
        seeds = sorted(set(seeds) | set(metrics[metrics.corruption != "clean"].seed.unique()))
    have = cor.groupby(["corruption", "severity"]).seed.unique()
    add, filled = [], []
    for (c, s), got in have.items():
        miss = [sd for sd in seeds if sd not in set(got)]
        if not miss:
            continue
        src = cor[(cor.corruption == c) & (cor.severity == s) & (cor.seed == min(got))]
        for sd in miss:
            add.append(src.assign(seed=sd))
            filled.append((c, int(s), int(sd)))
    if add:
        pred = pd.concat([pred] + add, ignore_index=True)
    return pred, filled


def _arrays(pred: pd.DataFrame, models: Sequence[str], conds: List[tuple], clips: np.ndarray):
    """correct[m, k, i] (float32) and conf[m, k, i] for models x conditions x clips."""
    M, K, n = len(models), len(conds), len(clips)
    mi = {m: j for j, m in enumerate(models)}
    ki = {c: j for j, c in enumerate(conds)}
    ci = pd.Series(np.arange(n), index=clips)
    p = pred[pred.model.isin(models) & pred.idx.isin(clips)]
    kk = np.array([ki.get(t, -1) for t in zip(p.corruption, p.severity.astype(int), p.seed.astype(int))])
    keep = kk >= 0
    p, kk = p[keep], kk[keep]
    mm = p.model.map(mi).to_numpy()
    ii = ci.loc[p.idx.to_numpy()].to_numpy()
    correct = np.full((M, K, n), np.nan, np.float32)
    conf = np.full((M, K, n), np.nan, np.float32)
    correct[mm, kk, ii] = (p.label.to_numpy() == p.pred.to_numpy()).astype(np.float32)
    conf[mm, kk, ii] = p.conf.to_numpy(np.float32)
    if np.isnan(correct).any():
        bad = np.argwhere(np.isnan(correct))[:5]
        raise ValueError(f"predictions incomplete, e.g. (model, condition, clip) = "
                         f"{[(models[a], conds[b], int(clips[c])) for a, b, c in bad]}")
    return correct, conf


def _acc_ece(correct: np.ndarray, conf: np.ndarray, W: np.ndarray):
    """Weighted accuracy and 15-bin ECE for every replicate: arrays [R, M, K]."""
    M, K, n = correct.shape
    wt = W.T.astype(np.float32)  # n x R
    tot = W.sum(1).astype(np.float64)  # R
    C2 = correct.reshape(M * K, n)
    acc = (C2 @ wt).T / tot[:, None]
    edges = np.linspace(0, 1, N_BINS + 1)
    b = np.searchsorted(edges, conf.reshape(M * K, n), side="left") - 1  # (lo, hi] -> bin index
    D = C2 - conf.reshape(M * K, n)
    e = np.zeros((W.shape[0], M * K))
    for j in range(N_BINS):
        e += np.abs((np.where(b == j, D, 0.0).astype(np.float32) @ wt).T)
    e /= tot[:, None]
    R = W.shape[0]
    return acc.reshape(R, M, K).astype(np.float64), e.reshape(R, M, K)


def _mean_conf(conf: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted mean confidence for every replicate: [R, M, K]."""
    M, K, n = conf.shape
    wt = W.T.astype(np.float32)
    mc = (conf.reshape(M * K, n) @ wt).T / W.sum(1).astype(np.float64)[:, None]
    return mc.reshape(W.shape[0], M, K).astype(np.float64)


def _nanmean(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices -> NaN
        return np.nanmean(a, axis=axis)


def _nanmedian(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


class Grid:
    """Condition layout: clean plus corruptions x severities x seeds."""

    def __init__(self, metrics: pd.DataFrame, exclude_corruptions: Iterable[str] = (),
                 exclude_families: Iterable[str] = ()):
        cor = metrics[metrics.corruption != "clean"]
        ex_c, ex_f = set(exclude_corruptions), set(exclude_families)
        info = cor.drop_duplicates("corruption").set_index("corruption")[["family", "split"]]
        self.corruptions = [c for c in dict.fromkeys(cor.corruption) if c not in ex_c
                            and info.loc[c, "family"] not in ex_f]
        self.family = [info.loc[c, "family"] for c in self.corruptions]
        self.split = [info.loc[c, "split"] for c in self.corruptions]
        self.severities = sorted(int(s) for s in cor.severity.unique())
        self.seeds = sorted(int(s) for s in cor.seed.unique())
        self.conds = [("clean", 0, 0)] + [(c, s, sd) for c in self.corruptions for s in self.severities
                                         for sd in self.seeds]

    def split_arrays(self, x: np.ndarray):
        """[R, M, K] -> clean [R, M], grid [R, M, C, S, Sd]."""
        R, M, _ = x.shape
        return x[:, :, 0], x[:, :, 1:].reshape(R, M, len(self.corruptions), len(self.severities), len(self.seeds))


def card(acc: np.ndarray, ece: np.ndarray, grid: Grid, ref: int, rel_defined: np.ndarray,
         conf: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Report-card quantities per replicate and model: dict name -> [R, M].

    With ``conf`` (mean confidence per condition) the signed calibration gap is added:
    ``clean_sgap`` and ``corrupt_sgap`` = mean confidence - accuracy, per condition and then
    averaged over conditions like ECE (> 0: overconfident, < 0: underconfident)."""
    a0, a = grid.split_arrays(acc)
    e0, e = grid.split_arrays(ece)
    err, err0 = 1 - a, 1 - a0
    nS = len(grid.severities)
    sum_err = err.sum(3)  # R M C Sd
    ref_sum = sum_err[:, ref:ref + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        CE = np.where(ref_sum > 0, sum_err / ref_sum, np.nan)
        sum_rel = sum_err - nS * err0[:, :, None, None]
        ref_rel = sum_rel[:, ref:ref + 1]
        rel = np.where((ref_rel > 0) & rel_defined[None, None, :, None], sum_rel / ref_rel, np.nan)
    out = dict(clean_acc=a0, clean_ece=e0, corrupt_acc=a.mean((2, 3, 4)), corrupt_ece=e.mean((2, 3, 4)))
    out["corrupt_err"] = 1 - out["corrupt_acc"]
    if conf is not None:
        c0, c = grid.split_arrays(conf)
        out["clean_sgap"] = c0 - a0
        out["corrupt_sgap"] = (c - a).mean((2, 3, 4))
    out["gap"] = a0 - out["corrupt_acc"]
    out["mCE"] = _nanmean(CE, 2).mean(2)
    out["rel_mCE"] = _nanmean(rel, 2).mean(2)
    out["rel_mCE_median"] = _nanmedian(rel, 2).mean(2)
    sp = np.array(grid.split)
    fam = np.array(grid.family)
    for name, mask in [("mCE_core", sp == "core"), ("mCE_held_out", sp == "held_out")] + \
            [(f"mCE_family_{f}", fam == f) for f in dict.fromkeys(grid.family)]:
        if mask.any():
            out[name] = _nanmean(CE[:, :, mask], 2).mean(2)
    for f in dict.fromkeys(grid.family):
        m = fam == f
        out[f"acc_family_{f}"] = a[:, :, m].mean((2, 3, 4))
        for j, s in enumerate(grid.severities):
            out[f"acc_family_{f}_s{s}"] = a[:, :, m, j].mean((2, 3))
    for c_i, c in enumerate(grid.corruptions):
        out[f"CE_{c}"] = CE[:, :, c_i].mean(2)
    return out


def bootstrap(pred: pd.DataFrame, metrics: pd.DataFrame, reference: str, B: int = 1000, seed: int = 0,
              rel_floor: float = 0.01, clips: Optional[Sequence[int]] = None,
              exclude_corruptions: Iterable[str] = (), exclude_families: Iterable[str] = (),
              models: Optional[Sequence[str]] = None, groups=None) -> dict:
    """Point estimates, percentile 95% intervals and paired differences.

    ``groups``: resampling unit per clip, as a mapping/Series ``idx -> group`` or an array aligned
    with the sorted clip indices of the whole test set; ``None`` resamples clips.

    Returns dict with ``ci`` (model, metric, point, lo, hi, boot_std), ``diff`` (model_a,
    model_b, metric, point a-b, lo, hi, p_two_sided), ``rel_defined`` (corruption,
    ref_mean_drop, defined), ``filled`` (seed rows reused from the first seed), ``check``
    (max |acc| difference to metrics.csv), the raw replicate arrays ``reps``, the point values
    ``point`` (same keys, arrays [1, M]) and ``n_groups``.
    """
    metrics = metrics.drop_duplicates(["model", "corruption", "severity", "seed"], keep="last")
    pred, filled = complete_seeds(pred, metrics)
    grid = Grid(metrics, exclude_corruptions, exclude_families)
    models = list(models or dict.fromkeys(metrics.model))
    if reference not in models:
        raise ValueError(f"reference {reference!r} not in predictions")
    ref = models.index(reference)
    allclips = np.array(sorted(pred[pred.corruption == "clean"].idx.unique()))
    clips = allclips if clips is None else np.array(sorted(clips))
    correct, conf = _arrays(pred, models, grid.conds, clips)
    n = len(clips)
    one = np.ones((1, n))
    acc1, ece1 = _acc_ece(correct, conf, one)
    mc1 = _mean_conf(conf, one)
    # consistency with metrics.csv (only meaningful on the full clip set)
    check = check_ece = np.nan
    if len(clips) == len(allclips):
        mm = metrics.set_index(["model", "corruption", "severity", "seed"]).acc
        diffs = [abs(acc1[0, j, k] - mm.get((m, *grid.conds[k]), np.nan)) for j, m in enumerate(models)
                 for k in range(len(grid.conds))]
        check = float(np.nanmax(diffs))
        me = metrics.set_index(["model", "corruption", "severity", "seed"]).ece
        check_ece = float(np.nanmax([abs(ece1[0, j, k] - me.get((m, *grid.conds[k]), np.nan))
                                     for j, m in enumerate(models) for k in range(len(grid.conds))]))
    else:
        check_ece = np.nan
    # relative-CE floor, fixed on the full sample
    a0, a = grid.split_arrays(acc1)
    drop = (a0[0, ref] - a[0, ref].mean(1)).mean(1)  # mean over severities, then seeds -> [C]
    rel_defined = drop >= rel_floor if rel_floor > 0 else drop > 0
    point = card(acc1, ece1, grid, ref, rel_defined, mc1)
    if groups is None:
        codes = np.arange(n)
    else:
        if isinstance(groups, (pd.Series, dict)):
            g = pd.Series(groups).reindex(clips)
        else:
            g = pd.Series(np.asarray(groups, dtype=object), index=allclips).reindex(clips)
        if g.isna().any():
            raise ValueError(f"no group for clips {list(g[g.isna()].index[:5])}")
        codes = pd.factorize(g.to_numpy())[0]  # first-appearance order: singletons -> arange(n)
    rng = np.random.default_rng(seed)
    W = group_weights(rng, codes, B)
    reps: Dict[str, List[np.ndarray]] = {}
    for lo in range(0, B, 250):
        Wb = W[lo:lo + 250]
        accb, eceb = _acc_ece(correct, conf, Wb)
        for k, v in card(accb, eceb, grid, ref, rel_defined, _mean_conf(conf, Wb)).items():
            reps.setdefault(k, []).append(v)
    reps = {k: np.concatenate(v, 0) for k, v in reps.items()}
    rows = []
    for k, v in reps.items():
        for j, m in enumerate(models):
            x = v[:, j]
            x = x[np.isfinite(x)]
            lo_, hi_ = (np.percentile(x, [2.5, 97.5]) if len(x) else (np.nan, np.nan))
            pt = float(point[k][0, j])
            rows.append(dict(model=m, metric=k, point=pt, lo=float(lo_), hi=float(hi_), lo_basic=2 * pt - float(hi_),
                             hi_basic=2 * pt - float(lo_), bias=float(np.mean(x)) - pt if len(x) else np.nan,
                             boot_std=float(np.std(x, ddof=1)) if len(x) > 1 else np.nan, n_boot=len(x),
                             reference=(m == reference)))
    drows = []
    for ia, ma in enumerate(models):
        for ib, mb in enumerate(models):
            if ib <= ia:
                continue
            for k, v in reps.items():
                d = v[:, ia] - v[:, ib]
                d = d[np.isfinite(d)]
                if not len(d):
                    continue
                lo_, hi_ = np.percentile(d, [2.5, 97.5])
                p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
                pt = float(point[k][0, ia] - point[k][0, ib])
                drows.append(dict(model_a=ma, model_b=mb, metric=k, diff=pt, lo=float(lo_), hi=float(hi_),
                                  lo_basic=2 * pt - float(hi_), hi_basic=2 * pt - float(lo_),
                                  bias=float(np.mean(d)) - pt, p_boot=float(p), n_boot=len(d)))
    rd = pd.DataFrame(dict(corruption=grid.corruptions, family=grid.family, split=grid.split, ref_mean_drop=drop,
                           rel_defined=rel_defined))
    return dict(ci=pd.DataFrame(rows), diff=pd.DataFrame(drows), rel_defined=rd, filled=filled, check_acc=check,
                check_ece=check_ece,
                n_clips=n, n_groups=int(codes.max()) + 1, unit="clip" if groups is None else "group",
                B=B, seed=seed, rel_floor=rel_floor, models=models, reference=reference, reps=reps,
                point=point, grid=grid)


def interval(point: float, x: np.ndarray) -> dict:
    """Percentile and basic 95% interval of replicate values ``x`` around ``point``."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo_, hi_ = np.percentile(x, [2.5, 97.5]) if len(x) else (np.nan, np.nan)
    p = min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean())) if len(x) else np.nan
    return dict(point=float(point), lo=float(lo_), hi=float(hi_), lo_basic=2 * point - float(hi_),
                hi_basic=2 * point - float(lo_), bias=float(np.mean(x)) - point if len(x) else np.nan,
                boot_std=float(np.std(x, ddof=1)) if len(x) > 1 else np.nan, p_boot=float(p), n_boot=len(x))


def subset_mce(d: Dict[str, np.ndarray], corruptions: Sequence[str]) -> np.ndarray:
    """mCE over a subset of corruptions from the per-corruption ``CE_<c>`` entries of a card dict
    (``reps`` or ``point``): mean over the corruptions of the seed-averaged CE, [R, M]."""
    return _nanmean(np.stack([d[f"CE_{c}"] for c in corruptions], 0), 0)


def within_model(res: dict, name: str, fn) -> pd.DataFrame:
    """Within-model contrast ``fn(card_dict) -> [R, M]`` (e.g. held-out minus core mCE) for every
    model, on the same replicates as the paired differences."""
    pt, rp = fn(res["point"]), fn(res["reps"])
    rows = [dict(model=m, metric=name, **interval(float(pt[0, j]), rp[:, j])) for j, m in enumerate(res["models"])]
    return pd.DataFrame(rows)


def metrics_from_predictions(pred: pd.DataFrame, metrics: pd.DataFrame, clips: Optional[Sequence[int]] = None,
                             models: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Rebuild ``metrics.csv``-style rows (acc, err, ece) from per-clip predictions, optionally
    on a subset of clips (e.g. command words only). Deterministic conditions reuse the
    first-seed predictions. ECE uses the confidences stored in predictions.csv (5 decimals)."""
    metrics = metrics.drop_duplicates(["model", "corruption", "severity", "seed"], keep="last")
    pred, _ = complete_seeds(pred, metrics)
    grid = Grid(metrics)
    models = list(models or [m for m in dict.fromkeys(metrics.model) if m in set(pred.model)])
    allclips = np.array(sorted(pred[pred.corruption == "clean"].idx.unique()))
    clips = allclips if clips is None else np.array(sorted(clips))
    correct, conf = _arrays(pred, models, grid.conds, clips)
    acc, ece = _acc_ece(correct, conf, np.ones((1, len(clips))))
    info = dict(zip(grid.corruptions, zip(grid.family, grid.split)))
    rows = []
    for j, m in enumerate(models):
        for k, (c, s, sd) in enumerate(grid.conds):
            fam, sp = ("clean", "clean") if c == "clean" else info[c]
            a = float(acc[0, j, k])
            rows.append(dict(model=m, corruption=c, family=fam, split=sp, severity=s, seed=sd, n=len(clips), acc=a,
                             err=1 - a, ece=float(ece[0, j, k])))
    return pd.DataFrame(rows)


__all__ = ["bootstrap", "complete_seeds", "card", "Grid", "metrics_from_predictions", "infer_groups",
           "group_weights", "interval", "subset_mce", "within_model"]
