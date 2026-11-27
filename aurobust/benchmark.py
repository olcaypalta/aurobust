# AuRobust: grid runner that scores models on clean and corrupted audio
# Prepared by Olcay Palta
"""Grid benchmark: every model on clean data and on every (corruption, severity, seed).

Outputs (appended, never truncated, so a run resumes where it stopped):
    metrics.csv       one row per (model, corruption, severity, seed)
    predictions.csv   one row per clip and condition (predicted class, confidence)
    runtime.csv       wall time per step (corruption, inference)
    log.txt, config_<time>.yaml, environment_<time>.json, severity_table.csv, dataset_items.csv

Deterministic corruptions (``stochastic=False``) give identical audio for every seed,
so they are computed once and their rows are copied to the other seeds with
``copied=1``; std over seeds is then 0 by construction.
"""
from __future__ import annotations

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from . import datasets as D
from . import models as Mo
from .corruptions import SEVERITIES, get_corruption, list_corruptions, severity_table
from .generator import clip_key
from .metrics import condition_metrics
from .utils import Logger, environment, seed_everything, write_json

METRIC_FIELDS = ["model", "corruption", "family", "split", "severity", "seed", "n", "acc", "err", "ece", "nll",
                 "mean_conf", "copied", "t_corrupt_s", "t_infer_s"]
PRED_FIELDS = ["model", "corruption", "severity", "seed", "idx", "label", "pred", "conf"]

_WDS: Optional[D.AudioDataset] = None


def _init_worker(ds, options=None):
    global _WDS
    _WDS = ds
    import aurobust.corruptions as C  # (registers the corruptions in the worker)

    if options:
        C.set_options(**options)


def _work(args):
    i, name, sev, seed = args
    from .corruptions import corrupt

    x = _WDS.load(i)
    if name == "clean":
        return x
    return corrupt(x, _WDS.sample_rate, name, sev, seed, key=clip_key(_WDS.items[i]))


def _append(path: Path, fields: List[str], rows: List[Dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def _read(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_config(path: str | Path) -> Dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run(cfg: Dict, out_dir: Optional[str | Path] = None, models: Optional[List[Mo.AudioClassifier]] = None) -> Path:
    """Run the benchmark described by ``cfg`` (see README for the keys).

    ``models`` may pass ready-made wrappers (e.g. :class:`~aurobust.models.TorchCallable`)
    in addition to those listed in ``cfg['models']``.
    """
    out = Path(out_dir or cfg.get("output_dir", "aurobust_results"))
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / f"config_{stamp}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    write_json(environment(cfg.get("repo_dir", ".")), out / f"environment_{stamp}.json")  # git commit + source hash
    seed_everything(int(cfg.get("global_seed", 0)))
    from .corruptions import reset_options, set_options

    reset_options()
    opts = set_options(**(cfg.get("corruption_options") or {}))
    if cfg.get("torch_threads"):
        import torch

        torch.set_num_threads(int(cfg["torch_threads"]))

    names = cfg.get("corruptions", "all")
    names = list_corruptions() if names in (None, "all") else list(names)
    sevs = list(cfg.get("severities", SEVERITIES))
    seeds = list(cfg.get("seeds", [0, 1, 2]))
    severity_table().query("corruption in @names").to_csv(out / "severity_table.csv", index=False)

    t0 = time.perf_counter()
    ds = D.build(cfg["dataset"])
    y = ds.labels
    _append_items = not (out / "dataset_items.csv").exists()
    if _append_items:
        _append(out / "dataset_items.csv", ["idx", "file", "label"],
                [dict(idx=i, file=clip_key(it), label=it["label"]) for i, it in enumerate(ds.items)])
    log(f"dataset {ds.name}: {len(ds)} clips, {len(ds.classes)} classes, sr={ds.sample_rate} ({ds.info})")

    mlist: List[Mo.AudioClassifier] = []
    for mc in cfg.get("models", []):
        tm = time.perf_counter()
        m = Mo.build(mc)
        mlist.append(m)
        log(f"loaded model {m.name} ({mc.get('id')}) in {time.perf_counter() - tm:.1f}s")
    mlist += list(models or [])
    maps = {}
    for m in mlist:
        m.bind(ds.classes)
        maps[m.name] = Mo.class_map(m.labels, ds.classes, m.label_map, m.unmapped_to)
        log(f"{m.name}: {len(m.labels)} model labels -> {int((maps[m.name].sum(1) > 0).sum())} mapped")

    mpath, ppath, rpath = out / "metrics.csv", out / "predictions.csv", out / "runtime.csv"
    done = {(r["model"], r["corruption"], int(r["severity"]), int(r["seed"])): r for r in _read(mpath)}
    conds = [("clean", 0, 0)] + [(c, s, sd) for c in names for s in sevs for sd in seeds]
    workers = int(cfg.get("workers", max(1, (os.cpu_count() or 2) // 2)))
    pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(ds, opts)) if workers > 1 else None
    if pool is None:
        _init_worker(ds, opts)
    log(f"corruption options: {opts}")
    try:
        for k, (name, sev, seed) in enumerate(conds):
            todo = [m for m in mlist if (m.name, name, sev, seed) not in done]
            if not todo:
                continue
            c = get_corruption(name) if name != "clean" else None
            fam = c.family if c else "clean"
            split = c.split if c else "clean"
            if c is not None and not c.stochastic and seed != seeds[0]:
                rows = []
                for m in todo:
                    src = done.get((m.name, name, sev, seeds[0]))
                    if src is None:
                        raise RuntimeError(f"missing seed-{seeds[0]} row for {m.name}/{name}/{sev}")
                    r = dict(src, seed=seed, copied=1, t_corrupt_s=0.0, t_infer_s=0.0)
                    rows.append(r)
                    done[(m.name, name, sev, seed)] = r
                _append(mpath, METRIC_FIELDS, rows)
                continue
            tc = time.perf_counter()
            tasks = [(i, name, sev, seed) for i in range(len(ds))]
            waves = list(pool.map(_work, tasks, chunksize=8)) if pool else [_work(t) for t in tasks]
            tc = time.perf_counter() - tc
            rt = [dict(step="corrupt", corruption=name, severity=sev, seed=seed, model="", n=len(ds), seconds=tc)]
            rows, preds = [], []
            for m in todo:
                ti = time.perf_counter()
                p = Mo.to_dataset_proba(m.predict_proba(waves, ds.sample_rate), maps[m.name])
                ti = time.perf_counter() - ti
                met = condition_metrics(p, y)
                r = dict(model=m.name, corruption=name, family=fam, split=split, severity=sev, seed=seed, copied=0,
                         t_corrupt_s=round(tc, 3), t_infer_s=round(ti, 3), **met)
                rows.append(r)
                done[(m.name, name, sev, seed)] = r
                rt.append(dict(step="infer", corruption=name, severity=sev, seed=seed, model=m.name, n=len(ds),
                               seconds=ti))
                am, cf = p.argmax(1), p.max(1)
                preds += [dict(model=m.name, corruption=name, severity=sev, seed=seed, idx=i, label=int(y[i]),
                               pred=int(am[i]), conf=round(float(cf[i]), 5)) for i in range(len(ds))]
                log(f"[{k + 1}/{len(conds)}] {m.name:28s} {name:16s} s{sev} seed{seed}: acc={met['acc']:.4f} "
                    f"ece={met['ece']:.4f} (corrupt {tc:.1f}s, infer {ti:.1f}s)")
            _append(mpath, METRIC_FIELDS, rows)
            _append(ppath, PRED_FIELDS, preds)
            _append(rpath, ["step", "corruption", "severity", "seed", "model", "n", "seconds"], rt)
    finally:
        if pool:
            pool.shutdown()
    log(f"run finished in {time.perf_counter() - t0:.1f}s (this invocation)")
    return out
