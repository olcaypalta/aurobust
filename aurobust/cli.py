# AuRobust: command line interface (run, report, table, generate, verify)
# Prepared by Olcay Palta
"""Command line interface: ``aurobust run|report|table|generate|verify``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="aurobust", description="Corruption-robustness benchmark for audio classifiers")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a benchmark from a YAML config")
    r.add_argument("--config", required=True)
    r.add_argument("--out", default=None, help="output directory (overrides config)")
    r.add_argument("--no-report", action="store_true")
    r.add_argument("--clap-random-longer", action="store_true",
                   help="fused CLAP: keep the Hugging Face random is_longer flag (0.1.0 behaviour)")
    q = sub.add_parser("report", help="build CSV tables and report.html from a results directory")
    q.add_argument("results_dir")
    q.add_argument("--reference", default=None, help="model name, or 'canonical' for the packaged reference")
    q.add_argument("--title", default=None)
    q.add_argument("--bootstrap", type=int, default=1000, help="paired clip-bootstrap replicates (0 = off)")
    q.add_argument("--boot-seed", type=int, default=0)
    q.add_argument("--rel-floor", type=float, default=0.01,
                   help="min. mean accuracy drop of the reference for relative CE to be defined (0.01 = 1 point)")
    q.add_argument("--exclude-labels", nargs="*", default=None, help="drop clips of these classes, e.g. _unknown_")
    q.add_argument("--out", default=None, help="write the report files here instead of results_dir")
    q.add_argument("--boot-unit", default="auto", choices=["auto", "clip"],
                   help="bootstrap unit: auto = speaker (Speech Commands) or src_file (ESC-50) when the file "
                        "names show it, else clip; clip = resample clips (0.1.0 behaviour)")
    t = sub.add_parser("table", help="export the severity table to CSV")
    t.add_argument("--out", default="severity_table.csv")
    g = sub.add_parser("generate", help="write a corrupted, hash-verified copy of a dataset")
    g.add_argument("--config", required=True, help="YAML with a 'dataset' block (and optional corruptions/seeds)")
    g.add_argument("--out", required=True)
    v = sub.add_parser("verify", help="check SHA-256 hashes of a generated set")
    v.add_argument("set_dir")
    v.add_argument("--config", default=None, help="dataset config to also regenerate and compare audio")
    v.add_argument("--source-dir", default=None,
                   help="folder <label>/<clip>.wav with the clean source clips (instead of --config)")
    v.add_argument("--sr", type=int, default=16000, help="sample rate for --source-dir")
    v.add_argument("--duration", type=float, default=None, help="pad/crop seconds for --source-dir")
    v.add_argument("--atol", type=float, default=1e-5, help="audio tolerance (0 = bit-exact)")
    v.add_argument("--no-files", action="store_true", help="skip the stored files (manifest only)")
    v.add_argument("--json-out", default=None, help="write the full result (per corruption) to this file")
    a = p.parse_args(argv)

    if a.cmd == "run":
        from .benchmark import load_config, run
        from .report import report

        cfg = load_config(a.config)
        if a.clap_random_longer:
            for m in cfg.get("models", []):
                if m.get("type") == "clap":
                    m["is_longer"] = "random"
        out = run(cfg, a.out)
        if not a.no_report:
            print(report(out, cfg.get("reference_model"), cfg.get("title")))
    elif a.cmd == "report":
        from .report import report

        print(report(a.results_dir, a.reference, a.title, bootstrap=a.bootstrap, boot_seed=a.boot_seed,
                     rel_floor=a.rel_floor, out_dir=a.out, exclude_labels=a.exclude_labels,
                     boot_unit=a.boot_unit))
    elif a.cmd == "table":
        from .corruptions import severity_table

        severity_table().to_csv(a.out, index=False)
        print(a.out)
    elif a.cmd == "generate":
        from . import datasets as D
        from .benchmark import load_config
        from .generator import generate

        from .corruptions import set_options

        cfg = load_config(a.config)
        set_options(**(cfg.get("corruption_options") or {}))
        names = cfg.get("corruptions")
        print(generate(D.build(cfg["dataset"]), a.out, None if names in (None, "all") else names,
                       cfg.get("severities", (1, 2, 3, 4, 5)), cfg.get("seeds", [0])))
    elif a.cmd == "verify":
        from . import datasets as D
        from .benchmark import load_config
        from .generator import verify_manifest

        from .utils import environment

        ds = D.build(load_config(a.config)["dataset"]) if a.config else None
        if a.source_dir:
            ds = D.folder(a.source_dir, a.sr, a.duration)
        res = verify_manifest(a.set_dir, ds, atol=a.atol, check_files=not a.no_files)
        short = {k: (v if not isinstance(v, list) else len(v)) for k, v in res.items() if k != "per_corruption"}
        print(json.dumps(short, indent=1))
        for name, st in res.get("per_corruption", {}).items():
            print(f"{name:16s} n={st['n']:3d} regen_hash_match={st['regen_hash_match']:3d} "
                  f"max_abs_diff={st['max_abs_diff']:.3g} min_snr_db={st['min_snr_db']:.1f}")
        if a.json_out:
            Path(a.json_out).write_text(json.dumps(dict(res, environment=environment()), indent=1, default=str),
                                        encoding="utf-8")
        return 0 if res["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
