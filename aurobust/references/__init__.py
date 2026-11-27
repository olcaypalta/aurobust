# AuRobust: packaged canonical reference results for CE normalisation
# Prepared by Olcay Palta
"""Canonical reference models (versioned metrics.csv rows) for CE / mCE normalisation.

ESC-50: CLAP HTSAT unfused, zero-shot (laion/clap-htsat-unfused), all 2000 clips.
Speech Commands v2 test: wav2vec2-base-superb-ks, 1100-clip stratified subset (subset_seed 0).
Use ``aurobust report <dir> --reference canonical`` or :func:`load_reference`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

_DIR = Path(__file__).resolve().parent


def index() -> Dict:
    return json.loads((_DIR / "references.json").read_text(encoding="utf-8"))


def load_reference(dataset: str) -> Tuple[pd.DataFrame, Dict]:
    """(metrics rows, metadata) of the canonical reference for ``dataset`` ('esc50' or 'speech_commands')."""
    idx = index()
    if dataset not in idx:
        raise KeyError(f"no canonical reference for dataset {dataset!r}; available: {sorted(idx)}")
    meta = idx[dataset]
    return pd.read_csv(_DIR / meta["file"]), meta
