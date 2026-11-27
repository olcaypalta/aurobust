# AuRobust: loaders for ESC-50, Speech Commands and folder/CSV datasets
# Prepared by Olcay Palta
"""Dataset loaders: ESC-50, Speech Commands v2 (test split) and generic folder/CSV datasets.

Every loader returns an :class:`AudioDataset` with ``items`` (list of dicts with
``path`` and ``label``), ``classes`` and ``sample_rate`` (the rate clips are
loaded and corrupted at).
"""
from __future__ import annotations

import csv
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"
SC_TEST_URL = "http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz"
AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    from scipy.signal import resample_poly

    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_audio(path: str | Path, sr: Optional[int] = None) -> tuple[np.ndarray, int]:
    import soundfile as sf

    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr is not None and sr != fs:
        x, fs = resample(x, fs, sr), sr
    return x.astype(np.float32), int(fs)


@dataclass
class AudioDataset:
    name: str
    items: List[Dict]
    classes: List[str]
    sample_rate: int
    duration: Optional[float] = None  # pad/crop every clip to this many seconds
    info: Dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.items)

    @property
    def labels(self) -> np.ndarray:
        idx = {c: i for i, c in enumerate(self.classes)}
        return np.array([idx[it["label"]] for it in self.items])

    def load(self, i: int) -> np.ndarray:
        x, _ = load_audio(self.items[i]["path"], self.sample_rate)
        if self.duration:
            n = int(round(self.duration * self.sample_rate))
            x = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
        return x

    def subset(self, n: Optional[int] = None, seed: int = 0, stratified: bool = True) -> "AudioDataset":
        """Random (by default class-stratified) subset of ``n`` clips; deterministic given ``seed``."""
        if n is None or n >= len(self):
            return self
        rng = np.random.default_rng(seed)
        if stratified:
            by: Dict[str, List[int]] = {}
            for i, it in enumerate(self.items):
                by.setdefault(it["label"], []).append(i)
            share = n / len(self)
            pick: List[int] = []
            for lab in sorted(by):
                k = max(1, int(round(share * len(by[lab]))))
                pick += list(rng.choice(by[lab], size=min(k, len(by[lab])), replace=False))
            pick = sorted(pick)[:n] if len(pick) > n else sorted(pick)
        else:
            pick = sorted(rng.choice(len(self), size=n, replace=False))
        info = dict(self.info, subset_n=len(pick), subset_seed=seed, stratified=stratified)
        return AudioDataset(self.name, [self.items[i] for i in pick], self.classes, self.sample_rate,
                            self.duration, info)


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"[aurobust] downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def esc50(root: str | Path, folds: Optional[Sequence[int]] = None, download: bool = True,
          sample_rate: int = 44100) -> AudioDataset:
    """ESC-50 (Piczak, 2015). ``root`` holds (or receives) the extracted ``ESC-50-master`` folder."""
    root = Path(root)
    base = root if (root / "meta" / "esc50.csv").exists() else root / "ESC-50-master"
    if not (base / "meta" / "esc50.csv").exists():
        if not download:
            raise FileNotFoundError(f"ESC-50 not found under {root}")
        z = _download(ESC50_URL, root / "esc50.zip")
        with zipfile.ZipFile(z) as f:
            f.extractall(root)
        base = root / "ESC-50-master"
    rows = list(csv.DictReader(open(base / "meta" / "esc50.csv", encoding="utf-8")))
    if folds:
        rows = [r for r in rows if int(r["fold"]) in set(folds)]
    classes = sorted({r["category"] for r in rows}, key=lambda c: int(next(r["target"] for r in rows if r["category"] == c)))
    items = [dict(path=str(base / "audio" / r["filename"]), label=r["category"], fold=int(r["fold"])) for r in rows]
    return AudioDataset("esc50", items, classes, sample_rate, duration=5.0, info=dict(folds=list(folds or [])))


SC_COMMANDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]


def speech_commands(root: str | Path, include_silence: bool = False, include_unknown: bool = True,
                    download: bool = True) -> AudioDataset:
    """Speech Commands v0.02 official 12-class test set (Warden, 2018).

    ``_silence_`` clips are excluded by default because some models (e.g. 35-word
    classifiers) have no silence class.
    """
    root = Path(root)
    if not (root / "yes").exists():
        if not download:
            raise FileNotFoundError(f"Speech Commands test set not found under {root}")
        t = _download(SC_TEST_URL, root / "speech_commands_test_set_v0.02.tar.gz")
        with tarfile.open(t) as f:
            f.extractall(root, filter="data")
    classes = list(SC_COMMANDS) + (["_unknown_"] if include_unknown else []) + (["_silence_"] if include_silence else [])
    items = []
    for c in classes:
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in AUDIO_EXT or p.name.endswith(".wav.wav"):
                items.append(dict(path=str(p), label=c))
    return AudioDataset("speech_commands_v2", items, classes, 16000, duration=1.0,
                        info=dict(include_silence=include_silence, include_unknown=include_unknown))


def folder(root: str | Path, sample_rate: int = 16000, duration: Optional[float] = None) -> AudioDataset:
    """``root/<class_name>/*.wav`` layout."""
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items = [dict(path=str(p), label=c) for c in classes for p in sorted((root / c).rglob("*"))
             if p.suffix.lower() in AUDIO_EXT]
    return AudioDataset(root.name, items, classes, sample_rate, duration)


def from_csv(csv_path: str | Path, path_col: str = "path", label_col: str = "label", sample_rate: int = 16000,
             duration: Optional[float] = None, classes: Optional[List[str]] = None) -> AudioDataset:
    """CSV with a path column (absolute or relative to the CSV) and a label column."""
    csv_path = Path(csv_path)
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    items = []
    for r in rows:
        p = Path(r[path_col])
        items.append(dict(path=str(p if p.is_absolute() else csv_path.parent / p), label=r[label_col]))
    classes = classes or sorted({it["label"] for it in items})
    return AudioDataset(csv_path.stem, items, classes, sample_rate, duration)


def build(cfg: Dict) -> AudioDataset:
    """Build a dataset from a config dict (``type`` = esc50 | speech_commands | folder | csv)."""
    cfg = dict(cfg)
    kind = cfg.pop("type")
    n, seed = cfg.pop("subset", None), cfg.pop("subset_seed", 0)
    ds = {"esc50": esc50, "speech_commands": speech_commands, "folder": folder, "csv": from_csv}[kind](**cfg)
    return ds.subset(n, seed=seed)
