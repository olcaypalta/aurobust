# AuRobust: seeding, environment capture and small helpers
# Prepared by Olcay Palta
"""Seeding, environment capture and small helpers."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

TRACKED_PACKAGES = ["aurobust", "numpy", "scipy", "soundfile", "librosa", "lameenc", "torch", "transformers",
                    "pandas", "matplotlib", "pyyaml"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def package_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for p in TRACKED_PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    if out.get("aurobust") is None:
        from . import __version__

        out["aurobust"] = __version__ + " (source tree)"
    import soundfile as sf

    out["libsndfile"] = sf.__libsndfile_version__
    return out


def git_commit(path: str | Path = ".") -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(path), stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return None


def source_tree_hash(root: str | Path | None = None) -> dict:
    """SHA-256 of every ``*.py`` file of the installed ``aurobust`` package (sorted by relative
    path) and one combined hash. Recorded with every run so that the code state is known even
    when the run directory is not a git checkout (e.g. a copied tree on a cloud pod)."""
    root = Path(root) if root else Path(__file__).resolve().parent
    files = {}
    for f in sorted(root.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        # hash with normalised line endings so a Windows and a Linux checkout agree
        files[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in files.items()).encode()).hexdigest()
    return dict(combined=combined, files=files)


def git_dirty(path: str | Path = ".") -> bool | None:
    """True if the git checkout has uncommitted changes, None outside a checkout."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(path), stderr=subprocess.DEVNULL,
                                      text=True)
    except Exception:
        return None
    return bool(out.strip())


def git_commit_of_package() -> str | None:
    """Commit of the git checkout that contains the installed package, if any."""
    return git_commit(Path(__file__).resolve().parent)


def environment(path: str | Path = ".") -> dict:
    try:
        import torch

        threads = torch.get_num_threads()
    except ImportError:
        threads = None
    return dict(time=datetime.now().isoformat(timespec="seconds"), platform=platform.platform(),
                python=platform.python_version(), processor=platform.processor(), cpu_count=os.cpu_count(),
                torch_threads=threads, git_commit=git_commit(path) or git_commit_of_package(),
                git_dirty=git_dirty(Path(__file__).resolve().parent),
                source_tree_sha256=source_tree_hash(), packages=package_versions())


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_json(obj, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


@contextmanager
def timer():
    t = [time.perf_counter(), None]
    yield t
    t[1] = time.perf_counter() - t[0]


class Logger:
    """Appends to ``log.txt`` (never truncates) and echoes to stdout."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
