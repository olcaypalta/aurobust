# AuRobust: writes corrupted test sets with SHA-256 manifests and verifies them
# Prepared by Olcay Palta
"""Dataset-level corruption: in-memory iteration and versioned, hash-verified caches on disk.

A cached set is a folder ``<out>/<corruption>/s<severity>/seed<seed>/<clip>.wav``
(32-bit float WAV, so no clipping) plus ``manifest.json`` and ``manifest.csv``
holding the AuRobust version, the severity table, the seeds and one SHA-256 per
file. Corruptions are seeded per clip with the clip's file name, so the same set
is produced again from the same seed, independent of subset order.
Bit-exact equality is guaranteed for the same platform and library versions; across
platforms FFT/BLAS rounding may change the last bits, so :func:`verify_manifest`
also offers a tolerance check on the audio itself.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .corruptions import (DEFAULT_OPTIONS, SEVERITIES, corrupt, get_options, list_corruptions, reset_options,
                          set_options, severity_table)
from .datasets import AudioDataset
import hashlib

from .utils import package_versions, sha256_file, source_tree_hash


def clip_key(item: dict) -> str:
    return Path(item["path"]).name


def iter_corrupted(ds: AudioDataset, name: str, severity: int, seed: int,
                   waves: Optional[Sequence[np.ndarray]] = None) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (index, corrupted waveform) for every clip of ``ds``."""
    for i, it in enumerate(ds.items):
        x = waves[i] if waves is not None else ds.load(i)
        yield i, corrupt(x, ds.sample_rate, name, severity, seed, key=clip_key(it))


def generate(ds: AudioDataset, out_dir: str | Path, corruptions: Optional[Iterable[str]] = None,
             severities: Sequence[int] = SEVERITIES, seeds: Sequence[int] = (0,), overwrite: bool = False) -> Path:
    """Write corrupted copies of ``ds`` to ``out_dir`` with a SHA-256 manifest."""
    import soundfile as sf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = list(corruptions or list_corruptions())
    rows: List[dict] = []
    waves = [ds.load(i) for i in range(len(ds))]
    for name in names:
        for s in severities:
            for seed in seeds:
                d = out / name / f"s{s}" / f"seed{seed}"
                d.mkdir(parents=True, exist_ok=True)
                for i, y in iter_corrupted(ds, name, s, seed, waves):
                    f = d / (Path(ds.items[i]["path"]).stem.replace(".wav", "") + ".wav")
                    if overwrite or not f.exists():
                        sf.write(str(f), y, ds.sample_rate, subtype="FLOAT")
                    rows.append(dict(file=f.relative_to(out).as_posix(), sha256=sha256_file(f),
                                     audio_sha256=audio_sha256(sf.read(str(f), dtype="float32")[0]), corruption=name,
                                     severity=s, seed=seed, label=ds.items[i]["label"],
                                     source=clip_key(ds.items[i])))
    tab = severity_table()
    manifest = dict(aurobust_version=package_versions()["aurobust"], created=datetime.now().isoformat(timespec="seconds"),
                    dataset=ds.name, dataset_info=ds.info, n_clips=len(ds), sample_rate=ds.sample_rate,
                    corruptions=names, severities=list(severities), seeds=list(seeds),
                    severity_table=tab[tab.corruption.isin(names)].to_dict("records"),
                    corruption_options=get_options(), packages=package_versions(),
                    source_tree_sha256=source_tree_hash()["combined"], files=rows)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


def audio_sha256(y: np.ndarray) -> str:
    """SHA-256 of the samples as little-endian float32 (independent of the file header).

    The file-level SHA-256 covers the WAV header too, and libsndfile writes a PEAK chunk with a
    time stamp into float WAVs, so two regenerations of the same audio give different file
    hashes. The sample hash is what proves bit-exact regeneration.
    """
    return hashlib.sha256(np.ascontiguousarray(np.asarray(y, dtype="<f4")).tobytes()).hexdigest()


def verify_manifest(out_dir: str | Path, regenerate_from: Optional[AudioDataset] = None, atol: float = 1e-5,
                    check_files: bool = True) -> dict:
    """Check every file's SHA-256 against the manifest (integrity of a stored set).

    With ``regenerate_from`` (the clean source clips), every corrupted clip is also re-created
    from its seed on this machine and compared in two ways: the sample hash of the regenerated
    audio against the manifest's ``audio_sha256`` (or, for manifests written before that field
    existed, against the sample hash of the stored file) gives bit-exact reproduction
    (``regen_hash_mismatch``); the audio itself gives a tolerance check (max abs difference
    <= ``atol``, ``audio_mismatch``). ``per_corruption`` gives, for each corruption, the number of files,
    regenerated-hash matches, the max abs difference and the worst-case SNR (dB) of the
    regenerated audio against the stored audio. ``check_files=False`` skips the stored files
    (only the manifest is needed then), which is what a cross-platform check uses.
    """
    import soundfile as sf

    out = Path(out_dir)
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    bad_hash, bad_audio, missing, bad_regen = [], [], [], []
    per: dict = {}
    # regenerate with the options the set was made with (sets made before options existed used the defaults)
    saved = get_options()
    used = dict(DEFAULT_OPTIONS, **man.get("corruption_options", {}))
    reset_options()
    set_options(**used)
    try:
        _verify_rows(man, out, regenerate_from, atol, check_files, missing, bad_hash, bad_audio, bad_regen, per)
    finally:
        reset_options()
        set_options(**saved)
    ok = not (missing or bad_hash or bad_audio or bad_regen)
    return dict(n_files=len(man["files"]), missing=missing, hash_mismatch=bad_hash, audio_mismatch=bad_audio,
                regen_hash_mismatch=bad_regen, options_used=used, per_corruption=per, ok=ok)


def _verify_rows(man, out, regenerate_from, atol, check_files, missing, bad_hash, bad_audio, bad_regen, per):
    import soundfile as sf

    by_src = {clip_key(it): i for i, it in enumerate(regenerate_from.items)} if regenerate_from else {}
    cache: dict = {}
    for r in man["files"]:
        f = out / r["file"]
        have = f.exists()
        if check_files:
            if not have:
                missing.append(r["file"])
            elif sha256_file(f) != r["sha256"]:
                bad_hash.append(r["file"])
        if regenerate_from is None:
            continue
        i = by_src[r["source"]]
        if i not in cache:
            cache = {i: regenerate_from.load(i)}
        y = corrupt(cache[i], regenerate_from.sample_rate, r["corruption"], int(r["severity"]), int(r["seed"]),
                    key=r["source"])
        st = per.setdefault(r["corruption"], dict(n=0, regen_hash_match=0, max_abs_diff=0.0, min_snr_db=np.inf))
        st["n"] += 1
        z = sf.read(str(f), dtype="float32")[0] if have else None
        ref_h = r.get("audio_sha256") or (audio_sha256(z) if z is not None else None)
        if ref_h is not None and audio_sha256(y) == ref_h:
            st["regen_hash_match"] += 1
        else:
            bad_regen.append(r["file"])
        if z is not None:
            d = float(np.max(np.abs(z - y))) if len(z) == len(y) else np.inf
            st["max_abs_diff"] = max(st["max_abs_diff"], d)
            e = float(np.sum((z.astype(np.float64) - y) ** 2)) if len(z) == len(y) else np.inf
            snr = np.inf if e == 0 else 10 * np.log10(float(np.sum(z.astype(np.float64) ** 2)) / e + 1e-300)
            st["min_snr_db"] = min(st["min_snr_db"], snr)
            if d > atol:
                bad_audio.append(r["file"])


def load_cached(out_dir: str | Path, name: str, severity: int, seed: int) -> Tuple[List[np.ndarray], List[str]]:
    import soundfile as sf

    out = Path(out_dir)
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in man["files"] if r["corruption"] == name and int(r["severity"]) == severity
            and int(r["seed"]) == seed]
    return [sf.read(str(out / r["file"]), dtype="float32")[0] for r in rows], [r["label"] for r in rows]
