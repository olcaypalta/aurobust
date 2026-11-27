# AuRobust: corruption registry, seeding and the corrupt() entry point
# Prepared by Olcay Palta
"""Corruption registry, seeding and the waveform-level ``corrupt`` entry point."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence

import numpy as np

SEVERITIES = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class Corruption:
    """A named corruption with five calibrated severity levels.

    ``fn(wave, sr, param, rng)`` returns a float32 waveform of the same length.
    ``params[s-1]`` is the parameter used at severity ``s``.
    """

    name: str
    family: str
    fn: Callable[..., np.ndarray]
    params: Sequence
    param_name: str
    unit: str = ""
    stochastic: bool = True
    description: str = ""
    extra: Dict = field(default_factory=dict)
    #: what the severity unit means: 'physical' (absolute quantity, e.g. Hz, s, dB of gain),
    #: 'clip-RMS' (SNR against the whole-clip RMS, or the active-frame RMS with
    #: ``set_options(snr_mode='active')``), 'peak-relative' (relative to the clip peak),
    #: 'nominal' (an encoder or emulation setting; the delivered quantity can differ,
    #: e.g. the measured bitrate of a VBR codec), 'expected' (mean of a random process)
    unit_kind: str = "physical"
    #: True if the corruption can push audio out of the clip (output cropped to input length)
    crops: bool = False

    @property
    def split(self) -> str:
        """'core' (tune on these) or 'held_out' (report on these), by family."""
        return FAMILY_SPLIT.get(self.family, "core")

    def param(self, severity: int):
        if severity not in SEVERITIES:
            raise ValueError(f"severity must be in {SEVERITIES}, got {severity}")
        return self.params[severity - 1]


_REGISTRY: Dict[str, Corruption] = {}

#: Optional behaviour switches. The defaults reproduce AuRobust 0.1.0 bit for bit.
#: ``packet_loss_model``: 'bernoulli' (i.i.d. frame loss) or 'gilbert_elliott' (bursty loss
#: with the same mean loss rate and mean burst length ``packet_loss_burst`` frames).
#: ``snr_mode``: 'clip' (signal power = whole-clip RMS) or 'active' (signal power over
#: frames within ``active_threshold_db`` of the loudest 20 ms frame, P.56-like).
#: ``gain_quantize_bits``: None or e.g. 16, to store the attenuated clip on an absolute
#: 16-bit full-scale grid (as a 16-bit file would) instead of in float.
DEFAULT_OPTIONS: Dict = {"packet_loss_model": "bernoulli", "packet_loss_burst": 3.0, "snr_mode": "clip",
                         "active_threshold_db": 40.0, "gain_quantize_bits": None}
OPTIONS: Dict = dict(DEFAULT_OPTIONS)


def set_options(**kw) -> Dict:
    """Change optional corruption behaviour (see ``DEFAULT_OPTIONS``); returns the active options.

    Call ``set_options()`` with no argument after ``reset_options()`` to restore the defaults.
    Options are part of the condition definition: record them (the benchmark and generator do).
    """
    for k, v in kw.items():
        if k not in DEFAULT_OPTIONS:
            raise KeyError(f"unknown option {k!r}; known: {sorted(DEFAULT_OPTIONS)}")
        if k == "packet_loss_model" and v not in ("bernoulli", "gilbert_elliott"):
            raise ValueError("packet_loss_model must be 'bernoulli' or 'gilbert_elliott'")
        if k == "snr_mode" and v not in ("clip", "active"):
            raise ValueError("snr_mode must be 'clip' or 'active'")
        if k == "packet_loss_burst" and float(v) < 1:
            raise ValueError("packet_loss_burst (mean burst length in frames) must be >= 1")
        OPTIONS[k] = v
    return dict(OPTIONS)


def reset_options() -> Dict:
    OPTIONS.clear()
    OPTIONS.update(DEFAULT_OPTIONS)
    return dict(OPTIONS)


def get_options() -> Dict:
    return dict(OPTIONS)


def non_default_options() -> Dict:
    return {k: v for k, v in OPTIONS.items() if DEFAULT_OPTIONS.get(k) != v}

#: Default family split. Users tune or select models on 'core' families and report
#: robustness on 'held_out' families (device and transmission shifts), so that the
#: held-out score is not inflated by tuning on the same corruptions.
FAMILY_SPLIT: Dict[str, str] = {"noise": "core", "environment": "core", "signal": "core",
                                "channel": "held_out", "transmission": "held_out"}


def set_family_split(mapping: Dict[str, str]) -> None:
    """Override the core / held-out tag of families, e.g. ``{"signal": "held_out"}``."""
    for fam, sp in mapping.items():
        if sp not in ("core", "held_out"):
            raise ValueError("split must be 'core' or 'held_out'")
        FAMILY_SPLIT[fam] = sp


def register(c: Corruption) -> Corruption:
    if c.name in _REGISTRY:
        raise KeyError(f"corruption '{c.name}' already registered")
    if len(c.params) != len(SEVERITIES):
        raise ValueError(f"{c.name}: need {len(SEVERITIES)} severity parameters")
    _REGISTRY[c.name] = c
    return c


def get_corruption(name: str) -> Corruption:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown corruption '{name}'. Available: {list_corruptions()}") from None


def list_corruptions(family: str | None = None, split: str | None = None) -> List[str]:
    return [n for n, c in _REGISTRY.items()
            if (family is None or c.family == family) and (split is None or c.split == split)]


def list_families() -> List[str]:
    out: List[str] = []
    for c in _REGISTRY.values():
        if c.family not in out:
            out.append(c.family)
    return out


def make_rng(*keys) -> np.random.Generator:
    """Deterministic generator from arbitrary keys (stable across processes and platforms)."""
    h = hashlib.sha256("|".join(str(k) for k in keys).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def corrupt(wave: np.ndarray, sr: int, name: str, severity: int, seed: int = 0, key=None) -> np.ndarray:
    """Apply corruption ``name`` at ``severity`` (1-5) to a mono waveform.

    The output is deterministic given (name, severity, seed, key). ``key`` lets a
    dataset generator give every clip its own random stream (e.g. the clip index).
    Severity 0 returns the clean input.
    """
    x = np.asarray(wave, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError("corrupt() expects a mono 1-D waveform")
    if severity == 0:
        return x.copy()
    c = get_corruption(name)
    rng = make_rng(name, severity, seed, key)
    y = c.fn(x, int(sr), c.param(severity), rng)
    y = np.asarray(y, dtype=np.float32)
    if y.shape != x.shape:
        raise RuntimeError(f"{name} changed length {x.shape} -> {y.shape}")
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def severity_table() -> "pandas.DataFrame":  # noqa: F821
    """One row per (corruption, severity) with the parameter value."""
    import pandas as pd

    rows = []
    for c in _REGISTRY.values():
        for s in SEVERITIES:
            p = c.param(s)
            rows.append(
                dict(split=c.split, family=c.family, corruption=c.name, severity=s, parameter=c.param_name,
                     value=str(p) if isinstance(p, (tuple, list)) else p, unit=c.unit, unit_kind=c.unit_kind,
                     stochastic=c.stochastic, crops=c.crops, description=c.description)
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- helpers
def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def active_rms(x: np.ndarray, sr: int, threshold_db: float = 40.0, frame_s: float = 0.02) -> float:
    """RMS over the 20 ms frames whose energy is within ``threshold_db`` of the loudest frame.

    A simple energy gate in the spirit of ITU-T P.56 active speech level (not the P.56
    algorithm itself): silent stretches no longer dilute the signal power.
    """
    f = max(1, int(frame_s * sr))
    n = len(x) // f
    if n < 2:
        return rms(x)
    e = np.mean(np.square(x[: n * f].astype(np.float64)).reshape(n, f), 1)
    keep = e >= e.max() * 10 ** (-threshold_db / 10)
    return float(np.sqrt(e[keep].mean() + 1e-12))


def mix_at_snr(x: np.ndarray, noise: np.ndarray, snr_db: float, sr: int | None = None) -> np.ndarray:
    """Scale ``noise`` so that 10*log10(P_x / P_n) = snr_db and add it.

    P_x is the whole-clip power by default; with ``set_options(snr_mode='active')`` and a
    sample rate it is the active-frame power (:func:`active_rms`). P_n is always the
    whole-clip noise power (the noise is stationary over the clip).
    """
    if OPTIONS["snr_mode"] == "active" and sr is not None:
        px = active_rms(x, sr, float(OPTIONS["active_threshold_db"]))
    else:
        px = rms(x)
    pn = rms(noise)
    if px < 1e-6:  # silent clip: add noise at an absolute level
        px = 1e-3
    g = px / (pn * 10 ** (snr_db / 20.0))
    return x + g * noise


def fit_length(y: np.ndarray, n: int) -> np.ndarray:
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)))
