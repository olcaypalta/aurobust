# AuRobust: tests for the corruptions
# Prepared by Olcay Palta
import numpy as np
import pytest

import aurobust as ar
from aurobust.corruptions import CODEC_BACKEND, OPUS_AVAILABLE, estimate_rt60, make_rng
from aurobust.corruptions.families import synthetic_rir

SR = 16000


def tone(n=SR, sr=SR):
    t = np.arange(n) / sr
    return (0.3 * np.sin(2 * np.pi * 440 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


@pytest.mark.parametrize("name", ar.list_corruptions())
@pytest.mark.parametrize("sev", [1, 3, 5])
def test_shape_dtype_finite(name, sev):
    x = tone()
    y = ar.corrupt(x, SR, name, sev, seed=0)
    assert y.shape == x.shape and y.dtype == np.float32 and np.all(np.isfinite(y))


@pytest.mark.parametrize("name", ar.list_corruptions())
def test_deterministic(name):
    x = tone()
    assert np.array_equal(ar.corrupt(x, SR, name, 3, seed=7, key="a"), ar.corrupt(x, SR, name, 3, seed=7, key="a"))


@pytest.mark.parametrize("name", [n for n in ar.list_corruptions() if ar.get_corruption(n).stochastic])
def test_seed_changes_stochastic(name):
    x = tone()
    outs = [ar.corrupt(x, SR, name, 4, seed=s) for s in range(4)]  # pitch/time direction is a coin flip
    assert any(not np.array_equal(outs[0], o) for o in outs[1:])


@pytest.mark.parametrize("name", [n for n in ar.list_corruptions() if not ar.get_corruption(n).stochastic])
def test_deterministic_corruptions_ignore_seed(name):
    x = tone()
    assert np.array_equal(ar.corrupt(x, SR, name, 4, seed=0), ar.corrupt(x, SR, name, 4, seed=1))


def test_severity_zero_is_identity():
    x = tone()
    assert np.array_equal(ar.corrupt(x, SR, "gaussian_noise", 0), x)


@pytest.mark.parametrize("name", ["gaussian_noise", "pink_noise", "background_noise"])
def test_snr_calibrated(name):
    x = tone()
    for sev, snr in zip(ar.SEVERITIES, ar.get_corruption(name).params):
        y = ar.corrupt(x, SR, name, sev, seed=1)
        est = 10 * np.log10(np.sum(x.astype(np.float64) ** 2) / np.sum((y - x).astype(np.float64) ** 2))
        assert abs(est - snr) < 0.05


def test_noise_monotone_damage():
    x = tone()
    errs = [np.mean((ar.corrupt(x, SR, "gaussian_noise", s) - x) ** 2) for s in ar.SEVERITIES]
    assert all(a < b for a, b in zip(errs, errs[1:]))


def test_rt60_estimate_on_synthetic_rir():
    for rt in (0.2, 0.7, 1.5):
        assert abs(estimate_rt60(synthetic_rir(SR, rt, make_rng(rt)), SR) - rt) < 0.1 * rt


def test_real_rir_folder(tmp_path):
    import soundfile as sf

    for rt in (0.3, 0.9):
        sf.write(str(tmp_path / f"rir_{rt}.wav"), synthetic_rir(SR, rt, make_rng("r", rt)), SR)
    ar.set_rir_dir(tmp_path)
    try:
        y = ar.corrupt(tone(), SR, "reverberation", 1, seed=0)
        assert np.all(np.isfinite(y))
    finally:
        ar.set_rir_dir(None)


def test_noise_folder(tmp_path):
    import soundfile as sf

    sf.write(str(tmp_path / "n.wav"), np.random.default_rng(0).standard_normal(4000).astype(np.float32), SR)
    ar.set_noise_dir(tmp_path)
    try:
        y = ar.corrupt(tone(), SR, "background_noise", 3, seed=0)
        assert np.all(np.isfinite(y))
    finally:
        ar.set_noise_dir(None)


def test_lowpass_removes_high_band():
    x = np.random.default_rng(0).standard_normal(SR).astype(np.float32)
    y = ar.corrupt(x, SR, "lowpass", 5)  # 500 Hz
    X, Y = np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(SR, 1 / SR)
    assert Y[f > 2000].mean() < 0.01 * X[f > 2000].mean()


def test_packet_loss_fraction():
    x = np.ones(SR * 20, dtype=np.float32)
    y = ar.corrupt(x, SR, "packet_loss", 5, seed=3)  # loss = 0.30
    assert abs(np.mean(y == 0) - 0.30) < 0.05


def test_codec_backends_reported():
    assert CODEC_BACKEND in ("mp3", "fallback") and isinstance(OPUS_AVAILABLE, bool)


def test_severity_table_and_split():
    t = ar.severity_table()
    assert len(t) == 5 * len(ar.list_corruptions())
    assert set(t.split) == {"core", "held_out"}
    assert set(ar.list_corruptions(split="held_out")) == set(t[t.split == "held_out"].corruption)
    assert {"snr", "bitrate", "rt60", "cutoff", "loss"} <= set(t.parameter)
