# AuRobust: built-in corruptions in five families with five severities
# Prepared by Olcay Palta
"""The 18 built-in corruptions in five families.

Severity parameters are listed in each ``register`` call and exported by
``aurobust.severity_table()``. All corruptions keep the input length.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
from scipy import signal as sps

from .base import OPTIONS, Corruption, fit_length, mix_at_snr, register, rms

SNR_LEVELS = (30, 20, 10, 5, 0)


# =============================================================== Noise
def _gaussian(x, sr, snr, rng):
    return mix_at_snr(x, rng.standard_normal(len(x)).astype(np.float32), snr, sr)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise by spectral shaping of white noise."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    y = np.fft.irfft(spec / np.sqrt(f), n)
    return (y / (np.std(y) + 1e-12)).astype(np.float32)


def _pink(x, sr, snr, rng):
    return mix_at_snr(x, pink_noise(len(x), rng), snr, sr)


_NOISE_DIR = os.environ.get("AUROBUST_NOISE_DIR")


def set_noise_dir(path: str | os.PathLike | None) -> None:
    """Use recorded background noise (wav/flac files) for ``background_noise``.

    When unset, a synthetic babble signal is generated instead.
    """
    global _NOISE_DIR
    _NOISE_DIR = None if path is None else str(path)


def synthetic_babble(n: int, sr: int, rng: np.random.Generator, talkers: int = 6) -> np.ndarray:
    """Speech-like babble: harmonic sources with drifting f0 and 3-6 Hz syllabic envelopes."""
    t = np.arange(n) / sr
    out = np.zeros(n)
    fmax = min(4000.0, sr / 2 - 100)
    for _ in range(talkers):
        f0 = rng.uniform(90, 250) * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(0.2, 1.0) * t + rng.uniform(0, 6.3)))
        phase = 2 * np.pi * np.cumsum(f0) / sr
        nh = int(fmax // 250)
        src = sum(np.cos(k * phase + rng.uniform(0, 6.3)) / k for k in range(1, nh + 1))
        rate = rng.uniform(3, 6)
        env = np.clip(np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.3)), 0, None) ** 2
        env *= np.clip(1 + 0.5 * rng.standard_normal(), 0.3, 2.0)
        out += src * env
    sos = sps.butter(4, [100, fmax], btype="band", fs=sr, output="sos")
    out = sps.sosfilt(sos, out)
    return (out / (np.std(out) + 1e-12)).astype(np.float32)


def _load_noise_file(n, sr, rng):
    import soundfile as sf

    files = sorted(p for p in Path(_NOISE_DIR).rglob("*") if p.suffix.lower() in {".wav", ".flac", ".ogg"})
    if not files:
        raise FileNotFoundError(f"no audio files in noise dir {_NOISE_DIR}")
    y, fs = sf.read(str(files[rng.integers(len(files))]), dtype="float32", always_2d=True)
    y = y.mean(1)
    if fs != sr:
        from math import gcd

        g = gcd(int(fs), int(sr))
        y = sps.resample_poly(y, sr // g, fs // g).astype(np.float32)
    if len(y) < n:
        y = np.tile(y, int(np.ceil(n / max(len(y), 1))))
    start = rng.integers(0, len(y) - n + 1)
    return y[start:start + n]


def _babble_at(n, sr, rng):
    if sr <= 16000:
        return synthetic_babble(n, sr, rng)
    from math import gcd

    m = int(np.ceil(n * 16000 / sr)) + 1
    g = gcd(16000, int(sr))
    y = sps.resample_poly(synthetic_babble(m, 16000, rng), sr // g, 16000 // g)
    return fit_length(y, n).astype(np.float32)


def _background(x, sr, snr, rng):
    noise = _load_noise_file(len(x), sr, rng) if _NOISE_DIR else _babble_at(len(x), sr, rng)
    return mix_at_snr(x, noise, snr, sr)


register(Corruption("gaussian_noise", "noise", _gaussian, SNR_LEVELS, "snr", "dB", unit_kind="clip-RMS",
                    description="additive white Gaussian noise"))
register(Corruption("pink_noise", "noise", _pink, SNR_LEVELS, "snr", "dB", unit_kind="clip-RMS",
                    description="additive 1/f (pink) noise"))
register(Corruption("background_noise", "noise", _background, SNR_LEVELS, "snr", "dB", unit_kind="clip-RMS",
                    description="babble mix (synthetic six-talker babble, or files from a user noise folder)"))


# =============================================================== Environment
def synthetic_rir(sr: int, rt60: float, rng: np.random.Generator) -> np.ndarray:
    """Direct path plus an exponentially decaying Gaussian tail (Sabine-style decay, -60 dB at rt60)."""
    n = int(sr * rt60 * 1.2)
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60)
    pre = int(0.003 * sr)  # 3 ms gap before the diffuse tail
    tail[:pre] = 0.0
    tail /= np.sqrt(np.sum(tail ** 2)) + 1e-12  # unit-energy tail => 0 dB direct-to-reverberant ratio
    h = tail
    h[0] = 1.0
    return h.astype(np.float32)


_RIR_DIR = os.environ.get("AUROBUST_RIR_DIR")
_RIR_CACHE: dict = {}


def set_rir_dir(path: str | os.PathLike | None) -> None:
    """Use measured room impulse responses (wav/flac) for ``reverberation``.

    The RT60 of every file is estimated once (Schroeder backward integration, T20
    extrapolated to 60 dB); at each severity a file is drawn among the three whose
    RT60 is closest to the target. When unset, synthetic RIRs are used.
    """
    global _RIR_DIR
    _RIR_DIR = None if path is None else str(path)
    _RIR_CACHE.clear()


def estimate_rt60(h: np.ndarray, sr: int) -> float:
    e = np.cumsum((h.astype(np.float64) ** 2)[::-1])[::-1]
    edc = 10 * np.log10(e / (e[0] + 1e-20) + 1e-20)
    i5, i25 = int(np.argmax(edc <= -5)), int(np.argmax(edc <= -25))
    if i25 <= i5:
        return float(len(h) / sr)
    return float(3.0 * (i25 - i5) / sr)


def _real_rir(sr, rt60, rng):
    import soundfile as sf

    key = (_RIR_DIR, sr)
    if key not in _RIR_CACHE:
        bank = []
        for f in sorted(p for p in Path(_RIR_DIR).rglob("*") if p.suffix.lower() in {".wav", ".flac"}):
            h, fs = sf.read(str(f), dtype="float32", always_2d=True)
            h = h[:, 0]
            if fs != sr:
                from math import gcd

                g = gcd(int(fs), int(sr))
                h = sps.resample_poly(h, sr // g, fs // g).astype(np.float32)
            h = h[int(np.argmax(np.abs(h))):]  # start at the direct path
            bank.append((estimate_rt60(h, sr), h / (np.max(np.abs(h)) + 1e-12)))
        if not bank:
            raise FileNotFoundError(f"no RIR files in {_RIR_DIR}")
        _RIR_CACHE[key] = bank
    bank = _RIR_CACHE[key]
    order = np.argsort([abs(r - rt60) for r, _ in bank])[:3]
    return bank[int(rng.choice(order))][1]


def _reverb(x, sr, rt60, rng):
    h = _real_rir(sr, rt60, rng) if _RIR_DIR else synthetic_rir(sr, rt60, rng)
    y = sps.fftconvolve(x, h)[: len(x)]
    return y * (rms(x) / rms(y))


def _echo(x, sr, p, rng):
    delay, gain = p
    d = int(delay * sr)
    y = x.astype(np.float64).copy()
    for k in (1, 2):
        if k * d < len(x):
            y[k * d:] += (gain ** k) * x[: len(x) - k * d]
    return y * (rms(x) / rms(y))


register(Corruption("reverberation", "environment", _reverb, (0.2, 0.4, 0.7, 1.0, 1.5), "rt60", "s",
                    description="convolution with a synthetic exponential-decay RIR (or a measured RIR from a user folder)"))
register(Corruption("echo", "environment", _echo,
                    ((0.05, 0.3), (0.10, 0.4), (0.15, 0.5), (0.20, 0.6), (0.30, 0.7)),
                    "(delay, gain)", "(s, linear)", stochastic=False,
                    description="two discrete echoes at delay and 2x delay"))


# =============================================================== Channel
def _lowpass(x, sr, fc, rng):
    fc = min(fc, 0.45 * sr)
    sos = sps.butter(8, fc, btype="low", fs=sr, output="sos")
    return sps.sosfiltfilt(sos, x)


def mu_law(x: np.ndarray, bits: int = 8, mu: float = 255.0) -> np.ndarray:
    peak = np.max(np.abs(x)) + 1e-12
    z = np.clip(x / peak, -1, 1)
    c = np.sign(z) * np.log1p(mu * np.abs(z)) / np.log1p(mu)
    q = np.round((c + 1) / 2 * (2 ** bits - 1)) / (2 ** bits - 1) * 2 - 1
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu * peak


def _telephone(x, sr, band, rng):
    lo, hi = band
    hi = min(hi, 0.45 * sr)
    sos = sps.butter(6, [lo, hi], btype="band", fs=sr, output="sos")
    return mu_law(sps.sosfiltfilt(sos, x), bits=8)


def _resample(x, sr, target, rng):
    """Naive rate reduction without anti-alias filter, then linear-interpolation upsampling."""
    if target >= sr:
        return x.copy()
    n = len(x)
    t_low = np.arange(0, n, sr / target)
    low = x[np.minimum(np.round(t_low).astype(int), n - 1)]
    return np.interp(np.arange(n), t_low, low)


def _bitdepth(x, sr, bits, rng):
    peak = np.max(np.abs(x)) + 1e-12
    levels = 2 ** (bits - 1)
    return np.round(x / peak * levels) / levels * peak


def _clipping(x, sr, frac, rng):
    peak = np.max(np.abs(x)) + 1e-12
    y = np.clip(x, -frac * peak, frac * peak)
    return y * (rms(x) / rms(y))


register(Corruption("lowpass", "channel", _lowpass, (4000, 2500, 1500, 1000, 500), "cutoff", "Hz",
                    stochastic=False, description="8th-order Butterworth low-pass (zero phase)"))
register(Corruption("telephone", "channel", _telephone,
                    ((200, 4000), (300, 3400), (400, 3000), (500, 2500), (600, 2000)), "band", "Hz",
                    stochastic=False, unit_kind="physical band, peak-relative mu-law",
                    description="band-pass at the input rate (no resampling to 8 kHz) plus 8-bit mu-law companding "
                                "scaled to the clip peak (G.711-like)"))
register(Corruption("resample", "channel", _resample, (11025, 8000, 6000, 4000, 3000), "rate", "Hz",
                    stochastic=False, description="decimation without anti-alias filter, linear upsampling"))
register(Corruption("bit_depth", "channel", _bitdepth, (8, 6, 4, 3, 2), "bits", "bit",
                    stochastic=False, unit_kind="peak-relative", description="uniform quantisation relative to clip peak"))
register(Corruption("clipping", "channel", _clipping, (0.5, 0.3, 0.15, 0.08, 0.04), "threshold", "x peak",
                    stochastic=False, unit_kind="peak-relative", description="hard clipping with RMS make-up gain"))


# =============================================================== Transmission
def _codec_backend() -> str:
    try:
        import lameenc  # noqa: F401
        import soundfile as sf

        if "MP3" in sf.available_formats():
            return "mp3"
    except Exception:
        pass
    return "fallback"


CODEC_BACKEND = _codec_backend()


def _align(ref: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Remove codec delay: lag in [0, max_lag] maximising the full-signal cross-correlation."""
    m = min(len(ref), len(y))
    c = sps.fftconvolve(y[:m], ref[:m][::-1])
    lag = int(np.argmax(c[m - 1: m + max_lag]))
    return fit_length(y[lag:], len(ref))


def mp3_encode(x, sr, kbps):
    """LAME encode exactly as the ``mp3`` corruption does; returns (bytes, scale)."""
    import lameenc

    peak = np.max(np.abs(x)) + 1e-12
    scale = 0.95 / peak if peak > 0.95 else 1.0
    pcm = np.clip(x * scale * 32767, -32768, 32767).astype(np.int16)
    enc = lameenc.Encoder()
    enc.set_bit_rate(int(kbps))
    enc.set_in_sample_rate(int(sr))
    enc.set_channels(1)
    enc.set_quality(2)
    return bytes(enc.encode(pcm.tobytes()) + enc.flush()), scale


def _mp3(x, sr, kbps, rng):
    if CODEC_BACKEND != "mp3":
        return _codec_fallback(x, sr, kbps)
    import soundfile as sf

    data, scale = mp3_encode(x, sr, kbps)
    y, fs = sf.read(io.BytesIO(data), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if fs != sr:
        from math import gcd

        g = gcd(int(fs), int(sr))
        y = sps.resample_poly(y, sr // g, fs // g)
    y = _align(x, y, max_lag=int(0.1 * sr)) / scale
    return y


def _codec_fallback(x, sr, kbps):
    """Pure-python stand-in when no MP3 encoder/decoder is present: bandwidth limit + 8-bit mu-law."""
    fc = min({64: 11000, 32: 7000, 24: 5500, 16: 4000, 8: 2500}.get(int(kbps), 4000), 0.45 * sr)
    sos = sps.butter(8, fc, btype="low", fs=sr, output="sos")
    return mu_law(sps.sosfiltfilt(sos, x), bits=6 if kbps <= 16 else 8)


def _opus_available() -> bool:
    try:
        import soundfile as sf

        return "OPUS" in sf.available_subtypes("OGG")
    except Exception:
        return False


OPUS_AVAILABLE = _opus_available()


def _rs(x, a, b):
    if a == b:
        return np.asarray(x)
    from math import gcd

    g = gcd(int(a), int(b))
    return sps.resample_poly(x, int(b) // g, int(a) // g)


def opus_encode(x, sr, kbps):
    """Ogg/Opus encode exactly as the ``opus`` corruption does; returns (bytes, scale, encoder rate)."""
    import soundfile as sf

    level = float(np.clip(1.0 - (kbps * 1000 - 6000) / 254000, 0.0, 1.0))
    fs = 48000 if sr > 24000 else (24000 if sr > 16000 else 16000)
    z = _rs(x, sr, fs).astype(np.float32)
    peak = np.max(np.abs(z)) + 1e-12
    scale = 0.95 / peak if peak > 0.95 else 1.0
    buf = io.BytesIO()
    sf.write(buf, z * scale, fs, format="OGG", subtype="OPUS", compression_level=level)
    return buf.getvalue(), scale, fs


def _opus(x, sr, kbps, rng):
    """Opus (libopus through libsndfile, Ogg container). libsndfile sets the VBR target
    bitrate from the compression level as about 6 + (1 - level) * 254 kbps."""
    if not OPUS_AVAILABLE:
        return _codec_fallback(x, sr, kbps)
    import soundfile as sf

    data, scale, fs = opus_encode(x, sr, kbps)
    y, fs2 = sf.read(io.BytesIO(data), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    y = _rs(y, fs2, sr)
    return _align(x, y, max_lag=int(0.05 * sr)) / scale


def _amr_like(x, sr, kbps, rng):
    """AMR-NB-like narrowband codec emulation (not bit-exact AMR): 8 kHz, 200-3400 Hz,
    20 ms frames, only the K strongest spectral bins kept (K from the bit budget,
    about 6 bits per kept bin), magnitudes quantised to 1.5 dB steps."""
    z = _rs(x, sr, 8000).astype(np.float64)
    sos = sps.butter(6, [200, 3400], btype="band", fs=8000, output="sos")
    z = sps.sosfiltfilt(sos, z)
    _, _, Z = sps.stft(z, fs=8000, nperseg=160, noverlap=80)
    k = max(1, int(kbps * 1000 * 0.02 / 6))
    mag, ph = np.abs(Z), np.angle(Z)
    thr = -np.sort(-mag, axis=0)[min(k, mag.shape[0]) - 1][None, :]
    mag = np.where(mag >= thr, mag, 0.0)
    db = np.round(20 * np.log10(mag + 1e-9) / 1.5) * 1.5
    mag = np.where(mag > 0, 10 ** (db / 20), 0.0)
    _, y = sps.istft(mag * np.exp(1j * ph), fs=8000, nperseg=160, noverlap=80)
    return fit_length(_rs(y, 8000, sr), len(x))


def gilbert_elliott_losses(nf: int, p: float, burst: float, rng: np.random.Generator) -> np.ndarray:
    """Two-state (good/bad) Markov loss pattern with stationary loss rate ``p`` and mean
    burst length ``burst`` frames: P(bad->good) = 1/burst, P(good->bad) = p / (burst (1 - p)).
    Frames are lost in the bad state only (simple Gilbert model); the first state is drawn
    from the stationary distribution."""
    if p <= 0 or nf == 0:
        return np.zeros(nf, bool)
    r = 1.0 / float(burst)
    q = min(1.0, p * r / max(1e-12, 1.0 - p))
    u = rng.random(nf)
    lost = np.empty(nf, bool)
    state = bool(u[0] < p)
    lost[0] = state
    for i in range(1, nf):
        state = bool(u[i] >= r) if state else bool(u[i] < q)
        lost[i] = state
    return lost


def _packet_loss(x, sr, p, rng):
    frame = int(0.02 * sr)
    nf = int(np.ceil(len(x) / frame))
    if OPTIONS["packet_loss_model"] == "gilbert_elliott":
        lost = gilbert_elliott_losses(nf, p, float(OPTIONS["packet_loss_burst"]), rng)
    else:
        lost = rng.random(nf) < p
    mask = np.repeat(~lost, frame)[: len(x)]
    return x * mask


def _jitter(x, sr, rate, rng):
    """Insert silent gaps (20-60 ms) at ``rate`` events per second; output cropped to input length."""
    n = len(x)
    k = rng.poisson(rate * n / sr)
    if k == 0:
        return x.copy()
    pos = np.sort(rng.integers(0, n, k))
    gaps = (rng.uniform(0.02, 0.06, k) * sr).astype(int)
    parts, last = [], 0
    for p_, g in zip(pos, gaps):
        parts.append(x[last:p_])
        parts.append(np.zeros(g, dtype=x.dtype))
        last = p_
    parts.append(x[last:])
    return fit_length(np.concatenate(parts), n)


register(Corruption("mp3", "transmission", _mp3, (64, 32, 24, 16, 8), "bitrate", "kbps", stochastic=False,
                    unit_kind="nominal", description="MP3 round trip (LAME via lameenc, decoded by libsndfile); fallback if unavailable"))
register(Corruption("opus", "transmission", _opus, (32, 24, 16, 12, 8), "bitrate", "kbps", stochastic=False,
                    unit_kind="nominal", description="Opus round trip (libopus via libsndfile, nominal VBR target); fallback if unavailable"))
register(Corruption("amr_nb_like", "transmission", _amr_like, (12.2, 10.2, 7.95, 5.9, 4.75), "bitrate", "kbps",
                    stochastic=False, unit_kind="nominal",
                    description="AMR-NB-like narrowband emulation (8 kHz, sparse spectrum), not bit-exact; "
                                "kbps only sets the number K of kept spectral bins"))
register(Corruption("packet_loss", "transmission", _packet_loss, (0.02, 0.05, 0.10, 0.20, 0.30), "loss",
                    "fraction", unit_kind="expected",
                    description="i.i.d. loss of 20 ms frames, zero filled (optional Gilbert-Elliott bursts)"))
register(Corruption("jitter", "transmission", _jitter, (1, 2, 4, 6, 8), "gaps_per_s", "1/s",
                    unit_kind="expected", crops=True, description="random silent gaps of 20-60 ms that shift the signal in time"))


# =============================================================== Signal
def _gain(x, sr, db, rng):
    y = x * (10 ** (db / 20.0))
    bits = OPTIONS["gain_quantize_bits"]
    if bits:  # absolute full-scale grid, as when the attenuated clip is stored as a PCM file
        q = 2 ** (int(bits) - 1)
        y = np.clip(np.round(y.astype(np.float64) * q), -q, q - 1) / q
    return y


def _pitch(x, sr, semitones, rng):
    import librosa

    sign = 1 if rng.random() < 0.5 else -1
    return librosa.effects.pitch_shift(x.astype(np.float32), sr=sr, n_steps=sign * semitones)


def _stretch(x, sr, factor, rng):
    import librosa

    rate = factor if rng.random() < 0.5 else 1.0 / factor
    return fit_length(librosa.effects.time_stretch(x.astype(np.float32), rate=rate), len(x))


register(Corruption("gain", "signal", _gain, (-10, -20, -30, -40, -50), "gain", "dB", stochastic=False,
                    description="level attenuation"))
register(Corruption("pitch_shift", "signal", _pitch, (1, 2, 3, 4, 6), "|semitones|", "st",
                    description="pitch shift up or down (direction drawn from the seed)"))
register(Corruption("time_stretch", "signal", _stretch, (1.1, 1.2, 1.35, 1.5, 1.75), "rate factor", "x", crops=True,
                    description="phase-vocoder stretch, faster or slower (drawn from the seed), length kept"))
