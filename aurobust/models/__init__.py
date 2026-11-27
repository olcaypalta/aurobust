# AuRobust: model wrappers (Hugging Face, CLAP zero-shot, PyTorch callable)
# Prepared by Olcay Palta
"""Model wrappers with a common ``predict_proba`` interface.

* :class:`HFAudioClassifier` - any Hugging Face ``AutoModelForAudioClassification`` checkpoint
* :class:`CLAPZeroShot`      - CLAP text-audio zero-shot classification
* :class:`TorchCallable`     - any user callable mapping a waveform batch to logits or probabilities

Model labels are mapped onto dataset classes with :func:`class_map` (exact,
case-insensitive match, optional explicit ``label_map`` and a catch-all
``unmapped_to`` class); probabilities of model labels that land on the same
dataset class are summed.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..datasets import resample


def _norm(s: str) -> str:
    return s.strip().lower().replace(" ", "_")


class AudioClassifier:
    """Base class. Subclasses set ``name``, ``labels``, ``sample_rate`` and implement ``_predict``."""

    name: str = "model"
    labels: List[str] = []
    sample_rate: int = 16000
    batch_size: int = 16
    label_map: Optional[Dict[str, str]] = None
    unmapped_to: Optional[str] = None

    def bind(self, dataset_classes: Sequence[str]) -> None:  # hook for zero-shot models
        pass

    def _predict(self, waves: List[np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, waves: Sequence[np.ndarray], sr: int) -> np.ndarray:
        """Class probabilities (N x len(labels)) for waveforms recorded at ``sr``."""
        waves = [resample(np.asarray(w, dtype=np.float32), sr, self.sample_rate) for w in waves]
        out = [self._predict(waves[i:i + self.batch_size]) for i in range(0, len(waves), self.batch_size)]
        return np.concatenate(out, 0)


def class_map(model_labels: Sequence[str], dataset_classes: Sequence[str],
              label_map: Optional[Dict[str, str]] = None, unmapped_to: Optional[str] = None) -> np.ndarray:
    """0/1 matrix (n_model_labels x n_dataset_classes) that sends each model label to at most one class."""
    idx = {_norm(c): j for j, c in enumerate(dataset_classes)}
    lm = {_norm(k): _norm(v) for k, v in (label_map or {}).items()}
    M = np.zeros((len(model_labels), len(dataset_classes)), dtype=np.float32)
    for i, lab in enumerate(model_labels):
        t = lm.get(_norm(lab), _norm(lab))
        if t in idx:
            M[i, idx[t]] = 1.0
        elif unmapped_to is not None and _norm(unmapped_to) in idx:
            M[i, idx[_norm(unmapped_to)]] = 1.0
    if M.sum() == 0:
        raise ValueError("no model label matches a dataset class; pass label_map/unmapped_to")
    return M


def to_dataset_proba(p: np.ndarray, M: np.ndarray) -> np.ndarray:
    q = p @ M
    return q / np.clip(q.sum(1, keepdims=True), 1e-12, None)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class HFAudioClassifier(AudioClassifier):
    def __init__(self, model_id: str, name: Optional[str] = None, batch_size: int = 16, device: str = "cpu",
                 label_map: Optional[Dict[str, str]] = None, unmapped_to: Optional[str] = None):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.torch = torch
        self.model_id, self.name, self.batch_size, self.device = model_id, name or model_id.split("/")[-1], batch_size, device
        self.fe = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModelForAudioClassification.from_pretrained(model_id).to(device).eval()
        cfg = self.model.config
        self.labels = [cfg.id2label[i] for i in range(len(cfg.id2label))]
        self.sample_rate = int(getattr(self.fe, "sampling_rate", 16000))
        self.label_map, self.unmapped_to = label_map, unmapped_to

    def _predict(self, waves):
        inp = self.fe(waves, sampling_rate=self.sample_rate, return_tensors="pt", padding=True)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with self.torch.inference_mode():
            logits = self.model(**inp).logits
        return _softmax(logits.float().cpu().numpy())


class CLAPZeroShot(AudioClassifier):
    def __init__(self, model_id: str = "laion/clap-htsat-unfused", name: Optional[str] = None,
                 prompt: str = "This is a sound of {}.", batch_size: int = 16, device: str = "cpu",
                 class_names: Optional[Dict[str, str]] = None, feature_workers: int = 1,
                 gpu_features: bool = False, is_longer: Optional[bool] | str = False):
        import torch
        from transformers import ClapModel, ClapProcessor

        self.torch = torch
        self.model_id, self.name, self.prompt = model_id, name or model_id.split("/")[-1], prompt
        self.batch_size, self.device = batch_size, device
        self.processor = ClapProcessor.from_pretrained(model_id)
        self.model = ClapModel.from_pretrained(model_id).to(device).eval()
        self.sample_rate = int(self.processor.feature_extractor.sampling_rate)
        self.class_names = class_names or {}
        self.text_emb = None
        # CLAP feature extraction runs in NumPy on the CPU and dominates runtime on a GPU host;
        # feature_workers > 1 splits each batch over a fork-based process pool (Linux only).
        self.feature_workers, self._pool = int(feature_workers), None
        # gpu_features=True computes the same log-mel input with torch.stft on self.device
        # (checked against the Hugging Face extractor in tests/test_clap_gpu_features.py).
        self.gpu_features = bool(gpu_features)
        # Fused CLAP: the Hugging Face extractor sets is_longer=True for one random clip of every batch of
        # short clips, so predictions depend on batch composition and the NumPy global seed.
        # is_longer=False (default from 0.2.0) or True fixes the flag for every clip;
        # None or "random" keeps the Hugging Face behaviour (the 0.1.0 default, used for the E1 runs;
        # CLI: aurobust run --clap-random-longer).
        self.is_longer = None if is_longer in (None, "random") else bool(is_longer)

    @staticmethod
    def _emb(out):
        t = out if hasattr(out, "norm") else getattr(out, "pooler_output", None)
        if t is None:
            t = out[0]
        return t / t.norm(dim=-1, keepdim=True)

    def bind(self, dataset_classes):
        self.labels = list(dataset_classes)
        texts = [self.prompt.format(self.class_names.get(c, c.replace("_", " ").strip())) for c in self.labels]
        tok = self.processor.tokenizer(texts, padding=True, return_tensors="pt")
        with self.torch.inference_mode():
            self.text_emb = self._emb(self.model.get_text_features(**{k: v.to(self.device) for k, v in tok.items()}))

    def _predict(self, waves):
        if self.text_emb is None:
            raise RuntimeError("call bind(classes) first")
        inp = self._features(waves)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with self.torch.inference_mode():
            a = self._emb(self.model.get_audio_features(**inp))
            logits = self.model.logit_scale_a.exp() * a @ self.text_emb.T
        return _softmax(logits.float().cpu().numpy())


    def _features(self, waves):
        out = self._features_hf(waves)
        if self.is_longer is not None and "is_longer" in out:
            out["is_longer"] = self.torch.full_like(out["is_longer"], bool(self.is_longer))
        return out

    def _features_hf(self, waves):
        fe = self.processor.feature_extractor
        if self.gpu_features:
            return self._torch_features(waves)
        if self.feature_workers <= 1 or len(waves) < 2 * self.feature_workers:
            return fe(waves, sampling_rate=self.sample_rate, return_tensors="pt")
        import multiprocessing as mp
        if self._pool is None:
            global _CLAP_FE
            _CLAP_FE = fe
            self._pool = mp.get_context("fork").Pool(self.feature_workers)
        k = self.feature_workers
        parts = [list(waves[i::k]) for i in range(k)]
        outs = self._pool.starmap(_clap_fe_chunk, [(p, self.sample_rate) for p in parts])
        order = np.argsort(np.concatenate([np.arange(i, len(waves), k) for i in range(k)]))
        return {key: self.torch.from_numpy(np.concatenate([o[key] for o in outs])[order]) for key in outs[0]}


    def _torch_features(self, waves):
        """Torch re-implementation of ClapFeatureExtractor for clips no longer than ``nb_max_samples``.

        Mirrors the Hugging Face path: repeatpad padding, centred reflect-padded STFT with a periodic Hann
        window, power spectrum, mel projection, 10*log10 with a 1e-10 floor; 'fusion' models get the mel
        stacked four times and, as in the reference code, one random ``is_longer`` flag set per batch."""
        torch, fe = self.torch, self.processor.feature_extractor
        max_len, fusion = int(fe.nb_max_samples), fe.truncation == "fusion"
        if any(len(w) > max_len for w in waves):
            return fe(waves, sampling_rate=self.sample_rate, return_tensors="pt")
        batch = []
        for w in waves:
            w = np.asarray(w, dtype=np.float64)
            if fe.padding == "repeatpad" and 0 < len(w) < max_len:
                w = np.tile(w, int(max_len / len(w)))
            elif fe.padding == "repeat" and 0 < len(w) < max_len:
                w = np.tile(w, int(max_len / len(w)) + 1)[:max_len]
            batch.append(np.pad(w, (0, max_len - len(w))))
        dev = self.device
        x = torch.from_numpy(np.stack(batch)).to(dev)
        n_fft, hop = int(fe.fft_window_size), int(fe.hop_length)
        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float64, device=dev)
        spec = torch.stft(x, n_fft, hop_length=hop, win_length=n_fft, window=win, center=True,
                          pad_mode="reflect", return_complex=True).abs() ** 2
        filt = torch.from_numpy(np.asarray(fe.mel_filters if fusion else fe.mel_filters_slaney)).to(dev, torch.float64)
        mel = torch.clamp(torch.einsum("fm,bft->btm", filt, spec), min=1e-10)
        mel = (10.0 * torch.log10(mel)).float()
        if fusion:
            feats = mel[:, None].repeat(1, 4, 1, 1)
            is_longer = [[False] for _ in waves]
            is_longer[np.random.randint(0, len(waves))] = [True]
            return {"input_features": feats, "is_longer": torch.tensor(is_longer)}
        return {"input_features": mel[:, None], "is_longer": torch.zeros(len(waves), 1, dtype=torch.bool)}


_CLAP_FE = None


def _clap_fe_chunk(waves, sr):
    out = _CLAP_FE(waves, sampling_rate=sr, return_tensors="np")
    return {k: np.asarray(v) for k, v in out.items()}


class TorchCallable(AudioClassifier):
    """Wrap ``fn(batch: torch.Tensor[B, T]) -> logits`` (or probabilities if ``outputs='proba'``)."""

    def __init__(self, fn: Callable, labels: Sequence[str], sample_rate: int, name: str = "callable",
                 batch_size: int = 16, outputs: str = "logits"):
        self.fn, self.labels, self.sample_rate, self.name = fn, list(labels), int(sample_rate), name
        self.batch_size, self.outputs = batch_size, outputs

    def _predict(self, waves):
        import torch

        n = max(len(w) for w in waves)
        x = torch.from_numpy(np.stack([np.pad(w, (0, n - len(w))) for w in waves]))
        with torch.inference_mode():
            y = self.fn(x)
        y = y.detach().float().cpu().numpy() if hasattr(y, "detach") else np.asarray(y, dtype=np.float32)
        return y if self.outputs == "proba" else _softmax(y)


def build(cfg: Dict) -> AudioClassifier:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind in ("hf", "huggingface"):
        return HFAudioClassifier(cfg.pop("id"), **cfg)
    if kind == "clap":
        return CLAPZeroShot(cfg.pop("id", "laion/clap-htsat-unfused"), **cfg)
    raise ValueError(f"unknown model type {kind!r} (TorchCallable models are built in Python)")
