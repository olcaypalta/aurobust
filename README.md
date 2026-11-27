# AuRobust

Prepared by Olcay Palta (Bitlis Eren University).

Corruption-robustness benchmarking for audio classifiers. AuRobust adapts the ImageNet-C protocol
(Hendrycks & Dietterich, 2019) to audio classifiers and ships it as an installable package: it corrupts a labelled test set with 18 corruptions at five
severities, runs any number of models on every condition and reports accuracy, corruption error (CE),
mean CE (mCE), relative mCE, calibration (ECE) and the clean-to-corrupt gap.

What it adds over a plain augmentation library:

- **Device and transmission shifts**: MP3 and Opus round trips, an AMR-NB-like narrowband emulation,
  packet loss, jitter gaps, telephone band, band-limiting, aliasing resampling, bit-depth reduction, clipping.
- **Fixed severity schedule with stated units** (SNR dB, kbps, loss fraction, RT60 s, cutoff Hz), exported as
  a table. Not every unit is physical: the table says which ones are nominal encoder settings or relative to
  the clip peak or clip RMS (see *Units* below).
- **Versioned, hash-verified corrupted test sets**: every cached file has a SHA-256 in a manifest with the
  package version, seeds and corruption options, plus a SHA-256 of its samples, so a set can be regenerated
  and checked bit for bit.
- **Core / held-out family split**: tune on the `core` families, report on the `held_out` ones.
- **Report card**: CE / mCE / relative mCE per corruption, per family and per split, as CSV and a static HTML page,
  with 95% paired clip-bootstrap intervals (B = 1000, fixed seed) for every quantity and every model difference.
- **Canonical references**: versioned reference-model results for ESC-50 and Speech Commands ship with the
  package (`aurobust report <dir> --reference canonical`).

## Install

```bash
pip install -e ".[all]"        # numpy, scipy, soundfile, librosa, pandas, matplotlib, lameenc, torch, transformers
pytest -q                      # 132 tests
```

MP3 uses `lameenc` for encoding and libsndfile (>= 1.1, bundled with `soundfile`) for decoding; Opus uses
libopus through libsndfile. No ffmpeg is needed. If a codec is missing, `mp3`/`opus` fall back to a documented
pure-Python stand-in (band limit + mu-law); `aurobust.corruptions.CODEC_BACKEND` and `OPUS_AVAILABLE` tell you
which path is active.

## Quick start

```python
import aurobust as ar
from aurobust.datasets import load_audio

x, sr = load_audio("clip.wav")
y = ar.corrupt(x, sr, "opus", severity=4, seed=0)     # 12 kbps Opus round trip
ar.severity_table().to_csv("severities.csv")          # parameters of all 18 x 5 conditions
ar.list_corruptions(split="held_out")                 # channel + transmission families
```

Benchmark from a YAML file:

```bash
aurobust run --config examples/esc50_clap.yaml        # writes metrics.csv, predictions.csv, report.html
aurobust report aurobust_results/esc50_example        # rebuild tables and HTML
aurobust generate --config cfg.yaml --out corrupted/  # cache corrupted set + SHA-256 manifest
aurobust verify corrupted/ --config cfg.yaml          # check hashes and regenerate-and-compare audio
aurobust verify corrupted/ --source-dir clean/ --sr 16000 --atol 0   # same, from a <label>/<clip>.wav folder
aurobust report results/run --bootstrap 1000 --exclude-labels _unknown_ --out results/run_cmd_only
```

Tested with Python 3.12 on Windows 11 (the full test suite). Regeneration was also checked on Linux
(Python 3.12.3, the same pinned packages): 16 of 18 corruptions regenerate bit-exactly; `pitch_shift` and
`time_stretch` (librosa phase vocoder) differ by at most 4.8e-7 (SNR >= 120 dB). Other Python versions and
macOS are not tested yet.

Config keys: `dataset` (`type`: `esc50` | `speech_commands` | `folder` | `csv`, plus `subset`, `subset_seed`),
`models` (`type: hf` with a Hugging Face `id`, or `type: clap`; options `name`, `batch_size`, `label_map`,
`unmapped_to`, `prompt`), `reference_model`, `corruptions` (`all` or a list), `severities`, `seeds`,
`workers`, `torch_threads`, `output_dir`, `corruption_options` (see below). Your own PyTorch model: wrap it with
`aurobust.models.TorchCallable(fn, labels, sample_rate)` and pass it to `aurobust.benchmark.run(cfg, models=[...])`
(see `examples/custom_model.py`).

Runs are append-only and resumable: rerunning the same config skips finished conditions.
Deterministic corruptions (`seed-dependent = no` below) are computed once and copied to the other seeds.

## Corruptions and severities

| split | family | corruption | parameter (unit) | s1 | s2 | s3 | s4 | s5 | seed-dependent |
|---|---|---|---|---|---|---|---|---|---|
| core | noise | `gaussian_noise` | SNR (dB) | 30 | 20 | 10 | 5 | 0 | yes |
| core | noise | `pink_noise` | SNR (dB) | 30 | 20 | 10 | 5 | 0 | yes |
| core | noise | `background_noise` | SNR (dB) | 30 | 20 | 10 | 5 | 0 | yes |
| core | environment | `reverberation` | RT60 (s) | 0.2 | 0.4 | 0.7 | 1.0 | 1.5 | yes |
| core | environment | `echo` | delay (s), gain | 0.05, 0.3 | 0.10, 0.4 | 0.15, 0.5 | 0.20, 0.6 | 0.30, 0.7 | no |
| core | signal | `gain` | gain (dB) | -10 | -20 | -30 | -40 | -50 | no |
| core | signal | `pitch_shift` | shift (semitones, up or down) | 1 | 2 | 3 | 4 | 6 | yes |
| core | signal | `time_stretch` | rate factor (faster or slower) | 1.1 | 1.2 | 1.35 | 1.5 | 1.75 | yes |
| held_out | channel | `lowpass` | cutoff (Hz) | 4000 | 2500 | 1500 | 1000 | 500 | no |
| held_out | channel | `telephone` | band (Hz) + 8-bit mu-law | 200-4000 | 300-3400 | 400-3000 | 500-2500 | 600-2000 | no |
| held_out | channel | `resample` | rate, no anti-alias (Hz) | 11025 | 8000 | 6000 | 4000 | 3000 | no |
| held_out | channel | `bit_depth` | bits | 8 | 6 | 4 | 3 | 2 | no |
| held_out | channel | `clipping` | threshold (x peak) | 0.5 | 0.3 | 0.15 | 0.08 | 0.04 | no |
| held_out | transmission | `mp3` | bitrate (kbps) | 64 | 32 | 24 | 16 | 8 | no |
| held_out | transmission | `opus` | target bitrate (kbps) | 32 | 24 | 16 | 12 | 8 | no |
| held_out | transmission | `amr_nb_like` | bitrate (kbps) | 12.2 | 10.2 | 7.95 | 5.9 | 4.75 | no |
| held_out | transmission | `packet_loss` | lost 20 ms frames (fraction) | 0.02 | 0.05 | 0.10 | 0.20 | 0.30 | yes |
| held_out | transmission | `jitter` | silent 20-60 ms gaps per second | 1 | 2 | 4 | 6 | 8 | yes |

Notes. `background_noise` mixes a synthetic six-talker babble unless `ar.set_noise_dir(path)` points to recorded
noise. `reverberation` uses synthetic exponential-decay RIRs unless `ar.set_rir_dir(path)` points to measured
RIRs; their RT60 is estimated (Schroeder integration) and the closest ones are used per severity.
`amr_nb_like` is an emulation (8 kHz, sparse spectrum at the AMR-NB bit budget), not a bit-exact AMR codec.
Opus bitrates are libsndfile's VBR targets. The family split can be changed with `ar.set_family_split(...)`.
`time_stretch` and `jitter` crop their output to the input length, so part of the event can fall outside the clip.
`telephone` band-limits at the input rate (it does not resample to 8 kHz).

### Units

`severity_table()` has a `unit_kind` column:

- `physical`: an absolute quantity (cutoff Hz, rate Hz, RT60 s, echo delay, gain dB, semitones, stretch factor).
- `clip-RMS`: SNR against the RMS of the whole clip, so silent stretches lower the effective SNR of the event.
  `set_options(snr_mode="active")` measures the signal over active 20 ms frames instead (energy gate,
  P.56-like, not the P.56 algorithm).
- `peak-relative`: `bit_depth`, `clipping` and the mu-law step of `telephone` are scaled to the clip peak.
- `nominal`: `mp3`, `opus` and `amr_nb_like` kbps are encoder settings. The delivered MP3 and Opus bitrates
  (from the encoded size) and the internal sample rates are measured in
  `results/2026-11-27_revizyon1/codec_bitrate.csv`; e.g. Opus at a nominal 8 kbps gives about 8 kbps on 5 s
  ESC-50 clips but 14 kbps on 1 s Speech Commands clips (Ogg overhead). For `amr_nb_like` the kbps value only
  sets how many spectral bins are kept.
- `expected`: `packet_loss` and `jitter` are rates of a random process.

### Optional behaviour (off by default)

```python
ar.corruptions.set_options(packet_loss_model="gilbert_elliott", packet_loss_burst=3)  # bursty loss, same mean rate
ar.corruptions.set_options(snr_mode="active", active_threshold_db=40)                 # SNR over active frames
ar.corruptions.set_options(gain_quantize_bits=16)                                     # store gain output on a 16-bit grid
```

In a config: `corruption_options: {packet_loss_model: gilbert_elliott}`. With the defaults every corruption
gives the same samples as AuRobust 0.1.0. Options are written to the run log and to generated manifests,
and `verify` regenerates with the manifest's options.

## Metrics

For model f, corruption c, severities s = 1..5 and top-1 error E (reference model `ref`):

- CE_c = sum_s E^f_{s,c} / sum_s E^ref_{s,c}; mCE = mean over corruptions (also per family and per split).
- relative CE_c = sum_s (E^f_{s,c} - E^f_clean) / sum_s (E^ref_{s,c} - E^ref_clean); undefined (dropped and
  counted) when the reference loses less than `rel_floor` accuracy on c, averaged over severities
  (default 0.01 = one point; `--rel-floor 0` gives the 0.1.0 rule). The median over corruptions is reported too.
- ECE with 15 equal-width bins, computed per condition and then averaged; gap = clean accuracy - mean accuracy
  over all corrupted conditions; mean corruption error = 1 - mean corrupted accuracy (not normalised).
- Point estimates are over the whole test set and averaged over corruption seeds; `*_std` columns are the
  corruption-seed std (not a sampling interval). Sampling uncertainty comes from the paired bootstrap
  (`report_bootstrap_ci.csv`, `report_bootstrap_diff.csv`): one draw of resampling units per replicate shared by
  all models and conditions. From 0.2.0 the unit is the speaker (Speech Commands) or the source recording
  `src_file` (ESC-50) when the file names show it, because clips of one speaker or recording are correlated;
  `--boot-unit clip` gives the 0.1.0 clip bootstrap. Percentile 95% intervals for accuracy and mCE; for ECE and
  the signed gap use the basic interval (`lo_basic`, `hi_basic`). ECE is biased upwards under resampling, so
  compare ECE between models through the paired differences.
- Signed calibration gap (`clean_sgap`, `corrupt_sgap`, report column "conf. - acc."): mean confidence minus
  accuracy per condition, averaged like ECE; positive means overconfident. ECE alone does not show the sign.
- Deterministic corruptions are run for the first seed only; `metrics.csv` copies the row to the other seeds
  (`copied = 1`) and `predictions.csv` stores it once. The bootstrap reuses the first-seed predictions for
  those seeds in the same way.

## Canonical references

| dataset | reference model | clip set |
|---|---|---|
| ESC-50 | `laion/clap-htsat-unfused`, zero-shot, prompt "This is a sound of {}." | all 2000 clips, 44.1 kHz |
| Speech Commands v0.02 test | `superb/wav2vec2-base-superb-ks` | 1100-clip stratified subset, `subset_seed` 0, no `_silence_` |

The metrics rows are in `aurobust/references/` with a SHA-256 and the package versions of the run. CE values
are comparable across papers only on the same clip set, severities and corruption options; `report` warns
when the clip set differs. The clip lists of both references (`idx, file, label`) are in
`aurobust/references/*__items__v0.1.0.csv`, with their SHA-256 in `references.json`. The Speech Commands
reference holds only for this 1100-clip subset, not for the full test set.

## Provenance

`environment_<time>.json` of every run records the platform, package versions, the git commit (of the run
directory or of the package checkout) and `source_tree_sha256`: a SHA-256 of every source file of the
installed package, which identifies the code even when the run directory is not a git checkout.

## Cite

See `CITATION.cff`. Licence: MIT. Datasets are not redistributed: ESC-50 is CC BY-NC 3.0,
Speech Commands v0.02 is CC BY 4.0. The packaged reference files under `aurobust/references/` contain
per-clip results only, no audio.

## Changes

0.1.0 -> 0.2.0

- Bootstrap: resampling unit is the speaker (Speech Commands) or source recording (ESC-50) by default
  (`groups` argument, `infer_groups`, `report --boot-unit`); with one clip per group the replicates are
  identical to the 0.1.0 clip bootstrap. Within-model contrasts (`within_model`, `subset_mce`).
- Signed calibration gap (mean confidence - accuracy) in the bootstrap, `metrics.summary` and the report card.
- Fused CLAP: `is_longer=False` by default; the 0.1.0 random flag via `is_longer: random` or
  `aurobust run --clap-random-longer`.
- Relative CE floor: undefined when the reference loses less than `rel_floor` (default 0.01); `--rel-floor 0`
  gives the 0.1.0 rule.
- Manifests store `audio_sha256` (hash of the float32 samples); `verify --atol 0` checks bit-exact regeneration.
- `environment_*.json` records the package git commit and `source_tree_sha256`.
- Corruption outputs with default options are unchanged from 0.1.0.
