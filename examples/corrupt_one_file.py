# AuRobust: example: corrupt one audio file at every severity
# Prepared by Olcay Palta
"""Corrupt one audio file at every severity of a few corruptions and write the results.
Run:  python examples/corrupt_one_file.py input.wav out_dir
"""
import sys
from pathlib import Path

import soundfile as sf

import aurobust as ar
from aurobust.datasets import load_audio

x, sr = load_audio(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in ["gaussian_noise", "reverberation", "telephone", "mp3", "opus", "packet_loss"]:
    for s in ar.SEVERITIES:
        sf.write(str(out / f"{name}_s{s}.wav"), ar.corrupt(x, sr, name, s, seed=0), sr, subtype="FLOAT")
ar.severity_table().to_csv(out / "severity_table.csv", index=False)
print("wrote", out)
