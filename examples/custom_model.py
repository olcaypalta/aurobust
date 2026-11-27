# AuRobust: example: benchmark your own PyTorch model
# Prepared by Olcay Palta
"""Benchmark your own PyTorch model with AuRobust.

Any callable that maps a waveform batch (torch.Tensor [B, T]) to logits can be wrapped
with TorchCallable. Here a toy energy classifier on a folder dataset (root/<class>/*.wav).
Run:  python examples/custom_model.py path/to/folder_dataset
"""
import sys

import torch

from aurobust.benchmark import run
from aurobust.models import TorchCallable
from aurobust.report import report


class EnergyNet(torch.nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.fc = torch.nn.Linear(2, n_classes)

    def forward(self, x):
        feats = torch.stack([x.std(1).log1p(), x.abs().amax(1)], 1)
        return self.fc(feats)


if __name__ == "__main__":
    root = sys.argv[1]
    cfg = dict(dataset=dict(type="folder", root=root, sample_rate=16000), corruptions="all",
               severities=[1, 2, 3, 4, 5], seeds=[0, 1, 2], reference_model="energy-a", workers=2)
    from aurobust.datasets import folder

    classes = folder(root).classes
    torch.manual_seed(0)
    a = TorchCallable(EnergyNet(len(classes)).eval(), classes, 16000, name="energy-a")
    b = TorchCallable(EnergyNet(len(classes)).eval(), classes, 16000, name="energy-b")
    out = run(cfg, "aurobust_results/custom_model", models=[a, b])
    print(report(out))
