"""Streaming latency of SAM3 with and without the output gate on training operations of the two confirmation sets (stream_timing.py without the memory rule). Needs an otherwise idle machine.
usage: python january_timing.py OUT_JSON DATASET:TAG[,TAG...] ...
"""
import torch

import absent_gate as G
import stream_timing as T
import verified_memory as V
from src.data.extra_datasets import cataract_sequences, cholecinstance_sequences

T.MODES = ("P1", "P1_gate")
for dataset, sequences in (("cistrain", cholecinstance_sequences), ("cattrain", cataract_sequences)):
    V.LOADERS[dataset] = lambda root, sequences=sequences: sequences(root, "train")
    V.SETS[dataset] = G.SETS[dataset]

if __name__ == "__main__":
    torch.manual_seed(1)
    T.main()
