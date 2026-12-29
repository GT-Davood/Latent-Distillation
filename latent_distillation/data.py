"""Prepared records, labels and splits of a label set."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import CONFIGS
from .model import CROP

SPLITS = Path(__file__).resolve().parents[1] / "splits"


@dataclass
class ECGData:
    signals: np.ndarray             # (record, time, lead), 100 Hz, standardized
    embeddings: np.ndarray          # (record, 256) MERL embeddings
    features: np.ndarray            # (record, clinical feature)
    labels: np.ndarray              # (record, class)
    classes: list
    patients: np.ndarray
    rows: dict                      # "labeled", "unlabeled", "val", "test" -> row indices


def load_data(label_set, fraction, data_dir="data"):
    """fraction: percentage of labeled training records (1, 5 or 10)."""
    dataset = CONFIGS[label_set].dataset
    root = Path(data_dir) / dataset
    labels = pd.read_csv(root / f"labels_{label_set}.csv", index_col="record_id")
    records = pd.read_csv(root / "records.csv", index_col="record_id")
    keep = records.index.get_indexer(labels.index)          # records without a class of the label set are left out
    records = records.iloc[keep]

    split = records["split"].to_numpy()
    labeled = records.index.isin(np.loadtxt(SPLITS / f"{dataset}_{fraction}.txt", dtype=int))
    rows = {"labeled": np.flatnonzero(labeled), "unlabeled": np.flatnonzero((split == "train") & ~labeled),
            "val": np.flatnonzero(split == "val"), "test": np.flatnonzero(split == "test")}
    return ECGData(signals=np.load(root / "signals.npy", mmap_mode="r")[keep],
                   embeddings=np.load(root / "embeddings.npy")[keep],
                   features=np.load(root / "features.npy")[keep],
                   labels=labels.to_numpy(np.float32), classes=list(labels.columns),
                   patients=records["patient_id"].to_numpy(), rows=rows)


class CropDataset(Dataset):
    """A random 2.5 s crop of a record, and the position of the record in `rows`.

    `draws` offsets are drawn per crop and the first one is used. The experiments of the paper drew two for the
    unlabeled records, which only changes the random sequence of the crops.
    """

    def __init__(self, signals, rows, seed, draws=1):
        self.signals, self.rows, self.draws = signals, rows, draws
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        record = self.signals[self.rows[i]]
        start = self.rng.integers(0, len(record) - CROP, size=self.draws)[0]
        return torch.tensor(record[start:start + CROP].T), i
