"""Training configuration of each label set."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    dataset: str                    # "ptbxl" or "csn"
    features: str                   # "voltage": 3 voltage criteria
                                    # "masked": 58 measurements, each class probe reads those of its mask
                                    # "all": 62 measurements, age and sex, read by every class probe
    n_components: int = 16          # principal components of the MERL embedding

    # Stage A: regression of the latent targets on all training records
    epochs_a: int = 20
    batch_size_a: int = 128
    lr_a: float = 1e-2
    weight_decay_a: float = 1e-2

    # Head transplant: cross-fitted logistic probes
    probe_folds: int = 5
    probe_grid: tuple = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)

    # Stage B: joint training
    epochs_b: int = 40
    batch_size_b: int = 32          # labeled records per step
    unlabeled_ratio: int = 4        # unlabeled records per labeled record in a step
    lr_b: float = 1e-3
    weight_decay_b: float = 1e-2
    beta: float = 1.0               # weight of the latent loss
    dropout: float = 0.25


FINE_GRAINED = dict(dataset="csn", features="all", epochs_a=40, epochs_b=120, lr_b=0.004815573400076287,
                    weight_decay_b=0.025519289562282246, beta=0.3426976246682511, dropout=0.1)

CONFIGS = {
    "ptbxl": Config(dataset="ptbxl", features="voltage"),
    "csn5": Config(dataset="csn", features="masked"),
    "csn38": Config(**FINE_GRAINED),
    "csn37": Config(**FINE_GRAINED),
}
