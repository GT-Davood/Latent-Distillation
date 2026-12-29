# Latent Distillation for Label-Efficient Multi-Label ECG Classification

Code for training and evaluating latent distillation on the four label sets of the paper.

Latent distillation transfers the inputs of a probe teacher to a compact network instead of its class predictions.
Every training record receives label-free targets: the whitened leading principal components of its MERL embedding and
a set of clinical features computed from the signal. Training has three steps:

1. **Stage A**: the network regresses the targets on all training records, without labels.
2. **Head transplant**: logistic probes are fitted on the targets of the labeled records and composed with the
   regression head, which gives the initial class head in closed form.
3. **Stage B**: the network is trained on the labels, with the regression loss kept on all records.

Inference uses the network alone, a ResNet1D with 0.47 million parameters that reads the signal at 100 Hz.

## Label sets

| Name | Dataset | Classes | Clinical features |
|---|---|---|---|
| `ptbxl` | PTB-XL | 5 diagnostic superclasses | 3 voltage criteria |
| `csn5` | Chapman-Shaoxing-Ningbo | 5 superclasses of ECGMatch | 58 measurements with class masks |
| `csn38` | Chapman-Shaoxing-Ningbo | 38 labels released with the split of MERL | 62 measurements, age and sex |
| `csn37` | Chapman-Shaoxing-Ningbo | 37 labels, each assigned by its own code alone | 62 measurements, age and sex |

The hyperparameters of each label set are in `latent_distillation/config.py`.

## Installation

The experiments were run with Python 3.13 and the package versions in `requirements.txt`.

```bash
pip install -r requirements.txt
```

For training on a GPU, install the CUDA build of PyTorch as described on [pytorch.org](https://pytorch.org/).

## Data

Download and unpack:

- [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
- [Chapman-Shaoxing-Ningbo 1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/)
- `chapman_train.csv`, `chapman_val.csv` and `chapman_test.csv` from
  [MERL](https://github.com/cheliu-computation/MERL-ICML2024/tree/main/finetune/data_split/chapman)
- the MERL checkpoint `res18_best_ckpt.pth`, from the link in the
  [MERL repository](https://github.com/cheliu-computation/MERL-ICML2024)

Then prepare each dataset once. This step resamples and standardizes the signals, computes the MERL embeddings and the
clinical features, and writes them to `data/`.

```bash
python prepare_data.py ptbxl --root PATH/ptb-xl-1.0.3 --merl PATH/res18_best_ckpt.pth
python prepare_data.py csn --root PATH/ecg-arrhythmia-1.0.0 --split PATH/chapman --merl PATH/res18_best_ckpt.pth
```

`--root` is the folder that contains `ptbxl_database.csv` (PTB-XL) or `WFDBRecords` (Chapman-Shaoxing-Ningbo).

The record numbers of the labeled training records at 1%, 5% and 10% are in `splits/`. On PTB-XL they were sampled by
patient with stratification over the superclasses. On Chapman-Shaoxing-Ningbo they follow the sampling of MERL,
`train_test_split(chapman_train, train_size=fraction, random_state=42)`.

## Training and evaluation

```bash
python train.py --label-set ptbxl --fraction 1 --seeds 0 1 2
python evaluate.py --label-set ptbxl --fraction 1
```

`--label-set` is `ptbxl`, `csn5`, `csn38` or `csn37`, and `--fraction` is 1, 5 or 10. `train.py` keeps the epoch with
the highest validation macro AUPRC and saves it to `runs/<label set>_<fraction>/seed<seed>.pt`. `evaluate.py` reports
the test metrics of every saved seed and their mean and standard deviation. The thresholds of the F1-score and of the
exact-match accuracy are chosen on the validation set.

## Results

Test macro AUPRC (%), mean ± standard deviation over seeds 0, 1 and 2:

| Label set | 1% | 5% | 10% |
|---|---|---|---|
| `ptbxl` | 75.19 ± 0.14 | 79.29 ± 0.22 | 80.71 ± 0.23 |
| `csn5` | 74.91 ± 0.06 | 80.47 ± 0.02 | 82.18 ± 0.26 |
| `csn38` | 29.33 ± 0.58 | 36.88 ± 0.15 | 40.52 ± 0.28 |
| `csn37` | 26.51 ± 0.26 | 33.98 ± 0.39 | 36.21 ± 0.37 |

Small differences are expected with other hardware or library versions.

## Citation

The reference will be added when the paper is published.

## License

This code is released under the GNU General Public License v3.0 (see `LICENSE`). The ECG encoder in
`latent_distillation/merl.py` is adapted from MERL, whose MIT license is in `LICENSE-MERL`. PTB-XL and
Chapman-Shaoxing-Ningbo are distributed by PhysioNet under their own licenses and are not included here.

## Acknowledgments

- The ECG encoder and the split of Chapman-Shaoxing-Ningbo come from
  [MERL](https://github.com/cheliu-computation/MERL-ICML2024) (MIT License).
- The network follows ResNet1D-Wang of
  [ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking) (GPL-3.0 License).
- The five superclasses of `csn5` are those of ECGMatch (Zhou et al., 2024).
