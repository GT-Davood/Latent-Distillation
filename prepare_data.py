"""Prepare a dataset for training.

Reads the raw records and writes to <out>/<dataset>:
    signals.npy         100 Hz signals, standardized by one mean and one standard deviation of the training records
    embeddings.npy      MERL embeddings of the 500 Hz signals
    features.npy        clinical features
    records.csv         patient and split of every record
    labels_<set>.csv    labels of each label set; records that the label set leaves out are absent

    python prepare_data.py ptbxl --root PATH/ptb-xl-1.0.3 --merl checkpoints/res18_best_ckpt.pth
    python prepare_data.py csn --root PATH/ecg-arrhythmia-1.0.0 --split PATH/chapman \\
        --merl checkpoints/res18_best_ckpt.pth
"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.io import loadmat
from scipy.signal import resample_poly
from tqdm import tqdm

from latent_distillation.clinical_features import MEASUREMENTS, measure, voltage_criteria
from latent_distillation.merl import load_merl, merl_input

PTBXL_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# SNOMED CT codes of the CSN superclasses of ECGMatch (Zhou et al., 2024)
CSN_SUPERCLASSES = {
    "CD": {6374002, 733534002, 713427006, 270492004, 713426002, 445118002, 164909002, 698252002, 59118001, 233917008,
           27885002, 195042002, 426183003, 251120003, 445211001, 65778007, 74390002},
    "AR": {164889003, 164890007, 426627000, 10370003, 427393009, 426177001, 427084000},
    "STTA": {111975006, 164934002, 59931005, 425419005, 425623009, 428750005, 55930002, 429622005, 164931005,
             164930006},
    "OA": {39732003, 251146004, 284470004, 365413008, 427172004, 164917005, 47665007, 63593006, 17338001, 164884008,
           164947007},
}
SINUS_RHYTHM = 426783006


# --- PTB-XL ---------------------------------------------------------------------------------------------------------
def ptbxl_tables(root):
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id").sort_index()
    statements = pd.read_csv(root / "scp_statements.csv", index_col=0)
    superclass = statements.loc[statements.diagnostic == 1.0, "diagnostic_class"].to_dict()
    present = db.scp_codes.map(lambda codes: {superclass.get(code) for code in ast.literal_eval(codes)})
    labels = pd.DataFrame({c: present.map(lambda s: int(c in s)) for c in PTBXL_CLASSES})
    records = pd.DataFrame({"patient_id": db.patient_id.astype(int),
                            "split": np.select([db.strat_fold <= 8, db.strat_fold == 9], ["train", "val"], "test")})
    return records, {"ptbxl": labels[labels.any(axis=1)]}, db


def read_ptbxl(root, name):
    return wfdb.rdsamp(str(root / name))[0]


def process_ptbxl(root, name):
    ecg = read_ptbxl(root, name)
    return ecg.astype(np.float32), voltage_criteria(ecg)


def embed_ptbxl(root, name):
    return merl_input(read_ptbxl(root, name).T)


# --- CSN ------------------------------------------------------------------------------------------------------------
def csn_tables(root, split_dir):
    parts = [pd.read_csv(split_dir / f"chapman_{s}.csv").assign(split=s) for s in ("train", "val", "test")]
    table = pd.concat(parts)
    table.index = table.ecg_path.str.extract(r"JS(\d+)\.mat", expand=False).astype(int)
    table = table.sort_index()
    names = [c for c in table.columns if c not in ("ecg_path", "age", "diagnose", "split")]
    codes = table.diagnose.map(lambda s: {code.strip() for code in s.split(",")})

    # 38 labels as released by MERL, and the same labels assigned by their own code alone. One of the latter has no
    # positive validation or test record and is removed, which leaves 37.
    exact = pd.DataFrame({c: codes.map(lambda s: int(c in s)) for c in names})
    exact = exact.loc[:, exact[table.split == "val"].any() & exact[table.split == "test"].any()]

    # 5 superclasses
    acronyms = pd.read_csv(root / "ConditionNames_SNOMED-CT.csv", encoding="utf-8-sig")
    snomed = dict(zip(acronyms.iloc[:, 0].str.strip(), acronyms.iloc[:, 2].astype(int)))
    codes = codes.map(lambda s: {snomed[code] for code in s})
    superclasses = pd.DataFrame({c: codes.map(lambda s: int(bool(s & group))) for c, group in CSN_SUPERCLASSES.items()})
    superclasses["NORM"] = codes.map(lambda s: int(s == {SINUS_RHYTHM}))

    records = pd.DataFrame({"patient_id": table.index, "split": table.split}, index=table.index)
    labels = {"csn38": table[names].astype(int), "csn37": exact, "csn5": superclasses[superclasses.any(axis=1)]}
    return records, labels, table.ecg_path.str.replace("/chapman/", "", regex=False)


def read_csn(root, name):
    """(12, 5000) analog-to-digital counts, 1000 per mV."""
    return loadmat(root / name)["val"]


def read_age_and_sex(header):
    age = sex = np.nan
    for line in header.read_text().splitlines():
        if line.startswith("#Age:"):
            age = pd.to_numeric(line[5:].strip(), errors="coerce")
            age = age if 0 < age < 110 else np.nan
        elif line.startswith("#Sex:"):
            sex = {"male": 1.0, "female": 0.0}.get(line[5:].strip().lower(), np.nan)
    return age, sex


def process_csn(root, name):
    ecg = read_csn(root, name).T / 1000.0
    features = measure(ecg.astype(np.float32))
    features["age"], features["sex"] = read_age_and_sex((root / name).with_suffix(".hea"))
    return resample_poly(ecg, 1, 5, axis=0).astype(np.float32), np.array([features[name] for name in MEASUREMENTS])


def embed_csn(root, name):
    return merl_input(read_csn(root, name).astype(np.float32))


# --------------------------------------------------------------------------------------------------------------------
def standardize(signals, train):
    """Scale all leads in place by one mean and one standard deviation, computed on the training rows."""
    size = train.size * signals[0].size
    chunks = np.array_split(train, 64)
    mean = sum(signals[c].sum(dtype=np.float64) for c in chunks) / size
    std = np.sqrt(sum(np.square(signals[c].astype(np.float64) - mean).sum() for c in chunks) / size)
    for c in np.array_split(np.arange(len(signals)), 64):
        signals[c] = (signals[c].astype(np.float64) - mean) / std


@torch.no_grad()
def embed(checkpoint, read, names, workers, batch_size=256):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, out = load_merl(checkpoint).to(device), []
    with ThreadPoolExecutor(workers) as pool:
        for i in tqdm(range(0, len(names), batch_size), desc="MERL embeddings"):
            batch = np.stack(list(pool.map(read, names[i:i + batch_size])))
            out.append(encoder(torch.from_numpy(batch).to(device)).cpu())
    return torch.cat(out).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["ptbxl", "csn"])
    parser.add_argument("--root", type=Path, required=True, help="folder of the unpacked PhysioNet release")
    parser.add_argument("--split", type=Path, help="folder with chapman_{train,val,test}.csv of MERL (CSN only)")
    parser.add_argument("--merl", type=Path, required=True, help="MERL checkpoint res18_best_ckpt.pth")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.dataset == "ptbxl":
        records, labels, db = ptbxl_tables(args.root)
        names, names_500 = list(db.filename_lr), list(db.filename_hr)
        process, read = process_ptbxl, embed_ptbxl
        train = np.flatnonzero((records.split == "train") & records.index.isin(labels["ptbxl"].index))
    else:
        if args.split is None:
            parser.error("csn needs --split")
        records, labels, paths = csn_tables(args.root, args.split)
        names = names_500 = list(paths)
        process, read = process_csn, embed_csn
        train = np.flatnonzero(records.split == "train")

    out = args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    records.to_csv(out / "records.csv", index_label="record_id")
    for name, table in labels.items():
        table.to_csv(out / f"labels_{name}.csv", index_label="record_id")

    signals, features = np.empty((len(names), 1000, 12), dtype=np.float32), []
    with ProcessPoolExecutor(args.workers) as pool:
        results = pool.map(partial(process, args.root), names, chunksize=64)
        for i, (signal, values) in enumerate(tqdm(results, total=len(names), desc="signals and features")):
            signals[i] = signal
            features.append(values)
    np.save(out / "features.npy", np.stack(features))
    standardize(signals, train)
    np.save(out / "signals.npy", signals)
    np.save(out / "embeddings.npy", embed(args.merl, partial(read, args.root), names_500, args.workers))


if __name__ == "__main__":
    main()
