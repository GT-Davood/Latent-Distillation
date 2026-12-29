"""Label-free latent targets: whitened principal components of the MERL embedding and clinical features."""
import numpy as np

from .clinical_features import CLASS_MASKS, MEASUREMENTS, VOLTAGE_CRITERIA


def whitened_components(embeddings, pool, k):
    """The k leading principal components of the unit-norm embeddings, with unit variance on the pool."""
    z = embeddings.astype(np.float64)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    mean = z[pool].mean(0)
    _, s, vt = np.linalg.svd(z[pool] - mean, full_matrices=False)
    scale = np.sqrt(s[:k] ** 2 / len(pool))
    return (z - mean) @ vt[:k].T / scale


def standardize(features, pool, impute_and_clip):
    """Z-scores with the statistics of the pool.

    With impute_and_clip, undefined values are first replaced by the median and every feature is clipped to its 0.5th
    and 99.5th percentiles, all three computed on the defined values.
    """
    if impute_and_clip:
        median = np.nanmedian(features[pool], axis=0)
        low, high = np.nanpercentile(features[pool], [0.5, 99.5], axis=0)
        features = np.clip(np.where(np.isnan(features), median, features), low, high)
    # column-major: sums over contiguous memory are more accurate
    reference = np.asfortranarray(features[pool])
    std = reference.std(0)
    return (features - reference.mean(0)) / np.where(std > 0, std, 1.0)


def build_targets(data, config):
    """Targets t(x) of every record, the blocks of the latent loss, and the target columns that each class probe reads.

    The principal directions and all statistics are fitted on the training pool (labeled and unlabeled records).
    """
    pool = np.concatenate([data.rows["labeled"], data.rows["unlabeled"]])
    k = config.n_components
    available = VOLTAGE_CRITERIA if config.features == "voltage" else MEASUREMENTS
    names = available
    if config.features == "masked":
        used = set().union(*CLASS_MASKS.values())
        names = [name for name in available if name in used]
    features = data.features[:, [available.index(name) for name in names]]

    components = whitened_components(data.embeddings, pool, k)
    features = standardize(features, pool, impute_and_clip=config.features != "voltage")
    targets = np.concatenate([components, features], axis=1).astype(np.float32)

    d = k + len(names)
    blocks = [slice(0, d)] if config.features == "voltage" else [slice(0, k), slice(k, d)]
    if config.features == "masked":
        columns = [list(range(k)) + [k + names.index(name) for name in CLASS_MASKS[c]] for c in data.classes]
    else:
        columns = [list(range(d))] * len(data.classes)
    return targets, blocks, columns
