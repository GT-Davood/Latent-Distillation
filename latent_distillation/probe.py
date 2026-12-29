"""Probe teacher: one l2-regularized logistic regression per class on the latent targets."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def fit_probe(t, y, strength):
    """Logistic regression on standardized targets, returned as (w, b) in the original coordinates."""
    scaler = StandardScaler().fit(t)
    model = LogisticRegression(C=strength, max_iter=3000).fit(scaler.transform(t), y)
    w = model.coef_[0] / scaler.scale_
    return w, model.intercept_[0] - w @ scaler.mean_


def log_loss(y, logits):
    p = np.clip(1 / (1 + np.exp(-logits)), 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))


def cross_fit(t, y, folds, strength):
    """Out-of-fold log-loss at one regularization strength, and the mean of the fold probes."""
    logits, probes = np.zeros(len(y)), []
    for train, held_out in folds:
        w, b = fit_probe(t[train], y[train], strength)
        logits[held_out] = t[held_out] @ w + b
        probes.append((w, b))
    weights, biases = zip(*probes)
    return log_loss(y, logits), np.mean(weights, axis=0), np.mean(biases)


def fit_probes(t, y, patients, columns, grid, n_folds):
    """Fit the probe of every class on its own target columns.

    t: targets of the labeled records (n, d); y: labels (n, K); columns: K lists of target indices.
    Returns W (K, d), which is zero outside the columns of each class, and b (K,).
    """
    t, y = t.astype(np.float64), y.astype(np.float64)
    folds = list(GroupKFold(n_folds).split(t, groups=patients))
    W, b = np.zeros((y.shape[1], t.shape[1])), np.zeros(y.shape[1])
    for c, cols in enumerate(columns):
        if all(0 < y[train, c].sum() < len(train) for train, _ in folds):
            fits = [cross_fit(t[:, cols], y[:, c], folds, strength) for strength in grid]
            _, w, b[c] = min(fits, key=lambda fit: fit[0])
            W[c, cols] = w
        else:                                       # too few positives to cross-fit: smoothed class prior
            prior = (y[:, c].sum() + 0.5) / (len(y) + 1)
            b[c] = np.log(prior) - np.log1p(-prior)
    return W, b
