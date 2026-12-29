"""Multi-label metrics, in percent."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def macro(score, y, p):
    """Mean of a per-class score over the classes that have both positive and negative records."""
    return 100 * np.mean([score(y[:, c], p[:, c]) for c in range(y.shape[1]) if 0 < y[:, c].sum() < len(y)])


def macro_auprc(y, p):
    return macro(average_precision_score, y, p)


def best_thresholds(y, p):
    """Per class, the threshold t for which the rule p >= t has the highest F1-score."""
    thresholds = np.empty(y.shape[1])
    for c in range(y.shape[1]):
        order = np.argsort(-p[:, c], kind="stable")
        scores, true_pos = p[order, c], np.cumsum(y[order, c])
        f1 = 2 * true_pos / (np.arange(1, len(y) + 1) + y[:, c].sum())
        last_of_tie = np.append(scores[1:] != scores[:-1], True)
        thresholds[c] = scores[np.argmax(np.where(last_of_tie, f1, -1))]
    return thresholds


def evaluate(y, p, thresholds):
    predicted, y_true = p >= thresholds, y == 1
    true_pos = (predicted & y_true).sum(0)
    f1 = 2 * true_pos / np.maximum(predicted.sum(0) + y_true.sum(0), 1)
    return {"auprc": macro_auprc(y, p),
            "auroc": macro(roc_auc_score, y, p),
            "f1": 100 * f1.mean(),
            "exact_match": 100 * (predicted == y_true).all(1).mean()}
