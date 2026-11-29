"""Field-level voting and accuracy metrics. Accuracy is always counted per pixel."""
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def field_vote(P, groups, idx):
    """Average the class probabilities P (pixels of `idx` x classes) over each field; give the field's class to its pixels."""
    fid, inv = np.unique(groups[idx], return_inverse=True)
    M = np.zeros((len(fid), P.shape[1]))
    np.add.at(M, inv, P)
    return M.argmax(1)[inv]


def scores(y_true, y_pred, labels):
    k = range(len(labels))
    return dict(oa=float(accuracy_score(y_true, y_pred)),
                macro_f1=float(f1_score(y_true, y_pred, average='macro')),
                report=classification_report(y_true, y_pred, labels=k, target_names=labels, output_dict=True, zero_division=0),
                confusion_matrix=confusion_matrix(y_true, y_pred, labels=k).tolist())


def mean_sd(values, scale=1.0):
    v = np.asarray(values, dtype=float) * scale
    return float(v.mean()), float(v.std(ddof=1))
