"""Statistical tests used in the paper."""
import numpy as np
from scipy import stats


def paired_t(a, b):
    """Paired t-test over matched test sets (development evaluation, ablation). Returns mean difference and p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a - b).mean()), float(stats.ttest_rel(a, b).pvalue)


def corrected_resampled_t(a, b, n_test, n_train):
    """Nadeau and Bengio (2003) corrected resampled t-test for J test sets that share training data.
    var = (1/J + n_test/n_train) * var(d); t = mean(d) / sqrt(var); df = J - 1. Returns mean d, t, two-sided p."""
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d); ratio = float(np.mean(np.asarray(n_test) / np.asarray(n_train)))
    v = (1 / J + ratio) * d.var(ddof=1)
    t = d.mean() / np.sqrt(v)
    return float(d.mean()), float(t), float(2 * stats.t.sf(abs(t), J - 1))

