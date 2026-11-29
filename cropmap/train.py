"""Training and prediction for the TCN, the TCN with phenology features, the random forest and the SVM.

Settings follow Section 3 of the paper: AdamW (weight decay 1e-3), cosine schedule over 60 epochs, gradient-norm
clipping at 1.0, batch size 64, cross-entropy loss; random oversampling of the training data only.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .models import TCNClassifier, TCNPhenology

MAX_EPOCHS = 60
BATCH_SIZE = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Settings compared by grouped cross-validation on the training fields
TCN_GRID = [dict(base_ch=b, dropout=d, lr=lr) for b in (32, 64) for d in (0.15, 0.30) for lr in (1e-3, 3e-3)]
TCNPHEN_GRID = [dict(base_ch=b, dropout=0.15, lr=3e-3) for b in (32, 64)]
RF_GRID = [dict(max_features=mf, min_samples_leaf=ml) for mf in ('sqrt', 0.3) for ml in (1, 5)]
SVM_GRID = [dict(C=C, gamma=ga) for C in (1, 10, 100, 1000) for ga in ('scale', 0.003)]


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def oversample(idx, y, seed):
    """Indices of the training pixels after random oversampling (training data only)."""
    r, _ = RandomOverSampler(random_state=seed).fit_resample(np.asarray(idx).reshape(-1, 1), y[idx])
    return r.ravel()


# ------------------------------------------------------------------ TCN
def train_tcn(X, y, idx, cfg, seed, epochs, n_classes, val_idx=None, H=None):
    """Train a TCN (or, if H is given, a TCN with phenology features) on pixels `idx`.
    If val_idx is given, return the validation accuracy after every epoch as well."""
    set_seed(seed)
    if H is None:
        model = TCNClassifier(in_ch=X.shape[1], n_classes=n_classes, n_blocks=4,
                              base_ch=cfg['base_ch'], dropout=cfg['dropout']).to(DEVICE)
    else:
        model = TCNPhenology(X.shape[1], n_classes, H.shape[1], cfg['base_ch'], cfg['dropout']).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-6)
    ix = oversample(idx, y, seed)
    Xt = torch.as_tensor(X[ix], device=DEVICE)
    Ht = torch.as_tensor(H[ix], device=DEVICE) if H is not None else None
    yt = torch.as_tensor(y[ix], dtype=torch.long, device=DEVICE)
    gen = torch.Generator().manual_seed(seed)
    curve = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(ix), generator=gen).to(DEVICE)
        for i in range(0, len(perm), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            if len(b) < 2:                                   # BatchNorm cannot train on one sample
                continue
            opt.zero_grad()
            out = model(Xt[b]) if H is None else model(Xt[b], Ht[b])
            F.cross_entropy(out, yt[b]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()
        if val_idx is not None:
            curve.append(accuracy_score(y[val_idx], tcn_proba(model, X, val_idx, H).argmax(1)))
    return model, np.array(curve)


@torch.no_grad()
def tcn_proba(model, X, idx=None, H=None, batch=2048):
    """Class probabilities of a trained TCN for pixels `idx` (all pixels if None)."""
    model.eval()
    idx = np.arange(len(X)) if idx is None else np.asarray(idx)
    out = []
    for i in range(0, len(idx), batch):
        j = idx[i:i + batch]
        xb = torch.as_tensor(X[j], device=DEVICE)
        logits = model(xb) if H is None else model(xb, torch.as_tensor(H[j], device=DEVICE))
        out.append(F.softmax(logits, 1).cpu().numpy())
    return np.concatenate(out)


def select_tcn(X, y, idx, folds, grid, seed, n_classes, H=None):
    """Grouped CV on the training fields: setting and number of epochs with the highest mean validation accuracy."""
    curves = {}
    for ci, cfg in enumerate(grid):
        curves[ci] = np.mean([train_tcn(X, y, idx[a], cfg, seed, MAX_EPOCHS, n_classes, idx[b], H)[1]
                              for a, b in folds], axis=0)
    ci, ep = max(((c, int(np.argmax(v)) + 1) for c, v in curves.items()), key=lambda t: curves[t[0]][t[1] - 1])
    return grid[ci], ep, float(curves[ci][ep - 1]), {str(k): v.tolist() for k, v in curves.items()}


# ------------------------------------------------------------------ RF and SVM (flattened 12 x 11 input)
def fit_rf(X, y, idx, cfg, seed):
    Xf = X.reshape(len(X), -1); ix = oversample(idx, y, seed)
    return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed, **cfg).fit(Xf[ix], y[ix])


def fit_svm(X, y, idx, cfg, seed, probability=False):
    """RBF SVM on inputs standardised with training statistics (before oversampling)."""
    Xf = X.reshape(len(X), -1)
    scaler = StandardScaler().fit(Xf[idx])
    ix = oversample(idx, y, seed)
    model = SVC(kernel='rbf', random_state=seed, probability=probability, **cfg).fit(scaler.transform(Xf[ix]), y[ix])
    return scaler, model


def rf_proba(model, X, idx):
    return model.predict_proba(X[idx].reshape(len(idx), -1))


def svm_predict(scaler_model, X, idx, proba=False):
    scaler, model = scaler_model
    Z = scaler.transform(X[idx].reshape(len(idx), -1))
    return model.predict_proba(Z) if proba else model.predict(Z)


def select_sklearn(kind, X, y, idx, folds, grid, seed):
    """Grouped CV for RF ('rf') or SVM ('svm'): setting with the highest mean validation accuracy."""
    scores = []
    for cfg in grid:
        acc = []
        for a, b in folds:
            if kind == 'rf':
                pred = fit_rf(X, y, idx[a], cfg, seed).predict(X[idx[b]].reshape(len(b), -1))
            else:
                pred = svm_predict(fit_svm(X, y, idx[a], cfg, seed), X, idx[b])
            acc.append(accuracy_score(y[idx[b]], pred))
        scores.append(np.mean(acc))
    return grid[int(np.argmax(scores))], float(max(scores))
