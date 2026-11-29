"""Read the Earth Engine sample table and build the model inputs."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Channel order of the tensors (alphabetical, as used for all results in the paper)
BANDS = ['B11', 'B12', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'NDII', 'NDVI', 'NDWI']
# The 11 monthly composites of 2025 (no July composite: no scene below 20% cloud)
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
# Band order inside each month of the exported GeoTIFF
TIF_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'B12', 'NDVI', 'NDWI', 'NDII']
DISPLAY = {'Barrenland': 'Barren land', 'Builtup': 'Built-up'}


def field_ids(table):
    """Field (polygon) ID of every pixel.

    The paper used IDs derived from Earth Engine's system:index, which sampleRegions writes as
    "<polygon index>_<pixel index>". Keep this default to reproduce the paper's folds exactly.
    """
    return table['system:index'].astype(str).str.rsplit('_', n=1).str[0].values


def load_samples(csv_path):
    """Return X (pixels x 12 x 11, float32), y (class index), groups (field ID), labels (class names)."""
    data = pd.read_csv(csv_path)
    labels = sorted(data['Crop_type'].astype(str).unique())          # same order as sklearn LabelEncoder
    y = np.searchsorted(labels, data['Crop_type'].astype(str).values)
    groups = field_ids(data)
    mixed = int((pd.Series(y).groupby(groups).nunique() > 1).sum())
    assert mixed == 0, f'{mixed} field IDs contain more than one class'

    cols = [c for c in data.columns if c not in ('Crop_type', 'POLY_ID', 'Farm_ID', 'system:index', '.geo')]

    def band_of(c):
        p = c.split('_')
        return p[1] if p[0].isdigit() else p[0]

    months = sorted({c.split('_')[-1] for c in cols if re.fullmatch(r'\d{4}-\d{2}', c.split('_')[-1])})
    bands = [b for b in sorted({band_of(c) for c in cols}) if b in BANDS]
    assert bands == BANDS and len(months) == 11, (bands, months)
    X = np.zeros((len(data), len(bands), len(months)), dtype=np.float32)
    for bi, b in enumerate(bands):
        for ti, m in enumerate(months):
            match = [c for c in cols if f'_{b}_{m}' in c]
            if match:
                X[:, bi, ti] = data[match[0]].astype(np.float32).fillna(0).values
    return X, y, groups, labels


def save_processed(folder, X, y, groups, labels):
    np.save(f'{folder}/X.npy', X)
    np.save(f'{folder}/y.npy', y)
    np.save(f'{folder}/groups.npy', groups)
    json.dump(labels, open(f'{folder}/labels.json', 'w'))


def load_processed(folder):
    return (np.load(f'{folder}/X.npy'), np.load(f'{folder}/y.npy'),
            np.load(f'{folder}/groups.npy', allow_pickle=True), json.load(open(f'{folder}/labels.json')))


def fold_split(X, y, groups, seed, fold=0, n_splits=5):
    """Field-grouped split: fold `fold` of StratifiedGroupKFold(5, shuffle, random_state=seed) is the test set.
    Development test sets use fold 0; the confirmatory test uses folds 1-4."""
    folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y, groups))
    train, test = folds[fold]
    assert not set(groups[train]) & set(groups[test]), 'a field is in both training and test data'
    return train, test


def inner_folds(X, y, groups, idx, seed, n_splits=5):
    """Grouped cross-validation folds inside the training fields `idx` (positions into idx)."""
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X[idx], y[idx], groups[idx]))


def phenology(X):
    """22 per-pixel phenology features (Section 3.5 of the paper)."""
    nd, ni, nw = X[:, BANDS.index('NDVI')], X[:, BANDS.index('NDII')], X[:, BANDS.index('NDWI')]
    d = np.diff(nd, axis=1)
    early, late = nd[:, :6].max(1), nd[:, 6:].max(1)
    trough = nd[:, 3:8].min(1)                       # Apr..Sep, between the two seasons
    f = [nd.max(1), nd.min(1), nd.max(1) - nd.min(1), nd.argmax(1), nd.mean(1), early, late,
         np.minimum(early, late) - trough, nd[:, :6].argmax(1), nd[:, 6:].argmax(1),
         d.max(1), d.min(1), d.argmax(1), d.argmin(1), (nd > 0.5).sum(1),
         ni.max(1), ni.min(1), ni.argmax(1), ni.mean(1), nw.max(1), nw.min(1), nw.mean(1)]
    return np.stack(f, 1).astype(np.float32)


def tif_to_pixels(raw):
    """GeoTIFF array (132 x H x W, month-major) -> pixels x 12 x 11 in the order of BANDS."""
    H, W = raw.shape[1:]
    cube = raw.reshape(11, 12, H, W)[:, [TIF_BANDS.index(b) for b in BANDS]]
    return np.nan_to_num(np.transpose(cube, (2, 3, 1, 0)).reshape(-1, 12, 11), nan=0.0).astype(np.float32)
