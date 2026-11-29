 # Ensemble crop type mapping from Sentinel-2 time series in Afghanistan


Eleven crop and land-cover classes are mapped in a 4.3 km × 4.3 km window of Behsud District, Nangarhar, from 2025
Sentinel-2 monthly composites. A temporal convolutional network (TCN), a random forest (RF) and a support vector
machine (SVM) are trained on pixels of surveyed fields and combined in a soft-vote ensemble. Every model is tested on
fields held out from training.

## Repository layout

```
cropmap/        shared code: data, models, training, evaluation, statistics
notebooks/      01-07, run in order (see below)
data/raw/       Earth Engine exports: sample table (CSV) and image stack (not tracked)
data/processed/ tensors written by notebook 02 (not tracked)
results/        JSON results written by notebooks 03-07 (not tracked)
models/         trained TCN weights (not tracked)
```

## Notebooks and what they reproduce

| Notebook | What it does | Paper | Runtime (RTX 3060) |
| --- | --- | --- | --- |
| `01_earth_engine_export` | Sentinel-2 L2A, cloud mask, monthly medians, indices; samples the field polygons; exports CSV and GeoTIFF | Section 3.2 | Earth Engine |
| `02_prepare_data` | 12 × 11 tensor per pixel, class, field ID | Table 4, Section 3.3 | seconds |
| `03_tcn` | TCN, grouped cross-validation over 8 settings, five seeds | Table 5 (TCN) | about 2.3 h |
| `04_rf_svm` | RF and SVM, grouped cross-validation, five seeds | Table 5 (RF, SVM) | about 18 min |
| `05_ensemble` | proposed ensemble, field-level voting, member agreement, TCN and RF with phenology features | Tables 5 and 7, Figure 5 data, Section 4.1 | about 40 min |
| `06_confirmatory_test` | 20 unused field-grouped test sets, fixed settings, Nadeau–Bengio corrected resampled t-test | Table 6 | about 40 min |
| `07_ablation` | TCN on reduced inputs and seasons | Table 8 | about 30 min |

Notebook 01 needs an Earth Engine account and the authors' assets; its outputs for the paper are already in
`data/raw/`, so notebooks 02–07 run without it. Set the environment variable `QUICK=1` for a short smoke test (one seed,
few epochs); the numbers are then not those of the paper.

## Main results (paper)

| | Pixel-level accuracy (%) | Field-level accuracy (%) |
| --- | --- | --- |
| TCN | 76.4 ± 2.5 | 83.6 ± 2.5 |
| RF | 76.0 ± 2.9 | 82.6 ± 3.8 |
| SVM | 76.2 ± 2.4 | 82.2 ± 3.1 |
| **Ensemble** | **78.2 ± 2.8** | **84.6 ± 2.7** |

Accuracy is the percentage of test pixels whose predicted class matches the reference class. At pixel
level each pixel is classified on its own; at field level the class probabilities are averaged over all pixels of a
field and every pixel receives the field's class, so both are counted per pixel and can be compared directly.
Values are mean ± SD over the five development test sets. On 20 further test sets the ensemble was 1.6 points more accurate than
the RF (corrected t = 2.83, p = 0.011).

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebooks && jupyter lab
```

Results in the paper were produced with Python 3.10, PyTorch 2.12 (CUDA) and the package versions in
`requirements.txt`, with cuDNN in deterministic mode. On other hardware or library versions the TCN results can differ
slightly.

## Data

- `data/raw/CloudMasked_S2_SpectralIndices.csv` (13 MB): one row per labelled 10 m pixel; columns `<month>_<band>_<YYYY-MM>`,
  `Crop_type` and `system:index`. The field of each pixel is the part of `system:index` before the last underscore; this
  grouping defines the field-level splits.
- `data/raw/Behsud_Stacked_13Bands.tif` (78 MB): 132-band stack (11 months × 12 features) of the study window, UTM 42N,
  10 m. It is larger than GitHub's 50 MB recommendation; track it with Git LFS (`git lfs track "*.tif"`) or deposit it
  in a data archive and download it into `data/raw/`.
- Sentinel-2 Level-2A imagery: Copernicus Programme, `COPERNICUS/S2_SR_HARMONIZED` in Google Earth Engine.
