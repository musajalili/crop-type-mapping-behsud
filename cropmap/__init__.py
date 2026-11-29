"""Code for: Ensemble crop type mapping from Sentinel-2 time series in Afghanistan.

Modules
-------
data      read the Earth Engine sample table, build the 12 x 11 tensors, field IDs, phenology features
models    temporal convolutional network (TCN) and the TCN with phenology features
train     training and prediction for the TCN, the random forest and the SVM
evaluate  field-level voting, accuracy metrics
stats     paired t-test, corrected resampled t-test (Nadeau and Bengio, 2003)
"""
