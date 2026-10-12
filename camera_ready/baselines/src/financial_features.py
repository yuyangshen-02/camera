"""Company finance features; SMGA supplies the shared train-only normalization."""
from __future__ import annotations

import numpy as np


def aggregate_finance(values, observed, owners, num_companies):
    """Mean each observed normalized field, then append its presence mask.

    The prepared data has four statement types occupying disjoint field blocks.
    Averaging observed entries also has an explicit definition if repeated
    eligible records are present. Missing values never dilute observed entries.
    """
    values = np.asarray(values, dtype=np.float32)
    observed = np.asarray(observed, dtype=bool)
    owners = np.asarray(owners, dtype=np.int64)
    if values.ndim != 2 or observed.shape != values.shape:
        raise ValueError("Expected equally shaped financial values and masks")
    if owners.shape != (len(values),) or np.any(owners < 0) or np.any(owners >= num_companies):
        raise ValueError("Invalid financial company indices")
    valid = observed & np.isfinite(values)
    sums = np.zeros((num_companies, values.shape[1]), dtype=np.float64)
    counts = np.zeros_like(sums, dtype=np.int64)
    np.add.at(sums, owners, np.where(valid, values, 0))
    np.add.at(counts, owners, valid.astype(np.int64))
    means = sums / np.maximum(counts, 1)
    features = np.concatenate((means, counts > 0), axis=1).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite company features")
    return features, counts
