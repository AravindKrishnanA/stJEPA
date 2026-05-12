"""normalization utilities for the phase 9 preprocessor."""

import numpy as np
import scipy.sparse as ss


def normalize_to_lognorm(X, norm_state, layers=None):
    if norm_state == "raw_in_layers":
        if layers is None:
            raise ValueError("layers dict required for raw_in_layers")
        X = layers["counts"]

    if ss.issparse(X):
        return _normalize_sparse(X, norm_state)
    return _normalize_dense(X, norm_state)


def _normalize_sparse(X, norm_state):
    X = X.tocsr().astype(np.float32)

    if norm_state in ("raw", "raw_in_layers"):
        row_sums = np.array(X.sum(axis=1)).ravel()
        row_sums[row_sums == 0] = 1.0
        X = ss.diags(1e4 / row_sums, format="csr") @ X
        X = X.tocsr()
        np.log1p(X.data, out=X.data)
        return X, False

    if norm_state == "lognormed":
        return X, False

    if norm_state == "lognormed_zscored":
        return X, True

    raise ValueError(f"unknown norm_state: {norm_state!r}")


def _normalize_dense(X, norm_state):
    X = np.asarray(X, dtype=np.float32)

    if norm_state in ("raw", "raw_in_layers"):
        row_sums = X.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        X = X / row_sums * 1e4
        np.log1p(X, out=X)
        return X, False

    if norm_state == "lognormed":
        return X, False

    if norm_state == "lognormed_zscored":
        return X, True

    raise ValueError(f"unknown norm_state: {norm_state!r}")


def zscore_stats(X):
    if ss.issparse(X):
        X = X.tocsr()
        mean = np.array(X.mean(axis=0), dtype=np.float32).ravel()
        X2 = X.copy()
        X2.data **= 2
        mean_sq = np.array(X2.mean(axis=0), dtype=np.float32).ravel()
        var = np.maximum(mean_sq - mean ** 2, 0.0)
    else:
        mean = X.mean(axis=0).astype(np.float32)
        var = X.var(axis=0).astype(np.float32)

    std = np.sqrt(var)
    std[std < 1e-8] = 1.0
    return mean, std
