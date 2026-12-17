"""Expected Calibration Error and reliability-diagram data (protocol section 6.2).

Binary ECE over correspondence-level (confidence, correct) pairs, or over
pair-level quantities -- the unit depends on what is passed in. Equal-frequency
binning per protocol; report sensitivity across n_bins in {10, 15, 20}.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _bin_indices(confidence: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    edges = np.quantile(confidence, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0 + 1e-12
    idx = np.clip(np.digitize(confidence, edges) - 1, 0, n_bins - 1)
    return idx, edges


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Equal-mass binned ECE in [0, 1]. Lower is better calibrated."""
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if confidence.shape != correct.shape or confidence.ndim != 1:
        raise ValueError("confidence and correct must be 1-D arrays of the same length")
    idx, _ = _bin_indices(confidence, n_bins)
    ece = 0.0
    n = confidence.size
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(confidence[mask].mean() - correct[mask].mean())
    return float(ece)


def reliability_diagram_data(
    confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bin_centers, bin_accuracy, bin_count) for plotting calibration curves."""
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    idx, _ = _bin_indices(confidence, n_bins)
    centers, accs, counts = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        centers.append(confidence[mask].mean())
        accs.append(correct[mask].mean())
        counts.append(int(mask.sum()))
    return np.array(centers), np.array(accs), np.array(counts)
