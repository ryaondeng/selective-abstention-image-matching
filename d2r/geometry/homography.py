"""Homography estimation and evaluation.

Parameters LOCKED by protocol (evaluation protocol specification section 5).
Changing any constant here requires a protocol change-log entry (section 12).
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

# --- protocol-locked constants (section 5) ---
RANSAC_CONFIDENCE = 0.9999
INLIER_THRESHOLD_PX = 3.0
MAX_ITERS = 10000


def estimate_homography(kpts0: np.ndarray, kpts1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """MAGSAC homography. Returns (H, inlier_mask). H may be None if estimation fails.

    Fewer than 4 correspondences cannot define a homography; OpenCV's USAC raises cv2.error
    for 0-3 points (verified on 4.10), so that case is treated as a failed estimation
    (H=None, all-False mask) instead of crashing the whole evaluation run.
    """
    if len(kpts0) < 4:
        return None, np.zeros(len(kpts0), dtype=bool)
    H, mask = cv2.findHomography(
        kpts0.reshape(-1, 1, 2).astype(np.float64),
        kpts1.reshape(-1, 1, 2).astype(np.float64),
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=INLIER_THRESHOLD_PX,
        confidence=RANSAC_CONFIDENCE,
        maxIters=MAX_ITERS,
    )
    inliers = mask.ravel().astype(bool) if mask is not None else np.zeros(len(kpts0), dtype=bool)
    return H, inliers


def homography_corner_error(H_est: np.ndarray, H_gt: np.ndarray, height: int, width: int) -> float:
    """Mean corner reprojection error in pixels (LoFTR/HPatches protocol).

    Warps the four image corners by H_gt and H_est and averages the L2 distance.
    Returns inf if H_est is None (failed estimation counts as maximally wrong).
    """
    if H_est is None:
        return float("inf")
    corners = np.array(
        [[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], dtype=np.float64
    ).T

    def warp(H: np.ndarray) -> np.ndarray:
        w = H @ corners
        return (w[:2] / w[2]).T

    with np.errstate(all="ignore"):  # 退化 H（全零、含 NaN、角点在无穷远）会产生 0 除与 NaN
        val = float(np.linalg.norm(warp(H_est) - warp(H_gt), axis=1).mean())
    # 非有限（NaN）一律按失败计：NaN 比较恒为 False，会让 viol 被静默标成 0
    return val if np.isfinite(val) else float("inf")


def auc_at_thresholds(errors: np.ndarray, thresholds=(1.0, 3.0, 5.0)) -> float:
    """AUC of the accuracy curve at the given pixel thresholds (protocol 6.1)."""
    errors = np.asarray(errors, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    acc = np.array([(errors <= t).mean() for t in thresholds])
    # normalize x-axis to [0, 1] so AUC is comparable across threshold sets
    x = (thresholds - thresholds.min()) / (thresholds.max() - thresholds.min())
    widths = np.diff(x)
    return float(np.sum(widths * (acc[:-1] + acc[1:]) / 2.0))
