"""Risk-coverage curve and AURC for pair-level selective prediction (protocol 6.2).

Unit = image pair. Pairs are sorted by an arbitrary risk score (ascending =
more trustworthy first); we progressively include pairs and track the mean
geometric error of the included subset. A good risk score drives error down
fast at high coverage (left side of the curve).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


ERR_CAP_PX = 100.0  # AURC 用的固定误差封顶（像素）。先验选定，不看数据；inf 也记为该值


def cap_error(err: np.ndarray, cap: float = ERR_CAP_PX) -> np.ndarray:
    """min(err, cap)；inf 与 NaN 都记为 cap（估计失败按最坏处理，不再依赖子集里的最大有限误差）。"""
    err = np.asarray(err, dtype=np.float64)
    return np.where(np.isfinite(err), np.minimum(err, cap), cap)


def _tie_averaged(sorted_score: np.ndarray, sorted_err: np.ndarray) -> np.ndarray:
    """分数并列的一组，每个成员的误差换成组内均值。

    等价于"并列组内随机排序"下每个位置的期望误差，使结果不依赖行序。
    输入须已按分数升序排好。
    """
    if sorted_score.size == 0:
        return sorted_err
    new = np.concatenate([[True], sorted_score[1:] != sorted_score[:-1]])
    gid = np.cumsum(new) - 1
    sums = np.bincount(gid, weights=sorted_err)
    cnt = np.bincount(gid)
    return (sums / cnt)[gid]


def risk_coverage_curve(
    risk_score: np.ndarray, error: np.ndarray, n_points: int = 200
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (coverage, selective_risk) sampled at up to n_points coverages."""
    risk_score = np.asarray(risk_score, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    if risk_score.shape != error.shape or risk_score.ndim != 1:
        raise ValueError("risk_score and error must be 1-D arrays of the same length")
    order = np.argsort(risk_score, kind="stable")
    sorted_err = _tie_averaged(risk_score[order], error[order])
    n = sorted_err.size
    cum_mean = np.cumsum(sorted_err) / np.arange(1, n + 1)
    idx = np.unique(np.linspace(1, n, min(n_points, n)).astype(int)) - 1
    coverage = (idx + 1) / n
    return coverage, cum_mean[idx]


def aurc(risk_score: np.ndarray, error: np.ndarray) -> float:
    """Area under the risk-coverage curve (trapezoid). Lower is better."""
    coverage, risk = risk_coverage_curve(risk_score, error, n_points=1000)
    coverage = np.concatenate([[0.0], coverage])
    risk = np.concatenate([[0.0], risk])
    widths = np.diff(coverage)
    return float(np.sum(widths * (risk[:-1] + risk[1:]) / 2.0))


def selective_risk_at_coverage(risk_score: np.ndarray, error: np.ndarray, coverage: float) -> float:
    """Mean error over the `coverage` fraction of pairs with the lowest risk."""
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1]")
    risk_score = np.asarray(risk_score, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    n = risk_score.size
    k = max(1, int(round(coverage * n)))
    order = np.argsort(risk_score, kind="stable")
    return float(error[order[:k]].mean())
