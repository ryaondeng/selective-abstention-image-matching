"""匹配点空间构型特征（C2 / V2'）。

**纪律**：这里的任何特征只依赖匹配结果（点、置信度、图像尺寸、RANSAC 内点掩码），
**不碰 GT 单应，也不碰误差**。测试时必须算得出来，否则"可靠性"就变成作弊。

分三组（07 手册 T-08）：

- 置信度组  ：`conf_mean` `conf_median` `conf_topk`
- 控制组    ：`log_n` `inlier_ratio` —— 排除"构型只是匹配数/内点率的代理"
- 构型组    ：`hull_frac` `grid_entropy` `cov_ratio` `dlt_cond`

风险方向（先验固定，不看数据后调整；`RISK_SIGN` 为 +1 表示"值越大越危险"）：
覆盖面积、占据熵、协方差特征值比越小越危险；DLT 条件数越大越危险。
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

CONF_COLS = ("conf_mean", "conf_median", "conf_topk")
CONTROL_COLS = ("log_n", "inlier_ratio")
CONFIG_COLS = ("hull_frac", "grid_entropy", "cov_ratio", "dlt_cond")
ALL_COLS = CONF_COLS + CONTROL_COLS + CONFIG_COLS

# +1：值越大越危险；-1：值越小越危险
RISK_SIGN: Dict[str, int] = {
    "conf_mean": -1, "conf_median": -1, "conf_topk": -1,
    "log_n": -1, "inlier_ratio": -1,
    "hull_frac": -1, "grid_entropy": -1, "cov_ratio": -1, "dlt_cond": +1,
}

TOPK = 50
GRID = 4
MAX_DLT_POINTS = 500


def _hull_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    from scipy.spatial import ConvexHull, QhullError

    try:
        return float(ConvexHull(pts).volume)  # 二维时 volume = 面积
    except QhullError:  # 共线 / 重合点
        return 0.0


def _grid_entropy(pts: np.ndarray, h: int, w: int, g: int = GRID) -> float:
    if len(pts) == 0:
        return 0.0
    ix = np.clip((pts[:, 0] / w * g).astype(int), 0, g - 1)
    iy = np.clip((pts[:, 1] / h * g).astype(int), 0, g - 1)
    cnt = np.bincount(iy * g + ix, minlength=g * g).astype(np.float64)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log(p)).sum() / np.log(g * g))  # 归一化到 [0, 1]


def _cov_ratio(pts: np.ndarray) -> float:
    """协方差较小/较大特征值之比：1 = 各向同性，→0 = 共线。"""
    if len(pts) < 3:
        return 0.0
    ev = np.linalg.eigvalsh(np.cov(pts.T))
    return float(max(ev[0], 0.0) / ev[1]) if ev[1] > 1e-12 else 0.0


def _dlt_log_cond(p0: np.ndarray, p1: np.ndarray) -> float:
    """Hartley 归一化后 DLT 矩阵（2N×9）的 log10 条件数（最大 / 第 8 奇异值）。"""
    n = len(p0)
    if n < 4:
        return float("nan")
    if n > MAX_DLT_POINTS:
        idx = np.linspace(0, n - 1, MAX_DLT_POINTS).astype(int)  # 确定性下采样
        p0, p1, n = p0[idx], p1[idx], MAX_DLT_POINTS

    def norm(p):
        c = p.mean(0)
        s = np.sqrt(2.0) / max(np.sqrt(((p - c) ** 2).sum(1)).mean(), 1e-12)
        return (p - c) * s

    a, b = norm(p0), norm(p1)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:2], A[0::2, 2] = a, 1.0
    A[0::2, 6:8] = -b[:, :1] * a
    A[0::2, 8] = -b[:, 0]
    A[1::2, 3:5], A[1::2, 5] = a, 1.0
    A[1::2, 6:8] = -b[:, 1:2] * a
    A[1::2, 8] = -b[:, 1]
    s = np.linalg.svd(A, compute_uv=False)
    return float(np.log10(s[0] / max(s[7], 1e-12)))


def pair_features(
    kpts0: np.ndarray,
    kpts1: np.ndarray,
    confidence: np.ndarray,
    size: tuple,
    inlier_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """一对图的特征。`size = (height, width)`，坐标在缩放后帧。无 GT 入参，由签名保证。"""
    h, w = size
    kpts0 = np.asarray(kpts0, dtype=np.float64)
    kpts1 = np.asarray(kpts1, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    n = int(len(kpts0))

    if n == 0:
        return {c: (0.0 if c != "dlt_cond" else float("nan")) for c in ALL_COLS}

    srt = np.sort(conf)[::-1]
    out = {
        "conf_mean": float(conf.mean()),
        "conf_median": float(np.median(conf)),
        "conf_topk": float(srt[: min(TOPK, n)].mean()),
        "log_n": float(np.log1p(n)),
        "inlier_ratio": float(np.mean(inlier_mask)) if inlier_mask is not None and len(inlier_mask) else 0.0,
        "hull_frac": _hull_area(kpts0) / float(h * w),
        "grid_entropy": _grid_entropy(kpts0, h, w),
        "cov_ratio": _cov_ratio(kpts0),
        "dlt_cond": _dlt_log_cond(kpts0, kpts1),
    }
    return out
