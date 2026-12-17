"""场景相关下的 conformal 阈值选择：两种修正方案（protocol §7 的有效样本量）。

## 问题

**同一个场景的对彼此相关**（共享地点、光照、拍摄条件），而 split conformal 要求
图像对独立同分布。用按对的 Clopper–Pearson 界会**系统性偏乐观**：

    i.i.d.     精确满足率 93.2%
    同场景 m=10            85.8%
    同场景 m=50            72.7%      ← 名义 90%，实际差 17 个点

## 两条候选修正

- **A · 设计效应修正**（:func:`select_threshold_deff`）
  由场景结构估计 `DEFF = 1 + (m̄−1)·ρ`（Kish 设计效应，ρ 为违约指示的组内相关），
  令有效样本量 `k_eff = k/DEFF`、`v_eff = v/DEFF`，再套 Clopper–Pearson。
  优点：一行改动，无需重采样。缺点：DEFF 是估计量本身有噪声，把簇内相关压缩成一个标量。

- **B · 场景级 bootstrap 界**（:func:`select_threshold_cluster_boot`）
  按**场景**重采样，对每个候选阈值求"接受集违约率"的 (1−δ) 上分位作为上界。
  优点：不假设 IC 结构，自动体现相关。缺点：**百分位 bootstrap 不是精确界**，
  只在经验上验证（本文件与 `scripts/verify_scene_correlation.py` 的实测即依据），
  小簇数时界不稳。

## 三者都不改变的一件事

`R(q) = P(err > τ | score ≤ q)` 是**总体**条件风险，不是某次测试集的经验率
（R1 的 F1 教训）。本模块的所有上界都只用于选阈值，判定仍走 `R(q̂) ≤ α`。
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.stats import beta

from d2r.calibration.split_conformal import default_min_kept


# --------------------------------------------------------------------------- #
# 基础：Clopper–Pearson 单侧上界（与 split_conformal 内的一致）
# --------------------------------------------------------------------------- #
def cp_upper(viol: np.ndarray, kept: np.ndarray, delta: float) -> np.ndarray:
    viol = np.asarray(viol, dtype=np.float64)
    kept = np.asarray(kept, dtype=np.float64)
    out = np.ones_like(kept)
    m = (kept > 0) & (viol < kept)
    if np.any(m):
        out[m] = beta.ppf(1.0 - delta, viol[m] + 1.0, kept[m] - viol[m])
    return out


# --------------------------------------------------------------------------- #
# A. 设计效应
# --------------------------------------------------------------------------- #
def estimate_deff(outcome: np.ndarray, cluster_ids: np.ndarray) -> Tuple[float, float]:
    """由场景结构估计设计效应。返回 (DEFF, ρ̂)。

    用单因素随机效应的组内相关（ICC）：
        ρ̂ = (MSB − MSW) / (MSB + (m̄−1)·MSW)
        DEFF = 1 + (m̄−1)·ρ̂,  截断到 [1, m̄]

    说明：这里用**违约指示**算 ICC，因为控制的对象是违约率。
    分数的组内相关也会影响"接受集构成"，本估计不覆盖那部分——
    这是方案 A 的已知简化，方案 B 不受此限。
    """
    outcome = np.asarray(outcome, dtype=np.float64).ravel()
    cluster_ids = np.asarray(cluster_ids).ravel()
    uniq, inv = np.unique(cluster_ids, return_inverse=True)
    C = uniq.size
    n = outcome.size
    if C < 2 or n <= C:
        return 1.0, 0.0

    sizes = np.bincount(inv).astype(np.float64)
    sums = np.bincount(inv, weights=outcome).astype(np.float64)
    means = sums / sizes
    grand = outcome.mean()

    ssb = float((sizes * (means - grand) ** 2).sum())
    ssw = float((outcome**2).sum() - (sizes * means**2).sum())
    msb = ssb / (C - 1)
    msw = ssw / max(n - C, 1)
    m_bar = n / C

    denom = msb + (m_bar - 1.0) * msw
    rho = (msb - msw) / denom if denom > 0 else 0.0
    rho = float(np.clip(rho, 0.0, 0.99))
    deff = float(np.clip(1.0 + (m_bar - 1.0) * rho, 1.0, max(1.0, m_bar)))
    return deff, rho


# --------------------------------------------------------------------------- #
# B. 场景级 bootstrap 界
# --------------------------------------------------------------------------- #
def cluster_bootstrap_upper(
    score: np.ndarray,
    viol: np.ndarray,
    cluster_ids: np.ndarray,
    grid: np.ndarray,
    delta: float,
    B: int = 400,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """对网格上每个阈值，求"接受集违约率"的 (1−δ) bootstrap 上界。

    按**场景**重采样（不是按对）。一次重采样内，所有候选阈值共用同一组场景权重，
    因此不同候选之间的相关性被保留——这点很重要，否则固定序列的单调性会被打乱。

    返回与 `grid` 等长的上界数组；无信息的候选返回 1。
    """
    score = np.asarray(score, dtype=np.float64).ravel()
    viol = np.asarray(viol, dtype=np.float64).ravel()
    uniq, inv = np.unique(np.asarray(cluster_ids).ravel(), return_inverse=True)
    C = uniq.size
    G = grid.size
    rng = rng or np.random.default_rng(0)

    order = np.argsort(score, kind="stable")
    s_sorted = score[order]
    v_sorted = viol[order]
    c_sorted = inv[order]

    # 每个候选阈值下，每个簇的 (kept, viol) 计数 -> 两个 (C, G) 矩阵
    kept_cum = np.zeros((C, len(s_sorted)), dtype=np.float64)
    viol_cum = np.zeros((C, len(s_sorted)), dtype=np.float64)
    # 逐簇前缀和
    tmp_k = np.zeros((C, len(s_sorted)))
    tmp_v = np.zeros((C, len(s_sorted)))
    tmp_k[c_sorted, np.arange(len(s_sorted))] = 1.0
    tmp_v[c_sorted, np.arange(len(s_sorted))] = v_sorted
    kept_cum = np.cumsum(tmp_k, axis=1)
    viol_cum = np.cumsum(tmp_v, axis=1)

    idx = np.searchsorted(s_sorted, grid, side="right") - 1  # 最后一个 <= q 的位置
    valid = idx >= 0
    kept_mat = np.zeros((C, G))
    viol_mat = np.zeros((C, G))
    kept_mat[:, valid] = kept_cum[:, idx[valid]]
    viol_mat[:, valid] = viol_cum[:, idx[valid]]

    # 一次抽 B 组场景权重，一次矩阵乘算完所有候选
    W = rng.multinomial(C, np.full(C, 1.0 / C), size=B).T.astype(np.float64)  # (C, B)
    K = kept_mat.T @ W   # (G, B)
    V = viol_mat.T @ W   # (G, B)

    upper = np.ones(G)
    good = K > 0
    rate = np.divide(V, K, out=np.ones_like(V), where=good)
    with np.errstate(invalid="ignore"):
        q = np.quantile(rate, 1.0 - delta, axis=1)
    upper = np.where(good.any(axis=1), q, 1.0)
    return np.clip(upper, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# 统一：固定序列检验（上界函数可替换）
# --------------------------------------------------------------------------- #
def _run_sequence(
    score: np.ndarray,
    viol: np.ndarray,
    grid: np.ndarray,
    upper: np.ndarray,
    alpha: float,
    min_kept: int,
) -> Optional[float]:
    """从严格到宽松依次检验：首个"上界 > α"的候选之前一个即为阈值。

    上界由调用方提供（CP / DEFF-CP / bootstrap），本函数只管序列逻辑，
    保证三种方案比较时**只有上界不同**，其余完全一致。
    """
    order = np.argsort(score, kind="stable")
    s_sorted = score[order]
    kept = np.searchsorted(s_sorted, grid, side="right")

    cand = np.nonzero(kept >= min_kept)[0]
    if cand.size == 0:
        return None
    bad = cand[upper[cand] > alpha]
    if bad.size == 0:
        return float(grid[cand[-1]])
    pos = int(np.searchsorted(cand, bad[0])) - 1
    if pos < 0:
        return None
    return float(grid[cand[pos]])


def select_threshold_cp(
    score: np.ndarray,
    viol: np.ndarray,
    grid: np.ndarray,
    alpha: float,
    delta: float,
    min_kept: Optional[int] = None,
) -> Optional[float]:
    """基线：把每一对当独立样本的 Clopper–Pearson（现状实现）。"""
    if min_kept is None:
        min_kept = default_min_kept(alpha, delta)
    order = np.argsort(score, kind="stable")
    s_sorted = score[order]
    cv = np.cumsum(np.asarray(viol, dtype=np.float64)[order])
    kept_i = np.searchsorted(s_sorted, grid, side="right")
    v = np.where(kept_i > 0, cv[np.maximum(kept_i - 1, 0)], 0.0)
    upper = cp_upper(v, kept_i.astype(np.float64), delta)
    return _run_sequence(score, viol, grid, upper, alpha, min_kept)


def select_threshold_deff(
    score: np.ndarray,
    viol: np.ndarray,
    cluster_ids: np.ndarray,
    grid: np.ndarray,
    alpha: float,
    delta: float,
    min_kept: Optional[int] = None,
) -> Optional[float]:
    """方案 A：把 (v, k) 按 DEFF 折算成有效样本量后套 CP。"""
    if min_kept is None:
        min_kept = default_min_kept(alpha, delta)
    deff, _ = estimate_deff(viol, cluster_ids)
    order = np.argsort(score, kind="stable")
    s_sorted = score[order]
    cv = np.cumsum(np.asarray(viol, dtype=np.float64)[order])
    kept_i = np.searchsorted(s_sorted, grid, side="right")
    kept = kept_i.astype(np.float64)
    v = np.where(kept_i > 0, cv[np.maximum(kept_i - 1, 0)], 0.0)

    k_eff = kept / deff
    v_eff = v / deff
    upper = cp_upper(v_eff, k_eff, delta)
    # 候选门槛仍按**实际**接受对数判断，不随 DEFF 一起缩放
    return _run_sequence(score, viol, grid, upper, alpha, min_kept)


def select_threshold_cluster_boot(
    score: np.ndarray,
    viol: np.ndarray,
    cluster_ids: np.ndarray,
    grid: np.ndarray,
    alpha: float,
    delta: float,
    min_kept: Optional[int] = None,
    B: int = 400,
    rng: Optional[np.random.Generator] = None,
    min_scenes: int = 15,
) -> Optional[float]:
    """方案 B：用场景级 bootstrap 上界替代 CP。

    `min_kept` 按对数、`min_scenes` 按场景数设门槛：接受集只来自少数场景时，
    bootstrap 上界不可信（零违约时恒为 0，必然通过），这类候选直接判不通过。
    """
    if min_kept is None:
        min_kept = default_min_kept(alpha, delta)
    score = np.asarray(score, dtype=np.float64).ravel()
    upper = cluster_bootstrap_upper(score, viol, cluster_ids, grid, delta, B=B, rng=rng)

    _, inv = np.unique(np.asarray(cluster_ids).ravel(), return_inverse=True)
    cmin = np.full(inv.max() + 1, np.inf)
    np.minimum.at(cmin, inv, score)
    scenes_kept = np.searchsorted(np.sort(cmin), grid, side="right")
    upper = np.where(scenes_kept >= min_scenes, upper, 1.0)
    return _run_sequence(score, viol, grid, upper, alpha, min_kept)
