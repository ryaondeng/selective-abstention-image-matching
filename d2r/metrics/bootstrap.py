"""按场景重采样的 cluster bootstrap（protocol §7）。

## 为什么必须按场景重采样，不能按对

同一序列的 5 个对共享参考图与拍摄条件，彼此相关。若按**对**重采样，
等于假装样本量是 580 而实际有效样本量远小于此，CI 会被估得**过窄**，
从而把"没有差异"说成"显著"——这正是审稿人会查的地方（protocol §7「有效样本量」）。

按**场景**重采样等价于承认"独立的观测单位是场景，不是对"，
得到的 CI 更宽、更保守，也更诚实。

## 两个入口

- :func:`cluster_bootstrap` —— 单指标（如 AUROC）的 CI。
- :func:`cluster_bootstrap_diff` —— **配对**差值（如 ΔAUROC）的 CI。
  两组指标必须在同一批重采样场景上计算，否则相关结构被破坏，CI 会虚宽。

## 已知局限（写论文时必须交代）

场景数只有 58 个（HPatches 校准/测试各 58 序列）。cluster bootstrap 在
**聚类数 < 30** 时百分位 CI 覆盖率不足 [Efron & Tibshirani 1993]；
58 属于"勉强可用"区间，报告时须写明聚类数，并建议同时报告 BCa 或 t 区间作为敏感性。
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

MIN_CLUSTERS_FOR_WARNING = 30


def _group_indices(cluster_ids: np.ndarray) -> List[np.ndarray]:
    uniq, inv = np.unique(np.asarray(cluster_ids), return_inverse=True)
    return [np.nonzero(inv == i)[0] for i in range(uniq.size)]


def _percentile_ci(values: List[float], alpha: float) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, 100 * alpha / 2)), float(np.percentile(arr, 100 * (1 - alpha / 2)))


def cluster_bootstrap(
    cluster_ids,
    statistic: Callable[[np.ndarray], float],
    B: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float, int]:
    """返回 (bootstrap 均值, CI 下界, CI 上界, 有效重复数)。

    `statistic` 接收**索引数组**（不是数据本身），这样同一个函数可以同时服务
    AUROC、AURC、ECE 等不同指标，不会因切片方式不同而出错。

    某次重采样若统计量返回 nan（例如该次抽样里没有正类），该次被跳过，
    并在返回值里如实报告有效重复数——**不要把它当成 1000 次都成功了**。
    """
    groups = _group_indices(np.asarray(cluster_ids))
    n_clusters = len(groups)
    if n_clusters < 2:
        raise ValueError(f"聚类数 {n_clusters} < 2，无法重采样")
    if n_clusters < MIN_CLUSTERS_FOR_WARNING:
        print(f"[bootstrap] 警告：聚类数仅 {n_clusters}，百分位 CI 覆盖率可能不足")

    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(B):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([groups[j] for j in pick])
        v = statistic(idx)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    if len(vals) < max(min(50, B), B // 10):
        raise RuntimeError(f"有效 bootstrap 重复数只有 {len(vals)}/{B}，统计量退化，检查数据")

    lo, hi = _percentile_ci(vals, alpha)
    return float(np.mean(vals)), lo, hi, len(vals)


def cluster_bootstrap_diff(
    cluster_ids,
    stat_a: Callable[[np.ndarray], float],
    stat_b: Callable[[np.ndarray], float],
    B: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float, int]:
    """配对差值 `stat_a − stat_b` 的 bootstrap 分布。

    **关键点：两组必须用同一批重采样索引**。若分别重采样再相减，
    两个估计的协方差被抹掉，CI 会明显偏宽，可能把真差异判成不显著。
    """
    groups = _group_indices(np.asarray(cluster_ids))
    n_clusters = len(groups)
    if n_clusters < 2:
        raise ValueError(f"聚类数 {n_clusters} < 2，无法重采样")
    if n_clusters < MIN_CLUSTERS_FOR_WARNING:
        print(f"[bootstrap] 警告：聚类数仅 {n_clusters}，百分位 CI 覆盖率可能不足")

    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(B):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([groups[j] for j in pick])
        a, b = stat_a(idx), stat_b(idx)
        if a is None or b is None:
            continue
        if np.isfinite(a) and np.isfinite(b):
            vals.append(float(a) - float(b))
    if len(vals) < max(min(50, B), B // 10):
        raise RuntimeError(f"有效 bootstrap 重复数只有 {len(vals)}/{B}，统计量退化，检查数据")

    lo, hi = _percentile_ci(vals, alpha)
    return float(np.mean(vals)), lo, hi, len(vals)


def paired_wilcoxon(err_a, err_b) -> Dict[str, float]:
    """配对符号秩检验（protocol §7 要求的关键对比）。

    需要 scipy；缺失时返回 nan 而不是抛错——**但报告里必须注明"未做"**，
    不能因为跑不出 p 值就默认它不显著。
    """
    a = np.asarray(err_a, dtype=np.float64)
    b = np.asarray(err_b, dtype=np.float64)
    try:
        from scipy.stats import wilcoxon

        if a.size != b.size:
            raise ValueError("配对检验要求等长")
        res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "n": int(a.size)}
    except ImportError:
        return {"statistic": float("nan"), "p_value": float("nan"), "n": int(a.size)}
