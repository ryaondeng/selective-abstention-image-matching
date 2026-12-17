"""AUROC 与 ΔAUROC —— V2' 的核心判据（protocol §6.2 / §7）。

## 为什么是 AUROC

V2' 要回答的问题是：**在逐点置信度之外，空间构型信息还有没有独立的排序能力？**

换成可测的形式：
- 标签 `y = 1{error > τ}`：这一对是否"违约"。
- 分数 `s`：风险分数（越高越可疑）。两组对比：
  - **仅置信度组**：`s_conf = -mean(confidence)`（置信度低 → 风险高）
  - **置信度 + 构型组**：`s_full = g(confidence, 构型特征)`，g 在**校准集**上拟合
- 判据：`AUROC(s_full) > AUROC(s_conf)`，即构型带来了额外排序能力。

ΔAUROC 的显著性不能靠单点比较，必须给 CI —— 见 `bootstrap.cluster_bootstrap_diff`
（按场景重采样，protocol §7）。**CI 下界 > 0 才算 V2' 成立**，这是 G1 的 A 分支条件。

## 约定

- AUROC 用 Mann–Whitney U 统计量（秩和）实现，**并列分数取平均秩**。
  这与梯形法算 ROC 曲线下面积等价，但不受分箱影响。
- `score` 越大 → 越可能是正类（违约）。若传入的是"越大越好"的分数，先取负。
- 全是正类或全是负类时 AUROC 无定义 → 返回 `nan`，**不要静默返回 0.5**。
"""
from __future__ import annotations

import numpy as np


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """升序秩，并列取平均秩（1-based）。"""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    # 处理并列：同一取值内所有位置统一为平均秩
    xs = x[order]
    i = 0
    while i < xs.size:
        j = i
        while j + 1 < xs.size and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            avg = (i + 1 + j + 1) / 2.0
            ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """AUROC：score 越大越倾向 label=1。

    返回 nan 的情形：某一类完全缺失（无法定义）。调用方必须处理这个 nan，
    不要当成 0.5 —— 在小样本条件下（例如某退化档只出现 3 个违约）这种情况真会发生。
    """
    score = np.asarray(score, dtype=np.float64).ravel()
    label = np.asarray(label).ravel().astype(bool)
    if score.size != label.size:
        raise ValueError(f"score 与 label 长度不一致：{score.size} vs {label.size}")
    if score.size == 0:
        return float("nan")
    n_pos = int(label.sum())
    n_neg = int(score.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = _average_ranks(score)
    rank_sum_pos = float(ranks[label].sum())
    # Mann–Whitney U 的等价形式
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def auroc_with_ci(score, label, cluster_ids, B: int = 1000, alpha: float = 0.05, seed: int = 0):
    """AUROC + 按场景 cluster bootstrap 的 CI。返回 (auc, lo, hi, n_valid_replicates)。"""
    from d2r.metrics.bootstrap import cluster_bootstrap

    point = auroc(score, label)
    mean, lo, hi, n_ok = cluster_bootstrap(
        cluster_ids,
        lambda idx: auroc(score[idx], label[idx]),
        B=B,
        alpha=alpha,
        seed=seed,
    )
    return point, lo, hi, n_ok


def delta_auroc(
    score_a, score_b, label, cluster_ids, B: int = 1000, alpha: float = 0.05, seed: int = 0
):
    """ΔAUROC = AUROC(a) − AUROC(b)，配对 cluster bootstrap。

    返回 dict：点估计、CI、bootstrap 均值、有效重复数、以及 V2' 的判定字段。

    **判定字段 `ci_lower > 0` 才是 V2' 成立的证据**（protocol §7：主指标必须给 CI，
    且不允许只报点估计）。这里不做"看起来很显著"的解释，只给数。
    """
    from d2r.metrics.bootstrap import cluster_bootstrap_diff

    a_point = auroc(score_a, label)
    b_point = auroc(score_b, label)
    diff_point = a_point - b_point

    mean, lo, hi, n_ok = cluster_bootstrap_diff(
        cluster_ids,
        lambda idx: auroc(score_a[idx], label[idx]),
        lambda idx: auroc(score_b[idx], label[idx]),
        B=B,
        alpha=alpha,
        seed=seed,
    )
    return {
        "auroc_a": a_point,
        "auroc_b": b_point,
        "delta": diff_point,
        "delta_boot_mean": mean,
        "ci_lower": lo,
        "ci_upper": hi,
        "n_valid_replicates": n_ok,
        "alpha": alpha,
        "B": B,
        "v2_prime_positive": bool(np.isfinite(lo) and lo > 0.0),
    }
