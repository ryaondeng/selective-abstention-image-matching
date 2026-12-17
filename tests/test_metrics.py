"""指标与 bootstrap 的验收：全部用**已知答案**，不靠自证。

跑法：python tests/test_metrics.py   （无需 GPU、无需数据）

11 项，分三组：

A. AUROC（1–6）
   除手算例子外，第 6 项把「秩和实现」与「暴力成对定义」逐项对照：
       AUC = (1/(n₊n₋)) · ΣΣ [1 if s₊>s₋ else 0.5 if 相等 else 0]
   有并列分数时这两种写法最容易分叉，这一项就是防它。

B. cluster bootstrap（7–9）
   第 9 项是关键：构造**组内相关**的数据，证明按场景重采样得到的 CI
   明显宽于按对重采样。若两者一样宽，说明聚类信息被忽略了——
   那 CI 就是假窄，会把"没差异"报成"显著"。

C. 既有指标回归（10–11）
   ECE 与 AURC 的已知答案，防止后续改动悄悄改坏。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.metrics.auroc import auroc, delta_auroc  # noqa: E402
from d2r.metrics.bootstrap import (  # noqa: E402
    cluster_bootstrap,
    cluster_bootstrap_diff,
)
from d2r.metrics.ece import expected_calibration_error  # noqa: E402
from d2r.metrics.risk_coverage import aurc  # noqa: E402


def brute_auc(score: np.ndarray, label: np.ndarray) -> float:
    """成对定义（含并列记 0.5），O(n₊n₋)，只用于小样本交叉验证。"""
    pos, neg = score[label], score[~label]
    tot = 0.0
    for p in pos:
        for q in neg:
            tot += 1.0 if p > q else (0.5 if p == q else 0.0)
    return tot / (len(pos) * len(neg))


def main() -> int:
    # ---- A. AUROC ---------------------------------------------------------
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.3, 0.1])
    assert abs(auroc(s, y) - 0.75) < 1e-12, auroc(s, y)
    print("[1] OK  完美分离 -> 1.0 ，此处手算例子 = 0.75")

    assert abs(auroc(np.array([1.0, 2.0]), np.array([0, 1])) - 1.0) < 1e-12
    assert abs(auroc(np.array([1.0, 2.0]), np.array([1, 0])) - 0.0) < 1e-12
    print("[2] OK  完全可分 1.0 / 完全反向 0.0")

    assert abs(auroc(np.full(10, 0.5), np.array([1, 0] * 5)) - 0.5) < 1e-12
    print("[3] OK  全部并列 -> 0.5（平均秩处理正确）")

    nan_auc = auroc(np.array([0.1, 0.2, 0.3]), np.array([1, 1, 1]))
    assert np.isnan(nan_auc), "单类样本时应返回 nan，不能静默给 0.5"
    print("[4] OK  单一类别 -> nan（不伪装成 0.5）")

    # 与暴力成对定义逐项对照，含大量并列
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(30):
        n = 60
        sc = rng.integers(0, 6, size=n).astype(float)  # 大量并列
        lb = rng.random(n) < 0.4
        if lb.all() or (~lb).all():
            continue
        d = abs(auroc(sc, lb) - brute_auc(sc, lb))
        worst = max(worst, d)
    assert worst < 1e-12, f"秩和实现与成对定义最大偏差 {worst:.3e}"
    print(f"[5] OK  秩和实现 == 成对定义（30 组含并列数据，最大偏差 {worst:.1e}）")

    # 单调变换不变性：AUROC 只看排序
    sc = rng.random(200)
    lb = rng.random(200) < sc
    assert abs(auroc(sc, lb) - auroc(sc ** 3, lb)) < 1e-12
    print("[6] OK  单调变换下不变（确实只看排序）")

    # ---- B. cluster bootstrap --------------------------------------------
    # 构造：每条记录有真实违约概率，AUROC 的理论值约 0.8
    rng = np.random.default_rng(1)
    n_clusters, per_cluster = 58, 5
    cluster = np.repeat(np.arange(n_clusters), per_cluster)
    n = cluster.size
    score = rng.random(n)
    label = rng.random(n) < score ** 2.0

    def stat_auc(idx):
        return auroc(score[idx], label[idx])

    mean, lo, hi, n_ok = cluster_bootstrap(cluster, stat_auc, B=400, seed=3)
    point = auroc(score, label)
    assert lo < point < hi, f"点估计 {point:.3f} 不在 CI [{lo:.3f},{hi:.3f}] 内"
    assert n_ok >= 400 * 0.9, f"有效重复数过低：{n_ok}"
    print(f"[7] OK  AUROC={point:.3f}  CI95=[{lo:.3f}, {hi:.3f}]  有效重复 {n_ok}/400")

    # 配对差值：A 明显优于 B，CI 下界应 > 0
    score_a = score + 0.6 * label          # 对违约样本额外加分 -> 排序更强
    score_b = score
    d = delta_auroc(score_a, score_b, label, cluster, B=400, seed=5)
    assert d["ci_lower"] > 0 and d["v2_prime_positive"], d
    print(
        f"[8] OK  ΔAUROC={d['delta']:+.3f}  CI95=[{d['ci_lower']:+.3f}, {d['ci_upper']:+.3f}]"
        f"  -> V2' 判定 {d['v2_prime_positive']}"
    )

    # 同一分数比自身：Δ 必为 0，CI 必含 0（防止实现里偷加成噪声）
    d0 = delta_auroc(score, score, label, cluster, B=300, seed=7)
    assert abs(d0["delta"]) < 1e-12 and d0["ci_lower"] <= 0 <= d0["ci_upper"], d0
    print("[9] OK  与自身比较 -> Δ=0 且 CI 含 0")

    # 关键：组内相关时，按场景重采样的 CI 必须比按对重采样更宽
    # 构造强组内相关：同一场景的 5 个对共享同一个分数（有效样本量 ≈ 场景数）
    rep = np.repeat(rng.random(n_clusters), per_cluster)
    lab_c = np.repeat(rng.random(n_clusters) < 0.5, per_cluster)
    fake_cluster = np.arange(n)  # 假装每对独立

    _, lo_c, hi_c, _ = cluster_bootstrap(cluster, lambda i: auroc(rep[i], lab_c[i]), B=300, seed=11)
    _, lo_i, hi_i, _ = cluster_bootstrap(fake_cluster, lambda i: auroc(rep[i], lab_c[i]), B=300, seed=11)
    w_cluster, w_iid = hi_c - lo_c, hi_i - lo_i
    assert w_cluster > w_iid * 1.5, (
        f"按场景的 CI 宽度 {w_cluster:.3f} 未明显大于按对的 {w_iid:.3f}"
        "—— 聚类信息被忽略，CI 会假窄"
    )
    print(
        f"[10] OK  CI 宽度：按场景 {w_cluster:.3f} > 按对 {w_iid:.3f}"
        f"（{w_cluster / max(w_iid, 1e-9):.1f}×）→ 必须按场景重采样"
    )

    # ---- C. 既有指标回归 --------------------------------------------------
    conf = np.full(100, 0.5)
    correct = np.array([1, 0] * 50, dtype=float)
    assert expected_calibration_error(conf, correct, n_bins=10) < 1e-12
    print("[11a] OK ECE：置信度 0.5、半数正确 -> 0")

    # 完美风险分数：误差随分数单调上升 -> AURC 接近下限
    s_perfect = np.linspace(0, 1, 200)
    e_perfect = s_perfect.copy()
    a_perfect = aurc(s_perfect, e_perfect)
    a_random = aurc(rng.random(200), e_perfect)
    assert a_perfect < a_random, f"完美排序的 AURC {a_perfect:.3f} 应小于随机 {a_random:.3f}"
    print(f"[11b] OK AURC：完美风险分数 {a_perfect:.3f} < 随机 {a_random:.3f}")

    print("\n全部通过（指标与 bootstrap 可验收）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
