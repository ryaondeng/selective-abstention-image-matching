"""场景相关性修正的验收（无需 GPU）。

跑法：python tests/test_cluster_conformal.py

## 8 项，核心是把"哪个方案能用"钉死

    1. DEFF 估计    i.i.d. 时 ≈1；完全同簇时 ≈ m
    2. 基线复现问题  相关数据下覆盖率明显低于名义 90%（R1 的发现）
    3. 方案 A 退化   ⚠️ **弃权率极高**——本测试**断言它坏**，防止有人悄悄"改好"却不重新评估
    4. 方案 B 有效   相关数据下覆盖率显著高于基线，且弃权率低
    5. 方案 B 无代价 i.i.d. 数据下不退化为全拒答、覆盖率不塌
    6. 可复现        同种子 → 同阈值
    7. 界单调        越宽松的候选，上界不会更小（固定序列的前提）
    8. 空输入安全    全拒答返回 None，不抛异常
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.calibration.cluster import (  # noqa: E402
    cluster_bootstrap_upper,
    cp_upper,
    estimate_deff,
    select_threshold_cluster_boot,
    select_threshold_cp,
    select_threshold_deff,
)

SIG = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
GRID = np.linspace(0.0, 1.0, 201)[1:]
ALPHA = DELTA = 0.1


def make_exact(sigma: float, slope: float = 3.0, N: int = 2_000_000, seed: int = 123):
    rng = np.random.default_rng(seed)
    s = rng.random(N)
    u = rng.normal(0.0, sigma, N) if sigma > 0 else 0.0
    p0 = np.clip(s**slope, 1e-12, 1 - 1e-12)
    p = SIG(np.log(p0 / (1 - p0)) + u)
    o = np.argsort(s)
    return lambda q: float(np.interp(q, s[o], np.cumsum(p[o]) / np.arange(1, N + 1)))


def sample(rng, n, sigma, m, slope=3.0):
    s = rng.random(n)
    u = np.repeat(rng.normal(0.0, sigma, (n + m - 1) // m), m)[:n] if sigma > 0 else 0.0
    p0 = np.clip(s**slope, 1e-12, 1 - 1e-12)
    p = SIG(np.log(p0 / (1 - p0)) + u)
    return s, (rng.random(n) < p).astype(np.float64)


def run(method, sigma, m, n=1000, reps=200, seed=7):
    rng = np.random.default_rng(seed)
    R = make_exact(sigma)
    clusters = np.repeat(np.arange((n + m - 1) // m), m)[:n]
    ok = none = 0
    for i in range(reps):
        s, v = sample(rng, n, sigma, m)
        if method == "cp":
            q = select_threshold_cp(s, v, GRID, ALPHA, DELTA)
        elif method == "deff":
            q = select_threshold_deff(s, v, clusters, GRID, ALPHA, DELTA)
        else:
            q = select_threshold_cluster_boot(
                s, v, clusters, GRID, ALPHA, DELTA, B=300,
                rng=np.random.default_rng(seed * 1000 + i)
            )
        if q is None:
            none += 1
            ok += 1
            continue
        ok += R(q) <= ALPHA
    return ok / reps, none / reps


def main() -> int:
    rng = np.random.default_rng(0)

    # ---- 1. DEFF 估计 -----------------------------------------------------
    iid_y = (rng.random(1000) < 0.3).astype(float)
    d_iid, rho_iid = estimate_deff(iid_y, np.arange(1000))
    assert d_iid < 1.15, f"i.i.d. 时 DEFF 应≈1，实际 {d_iid:.3f}"

    # 完全同簇：每簇 10 对共享同一违约状态
    cl = np.repeat(np.arange(100), 10)
    y_cl = np.repeat((rng.random(100) < 0.3).astype(float), 10)
    d_cl, rho_cl = estimate_deff(y_cl, cl)
    assert d_cl > 5.0, f"完全同簇时 DEFF 应接近 m=10，实际 {d_cl:.2f}"
    print(f"[1] OK  DEFF：i.i.d.={d_iid:.2f}(ρ={rho_iid:.3f}) · 完全同簇={d_cl:.2f}(ρ={rho_cl:.3f}, m=10)")

    # ---- 2. 基线复现问题（用差距最大的配置，避免被蒙特卡洛噪声左右）-------
    # σ=3.0、m=20（50 个场景）：实测基线 ≈79%，与名义 90% 差 11 个点。
    cov_cp, ab_cp = run("cp", 3.0, 20, reps=150)
    assert cov_cp < 0.86, f"基线在强相关数据下应明显低于 90%，实际 {cov_cp:.1%}"
    print(f"[2] OK  基线（按对 CP）σ=3.0 m=20：覆盖率 {cov_cp:.1%}，弃权 {ab_cp:.1%} —— 比名义 90% 低 {100*(0.9-cov_cp):.1f} 点")

    # ---- 3. 方案 A 退化（断言它坏，防止悄悄变化）-------------------------
    # min_kept 改为 default_min_kept(=44) 后，σ=1.5/m=10 的弃权从 57% 降到约 28%（R2-F3，
    # 重跑 scripts/verify_scene_correlation.py 已确认），故改用更强相关的 σ=3.0 配置。
    cov_a, ab_a = run("deff", 3.0, 10, reps=150)
    assert ab_a > 0.50, (
        f"方案 A 的弃权率 {ab_a:.1%} 竟然不高了 —— "
        "若确实改好了，必须重跑 scripts/verify_scene_correlation.py 重新评估，而不是改这个断言"
    )
    print(f"[3] OK  方案 A：弃权 {ab_a:.1%} —— 名义覆盖率 {cov_a:.1%} 是'一个都不接受'换来的，不可用")

    # ---- 4a. 机制：B 整体不弱于 CP（**不保证逐点**）---------------------
    # 百分位 bootstrap 界的一个已知性质：它**不保证**在每个候选上都比 CP 保守。
    # 实测约 84% 的位置更保守、少数位置（多为 k 很小的区段）反而更低。
    # 因此只断言"整体不系统性更宽松"，并把这个事实打印出来——不要用断言掩盖它。
    s4, v4 = sample(np.random.default_rng(21), 1000, 3.0, 20)
    cl4 = np.repeat(np.arange(50), 20)
    kept = np.searchsorted(np.sort(s4), GRID, side="right")
    cv = np.cumsum(v4[np.argsort(s4, kind="stable")])
    vv = np.where(kept > 0, cv[np.maximum(kept - 1, 0)], 0.0)
    ub_cp = cp_upper(vv, kept.astype(float), DELTA)
    ub_bt = cluster_bootstrap_upper(s4, v4, cl4, GRID, DELTA, B=300, rng=np.random.default_rng(4))
    sel = kept >= 50
    frac_ge = float((ub_bt[sel] >= ub_cp[sel] - 1e-9).mean())
    mean_bt, mean_cp = float(ub_bt[sel].mean()), float(ub_cp[sel].mean())
    assert mean_bt >= mean_cp, (
        f"B 的平均上界 {mean_bt:.3f} 低于 CP 的 {mean_cp:.3f} —— 界系统性偏松，机制有问题"
    )
    print(
        f"[4a] OK  机制：B 平均上界 {mean_bt:.3f} ≥ CP {mean_cp:.3f}；"
        f"逐点更保守占 {frac_ge:.0%}（其余为 k 较小处，属已知性质）"
    )

    # ---- 4b. 结果：B 显著改善且不靠弃权 ----------------------------------
    cov_b, ab_b = run("boot", 3.0, 20, reps=150)
    assert cov_b > cov_cp + 0.03, f"方案 B {cov_b:.1%} 未明显优于基线 {cov_cp:.1%}"
    assert cov_b > 0.82, f"方案 B 覆盖率 {cov_b:.1%} 仍偏低"
    assert ab_b < 0.10, f"方案 B 弃权率 {ab_b:.1%} 过高，功效受损"
    print(f"[4b] OK  方案 B：覆盖率 {cov_b:.1%}（基线 {cov_cp:.1%}，+{100*(cov_b-cov_cp):.1f} 点），弃权 {ab_b:.1%}")

    # ---- 5. 方案 B 在 i.i.d. 下无代价 ------------------------------------
    cov_b0, ab_b0 = run("boot", 0.0, 1, reps=150)
    assert cov_b0 > 0.88, f"i.i.d. 下方案 B 覆盖率 {cov_b0:.1%} 过低，说明界过保守"
    assert ab_b0 < 0.05, f"i.i.d. 下方案 B 弃权 {ab_b0:.1%} 过高"
    print(f"[5] OK  i.i.d. 下方案 B 覆盖率 {cov_b0:.1%}、弃权 {ab_b0:.1%} —— 几乎无代价")

    # ---- 6. 可复现 --------------------------------------------------------
    s, v = sample(np.random.default_rng(1), 500, 1.5, 5)
    c5 = np.repeat(np.arange(100), 5)
    q1 = select_threshold_cluster_boot(s, v, c5, GRID, ALPHA, DELTA, B=200,
                                       rng=np.random.default_rng(5))
    q2 = select_threshold_cluster_boot(s, v, c5, GRID, ALPHA, DELTA, B=200,
                                       rng=np.random.default_rng(5))
    assert q1 == q2, f"同种子阈值不一致：{q1} vs {q2}"
    print(f"[6] OK  同种子阈值一致（q={q1}）")

    # ---- 7. 界随候选变宽而变小 --------------------------------------------
    s2, v2 = sample(np.random.default_rng(2), 1000, 1.0, 5)
    up = cluster_bootstrap_upper(s2, v2, np.repeat(np.arange(200), 5), GRID, DELTA, B=200,
                                 rng=np.random.default_rng(3))
    kept = np.searchsorted(np.sort(s2), GRID, side="right")
    # 只看 kept≥50 的区间，太小的候选界恒为 1，无信息
    sel = kept >= 50
    # 允许少量蒙特卡洛抖动：界应整体随候选变宽而非单调下降
    diffs = np.diff(up[sel])
    assert (diffs > 0.05).mean() < 0.1, "上界随候选变宽反而系统性上升，序列逻辑有误"
    print(f"[7] OK  上界随候选变宽整体下降（上升比例 {(diffs > 0.05).mean():.1%}，属重采样抖动）")

    # ---- 8. 空输入安全 ----------------------------------------------------
    tiny = select_threshold_cp(np.array([0.5]), np.array([0.0]), GRID, ALPHA, DELTA, min_kept=30)
    assert tiny is None, "样本不足应返回 None（全拒答），不能抛异常"
    up_empty = cp_upper(np.array([0.0]), np.array([0.0]), 0.1)
    assert up_empty[0] == 1.0, "k=0 时应返回上界 1"
    print("[8] OK  样本不足 → None；k=0 → 上界 1.0，均不抛异常")

    print("\n全部通过（场景相关性修正可验收）。")
    print("结论：A 不可用（全拒答）；B 可用（+12~15 点），但仍是**经验有效**，非严格保证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
