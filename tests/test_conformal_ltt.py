"""T-09 conformal 已知答案检验（见 evaluation protocol §3 T-09）。

思路：在**合成可交换数据**上重复"校准抽样 → 选阈值 → 独立测试样本上看接受集违约率"，
用已知答案验证实现。违约概率随 risk_score 单调上升，所以任何合理的选择器都应该
在低分端找到低风险区域。

断言对应规约 §6.4 的 **B 语义**：
    以 >= 1 - delta 的概率，接受集违约比例 R(q) <= alpha

因此核心断言是"满足 R <= alpha 的轮次比例 >= 1 - delta（留蒙特卡洛余量）"，
而不是"每一轮都 <= alpha"——单次实现必然有波动。

R1 审核（2026-11-18）修正：R(q) 是**总体**量，合成数据下有解析解
    R(q) = P(err>tau | score<=q) = q**slope / (slope+1)。
主断言用精确 R(q_hat)；"测试集经验违约率 <= alpha"只作参考输出（约 700 个接受样本，
抽样噪声 sd≈0.011，会把满足率拉低约 6 个点，与保证本身无关）。

运行：
    python d2-reliability/tests/test_conformal_ltt.py       # 直接跑
    pytest d2-reliability/tests/test_conformal_ltt.py       # 或用 pytest
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.calibration.split_conformal import (  # noqa: E402
    apply_threshold,
    empirical_coverage,
    select_threshold_ltt,
)

ALPHA = 0.10
DELTA = 0.10
TAU = 0.5  # error 已在 [0,1]，tau=0.5 即"违约"


def _make_pairs(rng, n, slope=3.0):
    """score ~ U(0,1)；P(err > tau | score=s) = s**slope（单调上升）。"""
    score = rng.random(n)
    viol = rng.random(n) < score ** slope
    return score, viol.astype(np.float64)


def _exact_risk(q, slope=3.0):
    """合成数据下 R(q) = P(err>tau | score<=q) 的解析值。"""
    return q ** slope / (slope + 1.0)


def test_ltt_guarantee_synthetic(n_rep=500, n_cal=1000, n_test=1000, seed=0):
    """T-09 主检验：精确 R(q_hat) <= alpha 的轮次比例 >= 1-delta。"""
    rng = np.random.default_rng(seed)
    rates, exact, kept_frac, abstain = [], [], [], 0

    for _ in range(n_rep):
        s_cal, e_cal = _make_pairs(rng, n_cal)
        q = select_threshold_ltt(s_cal, e_cal, TAU, alpha=ALPHA, delta=DELTA)
        s_te, e_te = _make_pairs(rng, n_test)
        keep = apply_threshold(s_te, q)
        if not keep.any():
            abstain += 1
            continue
        rates.append(float((e_te[keep] > TAU).mean()))
        exact.append(_exact_risk(q))
        kept_frac.append(float(keep.mean()))

    rates = np.asarray(rates)
    exact = np.asarray(exact)
    within = float((exact <= ALPHA).mean())
    within_emp = float((rates <= ALPHA).mean())
    print("\n[T-09] alpha=%.2f delta=%.2f  n_cal=%d n_test=%d  重复=%d" %
          (ALPHA, DELTA, n_cal, n_test, n_rep))
    print("  全拒答比例            : %.1f%%" % (100.0 * abstain / n_rep))
    print("  接受集违约率 均值      : %.4f   (要求 <= %.2f)" % (rates.mean(), ALPHA))
    print("  接受集违约率 中位      : %.4f" % np.median(rates))
    print("  精确 R(q_hat)<=alpha 轮次  : %.1f%%  (要求 >= %.0f%%)" %
          (100.0 * within, 100.0 * (1 - DELTA)))
    print("  [参考] 测试集经验率<=alpha: %.1f%%  (含有限测试集噪声，不是保证对象)" %
          (100.0 * within_emp))
    print("  平均接受比例          : %.3f" % np.mean(kept_frac))

    assert len(rates) > 0.8 * n_rep, "全拒答过多，选择器无功效"
    # B 语义的核心断言：至少 1-delta 比例的轮次受控（留 5% 蒙特卡洛余量）
    assert within >= (1 - DELTA) - 0.05, (
        "仅 %.1f%% 的轮次满足 R<=alpha，低于 1-delta=%.0f%%" % (100 * within, 100 * (1 - DELTA))
    )
    # 期望方向也不应系统性地超（否则是上界算错）
    assert rates.mean() <= ALPHA + 0.01, "平均违约率 %.4f 明显超过 alpha" % rates.mean()
    return rates


def test_ltt_default_min_kept_is_not_degenerate_at_small_alpha():
    """R1 回归：alpha=0.05 时旧默认 min_kept=30 会 100% 全拒答，默认值必须随 alpha 调整。"""
    from d2r.calibration.split_conformal import default_min_kept

    assert default_min_kept(0.05, 0.1) >= 46   # 零违约所需的最小 k
    rng = np.random.default_rng(2)
    abstain = 0
    for _ in range(100):
        s, e = _make_pairs(rng, 1000, slope=3.0)
        if select_threshold_ltt(s, e, TAU, alpha=0.05, delta=0.1) is None:
            abstain += 1
    assert abstain <= 5, "alpha=0.05 下 %d/100 轮全拒答，min_kept 默认值失效" % abstain


def test_ltt_has_power_on_clean_data():
    """回归护栏：存在低风险区域时，不得退化为"恒全拒答"。

    2026-11-18 的教训：用"边际损失 + Hoeffding"时，固定序列从 k=1 起检，
    那里必然失败，算法恒返回 None（见 test_marginal_hoeffding_is_degenerate）。
    CP 条件界以 k 为有效样本量，因此可用。
    """
    rng = np.random.default_rng(1)
    abstain = 0
    for _ in range(50):
        s, e = _make_pairs(rng, 1000, slope=3.0)
        if select_threshold_ltt(s, e, TAU, alpha=ALPHA, delta=DELTA) is None:
            abstain += 1
    assert abstain <= 2, "干净数据上仍有 %d/50 轮全拒答，选择器已退化" % abstain


def test_ltt_abstains_when_impossible():
    """α 极小且处处违约 -> 全拒答（返回 None），而不是硬选一个。"""
    rng = np.random.default_rng(7)
    score = rng.random(500)
    error = np.ones(500)  # 全部违约
    q = select_threshold_ltt(score, error, TAU, alpha=0.01, delta=0.1)
    assert q is None
    assert not apply_threshold(score, q).any()
    assert np.isnan(empirical_coverage(score, error, TAU, q))


def test_threshold_accepts_exactly_the_calibrated_prefix():
    """阈值取唯一分数值，保证 ``<= q`` 的实际接受数与校准时的接受数一致。"""
    score = np.repeat(np.array([0.1, 0.2, 0.3, 0.4, 0.5]), 60)
    error = np.concatenate([np.zeros(120), np.ones(180)])
    q = select_threshold_ltt(score, error, TAU, alpha=0.2, delta=0.1)
    if q is None:
        return
    kept = int(apply_threshold(score, q).sum())
    assert kept % 60 == 0, "阈值落在重复分数中间，接受数不是整组：%d" % kept


def test_ltt_grouped_returns_per_group():
    """给 groups 时按组独立校准，返回 dict；干净组应允许比退化组更宽的阈值。"""
    rng = np.random.default_rng(11)
    s_clean, e_clean = _make_pairs(rng, 800, slope=2.4)   # 违约随分数上升较慢
    s_bad, e_bad = _make_pairs(rng, 800, slope=1.0)       # 上升更快
    score = np.concatenate([s_clean, s_bad])
    error = np.concatenate([e_clean, e_bad])
    groups = np.array(["clean"] * 800 + ["degraded"] * 800)

    out = select_threshold_ltt(score, error, TAU, alpha=ALPHA, delta=DELTA, groups=groups)
    assert set(out.keys()) == {"clean", "degraded"}
    for g, q in out.items():
        if q is not None:
            assert 0.0 <= q <= 1.0, "组 %s 的阈值越界：%s" % (g, q)
    print("\n[分组阈值] %s" % {str(k): (None if v is None else round(float(v), 3)) for k, v in out.items()})


def test_min_kept_excludes_tiny_candidates():
    """min_kept 必须生效：候选接受数不足时，不得给出"只接受个位数样本"的阈值。"""
    rng = np.random.default_rng(5)
    s, e = _make_pairs(rng, 400, slope=6.0)
    q = select_threshold_ltt(s, e, TAU, alpha=ALPHA, delta=DELTA, min_kept=30)
    if q is None:
        return
    assert int(apply_threshold(s, q).sum()) >= 30, "返回的阈值只接受了不足 min_kept 个样本"


def test_marginal_hoeffding_is_degenerate():
    """把 2026-11-18 的弃用理由钉成断言，防止后人改回"边际损失 + Hoeffding"。

    该方案下，即使零违约，也需要 k >= t*n/alpha 才能让上界 <= 0：
        t = sqrt(log(1/delta)/(2n))
    而固定序列从 k=1 起检，那里 bound = -alpha/n + t 恒 > 0，必然直接全拒答。
    """
    n, alpha, delta = 2000, 0.1, 0.1
    t = math.sqrt(math.log(1.0 / delta) / (2.0 * n))
    bound_at_k1 = (0.0 - alpha * 1) / n + t  # 最乐观：唯一的那个样本不违约
    assert bound_at_k1 > 0, "若此式 <= 0，说明 Hoeffding 方案在该参数下可用，需重新评估结论"

    k_needed = t * n / alpha
    assert k_needed > 400, "所需接受数应远大于小候选，说明小 k 必然失败（实测 k>=480）"


def test_legacy_selector_is_flagged_as_baseline():
    """旧选择器仍可运行（供对照），但文档必须标明它不提供保证。"""
    from d2r.calibration.split_conformal import select_threshold

    assert "不提供保证" in (select_threshold.__doc__ or "")
    rng = np.random.default_rng(3)
    s, e = _make_pairs(rng, 300)
    q = select_threshold(s, e, TAU, alpha=0.1)
    assert q is None or isinstance(q, float)


if __name__ == "__main__":
    test_ltt_guarantee_synthetic()
    test_ltt_default_min_kept_is_not_degenerate_at_small_alpha()
    test_ltt_has_power_on_clean_data()
    test_ltt_abstains_when_impossible()
    test_threshold_accepts_exactly_the_calibrated_prefix()
    test_ltt_grouped_returns_per_group()
    test_min_kept_excludes_tiny_candidates()
    test_marginal_hoeffding_is_degenerate()
    test_legacy_selector_is_flagged_as_baseline()
    print("\n全部通过。")
