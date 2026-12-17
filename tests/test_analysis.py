"""V1 / V2' 分析层与构型特征的验收（无需 GPU）。

  1. 特征：共线 → hull≈0、cov_ratio≈0；均匀 → hull 大、熵高；与点序无关；签名里没有 GT；kpts1 不影响 hull
  2. V2' 统计机器：已知答案的数据表（构型有/无增量、点数与内点率有信息而构型是噪声）
  3. 泄漏护栏：序列交集、校准/测试角色互换、split 列不符、重复 pair_id、条件不一致 → 拒绝
  4. 行独立性：测试集每行的得分只取决于该行本身（挡住"用测试集统计量标准化/分位数"这一类泄漏）
  5. 判定逻辑：CI 下界与幅度门槛缺一不可；AURC 非劣效；G1 聚合
  6. 数值稳健：常数列剔除、越界截尾、NaN 补法、AURC 并列与封顶
  7. V1：等宽/等频 ECE 手算、饱和分布的有效箱数警告、ΔECE 符号与判据
  8. 退化单应 → 失败（inf），标签判违约
  9. 端到端：合成匹配 → pairs.csv → run_v2prime，管道不崩且能检出"构型"（数字不入论文）

2026-11-19 按 T3 复审（review/20261118-T3-V2prime-V1代码复审/）补强；变异检验见
scripts/diagnostics/mutation_check_analysis.py。

跑法：python tests/test_analysis.py   或   pytest tests/test_analysis.py
"""
from __future__ import annotations

import csv
import inspect
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.analysis import v1, v2prime  # noqa: E402
from d2r.features.config import ALL_COLS, CONFIG_COLS, pair_features  # noqa: E402
from d2r.metrics.auroc import auroc, delta_auroc  # noqa: E402
from d2r.metrics.risk_coverage import ERR_CAP_PX, aurc, cap_error  # noqa: E402

H, W = 768, 1024


def _feats(p0, conf=None, p1=None, mask=None):
    n = len(p0)
    conf = np.full(n, 0.8) if conf is None else conf
    p1 = p0 + 1.0 if p1 is None else p1
    return pair_features(p0, p1, conf, (H, W), np.ones(n, bool) if mask is None else mask)


def test_feature_geometry_sanity():
    rng = np.random.default_rng(0)
    spread = rng.uniform([0, 0], [W, H], size=(300, 2))
    t = rng.uniform(0, 1, (300, 1))
    line = np.array([100.0, 100.0]) + t * np.array([800.0, 500.0])
    blob = np.array([512.0, 384.0]) + rng.normal(0, 15, (300, 2))
    fs, fl, fb = _feats(spread), _feats(line), _feats(blob)
    assert fl["hull_frac"] < 1e-6 and fl["cov_ratio"] < 1e-6
    assert fs["hull_frac"] > 0.8 and fs["grid_entropy"] > 0.95 and fs["cov_ratio"] > 0.5
    assert fb["hull_frac"] < 0.05 and fb["grid_entropy"] < fs["grid_entropy"]
    assert fl["dlt_cond"] > fs["dlt_cond"], "共线时 DLT 应更病态"
    perm = rng.permutation(300)
    a, b = _feats(spread), _feats(spread[perm])
    for k in ALL_COLS:
        assert np.isclose(a[k], b[k], equal_nan=True), k


def test_features_have_no_gt_inputs():
    params = list(inspect.signature(pair_features).parameters)
    assert params == ["kpts0", "kpts1", "confidence", "size", "inlier_mask"], params


def test_feature_edges_hull_kpts1_inlier_ratio():
    rng = np.random.default_rng(10)
    p0 = rng.uniform([0, 0], [W, H], size=(200, 2))
    a = _feats(p0, p1=p0 + 1.0)
    b = _feats(p0, p1=rng.uniform([0, 0], [W, H], size=(200, 2)))     # 换一组完全不同的 kpts1
    for k in ("hull_frac", "grid_entropy", "cov_ratio"):
        assert a[k] == b[k], f"{k} 不应依赖 kpts1"
    m = np.zeros(200, bool)
    m[:50] = True
    assert abs(_feats(p0, mask=m)["inlier_ratio"] - 0.25) < 1e-12          # 随 mask 变化
    assert _feats(p0, mask=np.zeros(200, bool))["inlier_ratio"] == 0.0
    for n in range(0, 5):                                                  # n=0..4 不崩
        f = _feats(rng.uniform([0, 0], [W, H], size=(n, 2))) if n else pair_features(
            np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), (H, W), np.zeros(0, bool))
        assert np.isnan(f["dlt_cond"]) if n < 4 else np.isfinite(f["dlt_cond"])


# --------------------------------------------------------------------------- #
# 合成表
# --------------------------------------------------------------------------- #
def _table(n_scenes, per, rng, effect, prefix, split="cal", inl_effect=0.0, cond="clean"):
    n = n_scenes * per
    seq = np.repeat([f"{prefix}{i:03d}" for i in range(n_scenes)], per).astype(object)
    conf = rng.uniform(0.2, 0.9, n)
    hull = rng.uniform(0.02, 0.9, n)
    inl = rng.uniform(0.2, 0.9, n)
    logit = -6.0 * (conf - 0.55) - (effect * 8.0 * (hull - 0.4)) - inl_effect * 8.0 * (inl - 0.55)
    viol = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    d = {"pair_id": np.array([f"{split}/{prefix}/{i}" for i in range(n)], dtype=object),
         "seq_id": seq, "kind": np.array(["viewpoint"] * n, dtype=object),
         "split": np.array([split] * n, dtype=object), "condition": np.array([cond] * n, dtype=object),
         "viol": viol, "error_px": np.where(viol > 0, 5.0 + rng.random(n) * 20, rng.random(n) * 2)}
    d.update({
        "f_conf_mean": conf, "f_conf_median": conf + rng.normal(0, 0.02, n),
        "f_conf_topk": np.clip(conf + 0.1, 0, 1), "f_log_n": rng.normal(6, 0.5, n),
        "f_inlier_ratio": inl, "f_hull_frac": hull,
        "f_grid_entropy": np.clip(hull + rng.normal(0, 0.05, n), 0, 1),
        "f_cov_ratio": rng.uniform(0.1, 1, n), "f_dlt_cond": rng.normal(3, 0.5, n),
    })
    return d


def _pair(rng, effect=0.0, inl_effect=0.0, n=80):
    return (_table(n, 5, rng, effect, "c", "cal", inl_effect), _table(n, 5, rng, effect, "t", "test", inl_effect))


def test_v2prime_known_answers():
    rng = np.random.default_rng(1)
    null_cal, null_te = _pair(rng, 0.0)
    eff_cal, eff_te = _pair(rng, 1.0)
    r0 = v2prime.run_v2prime(null_cal, null_te, B=200, seed=0)
    r1 = v2prime.run_v2prime(eff_cal, eff_te, B=200, seed=0)
    assert not r0["passes_primary"] and not r0["passes_controlled"], f"无增量数据却判通过：{r0['D_vs_Afit']} {r0['C_vs_B']}"
    assert r1["passes_primary"] and r1["passes_controlled"] and r1["passes_strong"], \
        f"有增量数据未检出：{r1['D_vs_Afit']} {r1['C_vs_B']}"
    assert r1["D_vs_Afit"]["delta"] > r0["D_vs_Afit"]["delta"] + 0.05
    assert r1["n_scenes_test"] == 80 and not r1["warn_few_positives"]
    # 辅判据：构型有信息时 EQ_full 不劣于 EQ_conf；构型是噪声时（等权稀释了置信度）应判不通过
    assert r1["passes_aux"] and r1["AURC_viol_eqfull_minus_eqconf"]["delta"] < 0, r1["AURC_viol_eqfull_minus_eqconf"]
    assert not r0["passes_aux"] and r0["AURC_viol_eqfull_minus_eqconf"]["delta"] > 0, r0["AURC_viol_eqfull_minus_eqconf"]
    # A 的方向：置信度越低越危险，信息量足够时 AUROC 必须 > 0.5（翻转方向的 bug 会让它 < 0.5）
    assert r1["auroc"]["A_conf_only"] > 0.6 and r1["auroc"]["A_fit_conf"] > 0.6
    assert abs(r1["auroc"]["A_conf_only"] - auroc(1.0 - eff_te["f_conf_mean"], eff_te["viol"].astype(int))) < 1e-12


def test_primary_is_not_driven_by_controls():
    """T3-B2：构型 4 列是噪声、只有 inlier_ratio 带信息时，主判据与受控判据都不应通过；
    而"含点数/内点率"的描述性 C−A 会显著为正——它不得再被当成构型增量。"""
    rng = np.random.default_rng(2)
    cal, te = _pair(rng, effect=0.0, inl_effect=1.0, n=100)
    r = v2prime.run_v2prime(cal, te, B=200, seed=0)
    assert not r["passes_primary"], f"构型是噪声却判主判据通过：{r['D_vs_Afit']}"
    assert not r["passes_controlled"], f"构型是噪声却判受控判据通过：{r['C_vs_B']}"
    assert r["C_vs_A_descriptive"]["delta"] > 0.05, "描述性 C−A 应被 inlier_ratio 抬高（这正是它不能当主判据的原因）"


def test_v2prime_rejects_bad_inputs():
    rng = np.random.default_rng(3)
    cal, te = _pair(rng, 0.0, n=20)

    def expect(fn, needle):
        try:
            fn()
        except ValueError as e:
            assert needle in str(e), (needle, str(e))
        else:
            raise AssertionError(f"未拒绝：{needle}")

    a, b = _table(20, 5, rng, 0.0, "x", "cal"), _table(20, 5, rng, 0.0, "x", "test")  # 同名序列
    expect(lambda: v2prime.run_v2prime(a, b, B=50), "交集")
    expect(lambda: v2prime.run_v2prime(te, cal, B=50), "split")             # 校准/测试角色互换
    wrong = dict(cal)
    wrong["split"] = np.array(["test"] * len(cal["viol"]), dtype=object)
    expect(lambda: v2prime.run_v2prime(wrong, te, B=50), "split")           # split 列不符
    dup = {k: np.concatenate([v, v]) for k, v in cal.items()}
    dup["seq_id"] = np.concatenate([cal["seq_id"], cal["seq_id"]])
    expect(lambda: v2prime.run_v2prime(dup, te, B=50), "pair_id")           # 重复 pair_id（拼了多个条件）
    pool = dict(te)
    pool["condition"] = np.array(["clean", "jpeg:1"] * (len(te["viol"]) // 2), dtype=object)
    expect(lambda: v2prime.run_v2prime(cal, pool, B=50), "条件不一致")      # 单条件对 pool
    expect(lambda: v2prime.run_v2prime(cal, te, B=50, cal_meta={"matcher": "a"}, test_meta={"matcher": "b"}),
           "matcher")
    expect(lambda: v2prime.run_v2prime(cal, te, B=50, kind="illumination"), "为空")


def test_row_independence_no_test_statistics_leak():
    """测试集每行的分数只取决于该行本身：对子集打分 == 全集分数取子集；改动其余行不影响该行。"""
    rng = np.random.default_rng(4)
    cal, te = _pair(rng, 1.0, n=40)
    cols_sets = {"A_fit": v2prime.CONF_COLS, "D": v2prime.CONF_COLS + v2prime.CONFIG_COLS,
                 "C": v2prime.CONF_COLS + v2prime.CONTROL_COLS + v2prime.CONFIG_COLS}
    keep = np.arange(len(te["viol"])) % 3 == 0
    sub = v2prime.subset(te, keep)
    pert = {k: v.copy() for k, v in te.items()}
    for c in ("f_conf_mean", "f_log_n", "f_hull_frac", "f_dlt_cond"):
        pert[c][~keep] = pert[c][~keep] * 5 + 100          # 把其余行改得面目全非
    for name, cols in cols_sets.items():
        m = v2prime.LogisticScore(cols).fit(cal)
        full = m.score(te)
        assert np.array_equal(m.score(sub), full[keep]), f"{name}: 子集打分与全集不一致"
        assert np.array_equal(m.score(v2prime.subset(pert, keep)), full[keep]), f"{name}: 受其余行影响"
    for cols in (v2prime.CONF_COLS, v2prime.CONF_COLS + v2prime.CONFIG_COLS):
        full = v2prime.equal_weight_score(te, cols, cal)
        assert np.array_equal(v2prime.equal_weight_score(sub, cols, cal), full[keep]), "EQ 分数不是逐行的"


def test_n_bins_edges_come_from_calibration_set():
    rng = np.random.default_rng(11)
    cal = {"f_log_n": rng.normal(6.0, 0.5, 400)}
    shifted = {"f_log_n": rng.normal(16.0, 0.5, 400)}      # 测试集整体偏高：按校准集边界应全在最高箱
    assert set(np.unique(v2prime._n_bins(cal, shifted))) == {3}
    assert set(np.unique(v2prime._n_bins(cal, cal))) == {0, 1, 2, 3}


def test_delta_auroc_is_paired():
    rng = np.random.default_rng(5)
    s, y = rng.random(300), (rng.random(300) < 0.4).astype(int)
    cl = np.repeat(np.arange(60), 5)
    r = delta_auroc(s, s.copy(), y, cl, B=100, seed=0)
    assert r["delta"] == 0 and r["ci_lower"] == 0 and r["ci_upper"] == 0, r


def test_pass_logic_needs_both_ci_and_magnitude():
    import d2r.analysis.v2prime as m

    orig = m.delta_auroc
    try:
        for positive, delta, expect in ((True, 0.01, False), (False, 0.05, False), (True, 0.05, True)):
            m.delta_auroc = lambda *a, **k: {"v2_prime_positive": positive, "delta": delta}
            got = m._ci_dict(None, None, None, None, 1, 0)["passes"]
            assert got is expect, (positive, delta, got)
    finally:
        m.delta_auroc = orig


def test_aggregate_g1_counts_matchers():
    ok = {"passes_primary": True, "passes_controlled": True, "passes_strong": True, "passes_aux": True}
    half = {"passes_primary": True, "passes_controlled": False, "passes_strong": False, "passes_aux": False}
    r = v2prime.aggregate_g1({"x": ok, "y": half})
    assert r["g1_a_primary"] and not r["g1_a_strong"] and r["strong_pass"] == ["x"], r
    assert not v2prime.aggregate_g1({"x": ok})["g1_a_primary"]


def test_tau_parameter_changes_labels():
    rng = np.random.default_rng(6)
    cal, te = _pair(rng, 1.0, n=40)
    r3 = v2prime.run_v2prime(cal, te, B=50, seed=0)
    r10 = v2prime.run_v2prime(cal, te, B=50, seed=0, tau=10.0)
    assert r3["tau"] == 3.0 and r10["tau"] == 10.0
    assert r10["n_pos"] != r3["n_pos"]
    assert r10["n_pos"] == int((~(te["error_px"] <= 10.0)).sum())
    # error_px 为 inf/NaN 的行，任何 τ 下都判违约
    t2 = {k: v.copy() for k, v in te.items()}
    t2["error_px"][:3] = [np.inf, np.nan, np.inf]
    assert v2prime._labels(t2, 50.0)[:3].tolist() == [1, 1, 1]


def test_constant_column_and_clipping_are_safe():
    """T3-I2/I3：tiny-RoMa 的 log_n 恒定；测试集里出现偏离值或越界构型，得分不得爆炸。"""
    rng = np.random.default_rng(7)
    cal, te = _pair(rng, 1.0, n=60)
    cal["f_log_n"] = np.full(len(cal["viol"]), 8.5173932)
    te["f_log_n"] = np.full(len(te["viol"]), 8.5173932)
    te["f_log_n"][0] = 8.5173932 - 1e-3                       # 测试集里一个 n=4999 的对
    m = v2prime.LogisticScore(v2prime.CONF_COLS + v2prime.CONTROL_COLS + v2prime.CONFIG_COLS).fit(cal)
    assert "log_n" in m.dropped_ and "log_n" not in m.coef()
    sc = m.score(te)
    assert np.all(np.isfinite(sc)) and np.abs(sc).max() < 20, f"得分爆炸：{np.abs(sc).max()}"
    # 越界截尾：dlt_cond=1e6 的行与取校准集上界的行得分相同（分位数截尾，而不是无界外推）
    ext, edge = {k: v[:2].copy() for k, v in te.items()}, {k: v[:2].copy() for k, v in te.items()}
    ext["f_dlt_cond"][:] = 1e6
    edge["f_dlt_cond"][:] = m.hi_[list(m.cols).index("dlt_cond")]
    ext["f_hull_frac"][:] = -1.0
    edge["f_hull_frac"][:] = m.lo_[list(m.cols).index("hull_frac")]
    assert np.allclose(m.score(ext), m.score(edge)), "越界值没有被截尾"
    # n 分箱在 n 恒定时只剩一个有效箱，且被如实报告
    te2 = {k: v.copy() for k, v in te.items()}
    te2["f_log_n"][:] = 8.5173932
    r = v2prime.run_v2prime(cal, te2, B=100, seed=0)
    assert r["n_bins_effective"] == 1 and "log_n" in r["dropped_cols"]["B"]


def test_nan_features_use_calibration_median():
    rng = np.random.default_rng(8)
    cal, te = _pair(rng, 1.0, n=40)
    cal["f_dlt_cond"][:5] = np.nan
    m = v2prime.LogisticScore(v2prime.CONF_COLS + v2prime.CONFIG_COLS).fit(cal)
    med = float(np.nanmedian(cal["f_dlt_cond"]))
    a = {k: v[:6].copy() for k, v in te.items()}
    b = {k: v[:6].copy() for k, v in te.items()}
    a["f_dlt_cond"][:] = np.nan
    b["f_dlt_cond"][:] = med
    assert np.all(np.isfinite(m.score(a))) and np.allclose(m.score(a), m.score(b)), "NaN 应按校准集中位数补"


def test_equal_weight_and_aurc_directions():
    rng = np.random.default_rng(9)
    cal, te = _pair(rng, 1.0, n=60)
    # EQ：hull 越大越安全（RISK_SIGN=-1），即 hull 大 → 风险分数低
    lo_h, hi_h = {k: v[:1].copy() for k, v in te.items()}, {k: v[:1].copy() for k, v in te.items()}
    lo_h["f_hull_frac"][:], hi_h["f_hull_frac"][:] = 0.05, 0.85
    assert v2prime.equal_weight_score(lo_h, ("hull_frac",), cal)[0] > v2prime.equal_weight_score(hi_h, ("hull_frac",), cal)[0]
    # AURC：好的排序（先纳入低风险）AURC 更小；并列分数不依赖行序；inf 与超大误差都封顶
    err = np.array([0.5, 1.0, 2.0, 50.0, 1e4, np.inf])
    good, bad = np.arange(6.0), -np.arange(6.0)
    assert aurc(good, np.minimum(err, ERR_CAP_PX)) < aurc(bad, np.minimum(err, ERR_CAP_PX))
    capped = cap_error(err)
    assert capped.max() == ERR_CAP_PX and capped[4] == ERR_CAP_PX and capped[5] == ERR_CAP_PX
    e = rng.random(40) * 10
    tied = np.zeros(40)
    base = aurc(tied, e)
    for _ in range(5):
        p = rng.permutation(40)
        assert abs(aurc(tied[p], e[p]) - base) < 1e-12, "并列分数的 AURC 依赖行序"
    assert abs(base - aurc(tied, np.full(40, e.mean()))) < 1e-12


def test_stratified_auroc_single_bin_equals_plain():
    rng = np.random.default_rng(3)
    s, y = rng.random(300), (rng.random(300) < 0.3).astype(int)
    assert abs(v2prime.stratified_auroc(s, y, np.zeros(300, int)) - auroc(s, y)) < 1e-12
    # 缺类的箱不贡献：箱 1 只有负类，结果等于只看箱 0
    b = np.r_[np.zeros(200, int), np.ones(100, int)]
    y2 = np.r_[y[:200], np.zeros(100, int)]
    assert abs(v2prime.stratified_auroc(s, y2, b) - auroc(s[:200], y2[:200])) < 1e-12


# --------------------------------------------------------------------------- #
# V1
# --------------------------------------------------------------------------- #
def _hist(acc):
    n = np.full(v1.HIST_BINS, 100.0)
    return n, n * np.asarray(acc)


def test_v1_ece_known_answers():
    n, c = _hist(v1._CENTERS)                   # 准确率 = 置信度
    assert v1.ece_from_hist(n, c, 10) < 0.02 and v1.ece_equal_width(n, c, 10) < 0.02
    n, c = _hist(v1._CENTERS * 0.5)             # 置信度偏高一倍
    assert v1.ece_from_hist(n, c, 10) > 0.2 and v1.ece_equal_width(n, c, 10) > 0.2
    bins = v1.equal_mass_bins(n, c, 10)
    assert abs(sum(b[2] for b in bins) - n.sum()) < 1e-9 and 8 <= len(bins) <= 10
    # 手算：全部匹配落在置信度 0.99 附近的细箱（第 49 箱，中心 0.99），准确率 0.80 → ECE = 0.19，箱数无关
    n = np.zeros(v1.HIST_BINS)
    c = np.zeros(v1.HIST_BINS)
    n[49], c[49] = 1000.0, 800.0
    assert abs(v1.ece_equal_width(n, c, 10) - 0.19) < 1e-9
    assert abs(v1.ece_from_hist(n, c, 10) - 0.19) < 1e-9 and abs(v1.ece_from_hist(n, c, 20) - 0.19) < 1e-9
    # 两个箱：一半匹配在 0.05（准确率 0.05），一半在 0.95（准确率 0.55）→ ECE = 0.5·0 + 0.5·0.4 = 0.2
    n = np.zeros(v1.HIST_BINS)
    c = np.zeros(v1.HIST_BINS)
    n[2], c[2] = 500.0, 25.0
    n[47], c[47] = 500.0, 275.0
    assert abs(v1.ece_equal_width(n, c, 10) - 0.2) < 1e-9
    # 逐箱方向：平均置信度低于准确率时同样取绝对值
    n = np.zeros(v1.HIST_BINS)
    c = np.zeros(v1.HIST_BINS)
    n[10], c[10] = 100.0, 90.0   # 置信度 0.21，准确率 0.9
    assert abs(v1.ece_equal_width(n, c, 10) - 0.69) < 1e-9


def test_v1_saturation_reports_effective_bins():
    """T3-B1：置信度饱和时等频箱塌缩，必须如实报告，不能让 10/15/20 看起来是三个不同的检验。"""
    n = np.zeros(v1.HIST_BINS)
    c = np.zeros(v1.HIST_BINS)
    n[49], c[49] = 9650.0, 9000.0
    n[40], c[40] = 350.0, 300.0
    eb = v1.effective_bins(n)
    # 低置信度那 3.5% 的质量与顶箱落在同一个"粗箱"里，等频合并后只剩 1 个箱
    assert eb["effective"] == {10: 1, 15: 1, 20: 1} and eb["warn_bins"], eb
    assert abs(v1.ece_from_hist(n, c, 10) - v1.ece_from_hist(n, c, 20)) < 1e-12   # 三个"等频"ECE 退化为同一个数
    spread = v1.effective_bins(np.full(v1.HIST_BINS, 100.0))
    assert not spread["warn_bins"] and spread["effective"][10] == 10, spread


def _v1_table(delta_acc, n_scenes=40, per=5, seed=0, pid_prefix="p"):
    rng = np.random.default_rng(seed)
    n = n_scenes * per
    hn, hc = [], []
    for i in range(n):
        cnt = rng.integers(30, 60, v1.HIST_BINS).astype(float)
        acc = np.clip(v1._CENTERS - delta_acc + rng.normal(0, 0.03, v1.HIST_BINS), 0, 1)
        hn.append(";".join(str(int(x)) for x in cnt))
        hc.append(";".join(str(int(x)) for x in np.floor(cnt * acc)))
    return {"pair_id": np.array([f"{pid_prefix}{i}" for i in range(n)], dtype=object),
            "seq_id": np.repeat([f"s{i}" for i in range(n_scenes)], per).astype(object),
            "kind": np.array(["viewpoint"] * n, dtype=object),
            "hist_n": np.array(hn, dtype=object), "hist_c": np.array(hc, dtype=object),
            "viol": np.zeros(n), "error_px": np.full(n, 1.0), "mean_conf": np.full(n, 0.7)}


def test_v1_delta_sign_and_degrades_logic():
    clean = _v1_table(0.0, seed=1)             # 校准良好
    worse = _v1_table(0.25, seed=2)            # 过度自信
    same = _v1_table(0.0, seed=3)
    r = v1.compare_to_clean(clean, worse, B=100, seed=0)
    assert r["delta_ece_w10"] > 0.15 and r["ci_lower"] > 0 and r["degrades"], r
    flip = v1.compare_to_clean(worse, clean, B=100, seed=0)
    assert flip["delta_ece_w10"] < -0.15 and not flip["degrades"], "ΔECE 符号取反了"
    assert abs(r["delta_ece_w10"] + flip["delta_ece_w10"]) < 1e-9, "a/b 对调应只改变符号"
    s = v1.compare_to_clean(clean, same, B=100, seed=0)
    assert abs(s["delta_ece_w10"]) < 0.02 and not s["degrades"], s
    small = _v1_table(0.01, seed=4)            # 有方向但幅度不到门槛：CI 即使 >0 也不判"明显劣化"
    t = v1.compare_to_clean(clean, small, B=100, seed=0)
    assert t["delta_ece_w10"] < v1.MIN_DELTA_ECE and not t["degrades"], t
    for tb in (clean, worse):                  # hist_c ≤ hist_n
        assert (v1._parse(tb["hist_c"]) <= v1._parse(tb["hist_n"])).all()


def test_v1_condition_summary_filters_kind_and_reports_bins():
    t = _v1_table(0.1, n_scenes=20, seed=5)
    t2 = {k: v.copy() for k, v in t.items()}
    t2["kind"][: len(t2["kind"]) // 2] = "illumination"
    a = v1.condition_summary(t2, B=50)
    b = v1.condition_summary(t2, B=50, kind=None)
    assert a["n_pairs"] == len(t["kind"]) // 2 and b["n_pairs"] == len(t["kind"])
    assert a["kind"] == "viewpoint" and set(a["effective_bins"]) == {10, 15, 20} and "warn_bins" in a
    m = t2["kind"] == "viewpoint"
    assert a["n_matches"] == int(v1._parse(t2["hist_n"][m]).sum()), "n_matches 必须来自 hist_n（hist_c/hist_n 是否对调？）"
    assert abs(a["ece_w10"] - 0.1) < 0.03, f"准确率 = 置信度 − 0.1 时 ECE 应≈0.1，得到 {a['ece_w10']:.3f}"
    assert np.isfinite(a["ece_w10"]) and a["ece_w10_ci"][0] <= a["ece_w10"] <= a["ece_w10_ci"][1]


def test_v1_compare_requires_aligned_pairs():
    d = {"pair_id": np.array(["a", "b"], dtype=object), "seq_id": np.array(["s", "t"], dtype=object),
         "kind": np.array(["viewpoint"] * 2, dtype=object),
         "hist_n": np.array([";".join(["1"] * 50)] * 2, dtype=object),
         "hist_c": np.array([";".join(["0"] * 50)] * 2, dtype=object), "viol": np.zeros(2)}
    e = dict(d)
    e["pair_id"] = np.array(["a", "c"], dtype=object)
    try:
        v1.compare_to_clean(d, e, B=10)
    except ValueError:
        return
    raise AssertionError("pair_id 不一致未被拒绝")


# --------------------------------------------------------------------------- #
# 退化单应 → 失败
# --------------------------------------------------------------------------- #
def test_degenerate_homography_is_failure_and_label_is_violation():
    from d2r.geometry.homography import homography_corner_error

    Hgt = np.eye(3)
    third_row_bad = np.array([[1.0, 0, 0], [0, 1.0, 0], [1.0, 0, 0]])     # 左上角附近 w=0 → 角点在无穷远
    for name, He in (("全零", np.zeros((3, 3))), ("含NaN", np.full((3, 3), np.nan)), ("角点在无穷远", third_row_bad)):
        e = homography_corner_error(He, Hgt, 100, 200)
        assert e == float("inf"), f"{name}: 应为 inf，得到 {e}"
    for e in (float("inf"), float("nan")):
        assert int(not (e <= 3.0)) == 1, "NaN 与 inf 都应判违约"
    from d2r.eval import runner
    assert "not (error <= tau)" in inspect.getsource(runner), "runner 的 viol 必须写成 not(error <= tau)，NaN 才不会被标成 0"


# --------------------------------------------------------------------------- #
# 端到端
# --------------------------------------------------------------------------- #
def test_end_to_end_synthetic_pipeline():
    here = os.path.dirname(os.path.abspath(__file__))
    zip_path = os.path.join(os.path.dirname(os.path.dirname(here)), "common", "datasets",
                            "hpatches", "hpatches-sequences-release.zip")
    if not os.path.isfile(zip_path):
        print("[SKIP] 无 HPatches zip")
        return
    from d2r.data.split import assign, load_split
    from d2r.eval.runner import evaluate_pairs, save_records
    import json

    idx = os.path.join(os.path.dirname(here), "data", "index")
    ents = [json.loads(x) for x in open(os.path.join(idx, "hpatches.jsonl"), encoding="utf-8") if x.strip()]
    split = load_split(os.path.join(idx, "splits", "hpatches_seed42.json"))
    lab = assign([e["seq_id"] for e in ents], split)
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for side in ("cal", "test"):
            sub = [e for e, l in zip(ents, lab) if l == side and e["kind"] == "viewpoint"]
            recs = []
            for cfg in ("well_spread", "clustered"):
                recs += evaluate_pairs(sub, zip_path, side, synthetic=True, seed=0,
                                       synth_kwargs={"config": cfg}, verbose=False)
            path = os.path.join(td, f"{side}.csv")
            save_records(recs, path)
            out[side] = v2prime.load_pairs_csv(path)
            # 两种合成构型共用同一批 pair_id；真实 csv 里 pair_id 唯一，这里加后缀以通过唯一性守卫
            out[side]["pair_id"] = np.array([f"{p}#{i}" for i, p in enumerate(out[side]["pair_id"])], dtype=object)
        r = v2prime.run_v2prime(out["cal"], out["test"], B=100, seed=0)
        assert np.isfinite(r["auroc"]["C_full"]) and r["n_pos"] > 0
        assert r["auroc"]["C_full"] > r["auroc"]["A_conf_only"], "构型分数应能检出合成的构型效应"
        c = v1.condition_summary(out["test"], B=50)
        assert c["n_matches"] > 0 and np.isfinite(c["ece_w10"])
        print(f"      合成端到端：AUROC A={r['auroc']['A_conf_only']:.3f} C={r['auroc']['C_full']:.3f}（循环论证，不入论文）")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"[OK] {f.__name__}")
    print(f"\n全部通过（{len(fns)} 项）")
