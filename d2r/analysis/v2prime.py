"""V2'：构型信息在置信度之外有没有独立的风险排序能力（07 手册 T-08，规约 §9）。

判据口径于 2026-11-19 按 T3 复审澄清并写入 03 §12 / 06 §5，**早于任何测试集运行**。

## 比较的分数（越大越危险；标签 = viol，只在**测试集**上评估，拟合只用**校准集**）

    A       `1 − conf_mean`（runner 的基线 risk_score，无拟合）          仅作描述
    A_fit   logistic(置信度组)                                           "仅置信度"，主判据的对照
    D       logistic(置信度组 + 构型组)                                  "置信度 + 构型"，主判据的被测项
    B       logistic(置信度组 + 控制组[log_n, inlier_ratio])             受控判据的对照
    C       logistic(置信度组 + 控制组 + 构型组)                         受控判据的被测项
    EQ-conf / EQ-full  固定等权综合分数（规约 §6.4：分位数归一化后等权，不拟合权重）

A_fit 与 D 用同一种模型、同一份校准数据拟合，差别只有构型 4 列，所以 ΔAUROC(D − A_fit)
就是"构型相对仅置信度"的增量。C − B 在两边都加上点数与内点率，检验该增量能否被它们解释。

## 判据（experiment record §5）

    主判据     ΔAUROC(D − A_fit) 的 cluster-bootstrap 95% CI 下界 > 0 且点估计 ≥ 0.02
    受控判据   ΔAUROC(C − B) 同上。主判据过而受控判据不过：只能写"构型信息可被点数/内点率解释"
    强通过     主判据与受控判据都过
    辅判据     ΔAURC_viol(EQ-full − EQ-conf) 的 95% CI 上界 ≤ AURC_MARGIN（非劣效，viol 版 AURC）
    口径       默认只用 viewpoint 序列；n 分箱内（stratified）的 ΔAUROC 作稳健性对照
    G1 聚合    ≥2 个匹配器通过（`aggregate_g1`）

本模块**只给数，不下结论**：`passes_*` 字段是机械判据，G1 的取舍由 R3 做。
"""
from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from d2r.features.config import CONF_COLS, CONFIG_COLS, CONTROL_COLS, RISK_SIGN
from d2r.metrics.auroc import _average_ranks, auroc, delta_auroc
from d2r.metrics.bootstrap import cluster_bootstrap_diff
from d2r.metrics.risk_coverage import ERR_CAP_PX, aurc, cap_error

MIN_DELTA = 0.02    # experiment record §5：幅度门槛
MIN_POS_WARN = 50   # 07 手册：E=1 的对数 <50 时须加退化强度档
AURC_MARGIN = 0.01  # 辅判据非劣效边际：viol 版 AURC 的绝对差（AURC 取值在 [0,1]）
CLIP_Q = (0.01, 0.99)   # 特征按校准集 1%/99% 分位数截尾，防止越界输入被线性模型无界外推
CONST_SD = 1e-6         # 校准集里标准差低于它的列视为常数，剔除并记录

_REQUIRED = ("pair_id", "seq_id", "kind", "split", "viol", "error_px")


# --------------------------------------------------------------------------- #
# 读 pairs.csv
# --------------------------------------------------------------------------- #
def load_pairs_csv(path: str) -> Dict[str, np.ndarray]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} 为空")
    out: Dict[str, np.ndarray] = {}
    for k in rows[0].keys():
        col = [r[k] for r in rows]
        if k.startswith("f_") or k in ("error_px", "error_px_orig", "viol", "mean_conf", "mma", "inlier_ratio"):
            out[k] = np.array([float(x) for x in col], dtype=np.float64)  # 'inf' 可解析
        else:
            out[k] = np.array(col, dtype=object)
    return out


def load_run(pairs_csv: str) -> Tuple[Dict[str, np.ndarray], dict]:
    """读 `results/raw/<run_id>/pairs.csv` 及同 run 的 `results/tables/<run_id>.json`（元信息）。"""
    d = load_pairs_csv(pairs_csv)
    run_dir = os.path.dirname(os.path.abspath(pairs_csv))
    run_id = os.path.basename(run_dir)
    meta_path = os.path.join(os.path.dirname(os.path.dirname(run_dir)), "tables", run_id + ".json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}
    return d, meta


def _feat(d: Dict[str, np.ndarray], cols: Sequence[str]) -> np.ndarray:
    return np.column_stack([d["f_" + c] for c in cols])


def subset(d: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[mask] for k, v in d.items()}


# --------------------------------------------------------------------------- #
# 输入守卫（T3-I1：测试集只准看一次，这里挡住"角色互换/混入/重复"）
# --------------------------------------------------------------------------- #
def check_inputs(cal, test, cal_meta: Optional[dict] = None, test_meta: Optional[dict] = None) -> None:
    for name, d in (("cal", cal), ("test", test)):
        miss = [k for k in _REQUIRED if k not in d]
        if miss:
            raise ValueError(f"{name} 缺少列 {miss}")
    if not set(cal["split"]) == {"cal"}:
        raise ValueError(f"校准集的 split 列应全是 'cal'，实际 {sorted(set(cal['split']))}（角色互换或混入？）")
    if not set(test["split"]) == {"test"}:
        raise ValueError(f"测试集的 split 列应全是 'test'，实际 {sorted(set(test['split']))}（角色互换或混入？）")
    for name, d in (("cal", cal), ("test", test)):
        if len(set(d["pair_id"])) != len(d["pair_id"]):
            raise ValueError(f"{name} 里有重复的 pair_id（多个条件拼在一起？）")
    if not set(cal["seq_id"]).isdisjoint(set(test["seq_id"])):
        raise ValueError("校准集与测试集的序列有交集 —— 划分被破坏，拒绝评估")
    if "condition" in cal and "condition" in test:
        cc, tc = set(cal["condition"]), set(test["condition"])
        if (len(cc) == 1) != (len(tc) == 1) or (len(cc) == 1 and cc != tc):
            raise ValueError(f"校准集与测试集的条件不一致：cal={sorted(cc)[:3]} test={sorted(tc)[:3]}")
    if cal_meta and test_meta:
        for k in ("matcher", "git_commit", "index_sha256", "split_file_sha256"):
            if k in cal_meta and k in test_meta and cal_meta[k] != test_meta[k]:
                raise ValueError(f"校准集与测试集的 {k} 不一致：{cal_meta[k]} vs {test_meta[k]}")


def _labels(d: Dict[str, np.ndarray], tau: Optional[float]) -> np.ndarray:
    """viol 标签。tau=None 用 csv 里的 viol（τ=3）；给定 tau 则由 error_px 重算（NaN/inf 记为违约）。"""
    if tau is None:
        return d["viol"].astype(int)
    return (~(d["error_px"] <= tau)).astype(int)


# --------------------------------------------------------------------------- #
# 分数模型
# --------------------------------------------------------------------------- #
class LogisticScore:
    """截尾 + 标准化 + 逻辑回归，固定超参（C=1），只在校准集上拟合；NaN 用校准集中位数补。

    近常数列（如 tiny-RoMa 的 log_n 恒为 log1p(5000)）会被剔除并记入 `dropped_`，
    不再用 `sd + 1e-12` 硬除（那会让测试集里任何一个偏离的值爆炸成 1e12 倍）。
    """

    def __init__(self, cols: Sequence[str]):
        self.cols = tuple(cols)

    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isnan(X), self.med_, X)
        return np.clip(X, self.lo_, self.hi_)

    def fit(self, cal: Dict[str, np.ndarray], tau: Optional[float] = None) -> "LogisticScore":
        from sklearn.linear_model import LogisticRegression

        X = _feat(cal, self.cols)
        self.med_ = np.nanmedian(X, axis=0)
        Xf = np.where(np.isnan(X), self.med_, X)
        self.lo_, self.hi_ = np.quantile(Xf, CLIP_Q[0], axis=0), np.quantile(Xf, CLIP_Q[1], axis=0)
        X = np.clip(Xf, self.lo_, self.hi_)
        self.mu_, sd = X.mean(0), X.std(0)
        self.keep_ = sd > CONST_SD
        self.dropped_ = [c for c, k in zip(self.cols, self.keep_) if not k]
        if not self.keep_.any():
            raise ValueError("校准集里所有特征列都是常数，无法拟合")
        self.sd_ = np.where(self.keep_, sd, 1.0)
        y = _labels(cal, tau)
        if y.min() == y.max():
            raise ValueError("校准集 viol 只有一类，无法拟合")
        Z = ((X - self.mu_) / self.sd_)[:, self.keep_]
        self.clf_ = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y)
        return self

    def score(self, d: Dict[str, np.ndarray]) -> np.ndarray:
        X = self._prep(_feat(d, self.cols))
        return self.clf_.decision_function(((X - self.mu_) / self.sd_)[:, self.keep_])

    def coef(self) -> Dict[str, float]:
        kept = [c for c, k in zip(self.cols, self.keep_) if k]
        return dict(zip(kept, map(float, self.clf_.coef_[0])))


def equal_weight_score(
    d: Dict[str, np.ndarray], cols: Sequence[str], cal: Dict[str, np.ndarray]
) -> np.ndarray:
    """分位数归一化（以校准集经验分布为参照）后固定等权。方向由 RISK_SIGN 先验给定。"""
    parts = []
    for c in cols:
        ref = np.sort(cal["f_" + c][np.isfinite(cal["f_" + c])])
        x = d["f_" + c]
        u = np.searchsorted(ref, np.where(np.isfinite(x), x, np.nanmedian(ref)), side="right") / max(len(ref), 1)
        parts.append(u if RISK_SIGN[c] > 0 else 1.0 - u)
    return np.mean(parts, axis=0)


# --------------------------------------------------------------------------- #
# 分层 AUROC（按匹配数分箱，07 手册"控制"）
# --------------------------------------------------------------------------- #
def stratified_auroc(score: np.ndarray, label: np.ndarray, bins: np.ndarray) -> float:
    """箱内 Mann–Whitney U 求和 / 箱内正负对总数。某箱缺一类则该箱不贡献。"""
    num = den = 0.0
    label = np.asarray(label).astype(bool)
    for b in np.unique(bins):
        m = bins == b
        npos, nneg = int(label[m].sum()), int((~label[m]).sum())
        if npos == 0 or nneg == 0:
            continue
        r = _average_ranks(np.asarray(score)[m])
        num += float(r[label[m]].sum()) - npos * (npos + 1) / 2.0
        den += npos * nneg
    return num / den if den > 0 else float("nan")


def _n_bins(cal: Dict[str, np.ndarray], d: Dict[str, np.ndarray], k: int = 4) -> np.ndarray:
    edges = np.quantile(cal["f_log_n"], np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, d["f_log_n"], side="right")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _ci_dict(a: np.ndarray, b: np.ndarray, label, clusters, B, seed) -> dict:
    r = delta_auroc(a, b, label, clusters, B=B, seed=seed)
    r["passes"] = bool(r["v2_prime_positive"] and r["delta"] >= MIN_DELTA)
    return r


def _aurc_diff(a: np.ndarray, b: np.ndarray, err: np.ndarray, clusters, B, seed) -> dict:
    """AURC(a) − AURC(b)：配对 cluster bootstrap。越小越好，负值表示 a 更好。"""
    _, lo, hi, nok = cluster_bootstrap_diff(
        clusters, lambda idx: aurc(a[idx], err[idx]), lambda idx: aurc(b[idx], err[idx]), B=B, seed=seed
    )
    return {"delta": aurc(a, err) - aurc(b, err), "ci_lower": lo, "ci_upper": hi, "n_valid_replicates": nok}


def _cal_univariate(cal: Dict[str, np.ndarray], tau: Optional[float]) -> Dict[str, float]:
    """校准集上每个特征按先验方向定向后的单变量 AUROC（<0.5 表示数据方向与先验相反）。

    只用校准集，不碰测试集；仅作透明度报告，**不用来改 RISK_SIGN**（先验是预注册的）。
    """
    y = _labels(cal, tau)
    out = {}
    for c in CONF_COLS + CONTROL_COLS + CONFIG_COLS:
        x = cal["f_" + c]
        ok = np.isfinite(x)
        if ok.sum() < 10 or y[ok].min() == y[ok].max():
            out[c] = float("nan")
            continue
        out[c] = float(auroc(RISK_SIGN[c] * x[ok], y[ok]))
    return out


def run_v2prime(
    cal: Dict[str, np.ndarray],
    test: Dict[str, np.ndarray],
    B: int = 1000,
    seed: int = 0,
    kind: Optional[str] = "viewpoint",
    tau: Optional[float] = None,
    cal_meta: Optional[dict] = None,
    test_meta: Optional[dict] = None,
) -> dict:
    """`cal`、`test` 来自 `load_pairs_csv`（分别是校准/测试 split 的 pairs.csv）。

    `tau`：违约阈值（像素）。None 用 csv 里的 viol（τ=3）；07 T-08 要求另做 τ∈{5,10} 敏感性。
    """
    check_inputs(cal, test, cal_meta, test_meta)
    if kind:
        cal = subset(cal, cal["kind"] == kind)
        test = subset(test, test["kind"] == kind)
        if len(cal["viol"]) == 0 or len(test["viol"]) == 0:
            raise ValueError(f"kind={kind!r} 过滤后校准集或测试集为空")

    label = _labels(test, tau)
    clusters = test["seq_id"]
    n_pos, n_neg = int(label.sum()), int((1 - label).sum())

    conf_ctrl = CONF_COLS + CONTROL_COLS
    full = conf_ctrl + CONFIG_COLS
    m_afit = LogisticScore(CONF_COLS).fit(cal, tau)
    m_d = LogisticScore(CONF_COLS + CONFIG_COLS).fit(cal, tau)
    m_b = LogisticScore(conf_ctrl).fit(cal, tau)
    m_c = LogisticScore(full).fit(cal, tau)

    sA = 1.0 - test["f_conf_mean"]
    sAfit, sD, sB, sC = m_afit.score(test), m_d.score(test), m_b.score(test), m_c.score(test)
    eq_conf = equal_weight_score(test, CONF_COLS, cal)
    eq_full = equal_weight_score(test, CONF_COLS + CONFIG_COLS, cal)

    out = {
        "kind": kind,
        "tau": tau if tau is not None else 3.0,
        "n_cal": int(len(cal["viol"])),
        "n_test": int(len(label)),
        "n_scenes_test": int(len(set(clusters))),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "warn_few_positives": bool(n_pos < MIN_POS_WARN),
        "auroc": {n: auroc(s, label) for n, s in
                  (("A_conf_only", sA), ("A_fit_conf", sAfit), ("D_conf_config", sD),
                   ("B_controls", sB), ("C_full", sC), ("EQ_conf", eq_conf), ("EQ_full", eq_full))},
        "D_vs_Afit": _ci_dict(sD, sAfit, label, clusters, B, seed),        # 主判据
        "C_vs_B": _ci_dict(sC, sB, label, clusters, B, seed),               # 受控判据
        "C_vs_A_descriptive": _ci_dict(sC, sA, label, clusters, B, seed),   # 仅描述：含点数/内点率的增益
        "dropped_cols": {"A_fit": m_afit.dropped_, "D": m_d.dropped_, "B": m_b.dropped_, "C": m_c.dropped_},
        "cal_univariate_auroc": _cal_univariate(cal, tau),
    }

    bins = _n_bins(cal, test)
    out["n_bins_effective"] = int(len(np.unique(bins)))
    _, lo, hi, nok = cluster_bootstrap_diff(
        clusters,
        lambda idx: stratified_auroc(sC[idx], label[idx], bins[idx]),
        lambda idx: stratified_auroc(sB[idx], label[idx], bins[idx]),
        B=B, seed=seed,
    )
    out["C_vs_B_within_n_bins"] = {
        "delta": stratified_auroc(sC, label, bins) - stratified_auroc(sB, label, bins),
        "ci_lower": lo, "ci_upper": hi, "n_valid_replicates": nok,
    }

    # AURC：主口径用 viol（0/1，有界，不被少数灾难性误差主导）；误差版（封顶 ERR_CAP_PX）仅描述
    viol_f = label.astype(np.float64)
    aux = _aurc_diff(eq_full, eq_conf, viol_f, clusters, B, seed)
    aux["margin"] = AURC_MARGIN
    aux["passes"] = bool(aux["ci_upper"] <= AURC_MARGIN)
    out["AURC_viol_eqfull_minus_eqconf"] = aux
    out["AURC_viol_eqfull_minus_A"] = _aurc_diff(eq_full, sA, viol_f, clusters, B, seed)  # 描述
    err = cap_error(test["error_px"])
    out["AURC_err_cap_eqfull_minus_eqconf"] = {**_aurc_diff(eq_full, eq_conf, err, clusters, B, seed),
                                                "cap_px": ERR_CAP_PX}                        # 描述

    out["passes_primary"] = out["D_vs_Afit"]["passes"]
    out["passes_controlled"] = out["C_vs_B"]["passes"]
    out["passes_strong"] = bool(out["passes_primary"] and out["passes_controlled"])
    out["passes_aux"] = aux["passes"]
    out["coef_D"] = m_d.coef()
    out["coef_C"] = m_c.coef()
    return out


def aggregate_g1(results: Dict[str, dict], min_matchers: int = 2) -> dict:
    """把各匹配器的 `run_v2prime` 结果汇成 G1 的 A 分支机械结果（06 §5：≥2 个匹配器）。"""
    def names(key: str) -> List[str]:
        return sorted(m for m, r in results.items() if r.get(key))

    prim, ctrl, strong, aux = names("passes_primary"), names("passes_controlled"), names("passes_strong"), names("passes_aux")
    return {
        "n_matchers": len(results),
        "primary_pass": prim, "controlled_pass": ctrl, "strong_pass": strong, "aux_pass": aux,
        "g1_a_primary": len(prim) >= min_matchers,
        "g1_a_strong": len(strong) >= min_matchers,
        "min_matchers": min_matchers,
    }
