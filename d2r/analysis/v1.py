"""V1：置信度校准在退化下是否劣化（07 手册 T-07，规约 §9 / §6.2）。

输入是 `scripts/run_eval.py` 对**同一 split**、不同条件各跑一次得到的 `pairs.csv`。
逐匹配的置信度 / 是否正确（重投影 ≤3px）以 50 个等宽箱的直方图落在每一对里
（`hist_n` / `hist_c`），这里合并后再并成**等频箱**（规约要求 10/15/20，近似：
等宽细箱按累计匹配数切分，箱内置信度取细箱中心的计数加权平均，误差 ≲ 0.01）。

## 口径（2026-11-19 按 T3 复审澄清，写入 03 §12 / 06 §5，早于任何测试集运行）

置信度在 ≥0.98 处大量堆积（tiny-RoMa 干净条件下一个细箱占 96.5% 的匹配），"10/15/20 个等频箱"
在这里不成立（只剩 1～10 个有效箱）。所以：

- **主指标**：等宽 10 箱 ECE（`ece_w10`），箱数固定、不依赖分布形状；
- **敏感性**：等频 10/15/20 箱 ECE，**每次都附有效箱数**，有效箱数 < k/2 即标 `warn_bins`；
- **劣化判据**：ΔECE_w10（退化 − 干净）的配对场景 bootstrap 95% CI 下界 > 0 且点估计 ≥ `MIN_DELTA_ECE`；
- 箱内置信度取细箱中心（误差 ≤ 0.01），对"越饱和越被低估"的偏差是已知局限，见 T3-B1。

纪律：每个条件都附 n；ECE 的 CI 按**场景**重采样；干净 vs 退化的 ΔECE 是配对差
（同一批场景、同一批重采样），不是两个独立 CI 的目测对比。默认只用 viewpoint 序列，
光照序列须单独调用（`kind=`），不与视角序列混算。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from d2r.metrics.auroc import auroc
from d2r.metrics.bootstrap import cluster_bootstrap, cluster_bootstrap_diff
from d2r.metrics.risk_coverage import aurc, cap_error

HIST_BINS = 50
MIN_DELTA_ECE = 0.02   # 劣化幅度门槛，与 V2' 的 MIN_DELTA 同量级（规约 §9 写的是"明显劣化"）
_CENTERS = (np.arange(HIST_BINS) + 0.5) / HIST_BINS


def _parse(col: np.ndarray) -> np.ndarray:
    return np.array([[int(x) for x in s.split(";")] for s in col], dtype=np.float64)


def equal_mass_bins(n_b: np.ndarray, c_b: np.ndarray, k: int) -> List[tuple]:
    """把 50 个等宽箱合并成 k 个近似等频箱。返回 [(平均置信度, 准确率, 匹配数), ...]。"""
    total = n_b.sum()
    if total <= 0:
        return []
    cum = np.cumsum(n_b)
    cut = np.minimum((np.searchsorted(cum, total * np.arange(1, k) / k, side="left") + 1), HIST_BINS)
    edges = np.unique(np.concatenate([[0], cut, [HIST_BINS]]))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        n = n_b[lo:hi].sum()
        if n > 0:
            out.append((float((_CENTERS[lo:hi] * n_b[lo:hi]).sum() / n), float(c_b[lo:hi].sum() / n), float(n)))
    return out


def ece_from_hist(n_b: np.ndarray, c_b: np.ndarray, k: int = 10) -> float:
    bins = equal_mass_bins(n_b, c_b, k)
    if not bins:
        return float("nan")
    tot = sum(b[2] for b in bins)
    return float(sum(b[2] * abs(b[0] - b[1]) for b in bins) / tot)


def ece_equal_width(n_b: np.ndarray, c_b: np.ndarray, k: int = 10) -> float:
    """等宽 k 箱 ECE（k 须整除 50）。由 50 个细箱合并，箱内置信度取细箱中心的计数加权平均。"""
    if HIST_BINS % k:
        raise ValueError(f"等宽箱数 {k} 必须整除 {HIST_BINS}")
    total = n_b.sum()
    if total <= 0:
        return float("nan")
    g = HIST_BINS // k
    n_k = n_b.reshape(k, g).sum(1)
    c_k = c_b.reshape(k, g).sum(1)
    conf_sum_k = (_CENTERS * n_b).reshape(k, g).sum(1)  # 箱内置信度之和（细箱中心近似）
    ok = n_k > 0
    # ECE = Σ_k n_k/N · |conf̄_k − acc_k| = Σ_k |conf_sum_k − c_k| / N
    return float(np.abs(conf_sum_k[ok] - c_k[ok]).sum() / total)


def effective_bins(n_b: np.ndarray, ks: Sequence[int] = (10, 15, 20)) -> dict:
    """等频合并后实际有几个非空箱。有效箱数 < k/2 时调用方应警告（T3-B1）。"""
    eff = {int(k): len(equal_mass_bins(n_b, np.zeros_like(n_b), k)) for k in ks}
    return {"effective": eff, "warn_bins": bool(any(e < k / 2 for k, e in eff.items()))}


def condition_summary(d: Dict[str, np.ndarray], B: int = 1000, seed: int = 0,
                      kind: Optional[str] = "viewpoint") -> dict:
    """一个条件的汇总：n、违约率、等宽 10 箱 ECE（主）、等频 10/15/20 ECE 与有效箱数、场景级 CI、AURC、AUROC。

    `kind` 默认只取视角序列（光照序列须另调用，不与视角混算）；传 None 则不过滤。
    """
    if kind:
        m = d["kind"] == kind
        if not m.any():
            raise ValueError(f"kind={kind!r} 过滤后为空")
        d = {k: v[m] for k, v in d.items()}
    hn, hc = _parse(d["hist_n"]), _parse(d["hist_c"])
    clusters = d["seq_id"]
    viol = d["viol"].astype(int)
    err = cap_error(d["error_px"])
    score = 1.0 - d["mean_conf"]

    def ecew(idx):
        return ece_equal_width(hn[idx].sum(0), hc[idx].sum(0), 10)

    mean, lo, hi, nok = cluster_bootstrap(clusters, ecew, B=B, seed=seed)
    allidx = np.arange(len(viol))
    nb, cb = hn.sum(0), hc.sum(0)
    eb = effective_bins(nb)
    return {
        "kind": kind,
        "n_pairs": int(len(viol)),
        "n_scenes": int(len(set(clusters))),
        "n_matches": int(hn.sum()),
        "viol_rate": float(viol.mean()),
        "fail_rate": float(1.0 - np.isfinite(d["error_px"]).mean()),
        "ece_w10": ecew(allidx),
        "ece_w10_ci": [lo, hi],
        "ece10": ece_from_hist(nb, cb, 10),
        "ece15": ece_from_hist(nb, cb, 15),
        "ece20": ece_from_hist(nb, cb, 20),
        "effective_bins": eb["effective"],
        "warn_bins": eb["warn_bins"],
        "aurc": aurc(score, err),                              # 误差封顶 ERR_CAP_PX，条件间可比
        "aurc_viol": aurc(score, viol.astype(np.float64)),
        "auroc_conf_vs_viol": auroc(score, viol) if 0 < viol.sum() < len(viol) else float("nan"),
    }


def calibration_curve(d: Dict[str, np.ndarray], k: int = 10) -> List[tuple]:
    hn, hc = _parse(d["hist_n"]), _parse(d["hist_c"])
    return equal_mass_bins(hn.sum(0), hc.sum(0), k)


def compare_to_clean(clean: Dict[str, np.ndarray], cond: Dict[str, np.ndarray],
                     B: int = 1000, seed: int = 0, kind: Optional[str] = "viewpoint") -> dict:
    """ΔECE_w10 = ECE(cond) − ECE(clean)，配对场景 bootstrap。两侧须是同一批对、同一顺序。

    `degrades` = CI 下界 > 0 且点估计 ≥ MIN_DELTA_ECE。等频 ECE@10 的差只作敏感性（`delta_ece_mass10`）。
    """
    if not np.array_equal(clean["pair_id"], cond["pair_id"]):
        raise ValueError("clean 与 cond 的 pair_id 不一致，无法配对比较")
    if kind:
        m = clean["kind"] == kind
        if not m.any():
            raise ValueError(f"kind={kind!r} 过滤后为空")
        clean = {k: v[m] for k, v in clean.items()}
        cond = {k: v[m] for k, v in cond.items()}
    hn_a, hc_a = _parse(cond["hist_n"]), _parse(cond["hist_c"])
    hn_b, hc_b = _parse(clean["hist_n"]), _parse(clean["hist_c"])
    stat_a = lambda idx: ece_equal_width(hn_a[idx].sum(0), hc_a[idx].sum(0), 10)  # noqa: E731
    stat_b = lambda idx: ece_equal_width(hn_b[idx].sum(0), hc_b[idx].sum(0), 10)  # noqa: E731
    mean, lo, hi, nok = cluster_bootstrap_diff(cond["seq_id"], stat_a, stat_b, B=B, seed=seed)
    ix = np.arange(len(cond["viol"]))
    delta = stat_a(ix) - stat_b(ix)
    mass = ece_from_hist(hn_a.sum(0), hc_a.sum(0), 10) - ece_from_hist(hn_b.sum(0), hc_b.sum(0), 10)
    return {"delta_ece_w10": delta, "ci_lower": lo, "ci_upper": hi, "n_valid_replicates": nok,
            "delta_ece_mass10": mass,
            "effective_bins_cond": effective_bins(hn_a.sum(0))["effective"],
            "effective_bins_clean": effective_bins(hn_b.sum(0))["effective"],
            "degrades": bool(lo > 0 and delta >= MIN_DELTA_ECE)}
