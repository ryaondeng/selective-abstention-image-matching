"""Pair-level selective risk control (protocol 6.2 / §6.4 / appendix B.5).

本模块有两个选择器：

* ``select_threshold_ltt`` —— **主方法**。Learn-then-Test 固定序列检验 +
  Clopper–Pearson 条件上界，提供保证：

      以 >= 1 - delta 的概率，R(q) <= alpha

  其中 ``R(q) = P(err > tau | score <= q)`` 是**接受集的违约比例**。
  依据 Angelopoulos et al., *Learn then Test* (2022) 与 Clopper–Pearson 二项上界。

* ``select_threshold`` —— **旧的经验选择器（基线，不提供任何保证）**。
  取满足 ``(viol+1)/(kept+1) <= alpha`` 的最宽前缀。保留仅为对照，原因：
  ① ``(v+1)/(k+1)`` 是 Conformal Risk Control 对**损失期望**的有限样本修正，
     而选择性风险是**随机分母的比值**，该修正不成立；
  ② 在所有候选前缀上取最大值 = 数据窥探（多重比较未付代价）。
  **用它的数字不得表述为"带保证"。**

为什么不用"边际损失 + Hoeffding"（2026-11-18 验证后放弃）：
    若定义逐样本损失 L_i(q) = 1{keep}·(1{err>tau} - alpha) 并用 Hoeffding 界，
    则即使**零违约**也需 k >= t·n/alpha 才能让上界落到 0 以下
    （n=2000, alpha=delta=0.1 时 k >= 480，即必须接受 24% 的样本）。
    而固定序列检验必须从最严格候选（k 很小）开始，那里必然失败，
    于是算法**恒返回全拒答**——没有检验功效。CP 条件界以 k 为有效样本量，
    在小 k、零违约时上界仍可 < alpha，因此可用。

设计规则（非协商，见规约附录 B.5）：
1. 校准单位是**一个图像对**，绝不是单条匹配点——对内的点强相关，
   按点做覆盖率陈述在统计上无效。
2. 边际保证只在交换性下成立。退化 / 跨模态漂移下必须**按条件分组**校准
   并分组报告（用 ``groups`` 参数）。
3. 若最严格的候选都不达标，返回 ``None`` —— 全拒答是可靠性层的合法输出。
4. 候选阈值的有效样本量 k 小于 ``min_kept`` 时没有统计意义，直接排除出候选集。
   该下界必须**预先固定**（只依赖 alpha、delta，不看数据）。默认值见
   :func:`default_min_kept`：零违约时 CP 上界 1-delta^(1/k) 也要 k 足够大才
   <= alpha，否则最严格候选必然失败、算法恒全拒答（R1 审核实测：
   alpha=0.05、min_kept=30 时 100% 全拒答）。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import beta


# --------------------------------------------------------------------------
# 主方法：Learn-then-Test 固定序列检验 + Clopper-Pearson 条件上界
# --------------------------------------------------------------------------
def _cp_upper(viol: np.ndarray, kept: np.ndarray, delta: float) -> np.ndarray:
    """Clopper–Pearson 单侧上置信界。

    返回满足 ``P(Bin(k, p) <= v) = delta`` 的最大 p，即真实违约比例 p 的
    ``1 - delta`` 上界。``v >= k`` 时无信息，返回 1。
    """
    viol = np.asarray(viol, dtype=np.float64)
    kept = np.asarray(kept, dtype=np.float64)
    out = np.ones_like(kept)
    mask = (kept > 0) & (viol < kept)
    if np.any(mask):
        out[mask] = beta.ppf(1.0 - delta, viol[mask] + 1.0, kept[mask] - viol[mask])
    return out


def default_min_kept(alpha: float, delta: float) -> int:
    """与数据无关的最小接受数：``max(30, 2 * k0)``。

    ``k0 = ceil(ln(delta) / ln(1 - alpha))`` 是零违约时 CP 上界刚好 <= alpha
    所需的最小 k；取 2 倍留出容纳少量违约的余量。只依赖 (alpha, delta)。
    """
    k0 = int(np.ceil(np.log(delta) / np.log(1.0 - alpha)))
    return max(30, 2 * k0)


def _ltt_single(
    risk_score: np.ndarray,
    error: np.ndarray,
    tau: float,
    alpha: float,
    delta: float,
    min_kept: int,
) -> Optional[float]:
    """单个分组上的 LTT 选择。

    候选阈值取校准分数的**唯一值**，保证「校准时的接受数」与运行时
    ``risk_score <= q`` 的实际接受数严格一致（否则阈值落在重复分数中间会
    导致实际多接受）。

    对每个候选 q：令 k = 接受数、v = 其中违约数，用 CP 上界判断
    ``R(q) <= alpha`` 是否成立。候选按阈值从严格到宽松（k 从少到多）依次
    检验，第一次上界 > alpha 即停并返回前一个候选。固定序列检验无需多重
    比较校正，族错误率自动 <= delta。
    """
    n = risk_score.size
    order = np.argsort(risk_score, kind="stable")
    r_sorted = risk_score[order]
    cum_viol = np.cumsum((error[order] > tau).astype(np.float64))

    uniq = np.unique(r_sorted)
    kept = np.searchsorted(r_sorted, uniq, side="right").astype(np.int64)
    viol = cum_viol[kept - 1]
    upper = _cp_upper(viol, kept, delta)

    # 有效样本量太小的候选没有统计意义，预先排除（下界必须与数据无关）
    cand = np.nonzero(kept >= min_kept)[0]
    if cand.size == 0:
        return None  # 连最少接受数的候选都不够，无从判断 -> 全拒答

    bad = cand[upper[cand] > alpha]
    if bad.size == 0:
        return float(uniq[cand[-1]])  # 最宽的候选仍达标：可以全接受

    pos = int(np.searchsorted(cand, bad[0])) - 1
    if pos < 0:
        return None  # 最严格的候选已超标 -> 全拒答
    return float(uniq[cand[pos]])


def select_threshold_ltt(
    risk_score: np.ndarray,
    error: np.ndarray,
    tau: float,
    alpha: float = 0.05,
    delta: float = 0.1,
    groups: Optional[np.ndarray] = None,
    min_kept: Optional[int] = None,
) -> object:
    """用 Learn-then-Test 选阈值，使接受集违约比例以 1-delta 概率 <= alpha。

    Parameters
    ----------
    risk_score : 1-D array
        成对级风险分数（越小越可信）。测试时可计算，不得依赖 GT。
    error : 1-D array
        成对级几何误差（角点误差或重投影误差，单位像素）。
    tau : float
        违约阈值（像素）。主结果 3 px，另报 5 / 10 px。
    alpha : float
        允许的违约比例上界，默认 0.05。
    delta : float
        置信水平参数，默认 0.1。保证以 >= 1-delta 的概率成立。
    groups : 1-D array, optional
        条件分组标签（如 "clean" / "blur" / "night"）。给了就按组独立校准，
        返回 ``{group: threshold}`` —— 交换性在同组内才勉强成立，
        跨退化条件必须分组。
    min_kept : int, optional
        候选阈值的最小接受数。低于此值的候选被排除出检验序列（样本太少，
        CP 上界无法 <= alpha）。默认 ``None`` = :func:`default_min_kept`
        （只依赖 alpha、delta）。手动指定时必须在看数据前定好。

    Returns
    -------
    float | None | dict
        单组时：阈值；``None`` 表示全拒答。
        给了 ``groups`` 时：``{label: float|None}``。

    Notes
    -----
    交换性假设与场景相关性：同一场景内的图像对互相相关，严格意义上的
    交换性不成立。论文中的措辞应为"在场景级交换性假设下"，并按条件分组
    报告，不得外推为条件覆盖保证。

    R1 审核（2026-11-18）确认的措辞边界：
    * 保证是对**校准集**取的 PAC 型保证：以 >= 1-delta 的概率，总体条件
      比例 R(q̂) <= alpha；不是对某个有限测试集经验违约率的保证。
    * 候选网格取校准分数唯一值是数据依赖的，严格有效性未证明（单调风险下
      方向上偏保守）；严格版本应使用预先固定的网格。
    * 给了 ``groups`` 时每组各自 1-delta；G 组同时成立只有 1-G*delta。
    * CP 需要图像对独立；同场景的对相关会使界偏乐观（有效样本量变小）。
    """
    risk_score = np.asarray(risk_score, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    if risk_score.shape != error.shape or risk_score.ndim != 1:
        raise ValueError("risk_score and error must be 1-D arrays of the same length")
    if risk_score.size == 0:
        raise ValueError("empty input")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    if min_kept is None:
        min_kept = default_min_kept(alpha, delta)
    if min_kept < 1:
        raise ValueError("min_kept must be >= 1")

    if groups is None:
        return _ltt_single(risk_score, error, tau, alpha, delta, min_kept)

    groups = np.asarray(groups)
    if groups.shape != risk_score.shape:
        raise ValueError("groups must have the same length as risk_score")
    return {
        g: _ltt_single(
            risk_score[groups == g], error[groups == g], tau, alpha, delta, min_kept
        )
        for g in np.unique(groups)
    }


# --------------------------------------------------------------------------
# 旧实现：仅作经验基线，不提供保证
# --------------------------------------------------------------------------
def select_threshold(
    risk_score: np.ndarray,
    error: np.ndarray,
    tau: float,
    alpha: float = 0.05,
) -> Optional[float]:
    """【基线，不提供保证】取满足 ``(viol+1)/(kept+1) <= alpha`` 的最宽前缀。

    保留它是为了在论文里做"经验分位数选择 vs LTT"的对照。**不要用它产出的
    数字做任何带保证的表述**：

    * ``(violations+1)/(kept+1)`` 是 Conformal Risk Control 对损失**期望**的
      修正项，而这里的量是随机分母的**比值**，公式不适用；
    * 在所有前缀里挑最宽的可行者属于数据窥探，多重比较的代价没有支付。

    新代码请用 :func:`select_threshold_ltt`。
    """
    risk_score = np.asarray(risk_score, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    if risk_score.shape != error.shape or risk_score.ndim != 1:
        raise ValueError("risk_score and error must be 1-D arrays of the same length")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    order = np.argsort(risk_score, kind="stable")
    r_sorted = risk_score[order]
    viol = (error[order] > tau).astype(np.float64)
    cum_viol = np.cumsum(viol)
    kept = np.arange(1, len(r_sorted) + 1)
    corrected_rate = (cum_viol + 1.0) / (kept + 1.0)
    ok = corrected_rate <= alpha
    if not np.any(ok):
        return None
    k_max = int(np.max(np.nonzero(ok)[0])) + 1  # largest prefix length
    return float(r_sorted[k_max - 1])


# --------------------------------------------------------------------------
# 应用与报告
# --------------------------------------------------------------------------
def apply_threshold(risk_score: np.ndarray, q: Optional[float]) -> np.ndarray:
    """Boolean keep-mask。q=None means abstain on everything."""
    risk_score = np.asarray(risk_score, dtype=np.float64)
    if q is None:
        return np.zeros(len(risk_score), dtype=bool)
    return risk_score <= q


def empirical_coverage(
    risk_score: np.ndarray, error: np.ndarray, tau: float, q: Optional[float]
) -> float:
    """Fraction of KEPT pairs with error <= tau. Report per condition group."""
    keep = apply_threshold(risk_score, q)
    if not np.any(keep):
        return float("nan")
    return float((np.asarray(error)[keep] <= tau).mean())
