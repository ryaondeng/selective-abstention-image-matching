# -*- coding: utf-8 -*-
"""T9：基线与拒答曲线（只用 HPatches 校准集，只作描述）。

**定义、指标、写法全部以预注册为准，本脚本只实现，不决定**：
    evaluation protocol

做什么：在 T7 的有限总体与抽样上（`run_t7.py` 的函数原样复用，不改），每一轮同时算
    T7 方法    CP、CP_g、CB、CB_old（q 必须与 T7 结果文件逐轮一致，不一致即停）
    新基线     ALL、FIX@{0.5,0.2,0.1}、VT0、VT1、TOPK@{0.1,0.2,0.3}（定义见 14 §3）
并输出：每种方法的 sat / abst / cov / sat|非弃权 / U / 封顶平均误差；CB 对主基线与 CP、CP_g 的配对差；
S0 的 risk–coverage 与 AURC；S1 对 S0 在留出场景上的 AURC 差；按条件与场景类型的分组风险与 n_eff。

阶段（在  下运行，PYTHONIOENCODING=utf-8）：
    --selftest                       不读真实数据
    --check-only --t7-main A --t7-d B   只做守卫与复现检查（前 20 轮 q 与 T7 一致），不算任何新基线
    --run --t7-main A --t7-d B           正式运行（先守卫、复现检查，再算）；只运行一次
    --synthetic [--R n]              合成总体走通管道（输出带 _SYNTHETIC，不得入论文）
    --figs 某个 t9_*.json             画图（只读 json）
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(ROOT, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import run_t7 as T7  # noqa: E402
from d2r.analysis.v2prime import LogisticScore  # noqa: E402
from d2r.calibration.cluster import estimate_deff  # noqa: E402
from d2r.calibration.split_conformal import default_min_kept  # noqa: E402
from d2r.metrics.auroc import auroc  # noqa: E402
from d2r.metrics.risk_coverage import (  # noqa: E402
    aurc,
    cap_error,
    risk_coverage_curve,
    selective_risk_at_coverage,
)
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

PREREG = "evaluation protocol"
ME = "scripts/run_t9.py"
ME7 = "scripts/run_t7.py"
T7_SCRIPT_SHA = "a5b1c81e83576c2854d498d6b0933df48f080507d7de96f41cafe41e39e9e2c3"
T7_MAIN_SHA = "f926a0c90dec04e9283c87e90e3fbf39de1d110ca16834b7665d319d16c09a29"
T7_D_SHA = "83268fb1d8e62874d6d2fd75240543333eb8cd0c38d086f597aece8627e36eaa"

GRID = T7.GRID
MATCHERS = T7.MATCHERS
ALPHA, DELTA = T7.ALPHA, T7.DELTA
SEED0 = T7.SEED0
N_T, N_F = T7.N_T, T7.N_F
FIX_T = (0.5, 0.2, 0.1)
TOPK_RHO = (0.1, 0.2, 0.3)
T7_METHODS = ("cp", "cpg", "cb", "cbold")
NEW_METHODS = ("all",) + tuple(f"fix{t}" for t in FIX_T) + ("vt0", "vt1") + tuple(f"topk{r}" for r in TOPK_RHO)
ALL_METHODS = T7_METHODS + NEW_METHODS
MAIN_BASELINES = ("fix0.5", "vt0", "topk0.2")
NO_GUARANTEE = ("all",) + tuple(f"fix{t}" for t in FIX_T) + ("vt0", "vt1") + tuple(f"topk{r}" for r in TOPK_RHO)
PAIR_REFS = ("fix0.5", "vt0", "topk0.2", "cp", "cpg")        # 14 §4.1：CB 对这五个各算一次
GROUP_METHODS = ("cp", "cb", "vt0", "topk0.2")                # 14 §4.3
SEL_COVS = (0.1, 0.2, 0.3, 0.5)
CELLS = {"m80": dict(c=16, R=1000), "m5": dict(c=1, R=500)}   # 14 §2
PRECHECK_R = 20


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# 新基线（14 §3）
# --------------------------------------------------------------------------- #
def baseline_q(sT, vT, alpha):
    """阈值集 T 上的新基线。返回 {方法: (q 或 None, 原因)}。ALL、FIX 不看 T。"""
    sT = np.asarray(sT, dtype=np.float64)
    vT = np.asarray(vT, dtype=np.float64)
    order = np.argsort(sT, kind="stable")
    s_sorted = sT[order]
    cv = np.cumsum(vT[order])
    kept = np.searchsorted(s_sorted, GRID, side="right")
    v = np.where(kept > 0, cv[np.maximum(kept - 1, 0)], 0.0)
    out = {"all": (float(GRID[-1]), "ok")}
    for t in FIX_T:
        out[f"fix{t}"] = (float(t), "ok")
    ok0 = (kept >= 1) & (v / np.maximum(kept, 1) <= alpha)
    out["vt0"] = (float(GRID[np.nonzero(ok0)[0].max()]), "ok") if ok0.any() else (None, "no_feasible")
    ok1 = (kept >= 1) & ((v + 1.0) / (kept + 1.0) <= alpha)
    out["vt1"] = (float(GRID[np.nonzero(ok1)[0].max()]), "ok") if ok1.any() else (None, "no_feasible")
    n_T = len(sT)
    for rho in TOPK_RHO:
        need = int(math.ceil(rho * n_T - 1e-9))          # 浮点容差：0.2×145 不应变成 30
        idx = np.nonzero(kept >= need)[0]
        out[f"topk{rho}"] = (float(GRID[idx[0]]), "ok") if idx.size else (None, "no_feasible")
    return out


# --------------------------------------------------------------------------- #
# 记录与汇总
# --------------------------------------------------------------------------- #
class Rec:
    """T7.Acc + 封顶平均误差。"""

    def __init__(self):
        self.acc = T7.Acc()
        self.capm = []

    def add(self, sc, viol, q, why, alpha, cap):
        e = T7.eval_q(sc, viol, q, alpha)
        if q is not None and e["keep"] is None:
            why = "empty_accept"
        self.acc.add(e, alpha, q=q, why=why)
        self.capm.append(float(cap[e["keep"]].mean()) if e["keep"] is not None else np.nan)
        return e

    def add_nan(self):
        self.acc.add_nan()
        self.capm.append(np.nan)


def summ9(rec):
    s = T7.summ(rec.acc)
    ab = np.array(rec.acc.abst, float)
    na = ~np.isnan(ab) & (ab == 0)
    cm = np.array(rec.capm, float)
    s["cap_err_mean"] = float(np.nanmean(cm[na])) if na.any() else np.nan
    return s


def per_rep(rec):
    a = rec.acc
    return dict(q=a.q, why=a.why, sat=a.sat, cov=a.cov, abst=a.abst, R=a.R, cap_err=rec.capm)


def _nan_eq(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


def compare_with_t7(mine, ref_pr, n, where):
    """mine：{S0|S1: {方法: Rec}}；ref_pr：T7 的 per_rep。前 n 轮 q 必须逐项相同。返回不一致数。"""
    bad = []
    for name in ("S0", "S1"):
        for k in T7_METHODS:
            a = mine[name][k].acc.q[:n]
            b = ref_pr[name][k]["q"][:n]
            if not _nan_eq(a, b):
                bad.append((name, k))
    if bad:
        raise SystemExit(f"复现检查失败（{where}）：{bad} 的逐轮 q 与 T7 结果不一致，停下报告，不出结果")
    return 0


# --------------------------------------------------------------------------- #
# 分组（14 §4.3）
# --------------------------------------------------------------------------- #
def make_groups(pop, viol):
    kind_row = pop.kind_of_scene[pop.scene]
    masks, names = [], []
    for j, c in enumerate(T7.CONDS):
        masks.append(pop.cond == j)
        names.append(f"cond:{c}")
    masks.append(kind_row == "illumination"); names.append("kind:illumination")
    masks.append(kind_row == "viewpoint"); names.append("kind:viewpoint")
    masks.append(np.ones(pop.n, bool)); names.append("all")
    rho = []
    for mk in masks:
        if mk.sum() < 2 or len(np.unique(pop.scene[mk])) < 2:
            rho.append(0.0)
        else:
            rho.append(float(estimate_deff(viol[mk], pop.scene[mk])[1]))
    return names, masks, np.array(rho)


def group_stats(keep, pop, viol, masks):
    G = len(masks)
    k, v, s = np.zeros(G), np.zeros(G), np.zeros(G)
    if keep is None:
        return k, v, s
    for gi, mk in enumerate(masks):
        kk = keep & mk
        n = int(kk.sum())
        if n:
            k[gi], v[gi], s[gi] = n, viol[kk].sum(), np.unique(pop.scene[kk]).size
    return k, v, s


def neff(k, s, rho):
    return k / (1.0 + (k / s - 1.0) * rho)


def group_summary(names, rho, store, abst):
    out = {}
    ab = np.array(abst, float)
    na = ~np.isnan(ab) & (ab == 0)
    for meth, (K, V, S) in store.items():
        K, V, S = np.array(K), np.array(V), np.array(S)
        rows = {}
        for g, name in enumerate(names):
            kg = K[na, g]
            pos = kg > 0
            ne = neff(kg[pos], S[na, g][pos], rho[g]) if pos.any() else np.array([])
            rows[name] = dict(
                rho_hat=float(rho[g]), n_nonabst=int(na.sum()), k_mean=float(kg.mean()) if na.any() else np.nan,
                n_reps_k_pos=int(pos.sum()),
                viol_rate_mean=float(np.mean(V[na, g][pos] / kg[pos])) if pos.any() else np.nan,
                n_eff_median=float(np.median(ne)) if ne.size else np.nan,
                few=bool(ne.size == 0 or np.median(ne) < 30))
        out[meth] = rows
    return out


# --------------------------------------------------------------------------- #
# 总体上的拒答曲线（14 §4.2，S0）
# --------------------------------------------------------------------------- #
def pop_curves(pop, viol):
    S0 = 1.0 - pop.conf
    kind_row = pop.kind_of_scene[pop.scene]
    cap = cap_error(pop.error)
    out = {}
    for name, mk in (("all", np.ones(pop.n, bool)), ("illumination", kind_row == "illumination"),
                     ("viewpoint", kind_row == "viewpoint")):
        s, v, c = S0[mk], viol[mk], cap[mk]
        a = aurc(s, v)
        orc = aurc(v, v)
        cov, risk = risk_coverage_curve(s, v, n_points=200)
        out[name] = dict(
            n=int(mk.sum()), viol_rate=float(v.mean()), aurc_viol=a, aurc_viol_oracle=orc, aurc_viol_random=float(v.mean()),
            e_aurc=a - orc, aurc_cap100_descriptive=aurc(s, c),
            auroc=float(auroc(s, v)) if 0 < v.sum() < len(v) else np.nan,
            sel_risk={str(cv): selective_risk_at_coverage(s, v, cv) for cv in SEL_COVS},
            curve=dict(coverage=cov.tolist(), risk=risk.tolist()))
    return out


# --------------------------------------------------------------------------- #
# 核心：一个格子
# --------------------------------------------------------------------------- #
def make_s1(pop_d, F_sc, pop):
    rows_F, _ = T7.gather(pop, F_sc)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        ls = LogisticScore(T7.S1_COLS).fit({k: v[rows_F] for k, v in pop_d.items()}, tau=None)
    cw = any(issubclass(w.category, ConvergenceWarning) for w in wl)
    return ls, cw


def run_cell9(pop, ref_pr, *, alpha=ALPHA, delta=DELTA, R, seed0=SEED0, groups=False, tag=""):
    viol = (~(pop.error <= T7.TAU)).astype(np.float64)
    cap = cap_error(pop.error)
    allowed = np.arange(pop.n_scenes)
    min_kept = default_min_kept(alpha, delta)
    pop_d = dict(pop.feats, viol=viol, error_px=pop.error)
    S0 = 1.0 - pop.conf
    if np.any(np.isnan(S0)) or S0.min() < 0.0 or S0.max() > 1.0:
        raise SystemExit("总体里 S0 含 NaN 或超出 [0,1]：14 §3 的 ALL 定义为 q=1，预注册没有规定其他处理，停下报告")
    rec = {s: {k: Rec() for k in ALL_METHODS} for s in ("S0", "S1")}
    aurc_rows = {"s0": [], "s1": []}
    s1_fail, s1_fail_types = 0, {}
    names = masks = rho = None
    gstore, gabst = {}, []
    if groups:
        names, masks, rho = make_groups(pop, viol)
        gstore = {m: ([], [], []) for m in GROUP_METHODS}
    t0 = time.time()
    for r in range(R):
        ss = np.random.SeedSequence(seed0 + r)
        c_sc, c_b0, c_b1, _c_row = ss.spawn(4)
        rng = np.random.default_rng(c_sc)
        T_sc = allowed[rng.integers(0, len(allowed), N_T)]
        F_sc = allowed[rng.integers(0, len(allowed), N_F)]
        rows_T, cl_T = T7.gather(pop, T_sc)
        scores = {"S0": S0, "S1": None}
        try:
            ls, _cw = make_s1(pop_d, F_sc, pop)
            scores["S1"] = T7.sigmoid(ls.score(pop_d))
        except Exception as e:  # noqa: BLE001  与 run_t7 相同：任何异常都记为失败
            msg = str(e)
            key = ("single_class" if "只有一类" in msg else "all_const" if "都是常数" in msg else type(e).__name__)
            s1_fail_types[key] = s1_fail_types.get(key, 0) + 1
            s1_fail += 1
        # S1 对 S0 的 AURC 差：只在不属于 F_r 的原始场景的行上，两者用同一组行
        if scores["S1"] is not None:
            held = ~np.isin(pop.scene, np.unique(F_sc))
            if held.sum() > 1 and 0 < viol[held].sum() < held.sum():
                aurc_rows["s0"].append(aurc(S0[held], viol[held]))
                aurc_rows["s1"].append(aurc(scores["S1"][held], viol[held]))
            else:
                aurc_rows["s0"].append(np.nan); aurc_rows["s1"].append(np.nan)
        else:
            aurc_rows["s0"].append(np.nan); aurc_rows["s1"].append(np.nan)
        for name, child in (("S0", c_b0), ("S1", c_b1)):
            sc = scores[name]
            if sc is None:
                for k in ALL_METHODS:
                    rec[name][k].add_nan()
                continue
            sT, vT = sc[rows_T], viol[rows_T]
            out, _cmin = T7.select_all(sT, vT, cl_T, alpha, delta, min_kept, T7.B_BOOT, np.random.default_rng(child))
            out.update(baseline_q(sT, vT, alpha))
            for k in ALL_METHODS:
                q, why = out[k]
                e = rec[name][k].add(sc, viol, q, why, alpha, cap)
                if groups and name == "S0" and k in GROUP_METHODS:
                    kk, vv, sss = group_stats(e["keep"], pop, viol, masks)
                    gstore[k][0].append(kk); gstore[k][1].append(vv); gstore[k][2].append(sss)
        if (r + 1) % 100 == 0:
            log(f"  {tag} rep {r + 1}/{R}  {time.time() - t0:.0f}s")
    # 与 T7 逐轮核对（T7 方法的 q 必须相同）
    n_cmp = compare_with_t7(rec, ref_pr, R, f"{tag} 全部 {R} 轮")
    res = dict(params=dict(alpha=alpha, delta=delta, tau=T7.TAU, n_T=N_T, n_F=N_F, R=R, B=T7.B_BOOT, seed0=seed0,
                           min_kept=min_kept, m=pop.m, n_rows=pop.n, pop_viol_rate=float(viol.mean())),
               s1_fail=s1_fail, s1_fail_types=s1_fail_types, t7_compare_reps=R)
    for name in ("S0", "S1"):
        res[name] = {k: summ9(rec[name][k]) for k in ALL_METHODS}
        res[name]["delta_sat_cb_vs"] = {ref: T7.paired(rec[name]["cb"].acc, rec[name][ref].acc) for ref in PAIR_REFS}
    res["strong_baseline_check"] = strong_check(res["S0"])
    res["per_rep"] = {name: {k: per_rep(rec[name][k]) for k in ALL_METHODS} for name in ("S0", "S1")}
    d = np.array(aurc_rows["s1"]) - np.array(aurc_rows["s0"])
    ok = ~np.isnan(d)
    n = int(ok.sum())
    se = float(np.std(d[ok], ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    res["aurc_s1_minus_s0"] = dict(n=n, mean=float(d[ok].mean()) if n else np.nan,
                                   lo=float(d[ok].mean() - 1.96 * se) if n > 1 else np.nan,
                                   hi=float(d[ok].mean() + 1.96 * se) if n > 1 else np.nan,
                                   aurc_s0_mean=float(np.nanmean(aurc_rows["s0"])) if n else np.nan,
                                   aurc_s1_mean=float(np.nanmean(aurc_rows["s1"])) if n else np.nan,
                                   s1_fail=s1_fail, per_rep_s0=aurc_rows["s0"], per_rep_s1=aurc_rows["s1"])
    if groups:
        res["groups"] = {m: group_summary(names, rho, {m: gstore[m]}, rec["S0"][m].acc.abst)[m] for m in GROUP_METHODS}
        res["group_names"] = names
    res["pop_curves_S0"] = pop_curves(pop, viol)
    return res


def strong_check(s0):
    """14 §5 第 3 条：无保证基线在 sat、abst、cov 上同时不劣于 CB（点估计）。"""
    cb = s0["cb"]
    hit = []
    for k in NO_GUARANTEE:
        b = s0[k]
        if b["sat"] >= cb["sat"] and b["abst"] <= cb["abst"] and b["cov"] >= cb["cov"]:
            hit.append(k)
    return dict(not_worse_than_cb=hit, cb=dict(sat=cb["sat"], abst=cb["abst"], cov=cb["cov"]))


# --------------------------------------------------------------------------- #
# 守卫（14 §8）
# --------------------------------------------------------------------------- #
def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def guard9(require_script_committed=True):
    if not _git("log", "-1", "--format=%H", "--", PREREG).stdout.strip():
        raise SystemExit(f"守卫失败：预注册 {PREREG} 尚未提交，拒绝运行")
    if _git("diff", "--quiet", "HEAD", "--", PREREG).returncode != 0:
        raise SystemExit(f"守卫失败：预注册 {PREREG} 相对 HEAD 有改动，拒绝运行")
    for d in T7.LIB_DIRS:
        if _git("diff", "--quiet", "HEAD", "--", d).returncode != 0:
            raise SystemExit(f"守卫失败：{d} 相对 HEAD 有未提交的改动")
    if T7.sha256_file(os.path.join(REPO, ME7)) != T7_SCRIPT_SHA or _git("diff", "--quiet", "HEAD", "--", ME7).returncode != 0:
        raise SystemExit("守卫失败：run_t7.py 的 SHA256 与 T7 运行时不同，或相对 HEAD 有改动")
    blob = None
    if require_script_committed:
        if not _git("log", "-1", "--format=%H", "--", ME).stdout.strip() or _git("diff", "--quiet", "HEAD", "--", ME).returncode != 0:
            raise SystemExit("守卫失败：run_t9.py 未提交或相对 HEAD 有改动；先提交脚本再正式运行")
        blob = _git("rev-parse", f"HEAD:{ME}").stdout.strip()
    return (_git("log", "-1", "--format=%H", "--", PREREG).stdout.strip(),
            _git("rev-parse", "HEAD").stdout.strip(), blob)


def load_t7_json(path, want_sha):
    if "VOID" in os.path.basename(path).upper():
        raise SystemExit("守卫失败：不得读取文件名含 VOID 的结果")
    if T7.sha256_file(path) != want_sha:
        raise SystemExit(f"守卫失败：{path} 的 SHA256 与预注册记录不一致")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def guard_t7_consistency(main_json, inputs):
    mm = main_json["meta"]
    if mm.get("stage") != "main" or mm.get("synthetic") or mm.get("debug"):
        raise SystemExit("守卫失败：--t7-main 不是 T7 的正式主分析结果")
    if mm["input_sha256"] != {m: inputs[m]["sha"] for m in inputs}:
        raise SystemExit("守卫失败：T7 主结果记录的输入 sha256 与当前输入不一致")
    if mm.get("lib_tree") != T7.lib_trees():
        raise SystemExit("守卫失败：T7 主结果记录的库 tree hash 与当前 HEAD 不一致")
    if mm.get("script_blob") != _git("rev-parse", f"HEAD:{ME7}").stdout.strip():
        raise SystemExit("守卫失败：T7 主结果记录的脚本 blob 与当前 run_t7.py 不一致")
    if main_json["alpha_star"] != ALPHA or main_json["star"] != "S0":
        raise SystemExit("守卫失败：T7 的 α* 或 S* 与预注册假定的（0.10、S0）不同")


def t7_ref(main_json, d_json, matcher, cell):
    if cell == "m80":
        return main_json["cells"][matcher]["per_rep"]
    return d_json["D1"][matcher]["5"]["per_rep"]


def precheck(pops, main_json, d_json):
    """守卫 6：用 T7 自己的函数跑前 20 轮，q 必须与 T7 结果文件一致。只比较 q，不算任何新基线。"""
    for m in MATCHERS:
        for cell, spec in CELLS.items():
            ref = t7_ref(main_json, d_json, m, cell)
            c = T7.run_cell(pops[m][cell], alpha=ALPHA, R=PRECHECK_R, seed0=SEED0, tag=f"precheck/{m}/{cell}")
            for name in ("S0", "S1"):
                for k in T7_METHODS:
                    a = c["per_rep"][name][k]["q"]
                    b = ref[name][k]["q"][:PRECHECK_R]
                    if not _nan_eq(a, b):
                        raise SystemExit(f"复现检查失败：{m}/{cell}/{name}/{k} 前 {PRECHECK_R} 轮的 q 与 T7 结果不同")
    print(f"复现检查通过：2 个匹配器 × 2 个格子 × S0/S1 × 4 种方法，前 {PRECHECK_R} 轮的 q 与 T7 结果完全一致。")


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def f3(x):
    return "  nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def print_cell9(title, c, score="S0"):
    s = c[score]
    print(f"\n--- {title} {score}（R={c['params']['R']}，m={c['params']['m']}，α={c['params']['alpha']}，S1 拟合失败 {c['s1_fail']}）---")
    print(f"{'方法':<9}{'sat':>7}{'[MC 95%]':>16}{'abst':>7}{'cov':>7}{'sat|非弃权':>11}{'U':>7}{'封顶误差':>9}")
    for k in ALL_METHODS:
        v = s[k]
        print(f"{k:<9}{f3(v['sat']):>7}{'[' + f3(v['sat_lo']) + ',' + f3(v['sat_hi']) + ']':>16}{f3(v['abst']):>7}"
              f"{f3(v['cov']):>7}{f3(v['sat_nonabst']):>11}{f3(v['U']):>7}{f3(v['cap_err_mean']):>9}")
    if score == "S0":
        print("  CB 对各参照的 Δsat（点估计 [MC 95%]；G_work / G_abst）：")
        for ref, p in s["delta_sat_cb_vs"].items():
            print(f"    对 {ref:<8} {f3(p['mean'])} [{f3(p['lo'])}, {f3(p['hi'])}]  G_work {f3(p['G_work'])}  G_abst {f3(p['G_abst'])}"
                  f"  cov 比 {f3(p['cov_ratio'])}")
        sc = c["strong_baseline_check"]
        print(f"  14 §5 第 3 条（sat、abst、cov 同时不劣于 CB 的无保证基线）：{sc['not_worse_than_cb'] or '无'}")
    a = c["aurc_s1_minus_s0"]
    if score == "S0":
        print(f"  AURC_viol(S1) − AURC_viol(S0)（留出场景）：{f3(a['mean'])} [{f3(a['lo'])}, {f3(a['hi'])}]，n={a['n']}；"
              f"AURC S0 {f3(a['aurc_s0_mean'])}，S1 {f3(a['aurc_s1_mean'])}")


def make_figs(json_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(json_path, encoding="utf-8") as f:
        r = json.load(f)
    outdir = os.path.join(ROOT, "results", "figures")
    os.makedirs(outdir, exist_ok=True)
    for cell in CELLS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, m in zip(axes, MATCHERS):
            c = r["cells"][m][cell]
            cur = c["pop_curves_S0"]["all"]["curve"]
            ax.plot(cur["coverage"], cur["risk"], "k-", lw=1.5, label="S0 risk-coverage (population)")
            ax.axhline(c["params"]["alpha"], color="gray", ls="--", lw=1, label="alpha")
            for k in ("all", "fix0.5", "vt0", "vt1", "topk0.2", "cp", "cpg", "cb"):
                v = c["S0"][k]
                pr = c["per_rep"]["S0"][k]
                na = np.array(pr["abst"], float) == 0
                if not na.any():
                    continue
                cov = float(np.mean(np.array(pr["cov"], float)[na]))
                risk = float(np.nanmean(np.array(pr["R"], float)[na]))
                ax.scatter([cov], [risk], s=40, zorder=3)
                ax.annotate(f"{k} (abst {v['abst']:.2f})", (cov, risk), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.set_title(f"{m}  {cell}"); ax.set_xlabel("coverage"); ax.set_ylabel("violation rate in accepted set")
            ax.set_xlim(0, 1); ax.legend(fontsize=7)
        fig.tight_layout()
        p = os.path.join(outdir, f"t9_{cell}_{os.path.basename(json_path).replace('.json', '')}.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print("图已写入", os.path.relpath(p, ROOT))


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def selftest():
    fails = []

    def check(name, cond, info=""):
        print(("  ok   " if cond else "  FAIL ") + name + (f"  {info}" if info and not cond else ""))
        if not cond:
            fails.append(name)

    print("run_t9 自检（不读真实数据）")
    # 1. 手算小例：VT0 / VT1 / TOPK / FIX
    s = 0.0437 + 0.1 * np.arange(10)
    v = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1], float)
    o = baseline_q(s, v, 0.2)
    check("VT0 手算：最宽可行前缀的最大网格点 = GRID[743]", o["vt0"][0] == float(GRID[743]), str(o["vt0"]))
    check("VT1 手算 = GRID[543]", o["vt1"][0] == float(GRID[543]), str(o["vt1"]))
    check("TOPK@0.3（N=10，需 3 个）= GRID[244]", o["topk0.3"][0] == float(GRID[244]), str(o["topk0.3"]))
    check("TOPK@0.1（需 1 个）= GRID[44]", o["topk0.1"][0] == float(GRID[44]), str(o["topk0.1"]))
    check("FIX 与 ALL 的取值", o["fix0.5"][0] == 0.5 and o["fix0.2"][0] == 0.2 and o["fix0.1"][0] == 0.1 and o["all"][0] == 1.0)
    # 2. 全是违约 → VT0 / VT1 弃权
    o2 = baseline_q(s, np.ones(10), 0.1)
    check("全违约：VT0、VT1 无可行点 → None，TOPK 仍有值", o2["vt0"][0] is None and o2["vt1"][0] is None and o2["topk0.2"][0] is not None)
    # 3. 浮点容差：0.2 × 145 = 29 个，而不是 30
    rng = np.random.default_rng(0)
    s145 = rng.random(145)
    o3 = baseline_q(s145, np.zeros(145), 0.1)
    q = o3["topk0.2"][0]
    check("TOPK@0.2 在 N=145 时需要 29 个（浮点容差）", (s145 <= q).sum() >= 29 and (s145 <= q - 0.001 - 1e-12).sum() < 29)
    # 4. TOPK 性质（随机数据）
    ok = True
    for t in range(20):
        n = int(rng.integers(50, 400))
        sc = rng.random(n)
        for rho, key in zip(TOPK_RHO, [f"topk{r}" for r in TOPK_RHO]):
            q = baseline_q(sc, np.zeros(n), 0.1)[key][0]
            need = int(math.ceil(rho * n - 1e-9))
            ok &= (sc <= q).sum() >= need
            prev = GRID[max(np.searchsorted(GRID, q) - 1, 0)]
            ok &= (q == 0.0) or ((sc <= prev).sum() < need)
    check("TOPK：接受数 ≥ 需要数，且再严一格就不够（60 组）", ok)
    # 5. VT1 与库函数 select_threshold 一致（分数落在网格点且互不相同）
    from d2r.calibration.split_conformal import select_threshold
    ok = True
    for t in range(10):
        n = 300
        idx = rng.choice(np.arange(1, 1000), n, replace=False)
        sc = GRID[idx]
        vv = (rng.random(n) < (sc ** 3) * 0.6).astype(float)
        lib = select_threshold(sc, vv, 0.5, 0.1)
        mine = baseline_q(sc, vv, 0.1)["vt1"][0]
        if lib is None:
            ok &= mine is None
        else:
            # 库返回最大前缀最后一个分数；本实现返回该分数到下一个分数前的最大网格点，接受集应相同
            ok &= mine is not None and ((sc <= mine).sum() == (sc <= lib).sum())
    check("VT1 与库函数 select_threshold 的接受集相同（10 组）", ok)
    # 6. n_eff 公式
    check("n_eff = k / (1 + (k/s − 1)·ρ)：k=10, s=5, ρ=0.5 → 6.667", abs(neff(np.array([10.0]), np.array([5.0]), 0.5)[0] - 20 / 3) < 1e-12)
    check("ρ=0 时 n_eff = k", abs(neff(np.array([10.0]), np.array([5.0]), 0.0)[0] - 10.0) < 1e-12)
    # 7. AURC：完美排序优于随机，且等于 oracle
    vv = (rng.random(500) < 0.3).astype(float)
    check("AURC(viol, viol) ≤ 随机排序的 AURC", aurc(vv, vv) <= aurc(rng.random(500), vv))
    # 8. 合成总体上：本脚本的逐轮 q 与 T7.run_cell 完全一致（T7 方法），新基线不弃权规则
    inp = T7.synthetic_inputs(seed=0)
    pop = T7.build_pop(inp, 16)
    R = 4
    ref = T7.run_cell(pop, alpha=ALPHA, R=R, seed0=SEED0, tag="selftest/ref")
    res = run_cell9(pop, ref["per_rep"], R=R, seed0=SEED0, groups=True, tag="selftest")
    check("合成总体：T7 四种方法的逐轮 q 与 T7.run_cell 完全一致（4 轮，S0 与 S1）", res["t7_compare_reps"] == R)
    check("ALL：cov=1 且 sat 为 0/1", all(abs(c - 1.0) < 1e-12 for c in res["per_rep"]["S0"]["all"]["cov"]))
    check("S0 下 FIX 每轮结果相同", len(set(np.round(res["per_rep"]["S0"]["fix0.5"]["sat"], 12))) == 1
          and len(set(np.round(res["per_rep"]["S0"]["fix0.5"]["R"], 12))) == 1)
    check("分组摘要含 19 组 × 4 个方法", set(res["groups"]) == set(GROUP_METHODS)
          and all(len(res["groups"][m]) == 19 for m in GROUP_METHODS))
    check("pop_curves：all/illumination/viewpoint 三组都有 AURC 与 oracle 且 oracle ≤ AURC",
          all(v["aurc_viol_oracle"] <= v["aurc_viol"] + 1e-12 for v in res["pop_curves_S0"].values()))
    # 9. 复现检查能抓住不一致
    bad = {s_: {k: dict(q=list(ref["per_rep"][s_][k]["q"])) for k in T7_METHODS} for s_ in ("S0", "S1")}
    bad["S0"]["cb"]["q"][0] = 0.999
    caught = False
    try:
        compare_with_t7({s_: {k: type("X", (), dict(acc=type("A", (), dict(q=ref["per_rep"][s_][k]["q"]))))
                              for k in T7_METHODS} for s_ in ("S0", "S1")}, bad, R, "selftest")
    except SystemExit:
        caught = True
    check("逐轮 q 不一致时复现检查退出", caught)
    # 10. 合成脚本
    import verify_scene_correlation_v1 as V1S
    check("合成脚本自检", V1S.selftest())
    print("全部通过" if not fails else f"失败 {len(fails)} 项：{fails}")
    return not fails


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--R", type=int, default=0, help="仅 --synthetic：重抽样次数")
    ap.add_argument("--t7-main", default=None)
    ap.add_argument("--t7-d", default=None)
    ap.add_argument("--figs", default=None)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.figs:
        make_figs(args.figs)
        return
    if not (args.check_only or args.run or args.synthetic):
        ap.error("需要 --selftest、--check-only、--run、--synthetic 或 --figs")
    if args.R and not args.synthetic:
        ap.error("--R 只允许与 --synthetic 同用")

    if args.synthetic:
        inputs = {m: T7.synthetic_inputs(seed=i) for i, m in enumerate(MATCHERS)}
        prereg_commit = head = blob = None
        main_json = d_json = None
    else:
        if not (args.t7_main and args.t7_d):
            ap.error("真实运行需要 --t7-main 与 --t7-d")
        prereg_commit, head, blob = guard9(require_script_committed=args.run)
        main_json = load_t7_json(args.t7_main, T7_MAIN_SHA)
        d_json = load_t7_json(args.t7_d, T7_D_SHA)
        inputs = {m: T7.load_inputs(m) for m in MATCHERS}
        T7.check_cross_matcher(inputs)
        guard_t7_consistency(main_json, inputs)
        print("守卫通过：14 已提交且未改；run_t7.py 与 T7 运行时相同；库 tree hash、输入 sha256 与 T7 主结果一致；两个 T7 JSON 的 SHA256 与预注册一致。")
    pops = {m: {cell: T7.build_pop(inputs[m], spec["c"]) for cell, spec in CELLS.items()} for m in MATCHERS}
    if args.check_only:
        precheck(pops, main_json, d_json)
        return
    if not args.synthetic:
        precheck(pops, main_json, d_json)

    import sklearn
    meta = dict(script=ME, script_blob=blob, prereg=PREREG, prereg_commit=prereg_commit, git_head=head,
                t7_script_sha256=T7_SCRIPT_SHA, t7_main_sha256=T7_MAIN_SHA, t7_d_sha256=T7_D_SHA,
                lib_tree=None if args.synthetic else T7.lib_trees(), synthetic=args.synthetic,
                time=datetime.datetime.now().isoformat(timespec="seconds"), numpy=np.__version__, sklearn=sklearn.__version__,
                params=dict(alpha=ALPHA, delta=DELTA, tau=T7.TAU, n_T=N_T, n_F=N_F, B=T7.B_BOOT, seed0=SEED0,
                            fix=list(FIX_T), topk=list(TOPK_RHO), methods=list(ALL_METHODS), cells=CELLS,
                            main_baselines=list(MAIN_BASELINES), group_methods=list(GROUP_METHODS)),
                input_sha256={m: inputs[m]["sha"] for m in inputs})
    result = dict(meta=meta, cells={})
    for m in MATCHERS:
        result["cells"][m] = {}
        for cell, spec in CELLS.items():
            R = args.R if (args.synthetic and args.R) else spec["R"]
            if args.synthetic:
                ref = T7.run_cell(pops[m][cell], alpha=ALPHA, R=R, seed0=SEED0, tag=f"syn-ref/{m}/{cell}")["per_rep"]
            else:
                ref = t7_ref(main_json, d_json, m, cell)
            c = run_cell9(pops[m][cell], ref, R=R, seed0=SEED0, groups=(cell == "m80"), tag=f"{m}/{cell}")
            result["cells"][m][cell] = c
            print_cell9(f"{m} {cell}", c, "S0")
            print_cell9(f"{m} {cell}", c, "S1")
    if "m80" in CELLS:
        print("\n分组风险（m=80，S0；n_eff 中位数 < 30 标「样本少」）")
        for m in MATCHERS:
            g = result["cells"][m]["m80"]["groups"]
            print(f"  {m}：" + "；".join(f"{meth}: 样本少的组 {sum(v['few'] for v in g[meth].values())}/19" for meth in GROUP_METHODS))
    out_dir = os.path.join(ROOT, "results", "tables")
    os.makedirs(out_dir, exist_ok=True)
    pre = "t9_SYNTHETIC" if args.synthetic else "t9"
    path = os.path.join(out_dir, f"{pre}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=float)
    print(f"\n结果已写入 {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
