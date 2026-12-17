# -*- coding: utf-8 -*-
"""T9 / B4：用 V1 的 CB 重跑 `10` 的合成实验（预注册 `14` §7）。

旧脚本 `verify_scene_correlation.py` 不改，`10` 的数字靠它复现。本脚本：
    * 数据生成、11 组配置、种子、网格（200 点）与旧脚本逐字一致；
      每组配置 rng = default_rng(7)，第 i 轮 bootstrap 种子 = 7·1000 + i；
    * 同一份数据上并列五种方法：
        cp_unique  `10` 表中的「基线 CP」（select_threshold_ltt，唯一值候选）
        CP         旧脚本的 cp_fixed（固定网格上的按对 CP）
        CP_g       按对 CP + 场景资格（接受集覆盖 ≥ 15 个簇才是候选）
        CB         V1 的场景 bootstrap（场景门槛 = 候选资格，`13` V1-1）
        CB_old     旧脚本的 cluster_boot 语义（不足 15 个簇的候选上界记 1）
    * 自检：每一轮 CP 与 CB_old 用库函数再算一次，q 必须逐轮相同；
      cp_unique、CP、CB_old 三列的满足率与弃权率必须与旧脚本 run_method 完全相同；
      不同即停下，不出结果。
    * 敏感性：网格换成 run_t7 的 GRID（1001 点）再跑一次，只作描述。

用法（在  下）：
    PYTHONIOENCODING=utf-8 python scripts/verify_scene_correlation_v1.py --selftest
    PYTHONIOENCODING=utf-8 python scripts/verify_scene_correlation_v1.py --run
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(ROOT, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import run_t7 as T7  # noqa: E402
from d2r.calibration.cluster import (  # noqa: E402
    cluster_bootstrap_upper,
    cp_upper,
    select_threshold_cluster_boot,
    select_threshold_cp,
)
from d2r.calibration.split_conformal import default_min_kept, select_threshold_ltt  # noqa: E402
from verify_scene_correlation import make_exact, run_method as old_run_method, sample  # noqa: E402

PREREG = "evaluation protocol"
ME = "scripts/verify_scene_correlation_v1.py"
LIB_DIRS = ["d2r/calibration", "d2r/analysis"]

ALPHA, DELTA, B_BOOT, REPS, SEED = 0.1, 0.1, 400, 500, 7
MIN_SCENES = 15
METHODS = ("cp_unique", "cp", "cpg", "cb", "cbold")
# 与旧脚本 main() 的 configs 逐字一致：(sigma, m, n_pairs)
CONFIGS = [
    (0.0, 1, 1000), (1.5, 10, 1000), (1.5, 50, 1000), (3.0, 10, 1000), (3.0, 50, 1000),
    (1.5, 5, 290), (3.0, 5, 290),
    (1.5, 15, 870), (3.0, 15, 870), (1.5, 30, 1740), (3.0, 30, 1740),
]
OLD_GRID = np.linspace(0.0, 1.0, 201)[1:]


def select_all_grid(s, v, clusters, grid, alpha, delta, min_kept, B, rng, min_scenes=MIN_SCENES):
    """V1 的四种固定序列方法（与 run_t7.select_all 相同，只是网格可换）。

    返回 {cp, cpg, cb, cbold: (q 或 None, 原因)}。CB 与 CB_old 共用同一次 bootstrap 的上界数组。
    """
    s = np.asarray(s, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(s, kind="stable")
    ss = s[order]
    cv = np.cumsum(v[order])
    kept = np.searchsorted(ss, grid, side="right")
    vv = np.where(kept > 0, cv[np.maximum(kept - 1, 0)], 0.0)
    up_cp = cp_upper(vv, kept.astype(np.float64), delta)
    m_q = kept >= min_kept
    _, inv = np.unique(np.asarray(clusters).ravel(), return_inverse=True)
    cmin = np.full(inv.max() + 1, np.inf)
    np.minimum.at(cmin, inv, s)
    gate = np.searchsorted(np.sort(cmin), grid, side="right") >= min_scenes
    up_cb = cluster_bootstrap_upper(s, v, clusters, grid, delta, B=B, rng=rng)
    return {
        "cp": T7.seq_masked(up_cp, m_q, alpha, grid),
        "cpg": T7.seq_masked(up_cp, m_q & gate, alpha, grid),
        "cb": T7.seq_masked(up_cb, m_q & gate, alpha, grid),
        "cbold": T7.seq_masked(np.where(gate, up_cb, 1.0), m_q, alpha, grid),
    }


def _same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-12)


class Rec:
    def __init__(self):
        self.sat, self.abst, self.cov, self.R = [], [], [], []

    def add(self, q, Rfun, alpha):
        if q is None:
            self.sat.append(1.0); self.abst.append(1.0); self.cov.append(0.0); self.R.append(np.nan)
        else:
            r = float(Rfun(q))
            self.sat.append(float(r <= alpha)); self.abst.append(0.0); self.cov.append(float(q)); self.R.append(r)


def summarize(rec):
    sat, abst, cov, R = (np.array(x, float) for x in (rec.sat, rec.abst, rec.cov, rec.R))
    na = abst == 0
    return dict(
        sat=float(sat.mean()), abst=float(abst.mean()), cov=float(cov.mean()),
        sat_nonabst=float(sat[na].mean()) if na.any() else None,
        U=float(np.mean(cov * (na & (sat == 1.0)))),
        R_mean=float(np.nanmean(R[na])) if na.any() else None, n_nonabst=int(na.sum()))


def run_config(sigma, m, n, grid, reps, alpha, delta, B, exact_cache, seed=SEED):
    if sigma not in exact_cache:
        exact_cache[sigma] = make_exact(sigma)
    Rfun = exact_cache[sigma]
    rng = np.random.default_rng(seed)
    clusters = np.repeat(np.arange((n + m - 1) // m), m)[:n]
    min_kept = default_min_kept(alpha, delta)
    recs = {k: Rec() for k in METHODS}
    mism = 0
    for i in range(reps):
        s, v = sample(rng, n, sigma, m)
        brng = lambda: np.random.default_rng(seed * 1000 + i)  # noqa: E731
        q_unique = select_threshold_ltt(s, v, 0.5, alpha, delta)
        out = select_all_grid(s, v, clusters, grid, alpha, delta, min_kept, B, brng())
        q_lib_cp = select_threshold_cp(s, v, grid, alpha, delta)
        q_lib_old = select_threshold_cluster_boot(s, v, clusters, grid, alpha, delta, B=B, rng=brng())
        if not (_same(out["cp"][0], q_lib_cp) and _same(out["cbold"][0], q_lib_old)):
            mism += 1
        recs["cp_unique"].add(q_unique, Rfun, alpha)
        for k in ("cp", "cpg", "cb", "cbold"):
            recs[k].add(out[k][0], Rfun, alpha)
    return recs, mism


def paired_all(recs):
    def ns(r):
        return types.SimpleNamespace(sat=r.sat, abst=r.abst, cov=r.cov)
    return {name: T7.paired(ns(recs[a]), ns(recs[b]))
            for name, (a, b) in {"cb_vs_cp": ("cb", "cp"), "cb_vs_cbold": ("cb", "cbold"),
                                 "cb_vs_cpg": ("cb", "cpg"), "cpg_vs_cp": ("cpg", "cp")}.items()}


def run_all(grid, reps, alpha, delta, B, tag, check_old=True, configs=CONFIGS):
    exact_cache = {}
    rows = []
    t0 = time.time()
    for sigma, m, n in configs:
        recs, mism = run_config(sigma, m, n, grid, reps, alpha, delta, B, exact_cache)
        if mism:
            raise SystemExit(f"自检失败（{tag} σ={sigma} m={m}）：V1 掩码实现与库函数 CP / CB_old 有 {mism} 轮 q 不同，停下报告")
        row = dict(sigma=sigma, m=m, n_pairs=n, n_scenes=(n + m - 1) // m,
                   methods={k: summarize(recs[k]) for k in METHODS}, paired=paired_all(recs))
        if check_old:
            old = {}
            for mt_new, mt_old in (("cp_unique", "cp_unique"), ("cp", "cp_fixed"), ("cbold", "cluster_boot")):
                r = old_run_method(mt_old, alpha, delta, reps, sigma, m, grid, seed=SEED, n=n, B=B)
                old[mt_new] = dict(coverage=r["coverage"], abstain=r["abstain"])
                mine = row["methods"][mt_new]
                if abs(mine["sat"] - r["coverage"]) > 1e-12 or abs(mine["abst"] - r["abstain"]) > 1e-12:
                    raise SystemExit(f"自检失败（{tag} σ={sigma} m={m} {mt_new}）：与旧脚本 run_method 不一致："
                                     f"本脚本 sat={mine['sat']:.4f} abst={mine['abst']:.4f}，旧脚本 {r['coverage']:.4f} / {r['abstain']:.4f}")
            row["old_script_check"] = dict(passed=True, old=old)
        rows.append(row)
        print(f"[{tag}] σ={sigma} m={m} n={n} 场景={row['n_scenes']} ({time.time() - t0:.0f}s)  " + "  ".join(
            f"{k}:{row['methods'][k]['sat']:.3f}/弃{row['methods'][k]['abst']:.3f}" for k in METHODS), flush=True)
    return rows


# --------------------------------------------------------------------------- #
def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def guard():
    if not _git("log", "-1", "--format=%H", "--", PREREG).stdout.strip():
        raise SystemExit(f"守卫失败：预注册 {PREREG} 尚未提交")
    if _git("diff", "--quiet", "HEAD", "--", PREREG).returncode != 0:
        raise SystemExit(f"守卫失败：预注册 {PREREG} 相对 HEAD 有改动")
    for d in LIB_DIRS:
        if _git("diff", "--quiet", "HEAD", "--", d).returncode != 0:
            raise SystemExit(f"守卫失败：{d} 相对 HEAD 有未提交的改动")
    if not _git("log", "-1", "--format=%H", "--", ME).stdout.strip() or _git("diff", "--quiet", "HEAD", "--", ME).returncode != 0:
        raise SystemExit("守卫失败：本脚本未提交或相对 HEAD 有改动")
    return dict(prereg_commit=_git("log", "-1", "--format=%H", "--", PREREG).stdout.strip(),
                git_head=_git("rev-parse", "HEAD").stdout.strip(),
                script_blob=_git("rev-parse", f"HEAD:{ME}").stdout.strip(),
                lib_tree=T7.lib_trees())


def selftest():
    fails = []

    def check(name, cond, info=""):
        print(("  ok   " if cond else "  FAIL ") + name + (f"  {info}" if info and not cond else ""))
        if not cond:
            fails.append(name)

    print("verify_scene_correlation_v1 自检")
    rng = np.random.default_rng(0)
    # 1. V1 掩码在 run_t7.GRID 上与 run_t7.select_all 一致
    ok = True
    for t in range(6):
        n, m = 600, 10
        s = rng.random(n)
        v = (rng.random(n) < s ** 2).astype(float)
        cl = np.repeat(np.arange(n // m), m)
        a = select_all_grid(s, v, cl, T7.GRID, 0.1, 0.1, default_min_kept(0.1, 0.1), 100, np.random.default_rng(t))
        b, _ = T7.select_all(s, v, cl, 0.1, 0.1, default_min_kept(0.1, 0.1), 100, np.random.default_rng(t))
        ok &= all(a[k] == b[k] for k in ("cp", "cpg", "cb", "cbold"))
    check("V1 掩码在 GRID 上与 run_t7.select_all 逐项一致（6 组随机数据）", ok)
    # 2. X 评审的门槛反例：CB_old 为 None，CB 与 CP_g 不为 None
    n_cl, m = 29, 5
    cl = np.repeat(np.arange(n_cl), m)
    s = np.repeat(np.linspace(0.1, 0.9, n_cl), m)   # 簇内同分，簇间不同分
    v = np.zeros(len(s))
    a = select_all_grid(s, v, cl, T7.GRID, 0.1, 0.1, default_min_kept(0.1, 0.1), 100, np.random.default_rng(1))
    check("门槛反例：CB_old 为 None，CB 与 CP_g 不为 None", a["cbold"][0] is None and a["cb"][0] is not None
          and a["cpg"][0] is not None, str({k: v_[0] for k, v_ in a.items()}))
    # 3. 与库函数逐项一致（200 点网格）
    ok = True
    for t in range(6):
        s_ = rng.random(600)
        v_ = (rng.random(600) < s_ ** 2).astype(float)
        cl_ = np.repeat(np.arange(60), 10)
        a = select_all_grid(s_, v_, cl_, OLD_GRID, 0.1, 0.1, default_min_kept(0.1, 0.1), 100, np.random.default_rng(t))
        lib_cp = select_threshold_cp(s_, v_, OLD_GRID, 0.1, 0.1)
        lib_old = select_threshold_cluster_boot(s_, v_, cl_, OLD_GRID, 0.1, 0.1, B=100, rng=np.random.default_rng(t))
        ok &= _same(a["cp"][0], lib_cp) and _same(a["cbold"][0], lib_old)
    check("200 点网格：CP 与 CB_old 与库函数逐项一致", ok)
    # 4. 小规模：旧方法三列与旧脚本 run_method 一致
    recs, mism = run_config(1.5, 5, 290, OLD_GRID, 20, 0.1, 0.1, 100, {})
    ok = mism == 0
    for mt_new, mt_old in (("cp_unique", "cp_unique"), ("cp", "cp_fixed"), ("cbold", "cluster_boot")):
        r = old_run_method(mt_old, 0.1, 0.1, 20, 1.5, 5, OLD_GRID, seed=SEED, n=290, B=100)
        s_ = summarize(recs[mt_new])
        ok &= abs(s_["sat"] - r["coverage"]) < 1e-12 and abs(s_["abst"] - r["abstain"]) < 1e-12
    check("reps=20：cp_unique / CP / CB_old 与旧脚本 run_method 完全相同", ok)
    print("全部通过" if not fails else f"失败 {fails}")
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--reps", type=int, default=0, help="仅调试：改轮数（输出带 DEBUG，不得入 06）")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.run:
        ap.error("需要 --selftest 或 --run")
    meta = guard()
    reps = args.reps or REPS
    debug = bool(args.reps)
    result = dict(meta=dict(meta, script=ME, prereg=PREREG, time=datetime.datetime.now().isoformat(timespec="seconds"),
                            reps=reps, B=B_BOOT, alpha=ALPHA, delta=DELTA, seed=SEED, debug=debug,
                            numpy=np.__version__, configs=CONFIGS))
    result["main_grid200"] = run_all(OLD_GRID, reps, ALPHA, DELTA, B_BOOT, "grid200")
    result["sens_grid1001"] = run_all(T7.GRID, reps, ALPHA, DELTA, B_BOOT, "grid1001", check_old=True)
    out_dir = os.path.join(ROOT, "results", "tables")
    os.makedirs(out_dir, exist_ok=True)
    pre = "t9syn_DEBUG" if debug else "t9syn"
    path = os.path.join(out_dir, f"{pre}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=float)
    print(f"\n结果已写入 {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
