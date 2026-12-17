# -*- coding: utf-8 -*-
"""T16：MINIMA-LightGlue 与红外自扭曲对照 irir 的分析脚本。

**定义、判据、参数、写法全部以预注册为准，本脚本只实现，不决定**：
    pre-specified-minima-protocol（含变更 1 的 M1–M6）
    沿用 pre-specified-llvip-protocol 的冻结协议（方法、判据、参数）

阶段（在 d2-reliability/ 下，PYTHONIOENCODING=utf-8）：
    --selftest                         合成数据 + T11 的 4 份已有 pairs.csv（只用来复现 T11 已发表的数）
    --synthetic [--R n]                用合成输入走通 main 与 secondary（输出带 _SYNTHETIC，不得入论文）
    --stage main      --run … ×5       §5、§6.1、§6.2、M3、F4、F5
    --stage secondary --run … ×5 --main-json M       §6.3（C1 分解，M4）、§6.4（M4 第 4 条）、F1–F3

    --run 的写法：--run minima_lightglue xmod <run_id>（5 组：minima × xmod/same/irir，lightglue_superpoint 与 tiny_roma 的 irir）；
    T11 的 4 份 pairs.csv 由本脚本内的常量指定（run_id 与 sha256 前缀见 06 §18.1）。

只运行一次；发现 bug 先停下，在 06 记录，修好后从头重跑受影响的阶段，保留第一次的输出。
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(ROOT, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import run_t7 as T7  # noqa: E402
import run_t9 as T9  # noqa: E402
import run_t11 as T11  # noqa: E402
import run_t16_match as M16  # noqa: E402
import t11_llvip_index as IDX  # noqa: E402
from d2r.analysis import v1 as V1  # noqa: E402
from d2r.analysis.v2prime import load_pairs_csv  # noqa: E402
from d2r.calibration.cluster import estimate_deff  # noqa: E402
from d2r.calibration.split_conformal import default_min_kept  # noqa: E402

PREREG = M16.PREREG
ME = M16.ME_ANALYSIS
ME_MATCH = M16.ME
M11 = M16.M11
GUARD_FILES = [ME, ME_MATCH]

# ---- 参数（`17` §4、M2；其余沿用 T11）----
MATCHERS = M16.MATCHERS
CONDS = M16.CONDITIONS
T11_MATCHERS = T11.MATCHERS
ALPHA_STAR, ALPHA_SENS = 0.20, 0.10
TAU, DELTA = T11.TAU, T11.DELTA
SEED0, R_MAIN, R_SEC = T11.SEED0, T11.R_MAIN, T11.R_SEC
N_SCENES, EXPECT_ROWS = T11.N_SCENES, T11.EXPECT_ROWS
MAIN_TABLE = T11.MAIN_TABLE
C1_SEED, C1_B = SEED0 + 90_000_000, 1000                     # M4 第 1 条：三段差分与三个匹配器共用同一个抽样矩阵
SPEARMAN_SEED, SPEARMAN_B = SEED0 + 92_000_000, 1000
F3_B_OUTER, F3_R_INNER = 500, 200
I1_MAX, I2_MIN = 0.05, 0.50
MIN_DELTA_ECE = V1.MIN_DELTA_ECE
DIFFS = (("xmod", "same"), ("irir", "same"), ("xmod", "irir"))

# T11 的 4 份输入与已发表结果（`06` §18.1）：run_id 与 sha256 前 16 位
T11_RUNS = {
    ("lightglue_superpoint", "xmod"): ("t11_lightglue_superpoint_xmod_20261121-180856", "33df8112376916ba"),
    ("lightglue_superpoint", "same"): ("t11_lightglue_superpoint_same_20261121-181449", "352b338310eb42d4"),
    ("tiny_roma", "xmod"): ("t11_tiny_roma_xmod_20261121-181952", "0f0b5f78a0aef27d"),
    ("tiny_roma", "same"): ("t11_tiny_roma_same_20261121-182532", "b7dd222d61b97d29"),
}
T11_FILES = {   # 相对 d2-reliability/，sha256 前 16 位
    "main": ("results/tables/t11_main_20261121-183256.json", "bbe78cf5db8f3130"),
    "secondary": ("results/tables/t11_secondary_20261121-185746.json", "65fa611a9edee135"),
    "e10": ("results/tables/t11_e10_20261121-180851.json", "82bcc05936b3bfeb"),
}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


f3 = T11.f3
jdefault = T11.jdefault
dump_json = T11.dump_json
sha256_file = T11.sha256_file
check_no_void = T11.check_no_void
_git = T11._git


def _blob(p):
    return _git("rev-parse", f"HEAD:{p}").stdout.strip()


def _rel(p):
    try:
        return os.path.relpath(p, ROOT)
    except ValueError:
        return p


def _ts():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def _tables_dir():
    d = os.path.join(ROOT, "results", "tables")
    os.makedirs(d, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
# 守卫（`17` §8）
# --------------------------------------------------------------------------- #
def guard():
    """`17`、`15`、两个 T16 脚本与 T11 脚本、索引已提交且未改；复用脚本 SHA256 与 T11 运行时相同；run_t9.py 的 blob；库 tree 与 T11 运行时相同；
    T11 的 3 个结果文件的 SHA256 与 06 §18.1 一致，且 α* = 0.20。返回 (17 的 commit, 15 的 commit, HEAD, 本脚本 blob, T11 main JSON)。"""
    for p in (PREREG, T11.PREREG):
        if not _git("log", "-1", "--format=%H", "--", p).stdout.strip():
            raise SystemExit(f"守卫失败：{p} 尚未提交，拒绝运行")
        if _git("diff", "--quiet", "HEAD", "--", p).returncode != 0:
            raise SystemExit(f"守卫失败：{p} 相对 HEAD 有未提交的改动，拒绝运行")
    for p in GUARD_FILES + T11.GUARDED + [T11.ME7, T11.ME9]:
        if not os.path.isfile(os.path.join(REPO, p)):
            raise SystemExit(f"守卫失败：缺少 {p}")
        if not _git("log", "-1", "--format=%H", "--", p).stdout.strip():
            raise SystemExit(f"守卫失败：{p} 尚未提交，拒绝运行")
        if _git("diff", "--quiet", "HEAD", "--", p).returncode != 0:
            raise SystemExit(f"守卫失败：{p} 相对 HEAD 有未提交的改动，拒绝运行")
    for p, want in M16.T11_SCRIPT_SHA.items():
        if sha256_file(os.path.join(REPO, p)) != want:
            raise SystemExit(f"守卫失败：{p} 的 SHA256 与 T11 运行时不同")
    b9 = _git("rev-parse", f"HEAD:{T11.ME9}").stdout.strip()
    if not b9 or b9 != _git("rev-parse", f"{T11.T9_COMMIT}:{T11.ME9}").stdout.strip():
        raise SystemExit(f"守卫失败：run_t9.py 与提交 {T11.T9_COMMIT} 中的不同")
    st = _git("status", "--porcelain", "--", "d2-reliability/d2r", "d2-reliability/scripts").stdout.strip()
    if st:
        raise SystemExit(f"守卫失败：d2r 或 scripts 下有未提交的改动：\n{st}")
    mj = None
    for k, (rel, want) in T11_FILES.items():
        p = os.path.join(ROOT, rel)
        side = p + ".sha256"
        if not os.path.isfile(p) or sha256_file(p)[:16] != want or not os.path.isfile(side) or open(side, encoding="utf-8").read().split()[0] != sha256_file(p):
            raise SystemExit(f"守卫失败：T11 结果文件 {rel} 缺失或 SHA256 与 06 §18.1 / 旁注文件不一致")
    with open(os.path.join(ROOT, T11_FILES["main"][0]), encoding="utf-8") as f:
        mj = json.load(f)
    if mj["meta"].get("lib_tree") != T7.lib_trees():
        raise SystemExit("守卫失败：d2r/calibration、d2r/analysis 的 tree hash 与 T11 运行时不一致")
    if mj.get("alpha_star") != ALPHA_STAR:
        raise SystemExit(f"守卫失败：T11 的 α* = {mj.get('alpha_star')}，而 `17` M2 以 α* = 0.20 为前提")
    return (_git("log", "-1", "--format=%H", "--", PREREG).stdout.strip(), _git("log", "-1", "--format=%H", "--", T11.PREREG).stdout.strip(),
            _git("rev-parse", "HEAD").stdout.strip(), _blob(ME), mj)


# --------------------------------------------------------------------------- #
# 输入：5 份新 pairs.csv + T11 的 4 份（`17` §8 守卫）
# --------------------------------------------------------------------------- #
def load_one(rid, matcher, cond, field, rows, idx_sha, prereg_commit, match_blob, sha_prefix=None):
    check_no_void(rid)
    d_dir = os.path.join(ROOT, "results", "raw", rid)
    mpath, cpath = os.path.join(d_dir, "manifest.json"), os.path.join(d_dir, "pairs.csv")
    if not os.path.isfile(mpath) or not os.path.isfile(cpath):
        raise SystemExit(f"守卫失败：缺 {d_dir} 下的 manifest.json 或 pairs.csv")
    with open(mpath, encoding="utf-8") as f:
        mf = json.load(f)
    csv_sha = sha256_file(cpath)
    if sha_prefix is not None and csv_sha[:16] != sha_prefix:
        raise SystemExit(f"守卫失败：{rid} 的 pairs.csv sha256 前 16 位 {csv_sha[:16]} 与 06 §18.1 的 {sha_prefix} 不一致")
    for k, want in (("status", "complete"), ("matcher", matcher), (field, cond), ("n_exceptions", 0), ("n_records", EXPECT_ROWS),
                    ("index_sha256", idx_sha), ("prereg_commit", prereg_commit), ("match_script_blob", match_blob), ("pairs_csv_sha256", csv_sha)):
        if mf.get(k) != want:
            raise SystemExit(f"守卫失败：{rid} 的 manifest.{k} = {mf.get(k)!r}，应为 {want!r}")
    d = load_pairs_csv(cpath)
    return rid, csv_sha, d


def assemble16(key, rid, csv_sha, d, rows, scene_of, scene_names, scene_train):
    """对齐索引、核对、做成与 run_t11.load_llvip 相同形状的输入字典（另加 n_matches）。"""
    pair_ids = [r["pair_id"] for r in rows]
    cond = key[1]
    if len(d["pair_id"]) != EXPECT_ROWS or len(set(d["pair_id"])) != EXPECT_ROWS or set(d["pair_id"]) != set(pair_ids):
        raise SystemExit(f"守卫失败：{rid} 的行数、pair_id 重复或集合与索引不一致")
    for col in ("hist_n", "hist_c", "hist_c5", "s_h", "official_split", "seq_id", "kind", "condition", "split", "match_exception", "n_matches",
                "f_conf_mean", "f_inlier_ratio", "f_log_n", "error_px"):
        if col not in d:
            raise SystemExit(f"守卫失败：{rid} 缺列 {col}")
    pos = {p: i for i, p in enumerate(d["pair_id"])}
    o = np.array([pos[p] for p in pair_ids])
    g = {k: v[o] for k, v in d.items()}
    s_idx = np.array([r["s"] for r in rows])
    if not np.array_equal(g["s_h"].astype(float), s_idx):
        raise SystemExit(f"守卫失败：{rid} 的 s_h 与索引不一致")
    if list(g["official_split"]) != [r["official_split"] for r in rows] or list(g["seq_id"]) != [r["prefix"] for r in rows]:
        raise SystemExit(f"守卫失败：{rid} 的 official_split 或 seq_id 与索引不一致")
    if set(g["kind"]) != {cond} or set(g["condition"]) != {cond} or set(g["split"]) != {"llvip"}:
        raise SystemExit(f"守卫失败：{rid} 的 kind / condition / split 不对")
    for c in ("f_conf_mean", "f_inlier_ratio", "f_log_n"):
        if not np.all(np.isfinite(g[c])):
            raise SystemExit(f"守卫失败：{rid} 的 {c} 含 NaN 或 inf：预注册没有规定缺失处理，停下报告")
    return dict(
        run_id=rid, sha=csv_sha, pair_ids=pair_ids, scene=np.array([scene_of[r["prefix"]] for r in rows]),
        conf=g["f_conf_mean"], inl=g["f_inlier_ratio"], logn=g["f_log_n"], err=g["error_px"], n_matches=g["n_matches"].astype(float),
        s_h=s_idx, j=np.array([r["j"] for r in rows]), train=np.array([r["official_split"] == "train" for r in rows]),
        scene_names=scene_names, scene_train=scene_train,
        raw=dict(pair_id=np.array(pair_ids, dtype=object), seq_id=np.array([r["prefix"] for r in rows], dtype=object),
                 viol=(~(g["error_px"] <= TAU)).astype(float), kind=np.array([cond] * EXPECT_ROWS, dtype=object),
                 hist_n=g["hist_n"], hist_c=g["hist_c"], hist_c5=g["hist_c5"]))


def load_inputs(runs16, pc17, pc15, match_blob16, match_blob11):
    """runs16：{(匹配器, 条件): run_id}（5 组）。返回 ({(匹配器, 条件): 输入字典}（9 组）, 索引 sha256)。"""
    meta, rows = IDX.load_index()
    bad = IDX.check_rows(rows)
    if bad or len(rows) != EXPECT_ROWS:
        raise SystemExit(f"守卫失败：索引检查失败 {bad[:3]}")
    idx_sha = IDX.index_sha256()
    scene_names = sorted({r["prefix"] for r in rows})
    if len(scene_names) != N_SCENES:
        raise SystemExit("守卫失败：场景数不是 26")
    scene_of = {p: i for i, p in enumerate(scene_names)}
    scene_train = np.array([next(r["official_split"] for r in rows if r["prefix"] == p) == "train" for p in scene_names])
    out = {}
    for key in M16.RUNS:
        if key not in runs16:
            raise SystemExit(f"守卫失败：缺少 --run {key[0]} {key[1]}")
        rid, sha, d = load_one(runs16[key], key[0], key[1], "condition", rows, idx_sha, pc17, match_blob16)
        out[key] = assemble16(key, rid, sha, d, rows, scene_of, scene_names, scene_train)
    for key, (rid0, pref) in T11_RUNS.items():
        rid, sha, d = load_one(rid0, key[0], key[1], "modality", rows, idx_sha, pc15, match_blob11, sha_prefix=pref)
        out[key] = assemble16(key, rid, sha, d, rows, scene_of, scene_names, scene_train)
    base = out[("minima_lightglue", "xmod")]
    for k, v in out.items():
        if v["pair_ids"] != base["pair_ids"] or not np.array_equal(v["s_h"], base["s_h"]):
            raise SystemExit(f"守卫失败：{k} 与其他输入的 pair_id 或 s_h 不一致")
    return out, idx_sha


# --------------------------------------------------------------------------- #
# 判据与描述
# --------------------------------------------------------------------------- #
def outcome_o(judgment):
    """§6.1：O1 = 达标；O2 = F 成立但未达标；O3 = F 不成立。"""
    if not judgment["feasible"]:
        return "O3"
    return "O1" if judgment["g2_clause1"] else "O2"


def failing_criteria(j):
    return [k for k in ("L1", "L2", "L2b", "L3") if not j[k]]


def outcome_i(v_all):
    """§6.2：I1 ≤ 0.05；I2 ≥ 0.50；否则 I3。"""
    if not np.isfinite(v_all):
        return "undefined"
    return "I1" if v_all <= I1_MAX else "I2" if v_all >= I2_MIN else "I3"


def paired_same_irir(d_same, d_irir):
    """M3 第 3 条：same 与 irir 逐行配对的误差差值（irir − same）的中位数与四分位距，两者的匹配数中位数。有限值逐行配对，inf 单独计数。"""
    a, b = np.asarray(d_same["err"], float), np.asarray(d_irir["err"], float)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = (b - a)[ok]
    q = np.percentile(diff, [25, 50, 75]) if diff.size else [np.nan] * 3
    return dict(n_pairs=int(ok.sum()), n_inf_same=int((~np.isfinite(a)).sum()), n_inf_irir=int((~np.isfinite(b)).sum()),
                diff_irir_minus_same=dict(median=float(q[1]), q25=float(q[0]), q75=float(q[2]), iqr=float(q[2] - q[0])),
                n_matches_median=dict(same=float(np.median(d_same["n_matches"])), irir=float(np.median(d_irir["n_matches"]))))


def per_scene_viol(d):
    v = (~(np.asarray(d["err"], float) <= TAU)).astype(float)
    return np.array([v[d["scene"] == s].mean() for s in range(len(d["scene_names"]))])


def spearman(x, y):
    from scipy.stats import rankdata

    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def spearman_boot(x, y, B=SPEARMAN_B, seed=SPEARMAN_SEED):
    """M4 第 4 条：并列值取平均秩；某次重抽样中任一向量为常数记 NA，区间只用非 NA，报告 NA 的次数；点估计为 NA 写「不适用」。"""
    n = len(x)
    pt = spearman(x, y)
    rng = np.random.default_rng(seed)
    vals, na = [], 0
    for _ in range(B):
        ix = rng.integers(0, n, size=n)
        r = spearman(np.asarray(x)[ix], np.asarray(y)[ix])
        if np.isnan(r):
            na += 1
        else:
            vals.append(r)
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None
    return dict(rho=pt, applicable=bool(np.isfinite(pt)), ci=ci if np.isfinite(pt) else None, n_na=na, n_valid=len(vals), B=B, seed=seed, n=n)


# --------------------------------------------------------------------------- #
# C1 分解（M4）：共用抽样矩阵
# --------------------------------------------------------------------------- #
def parse_hist_by_scene(d):
    """逐场景汇总的 50 箱直方（26 × 50）：n、c3、c5。整数求和，与逐行求和的结果逐位相同。"""
    hn, hc, hc5 = (T11._parse_hist(d["raw"][k]) for k in ("hist_n", "hist_c", "hist_c5"))
    s = d["scene"]
    n_s = int(s.max()) + 1
    return tuple(np.stack([x[s == i].sum(0) for i in range(n_s)]) for x in (hn, hc, hc5))


def shared_matrix(B, n_groups, seed):
    """与 `cluster_bootstrap_diff` 的抽取方式相同：default_rng(seed)，每次 integers(0, n, size=n)。"""
    rng = np.random.default_rng(seed)
    return np.array([rng.integers(0, n_groups, size=n_groups) for _ in range(B)])


def ece_from_scene_sums(hn_s, hc_s, pick):
    return V1.ece_equal_width(hn_s[pick].sum(0), hc_s[pick].sum(0), 10)


def diff_on_matrix(a, b, pick, alpha=0.05):
    """a、b：(hn_s, hc_s)（逐场景汇总）。返回与 `compare_to_clean` 同口径的 (delta, lo, hi, n_valid, mean)。"""
    all_ix = np.arange(a[0].shape[0])
    delta = ece_from_scene_sums(*a, all_ix) - ece_from_scene_sums(*b, all_ix)
    vals = []
    for p in pick:
        x, y = ece_from_scene_sums(*a, p), ece_from_scene_sums(*b, p)
        if np.isfinite(x) and np.isfinite(y):
            vals.append(float(x) - float(y))
    if len(vals) < max(min(50, len(pick)), len(pick) // 10):
        raise RuntimeError(f"有效 bootstrap 重复数只有 {len(vals)}/{len(pick)}，统计量退化，检查数据")
    return dict(delta=float(delta), ci_lower=float(np.percentile(vals, 100 * alpha / 2)), ci_upper=float(np.percentile(vals, 100 * (1 - alpha / 2))),
                n_valid=len(vals), boot_mean=float(np.mean(vals)))


def c1_decomposition(inputs, t11_ref, B=C1_B, seed=C1_SEED):
    """§6.3：每个匹配器的 xmod − same、irir − same、xmod − irir（3 px 为主，5 px 敏感性），三个匹配器共用同一个 B × 26 的抽样矩阵。
    t11_ref：T11 secondary JSON 的 C1 段（用来逐位核对 lightglue、tiny-RoMa 的 xmod − same）；合成时为 None。"""
    pick = shared_matrix(B, N_SCENES, seed)
    centers = V1._CENTERS
    out, repro = {}, {}
    for m in MATCHERS:
        sums = {c: parse_hist_by_scene(inputs[(m, c)]) for c in CONDS}
        res = dict(pairs={}, sides={})
        for a, b in DIFFS:
            for tag, ci in (("3px", 1), ("5px", 2)):
                r = diff_on_matrix((sums[a][0], sums[a][ci]), (sums[b][0], sums[b][ci]), pick)
                r["degrades"] = bool(r["ci_lower"] > 0 and r["delta"] >= MIN_DELTA_ECE)
                res["pairs"][f"{a}-{b}|{tag}"] = r
        for c in CONDS:
            hn, hc, hc5 = (x.sum(0) for x in sums[c])
            tot = hn.sum()
            mc = float((centers * hn).sum() / tot) if tot > 0 else float("nan")
            acc = float(hc.sum() / tot) if tot > 0 else float("nan")
            res["sides"][c] = dict(n_matches=int(tot), ece_w10=V1.ece_equal_width(hn, hc, 10), ece_w10_c5=V1.ece_equal_width(hn, hc5, 10),
                                   mean_conf=mc, accuracy_3px=acc, conf_minus_acc_3px=mc - acc, overconfident_3px=bool(tot > 0 and mc > acc))
        # 代数恒等式：点估计 xmod − same = (irir − same) + (xmod − irir)
        p = res["pairs"]
        res["identity_residual_3px"] = p["xmod-same|3px"]["delta"] - (p["irir-same|3px"]["delta"] + p["xmod-irir|3px"]["delta"])
        d1, d2 = p["irir-same|3px"], p["xmod-irir|3px"]
        res["wording"] = dict(
            irir_minus_same_positive=bool(d1["degrades"]), xmod_minus_irir_positive=bool(d2["degrades"]),
            note="三段只作描述性分解：点估计相加等于 xmod − same，三个区间不能相加，也不是三个独立的因果效应（M4 第 3 条）")
        out[m] = res
        if t11_ref is not None and m in T11_MATCHERS:
            ref = t11_ref[m]
            for tag, key in (("3px", "main_3px"), ("5px", "sensitivity_5px")):
                mine, theirs = res["pairs"][f"xmod-same|{tag}"], ref[key]
                same = (mine["delta"] == theirs["delta_ece_w10"] and mine["ci_lower"] == theirs["ci_lower"] and mine["ci_upper"] == theirs["ci_upper"]
                        and mine["n_valid"] == theirs["n_valid_replicates"])
                repro[f"{m}|{tag}"] = dict(same=bool(same), mine=[mine["delta"], mine["ci_lower"], mine["ci_upper"], mine["n_valid"]],
                                           t11=[theirs["delta_ece_w10"], theirs["ci_lower"], theirs["ci_upper"], theirs["n_valid_replicates"]])
    if t11_ref is not None:
        bad = [k for k, v in repro.items() if not v["same"]]
        if bad:
            raise SystemExit(f"停下：共用抽样矩阵重算的 xmod − same 与 T11 存储的全精度值不一致：{bad}（M4 第 2 条）。{repro}")
    return dict(by_matcher=out, reproduction_vs_t11=repro, shared_matrix=dict(B=B, n_groups=N_SCENES, seed=seed, same_matrix_for_all=True))


# --------------------------------------------------------------------------- #
# 阶段：main
# --------------------------------------------------------------------------- #
def meta_block(stage, args, pc17, pc15, head, blob, inputs, extra=None):
    import sklearn
    synth = bool(getattr(args, "synthetic", False))
    m = dict(script=ME, script_blob=blob, prereg=PREREG, prereg_commit=pc17, t11_prereg_commit=pc15, git_head=head, stage=stage, synthetic=synth,
             lib_tree=None if synth else T7.lib_trees(), time=datetime.datetime.now().isoformat(timespec="seconds"),
             numpy=np.__version__, sklearn=sklearn.__version__, minima_weights_sha256=M16.MINIMA_WEIGHTS_SHA,
             input_sha256={f"{k[0]}/{k[1]}": v["sha"] for k, v in inputs.items()},
             params=dict(grid="linspace(0,1,1001)", alpha_main=ALPHA_STAR, alpha_sens=ALPHA_SENS, delta=DELTA, tau=TAU, n_T=T11.N_T, n_F=T11.N_F,
                         min_scenes=T11.MIN_SCENES, B=T11.B_BOOT, seed0=SEED0, R_main=R_MAIN, R_sec=R_SEC, m=T11.M_MAIN,
                         min_kept_main=default_min_kept(ALPHA_STAR, DELTA), min_kept_sens=default_min_kept(ALPHA_SENS, DELTA),
                         methods=list(T11.ALL_METHODS), c1=dict(seed=C1_SEED, B=C1_B), spearman=dict(seed=SPEARMAN_SEED, B=SPEARMAN_B),
                         f3=dict(B_outer=F3_B_OUTER, R_inner=F3_R_INNER, seed_outer=T11.E4_SEED_OUTER, seed_inner=T11.E4_SEED_INNER)),
             alpha_rule="`17` M2：沿用 `15` §4.2 的规则；T11 的两个匹配器在 xmod 上 cov*(α=0.10) = 0，所以 α* = 0.20（不依赖 MINIMA 的输出）。"
                        "α = 0.10 只作敏感性，不定结局。回退规则用到了总体标签，照 `15` A6 第 1 条披露。",
             m1_note="MINIMA 的红外生成器用 LLVIP 与 M3FD 训练过（`06` §26），本结果不是零样本或未见 LLVIP 的结论；LLVIP 的哪些图像被用过未能核实。")
    if extra:
        m.update(extra)
    return m


def run_group(pop, alpha, R, tag, groups=None, scores=("S0",)):
    cov_star = T11.pop_oracle(pop, TAU, alpha)
    feasible = bool(T11._ge(cov_star, T11.NOFEAS_COV))
    c = T11.run_cell11(pop, alpha=alpha, R=R, scores=scores, groups=groups, tag=tag)
    return c, cov_star, feasible


def stage_main(pops, inputs, meta, R):
    print("\n================ T16 主分析（预注册 17 §5–§6，变更 1 M1–M3；α* = 0.20，沿用 T11 的规则）================")
    print(f"MINIMA 的红外生成器用 LLVIP 与 M3FD 训练过（M1）：本结果不是零样本；α* = {ALPHA_STAR}，min_kept = {default_min_kept(ALPHA_STAR, DELTA)}（α = 0.10：{default_min_kept(ALPHA_SENS, DELTA)}）")
    result = dict(meta=meta, cells={}, judgment={}, population={}, outcomes={}, irir={})
    minima = "minima_lightglue"
    # §5、§6.1：MINIMA xmod（α* = 0.20）
    key = (minima, "xmod")
    c, cov_star, feas = run_group(pops[key], ALPHA_STAR, R, f"main/{minima}/xmod", groups=T11.make_groups11(pops[key]))
    j = T11.judge_matcher(c, cov_star, ALPHA_STAR, feas)
    j["no_feasible_point"] = not feas
    result["cells"][f"{minima}/xmod/alpha0.20"] = c
    result["judgment"][f"{minima}/xmod/alpha0.20"] = j
    T11.print_main_table(f"{minima} / xmod（α = 0.20，min_kept = {default_min_kept(ALPHA_STAR, DELTA)}）", c)
    o = outcome_o(j)
    result["outcomes"]["O"] = dict(outcome=o, failing_criteria=failing_criteria(j) if o == "O2" else [], alpha=ALPHA_STAR, checkpoint="该公开的 MINIMA-LightGlue checkpoint",
                                   wording={"O1": "该公开 MINIMA-LightGlue checkpoint 在 T11 的冻结协议（α = 0.20，代理真值）下有可行工作点，CB 达标（后续预注册分析；MINIMA 间接用过 LLVIP）",
                                            "O2": "该 checkpoint 有可行工作点，但 CB 未达标（按不过的那条 L 判据写原因；MINIMA 间接用过 LLVIP）",
                                            "O3": "该 checkpoint 在本协议下没有可行工作点（代理真值可能是约束之一，本实验不能证明；MINIMA 间接用过 LLVIP）"}[o])
    print(f"  F={j['feasible']}（cov* {f3(cov_star)}）  L1={j['L1']}  L2={j['L2']}  L2b={j['L2b']}  L3={j['L3']}  L4={j['L4']}（只定措辞） → 改善通过 {j['improve_pass']}；达标 {j['g2_clause1']} → 结局 {o}")
    # 敏感性：α = 0.10
    c10, cov10, feas10 = run_group(pops[key], ALPHA_SENS, R, f"main/{minima}/xmod/a0.10")
    j10 = T11.judge_matcher(c10, cov10, ALPHA_SENS, feas10)
    j10["no_feasible_point"] = not feas10
    result["cells"][f"{minima}/xmod/alpha0.10_sensitivity"] = c10
    result["judgment"][f"{minima}/xmod/alpha0.10_sensitivity"] = j10
    T11.print_main_table(f"{minima} / xmod（α = 0.10，敏感性，不定结局；min_kept = {default_min_kept(ALPHA_SENS, DELTA)}）", c10)
    print(f"  敏感性 F={j10['feasible']}（cov* {f3(cov10)}）  L1={j10['L1']}  L2={j10['L2']}  L2b={j10['L2b']}  L3={j10['L3']} → 达标 {j10['g2_clause1']}")
    # 描述：MINIMA same、三个匹配器的 irir（α* = 0.20，同一张表）
    for key in ((minima, "same"), (minima, "irir"), ("lightglue_superpoint", "irir"), ("tiny_roma", "irir")):
        name = f"{key[0]}/{key[1]}/alpha0.20"
        c, cs, fe = run_group(pops[key], ALPHA_STAR, R, f"main/{key[0]}/{key[1]}")
        jj = T11.judge_matcher(c, cs, ALPHA_STAR, fe)
        jj["no_feasible_point"] = not fe
        result["cells"][name], result["judgment"][name] = c, jj
        T11.print_main_table(f"{key[0]} / {key[1]}（α = 0.20，描述）", c)
        print(f"  描述：F={jj['feasible']}（cov* {f3(cs)}）  L1={jj['L1']}  L2={jj['L2']}  L2b={jj['L2b']}  L3={jj['L3']}")
    # §6.2 irir 的结局；M3：same 与 irir 逐行配对
    print("\n§6.2 irir（τ = 5；写法按 M3：「在本自扭曲对照下」）：")
    for m in MATCHERS:
        d = inputs[(m, "irir")]
        v = float((~(np.asarray(d["err"], float) <= TAU)).mean())
        i = outcome_i(v)
        pv = per_scene_viol(d)
        result["irir"][m] = dict(viol_rate=v, outcome=i, per_prefix_viol=dict(zip(d["scene_names"], pv.tolist())), n_prefix_viol_ge_0_5=int((pv >= 0.5).sum()),
                                 near_zero=bool(v <= I1_MAX), same_vs_irir=paired_same_irir(inputs[(m, "same")], d),
                                 note="irir 违约率接近 0 时，它与 same 一样不提供选择性拒答的信息，CB 等方法的结果只作描述，不作 C3 的证据（§6.2）" if v <= I1_MAX else None)
        s = result["irir"][m]["same_vs_irir"]
        print(f"  {m}: 违约率 {v:.3f} → {i}；irir − same 的误差差值中位数 {s['diff_irir_minus_same']['median']:+.3f} px（IQR {s['diff_irir_minus_same']['iqr']:.3f}）；"
              f"匹配数中位数 same {s['n_matches_median']['same']:.0f} / irir {s['n_matches_median']['irir']:.0f}")
    # F4、F5 的总体量
    for key, d in inputs.items():
        if key in M16.RUNS:
            pop = pops[key]
            viol = T11.viol_of(pop)
            result["population"][f"{key[0]}/{key[1]}"] = dict(
                viol_rate=float(viol.mean()), cov_star_alpha0_20=T11.pop_oracle(pop, TAU, ALPHA_STAR), cov_star_alpha0_10=T11.pop_oracle(pop, TAU, ALPHA_SENS),
                curves_S0=T11.curves_all(pop), deff_rho=dict(zip(("deff", "rho"), map(float, estimate_deff(viol, pop.scene)))))      # F4
    return result


# --------------------------------------------------------------------------- #
# 阶段：secondary
# --------------------------------------------------------------------------- #
def stage_secondary(pops, inputs, main_json, meta, t11_ref, e10, R_e, B_outer, R_inner):
    result = dict(meta=meta)
    minima = "minima_lightglue"
    pop = pops[(minima, "xmod")]
    # §6.3：C1 分解
    result["C1"] = c1_decomposition(inputs, t11_ref)
    print("\n================ T16 次要分析（预注册 17 §6.3、§6.4、§7，变更 1 M4）================")
    print("C1 分解（ΔECE_w10，3 px；三个匹配器与三段差分共用同一个抽样矩阵）：")
    for m in MATCHERS:
        r = result["C1"]["by_matcher"][m]
        txt = "  ".join(f"{a}−{b} {r['pairs'][f'{a}-{b}|3px']['delta']:+.4f} [{r['pairs'][f'{a}-{b}|3px']['ci_lower']:+.4f}, {r['pairs'][f'{a}-{b}|3px']['ci_upper']:+.4f}]"
                        f"{'*' if r['pairs'][f'{a}-{b}|3px']['degrades'] else ''}" for a, b in DIFFS)
        print(f"  {m}: {txt}   （* = CI 下界 > 0 且点估计 ≥ {MIN_DELTA_ECE}）；恒等式残差 {r['identity_residual_3px']:.2e}")
    if result["C1"]["reproduction_vs_t11"]:
        print("  与 T11 存储的全精度 xmod − same 逐位相同：" + "  ".join(f"{k}={v['same']}" for k, v in result["C1"]["reproduction_vs_t11"].items()))
    # §6.4：Spearman
    result["Q4"] = {}
    for m in MATCHERS:
        d = inputs[(m, "xmod")]
        pv = per_scene_viol(d)
        shift = np.array([e10["per_scene"][p]["median_magnitude"] for p in d["scene_names"]], float)
        r = spearman_boot(pv, shift)
        result["Q4"][m] = dict(spearman=r, per_prefix=dict(zip(d["scene_names"], zip(pv.tolist(), shift.tolist()))),
                               note="只作描述；即使相关为正，也只能写「失败与估计的残余偏移有关联」，不能写「失败由代理真值造成」（E10 的 NCC 很弱，`06` §19.3 J4）")
        print(f"  Q4 {m}: Spearman(前缀违约率, E10 残余偏移中位数) = {r['rho']:.3f}" + (f" [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]，NA {r['n_na']}/{r['B']}" if r["applicable"] else "（不适用）"))
    # F1、F2、F3
    j = main_json["judgment"][f"{minima}/xmod/alpha0.20"]
    result["F1"] = {}
    for tau in (3.0, 10.0):
        c = T11.run_cell11(pop, tau=tau, alpha=ALPHA_STAR, R=R_e, scores=("S0",), tag=f"F1/tau{tau}", keep_per_rep=False)
        result["F1"][str(tau)] = c
        T11.print_main_table(f"F1 {minima}/xmod τ={tau}（α = 0.20）", c, methods=("cp", "cpg", "cb", "fix0.1", "vt0", "topk0.1", "topk0.2"))
    result["F2"] = T11.e3_official(pop, ALPHA_STAR)
    print("\nF2 官方划分（一次部署实现，不称满足率）：  " + "  ".join(f"{k}={T11._e3_text(v)}" for k, v in result["F2"].items() if k in ("cp", "cpg", "cb", "fix0.1", "vt0", "topk0.1", "topk0.2")))
    if j["feasible"]:
        result["F3"] = T11.e4_outer(pop, ALPHA_STAR, B_outer, R_inner)
        s = result["F3"]["summary"]
        print(f"\nF3 {minima}（外层 B={B_outer}，内层 R={R_inner}，条件于 α* = 0.20）：Δsat(CB−CP) 均值 {f3(s['dsat_cp']['mean'])} [{f3(s['dsat_cp']['q025'])}, {f3(s['dsat_cp']['q975'])}]；"
              f"Δsat(CB−CP_g) {f3(s['dsat_cpg']['mean'])}；sat(CB) {f3(s['sat_cb']['mean'])}；abst(CB) {f3(s['abst_cb']['mean'])}")
    else:
        result["F3"] = dict(applicable=False, reason="F 不成立（17 §7 F3：仅当 F 成立时运行）")
        print("\nF3：不适用（F 不成立）")
    return result


# --------------------------------------------------------------------------- #
# 登记、输出
# --------------------------------------------------------------------------- #
ATTEMPTS = os.path.join(ROOT, "results", "tables", "t16_attempts.jsonl")


def write_out(result, prefix):
    p = os.path.join(_tables_dir(), f"{prefix}_{_ts()}.json")
    dump_json(result, p)
    with open(p + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{sha256_file(p)}  {os.path.basename(p)}\n")
    print(f"\n已写入 {_rel(p)}（sha256 {sha256_file(p)[:16]}…）。请立即备份到仓库外。")
    return p


def registered(stage, args, info, fn):
    key = f"analysis/{stage}"
    aid, prev = M11.attempt_start(ATTEMPTS, key, args.technical_rerun, info)
    try:
        res, prefix = fn()
        res["meta"]["attempt_id"] = aid
        res["meta"]["previous_attempts"] = prev
        res["meta"]["technical_rerun"] = args.technical_rerun
        path = write_out(res, prefix)
    except BaseException as e:  # noqa: BLE001
        M11.attempt_end(ATTEMPTS, key, aid, "failed", error=f"{type(e).__name__}: {str(e)[:200]}")
        raise
    M11.attempt_end(ATTEMPTS, key, aid, "complete", output=_rel(path), output_sha256=sha256_file(path))
    return path


def _runs(args):
    runs = {}
    for m, c, rid in args.run or []:
        if (m, c) not in M16.RUNS:
            raise SystemExit(f"--run 的参数无效：{m} {c}（新运行组 {M16.RUNS}）")
        if (m, c) in runs:
            raise SystemExit(f"--run {m} {c} 重复")
        runs[(m, c)] = rid
    return runs


def _load_real(args):
    pc17, pc15, head, blob, t11_main = guard()
    inputs, idx_sha = load_inputs(_runs(args), pc17, pc15, _blob(ME_MATCH), _blob(T11.MATCH_SCRIPT))
    return pc17, pc15, head, blob, inputs


def check_main_json(path, blob, pc17, inputs):
    check_no_void(path)
    side = path + ".sha256"
    if not os.path.isfile(side) or open(side, encoding="utf-8").read().split()[0] != sha256_file(path):
        raise SystemExit("守卫失败：main 结果文件的 SHA256 与旁注文件不一致（或缺旁注文件）")
    with open(path, encoding="utf-8") as f:
        mj = json.load(f)
    mm = mj["meta"]
    if (mm.get("stage") != "main" or mm.get("script_blob") != blob or mm.get("prereg_commit") != pc17 or mm.get("synthetic")
            or mm.get("input_sha256") != {f"{k[0]}/{k[1]}": v["sha"] for k, v in inputs.items()} or mm.get("lib_tree") != T7.lib_trees()):
        raise SystemExit("守卫失败：main 结果的阶段、脚本 blob、预注册提交、输入 sha256 或库 tree 与本次不一致")
    return mj


def real_main(args):
    pc17, pc15, head, blob, inputs = _load_real(args)
    pops = {k: T11.make_pop(v) for k, v in inputs.items()}

    def fn():
        return stage_main(pops, inputs, meta_block("main", args, pc17, pc15, head, blob, inputs), R_MAIN), "t16_main"
    registered("main", args, dict(git_head=head, prereg_commit=pc17, script_blob=blob), fn)


def real_secondary(args):
    if not args.main_json:
        raise SystemExit("--stage secondary 需要 --main-json")
    pc17, pc15, head, blob, inputs = _load_real(args)
    mj = check_main_json(args.main_json, blob, pc17, inputs)
    pops = {k: T11.make_pop(v) for k, v in inputs.items()}
    with open(os.path.join(ROOT, T11_FILES["secondary"][0]), encoding="utf-8") as f:
        t11_ref = json.load(f)["C1"]
    with open(os.path.join(ROOT, T11_FILES["e10"][0]), encoding="utf-8") as f:
        e10 = json.load(f)

    def fn():
        meta = meta_block("secondary", args, pc17, pc15, head, blob, inputs, extra=dict(main_json=_rel(args.main_json), main_json_sha256=sha256_file(args.main_json)))
        return stage_secondary(pops, inputs, mj, meta, t11_ref, e10, R_SEC, F3_B_OUTER, F3_R_INNER), "t16_secondary"
    registered("secondary", args, dict(git_head=head, prereg_commit=pc17, script_blob=blob), fn)


# --------------------------------------------------------------------------- #
# 合成与自检
# --------------------------------------------------------------------------- #
def synth_inputs16(seed=0):
    """用真实索引的 pair_id / 场景 / j / s 生成 9 份合成输入。数字不入论文。"""
    _meta, rows = IDX.load_index()
    pair_ids = [r["pair_id"] for r in rows]
    scene_names = sorted({r["prefix"] for r in rows})
    sc_of = {p: i for i, p in enumerate(scene_names)}
    scene = np.array([sc_of[r["prefix"]] for r in rows])
    train = np.array([r["official_split"] == "train" for r in rows])
    scene_train = np.array([next(r["official_split"] for r in rows if r["prefix"] == p) == "train" for p in scene_names])
    s_h = np.array([r["s"] for r in rows])
    j = np.array([r["j"] for r in rows])
    out = {}
    keys = [(m, c) for m in MATCHERS for c in CONDS]
    for i, (m, c) in enumerate(keys):
        rng = np.random.default_rng(seed * 100 + i)
        u = rng.normal(0, 1.2, N_SCENES)[scene]
        diff = {"xmod": 1.0, "same": 0.0, "irir": 0.5}[c]
        conf = np.clip(1 / (1 + np.exp(-(1.0 - 0.8 * diff - 0.5 * u + rng.normal(0, 0.7, len(rows))))), 0.02, 0.98)
        err = np.exp(rng.normal(0.2 + 1.0 * diff + 0.6 * u - 1.5 * (conf - 0.5) * 2, 0.8))
        err = np.where(rng.uniform(size=len(rows)) < 0.02, np.inf, err)
        n_match = rng.integers(100, 400, len(rows))
        hn, hc, hc5 = [], [], []
        for k in range(len(rows)):
            cm = rng.beta(conf[k] * 8 + 0.5, (1 - conf[k]) * 8 + 0.5, n_match[k])
            b = np.clip((cm * 50).astype(int), 0, 49)
            n_b = np.bincount(b, minlength=50)
            p_ok = np.clip(0.2 + 0.7 * (np.arange(50) + 0.5) / 50 - 0.25 * diff, 0.02, 0.98)
            c3 = rng.binomial(n_b, p_ok)
            c5 = np.minimum(n_b, c3 + rng.binomial(n_b - c3, 0.3))
            hn.append(";".join(map(str, n_b)))
            hc.append(";".join(map(str, c3)))
            hc5.append(";".join(map(str, c5)))
        raw = dict(pair_id=np.array(pair_ids, dtype=object), seq_id=np.array([r["prefix"] for r in rows], dtype=object),
                   viol=(~(err <= TAU)).astype(float), kind=np.array([c] * len(rows), dtype=object),
                   hist_n=np.array(hn, dtype=object), hist_c=np.array(hc, dtype=object), hist_c5=np.array(hc5, dtype=object))
        out[(m, c)] = dict(run_id=f"SYNTHETIC/{m}/{c}", sha="", pair_ids=pair_ids, scene=scene, conf=conf,
                           inl=np.clip(conf + rng.normal(0, 0.1, len(rows)), 0, 1), logn=np.log(n_match), err=err, n_matches=n_match.astype(float),
                           s_h=s_h, j=j, train=train, scene_names=scene_names, scene_train=scene_train, raw=raw)
    return out


def run_synthetic(args):
    import warnings
    warnings.filterwarnings("ignore")
    args.synthetic = True
    R = args.R or 12
    inputs = synth_inputs16(0)
    pops = {k: T11.make_pop(v) for k, v in inputs.items()}
    meta = meta_block("main", args, "SYNTHETIC", "SYNTHETIC", "SYNTHETIC", "SYNTHETIC", inputs)
    res = stage_main(pops, inputs, meta, R)
    mj = json.loads(json.dumps(res, default=jdefault))
    e10 = dict(per_scene={p: dict(median_magnitude=float(2 + i % 7)) for i, p in enumerate(inputs[("minima_lightglue", "xmod")]["scene_names"])})
    res2 = stage_secondary(pops, inputs, mj, dict(meta, stage="secondary"), None, e10, R, 4, 5)
    for name, obj in (("main", res), ("secondary", res2)):
        p = os.path.join(_tables_dir(), f"t16_{name}_SYNTHETIC_{_ts()}.json")
        dump_json(obj, p)
        print(f"[合成] 写入 {_rel(p)}")
    print("合成走通完成：输出带 _SYNTHETIC，仅用于检查代码，不得进入论文。")


def selftest():
    import warnings
    warnings.filterwarnings("ignore")
    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        print(("  通过  " if cond else "  失败  ") + name + (f"  [{detail}]" if (detail and not cond) else ""))
        ok_all &= bool(cond)

    print("T16 分析脚本自检")
    rng = np.random.default_rng(3)
    # 1 结局映射
    jj = lambda f, g: dict(feasible=f, g2_clause1=g, L1=True, L2=True, L2b=False, L3=True)  # noqa: E731
    check("结局：F 不成立 → O3；F 成立且达标 → O1；F 成立未达标 → O2", outcome_o(jj(False, False)) == "O3" and outcome_o(jj(True, True)) == "O1"
          and outcome_o(jj(True, False)) == "O2" and failing_criteria(jj(True, False)) == ["L2b"])
    check("irir 结局：≤ 0.05 → I1；≥ 0.50 → I2；其间 → I3（边界取闭区间）", outcome_i(0.05) == "I1" and outcome_i(0.0) == "I1" and outcome_i(0.5) == "I2"
          and outcome_i(0.2) == "I3" and outcome_i(float("nan")) == "undefined")
    # 2 共用抽样矩阵：与 compare_to_clean 逐位相同；恒等式
    n_rows = 26 * 12
    scene = np.repeat(np.arange(26), 12)
    names = np.array([f"{i:02d}" for i in range(26)], dtype=object)

    def mk_hist(p, off):
        hn, hc, hc5 = [], [], []
        for _ in range(n_rows):
            n_b = rng.integers(0, 15, 50)
            c3 = rng.binomial(n_b, np.clip(p + off, 0.02, 0.98))
            hn.append(";".join(map(str, n_b)))
            hc.append(";".join(map(str, c3)))
            hc5.append(";".join(map(str, np.minimum(n_b, c3 + 1))))
        return np.array(hn, dtype=object), np.array(hc, dtype=object), np.array(hc5, dtype=object)
    H = {c: mk_hist(np.linspace(0.1, 0.9, 50), off) for c, off in (("xmod", -0.3), ("same", 0.0), ("irir", -0.1))}
    seq = names[scene]
    pid = np.array([f"p{i}" for i in range(n_rows)], dtype=object)
    ref = V1.compare_to_clean(dict(pair_id=pid, seq_id=seq, viol=np.zeros(n_rows), hist_n=H["same"][0], hist_c=H["same"][1]),
                              dict(pair_id=pid, seq_id=seq, viol=np.zeros(n_rows), hist_n=H["xmod"][0], hist_c=H["xmod"][1]), B=80, seed=C1_SEED, kind=None)
    sums = {}
    for c, (a, b, _c5) in H.items():
        hn, hc = T11._parse_hist(a), T11._parse_hist(b)
        sums[c] = (np.stack([hn[scene == i].sum(0) for i in range(26)]), np.stack([hc[scene == i].sum(0) for i in range(26)]))
    pick = shared_matrix(80, 26, C1_SEED)
    mine = diff_on_matrix(sums["xmod"], sums["same"], pick)
    check("共用抽样矩阵：xmod − same 与 V1.compare_to_clean 的 delta、CI 下界、上界、有效重复数逐位相同",
          mine["delta"] == ref["delta_ece_w10"] and mine["ci_lower"] == ref["ci_lower"] and mine["ci_upper"] == ref["ci_upper"] and mine["n_valid"] == ref["n_valid_replicates"],
          f"{mine} vs {ref}")
    d_xs, d_is, d_xi = (diff_on_matrix(sums[a], sums[b], pick) for a, b in DIFFS)
    check("恒等式：点估计 xmod − same = (irir − same) + (xmod − irir)，bootstrap 均值同理（1e-12）",
          abs(d_xs["delta"] - (d_is["delta"] + d_xi["delta"])) < 1e-12 and abs(d_xs["boot_mean"] - (d_is["boot_mean"] + d_xi["boot_mean"])) < 1e-12)
    pick2 = shared_matrix(80, 26, C1_SEED)
    check("抽样矩阵由种子完全确定；与 cluster_bootstrap_diff 的取数顺序相同（B × 26）", np.array_equal(pick, pick2) and pick.shape == (80, 26))
    # 3 Spearman
    from scipy.stats import spearmanr
    x = rng.normal(size=26)
    y = x + rng.normal(size=26)
    x[3] = x[4]
    check("Spearman：并列取平均秩，与 scipy 一致", abs(spearman(x, y) - spearmanr(x, y).correlation) < 1e-12)
    check("Spearman：常量向量 → NA；点估计为 NA 时 applicable = False", np.isnan(spearman(np.zeros(26), y)) and not spearman_boot(np.zeros(26), y, B=20)["applicable"])
    sb = spearman_boot(np.r_[np.zeros(20), np.arange(6.0)], np.arange(26.0), B=200)
    check("Spearman bootstrap：某次重抽样中向量为常数时记 NA 并计数，区间只用非 NA", sb["n_na"] + sb["n_valid"] == 200 and sb["n_na"] > 0 and sb["ci"] is not None, str(sb))
    # 4 M3
    a = dict(err=np.array([1.0, 2.0, np.inf, 4.0, 5.0]), n_matches=np.array([10, 20, 30, 40, 50.0]))
    b = dict(err=np.array([1.5, 2.0, 3.0, np.inf, 9.0]), n_matches=np.array([5, 5, 5, 5, 5.0]))
    r = paired_same_irir(a, b)
    check("M3：同时有限的行逐行配对，inf 单独计数，匹配数中位数", r["n_pairs"] == 3 and r["n_inf_same"] == 1 and r["n_inf_irir"] == 1
          and r["diff_irir_minus_same"]["median"] == 0.5 and r["n_matches_median"] == dict(same=30.0, irir=5.0))
    # 5 判据：T11 的 judge 在 α* = 0.20 下的 min_kept
    check("α* = 0.20 与 α = 0.10 的 min_kept 不同（M2：表头要写明）", default_min_kept(ALPHA_STAR, DELTA) != default_min_kept(ALPHA_SENS, DELTA))
    check("运行组常量：5 个新组 + T11 的 4 组 = 9 个输入", len(M16.RUNS) + len(T11_RUNS) == 9 and set(T11_RUNS) <= {(m, c) for m in MATCHERS for c in CONDS})
    # 6 T11 的 4 份已有输入：加载器与 sha 前缀（读 T11 已用过的 pairs.csv，只为复现 T11 已发表的数）
    meta_i, rows = IDX.load_index()
    idx_sha = IDX.index_sha256()
    scene_names = sorted({r_["prefix"] for r_ in rows})
    sc_of = {p: i for i, p in enumerate(scene_names)}
    sc_train = np.array([next(r_["official_split"] for r_ in rows if r_["prefix"] == p) == "train" for p in scene_names])
    pc15 = _git("log", "-1", "--format=%H", "--", T11.PREREG).stdout.strip()
    real = {}
    try:
        for key, (rid0, pref) in T11_RUNS.items():
            rid, sha, d = load_one(rid0, key[0], key[1], "modality", rows, idx_sha, pc15, _blob(T11.MATCH_SCRIPT), sha_prefix=pref)
            real[key] = assemble16(key, rid, sha, d, rows, sc_of, scene_names, sc_train)
        check("T11 的 4 份 pairs.csv：manifest、sha256 前 16 位（06 §18.1）、行数、pair_id 与索引一致，含 n_matches 列", len(real) == 4)
    except SystemExit as e:
        check("T11 的 4 份 pairs.csv 加载", False, str(e)[:300])
    if len(real) == 4:
        with open(os.path.join(ROOT, T11_FILES["main"][0]), encoding="utf-8") as f:
            mj11 = json.load(f)
        with open(os.path.join(ROOT, T11_FILES["secondary"][0]), encoding="utf-8") as f:
            sec11 = json.load(f)
        for m in T11_MATCHERS:
            pop = T11.make_pop(real[(m, "xmod")])
            c = T11.run_cell11(pop, alpha=ALPHA_STAR, R=R_MAIN, scores=("S0",), tag=f"selftest/{m}", verbose=False)
            ref = mj11["cells"][f"{m}/xmod"]["S0"]
            eq = lambda a, b: bool(np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True))  # noqa: E731
            same = all(eq(c["S0"][k][f], ref[k][f]) for k in ("cp", "cpg", "cb", "all", "fix0.1", "vt0", "topk0.2") for f in ("sat", "abst", "cov", "U", "R_mean"))
            same &= eq(c["S0"]["delta_sat_cb_vs"]["cp"]["mean"], ref["delta_sat_cb_vs"]["cp"]["mean"])
            check(f"复现 T11：{m} xmod 的主表（α* = 0.20，R = 1000）与 T11 主结果逐项相同", bool(same))
        inp9 = {(m, c): real[(m, c)] for m in T11_MATCHERS for c in ("xmod", "same")}
        pick_all = shared_matrix(C1_B, N_SCENES, C1_SEED)
        okc = True
        for m in T11_MATCHERS:
            s_x, s_s = parse_hist_by_scene(inp9[(m, "xmod")]), parse_hist_by_scene(inp9[(m, "same")])
            for tag, ci, key in (("3px", 1, "main_3px"), ("5px", 2, "sensitivity_5px")):
                r = diff_on_matrix((s_x[0], s_x[ci]), (s_s[0], s_s[ci]), pick_all)
                t = sec11["C1"][m][key]
                okc &= (r["delta"] == t["delta_ece_w10"] and r["ci_lower"] == t["ci_lower"] and r["ci_upper"] == t["ci_upper"] and r["n_valid"] == t["n_valid_replicates"])
        check("M4 第 2 条：共用抽样矩阵重算的 lightglue、tiny-RoMa 的 xmod − same（3 px 与 5 px）与 T11 存储的全精度值逐位相同", bool(okc))
    # 7 登记
    import tempfile
    global ATTEMPTS
    old_att, old_td = ATTEMPTS, _tables_dir
    with tempfile.TemporaryDirectory() as td:
        ATTEMPTS = os.path.join(td, "t16_attempts.jsonl")
        globals()["_tables_dir"] = lambda: td
        ns = argparse.Namespace(technical_rerun=None)
        pth = registered("selftest", ns, dict(x=1), lambda: (dict(meta=dict(stage="x")), "t16_selftest"))
        side_ok = open(pth + ".sha256", encoding="utf-8").read().split()[0] == sha256_file(pth)
        time.sleep(1.1)
        try:
            registered("selftest", ns, dict(x=1), lambda: (dict(meta={}), "t16_selftest"))
            twice = False
        except SystemExit:
            twice = True
        check("分析阶段登记：写出旁注 sha256；同一阶段第二次运行被拒绝", side_ok and twice)
        ATTEMPTS = old_att
        globals()["_tables_dir"] = old_td
    print("\n" + ("自检全部通过" if ok_all else "自检有失败项"))
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="只做守卫与输入检查，不算任何指标")
    ap.add_argument("--stage", choices=("main", "secondary"))
    ap.add_argument("--run", nargs=3, action="append", metavar=("MATCHER", "CONDITION", "RUN_ID"))
    ap.add_argument("--main-json", default=None)
    ap.add_argument("--R", type=int, default=None, help="只用于 --synthetic")
    ap.add_argument("--technical-rerun", default=None)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.synthetic:
        run_synthetic(args)
        return
    if args.R is not None:
        raise SystemExit("正式阶段不接受 --R：R 由预注册固定")
    check_no_void(args.main_json)
    if args.check_only:
        pc17, pc15, head, blob, inputs = _load_real(args)
        print(f"守卫与输入检查通过：`17`（提交 {pc17[:8]}）与 `15`（{pc15[:8]}）、全部脚本已提交且未改；9 份输入各 2080 行并与索引一致；HEAD {head[:8]}；本脚本 blob {blob[:8]}")
        return
    if not args.stage:
        ap.error("需要 --stage、--selftest 或 --synthetic")
    {"main": real_main, "secondary": real_secondary}[args.stage](args)


if __name__ == "__main__":
    main()
