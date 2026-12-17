# -*- coding: utf-8 -*-
"""T7：场景感知选择性拒答的预演（只用 HPatches 校准集）。

**判据、参数、分析顺序全部以预注册为准，本脚本只实现，不决定**：
    evaluation protocol + 「V1 细则」，冲突处以 V1 为准）

设计一句话：把 58 个校准场景当作一个有限总体 P_m（每场景 5 对、每对取 c 个条件，m = 5c）。
每次重抽样有放回抽 29 个场景作阈值集 T（再抽 15 个作 S1 拟合集 F），分别用四种方法选阈值，
然后在整个总体上精确计算 R(q̂)。四种方法（V1-1）：
    CP     按对 CP，候选资格 = 接受数 ≥ min_kept
    CP_g   按对 CP，候选资格 = 接受数 ≥ min_kept 且接受集覆盖 ≥ 15 个簇（与 CB 只差上界）
    CB     场景 bootstrap 上界，候选资格同 CP_g（本方法）
    CB_old 场景 bootstrap 上界，现库语义（不足 15 个簇的候选上界记 1），只作描述

阶段：
    --selftest     不读真实数据：库等价性、X 评审的反例、分解与可行性规则的单元检查
    --check-only   只做输入守卫并打印总体规模，不选任何阈值
    --stage main   先 pilot（独立种子：可行性规则 + 评分选择），再主批次（P1–P4 机械结果）
    --stage d      D1–D8 描述性分析（须给 --after-main 指向已完成的主分析 json）
    --synthetic    用合成总体走通同一管道（输出文件名带 _SYNTHETIC，不得入论文）

用法（在  下）：
    PYTHONIOENCODING=utf-8 python scripts/run_t7.py --selftest
    PYTHONIOENCODING=utf-8 python scripts/run_t7.py --check-only
    PYTHONIOENCODING=utf-8 python scripts/run_t7.py --stage main
    PYTHONIOENCODING=utf-8 python scripts/run_t7.py --stage d --after-main results/tables/t7_<时间>.json

实现细节（预注册没有规定、由本脚本固定的，已写入输出 json 的 meta）：
    * 第 r 次重抽样的种子 = seed0 + r（主批次 seed0 = 20261120，pilot 为 +10 000 000）；
      用 SeedSequence 派生独立子流：场景抽取、S0 与 S1 各一个 bootstrap 流、D8 取行一个流。
      所有匹配器 / m / 方法共用同一组场景抽取（配对）。
    * 每对的条件排序 = 按 sha256(f"42|{pair_id}|{条件名}") 升序，取前 c 个（c 增大时子集嵌套）。
    * 簇编号 = 抽取序号（同一场景被抽中两次算两个簇）。
    * S1 拟合标签与当次 τ 相同；拟合时抛出任何异常都记为失败并按类型计数；收敛警告单独计数。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REPO = os.path.normpath(os.path.join(ROOT, ".."))
sys.path.insert(0, ROOT)

from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from d2r.analysis.v2prime import LogisticScore, load_pairs_csv  # noqa: E402
from d2r.calibration.cluster import (  # noqa: E402
    cluster_bootstrap_upper,
    cp_upper,
    estimate_deff,
    select_threshold_cluster_boot,
    select_threshold_cp,
)
from d2r.calibration.split_conformal import default_min_kept  # noqa: E402
from d2r.metrics.auroc import auroc  # noqa: E402

PREREG = "evaluation protocol"
ME = "scripts/run_t7.py"
LIB_DIRS = ["d2r/calibration", "d2r/analysis"]
SPLIT_FILE = os.path.join(ROOT, "data", "index", "splits", "hpatches_seed42.json")

MATCHERS = ["lightglue_superpoint", "tiny_roma"]
GRID = np.linspace(0.0, 1.0, 1001)
ALPHA, DELTA, TAU = 0.10, 0.10, 3.0
ALPHA_FALLBACK = 0.20
SEED0 = 20261120
SEED_PILOT = SEED0 + 10_000_000      # V1-4：pilot 批次的种子与主批次不重叠
SEL_SEED = 42                        # 条件子集的确定性排序种子
B_BOOT = 400
N_T, N_F = 29, 15
R_MAIN, R_PILOT, R_D = 1000, 500, 500
S1_COLS = ("conf_mean", "inlier_ratio", "log_n")
M_MAIN = 80
MIN_SCENES = 15
N_SCENES, N_PAIRS_PER_SCENE, N_PAIRS = 58, 5, 290
METHODS = ("cp", "cpg", "cb", "cbold")
PAIRS = {"cb_vs_cp": ("cb", "cp"), "cb_vs_cpg": ("cb", "cpg"),
         "cb_vs_cbold": ("cb", "cbold"), "cpg_vs_cp": ("cpg", "cp")}
ALL_D = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"]

# 预注册 §2.1：06 §4「修复后重跑」两张表的 32 组单条件运行（不含 pool17）
RUNS = {
    "lightglue_superpoint": [
        ("clean", "20261118-205115_lightglue_superpoint"),
        ("gaussian_noise:0", "20261118-205210_lightglue_superpoint_gaussian_noise0"),
        ("gaussian_noise:1", "20261118-205324_lightglue_superpoint_gaussian_noise1"),
        ("gaussian_noise:2", "20261118-205437_lightglue_superpoint_gaussian_noise2"),
        ("motion_blur:0", "20261118-205549_lightglue_superpoint_motion_blur0"),
        ("motion_blur:1", "20261118-205642_lightglue_superpoint_motion_blur1"),
        ("motion_blur:2", "20261118-205745_lightglue_superpoint_motion_blur2"),
        ("low_light:0", "20261118-205847_lightglue_superpoint_low_light0"),
        ("low_light:1", "20261118-210001_lightglue_superpoint_low_light1"),
        ("low_light:2", "20261118-210116_lightglue_superpoint_low_light2"),
        ("jpeg:0", "20261118-210230_lightglue_superpoint_jpeg0"),
        ("jpeg:1", "20261118-210329_lightglue_superpoint_jpeg1"),
        ("jpeg:2", "20261118-210428_lightglue_superpoint_jpeg2"),
        ("low_resolution:0", "20261118-210528_lightglue_superpoint_low_resolution0"),
        ("low_resolution:1", "20261118-210621_lightglue_superpoint_low_resolution1"),
        ("low_resolution:2", "20261118-210715_lightglue_superpoint_low_resolution2"),
    ],
    "tiny_roma": [
        ("clean", "20261118-210916_tiny_roma"),
        ("gaussian_noise:0", "20261118-211013_tiny_roma_gaussian_noise0"),
        ("gaussian_noise:1", "20261119-104705_tiny_roma_gaussian_noise1"),
        ("gaussian_noise:2", "20261119-104840_tiny_roma_gaussian_noise2"),
        ("motion_blur:0", "20261119-105020_tiny_roma_motion_blur0"),
        ("motion_blur:1", "20261118-211157_tiny_roma_motion_blur1"),
        ("motion_blur:2", "20261118-211301_tiny_roma_motion_blur2"),
        ("low_light:0", "20261118-211408_tiny_roma_low_light0"),
        ("low_light:1", "20261118-211527_tiny_roma_low_light1"),
        ("low_light:2", "20261118-211645_tiny_roma_low_light2"),
        ("jpeg:0", "20261118-211804_tiny_roma_jpeg0"),
        ("jpeg:1", "20261118-211910_tiny_roma_jpeg1"),
        ("jpeg:2", "20261118-212011_tiny_roma_jpeg2"),
        ("low_resolution:0", "20261118-212111_tiny_roma_low_resolution0"),
        ("low_resolution:1", "20261118-212207_tiny_roma_low_resolution1"),
        ("low_resolution:2", "20261118-212304_tiny_roma_low_resolution2"),
    ],
}
CONDS = [c for c, _ in RUNS["lightglue_superpoint"]]
K = len(CONDS)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# 守卫（预注册 §9、V1-10）
# --------------------------------------------------------------------------- #
def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def guard_prereg(require_script_committed=True):
    """预注册已提交且未改动；校准与分析库未改动；（正式运行时）本脚本已提交。返回 (预注册 commit, 当前 HEAD, 脚本 blob)。"""
    r = _git("log", "-1", "--format=%H", "--", PREREG)
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit(f"守卫失败：预注册 {PREREG} 尚未提交，拒绝运行")
    if _git("diff", "--quiet", "HEAD", "--", PREREG).returncode != 0:
        raise SystemExit(f"守卫失败：预注册 {PREREG} 相对 HEAD 有未提交的改动，拒绝运行")
    for d in LIB_DIRS:
        if _git("diff", "--quiet", "HEAD", "--", d).returncode != 0:
            raise SystemExit(f"守卫失败：{d} 相对 HEAD 有未提交的改动（预注册 §9：不改现有函数），拒绝运行")
    blob = None
    if require_script_committed:
        if not _git("log", "-1", "--format=%H", "--", ME).stdout.strip() or _git("diff", "--quiet", "HEAD", "--", ME).returncode != 0:
            raise SystemExit("守卫失败：run_t7.py 未提交或相对 HEAD 有改动；先提交脚本再运行，结果才能溯源到确定的代码")
        blob = _git("rev-parse", f"HEAD:{ME}").stdout.strip()
    head = _git("rev-parse", "HEAD").stdout.strip()
    return r.stdout.strip(), head, blob


def lib_trees():
    """被依赖库目录在 HEAD 的 tree hash（V1c-6：D 阶段与主分析必须一致）。"""
    return {d: _git("rev-parse", f"HEAD:{d}").stdout.strip() for d in LIB_DIRS}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# 输入与总体
# --------------------------------------------------------------------------- #
def load_inputs(matcher):
    """读 16 个条件的 pairs.csv，做守卫（行数、split、条件、pair_id、seq_id/kind 跨条件一致、划分指纹）。"""
    base_pairs = None
    arr = {k: np.full((N_PAIRS, K), np.nan) for k in ("conf", "inl", "logn", "err")}
    sha = {}
    for j, (cond, rid) in enumerate(RUNS[matcher]):
        path = os.path.join(ROOT, "results", "raw", rid, "pairs.csv")
        if "llvip" in path.lower():
            raise SystemExit(f"守卫失败：输入路径可疑：{path}")
        if not os.path.isfile(path):
            raise SystemExit(f"守卫失败：缺输入 {path}")
        d = load_pairs_csv(path)
        if len(d["pair_id"]) != N_PAIRS:
            raise SystemExit(f"守卫失败：{rid} 行数 {len(d['pair_id'])} != {N_PAIRS}")
        if set(d["split"]) != {"cal"}:
            raise SystemExit(f"守卫失败：{rid} 的 split 含 {sorted(set(d['split']))}，应只有 cal")
        if set(d["condition"]) != {cond}:
            raise SystemExit(f"守卫失败：{rid} 的 condition 为 {sorted(set(d['condition']))}，应为 {cond}")
        if len(set(d["pair_id"])) != N_PAIRS:
            raise SystemExit(f"守卫失败：{rid} 里有重复 pair_id")
        meta_of = {p: (s, k) for p, s, k in zip(d["pair_id"], d["seq_id"], d["kind"])}
        if base_pairs is None:
            base_pairs = list(d["pair_id"])
            base_meta = meta_of
            seq = list(d["seq_id"])
            kind = list(d["kind"])
            idx_of = {p: i for i, p in enumerate(base_pairs)}
        else:
            if set(d["pair_id"]) != set(base_pairs):
                raise SystemExit(f"守卫失败：{rid} 的 pair_id 集合与 {RUNS[matcher][0][1]} 不一致")
            if meta_of != base_meta:
                raise SystemExit(f"守卫失败：{rid} 的 (seq_id, kind) 与 clean 条件不一致")
        order = np.array([idx_of[p] for p in d["pair_id"]])
        arr["conf"][order, j] = d["f_conf_mean"]
        arr["inl"][order, j] = d["f_inlier_ratio"]
        arr["logn"][order, j] = d["f_log_n"]
        arr["err"][order, j] = d["error_px"]
        sha[rid] = sha256_file(path)
    scenes = sorted(set(seq))
    if len(scenes) != N_SCENES:
        raise SystemExit(f"守卫失败：场景数 {len(scenes)} != {N_SCENES}")
    kinds_per_scene = {}
    for s_, k_ in zip(seq, kind):
        kinds_per_scene.setdefault(s_, set()).add(k_)
    if any(len(v) != 1 for v in kinds_per_scene.values()):
        raise SystemExit("守卫失败：某个场景的 kind 不唯一")
    with open(SPLIT_FILE, encoding="utf-8") as f:
        cal_expected = sorted(json.load(f)["cal"])
    if scenes != cal_expected:
        raise SystemExit("守卫失败：输入的 58 个 seq_id 与 hpatches_seed42.json 的校准集不一致")
    scene_of_pair = np.array([scenes.index(s) for s in seq])
    cnt = np.bincount(scene_of_pair, minlength=N_SCENES)
    if not np.all(cnt == N_PAIRS_PER_SCENE):
        raise SystemExit(f"守卫失败：每场景应各 {N_PAIRS_PER_SCENE} 对，实际 {sorted(set(cnt.tolist()))}")
    kind_of_scene = np.array([kind[seq.index(s)] for s in scenes])
    return dict(pair_ids=base_pairs, scene_of_pair=scene_of_pair, scenes=scenes,
                kind_of_scene=kind_of_scene, sha=sha, **arr)


def check_cross_matcher(inputs):
    a, b = (inputs[m] for m in MATCHERS)
    ma = {p: (a["scenes"][s], k) for p, s, k in zip(a["pair_ids"], a["scene_of_pair"], a["kind_of_scene"][a["scene_of_pair"]])}
    mb = {p: (b["scenes"][s], k) for p, s, k in zip(b["pair_ids"], b["scene_of_pair"], b["kind_of_scene"][b["scene_of_pair"]])}
    if ma != mb:
        raise SystemExit("守卫失败：两个匹配器的 pair_id → (seq_id, kind) 映射不一致")


def synthetic_inputs(seed=0, sigma=2.0):
    """管道自检用的合成总体：评分 s~U(0,1)，场景效应 u~N(0,σ²)，P(viol)=sigmoid(logit(s³)+u)。"""
    rng = np.random.default_rng(seed)
    scene_of_pair = np.repeat(np.arange(N_SCENES), N_PAIRS_PER_SCENE)
    u = rng.normal(0, sigma, N_SCENES)[scene_of_pair][:, None]
    s = rng.uniform(0.001, 0.999, (N_PAIRS, K))
    p = 1.0 / (1.0 + np.exp(-(np.log(s**3 / (1 - s**3)) + u)))
    viol = rng.uniform(size=(N_PAIRS, K)) < p
    kind_of_scene = np.array(["illumination"] * 28 + ["viewpoint"] * 30)
    return dict(
        pair_ids=[f"syn/{i}" for i in range(N_PAIRS)], scene_of_pair=scene_of_pair,
        scenes=[f"s{i}" for i in range(N_SCENES)], kind_of_scene=kind_of_scene, sha={},
        conf=1.0 - s, inl=np.clip(1.0 - s + rng.normal(0, 0.1, s.shape), 0, 1),
        logn=np.log1p(rng.uniform(50, 2000, s.shape)), err=np.where(viol, 12.0, 1.0),
    )


class Pop:
    pass


def build_pop(inp, c):
    """有限总体 P_m：每对取 c 个条件（按 sha256 排序的前 c 个），m = 5c。"""
    if "cond_order" not in inp:
        inp["cond_order"] = np.array([
            sorted(range(K), key=lambda j, pid=pid: hashlib.sha256(
                f"{SEL_SEED}|{pid}|{CONDS[j]}".encode("utf-8")).hexdigest())
            for pid in inp["pair_ids"]
        ])
    sel = inp["cond_order"][:, :c]
    pair_idx = np.repeat(np.arange(N_PAIRS), c)
    cond_idx = sel.ravel()
    p = Pop()
    p.m = N_PAIRS_PER_SCENE * c
    p.c = c
    p.conf = inp["conf"][pair_idx, cond_idx]
    p.inl = inp["inl"][pair_idx, cond_idx]
    p.logn = inp["logn"][pair_idx, cond_idx]
    p.error = inp["err"][pair_idx, cond_idx]
    p.cond = cond_idx
    p.scene = inp["scene_of_pair"][pair_idx]
    p.kind_of_scene = inp["kind_of_scene"]
    p.n_scenes = N_SCENES
    p.scene_rows = [np.nonzero(p.scene == s)[0] for s in range(N_SCENES)]
    p.feats = {"f_conf_mean": p.conf, "f_inlier_ratio": p.inl, "f_log_n": p.logn}
    p.n = len(p.error)
    return p


def restrict_pop(pop, scene_ids):
    """V1-7：只保留给定场景的行，特征、标签、行索引、分母全部随之切换。"""
    ids = np.asarray(scene_ids)
    remap = {int(s): i for i, s in enumerate(ids)}
    rows = np.concatenate([pop.scene_rows[int(s)] for s in ids])
    q = Pop()
    q.m, q.c = pop.m, pop.c
    for a in ("conf", "inl", "logn", "error", "cond"):
        setattr(q, a, getattr(pop, a)[rows])
    q.scene = np.array([remap[int(s)] for s in pop.scene[rows]])
    q.kind_of_scene = pop.kind_of_scene[ids]
    q.n_scenes = len(ids)
    q.scene_rows = [np.nonzero(q.scene == i)[0] for i in range(len(ids))]
    q.feats = {"f_conf_mean": q.conf, "f_inlier_ratio": q.inl, "f_log_n": q.logn}
    q.n = len(rows)
    return q


# --------------------------------------------------------------------------- #
# 阈值选择：四种方法共用一个固定序列（V1-1）
# --------------------------------------------------------------------------- #
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def seq_masked(upper, mask, alpha, grid=GRID):
    """固定序列：候选 = mask 为真的网格点（由严到宽）；首个「上界 > α」之前一个即为阈值。

    返回 (q 或 None, 原因)；原因：ok / no_candidate / first_candidate_failed。
    """
    cand = np.nonzero(mask)[0]
    if cand.size == 0:
        return None, "no_candidate"
    bad = cand[upper[cand] > alpha]
    if bad.size == 0:
        return float(grid[cand[-1]]), "ok"
    pos = int(np.searchsorted(cand, bad[0])) - 1
    if pos < 0:
        return None, "first_candidate_failed"
    return float(grid[cand[pos]]), "ok"


def min_kept_zero(alpha, delta):
    """零违约时按对 CP 上界 ≤ α 所需的最小接受数（D8 用，α=δ=0.1 时为 22）。"""
    for k in range(1, 5000):
        if cp_upper(np.array([0.0]), np.array([float(k)]), delta)[0] <= alpha:
            return k
    raise RuntimeError("min_kept_zero 未找到")


def select_all(sT, vT, cl_T, alpha, delta, min_kept, B, rng, boot=True):
    """返回 ({方法: (q, 原因)}, cmin)。cmin[i] = 第 i 个簇的最小评分（用于数接受集覆盖的簇数）。"""
    sT = np.asarray(sT, dtype=np.float64)
    vT = np.asarray(vT, dtype=np.float64)
    order = np.argsort(sT, kind="stable")
    s_sorted = sT[order]
    cv = np.cumsum(vT[order])
    kept = np.searchsorted(s_sorted, GRID, side="right")
    v = np.where(kept > 0, cv[np.maximum(kept - 1, 0)], 0.0)
    up_cp = cp_upper(v, kept.astype(np.float64), delta)
    m_q = kept >= min_kept
    out = {"cp": seq_masked(up_cp, m_q, alpha)}
    if not boot:
        return out, None
    _, inv = np.unique(np.asarray(cl_T).ravel(), return_inverse=True)
    cmin = np.full(inv.max() + 1, np.inf)
    np.minimum.at(cmin, inv, sT)
    gate = np.searchsorted(np.sort(cmin), GRID, side="right") >= MIN_SCENES
    up_cb = cluster_bootstrap_upper(sT, vT, cl_T, GRID, delta, B=B, rng=rng)
    out["cpg"] = seq_masked(up_cp, m_q & gate, alpha)
    out["cb"] = seq_masked(up_cb, m_q & gate, alpha)
    out["cbold"] = seq_masked(np.where(gate, up_cb, 1.0), m_q, alpha)
    return out, cmin


# --------------------------------------------------------------------------- #
# 评估与汇总
# --------------------------------------------------------------------------- #
def gather(pop, scenes):
    rows = np.concatenate([pop.scene_rows[s] for s in scenes])
    cl = np.repeat(np.arange(len(scenes)), [len(pop.scene_rows[s]) for s in scenes])
    return rows, cl


def oracle_cov(sc, viol, alpha, min_kept):
    """总体上：网格里 {接受数 ≥ min_kept 且 R_P(q) ≤ α} 的点中覆盖率的最大值（预注册 §6）。"""
    order = np.argsort(sc, kind="stable")
    s = sc[order]
    cv = np.cumsum(viol[order])
    kept = np.searchsorted(s, GRID, side="right")
    v = np.where(kept > 0, cv[np.maximum(kept - 1, 0)], 0.0)
    ok = (kept >= min_kept) & (kept > 0) & (v / np.maximum(kept, 1) <= alpha)
    return float(kept[ok].max() / len(sc)) if ok.any() else 0.0


def eval_q(sc, viol, q, alpha):
    """在整个总体上算 q̂ 的真实表现。全拒答：abst=1、cov=0、R=nan、sat=1（弃权计为满足）。"""
    if q is None:
        return dict(abst=1.0, cov=0.0, R=np.nan, sat=1.0, keep=None)
    keep = sc <= q
    k = int(keep.sum())
    if k == 0:
        return dict(abst=1.0, cov=0.0, R=np.nan, sat=1.0, keep=None)
    R = float(viol[keep].mean())
    return dict(abst=0.0, cov=k / len(sc), R=R, sat=float(R <= alpha), keep=keep)


class Acc:
    def __init__(self):
        self.abst, self.cov, self.R, self.sat, self.exceed = [], [], [], [], []
        self.q, self.why, self.ncl, self.nseq = [], [], [], []
        self.ck = np.zeros(K)
        self.cv = np.zeros(K)

    def add(self, e, alpha, pop=None, viol=None, q=None, why="", ncl=np.nan, nseq=np.nan):
        self.abst.append(e["abst"]); self.cov.append(e["cov"]); self.R.append(e["R"]); self.sat.append(e["sat"])
        self.exceed.append(e["R"] - alpha if (not np.isnan(e["R"]) and e["R"] > alpha) else np.nan)
        self.q.append(np.nan if q is None else float(q)); self.why.append(why)
        self.ncl.append(float(ncl)); self.nseq.append(float(nseq))
        if pop is not None and e["keep"] is not None:
            self.ck += np.bincount(pop.cond[e["keep"]], minlength=K)
            self.cv += np.bincount(pop.cond[e["keep"]], weights=viol[e["keep"]], minlength=K)

    def add_nan(self):
        for lst in (self.abst, self.cov, self.R, self.sat, self.exceed, self.q, self.ncl, self.nseq):
            lst.append(np.nan)
        self.why.append("s1_fit_failed")


def _a(x):
    return np.array(x, dtype=float)


def _nanmean(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else np.nan


def summ(acc):
    sat, abst, cov, R = (_a(x) for x in (acc.sat, acc.abst, acc.cov, acc.R))
    ex = _a(acc.exceed)
    ok = ~np.isnan(sat)
    nonabst = ok & (abst == 0)
    n = int(ok.sum())
    se = float(np.std(sat[ok], ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    mu = float(np.mean(sat[ok])) if n else np.nan
    why = {}
    for w, a_ in zip(acc.why, abst):
        if a_ == 1.0:
            why[w] = why.get(w, 0) + 1
    return dict(
        n=n, sat=mu, sat_lo=mu - 1.96 * se if n > 1 else np.nan, sat_hi=mu + 1.96 * se if n > 1 else np.nan,
        abst=float(np.mean(abst[ok])) if n else np.nan,
        cov=float(np.mean(cov[ok])) if n else np.nan,
        sat_nonabst=float(np.mean(sat[nonabst])) if nonabst.any() else np.nan,
        U=float(np.mean(cov[ok] * (nonabst[ok] & (sat[ok] == 1.0)))) if n else np.nan,
        R_mean=float(np.mean(R[nonabst])) if nonabst.any() else np.nan,
        R_p90=float(np.percentile(R[nonabst], 90)) if nonabst.any() else np.nan,
        n_nonabst=int(nonabst.sum()), abst_why=why,
        ncl_mean=_nanmean(_a(acc.ncl)[nonabst]), nseq_mean=_nanmean(_a(acc.nseq)[nonabst]),
        exceed_n=int(np.sum(~np.isnan(ex))),
        exceed_mean=float(np.nanmean(ex)) if np.any(~np.isnan(ex)) else np.nan,
        exceed_p90=float(np.nanpercentile(ex, 90)) if np.any(~np.isnan(ex)) else np.nan,
    )


def paired(a, b):
    """d_r = sat_a − sat_b（a = 新方法）：均值、正态近似 95% 区间（只含蒙特卡洛误差）、V1-3 分解。

    W = 两者都不弃权的轮次；A = 恰有一方弃权的轮次；G_work = Σ_W d / n；G_abst = Σ_A d / n。
    """
    sa, sb, aa, ab = _a(a.sat), _a(b.sat), _a(a.abst), _a(b.abst)
    ok = ~np.isnan(sa) & ~np.isnan(sb)
    d = (sa - sb)[ok]
    n = len(d)
    if n < 2:
        return dict(n=n, mean=np.nan, lo=np.nan, hi=np.nan, G_work=np.nan, G_abst=np.nan)
    mu, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    W = (aa[ok] == 0) & (ab[ok] == 0)
    A = aa[ok] != ab[ok]
    ca, cb = _a(a.cov)[ok], _a(b.cov)[ok]
    return dict(n=n, mean=float(mu), lo=float(mu - 1.96 * se), hi=float(mu + 1.96 * se),
                G_work=float(d[W].sum() / n), G_abst=float(d[A].sum() / n),
                n_work=int(W.sum()), n_one_abst=int(A.sum()), n_both_abst=int(((aa[ok] == 1) & (ab[ok] == 1)).sum()),
                n_only_new_abst=int(((aa[ok] == 1) & (ab[ok] == 0)).sum()),
                n_only_ref_abst=int(((aa[ok] == 0) & (ab[ok] == 1)).sum()),
                n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()),
                abst_diff=float(aa[ok].mean() - ab[ok].mean()),
                cov_ratio=float(ca.mean() / cb.mean()) if cb.mean() > 0 else np.nan)


# --------------------------------------------------------------------------- #
# 核心：一次重抽样的评估
# --------------------------------------------------------------------------- #
def run_cell(pop, *, tau=TAU, alpha=ALPHA, delta=DELTA, n_T=N_T, n_F=N_F, R=R_MAIN, B=B_BOOT,
             allowed=None, seed0=SEED0, detail=False, tag="", variant="std"):
    """variant='std'：四种方法；'d8'：每个抽中的簇随机取一行，只用按对 CP（min_kept = 零违约最小接受数，无场景门槛）。"""
    viol = (~(pop.error <= tau)).astype(np.float64)
    allowed = np.arange(pop.n_scenes) if allowed is None else np.asarray(allowed)
    min_kept = default_min_kept(alpha, delta)
    sel_min_kept = min_kept_zero(alpha, delta) if variant == "d8" else min_kept
    methods = ("cp",) if variant == "d8" else METHODS
    pop_d = dict(pop.feats, viol=viol, error_px=pop.error)
    S0 = 1.0 - pop.conf
    if np.any(np.isnan(S0)):
        raise SystemExit("总体里 conf_mean 含 NaN：预注册没有规定 S0 的缺失处理，停下报告")
    acc = {s: {k: Acc() for k in methods} for s in ("S0", "S1")}
    oracle = {"S0": [], "S1": []}
    auroc_s1, s1_status, s1_msg, dropped = [], [], {}, {}
    s1_fail, conv_warn = 0, 0
    fail_types = {}
    t0 = time.time()
    for r in range(R):
        ss = np.random.SeedSequence(seed0 + r)
        c_sc, c_b0, c_b1, c_row = ss.spawn(4)
        rng = np.random.default_rng(c_sc)
        T_sc = allowed[rng.integers(0, len(allowed), n_T)]
        F_sc = allowed[rng.integers(0, len(allowed), n_F)]
        if variant == "d8":
            rr = np.random.default_rng(c_row)
            rows_T = np.array([pop.scene_rows[s][rr.integers(len(pop.scene_rows[s]))] for s in T_sc])
            cl_T = np.arange(n_T)
        else:
            rows_T, cl_T = gather(pop, T_sc)
        scores = {"S0": S0, "S1": None}
        try:
            rows_F, _ = gather(pop, F_sc)
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                ls = LogisticScore(S1_COLS).fit({k: v[rows_F] for k, v in pop_d.items()}, tau=None)
            cw = any(issubclass(w.category, ConvergenceWarning) for w in wl)
            conv_warn += int(cw)
            for c_ in ls.dropped_:
                dropped[c_] = dropped.get(c_, 0) + 1
            scores["S1"] = sigmoid(ls.score(pop_d))
            s1_status.append(dict(status="ok", dropped=list(ls.dropped_), conv_warn=bool(cw)))
        except Exception as e:  # noqa: BLE001  V1-5：任何异常都记为失败并按类型计数
            msg = str(e)
            key = ("single_class" if "只有一类" in msg else "all_const" if "都是常数" in msg else type(e).__name__)
            fail_types[key] = fail_types.get(key, 0) + 1
            s1_msg.setdefault(key, msg[:200])
            s1_fail += 1
            s1_status.append(dict(status=key, dropped=[], conv_warn=False))
        for name, child in (("S0", c_b0), ("S1", c_b1)):
            sc = scores[name]
            if sc is None:
                for k in methods:
                    acc[name][k].add_nan()
                continue
            sT, vT = sc[rows_T], viol[rows_T]
            out, cmin = select_all(sT, vT, cl_T, alpha, delta, sel_min_kept, B, np.random.default_rng(child),
                                   boot=(variant != "d8"))
            for k in methods:
                q, why = out[k]
                if q is None:
                    ncl, nseq = np.nan, np.nan
                elif cmin is not None:
                    inside = cmin <= q
                    ncl, nseq = int(inside.sum()), len(np.unique(T_sc[inside]))
                else:   # D8：每个抽中的簇只有一行，按被抽中行计
                    inside = sT <= q
                    ncl, nseq = int(inside.sum()), len(np.unique(T_sc[inside]))
                acc[name][k].add(eval_q(sc, viol, q, alpha), alpha, pop if detail else None, viol,
                                 q=q, why=why, ncl=ncl, nseq=nseq)
            oracle[name].append(oracle_cov(sc, viol, alpha, sel_min_kept))
            if name == "S1" and 0 < viol.sum() < len(viol):
                auroc_s1.append(auroc(sc, viol))
        if (r + 1) % 100 == 0:
            log(f"  {tag} rep {r + 1}/{R}  {time.time() - t0:.0f}s")
    out = {"params": dict(tau=tau, alpha=alpha, delta=delta, n_T=n_T, n_F=n_F, R=R, B=B, seed0=seed0,
                          min_kept=min_kept, sel_min_kept=sel_min_kept, variant=variant, m=pop.m, n_rows=pop.n,
                          n_scenes_pop=int(pop.n_scenes), n_scenes_allowed=int(len(allowed)),
                          pop_viol_rate=float(viol.mean())),
           "s1_fail": s1_fail, "s1_fail_types": fail_types, "s1_fail_msg": s1_msg,
           "s1_conv_warn": conv_warn, "s1_dropped_counts": dropped,
           "oracle_cov": {k: (float(np.mean(v)) if v else np.nan) for k, v in oracle.items()},
           "oracle_cov_median": {k: (float(np.median(v)) if v else np.nan) for k, v in oracle.items()},
           "auroc_pop": {"S0": float(auroc(S0, viol)) if 0 < viol.sum() < len(viol) else np.nan,
                         "S1_mean": float(np.mean(auroc_s1)) if auroc_s1 else np.nan}}
    for name in ("S0", "S1"):
        out[name] = {k: summ(acc[name][k]) for k in methods}
        if variant != "d8":
            out[name]["delta_sat"] = {pn: paired(acc[name][a_], acc[name][b_]) for pn, (a_, b_) in PAIRS.items()}
        if detail:
            out[name]["per_cond"] = {
                key: {c: dict(kept=float(acc[name][key].ck[j]), viol=float(acc[name][key].cv[j]),
                              viol_rate=float(acc[name][key].cv[j] / acc[name][key].ck[j])
                              if acc[name][key].ck[j] > 0 else None)
                      for j, c in enumerate(CONDS)} for key in methods}
    if True:   # V1c-1：所有格子都写逐轮记录
        out["per_rep"] = {"s1_status": s1_status}
        for name in ("S0", "S1"):
            out["per_rep"][name] = {k: dict(q=acc[name][k].q, why=acc[name][k].why, sat=acc[name][k].sat,
                                            cov=acc[name][k].cov, abst=acc[name][k].abst,
                                            ncl=acc[name][k].ncl, nseq=acc[name][k].nseq) for k in methods}
    return out


# --------------------------------------------------------------------------- #
# D3：不放回交叉验证（预注册 §8）
# --------------------------------------------------------------------------- #
def e_flags(q, e):
    """V1c-4：(阈值弃权, E 为空)。q 为 None 是阈值弃权；q 有值但 E 中没有被接受的行是 E 为空。"""
    return (1.0 if q is None else 0.0), (1.0 if (q is not None and e["keep"] is None) else 0.0)


def cv_cell(pop, *, tau=TAU, alpha=ALPHA, delta=DELTA, R=200, B=B_BOOT, seed0=SEED0, tag=""):
    viol = (~(pop.error <= tau)).astype(np.float64)
    min_kept = default_min_kept(alpha, delta)
    pop_d = dict(pop.feats, viol=viol, error_px=pop.error)
    ill = np.nonzero(pop.kind_of_scene == "illumination")[0]
    vw = np.nonzero(pop.kind_of_scene == "viewpoint")[0]
    sizes = {"illumination": (7, 12, 9), "viewpoint": (7, 12, 11)}
    S0 = 1.0 - pop.conf
    methods = METHODS
    res = {s: {k: {"thr_abst": [], "empty_E": [], "abst": [], "cov": [], "R": [], "sat": [], "q": []} for k in methods}
           for s in ("S0", "S1")}
    s1_fail = 0
    for r in range(R):
        ss = np.random.SeedSequence(seed0 + 777000 + r)
        c_sc, c_b0, c_b1, _ = ss.spawn(4)
        rng = np.random.default_rng(c_sc)
        F_l, T_l, E_l = [], [], []
        for grp, kd in ((ill, "illumination"), (vw, "viewpoint")):
            perm = rng.permutation(grp)
            nf, nt, ne = sizes[kd]
            F_l += perm[:nf].tolist(); T_l += perm[nf:nf + nt].tolist(); E_l += perm[nf + nt:nf + nt + ne].tolist()
        rows_T, cl_T = gather(pop, T_l)
        rows_E, _ = gather(pop, E_l)
        scores = {"S0": S0, "S1": None}
        try:
            rows_F, _ = gather(pop, F_l)
            ls = LogisticScore(S1_COLS).fit({k: v[rows_F] for k, v in pop_d.items()}, tau=None)
            scores["S1"] = sigmoid(ls.score(pop_d))
        except Exception:  # noqa: BLE001
            s1_fail += 1
        for name, child in (("S0", c_b0), ("S1", c_b1)):
            sc = scores[name]
            if sc is None:
                for k in methods:
                    for f in res[name][k].values():
                        f.append(np.nan)
                continue
            out, _ = select_all(sc[rows_T], viol[rows_T], cl_T, alpha, delta, min_kept, B, np.random.default_rng(child))
            for k in methods:
                q = out[k][0]
                e = eval_q(sc[rows_E], viol[rows_E], q, alpha)  # 在 E 上的经验口径
                thr, emp = e_flags(q, e)
                for f, v in (("thr_abst", thr), ("empty_E", emp),
                             ("abst", e["abst"]), ("cov", e["cov"]), ("R", e["R"]), ("sat", e["sat"]),
                             ("q", np.nan if q is None else q)):
                    res[name][k][f].append(v)
    out = {"params": dict(tau=tau, alpha=alpha, R=R, m=pop.m, split="F 14 / T 24 / E 20 场景，不放回"), "s1_fail": s1_fail,
           "per_rep": {s: {k: res[s][k] for k in methods} for s in ("S0", "S1")}}
    for name in ("S0", "S1"):
        out[name] = {}
        for k in methods:
            d = {f: _a(v) for f, v in res[name][k].items()}
            ok = ~np.isnan(d["sat"])
            na = ok & (d["abst"] == 0)
            out[name][k] = dict(n=int(ok.sum()), sat_emp=float(d["sat"][ok].mean()) if ok.any() else np.nan,
                                abst=float(d["abst"][ok].mean()) if ok.any() else np.nan,
                                thr_abst=float(d["thr_abst"][ok].mean()) if ok.any() else np.nan,
                                empty_E=float(d["empty_E"][ok].mean()) if ok.any() else np.nan,
                                cov_E=float(d["cov"][ok].mean()) if ok.any() else np.nan,
                                R_E_mean=float(d["R"][na].mean()) if na.any() else np.nan)
    return out


# --------------------------------------------------------------------------- #
# 判据（预注册 §7 + V1）
# --------------------------------------------------------------------------- #
def feasibility(cells, R):
    """§7.1 + V1-5：S1 失败率 > 1% 时 S1 不参与，可行性只看 S0；S1 的 cov* 取拟合成功各轮的中位数。"""
    per = {}
    s1_ok = all(c["s1_fail"] <= 0.01 * R for c in cells.values())   # V1c-5：任一匹配器超过 1%，S1 对两个匹配器都退出
    for m, c in cells.items():
        cov0 = c["oracle_cov"]["S0"]
        cov1 = c["oracle_cov_median"]["S1"] if s1_ok else np.nan
        infeasible = bool(cov0 < 0.10 and ((not s1_ok) or cov1 < 0.10))
        per[m] = dict(S0=cov0, S1_median=cov1, s1_used=bool(s1_ok), infeasible=infeasible)
    return per


def choose_score(cells, R):
    """§7.2：两个匹配器上都满足才选 S1，否则 S0。CB 指 V1-1 的 CB。"""
    detail = {}
    ok_all = True
    for m, c in cells.items():
        dc = c["S1"]["cb"]["cov"] - c["S0"]["cb"]["cov"]
        ds = c["S1"]["cb"]["sat"] - c["S0"]["cb"]["sat"]
        ok = bool((dc >= 0.02) and (ds >= -0.05) and (c["s1_fail"] <= 0.01 * R))
        detail[m] = dict(cov_gain=dc, sat_diff=ds, s1_fail=c["s1_fail"], pass_=ok)
        ok_all &= ok
    return ("S1" if ok_all else "S0"), detail


def p4_label(delta, p4):
    """V1c-2：P4 的解释标签，按 Δsat 的符号三分，不作「更紧阈值」的因果解释。"""
    if not (delta > 0):
        return "未观察到正的满足率增益"
    return "至少一半净增益来自双方都不弃权的轮次" if p4 else "超过一半的净增益归入恰一方弃权的轮次"


def judge(cells, star):
    """§7.3、§7.4 + V1-2/V1-3/V1-6：P1（对 CP 与 CP_g 都成立）、P2、P3、P4 与结论分支（机械结果，须 T3 或用户确认）。"""
    def ok1(d):
        return bool(d["mean"] >= 0.05 and d["lo"] > 0)
    per = {}
    for m, c in cells.items():
        x = c[star]
        dp, dg = x["delta_sat"]["cb_vs_cp"], x["delta_sat"]["cb_vs_cpg"]
        cov_star = c["oracle_cov"][star]
        p1_cp, p1_cpg = ok1(dp), ok1(dg)
        p2 = bool(x["cb"]["abst"] <= 0.20 and x["cb"]["cov"] >= max(0.05, 0.5 * cov_star))
        p3 = bool(x["cb"]["sat"] >= 0.85)
        p4 = bool(dp["mean"] > 0 and dp["G_work"] >= 0.5 * dp["mean"])
        per[m] = dict(P1=bool(p1_cp and p1_cpg), P1_vs_CP=p1_cp, P1_vs_CPg=p1_cpg, P2=p2, P3=p3, P4=p4,
                      delta_sat_cp=dp["mean"], delta_lo_cp=dp["lo"], delta_sat_cpg=dg["mean"], delta_lo_cpg=dg["lo"],
                      G_work=dp["G_work"], G_abst=dp["G_abst"], P4_label=p4_label(dp["mean"], p4),
                      s1_main_fail=c["s1_fail"], s1_main_n=c["params"]["R"],
                      cb_abst=x["cb"]["abst"], cb_cov=x["cb"]["cov"], cov_star=cov_star,
                      cb_sat=x["cb"]["sat"], cb_sat_lo=x["cb"]["sat_lo"], cb_sat_hi=x["cb"]["sat_hi"],
                      cp_sat=x["cp"]["sat"], cpg_sat=x["cpg"]["sat"])
    n_pass = sum(1 for v in per.values() if v["P1"] and v["P2"])
    branch = {2: "继续", 1: "部分", 0: "降级"}[n_pass]
    return dict(per_matcher=per, n_pass_P1P2=n_pass, branch=branch)


def reverse_flags(result, star):
    """V1-9：反向结果的机械标记（只标记，论文措辞的限定按预注册执行）。"""
    fl = {}
    if "D1" in result:
        for m, d in result["D1"].items():
            if 5 in d and 80 in d:
                d5, d80 = d[5][star]["delta_sat"]["cb_vs_cp"]["mean"], d[80][star]["delta_sat"]["cb_vs_cp"]["mean"]
                nan1 = np.isnan(d5) or np.isnan(d80)
                fl[f"D1/{m}"] = dict(delta_m5=d5, delta_m80=d80,
                                     no_increase_with_m=("不可判定" if nan1 else bool(not d80 > d5)))
                c5 = d[5][star]
                ratio = c5["delta_sat"]["cb_vs_cp"]["cov_ratio"]
                nan2 = np.isnan(ratio) or np.isnan(c5["cb"]["sat"]) or np.isnan(c5["cp"]["sat"])
                fl[f"D2/{m}"] = dict(sat_cb=c5["cb"]["sat"], sat_cp=c5["cp"]["sat"], cov_ratio=ratio,
                                     cost_at_m5=("不可判定" if nan2 else
                                                 bool(c5["cb"]["sat"] < c5["cp"]["sat"] - 0.03 or ratio < 0.8)))
    if "D3" in result:
        for m, d in result["D3"].items():
            for mm, c in d.items():
                diff = c[star]["cb"]["sat_emp"] - c[star]["cp"]["sat_emp"]
                fl[f"D3/{m}/m{mm}"] = dict(delta_sat_emp=diff, reversed=("不可判定" if np.isnan(diff) else bool(diff < 0)))
    if "D7" in result:
        for m, c in result["D7"].items():
            dm = c[star]["delta_sat"]["cb_vs_cp"]["mean"]
            fl[f"D7/{m}"] = dict(delta_sat=dm, reversed=("不可判定" if np.isnan(dm) else bool(dm < 0)))
    return fl


# --------------------------------------------------------------------------- #
# 打印
# --------------------------------------------------------------------------- #
def f3(x):
    return "  nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def print_cell(title, c):
    p = c["params"]
    print(f"\n--- {title}  m={p['m']} α={p['alpha']} τ={p['tau']} n_T={p['n_T']} R={p['R']} "
          f"min_kept={p['min_kept']} 总体行数={p['n_rows']} 总体违约率={p['pop_viol_rate']:.3f} ---")
    print(f"  cov*(oracle): S0={f3(c['oracle_cov']['S0'])} S1={f3(c['oracle_cov']['S1'])} | "
          f"AUROC(总体): S0={f3(c['auroc_pop']['S0'])} S1={f3(c['auroc_pop']['S1_mean'])} | "
          f"S1 拟合失败 {c['s1_fail']} {c['s1_fail_types'] or ''} 收敛警告 {c['s1_conv_warn']}")
    print("  评分 方法    sat    abst   cov    sat|非弃权 U      R_mean  R_p90  超界次数")
    for s in ("S0", "S1"):
        for k in [k for k in METHODS if k in c[s]]:
            x = c[s][k]
            print(f"  {s}   {k.upper():6s} {f3(x['sat'])}  {f3(x['abst'])}  {f3(x['cov'])}  {f3(x['sat_nonabst'])}      "
                  f"{f3(x['U'])}  {f3(x['R_mean'])}  {f3(x['R_p90'])}  {x['exceed_n']:5d}")
        if "delta_sat" in c[s]:
            for pn in ("cb_vs_cp", "cb_vs_cpg"):
                d = c[s]["delta_sat"][pn]
                print(f"      Δsat {pn}: {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]  "
                      f"G_work={d['G_work']:+.3f} G_abst={d['G_abst']:+.3f}  不一致轮 +{d.get('n_pos', 0)}/−{d.get('n_neg', 0)}")


# --------------------------------------------------------------------------- #
# 阶段
# --------------------------------------------------------------------------- #
def meta_block(args, prereg_commit, head, blob, inputs):
    import sklearn
    return dict(
        script=ME, script_blob=blob, lib_tree=None if args.synthetic else lib_trees(),
        stage=args.stage, synthetic=args.synthetic, debug=bool(args.only),
        time=datetime.datetime.now().isoformat(timespec="seconds"), git_head=head, prereg=PREREG,
        prereg_commit=prereg_commit, numpy=np.__version__, sklearn=sklearn.__version__,
        params=dict(grid="linspace(0,1,1001)", alpha=ALPHA, alpha_fallback=ALPHA_FALLBACK, delta=DELTA, tau=TAU,
                    seed0=SEED0, seed_pilot=SEED_PILOT, sel_seed=SEL_SEED, B=B_BOOT, n_T=N_T, n_F=N_F,
                    min_scenes=MIN_SCENES, S1_cols=list(S1_COLS), methods=list(METHODS),
                    R_main=R_MAIN, R_pilot=R_PILOT, R_d=R_D),
        input_sha256={m: inputs[m]["sha"] for m in inputs}, runs={m: dict(RUNS[m]) for m in RUNS})


def load_all(args):
    if args.synthetic:
        return {m: synthetic_inputs(seed=i) for i, m in enumerate(MATCHERS)}, None, None, None
    prereg_commit, head, blob = guard_prereg(require_script_committed=not args.check_only)
    inputs = {m: load_inputs(m) for m in MATCHERS}
    check_cross_matcher(inputs)
    return inputs, prereg_commit, head, blob


def stage_check(inputs):
    print("守卫通过：预注册已提交且未改动；校准/分析库未改动；输入 32 组 × 290 行、split=cal、条件与 run_id 对应；"
          "seq_id/kind 跨条件、跨匹配器一致；58 个场景与划分文件的校准集一致。")
    for m, inp in inputs.items():
        nan = {k: int(np.isnan(inp[k]).sum()) for k in ("conf", "inl", "logn", "err")}
        pops = {c: build_pop(inp, c) for c in (1, 2, 4, 8, 16)}
        print(f"{m}: 场景 {N_SCENES}（光照 {int((inp['kind_of_scene'] == 'illumination').sum())} / "
              f"视角 {int((inp['kind_of_scene'] == 'viewpoint').sum())}），NaN 个数 {nan}")
        print("   总体行数 " + ", ".join(f"m={p.m}: {p.n}" for p in pops.values()))
        print(f"   error_px 为 inf 的行数（计违约）：{int(np.isinf(inp['err']).sum())}")


def stage_main(inputs, meta, args):
    R = args.R if args.synthetic and args.R else R_MAIN
    R_p = args.R if args.synthetic and args.R else R_PILOT
    pops = {m: build_pop(inputs[m], 16) for m in MATCHERS}
    result = {"meta": meta}

    def run_all(alpha, R_, seed0, detail, tag):
        return {m: run_cell(pops[m], alpha=alpha, R=R_, seed0=seed0, detail=detail, tag=f"{tag}/{m}") for m in MATCHERS}

    # ---- pilot（V1-4）：可行性规则 + 评分选择，种子与主批次不重叠 ----
    pilot_a = run_all(ALPHA, R_p, SEED_PILOT, False, "pilot/a0.10")
    feas = feasibility(pilot_a, R_p)
    triggered = any(v["infeasible"] for v in feas.values())
    alpha_star = ALPHA_FALLBACK if triggered else ALPHA
    pilot_sel = run_all(alpha_star, R_p, SEED_PILOT, False, f"pilot/a{alpha_star}") if triggered else pilot_a
    star, sel_detail = choose_score(pilot_sel, R_p)
    result["pilot"] = dict(R=R_p, seed0=SEED_PILOT, cells_alpha0_10=pilot_a, feasibility=feas, triggered=triggered,
                           alpha_star=alpha_star, cells_selection=pilot_sel if triggered else "同 cells_alpha0_10",
                           score_selection=dict(star=star, detail=sel_detail))
    result["alpha_star"], result["star"] = alpha_star, star

    # ---- 主批次：用 α*、S* 计算 P1–P4 ----
    cells = run_all(alpha_star, R, SEED0, True, "main")
    if triggered:
        result["cells_alpha0.10_descriptive"] = run_all(ALPHA, R, SEED0, True, "main/a0.10")
    result["cells"] = cells
    result["judgment"] = judge(cells, star)
    result["desc"] = {m: dict(zip(("deff", "rho"), map(float, estimate_deff(
        (~(pops[m].error <= TAU)).astype(float), pops[m].scene)))) for m in MATCHERS}

    print("\n================ T7 主分析（预注册 §5–§7 + V1）================")
    print(f"pilot（R={R_p}，种子 {SEED_PILOT}+r）：可行性规则触发={triggered}，α* = {alpha_star}；"
          + "  ".join(f"{m}: cov*(S0)={f3(v['S0'])} cov*(S1 中位)={f3(v['S1_median'])} S1参与={v['s1_used']}" for m, v in feas.items()))
    print(f"评分选择（§7.2，在 pilot α*={alpha_star} 上）：S* = {star}")
    for m, d in sel_detail.items():
        print(f"  {m}: cov 增益 {d['cov_gain']:+.3f}，sat 差 {d['sat_diff']:+.3f}，S1 拟合失败 {d['s1_fail']} → {'满足' if d['pass_'] else '不满足'}")
    print(f"\n主批次（R={R}，种子 {SEED0}+r，α*={alpha_star}，S*={star}）")
    for m in MATCHERS:
        print_cell(m, cells[m])
        print(f"  DEFF={result['desc'][m]['deff']:.2f} ρ̂={result['desc'][m]['rho']:.3f}（按 seq_id，违约指示）")
    j = result["judgment"]
    print(f"\n判据（§7.3 + V1，S*={star}，α*={alpha_star}）")
    for m, v in j["per_matcher"].items():
        print(f"  {m}: P1={v['P1']}（对 CP：Δ {v['delta_sat_cp']:+.3f} 下界 {v['delta_lo_cp']:+.3f}；"
              f"对 CP_g：Δ {v['delta_sat_cpg']:+.3f} 下界 {v['delta_lo_cpg']:+.3f}）")
        print(f"      P2={v['P2']}（abst(CB) {v['cb_abst']:.3f}，cov(CB) {v['cb_cov']:.3f}，cov* {v['cov_star']:.3f}）  "
              f"P3={v['P3']}（sat(CB) {v['cb_sat']:.3f} [{v['cb_sat_lo']:.3f}, {v['cb_sat_hi']:.3f}]，单侧下限 0.85）  "
              f"P4={v['P4']}（G_work {v['G_work']:+.3f}，G_abst {v['G_abst']:+.3f}）→ {v['P4_label']}")
        if star == "S1" and v["s1_main_fail"] > 0.01 * v["s1_main_n"]:
            print(f"      ※ 主批次 S1 拟合失败 {v['s1_main_fail']}/{v['s1_main_n']} 超过 1%：以上是拟合成功轮次上的指标，须同时报告拟合管线可用率")
        if v["P1_vs_CP"] and not v["P1_vs_CPg"]:
            print("      ※ 只对 CP 过 P1、对 CP_g 不过：只能写「CB 这一完整策略优于 CP」，不能归因于 bootstrap 上界")
    print(f"结论分支（§7.4，机械结果，须 T3 或用户确认）：{j['branch']}（{j['n_pass_P1P2']}/{len(MATCHERS)} 个匹配器过 P1 与 P2）")
    return result


def check_main_json(main_json, inputs, args):
    mm = main_json["meta"]
    if mm.get("stage") != "main":
        raise SystemExit("守卫失败：--after-main 指向的不是主分析结果")
    if bool(mm["synthetic"]) != bool(args.synthetic):
        raise SystemExit("守卫失败：主分析 json 与本次运行的 synthetic 标记不一致")
    if mm.get("debug"):
        raise SystemExit("守卫失败：--after-main 指向的是调试产物")
    if args.synthetic:
        return
    cur_sha = {m: inputs[m]["sha"] for m in inputs}
    if mm["input_sha256"] != cur_sha:
        raise SystemExit("守卫失败：主分析 json 的输入 sha256 与当前输入不一致")


def stage_d(inputs, meta, args, main_json):
    R = args.R if args.synthetic and args.R else R_D
    alpha = main_json["alpha_star"]
    star = main_json["star"]
    result = {"meta": meta, "alpha_main": alpha, "star": star, "after_main": args.after_main}
    pops = {m: {c: build_pop(inputs[m], c) for c in (1, 2, 4, 8, 16)} for m in MATCHERS}
    which = set(args.only.split(",")) if args.only else set(ALL_D)
    if "D2" in which:
        which.add("D1")                     # D2 由 D1 的 m=5 格子导出
    result["completed"] = sorted(which | ({"D2"} if "D1" in which else set()))
    result["missing"] = sorted(set(ALL_D) - set(result["completed"]))

    if "D1" in which:
        result["D1"] = {m: {pops[m][c].m: run_cell(pops[m][c], alpha=alpha, R=R, seed0=SEED0, tag=f"D1/{m}/m{pops[m][c].m}")
                            for c in (1, 2, 4, 8, 16)} for m in MATCHERS}
        print("\n=== D1 m 曲线 ===")
        for m in MATCHERS:
            for mm_, c in result["D1"][m].items():
                print_cell(f"D1 {m}", c)
    if "D3" in which:
        result["D3"] = {m: {pops[m][c].m: cv_cell(pops[m][c], alpha=alpha, R=min(200, R)) for c in (16, 1)} for m in MATCHERS}
        print("\n=== D3 不放回交叉验证（E 上的经验口径，不与主设计的精确口径放同一列比较）===")
        for m in MATCHERS:
            for mm_, c in result["D3"][m].items():
                for s in ("S0", "S1"):
                    print(f"  {m} m={mm_} {s}: " + "  ".join(
                        f"{k.upper()} sat_emp={c[s][k]['sat_emp']:.3f} 阈值弃权={c[s][k]['thr_abst']:.3f} "
                        f"E空={c[s][k]['empty_E']:.3f} cov_E={c[s][k]['cov_E']:.3f}"
                        for k in METHODS))
    if "D4" in which:
        result["D4"] = {m: run_cell(pops[m][16], tau=5.0, alpha=alpha, R=R, seed0=SEED0, tag=f"D4/{m}") for m in MATCHERS}
        for m in MATCHERS:
            print_cell(f"D4 τ=5 {m}", result["D4"][m])
    if "D5" in which:
        result["D5"] = {str(a): {m: run_cell(pops[m][16], alpha=a, R=R, seed0=SEED0, tag=f"D5/{a}/{m}") for m in MATCHERS}
                        for a in (0.05, 0.20)}
        for a, d in result["D5"].items():
            for m in MATCHERS:
                print_cell(f"D5 α={a} {m}", d[m])
    if "D6" in which:
        result["D6"] = {str(n): {m: run_cell(pops[m][16], alpha=alpha, n_T=n, R=R, seed0=SEED0, tag=f"D6/{n}/{m}") for m in MATCHERS}
                        for n in (19, 58)}
        for n, d in result["D6"].items():
            for m in MATCHERS:
                print_cell(f"D6 n_T={n} {m}", d[m])
    if "D7" in which:
        result["D7"] = {}
        for m in MATCHERS:
            vw = np.nonzero(pops[m][16].kind_of_scene == "viewpoint")[0]
            sub = restrict_pop(pops[m][16], vw)       # V1-7：总体、特征、标签、分母都只含视角场景
            result["D7"][m] = run_cell(sub, alpha=alpha, n_T=15, n_F=8, R=R, seed0=SEED0, tag=f"D7/{m}")
            print_cell(f"D7 只用视角（{sub.n_scenes} 场景，{sub.n} 行）{m}", result["D7"][m])
    if "D8" in which:
        result["D8"] = {m: run_cell(pops[m][16], alpha=alpha, R=R, seed0=SEED0, tag=f"D8/{m}", variant="d8") for m in MATCHERS}
        print("\n=== D8：每场景随机取一对 + 按对 CP（min_kept = 零违约最小接受数）===")
        for m in MATCHERS:
            c = result["D8"][m]
            for s in ("S0", "S1"):
                x = c[s]["cp"]
                print(f"  {m} {s}: min_kept={c['params']['sel_min_kept']}  sat={f3(x['sat'])} abst={f3(x['abst'])} "
                      f"cov={f3(x['cov'])}  弃权原因 {x['abst_why']}")
    result["reverse_flags"] = reverse_flags(result, star)
    if result["reverse_flags"]:
        print(f"\n=== 反向结果标记（V1-9，S*={star}）===")
        for k, v in result["reverse_flags"].items():
            print(f"  {k}: " + ", ".join(f"{a}={b:+.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items()))
    if result["missing"]:
        print(f"\n⚠ 缺失的 D 项：{result['missing']}（--only 仅供调试，调试产物不得入 06）")
    return result


# --------------------------------------------------------------------------- #
# 自检（不读真实数据）
# --------------------------------------------------------------------------- #
def stage_selftest():
    fails = []

    def check(name, cond, info=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")
        if not cond:
            fails.append(name)

    print("--- 自检 ---")
    # 1. 与库等价：CP 与 CB_old 在同一数据、同一 rng 下与库函数逐个相同
    ok_cp = ok_cb = True
    for seed in range(15):
        rg = np.random.default_rng(seed)
        cl = np.repeat(np.arange(29), 80)
        s = rg.uniform(size=29 * 80)
        v = (rg.uniform(size=29 * 80) < 0.03 + 0.25 * s ** 2).astype(float)
        o, _ = select_all(s, v, cl, ALPHA, DELTA, 44, 60, np.random.default_rng(seed + 100))
        lib_cp = select_threshold_cp(s, v, GRID, ALPHA, DELTA, 44)
        lib_cb = select_threshold_cluster_boot(s, v, cl, GRID, ALPHA, DELTA, 44, B=60,
                                               rng=np.random.default_rng(seed + 100), min_scenes=MIN_SCENES)
        ok_cp &= (o["cp"][0] == lib_cp)
        ok_cb &= (o["cbold"][0] == lib_cb)
    check("CP 与库 select_threshold_cp 一致（15 组）", ok_cp)
    check("CB_old 与库 select_threshold_cluster_boot 一致（15 组）", ok_cb)

    # 2. X 评审 B1 的反例：29 簇 × 80 行，簇内同分、分数逐簇递增，零违约
    cl = np.repeat(np.arange(29), 80)
    s = np.repeat(np.arange(1, 30) / 30.0, 80)
    v = np.zeros(len(s))
    o, _ = select_all(s, v, cl, ALPHA, DELTA, 44, 40, np.random.default_rng(5))
    check("B1 反例：CB_old=None", o["cbold"][0] is None, f"(得 {o['cbold']})")
    check("B1 反例：CB 与 CP_g 不为 None，CP 为 1.0",
          o["cb"][0] is not None and o["cpg"][0] is not None and o["cp"][0] == 1.0,
          f"(CB={o['cb'][0]}, CP_g={o['cpg'][0]}, CP={o['cp'][0]})")

    # 3. X 评审 I3 的反例：视角全安全、光照全违约、分数全相同；D7 总体应得 R=0、sat=1
    inp = synthetic_inputs(seed=0)
    inp["conf"][:] = 0.5
    inp["err"] = np.where((inp["scene_of_pair"] < 28)[:, None], 12.0, 1.0) * np.ones((N_PAIRS, K))
    pop = build_pop(inp, 16)
    vw = np.nonzero(pop.kind_of_scene == "viewpoint")[0]
    sub = restrict_pop(pop, vw)
    cell = run_cell(sub, R=2, B=40, n_T=15, n_F=8)
    check("D7 总体只含视角：行数 2400、违约率 0", sub.n == 2400 and cell["params"]["pop_viol_rate"] == 0.0,
          f"(n={sub.n}, viol={cell['params']['pop_viol_rate']})")
    check("D7 反例：sat(CP)=sat(CB)=1、R_mean=0",
          cell["S0"]["cp"]["sat"] == 1.0 and cell["S0"]["cb"]["sat"] == 1.0 and cell["S0"]["cb"]["R_mean"] == 0.0)
    cell_full = run_cell(pop, R=2, B=40, n_T=15, n_F=8, allowed=vw)
    check("（对照）旧做法在 58 总体上评估 sat=0", cell_full["S0"]["cp"]["sat"] == 0.0)

    # 4. X 评审 B2 的反例：额外弃权替代失败 → P4 不过
    a_cp, a_cb = Acc(), Acc()
    for r in range(1000):
        ok_cp_ = r < 750
        e_cp = dict(abst=0.0, cov=0.5, R=0.05 if ok_cp_ else 0.2, sat=1.0 if ok_cp_ else 0.0, keep=None)
        a_cp.add(e_cp, 0.1)
        if (not ok_cp_) and r < 850:
            a_cb.add(dict(abst=1.0, cov=0.0, R=np.nan, sat=1.0, keep=None), 0.1)
        else:
            a_cb.add(e_cp, 0.1)
    d = paired(a_cb, a_cp)
    p4 = bool(d["mean"] > 0 and d["G_work"] >= 0.5 * d["mean"])
    check("B2 反例：Δsat=0.10、G_abst=0.10、G_work=0，P4 不过",
          abs(d["mean"] - 0.10) < 1e-9 and abs(d["G_abst"] - 0.10) < 1e-9 and d["G_work"] == 0.0 and not p4,
          f"(Δ={d['mean']:.3f}, G_work={d['G_work']:.3f}, G_abst={d['G_abst']:.3f}, lo={d['lo']:.4f})")

    # 5. I2：S1 全部失败时不得因 NaN 而「不触发」回退
    fake = {"m": dict(s1_fail=500, oracle_cov={"S0": 0.05, "S1": np.nan}, oracle_cov_median={"S0": 0.05, "S1": np.nan})}
    fake2 = {"m": dict(s1_fail=500, oracle_cov={"S0": 0.50, "S1": np.nan}, oracle_cov_median={"S0": 0.5, "S1": np.nan})}
    fake3 = {"m": dict(s1_fail=0, oracle_cov={"S0": 0.05, "S1": 0.5}, oracle_cov_median={"S0": 0.05, "S1": 0.5})}
    check("可行性：S1 全失败且 S0 的 cov*<0.10 → 不可行", feasibility(fake, 500)["m"]["infeasible"])
    check("可行性：S1 全失败但 S0 可行 → 可行", not feasibility(fake2, 500)["m"]["infeasible"])
    check("可行性：S1 可行即可 → 可行", not feasibility(fake3, 500)["m"]["infeasible"])

    # 7. V1c-5：S1 退出范围是全局的
    gA = dict(s1_fail=6, params=dict(R=500), oracle_cov={"S0": 0.50, "S1": 0.5}, oracle_cov_median={"S0": 0.50, "S1": 0.5})
    gB = dict(s1_fail=0, params=dict(R=500), oracle_cov={"S0": 0.05, "S1": 0.5}, oracle_cov_median={"S0": 0.05, "S1": 0.5})
    fe = feasibility({"A": gA, "B": gB}, 500)
    check("S1 退出是全局的：A 失败 6/500 → 两个匹配器都不用 S1，B 因 S0 不可行而触发回退",
          (not fe["A"]["s1_used"]) and (not fe["B"]["s1_used"]) and fe["B"]["infeasible"] and not fe["A"]["infeasible"])

    # 8. V1c-2：P4 四象限、非正增益标签、分解恒等式
    def mk(pairs):
        a_cb, a_cp = Acc(), Acc()
        for (abst_cb, sat_cb, abst_cp, sat_cp) in pairs:
            a_cb.add(dict(abst=abst_cb, cov=0.0 if abst_cb else 0.5, R=np.nan, sat=sat_cb, keep=None), 0.1)
            a_cp.add(dict(abst=abst_cp, cov=0.0 if abst_cp else 0.5, R=np.nan, sat=sat_cp, keep=None), 0.1)
        return paired(a_cb, a_cp)
    quad = [(0, 1, 0, 1)] * 5 + [(1, 1, 0, 0)] * 3 + [(0, 0, 1, 1)] * 2 + [(1, 1, 1, 1)] * 4 + [(0, 0, 0, 1)] * 6
    dq = mk(quad)
    check("四象限计数恒等且 Δ 分解成立",
          dq["n_work"] + dq["n_only_new_abst"] + dq["n_only_ref_abst"] + dq["n_both_abst"] == dq["n"] == 20
          and dq["n_only_new_abst"] == 3 and dq["n_only_ref_abst"] == 2 and dq["n_both_abst"] == 4
          and abs(dq["mean"] - (dq["G_work"] + dq["G_abst"])) < 1e-12,
          f"(Δ={dq['mean']:+.3f}, G_work={dq['G_work']:+.3f}, G_abst={dq['G_abst']:+.3f})")
    dneg = mk([(0, 0, 0, 1)] * 10 + [(0, 1, 0, 1)] * 90)
    check("Δ<0 时标签为「未观察到正的满足率增益」", dneg["mean"] < 0 and p4_label(dneg["mean"], False) == "未观察到正的满足率增益")
    check("Δ>0 的两个标签", p4_label(0.1, True).startswith("至少一半") and p4_label(0.1, False).startswith("超过一半"))

    # 9. V1c-4、V1c-3 与 D 阶段小规模契约
    e_empty = eval_q(np.full(5, 0.9), np.zeros(5), 0.1, 0.1)
    check("D3 记法：q=None 为阈值弃权，q 有值但 E 为空单列",
          e_flags(None, eval_q(np.full(5, 0.9), np.zeros(5), None, 0.1)) == (1.0, 0.0) and e_flags(0.1, e_empty) == (0.0, 1.0))
    inp9 = synthetic_inputs(seed=3)
    pop9 = build_pop(inp9, 16)
    cv = cv_cell(pop9, R=6, B=40)
    check("D3 含 CB_old、thr_abst、empty_E 与逐轮记录",
          set(cv["S0"].keys()) == set(METHODS) and "empty_E" in cv["S0"]["cb"] and len(cv["per_rep"]["S0"]["cbold"]["q"]) == 6)
    d8a = run_cell(pop9, alpha=0.10, R=8, B=40, variant="d8")
    d8b = run_cell(pop9, alpha=0.20, R=8, B=40, variant="d8")
    ncl_ok = all(not np.isnan(n) for n, w in zip(d8a["per_rep"]["S0"]["cp"]["ncl"], d8a["per_rep"]["S0"]["cp"]["why"]) if w == "ok")
    check("D8：α=0.10 → min_kept 22，α=0.20 → 11，oracle 同用；簇数不为 NaN",
          d8a["params"]["sel_min_kept"] == 22 and d8b["params"]["sel_min_kept"] == 11 and ncl_ok)
    cell9 = run_cell(pop9, R=4, B=40)
    check("逐轮记录：每个格子都有 per_rep，S1 状态含 dropped 与 conv_warn",
          "per_rep" in cell9 and set(cell9["per_rep"]["s1_status"][0].keys()) == {"status", "dropped", "conv_warn"})

    # 6. D8 的 min_kept
    check("min_kept_zero(0.1,0.1)=22", min_kept_zero(0.10, 0.10) == 22, f"(得 {min_kept_zero(0.10, 0.10)})")
    check("default_min_kept(0.05/0.10/0.20)=90/44/30",
          (default_min_kept(0.05, 0.10), default_min_kept(0.10, 0.10), default_min_kept(0.20, 0.10)) == (90, 44, 30))
    print("自检" + ("全部通过" if not fails else f"有 {len(fails)} 项失败：{fails}"))
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "d"], default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="合成总体管道自检；输出带 _SYNTHETIC，不得入论文")
    ap.add_argument("--R", type=int, default=0, help="仅 --synthetic 时可改重抽样次数（含 pilot）")
    ap.add_argument("--after-main", default=None, help="stage d 必需：已完成的主分析 json")
    ap.add_argument("--only", default=None, help="stage d：只跑某几项，如 D1,D4（调试产物，文件名带 DEBUG，不得入 06）")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if stage_selftest() else 1)
    if not args.check_only and not args.stage:
        ap.error("需要 --selftest、--check-only 或 --stage")
    if args.R and not args.synthetic:
        ap.error("--R 只允许与 --synthetic 同用（真实运行的重抽样次数由预注册固定）")

    inputs, prereg_commit, head, blob = load_all(args)
    if args.check_only:
        if args.synthetic:
            ap.error("--check-only 检查真实输入，不与 --synthetic 同用")
        stage_check(inputs)
        return
    meta = meta_block(args, prereg_commit, head, blob, inputs)

    if args.stage == "main":
        result = stage_main(inputs, meta, args)
        prefix = "t7_SYNTHETIC" if args.synthetic else "t7"
    else:
        if not args.after_main:
            ap.error("--stage d 需要 --after-main（预注册 §9：主分析先跑完并写入 06，再跑 D 系列）")
        with open(args.after_main, encoding="utf-8") as f:
            main_json = json.load(f)
        if not args.synthetic and main_json["meta"]["prereg_commit"] != prereg_commit:
            raise SystemExit("守卫失败：主分析 json 的预注册 commit 与当前不一致")
        if not args.synthetic and main_json["meta"].get("script_blob") != blob:
            raise SystemExit("守卫失败：主分析 json 的脚本版本与当前脚本不一致")
        if not args.synthetic and main_json["meta"].get("lib_tree") != lib_trees():
            raise SystemExit("守卫失败：主分析 json 记录的 d2r/calibration、d2r/analysis 版本与当前 HEAD 不一致")
        check_main_json(main_json, inputs, args)
        result = stage_d(inputs, meta, args, main_json)
        prefix = "t7d_SYNTHETIC" if args.synthetic else "t7d"
        if args.only:
            prefix += "_DEBUG"

    out_dir = os.path.join(ROOT, "results", "tables")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{prefix}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=float)
    print(f"\n结果已写入 {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
