# -*- coding: utf-8 -*-
"""T11：LLVIP 确认性实验的分析脚本（只读 4 份 pairs.csv，读一次）。

**定义、判据、参数、写法全部以预注册为准，本脚本只实现，不决定**：
    pre-specified-llvip-protocol

阶段（在 d2-reliability/ 下，PYTHONIOENCODING=utf-8）：
    --selftest                         不读真实数据（含与 run_t7.select_all / T7.run_cell 的逐项等价检查）
    --synthetic [--R n]                用合成总体走通 main + secondary（输出带 _SYNTHETIC，不得入论文）
    --check-only --run … ×4            只做守卫与输入检查，不算任何指标
    --stage e9  --t7-main A --t7-d B   E9：HPatches 桥接（只读 T7 两个结果 JSON 与 HPatches 输入）
    --stage e10                        E10：残余偏移（只读 LLVIP 图像，不读匹配结果）
    --stage main      --run … ×4 --t7-main A    可行性规则 + §5 判据 + E5、E6、E7、E8
    --stage secondary --run … ×4 --t7-main A --main-json M    E1–E4 与 §7（C1）

    --run 的写法：--run lightglue_superpoint xmod <run_id>（共 4 组：2 个匹配器 × xmod/same；run_id 为 results/raw/ 下的目录名）

只运行一次；发现 bug 先停下，在 06 记录，修好后从头重跑全部格子，保留第一次的输出（预注册 §11）。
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
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(ROOT, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import run_t7 as T7  # noqa: E402
import run_t9 as T9  # noqa: E402
import run_t11_match as MATCH  # noqa: E402  只用其运行登记函数（变更 1 A9）
import t11_llvip_index as IDX  # noqa: E402
from d2r.analysis import v1 as V1  # noqa: E402
from d2r.analysis.v2prime import load_pairs_csv  # noqa: E402
from d2r.calibration.cluster import cluster_bootstrap_upper, cp_upper, estimate_deff  # noqa: E402
from d2r.calibration.split_conformal import default_min_kept  # noqa: E402
from d2r.metrics.auroc import auroc  # noqa: E402
from d2r.metrics.risk_coverage import aurc, cap_error, risk_coverage_curve, selective_risk_at_coverage  # noqa: E402

PREREG = "pre-specified-llvip-protocol"
ME = "d2-reliability/scripts/run_t11.py"
ME7 = "d2-reliability/scripts/run_t7.py"
ME9 = "d2-reliability/scripts/run_t9.py"
MATCH_SCRIPT = "d2-reliability/scripts/run_t11_match.py"
GUARDED = [
    "d2-reliability/scripts/t11_llvip_index.py",
    MATCH_SCRIPT,
    ME,
    "d2-reliability/data/index/llvip_t11.jsonl",
]
T7_SCRIPT_SHA = T9.T7_SCRIPT_SHA
T7_MAIN_SHA = T9.T7_MAIN_SHA
T7_D_SHA = T9.T7_D_SHA
T9_COMMIT = "ddaf3d5"                      # run_t9.py 的 blob 必须与该提交中的相同（§11 守卫 2）

# ---- 参数（§3、§4、§8）----
GRID = T7.GRID
MATCHERS = ("lightglue_superpoint", "tiny_roma")
MODS = ("xmod", "same")
ALPHA, DELTA = 0.10, 0.10
ALPHA_FALLBACK = 0.20
TAU = 5.0
N_T, N_F = 19, 10
MIN_SCENES = int(math.ceil(N_T / 2))       # 10
B_BOOT = 400
SEED0 = 20261121
R_MAIN, R_SEC = 1000, 500
E3_SEED_CB, E3_SEED_CI, E3_B = SEED0 + 70_000_000, SEED0 + 80_000_000, 1000
E4_B_OUTER, E4_R_INNER = 500, 200
E4_SEED_OUTER, E4_SEED_INNER = SEED0 + 50_000_000, SEED0 + 51_000_000
C1_SEED, C1_B = SEED0 + 90_000_000, 1000
FEAS_COV, NOFEAS_COV = 0.10, 0.05          # §4.2
SAFE_COV_MIN = 0.05                        # 变更 1 A1 第 2 条：L2 的安全覆盖 U(CB) ≥ 0.05
EXPECT_ROWS, N_SCENES, M_MAIN = 2080, 26, 80

ALL_METHODS = T9.ALL_METHODS               # cp cpg cb cbold all fix0.5 fix0.2 fix0.1 vt0 vt1 topk0.1 topk0.2 topk0.3
BASELINES = T9.NEW_METHODS
MAIN_TABLE = ("all", "fix0.5", "fix0.1", "vt0", "topk0.1", "topk0.2", "cp", "cpg", "cb")     # §3
PAIR_REFS11 = ("cp", "cpg", "cbold", "fix0.5", "fix0.1", "vt0", "topk0.1", "topk0.2")
W3_FIXED = ("fix0.5", "fix0.2", "fix0.1", "topk0.1", "topk0.2", "topk0.3")                 # §9 第 3 条
GROUP_METHODS11 = ("cp", "cb", "vt0", "fix0.1", "topk0.1", "topk0.2")                      # §8 E7
S_TIERS = ((0.0, 0.05), (0.05, 0.10), (0.10, np.inf))
SEL_COVS = T9.SEL_COVS
LEAN_METHODS = ("cp", "cpg", "cb", "cbold")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def jdefault(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"不能序列化 {type(o)}")


def dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=jdefault)


# --------------------------------------------------------------------------- #
# 守卫（§11）
# --------------------------------------------------------------------------- #
def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def sha256_file(p):
    return T7.sha256_file(p)


def guard(need_t7=True, require_script_committed=True):
    """预注册与 T11 脚本、索引已提交且未改动；run_t7.py 的 SHA256；run_t9.py 的 blob；库 tree hash。
    返回 (预注册 commit, HEAD, 本脚本 blob)。"""
    if not _git("log", "-1", "--format=%H", "--", PREREG).stdout.strip():
        raise SystemExit(f"守卫失败：预注册 {PREREG} 尚未提交，拒绝运行")
    if _git("diff", "--quiet", "HEAD", "--", PREREG).returncode != 0:
        raise SystemExit(f"守卫失败：预注册 {PREREG} 相对 HEAD 有未提交的改动，拒绝运行")
    blob = None
    if require_script_committed:
        for p in GUARDED:
            if not os.path.isfile(os.path.join(REPO, p)):
                raise SystemExit(f"守卫失败：缺少 {p}")
            if not _git("log", "-1", "--format=%H", "--", p).stdout.strip():
                raise SystemExit(f"守卫失败：{p} 尚未提交，拒绝运行")
            if _git("diff", "--quiet", "HEAD", "--", p).returncode != 0:
                raise SystemExit(f"守卫失败：{p} 相对 HEAD 有未提交的改动，拒绝运行")
        blob = _git("rev-parse", f"HEAD:{ME}").stdout.strip()
    if need_t7:
        if sha256_file(os.path.join(REPO, ME7)) != T7_SCRIPT_SHA or _git("diff", "--quiet", "HEAD", "--", ME7).returncode != 0:
            raise SystemExit("守卫失败：run_t7.py 的 SHA256 与 T7 运行时不同，或相对 HEAD 有改动")
        b9 = _git("rev-parse", f"HEAD:{ME9}").stdout.strip()
        b9_ref = _git("rev-parse", f"{T9_COMMIT}:{ME9}").stdout.strip()
        if not b9 or b9 != b9_ref or _git("diff", "--quiet", "HEAD", "--", ME9).returncode != 0:
            raise SystemExit(f"守卫失败：run_t9.py 与提交 {T9_COMMIT} 中的不同，或相对 HEAD 有改动")
        for d in T7.LIB_DIRS:
            if _git("diff", "--quiet", "HEAD", "--", d).returncode != 0:
                raise SystemExit(f"守卫失败：{d} 相对 HEAD 有未提交的改动")
    return (_git("log", "-1", "--format=%H", "--", PREREG).stdout.strip(),
            _git("rev-parse", "HEAD").stdout.strip(), blob)


def check_no_void(*paths):
    for p in paths:
        if p and "VOID" in os.path.basename(str(p)).upper():
            raise SystemExit(f"守卫失败：不得读取文件名含 VOID 的文件：{p}")


def load_t7_main(path):
    """T7 主结果：SHA256 与预注册一致；库 tree hash 与当前 HEAD 一致（§11 守卫 2）。"""
    main_json = T9.load_t7_json(path, T7_MAIN_SHA)
    if main_json["meta"].get("lib_tree") != T7.lib_trees():
        raise SystemExit("守卫失败：d2r/calibration、d2r/analysis 的 tree hash 与 T7 主结果不一致")
    return main_json


# --------------------------------------------------------------------------- #
# 输入：4 份 pairs.csv（§11 守卫 3）
# --------------------------------------------------------------------------- #
def _parse_hist(col):
    return np.array([[int(x) for x in s.split(";")] for s in col], dtype=np.float64)


def load_llvip(runs, prereg_commit, match_blob):
    """runs：{(匹配器, 模态): run_id}。返回 ({(匹配器, 模态): 输入字典}, 索引 meta)。"""
    meta, rows = IDX.load_index()
    bad = IDX.check_rows(rows)
    if bad or len(rows) != EXPECT_ROWS:
        raise SystemExit(f"守卫失败：索引检查失败 {bad[:3]}")
    idx_sha = IDX.index_sha256()
    pair_ids = [r["pair_id"] for r in rows]
    scene_names = sorted({r["prefix"] for r in rows})
    if len(scene_names) != N_SCENES:
        raise SystemExit("守卫失败：场景数不是 26")
    scene_of = {p: i for i, p in enumerate(scene_names)}
    scene_train = np.array([next(r["official_split"] for r in rows if r["prefix"] == p) == "train" for p in scene_names])
    out = {}
    for key in [(m, mod) for m in MATCHERS for mod in MODS]:
        if key not in runs:
            raise SystemExit(f"守卫失败：缺少 --run {key[0]} {key[1]}")
        rid = runs[key]
        check_no_void(rid)
        d_dir = os.path.join(ROOT, "results", "raw", rid)
        mpath, cpath = os.path.join(d_dir, "manifest.json"), os.path.join(d_dir, "pairs.csv")
        if not os.path.isfile(mpath) or not os.path.isfile(cpath):
            raise SystemExit(f"守卫失败：缺 {d_dir} 下的 manifest.json 或 pairs.csv")
        with open(mpath, encoding="utf-8") as f:
            mf = json.load(f)
        csv_sha = sha256_file(cpath)
        for k, want in (("status", "complete"), ("matcher", key[0]), ("modality", key[1]), ("n_exceptions", 0),
                        ("n_records", EXPECT_ROWS), ("index_sha256", idx_sha), ("prereg_commit", prereg_commit),
                        ("match_script_blob", match_blob), ("pairs_csv_sha256", csv_sha)):
            if mf.get(k) != want:
                raise SystemExit(f"守卫失败：{rid} 的 manifest.{k} = {mf.get(k)!r}，应为 {want!r}")
        d = load_pairs_csv(cpath)
        if len(d["pair_id"]) != EXPECT_ROWS or len(set(d["pair_id"])) != EXPECT_ROWS:
            raise SystemExit(f"守卫失败：{rid} 行数或 pair_id 重复")
        if set(d["pair_id"]) != set(pair_ids):
            raise SystemExit(f"守卫失败：{rid} 的 pair_id 集合与索引不一致")
        for col in ("hist_n", "hist_c", "hist_c5", "s_h", "official_split", "seq_id", "kind", "condition", "split", "match_exception",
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
        if set(g["kind"]) != {key[1]} or set(g["condition"]) != {key[1]} or set(g["split"]) != {"llvip"}:
            raise SystemExit(f"守卫失败：{rid} 的 kind / condition / split 不对")
        for c in ("f_conf_mean", "f_inlier_ratio", "f_log_n"):
            if not np.all(np.isfinite(g[c])):
                raise SystemExit(f"守卫失败：{rid} 的 {c} 含 NaN 或 inf：预注册没有规定缺失处理，停下报告")
        out[key] = dict(
            run_id=rid, sha=csv_sha, pair_ids=pair_ids, scene=np.array([scene_of[r["prefix"]] for r in rows]),
            conf=g["f_conf_mean"], inl=g["f_inlier_ratio"], logn=g["f_log_n"], err=g["error_px"],
            s_h=s_idx, j=np.array([r["j"] for r in rows]), train=np.array([r["official_split"] == "train" for r in rows]),
            scene_names=scene_names, scene_train=scene_train,
            raw=dict(pair_id=np.array(pair_ids, dtype=object), seq_id=np.array([r["prefix"] for r in rows], dtype=object),
                     viol=(~(g["error_px"] <= TAU)).astype(float), kind=np.array([key[1]] * EXPECT_ROWS, dtype=object),
                     hist_n=g["hist_n"], hist_c=g["hist_c"], hist_c5=g["hist_c5"]))
    # 四份之间一致
    base = out[(MATCHERS[0], MODS[0])]
    for k, v in out.items():
        if v["pair_ids"] != base["pair_ids"] or not np.array_equal(v["s_h"], base["s_h"]):
            raise SystemExit(f"守卫失败：{k} 与其他输入的 pair_id 或 s_h 不一致")
    return out, meta, idx_sha


# --------------------------------------------------------------------------- #
# 总体
# --------------------------------------------------------------------------- #
def make_pop(d, mask=None, m=M_MAIN):
    p = T7.Pop()
    sel = np.arange(len(d["err"])) if mask is None else np.nonzero(mask)[0]
    for a, k in (("conf", "conf"), ("inl", "inl"), ("logn", "logn"), ("error", "err"), ("s_h", "s_h"),
                 ("j", "j"), ("train", "train"), ("scene", "scene")):
        setattr(p, a, np.asarray(d[k])[sel])
    p.m = m
    p.n_scenes = len(d["scene_names"])
    p.scene_names = list(d["scene_names"])
    p.scene_train = np.asarray(d["scene_train"])
    p.scene_rows = [np.nonzero(p.scene == s)[0] for s in range(p.n_scenes)]
    p.feats = {"f_conf_mean": p.conf, "f_inlier_ratio": p.inl, "f_log_n": p.logn}
    p.n = len(sel)
    p.kind_of_scene = np.array(["llvip"] * p.n_scenes)
    p.cond = np.zeros(p.n, dtype=int)
    return p


def sub_pop(pop, mask, m):
    """行子集（嵌套的 m=20、m=5）：场景编号不变。"""
    q = T7.Pop()
    sel = np.nonzero(mask)[0]
    for a in ("conf", "inl", "logn", "error", "s_h", "j", "train", "scene"):
        setattr(q, a, getattr(pop, a)[sel])
    q.m, q.n_scenes, q.scene_names, q.scene_train = m, pop.n_scenes, pop.scene_names, pop.scene_train
    q.scene_rows = [np.nonzero(q.scene == s)[0] for s in range(q.n_scenes)]
    q.feats = {"f_conf_mean": q.conf, "f_inlier_ratio": q.inl, "f_log_n": q.logn}
    q.n = len(sel)
    q.kind_of_scene = pop.kind_of_scene
    q.cond = np.zeros(q.n, dtype=int)
    return q


def resample_pop(pop, ids):
    """E4：按给定的（可重复的）场景编号组成新总体，重复的场景作为不同的场景（簇）。"""
    ids = np.asarray(ids)
    q = T7.Pop()
    rows = np.concatenate([pop.scene_rows[int(s)] for s in ids])
    sizes = [len(pop.scene_rows[int(s)]) for s in ids]
    for a in ("conf", "inl", "logn", "error", "s_h", "j", "train"):
        setattr(q, a, getattr(pop, a)[rows])
    q.scene = np.repeat(np.arange(len(ids)), sizes)
    q.m, q.n_scenes = pop.m, len(ids)
    q.scene_names = [pop.scene_names[int(s)] for s in ids]
    q.scene_train = pop.scene_train[ids]
    q.scene_rows = [np.nonzero(q.scene == s)[0] for s in range(q.n_scenes)]
    q.feats = {"f_conf_mean": q.conf, "f_inlier_ratio": q.inl, "f_log_n": q.logn}
    q.n = len(rows)
    q.kind_of_scene = np.array(["llvip"] * q.n_scenes)
    q.cond = np.zeros(q.n, dtype=int)
    return q


def viol_of(pop, tau=TAU):
    return (~(pop.error <= tau)).astype(np.float64)


# --------------------------------------------------------------------------- #
# 阈值选择：min_scenes 参数化（§3；§11：min_scenes=15 时必须与 run_t7.select_all 逐项相同）
# --------------------------------------------------------------------------- #
def select_all_ms(sT, vT, cl_T, alpha, delta, min_kept, B, rng, min_scenes, boot=True):
    """与 `run_t7.select_all` 相同，只是场景门槛 `min_scenes` 作参数。返回 ({方法: (q, 原因)}, cmin)。
    没有合资格候选（候选资格 = 接受数 ≥ min_kept 且接受集覆盖 ≥ min_scenes 个簇）的 CP_g / CB 记原因 no_eligible_candidate。"""
    sT = np.asarray(sT, dtype=np.float64)
    vT = np.asarray(vT, dtype=np.float64)
    order = np.argsort(sT, kind="stable")
    s_sorted = sT[order]
    cv = np.cumsum(vT[order])
    kept = np.searchsorted(s_sorted, GRID, side="right")
    v = np.where(kept > 0, cv[np.maximum(kept - 1, 0)], 0.0)
    up_cp = cp_upper(v, kept.astype(np.float64), delta)
    m_q = kept >= min_kept
    out = {"cp": T7.seq_masked(up_cp, m_q, alpha)}
    if not boot:
        return out, None
    _, inv = np.unique(np.asarray(cl_T).ravel(), return_inverse=True)
    cmin = np.full(inv.max() + 1, np.inf)
    np.minimum.at(cmin, inv, sT)
    gate = np.searchsorted(np.sort(cmin), GRID, side="right") >= min_scenes
    up_cb = cluster_bootstrap_upper(sT, vT, cl_T, GRID, delta, B=B, rng=rng)
    out["cpg"] = T7.seq_masked(up_cp, m_q & gate, alpha)
    out["cb"] = T7.seq_masked(up_cb, m_q & gate, alpha)
    out["cbold"] = T7.seq_masked(np.where(gate, up_cb, 1.0), m_q, alpha)
    if not (m_q & gate).any():
        for k in ("cpg", "cb"):
            if out[k][1] == "no_candidate":
                out[k] = (out[k][0], "no_eligible_candidate")
    return out, cmin


class Rec11(T9.Rec):
    """T9.Rec + 接受集覆盖的簇数与不同场景数。"""

    def add(self, sc, viol, q, why, alpha, cap, ncl=np.nan, nseq=np.nan):
        e = T7.eval_q(sc, viol, q, alpha)
        if q is not None and e["keep"] is None:
            why = "empty_accept"
        self.acc.add(e, alpha, q=q, why=why, ncl=ncl, nseq=nseq)
        self.capm.append(float(cap[e["keep"]].mean()) if e["keep"] is not None else np.nan)
        return e


def per_rep11(rec):
    a = rec.acc
    return dict(q=a.q, why=a.why, sat=a.sat, cov=a.cov, abst=a.abst, R=a.R, cap_err=rec.capm, ncl=a.ncl, nseq=a.nseq)


def pop_oracle(pop, tau, alpha, delta=DELTA):
    return T7.oracle_cov(1.0 - pop.conf, viol_of(pop, tau), alpha, default_min_kept(alpha, delta))


def run_cell11(pop, *, tau=TAU, alpha, delta=DELTA, n_T=N_T, n_F=N_F, R, B=B_BOOT, seed0=SEED0, min_scenes=None,
               scores=("S0",), methods=ALL_METHODS, groups=None, refs=PAIR_REFS11, keep_per_rep=True, tag="", verbose=True):
    """一个格子：每轮在 26（或 pop.n_scenes）个场景里有放回抽 n_T 个作阈值集 T、n_F 个作 S1 拟合集 F，
    在 T 上运行 methods，在整个 pop 上算 R(q̂)、cov、sat（§4.1）。种子 = seed0 + r，SeedSequence.spawn(4)。"""
    ms = min_scenes if min_scenes is not None else int(math.ceil(n_T / 2))
    viol = viol_of(pop, tau)
    cap = cap_error(pop.error)
    min_kept = default_min_kept(alpha, delta)
    pop_d = dict(pop.feats, viol=viol, error_px=pop.error)
    S0 = 1.0 - pop.conf
    if np.any(np.isnan(S0)) or S0.min() < 0.0 or S0.max() > 1.0:
        raise SystemExit("总体里 S0 含 NaN 或超出 [0,1]：预注册没有规定其他处理，停下报告")
    need_base = any(k in BASELINES for k in methods)
    allowed = np.arange(pop.n_scenes)
    rec = {s: {k: Rec11() for k in methods} for s in scores}
    aurc_rows = {"s0": [], "s1": []}
    s1_fail, s1_fail_types = 0, {}
    names = masks = rho = None
    gstore = {}
    if groups:
        names, masks, rho = groups
        gstore = {m_: ([], [], []) for m_ in GROUP_METHODS11 if m_ in methods}
    # 变更 1 A4 第 2 条：簇资格诊断（S0，只解释）。总体上每个网格点的接受数与风险 R_P，只算一次；不消耗随机数
    diag = "S0" in scores and any(k in methods for k in ("cb", "cpg"))
    el_exist, el_maxcov = [], []
    if diag:
        o_ = np.argsort(S0, kind="stable")
        kP = np.searchsorted(S0[o_], GRID, side="right")
        cvP = np.cumsum(viol[o_])
        vP = np.where(kP > 0, cvP[np.maximum(kP - 1, 0)], 0.0)
        safeP = (kP > 0) & (vP / np.maximum(kP, 1) <= alpha)     # R_P(q) ≤ α，写法与 run_t7.oracle_cov 相同
        covP = kP / float(pop.n)
    t0 = time.time()
    for r in range(R):
        ss = np.random.SeedSequence(seed0 + r)
        c_sc, c_b0, c_b1, _c4 = ss.spawn(4)
        rng = np.random.default_rng(c_sc)
        T_sc = allowed[rng.integers(0, len(allowed), n_T)]
        F_sc = allowed[rng.integers(0, len(allowed), n_F)]
        rows_T, cl_T = T7.gather(pop, T_sc)
        sc_of = {"S0": S0, "S1": None}
        if "S1" in scores:
            try:
                ls, _cw = T9.make_s1(pop_d, F_sc, pop)
                sc_of["S1"] = T7.sigmoid(ls.score(pop_d))
            except Exception as e:  # noqa: BLE001  与 run_t7 相同：任何异常都记为失败并按类型计数
                msg = str(e)
                key = ("single_class" if "只有一类" in msg else "all_const" if "都是常数" in msg else type(e).__name__)
                s1_fail_types[key] = s1_fail_types.get(key, 0) + 1
                s1_fail += 1
            if sc_of["S1"] is not None:
                held = ~np.isin(pop.scene, np.unique(F_sc))
                if held.sum() > 1 and 0 < viol[held].sum() < held.sum():
                    aurc_rows["s0"].append(aurc(S0[held], viol[held]))
                    aurc_rows["s1"].append(aurc(sc_of["S1"][held], viol[held]))
                else:
                    aurc_rows["s0"].append(np.nan)
                    aurc_rows["s1"].append(np.nan)
            else:
                aurc_rows["s0"].append(np.nan)
                aurc_rows["s1"].append(np.nan)
        for name, child in (("S0", c_b0), ("S1", c_b1)):
            if name not in scores:
                continue
            sc = sc_of[name]
            if sc is None:
                for k in methods:
                    rec[name][k].add_nan()
                continue
            sT, vT = sc[rows_T], viol[rows_T]
            out, cmin = select_all_ms(sT, vT, cl_T, alpha, delta, min_kept, B, np.random.default_rng(child), ms)
            if diag and name == "S0":
                kT = np.searchsorted(np.sort(sT), GRID, side="right")
                gateT = np.searchsorted(np.sort(cmin), GRID, side="right") >= ms
                el = (kT >= min_kept) & gateT & safeP
                el_exist.append(bool(el.any()))
                el_maxcov.append(float(covP[el].max()) if el.any() else 0.0)
            if need_base:
                out.update(T9.baseline_q(sT, vT, alpha))
            for k in methods:
                q, why = out[k]
                if q is None:
                    ncl, nseq = np.nan, np.nan
                else:
                    inside = cmin <= q
                    ncl, nseq = int(inside.sum()), len(np.unique(T_sc[inside]))
                e = rec[name][k].add(sc, viol, q, why, alpha, cap, ncl=ncl, nseq=nseq)
                if groups and name == "S0" and k in gstore:
                    kk, vv, s_ = T9.group_stats(e["keep"], pop, viol, masks)
                    gstore[k][0].append(kk)
                    gstore[k][1].append(vv)
                    gstore[k][2].append(s_)
        if verbose and (r + 1) % 100 == 0:
            log(f"  {tag} rep {r + 1}/{R}  {time.time() - t0:.0f}s")
    res = dict(params=dict(alpha=alpha, delta=delta, tau=tau, n_T=n_T, n_F=n_F, R=R, B=B, seed0=seed0, min_scenes=ms,
                           min_kept=min_kept, m=pop.m, n_rows=pop.n, n_scenes=pop.n_scenes,
                           pop_viol_rate=float(viol.mean()), pop_cap_err_mean=float(cap.mean()),
                           cov_star_S0=T7.oracle_cov(S0, viol, alpha, min_kept)),
               s1_fail=s1_fail, s1_fail_types=s1_fail_types)
    if diag:
        ex, mc = np.array(el_exist, bool), np.array(el_maxcov, float)
        res["elig_diag_S0"] = dict(
            n=int(ex.size), frac_rounds_with_eligible_safe_point=float(ex.mean()) if ex.size else np.nan,
            mean_max_cov=float(mc.mean()) if mc.size else np.nan,
            mean_max_cov_given_exists=float(mc[ex].mean()) if ex.any() else np.nan,
            definition="资格安全点：T 上接受数 ≥ min_kept、接受集覆盖 ≥ min_scenes 个抽样簇、且总体风险 R_P ≤ α 的网格点（变更 1 A4，只解释）",
            per_rep=dict(exists=ex.tolist(), max_cov=mc.tolist()) if keep_per_rep else None)
    for name in scores:
        res[name] = {k: T9.summ9(rec[name][k]) for k in methods}
        res[name]["delta_sat_cb_vs"] = {ref: T7.paired(rec[name]["cb"].acc, rec[name][ref].acc)
                                        for ref in refs if ref in methods and "cb" in methods}
    if "S0" in scores and all(k in methods for k in T9.NO_GUARANTEE) and "cb" in methods:
        res["strong_baseline_check"] = T9.strong_check(res["S0"])
    if "S1" in scores:
        d = np.array(aurc_rows["s1"]) - np.array(aurc_rows["s0"])
        ok = ~np.isnan(d)
        n = int(ok.sum())
        se = float(np.std(d[ok], ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        res["aurc_s1_minus_s0"] = dict(
            n=n, mean=float(d[ok].mean()) if n else np.nan,
            lo=float(d[ok].mean() - 1.96 * se) if n > 1 else np.nan, hi=float(d[ok].mean() + 1.96 * se) if n > 1 else np.nan,
            aurc_s0_mean=float(np.nanmean(aurc_rows["s0"])) if n else np.nan,
            aurc_s1_mean=float(np.nanmean(aurc_rows["s1"])) if n else np.nan, s1_fail=s1_fail)
    else:
        res["aurc_s1_minus_s0"] = dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, aurc_s0_mean=np.nan, aurc_s1_mean=np.nan, s1_fail=0)
    if groups:
        res["groups"] = {}
        for m_ in gstore:
            gs = T9.group_summary(names, rho, {m_: gstore[m_]}, rec["S0"][m_].acc.abst)[m_]
            for gname, row in gs.items():
                if gname.startswith("scene:"):          # §8 E7：单个场景的组没有 n_eff，只报 k_g 与违约率
                    row["n_eff_median"] = None
                    row["few"] = None
            res["groups"][m_] = gs
        res["group_names"] = names
    if keep_per_rep:
        res["per_rep"] = {name: {k: per_rep11(rec[name][k]) for k in methods} for name in scores}
    return res


# --------------------------------------------------------------------------- #
# 总体上的量：E6、E8、分组
# --------------------------------------------------------------------------- #
def curves_all(pop, tau=TAU):
    viol = viol_of(pop, tau)
    S0 = 1.0 - pop.conf
    cap = cap_error(pop.error)
    a, orc = aurc(S0, viol), aurc(viol, viol)
    cov, risk = risk_coverage_curve(S0, viol, n_points=200)
    return dict(n=int(pop.n), viol_rate=float(viol.mean()), aurc_viol=a, aurc_viol_oracle=orc, aurc_viol_random=float(viol.mean()),
                e_aurc=a - orc, aurc_cap100_descriptive=aurc(S0, cap),
                auroc=float(auroc(S0, viol)) if 0 < viol.sum() < len(viol) else float("nan"),
                sel_risk={str(c): selective_risk_at_coverage(S0, viol, c) for c in SEL_COVS},
                curve=dict(coverage=cov.tolist(), risk=risk.tolist()))


def make_groups11(pop, tau=TAU):
    """E7：s 三档、官方 train / test、每个场景、全部。返回 (names, masks, ρ̂)。"""
    viol = viol_of(pop, tau)
    names, masks = [], []
    for lo, hi in S_TIERS:
        masks.append((pop.s_h >= lo) & (pop.s_h < hi))
        names.append(f"s:[{lo:.2f},{'inf' if np.isinf(hi) else f'{hi:.2f}'})")
    masks.append(pop.train)
    names.append("official:train")
    masks.append(~pop.train)
    names.append("official:test")
    for s in range(pop.n_scenes):
        masks.append(pop.scene == s)
        names.append(f"scene:{pop.scene_names[s]}")
    masks.append(np.ones(pop.n, bool))
    names.append("all")
    rho = []
    for mk in masks:
        if mk.sum() < 2 or len(np.unique(pop.scene[mk])) < 2:
            rho.append(0.0)
        else:
            rho.append(float(estimate_deff(viol[mk], pop.scene[mk])[1]))
    return names, masks, np.array(rho)


# --------------------------------------------------------------------------- #
# 可行性规则（§4.2）与判据（§5）、G2 机械输入（§6）、写法条件（§9）
# --------------------------------------------------------------------------- #
def feasibility(pops):
    """只看总体的标签与分数：xmod 上 S0 的 cov*（τ=5，α=0.10，min_kept=44）。任一匹配器 < 0.10 → α*=0.20。"""
    cov10 = {m: pop_oracle(pops[(m, "xmod")], TAU, ALPHA) for m in MATCHERS}
    triggered = any(not _ge(v, FEAS_COV) for v in cov10.values())
    a_star = ALPHA_FALLBACK if triggered else ALPHA
    cov_star = {m: pop_oracle(pops[(m, "xmod")], TAU, a_star) for m in MATCHERS}
    cov_same = {m: pop_oracle(pops[(m, "same")], TAU, a_star) for m in MATCHERS}
    return dict(cov_star_alpha0_10=cov10, triggered=bool(triggered), alpha_star=a_star, cov_star=cov_star,
                cov_star_same=cov_same, no_feasible_point={m: bool(not _ge(cov_star[m], NOFEAS_COV)) for m in MATCHERS},
                trigger_reason=("某个匹配器 xmod 的 cov*(α=0.10) < 0.10" if triggered else None),
                triggered_by=[m for m, v in cov10.items() if not _ge(v, FEAS_COV)],
                labels_note="回退规则用到了整个 P 的标签，目标 α 的选择不是标签盲的（变更 1 A6 第 1 条）",
                cov_star_name="忽略抽样簇资格的 oracle 覆盖（变更 1 A4 第 1 条）")


def _fin(x):
    """有限数（非 None、非 NaN、非 inf）。变更 1 A1 第 3 条：判据所需的量无定义时判据不过。"""
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def _ge(a, b):
    return bool(_fin(a) and _fin(b) and a >= b)


def _le(a, b):
    return bool(_fin(a) and _fin(b) and a <= b)


def _lt(a, b):
    return bool(_fin(a) and _fin(b) and a < b)


def ok1(d):
    return bool(_ge(d["mean"], 0.05) and _fin(d["lo"]) and d["lo"] > 0)


def cov_nonabst(v):
    """mean(cov | 非弃权) = mean(cov) / (1 − abst)（弃权轮 cov = 0）。"""
    return float(v["cov"] / (1.0 - v["abst"])) if _fin(v["abst"]) and v["abst"] < 1.0 and _fin(v["cov"]) else float("nan")


def judge_matcher(cell, cov_star, alpha_star, feasible):
    """一个格子（匹配器 × 模态）的判定：§5 的 L1–L4，按变更 1 的 A1、A2。
    feasible：A1 第 1 条的可行性 F = {cov*(α*) ≥ 0.05}。改善通过 = F ∧ L1 ∧ L2 ∧ L2b；G2 条款 1 达标 = 改善通过 ∧ L3。"""
    x = cell["S0"]
    dp, dg = x["delta_sat_cb_vs"]["cp"], x["delta_sat_cb_vs"]["cpg"]
    cb = x["cb"]
    p = cell["params"]
    l1_cp, l1_cpg = ok1(dp), ok1(dg)
    l2_abst = _le(cb["abst"], 0.20)
    l2_cov = _ge(cb["cov"], max(NOFEAS_COV, 0.5 * cov_star) if _fin(cov_star) else float("nan"))
    l2_U = _ge(cb["U"], SAFE_COV_MIN)                                       # 变更 1 A1 第 2 条
    l2 = bool(l2_abst and l2_cov and l2_U)
    nonabst = cb["n_nonabst"] > 0
    l2b_v = bool(nonabst and _lt(cb["R_mean"], p["pop_viol_rate"]))
    l2b_e = bool(nonabst and _lt(cb["cap_err_mean"], p["pop_cap_err_mean"]))
    l3 = _ge(cb["sat"], 0.85)
    l4 = bool(_fin(dp["mean"]) and dp["mean"] > 0 and _ge(dp["G_work"], 0.5 * dp["mean"]))
    improve = bool(feasible and l1_cp and l1_cpg and l2 and l2b_v and l2b_e)
    return dict(
        feasible=bool(feasible),
        L1=bool(l1_cp and l1_cpg), L1_vs_CP=l1_cp, L1_vs_CPg=l1_cpg,
        L2=l2, L2_abst=l2_abst, L2_cov=l2_cov, L2_U=l2_U,
        L2b=bool(l2b_v and l2b_e), L2b_viol=l2b_v, L2b_err=l2b_e, L3=l3, L4=l4,
        L4_label=T7.p4_label(dp["mean"], l4) if _fin(dp["mean"]) else "无定义",
        delta_sat_cp=dp["mean"], delta_lo_cp=dp["lo"], delta_sat_cpg=dg["mean"], delta_lo_cpg=dg["lo"],
        G_work=dp["G_work"], G_abst=dp["G_abst"], cb_sat=cb["sat"], cb_sat_lo=cb["sat_lo"], cb_sat_hi=cb["sat_hi"],
        cb_abst=cb["abst"], cb_cov=cb["cov"], cb_cov_nonabst=cov_nonabst(cb), cb_U=cb["U"], cb_sat_nonabst=cb["sat_nonabst"],
        cb_abst_why=cb.get("abst_why"), cov_star=cov_star, alpha=alpha_star,
        cb_R_mean_nonabst=cb["R_mean"], pop_viol_rate=p["pop_viol_rate"],
        cb_cap_err_nonabst=cb["cap_err_mean"], pop_cap_err_mean=p["pop_cap_err_mean"],
        cp_sat=x["cp"]["sat"], cpg_sat=x["cpg"]["sat"],
        improve_pass=improve, g2_clause1=bool(improve and l3))


def g2_mechanical(per):
    """变更 1 A2 第 2 条：按「G2 条款 1 达标」的个数取分支；「改善通过」的个数另报。"""
    n = sum(1 for v in per.values() if v["g2_clause1"])
    n_imp = sum(1 for v in per.values() if v["improve_pass"])
    return dict(n_g2_clause1=n, n_improve_pass=n_imp, branch={2: "继续", 1: "继续，主张限于该匹配器", 0: "降级"}[n],
                improve_but_not_nominal=[m for m, v in per.items() if v["improve_pass"] and not v["L3"]],
                note="机械结果。T13 可结合 C1 与时间线决定投稿形式与措辞，但不能把统计上的「不过」改判为通过（变更 1 A2 第 5 条）")


def judge_all(cells, feas):
    a_star = feas["alpha_star"]
    per = {m: judge_matcher(cells[(m, "xmod")], feas["cov_star"][m], a_star, not feas["no_feasible_point"][m]) for m in MATCHERS}
    for m in MATCHERS:
        per[m]["no_feasible_point"] = feas["no_feasible_point"][m]
    same = {m: judge_matcher(cells[(m, "same")], feas["cov_star_same"][m], a_star,
                             bool(_ge(feas["cov_star_same"][m], NOFEAS_COV))) for m in MATCHERS}
    return dict(per_matcher=per, g2=g2_mechanical(per), same_descriptive=same)


def cb_w3_ok(c):
    """变更 1 A6 第 3 条：CB 一侧在一个主设置上的条件。"""
    cb, p = c["S0"]["cb"], c["params"]
    return bool(_ge(cb["sat"], 0.85) and _le(cb["abst"], 0.20) and _ge(cb["U"], SAFE_COV_MIN) and cb["n_nonabst"] > 0
                and _lt(cb["R_mean"], p["pop_viol_rate"]) and _lt(cb["cap_err_mean"], p["pop_cap_err_mean"]))


def writing_conditions(cells, alpha_star):
    """§9 第 2、3 条的机械部分：四个主设置（2 匹配器 × xmod/same，m=80，S0）。CB 一侧按变更 1 A6 第 3 条。"""
    out = dict(strong_baseline_not_worse={}, w3={})
    for key, c in cells.items():
        out["strong_baseline_not_worse"][f"{key[0]}/{key[1]}"] = c["strong_baseline_check"]["not_worse_than_cb"]
    cb_ok = {f"{k[0]}/{k[1]}": cb_w3_ok(c) for k, c in cells.items()}
    for b in W3_FIXED:
        sats = {f"{k[0]}/{k[1]}": c["S0"][b]["sat"] for k, c in cells.items()}
        out["w3"][b] = dict(sat=sats, fails_somewhere=bool(any(not _ge(v, 0.85) for v in sats.values())))
    out["cb_w3_conditions"] = "sat ≥ 0.85、abst ≤ 0.20、U ≥ 0.05、接受集平均违约率与封顶误差都低于 ALL"
    out["cb_w3_ok"] = cb_ok
    out["w3_advantage_wording_allowed"] = bool(all(v["fails_somewhere"] for v in out["w3"].values()) and all(cb_ok.values()))
    out["w1_second_sentence_allowed"] = out["w3_advantage_wording_allowed"]          # 变更 1 A6 第 2 条
    out["alpha"] = alpha_star
    return out


# --------------------------------------------------------------------------- #
# 打印
# --------------------------------------------------------------------------- #
def f3(x):
    return "  nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def print_main_table(title, c, methods=MAIN_TABLE):
    p = c["params"]
    print(f"\n--- {title}  S0  m={p['m']} α={p['alpha']} τ={p['tau']} n_T={p['n_T']} min_scenes={p['min_scenes']} R={p['R']} "
          f"总体违约率={p['pop_viol_rate']:.3f} cov*={f3(p['cov_star_S0'])} ---")
    print(f"{'方法':<9}{'sat':>7}{'[MC 95%]':>16}{'abst':>7}{'cov':>7}{'sat|非弃权':>11}{'U':>7}{'封顶误差':>9}{'R_mean':>8}")
    for k in methods:
        v = c["S0"][k]
        print(f"{k:<9}{f3(v['sat']):>7}{'[' + f3(v['sat_lo']) + ',' + f3(v['sat_hi']) + ']':>16}{f3(v['abst']):>7}"
              f"{f3(v['cov']):>7}{f3(v['sat_nonabst']):>11}{f3(v['U']):>7}{f3(v['cap_err_mean']):>9}{f3(v['R_mean']):>8}")
    for ref, d in c["S0"]["delta_sat_cb_vs"].items():
        print(f"    Δsat(CB − {ref}) {f3(d['mean'])} [{f3(d['lo'])}, {f3(d['hi'])}]  G_work {f3(d['G_work'])}  G_abst {f3(d['G_abst'])}")


# --------------------------------------------------------------------------- #
# 阶段：main
# --------------------------------------------------------------------------- #
def meta_block(stage, args, prereg_commit, head, blob, inputs_sha, extra=None):
    import sklearn
    m = dict(script=ME, script_blob=blob, prereg=PREREG, prereg_commit=prereg_commit, git_head=head, stage=stage,
             synthetic=bool(args.synthetic),
             lib_tree=None if args.synthetic else T7.lib_trees(),
             time=datetime.datetime.now().isoformat(timespec="seconds"), numpy=np.__version__, sklearn=sklearn.__version__,
             params=dict(grid="linspace(0,1,1001)", alpha=ALPHA, alpha_fallback=ALPHA_FALLBACK, delta=DELTA, tau=TAU,
                         n_T=N_T, n_F=N_F, min_scenes=MIN_SCENES, B=B_BOOT, seed0=SEED0, R_main=R_MAIN, R_sec=R_SEC,
                         methods=list(ALL_METHODS), main_table=list(MAIN_TABLE), m=M_MAIN,
                         e3=dict(seed_cb=E3_SEED_CB, seed_ci=E3_SEED_CI, B=E3_B),
                         e4=dict(B_outer=E4_B_OUTER, R_inner=E4_R_INNER, seed_outer=E4_SEED_OUTER, seed_inner=E4_SEED_INNER),
                         c1=dict(seed=C1_SEED, B=C1_B)),
             input_sha256=inputs_sha)
    if extra:
        m.update(extra)
    return m


def build_pops(inputs):
    return {k: make_pop(v) for k, v in inputs.items()}


def stage_main(pops, meta, R, R_alpha_desc):
    feas = feasibility(pops)
    a_star = feas["alpha_star"]
    print("\n================ T11 主分析（预注册 15 §4–§6）================")
    print(f"可行性规则（§4.2，只看总体；cov* = 忽略抽样簇资格的 oracle 覆盖）：cov*(α=0.10, xmod, S0) = " +
          "  ".join(f"{m}: {f3(v)}" for m, v in feas["cov_star_alpha0_10"].items()) +
          f" → {'触发，α* = 0.20' if feas['triggered'] else '未触发，α* = 0.10'}；cov*(α*) = " +
          "  ".join(f"{m}: {f3(v)}（{'没有可行工作点' if feas['no_feasible_point'][m] else '可行'}）" for m, v in feas["cov_star"].items()))
    result = dict(meta=meta, feasibility=feas, alpha_star=a_star, cells={}, population={})
    cells = {}
    for m in MATCHERS:
        for mod in MODS:
            pop = pops[(m, mod)]
            groups = make_groups11(pop)
            c = run_cell11(pop, alpha=a_star, R=R, scores=("S0", "S1"), groups=groups, tag=f"main/{m}/{mod}")
            cells[(m, mod)] = c
            result["cells"][f"{m}/{mod}"] = c
            print_main_table(f"{m} / {mod}", c)
            a = c["aurc_s1_minus_s0"]
            print(f"  E5：AURC_viol(S1) − AURC_viol(S0)（留出场景）{f3(a['mean'])} [{f3(a['lo'])}, {f3(a['hi'])}] n={a['n']}，S1 拟合失败 {c['s1_fail']}")
            sc = c["strong_baseline_check"]
            print(f"  §9 第 2 条：sat、abst、cov 同时不劣于 CB 的无保证基线：{sc['not_worse_than_cb'] or '无'}")
            viol = viol_of(pop)
            result["population"][f"{m}/{mod}"] = dict(
                viol_rate=float(viol.mean()), cov_star_alpha0_10=pop_oracle(pop, TAU, ALPHA), cov_star_alpha_star=pop_oracle(pop, TAU, a_star),
                curves_S0=curves_all(pop),                                                              # E6
                deff_rho=dict(zip(("deff", "rho"), map(float, estimate_deff(viol, pop.scene)))))      # E8
    if feas["triggered"]:
        result["cells_alpha0.10_descriptive"] = {}
        for m in MATCHERS:
            for mod in MODS:
                c = run_cell11(pops[(m, mod)], alpha=ALPHA, R=R_alpha_desc, scores=("S0",), tag=f"main-a0.10/{m}/{mod}")
                result["cells_alpha0.10_descriptive"][f"{m}/{mod}"] = c
                print_main_table(f"{m} / {mod}（α=0.10，描述）", c, methods=("cp", "cpg", "cb"))
    j = judge_all(cells, feas)
    result["judgment"] = j
    result["writing"] = writing_conditions(cells, a_star)
    print(f"\n判据（§5 与变更 1 A1、A2；xmod，m=80，S0，τ=5，α*={a_star}；标签相对注入单应代理真值）")
    for m, v in j["per_matcher"].items():
        print(f"  {m}: 可行性 F={v['feasible']}（cov* {f3(v['cov_star'])}，忽略簇资格的 oracle）")
        print(f"      L1={v['L1']}（对 CP：Δ {f3(v['delta_sat_cp'])} 下界 {f3(v['delta_lo_cp'])}；对 CP_g：Δ {f3(v['delta_sat_cpg'])} 下界 {f3(v['delta_lo_cpg'])}）")
        print(f"      L2={v['L2']}（abst(CB) {f3(v['cb_abst'])}，cov(CB) {f3(v['cb_cov'])}，U(CB) {f3(v['cb_U'])}，"
              f"cov|非弃权 {f3(v['cb_cov_nonabst'])}，sat|非弃权 {f3(v['cb_sat_nonabst'])}）")
        print(f"      L2b={v['L2b']}（违约率 {f3(v['cb_R_mean_nonabst'])} 对 ALL {f3(v['pop_viol_rate'])}；封顶误差 {f3(v['cb_cap_err_nonabst'])} 对 ALL {f3(v['pop_cap_err_mean'])}）")
        print(f"      L3={v['L3']}（sat(CB) {f3(v['cb_sat'])} [{f3(v['cb_sat_lo'])}, {f3(v['cb_sat_hi'])}]）  L4={v['L4']}（G_work {f3(v['G_work'])}，G_abst {f3(v['G_abst'])}）→ {v['L4_label']}")
        print(f"      CB 弃权原因 {v['cb_abst_why']}")
        print(f"      改善通过 = {v['improve_pass']}；G2 条款 1 达标 = {v['g2_clause1']}" +
              ("；没有达到 5% 最低安全覆盖的工作点（变更 1 A7）" if v["no_feasible_point"] else ""))
        dg = cells[(m, "xmod")].get("elig_diag_S0")
        if dg:
            print(f"      簇资格诊断：存在资格安全点的轮次比例 {f3(dg['frac_rounds_with_eligible_safe_point'])}，其最大覆盖均值 {f3(dg['mean_max_cov'])}")
    g = j["g2"]
    print(f"G2 机械结果（§6、变更 1 A2）：{g['branch']}（条款 1 达标 {g['n_g2_clause1']}/2，改善通过 {g['n_improve_pass']}/2"
          + (f"；改善但未接近名义：{g['improve_but_not_nominal']}" if g["improve_but_not_nominal"] else "") + f"）。{g['note']}")
    w = result["writing"]
    print(f"§9 第 3 条（变更 1 A6）：W3 的优势句是否可写 = {w['w3_advantage_wording_allowed']}；CB 一侧 {w['cb_w3_ok']}")
    return result


# --------------------------------------------------------------------------- #
# 阶段：secondary（E1–E4 与 §7）
# --------------------------------------------------------------------------- #
def e3_official(pop, alpha, tau=TAU):
    """E3：T = 官方 train 的场景（不重抽样，每场景一簇），在官方 test 的场景上算接受集的经验违约率与覆盖率。"""
    viol = viol_of(pop, tau)
    S0 = 1.0 - pop.conf
    tr = np.nonzero(pop.scene_train)[0]
    te = np.nonzero(~pop.scene_train)[0]
    rows_T, cl_T = T7.gather(pop, tr)
    rows_E = np.concatenate([pop.scene_rows[s] for s in te])
    sT, vT = S0[rows_T], viol[rows_T]
    min_kept = default_min_kept(alpha, DELTA)
    ms = int(math.ceil(len(tr) / 2))
    out, _cmin = select_all_ms(sT, vT, cl_T, alpha, DELTA, min_kept, B_BOOT, np.random.default_rng(E3_SEED_CB), ms)
    out.update(T9.baseline_q(sT, vT, alpha))
    rng = np.random.default_rng(E3_SEED_CI)
    pick = rng.integers(0, len(te), size=(E3_B, len(te)))             # 同一批重抽样用于全部方法
    res = {}
    n_E = len(rows_E)
    for k in ALL_METHODS:
        q, why = out[k]
        if q is None:
            res[k] = dict(q=None, why=why, threshold_abstain=True, empty_accept=False)
            continue
        keep_s = np.array([(S0[pop.scene_rows[s]] <= q).sum() for s in te], float)
        viol_s = np.array([viol[pop.scene_rows[s]][S0[pop.scene_rows[s]] <= q].sum() for s in te], float)
        k_tot = keep_s.sum()
        if k_tot == 0:
            res[k] = dict(q=q, why=why, threshold_abstain=False, empty_accept=True)
            continue
        rate = float(viol_s.sum() / k_tot)
        K, V = keep_s[pick].sum(1), viol_s[pick].sum(1)
        okb = K > 0
        rb = V[okb] / K[okb]
        sizes = np.array([len(pop.scene_rows[s]) for s in te], float)
        cov_b = K / sizes[pick].sum(1)
        res[k] = dict(q=q, why=why, threshold_abstain=False, empty_accept=False, k=int(k_tot), cov=float(k_tot / n_E),
                      viol_rate=rate, le_alpha=bool(rate <= alpha),
                      viol_ci=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))] if rb.size else None,
                      cov_ci=[float(np.percentile(cov_b, 2.5)), float(np.percentile(cov_b, 97.5))],
                      n_valid_boot=int(okb.sum()), n_scenes_train=int(len(tr)), n_scenes_test=int(len(te)), min_scenes=ms)
    return res


def e4_outer(pop, alpha, B_outer, R_inner):
    """E4：第 b 次从 26 个场景有放回抽 26 个组成新总体，在其上按 §4.1 运行 R_inner 轮（只算 CP、CP_g、CB）。"""
    rows = []
    t0 = time.time()
    for b in range(B_outer):
        rng = np.random.default_rng(E4_SEED_OUTER + b)
        ids = rng.integers(0, pop.n_scenes, size=pop.n_scenes)
        pb = resample_pop(pop, ids)
        c = run_cell11(pb, alpha=alpha, R=R_inner, seed0=E4_SEED_INNER + 1000 * b, scores=("S0",), methods=LEAN_METHODS,
                       refs=("cp", "cpg"), keep_per_rep=False, verbose=False)
        d = c["S0"]["delta_sat_cb_vs"]
        rows.append(dict(b=b, dsat_cp=d["cp"]["mean"], dsat_cpg=d["cpg"]["mean"], sat_cb=c["S0"]["cb"]["sat"],
                         abst_cb=c["S0"]["cb"]["abst"], cov_cb=c["S0"]["cb"]["cov"], U_cb=c["S0"]["cb"]["U"],
                         pop_viol_rate=c["params"]["pop_viol_rate"]))
        if (b + 1) % 50 == 0:
            log(f"  E4 outer {b + 1}/{B_outer}  {time.time() - t0:.0f}s")
    arr = {k: np.array([r[k] for r in rows], float) for k in ("dsat_cp", "dsat_cpg", "sat_cb", "abst_cb", "cov_cb", "U_cb")}
    summ = {}
    for k, v in arr.items():
        v = v[~np.isnan(v)]
        summ[k] = dict(n=int(v.size), mean=float(v.mean()) if v.size else np.nan,
                       q025=float(np.percentile(v, 2.5)) if v.size else np.nan,
                       q975=float(np.percentile(v, 97.5)) if v.size else np.nan,
                       frac_positive=float((v > 0).mean()) if v.size else np.nan)
    return dict(B_outer=B_outer, R_inner=R_inner, alpha=alpha, summary=summ, per_b=rows,
                conditional_on_alpha_star=True,
                note="条件于主分析已选的 α*：外层样本里不重做 §4.2 的回退（变更 1 A5 第 3 条）")


def c1_test(inputs, B=C1_B, seed=C1_SEED):
    """§7：每个匹配器 ΔECE_w10 = ECE(xmod) − ECE(same)，配对场景 bootstrap。主：重投影 ≤ 3 px；敏感性：≤ 5 px。"""
    out = {}
    centers = V1._CENTERS
    for m in MATCHERS:
        cl, co = inputs[(m, "same")]["raw"], inputs[(m, "xmod")]["raw"]
        clean = dict(pair_id=cl["pair_id"], seq_id=cl["seq_id"], viol=cl["viol"], hist_n=cl["hist_n"], hist_c=cl["hist_c"])
        cond = dict(pair_id=co["pair_id"], seq_id=co["seq_id"], viol=co["viol"], hist_n=co["hist_n"], hist_c=co["hist_c"])
        main = V1.compare_to_clean(clean, cond, B=B, seed=seed, kind=None)
        clean5 = dict(clean, hist_c=cl["hist_c5"])
        cond5 = dict(cond, hist_c=co["hist_c5"])
        sens = V1.compare_to_clean(clean5, cond5, B=B, seed=seed, kind=None)
        side = {}
        for name, d in (("same", cl), ("xmod", co)):
            hn, hc, hc5 = _parse_hist(d["hist_n"]).sum(0), _parse_hist(d["hist_c"]).sum(0), _parse_hist(d["hist_c5"]).sum(0)
            tot = hn.sum()
            mc = float((centers * hn).sum() / tot)
            side[name] = dict(n_matches=int(tot), ece_w10=V1.ece_equal_width(hn, hc, 10), ece_w10_c5=V1.ece_equal_width(hn, hc5, 10),
                              ece10=V1.ece_from_hist(hn, hc, 10), ece15=V1.ece_from_hist(hn, hc, 15), ece20=V1.ece_from_hist(hn, hc, 20),
                              effective_bins=V1.effective_bins(hn)["effective"],
                              mean_conf=mc, accuracy_3px=float(hc.sum() / tot), accuracy_5px=float(hc5.sum() / tot),
                              conf_minus_acc_3px=mc - float(hc.sum() / tot), overconfident_3px=bool(mc > hc.sum() / tot),
                              # 变更 1 A3 第 4 条：10 个等宽箱各自的匹配数与正确数（50 个直方箱每 5 个合一）
                              bins10=dict(edges=np.linspace(0, 1, 11).tolist(), n=hn.reshape(10, 5).sum(1).astype(int).tolist(),
                                          correct_3px=hc.reshape(10, 5).sum(1).astype(int).tolist(),
                                          correct_5px=hc5.reshape(10, 5).sum(1).astype(int).tolist()))
        h3, h5 = bool(main["degrades"]), bool(sens["degrades"])
        out[m] = dict(main_3px=main, sensitivity_5px=sens, sides=side, holds=h3, holds_5px=h5,
                      robust_to_correct_threshold=bool(h3 == h5),
                      claim="代理真值下，红外 query 与同源可见光 query 的逐匹配校准差异（变更 1 A3 第 3 条）；3 px 为主，5 px 只作敏感性")
    return out


def _e3_text(v):
    if v.get("threshold_abstain"):
        return "弃权"
    if v.get("empty_accept"):
        return "接受集为空"
    return "%.3f/cov%.3f" % (v["viol_rate"], v["cov"])


def stage_secondary(pops, inputs, meta, a_star, R_e, B_outer, R_inner):
    result = dict(meta=meta, alpha_star=a_star)
    # E1：m 曲线
    masks = {5: lambda p: p.j % 16 == 0, 20: lambda p: p.j % 4 == 0, 80: lambda p: np.ones(p.n, bool)}
    result["E1"] = {}
    for key, pop in pops.items():
        d = {}
        for mm, f in masks.items():
            sp = pop if mm == 80 else sub_pop(pop, f(pop), mm)
            d[mm] = run_cell11(sp, alpha=a_star, R=R_e, scores=("S0",), tag=f"E1/{key}/m{mm}", keep_per_rep=False)
            print_main_table(f"E1 {key[0]}/{key[1]} m={mm}", d[mm], methods=("cp", "cpg", "cb", "fix0.1", "vt0", "topk0.1", "topk0.2"))
        result["E1"][f"{key[0]}/{key[1]}"] = d
    # E2：τ
    result["E2"] = {}
    for key, pop in pops.items():
        result["E2"][f"{key[0]}/{key[1]}"] = {}
        for tau in (3.0, 10.0):
            c = run_cell11(pop, tau=tau, alpha=a_star, R=R_e, scores=("S0",), tag=f"E2/{key}/tau{tau}", keep_per_rep=False)
            result["E2"][f"{key[0]}/{key[1]}"][str(tau)] = c
            print_main_table(f"E2 {key[0]}/{key[1]} τ={tau}", c, methods=("cp", "cpg", "cb", "fix0.1", "vt0", "topk0.1", "topk0.2"))
    # E3：官方划分
    result["E3"] = {f"{k[0]}/{k[1]}": e3_official(p, a_star) for k, p in pops.items()}
    # 变更 1 A2 第 4 条：xmod 的 CB 在官方 test 上阈值弃权、接受集为空或经验违约率 > α* → 写「一次部署中没有复现」
    result["E3_cb_not_reproduced"] = {}
    for m in MATCHERS:
        v = result["E3"][f"{m}/xmod"]["cb"]
        result["E3_cb_not_reproduced"][m] = bool(v.get("threshold_abstain") or v.get("empty_accept")
                                                 or not _le(v.get("viol_rate"), a_star))
    print("\nE3 官方划分（一次部署实现，不称满足率）：")
    for name, d in result["E3"].items():
        print(f"  {name}: " + "  ".join(f"{k}={_e3_text(v)}" for k, v in d.items()
                                        if k in ("cp", "cpg", "cb", "fix0.1", "vt0", "topk0.1", "topk0.2")))
    # E4：外层场景 bootstrap（只做 xmod）
    result["E4"] = {}
    for m in MATCHERS:
        result["E4"][m] = e4_outer(pops[(m, "xmod")], a_star, B_outer, R_inner)
        s = result["E4"][m]["summary"]
        print(f"\nE4 {m}（外层 B={B_outer}，内层 R={R_inner}）：Δsat(CB−CP) 均值 {f3(s['dsat_cp']['mean'])} "
              f"[{f3(s['dsat_cp']['q025'])}, {f3(s['dsat_cp']['q975'])}]；Δsat(CB−CP_g) {f3(s['dsat_cpg']['mean'])} "
              f"[{f3(s['dsat_cpg']['q025'])}, {f3(s['dsat_cpg']['q975'])}]；sat(CB) {f3(s['sat_cb']['mean'])}；abst(CB) {f3(s['abst_cb']['mean'])}")
    # §7：C1
    result["C1"] = c1_test(inputs)
    print("  E3 中 xmod 的 CB 没有复现（变更 1 A2 第 4 条）：" + "  ".join(f"{m}: {v}" for m, v in result["E3_cb_not_reproduced"].items()))
    print("\n§7 C1：ΔECE_w10 = ECE(xmod) − ECE(same)（代理真值下红外 query 与同源可见光 query 的校准差异，变更 1 A3）")
    for m, d in result["C1"].items():
        mn = d["main_3px"]
        print(f"  {m}: Δ {mn['delta_ece_w10']:+.4f} [{mn['ci_lower']:+.4f}, {mn['ci_upper']:+.4f}] → "
              f"{'成立' if d['holds'] else '不成立'}；5 px 敏感性 Δ {d['sensitivity_5px']['delta_ece_w10']:+.4f}，下界 {d['sensitivity_5px']['ci_lower']:+.4f}；"
              f"same 的 ECE {d['sides']['same']['ece_w10']:.4f}（置信度−正确率 {d['sides']['same']['conf_minus_acc_3px']:+.4f}）；"
              f"3 px 与 5 px 结论{'一致' if d['robust_to_correct_threshold'] else '不同 → 写「对正确阈值不稳健」'}")
    return result


# --------------------------------------------------------------------------- #
# 阶段：E9（HPatches 桥接）
# --------------------------------------------------------------------------- #
def stage_e9(main_json, d_json, meta, R=T7.R_D):
    inputs = {m: T7.load_inputs(m) for m in MATCHERS}
    T7.check_cross_matcher(inputs)
    T9.guard_t7_consistency(main_json, inputs)
    alpha = main_json["alpha_star"]
    result = dict(meta=meta, alpha=alpha, cells={})
    for m in MATCHERS:
        pop = T7.build_pop(inputs[m], 16)
        ref = d_json["D6"]["19"][m]["per_rep"]["S0"]
        result["cells"][m] = {}
        for ms in (15, 10):
            c = run_cell11(pop, tau=T7.TAU, alpha=alpha, n_T=19, n_F=T7.N_F, R=R, seed0=T7.SEED0, min_scenes=ms, scores=("S0",),
                           methods=ALL_METHODS, tag=f"E9/{m}/min{ms}")
            if ms == 15:
                for k in T9.T7_METHODS:
                    a = c["per_rep"]["S0"][k]["q"]
                    b = ref[k]["q"][:R]
                    if not T9._nan_eq(a, b):
                        raise SystemExit(f"E9 检查失败：{m} 的 {k} 在 min_scenes=15 时的逐轮 q 与 T7 D6（n_T=19）不一致，停下报告")
                c["matches_t7_d6"] = True
            print_main_table(f"E9 {m} n_T=19 min_scenes={ms}", c, methods=("cp", "cpg", "cb", "fix0.5", "vt0", "topk0.2"))
            result["cells"][m][str(ms)] = c
    print("\nE9：min_scenes=15 的四种方法逐轮 q̂ 与 T7 D6 一致（两个匹配器）。")
    return result


# --------------------------------------------------------------------------- #
# 阶段：E10（残余偏移，只用图像）
# --------------------------------------------------------------------------- #
def best_shift_fast(a, b, maxshift=24, step=2):
    """与 t8_llvip_audit.best_shift 相同的量（梯度幅值的归一化互相关，±maxshift，步长 step），用 matchTemplate 一次算完所有平移。"""
    import cv2

    h, w = a.shape
    m = maxshift
    ac = np.ascontiguousarray(a[m:h - m, m:w - m], dtype=np.float32)
    res = cv2.matchTemplate(np.ascontiguousarray(b, dtype=np.float32), ac, cv2.TM_CCOEFF_NORMED)
    offs = np.arange(-m, m + 1, step)
    sub = res[np.ix_(m + offs, m + offs)]               # 行 = dy，列 = dx，与 t8 的迭代顺序一致
    i = int(np.argmax(sub))
    dy, dx = offs[i // len(offs)], offs[i % len(offs)]
    return int(dx), int(dy), float(sub.flat[i]), float(res[m, m])


def stage_e10(meta, zip_path=IDX.ZIP):
    import cv2

    import t8_llvip_audit as T8

    _meta, rows = IDX.load_index()
    use = [r for r in rows if r["j"] % 8 == 0 and r["j"] <= 72]
    if len(use) != N_SCENES * 10:
        raise SystemExit(f"E10 取帧数 {len(use)} != 260")
    per_scene = {}
    check = None
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as z:
        for i, r in enumerate(use):
            vis = T8.read_img(z, r["vis"], cv2.IMREAD_COLOR)
            ir = T8.read_img(z, r["ir"], cv2.IMREAD_UNCHANGED)
            irg = ir if ir.ndim == 2 else cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
            visg = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)
            if visg.shape != irg.shape:
                raise SystemExit(f"{r['pair_id']}：可见光与红外尺寸不同")
            ga, gb = T8.grad_mag(visg), T8.grad_mag(irg)
            dx, dy, nb, nz = best_shift_fast(ga, gb)
            if check is None:                                   # 第一帧与 t8 的实现逐项对照
                dx0, dy0, nb0, nz0 = T8.best_shift(ga, gb, 24, step=2)
                check = dict(pair_id=r["pair_id"], fast=[dx, dy, nb, nz], t8=[dx0, dy0, float(nb0), float(nz0)],
                             same_shift=bool((dx, dy) == (dx0, dy0)), ncc_abs_diff=abs(nb - nb0))
                if not (check["same_shift"] or check["ncc_abs_diff"] < 1e-3):
                    raise SystemExit(f"E10 检查失败：快速实现与 t8_llvip_audit.best_shift 不一致：{check}")
            per_scene.setdefault(r["prefix"], []).append(dict(pair_id=r["pair_id"], j=r["j"], dx=dx, dy=dy, ncc_best=nb, ncc_zero=nz))
            if (i + 1) % 20 == 0:
                log(f"  E10 {i + 1}/{len(use)}  {time.time() - t0:.0f}s")
    summ = {}
    for p, fr in per_scene.items():
        dxs, dys = np.array([f["dx"] for f in fr]), np.array([f["dy"] for f in fr])
        mag = np.hypot(dxs, dys)
        summ[p] = dict(n_frames=len(fr), median_dx=float(np.median(dxs)), median_dy=float(np.median(dys)),
                       median_magnitude=float(np.median(mag)), median_ncc_best=float(np.median([f["ncc_best"] for f in fr])),
                       median_ncc_zero=float(np.median([f["ncc_zero"] for f in fr])))
    mags = np.array([v["median_magnitude"] for v in summ.values()])
    thr_orig = 5.0 / (IDX.W / 1280.0)
    result = dict(meta=meta, check_vs_t8=check, per_scene=summ, frames=per_scene,
                  summary=dict(n_scenes=len(summ), median_of_scene_medians=float(np.median(mags)), max_scene_median=float(mags.max()),
                               tau_in_original_px=thr_orig, n_scenes_median_over_tau=int((mags > thr_orig).sum()),
                               maxshift=24, step=2, frames_j="0,8,...,72"))
    print("\nE10 残余偏移（原图坐标，梯度 NCC，±24 px，步长 2；每场景 10 帧的中位数）")
    print(f"  场景数 {len(summ)}；各场景中位偏移幅度的中位数 {result['summary']['median_of_scene_medians']:.2f} px，最大 {result['summary']['max_scene_median']:.2f} px；"
          f"超过 τ={thr_orig:.2f} px（原图）的场景 {result['summary']['n_scenes_median_over_tau']} 个")
    print(f"  与 t8_llvip_audit.best_shift 的对照（首帧）：{check}")
    return result


# --------------------------------------------------------------------------- #
# 合成总体与自检
# --------------------------------------------------------------------------- #
def synthetic_inputs(seed=0):
    """用真实索引的 pair_id / 场景 / j / s 生成合成的 4 份输入。数字不入论文。"""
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
    for i, (m, mod) in enumerate([(m, mod) for m in MATCHERS for mod in MODS]):
        rng = np.random.default_rng(seed * 100 + i)
        u = rng.normal(0, 1.2, N_SCENES)[scene]
        diff = 1.0 if mod == "xmod" else 0.0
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
                   viol=(~(err <= TAU)).astype(float), kind=np.array([mod] * len(rows), dtype=object),
                   hist_n=np.array(hn, dtype=object), hist_c=np.array(hc, dtype=object), hist_c5=np.array(hc5, dtype=object))
        out[(m, mod)] = dict(run_id=f"SYNTHETIC/{m}/{mod}", sha="", pair_ids=pair_ids, scene=scene, conf=conf,
                             inl=np.clip(conf + rng.normal(0, 0.1, len(rows)), 0, 1), logn=np.log(n_match), err=err, s_h=s_h, j=j,
                             train=train, scene_names=scene_names, scene_train=scene_train, raw=raw)
    return out


def selftest():
    fails = []

    def check(name, cond, info=""):
        print(("  ok   " if cond else "  FAIL ") + name + (f"  {info}" if info and not cond else ""))
        if not cond:
            fails.append(name)

    print("run_t11 自检（不读真实数据）")
    check("min_scenes 规则：⌈19/2⌉ = 10，⌈29/2⌉ = 15", MIN_SCENES == 10 and int(math.ceil(29 / 2)) == 15)
    # 1. select_all_ms 在 min_scenes=15 时与 run_t7.select_all 逐项相同
    ok_q = ok_why = True
    for seed in range(12):
        rg = np.random.default_rng(seed)
        n_cl = 19 if seed % 2 == 0 else 29
        cl = np.repeat(np.arange(n_cl), 80)
        s = rg.uniform(size=n_cl * 80) ** (1 + seed % 3)
        if seed >= 6:        # 簇间评分有系统性差异：接受集覆盖的簇数随阈值逐步增加，场景门槛才起作用
            s = np.clip(0.4 * s + np.linspace(0.0, 0.6, n_cl)[cl], 0.0, 1.0)
        v = (rg.uniform(size=n_cl * 80) < 0.03 + 0.25 * s ** 2).astype(float)
        a, ca = T7.select_all(s, v, cl, ALPHA, DELTA, 44, 60, np.random.default_rng(seed + 100))
        b, cb_ = select_all_ms(s, v, cl, ALPHA, DELTA, 44, 60, np.random.default_rng(seed + 100), 15)
        for k in a:
            ok_q &= (a[k][0] == b[k][0])
            ok_why &= (a[k][1] == b[k][1] or (a[k][1] == "no_candidate" and b[k][1] == "no_eligible_candidate" and k in ("cpg", "cb")))
        ok_q &= np.array_equal(ca, cb_)
    check("select_all_ms(min_scenes=15) 与 run_t7.select_all 的 q、cmin 逐项相同（12 组，簇数 19 与 29）", ok_q)
    check("原因字符串一致，仅 CP_g / CB 的 no_candidate 改名 no_eligible_candidate", ok_why)
    # 构造：29 个簇，簇 c 的评分都等于 0.6·c/29，簇 ≥ 10 全部违约。min_scenes=10 时 [0.186, 0.207) 内的候选合资格；=15 时没有候选在违约出现之前
    cl = np.repeat(np.arange(29), 80)
    s = np.repeat(0.6 * np.arange(29) / 29.0, 80)
    v = (cl >= 10).astype(float)
    o10, _ = select_all_ms(s, v, cl, ALPHA, DELTA, 44, 40, np.random.default_rng(3), 10)
    o15, _ = select_all_ms(s, v, cl, ALPHA, DELTA, 44, 40, np.random.default_rng(3), 15)
    differ10 = bool(o10["cb"][0] is not None and o15["cb"][0] is None and o10["cpg"][0] is not None and o15["cpg"][0] is None)
    check("min_scenes=10 与 15 给出不同的 q（构造例：10 时有阈值，15 时全拒答；参数确实生效）", differ10, f"(10: {o10['cb']}, 15: {o15['cb']})")
    # 2. 零候选的原因
    cl = np.repeat(np.arange(19), 80)
    s = np.repeat(np.arange(1, 20) / 20.0, 80)
    out, _ = select_all_ms(s, np.zeros(len(s)), cl, ALPHA, DELTA, 44, 40, np.random.default_rng(1), 25)
    check("没有合资格候选（min_scenes=25 > 簇数）：CP_g、CB 全拒答，原因 no_eligible_candidate；CP 仍有阈值",
          out["cb"] == (None, "no_eligible_candidate") and out["cpg"] == (None, "no_eligible_candidate") and out["cp"][0] is not None, str(out))
    # 3. 合成总体：run_cell11 与 T7.run_cell 在 min_scenes=15 时逐轮 q 相同（含 S1）
    inp = synthetic_inputs(0)
    pops = build_pops(inp)
    pop = pops[("lightglue_superpoint", "xmod")]
    R = 4
    mine = run_cell11(pop, alpha=ALPHA, R=R, B=60, min_scenes=15, scores=("S0", "S1"), tag="selftest")
    ref = T7.run_cell(pop, tau=TAU, alpha=ALPHA, n_T=N_T, n_F=N_F, R=R, B=60, seed0=SEED0)
    same = all(T9._nan_eq(mine["per_rep"][s_][k]["q"], ref["per_rep"][s_][k]["q"]) for s_ in ("S0", "S1") for k in T9.T7_METHODS)
    check("run_cell11 与 run_t7.run_cell 在同一总体、同一种子、min_scenes=15 时的逐轮 q 相同（S0 与 S1，4 种方法，4 轮）", same)
    check("方法集合完整：13 种方法 × S0/S1", set(mine["per_rep"]["S0"]) == set(ALL_METHODS) and set(mine["per_rep"]["S1"]) == set(ALL_METHODS))
    check("per_rep 含 ncl、nseq", "ncl" in mine["per_rep"]["S0"]["cb"] and "nseq" in mine["per_rep"]["S0"]["cb"])
    # 4. 判据函数的小例子
    cov_star = pop_oracle(pop, TAU, ALPHA)
    j = judge_matcher(mine, cov_star, ALPHA, True)
    check("judge_matcher 返回 F、L1–L4、改善通过与 G2 条款 1",
          all(k in j for k in ("feasible", "L1", "L2", "L2_U", "L2b", "L3", "L4", "improve_pass", "g2_clause1")))
    check("簇资格诊断存在且在 [0, 1]", "elig_diag_S0" in mine and 0.0 <= mine["elig_diag_S0"]["frac_rounds_with_eligible_safe_point"] <= 1.0
          and len(mine["elig_diag_S0"]["per_rep"]["exists"]) == R)
    # 簇资格诊断的逐点暴力重算（每轮、每个网格点直接数）
    S0p, vp = 1.0 - pop.conf, viol_of(pop)
    ok_d = True
    for r in range(R):
        rng = np.random.default_rng(np.random.SeedSequence(SEED0 + r).spawn(4)[0])
        T_sc = np.arange(pop.n_scenes)[rng.integers(0, pop.n_scenes, N_T)]
        rows_T, cl_T = T7.gather(pop, T_sc)
        best, any_ = 0.0, False
        for q in GRID[::5]:
            kT = (S0p[rows_T] <= q)
            keepP = S0p <= q
            if kT.sum() >= default_min_kept(ALPHA, DELTA) and len(np.unique(cl_T[kT])) >= 15 and keepP.any() and vp[keepP].mean() <= ALPHA:
                any_, best = True, max(best, keepP.mean())
        got_e, got_c = mine["elig_diag_S0"]["per_rep"]["exists"][r], mine["elig_diag_S0"]["per_rep"]["max_cov"][r]
        ok_d &= (not any_ or got_e) and (got_c >= best - 1e-12)          # 粗网格是细网格的子集：细网格的结果只能更大
    check("簇资格诊断：与逐点暴力计数一致（粗网格结果 ≤ 细网格结果）", ok_d)
    full_ok = True
    for r in range(2):
        rng = np.random.default_rng(np.random.SeedSequence(SEED0 + r).spawn(4)[0])
        T_sc = np.arange(pop.n_scenes)[rng.integers(0, pop.n_scenes, N_T)]
        rows_T, cl_T = T7.gather(pop, T_sc)
        best, any_ = 0.0, False
        for q in GRID:
            kT = (S0p[rows_T] <= q)
            keepP = S0p <= q
            if kT.sum() >= default_min_kept(ALPHA, DELTA) and len(np.unique(cl_T[kT])) >= 15 and keepP.any() and vp[keepP].mean() <= ALPHA:
                any_, best = True, max(best, keepP.mean())
        full_ok &= (mine["elig_diag_S0"]["per_rep"]["exists"][r] == any_) and abs(mine["elig_diag_S0"]["per_rep"]["max_cov"][r] - best) < 1e-12
    check("簇资格诊断：前 2 轮与全网格暴力计数完全相同", full_ok)

    def fake_cell(sat=0.9, abst=0.0, cov=0.2, U=0.18, n_nonabst=1000, R_mean=0.05, cap=2.0, d=0.1, lo=0.08, gw=0.1):
        cb = dict(sat=sat, sat_lo=sat - 0.02, sat_hi=sat + 0.02, abst=abst, cov=cov, U=U, n_nonabst=n_nonabst, sat_nonabst=sat,
                  R_mean=R_mean, cap_err_mean=cap, abst_why={})
        dd = dict(mean=d, lo=lo, hi=d + 0.02, G_work=gw, G_abst=d - gw)
        return dict(S0=dict(cb=cb, cp=dict(sat=sat - d), cpg=dict(sat=sat - d), delta_sat_cb_vs=dict(cp=dd, cpg=dd)),
                    params=dict(pop_viol_rate=0.3, pop_cap_err_mean=10.0))

    jg = judge_matcher(fake_cell(), 0.25, ALPHA, True)
    check("判据例 1：全部达标 → 改善通过且 G2 条款 1 达标", jg["improve_pass"] and jg["g2_clause1"])
    j_inf = judge_matcher(fake_cell(), 0.25, ALPHA, False)
    check("A1 第 1 条：不可行 → 不通过（即使 L1–L2b 都成立）", not j_inf["improve_pass"] and j_inf["L1"] and j_inf["L2"])
    j_u = judge_matcher(fake_cell(cov=0.064, U=0.034), 0.04, ALPHA, True)
    check("A1 第 2 条：复核反例（cov 0.064、U 0.034）→ L2 不过", not j_u["L2"] and j_u["L2_cov"] and not j_u["L2_U"])
    j_nan = judge_matcher(fake_cell(abst=1.0, cov=0.0, U=0.0, n_nonabst=0, R_mean=float("nan"), cap=float("nan"),
                                    d=float("nan"), lo=float("nan"), gw=float("nan")), 0.25, ALPHA, True)
    check("A1 第 3 条：NaN 一律不过（全拒答）", not any(j_nan[k] for k in ("L1", "L2", "L2b", "L4", "improve_pass")))
    j_l3 = judge_matcher(fake_cell(sat=0.60, d=0.10, lo=0.08), 0.25, ALPHA, True)
    check("A2：sat(CB)=0.60、CP=0.50 → 改善通过但 G2 条款 1 不达标", j_l3["improve_pass"] and not j_l3["g2_clause1"])
    g = lambda a, b: g2_mechanical({"a": a, "b": b})  # noqa: E731
    T_, F_ = dict(improve_pass=True, g2_clause1=True, L3=True), dict(improve_pass=False, g2_clause1=False, L3=False)
    I_ = dict(improve_pass=True, g2_clause1=False, L3=False)
    check("g2_mechanical：按 G2 条款 1 达标数取 2→继续、1→限于该匹配器、0→降级；改善但未接近名义单列",
          g(T_, T_)["branch"] == "继续" and g(T_, F_)["branch"].startswith("继续，") and g(F_, F_)["branch"] == "降级"
          and g(I_, I_)["branch"] == "降级" and g(I_, F_)["improve_but_not_nominal"] == ["a"] and g(I_, I_)["n_improve_pass"] == 2)
    check("W3 的 CB 一侧：U < 0.05 时不满足", cb_w3_ok(fake_cell()) and not cb_w3_ok(fake_cell(U=0.04)))
    # 5. 总体构造
    sp20, sp5 = sub_pop(pop, pop.j % 4 == 0, 20), sub_pop(pop, pop.j % 16 == 0, 5)
    check("嵌套子集大小：m=20 → 520 行、m=5 → 130 行，且 m=5 ⊂ m=20", sp20.n == 520 and sp5.n == 130 and set(np.unique(sp5.j)) <= set(np.unique(sp20.j)))
    pb = resample_pop(pop, np.array([0, 0, 1]))
    check("resample_pop：重复场景是不同的簇（3 个场景、240 行）", pb.n_scenes == 3 and pb.n == 240 and len(pb.scene_rows[0]) == 80 and len(pb.scene_rows[1]) == 80)
    # 6. 可行性规则只看总体
    feas = feasibility(pops)
    check("可行性规则返回 α* 与每个匹配器的 cov*", feas["alpha_star"] in (ALPHA, ALPHA_FALLBACK) and set(feas["cov_star"]) == set(MATCHERS))
    # 7. E3、E4（小）、C1
    e3 = e3_official(pop, ALPHA)
    check("E3 返回全部方法", set(e3) == set(ALL_METHODS))
    e4 = e4_outer(pop, ALPHA, 3, 4)
    check("E4：3 个外层 × 4 轮", len(e4["per_b"]) == 3 and "dsat_cp" in e4["summary"])
    c1 = c1_test(inp, B=50)
    check("C1：两个匹配器各有主判据与 5 px 敏感性", all("main_3px" in v and "sensitivity_5px" in v for v in c1.values()))
    # 8. 分组
    names, masks, rho = make_groups11(pop)
    check("分组：3 个 s 档 + train/test + 26 场景 + all = 32", len(names) == 32 and len(masks) == 32 and len(rho) == 32)
    check("s 三档互不重叠且覆盖全部行", sum(mk.sum() for mk in masks[:3]) == pop.n)
    # 9. E6 曲线与 E8
    cv = curves_all(pop)
    check("E6：oracle ≤ AURC", cv["aurc_viol_oracle"] <= cv["aurc_viol"] + 1e-12)
    print("全部通过" if not fails else f"失败 {len(fails)} 项：{fails}")
    return not fails


# --------------------------------------------------------------------------- #
def parse_runs(lst):
    runs = {}
    for m, mod, rid in lst or []:
        if m not in MATCHERS or mod not in MODS:
            raise SystemExit(f"--run 参数不对：{m} {mod}")
        if (m, mod) in runs:
            raise SystemExit(f"--run {m} {mod} 重复")
        runs[(m, mod)] = rid
    return runs


def write_out(result, prefix, synthetic):
    out_dir = os.path.join(ROOT, "results", "tables")
    os.makedirs(out_dir, exist_ok=True)
    pre = f"{prefix}_SYNTHETIC" if synthetic else prefix
    path = os.path.join(out_dir, f"{pre}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    dump_json(result, path)
    with open(path + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{sha256_file(path)}  {os.path.basename(path)}\n")
    print(f"\n结果已写入 {os.path.relpath(path, ROOT)}（sha256 {sha256_file(path)[:16]}…）")
    return path


ATTEMPTS = os.path.join(ROOT, "results", "tables", "t11_attempts.jsonl")


def registered(stage, args, info, fn):
    """变更 1 A9 第 1 条：分析阶段的运行登记。fn() 返回 (结果, 前缀)；写出后登记 end。"""
    key = f"analysis/{stage}"
    aid, prev = MATCH.attempt_start(ATTEMPTS, key, args.technical_rerun, info)
    try:
        res, prefix = fn()
        res["meta"]["attempt_id"] = aid
        res["meta"]["previous_attempts"] = prev
        res["meta"]["technical_rerun"] = args.technical_rerun
        path = write_out(res, prefix, False)
    except BaseException as e:
        MATCH.attempt_end(ATTEMPTS, key, aid, "failed", error=f"{type(e).__name__}: {str(e)[:200]}")
        raise
    MATCH.attempt_end(ATTEMPTS, key, aid, "complete", output=os.path.relpath(path, ROOT), output_sha256=sha256_file(path))
    return path


def check_main_json(main_path, main_json, blob, prereg_commit, inputs_sha, synthetic):
    """secondary 的守卫：main 结果文件的 SHA256（与旁注文件一致）、脚本 blob、输入 sha256、预注册 commit、库 tree。"""
    check_no_void(main_path)
    side = main_path + ".sha256"
    if not synthetic:
        if not os.path.isfile(side) or open(side, encoding="utf-8").read().split()[0] != sha256_file(main_path):
            raise SystemExit("守卫失败：main 结果文件的 SHA256 与旁注文件不一致（或缺旁注文件）")
    mm = main_json["meta"]
    if mm.get("stage") != "main" or bool(mm.get("synthetic")) != bool(synthetic):
        raise SystemExit("守卫失败：--main-json 不是对应的 main 结果")
    if synthetic:
        return
    for k, want in (("script_blob", blob), ("prereg_commit", prereg_commit), ("input_sha256", inputs_sha), ("lib_tree", T7.lib_trees())):
        if mm.get(k) != want:
            raise SystemExit(f"守卫失败：main 结果的 meta.{k} 与本次运行不一致")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--R", type=int, default=0, help="仅 --synthetic：重抽样次数")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--stage", choices=["main", "secondary", "e9", "e10"], default=None)
    ap.add_argument("--run", nargs=3, action="append", metavar=("MATCHER", "MODALITY", "RUN_ID"))
    ap.add_argument("--t7-main", default=None)
    ap.add_argument("--t7-d", default=None)
    ap.add_argument("--main-json", default=None)
    ap.add_argument("--technical-rerun", default=None, help="技术失败后重跑某阶段的原因（写入登记与 meta；变更 1 A9）")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.R and not args.synthetic:
        ap.error("--R 只允许与 --synthetic 同用（真实运行的重抽样次数由预注册固定）")
    check_no_void(args.t7_main, args.t7_d, args.main_json)

    if args.synthetic:
        R = args.R or 6
        inputs = synthetic_inputs(0)
        pops = build_pops(inputs)
        meta = meta_block("main", args, None, None, None, {})
        res = stage_main(pops, meta, R, R)
        mpath = write_out(res, "t11_main", True)
        meta2 = meta_block("secondary", args, None, None, None, {})
        res2 = stage_secondary(pops, inputs, meta2, res["alpha_star"], R, 3, 4)
        write_out(res2, "t11_secondary", True)
        return

    if args.stage == "e10":
        prereg_commit, head, blob = guard(need_t7=False)
        meta = meta_block("e10", args, prereg_commit, head, blob, {}, extra=dict(zip_sha256=None))
        registered("e10", args, dict(git_head=head, script_blob=blob), lambda: (stage_e10(meta), "t11_e10"))
        return
    if args.stage == "e9":
        if not (args.t7_main and args.t7_d):
            ap.error("--stage e9 需要 --t7-main 与 --t7-d")
        prereg_commit, head, blob = guard()
        main_json = load_t7_main(args.t7_main)
        d_json = T9.load_t7_json(args.t7_d, T7_D_SHA)
        meta = meta_block("e9", args, prereg_commit, head, blob, {}, extra=dict(t7_main_sha256=T7_MAIN_SHA, t7_d_sha256=T7_D_SHA))
        registered("e9", args, dict(git_head=head, script_blob=blob), lambda: (stage_e9(main_json, d_json, meta), "t11_e9"))
        return

    if not (args.check_only or args.stage):
        ap.error("需要 --selftest、--synthetic、--check-only 或 --stage")
    if not args.t7_main:
        ap.error("需要 --t7-main（守卫：库 tree hash 与 T7 主结果一致）")
    prereg_commit, head, blob = guard(require_script_committed=True)
    load_t7_main(args.t7_main)
    runs = parse_runs(args.run)
    inputs, _idx_meta, idx_sha = load_llvip(runs, prereg_commit, _git("rev-parse", f"HEAD:{MATCH_SCRIPT}").stdout.strip())
    inputs_sha = {f"{k[0]}/{k[1]}": v["sha"] for k, v in inputs.items()}
    inputs_sha["index"] = idx_sha
    pops = build_pops(inputs)
    if args.check_only:
        print("守卫通过：预注册与 T11 脚本、索引已提交且未改动；run_t7.py、run_t9.py 与 T7/T9 运行时相同；库 tree hash 与 T7 主结果一致；"
              "4 份 pairs.csv 各 2080 行，pair_id、s_h、official_split、seq_id 与索引一致，manifest 状态完整且与当前脚本、索引、预注册对应。")
        for k, p in pops.items():
            print(f"  {k[0]}/{k[1]}: {p.n} 行，{p.n_scenes} 个场景，每场景 {sorted(set(len(r) for r in p.scene_rows))} 行")
        return
    meta = meta_block(args.stage, args, prereg_commit, head, blob, inputs_sha,
                      extra=dict(runs={f"{k[0]}/{k[1]}": v for k, v in runs.items()}))
    info = dict(git_head=head, script_blob=blob, input_sha256=inputs_sha)
    if args.stage == "main":
        registered("main", args, info, lambda: (stage_main(pops, meta, R_MAIN, R_MAIN), "t11_main"))
    else:
        if not args.main_json:
            ap.error("--stage secondary 需要 --main-json（main 已完成并写入 06 之后才能运行）")
        with open(args.main_json, encoding="utf-8") as f:
            main_json = json.load(f)
        check_main_json(args.main_json, main_json, blob, prereg_commit, inputs_sha, False)
        meta["main_json_sha256"] = sha256_file(args.main_json)
        registered("secondary", args, dict(info, main_json_sha256=meta["main_json_sha256"]),
                   lambda: (stage_secondary(pops, inputs, meta, main_json["alpha_star"], R_SEC, E4_B_OUTER, E4_R_INNER),
                            "t11_secondary"))


if __name__ == "__main__":
    main()
