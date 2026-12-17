# -*- coding: utf-8 -*-
"""T17：DOTA 确认性实验的分析脚本。

**定义、判据、参数、写法全部以预注册为准，本脚本只实现，不决定**：
    pre-specified-dota-protocol（含变更 1 的 B1–B13）

阶段（在 d2-reliability/ 下，PYTHONIOENCODING=utf-8）：
    --selftest                         不读真实数据（含与 run_t7.select_all 的逐项等价检查、COND_T、冻结的 S1、选择规则、G2b 档位）
    --synthetic [--R n]                用合成总体走通 pilot 之外的全部阶段（输出带 _SYNTHETIC，不得入论文）
    --stage pilot     --run pilot <匹配器> <run_id> ×2        只算 §3 第 2 条的量 + B4 的选择频率；写 configs/t17_frozen.json
    --stage main      --run main <匹配器> <run_id> ×2         可行性 + §6 判据 + COND_T + E5–E8 + B6/B9 的诊断
    --stage secondary --run main … ×2 --run e9 … ×2 --run devcal … ×2 --main-json M     E1–E4、E9、E10、§10 的机械条件、G2b
    --stage c1        --run main … ×2 --run twin … ×2 --main-json M                    §8（C1-D）

只运行一次；发现 bug 先停下，在 06 记录，修好后从头重跑受影响的全部阶段，保留第一次的输出（预注册 §11）。
test 一侧的输出只写 JSON，不在日志里逐对打印。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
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
import run_t17_match as M17  # noqa: E402
import t17_dota_index as IDX  # noqa: E402
from d2r.analysis import v1 as V1  # noqa: E402
from d2r.analysis.v2prime import CLIP_Q, CONST_SD, LogisticScore, load_pairs_csv  # noqa: E402
from d2r.calibration.cluster import estimate_deff  # noqa: E402
from d2r.calibration.split_conformal import default_min_kept  # noqa: E402
from d2r.metrics.risk_coverage import aurc, cap_error  # noqa: E402

PREREG = IDX.PREREG
ME = "d2-reliability/scripts/run_t17.py"
ME_MATCH = M17.ME
ME_IDX = M17.ME_IDX
GUARD_FILES = [ME, ME_MATCH, ME_IDX, "d2-reliability/data/index/t17_dev_manifest.json"]
LIB_PATHS = ["d2-reliability/d2r/calibration", "d2-reliability/d2r/analysis", "d2-reliability/d2r/degradation",
             "d2-reliability/configs/degradation.yaml"]
# T11 运行时的脚本 SHA256（`06` §18、复核提示词）：本脚本 import 它们，不得改动
REUSED_SHA = {
    "d2-reliability/scripts/run_t7.py": T9.T7_SCRIPT_SHA,
    "d2-reliability/scripts/run_t11.py": "7ddd87bb4f79e83fd1b91cfd4b73e052f786ef5759bb6d689d6757471ec0bdfa",
    "d2-reliability/scripts/run_t11_match.py": "7b20466ae59a412c9b4097eebdb5491289911c761d5ac7cf0574b743b1a92b57",
    "d2-reliability/scripts/t11_llvip_index.py": "bc5dbc865d5426df4a5e6e042bdc8864893a191b96516077a8d5d76c70e49b83",
}
T9_COMMIT = T11.T9_COMMIT

# ---- 参数（§4、§5、§9、B4、B7）----
GRID = T7.GRID
MATCHERS = M17.MATCHERS
CONDS = IDX.CONDS
ALPHA, DELTA = 0.10, 0.10
TAU, TAU_SENS = 3.0, 5.0
N_T, N_F = 29, 15
MIN_SCENES = 15
B_BOOT = 400
SEED0 = 20261200
R_MAIN, R_SEC = 1000, 500
M_MAIN = 80
FEAS_COV = 0.05                                          # F：cov*(α*) ≥ 0.05
E3_SEED = SEED0 + 30_000_000
E4_B_OUTER, E4_R_INNER = 200, 200
E4_SEED_OUTER, E4_SEED_INNER = SEED0 + 50_000_000, SEED0 + 51_000_000
E4_MAX_NONPOS = 5                                        # B7：200 次中 Δ ≤ 0 的次数不超过 5
E5_SEED, E5_B = SEED0 + 60_000_000, 1000
PILOT_SEED, PILOT_B = SEED0 + 70_000_000, 1000
C1_SEED, C1_B = SEED0 + 90_000_000, 1000
NT_LIST = (19, 58, 116)                                  # E10
ALL_METHODS = T11.ALL_METHODS
MAIN_TABLE = ("all", "fix0.5", "fix0.1", "vt0", "topk0.1", "topk0.2", "cp", "cpg", "cb")      # + COND_T（单独算）
S_CANDS = IDX.S_CANDIDATES
KINDS = ("gaussian_noise", "motion_blur", "low_light", "jpeg", "low_resolution")
CLASSES = ("clean",) + KINDS
TWIN_K = IDX.TWIN_K
CSTD_CUT = 15.0
W3_FIXED = T11.W3_FIXED


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def f3(x):
    return T11.f3(x)


jdefault = T11.jdefault


def dump_json(obj, path, exclusive=False):
    with open(path, "x" if exclusive else "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=jdefault)


# --------------------------------------------------------------------------- #
# 守卫（B12）
# --------------------------------------------------------------------------- #
def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def sha256_file(p):
    return T7.sha256_file(p)


def _committed_clean(p):
    if not os.path.isfile(os.path.join(REPO, p)):
        raise SystemExit(f"守卫失败：缺少 {p}")
    if not _git("log", "-1", "--format=%H", "--", p).stdout.strip():
        raise SystemExit(f"守卫失败：{p} 尚未提交，拒绝运行")
    if _git("diff", "--quiet", "HEAD", "--", p).returncode != 0:
        raise SystemExit(f"守卫失败：{p} 相对 HEAD 有未提交的改动，拒绝运行")


def lib_state():
    return {p: _git("rev-parse", f"HEAD:{p}").stdout.strip() for p in LIB_PATHS}


def guard(stage, need_frozen=True):
    """预注册、T17 脚本、清单已提交且未改；T11 的复用脚本 SHA256 与 T11 运行时相同；库的 tree/blob 与冻结时相同。
    返回 (预注册 commit, HEAD, 本脚本 blob, 冻结文件内容 或 None)。"""
    _committed_clean(PREREG)
    for p in GUARD_FILES:
        _committed_clean(p)
    for p, want in REUSED_SHA.items():
        _committed_clean(p)
        if sha256_file(os.path.join(REPO, p)) != want:
            raise SystemExit(f"守卫失败：{p} 的 SHA256 与 T11 运行时不同")
    b9 = _git("rev-parse", f"HEAD:{T9.ME}").stdout.strip()
    if not b9 or b9 != _git("rev-parse", f"{T9_COMMIT}:{T9.ME}").stdout.strip():
        raise SystemExit(f"守卫失败：run_t9.py 与提交 {T9_COMMIT} 中的不同")
    _committed_clean(T9.ME)
    st = _git("status", "--porcelain", "--", "d2-reliability/d2r", "d2-reliability/scripts", "d2-reliability/configs").stdout.strip()
    if st:
        raise SystemExit(f"守卫失败：d2r、scripts 或 configs 下有未提交的改动：\n{st}")
    pc_ = _git("log", "-1", "--format=%H", "--", PREREG).stdout.strip()
    for p in LIB_PATHS:
        if _git("rev-parse", f"{pc_}:{p}").stdout.strip() != _git("rev-parse", f"HEAD:{p}").stdout.strip():
            raise SystemExit(f"守卫失败：{p} 与预注册提交（{pc_[:8]}）时不同")
    fr = None
    if need_frozen:
        _committed_clean(IDX.FROZEN_REL)
        with open(IDX.FROZEN, encoding="utf-8") as f:
            fr = json.load(f)
        if fr["lib_state"] != lib_state():
            raise SystemExit("守卫失败：d2r 的 calibration / analysis / degradation 或 degradation.yaml 与冻结时不同")
        if fr["manifest_sha256"] != IDX.file_sha256(IDX.MANIFEST):
            raise SystemExit("守卫失败：开发集清单与冻结时不同")
    elif os.path.isfile(IDX.FROZEN):
        raise SystemExit("守卫失败：t17_frozen.json 已存在，pilot 阶段只运行一次")
    return (_git("log", "-1", "--format=%H", "--", PREREG).stdout.strip(), _git("rev-parse", "HEAD").stdout.strip(),
            _git("rev-parse", f"HEAD:{ME}").stdout.strip(), fr)


def check_no_void(*paths):
    T11.check_no_void(*paths)


# --------------------------------------------------------------------------- #
# 输入：pairs.csv + manifest（B12、§11 守卫 4）
# --------------------------------------------------------------------------- #
COND_INDEX = {c: i for i, c in enumerate(CONDS)}
COND_INDEX["twin_clean"] = len(CONDS)


def load_set(set_name, run_ids, prereg_commit, match_blob):
    """run_ids：{匹配器: run_id}。返回 {匹配器: 输入字典}（按索引行序，排除两个匹配器共同的解码失败场景）。"""
    idx_path = M17.SETS[set_name][0]
    meta, rows = IDX.load_index(idx_path)
    idx_sha = IDX.file_sha256(idx_path)
    mfs, csvs, excl, csv_sha_of = {}, {}, {}, {}
    for m in MATCHERS:
        if m not in run_ids:
            raise SystemExit(f"守卫失败：缺少 --run {set_name} {m}")
        rid = run_ids[m]
        check_no_void(rid)
        d_dir = os.path.join(ROOT, "results", "raw", rid)
        mpath, cpath = os.path.join(d_dir, "manifest.json"), os.path.join(d_dir, "pairs.csv")
        if not os.path.isfile(mpath) or not os.path.isfile(cpath):
            raise SystemExit(f"守卫失败：缺 {d_dir} 下的 manifest.json 或 pairs.csv")
        with open(mpath, encoding="utf-8") as f:
            mf = json.load(f)
        csv_sha = sha256_file(cpath)
        for k, want in (("status", "complete"), ("matcher", m), ("set", set_name), ("n_exceptions", 0), ("index_sha256", idx_sha),
                        ("prereg_commit", prereg_commit), ("match_script_blob", match_blob), ("pairs_csv_sha256", csv_sha)):
            if mf.get(k) != want:
                raise SystemExit(f"守卫失败：{rid} 的 manifest.{k} = {mf.get(k)!r}，应为 {want!r}")
        mfs[m], csvs[m], csv_sha_of[m] = mf, (cpath, csv_sha), csv_sha
        excl[m] = sorted(d["scene_key"] for d in mf["decode_failed_scenes"])
    return assemble(set_name, rows, {m: (run_ids[m], csv_sha_of[m], load_pairs_csv(csvs[m][0])) for m in MATCHERS}, excl)


def assemble(set_name, rows, loaded, excl):
    """loaded：{匹配器: (run_id, pairs_csv_sha256, 列字典)}；excl：{匹配器: 解码失败场景列表}。对齐索引、核对、做成输入字典。"""
    run_ids = {m: loaded[m][0] for m in MATCHERS}
    csvs = {m: (None, loaded[m][1]) for m in MATCHERS}
    if excl[MATCHERS[0]] != excl[MATCHERS[1]]:
        raise SystemExit(f"守卫失败：两个匹配器的解码失败场景不同：{excl}")
    excluded = set(excl[MATCHERS[0]])
    keep = [r for r in rows if r["scene_key"] not in excluded]
    row_ids = [r["row_id"] for r in keep]
    scene_names = sorted({r["scene_key"] for r in keep})
    scene_of = {k: i for i, k in enumerate(scene_names)}
    out = {}
    for m in MATCHERS:
        cpath, csv_sha = csvs[m]
        d = loaded[m][2]
        if len(d["pair_id"]) != len(row_ids) or len(set(d["pair_id"])) != len(row_ids) or set(d["pair_id"]) != set(row_ids):
            raise SystemExit(f"守卫失败：{run_ids[m]} 的 pair_id 集合与索引不一致（行数 {len(d['pair_id'])}，应为 {len(row_ids)}）")
        need = ("hist_n", "hist_c", "hist_c5", "s_h", "s_max", "sc", "crop_std", "design", "scene_key", "condition", "seq_id", "kind", "split",
                "match_exception", "deg_realized", "f_conf_mean", "f_inlier_ratio", "f_log_n", "error_px")
        for col in need:
            if col not in d:
                raise SystemExit(f"守卫失败：{run_ids[m]} 缺列 {col}")
        pos = {p: i for i, p in enumerate(d["pair_id"])}
        o = np.array([pos[p] for p in row_ids])
        g = {k: v[o] for k, v in d.items()}
        if (list(g["scene_key"]) != [r["scene_key"] for r in keep] or list(g["condition"]) != [r["condition"] for r in keep]
                or list(g["design"]) != [r["design"] for r in keep]):
            raise SystemExit(f"守卫失败：{run_ids[m]} 的 scene_key / condition / design 与索引不一致")
        if not (np.allclose(g["s_h"].astype(float), np.array([r["s"] for r in keep]), rtol=1e-9, atol=1e-12)
                and np.allclose(g["s_max"].astype(float), np.array([r["s_max"] for r in keep]), rtol=1e-9, atol=1e-12)):
            raise SystemExit(f"守卫失败：{run_ids[m]} 的 s_h / s_max 与索引不一致")
        for c in ("f_conf_mean", "f_inlier_ratio", "f_log_n"):
            if not np.all(np.isfinite(g[c])):
                raise SystemExit(f"守卫失败：{run_ids[m]} 的 {c} 含 NaN 或 inf：预注册没有规定缺失处理，停下报告")
        out[m] = dict(
            run_id=run_ids[m], sha=csv_sha, set=set_name, row_ids=row_ids, pair_keys=[r["pair_id"] for r in keep],
            scene=np.array([scene_of[r["scene_key"]] for r in keep]), scene_names=scene_names,
            cond=np.array([COND_INDEX[r["condition"]] for r in keep]), k=np.array([r["k"] for r in keep]),
            s_h=np.array([r["s"] for r in keep], float), s_max=np.array([r["s_max"] for r in keep], float),
            sc=np.array([r["sc"] for r in keep], float), twin_of=[r.get("twin_of") for r in keep],
            conf=g["f_conf_mean"], inl=g["f_inlier_ratio"], logn=g["f_log_n"], err=g["error_px"],
            crop_std=g["crop_std"].astype(float), deg_realized=g["deg_realized"],
            hist_n=g["hist_n"], hist_c=g["hist_c"], hist_c5=g["hist_c5"], excluded_scenes=sorted(excluded))
    a, b = out[MATCHERS[0]], out[MATCHERS[1]]
    if not (np.array_equal(a["crop_std"], b["crop_std"]) and list(a["deg_realized"]) == list(b["deg_realized"])):
        raise SystemExit(f"守卫失败：{set_name} 两个匹配器的 crop_std 或 deg_realized 不一致（同一批像素应相同）")
    return out


# --------------------------------------------------------------------------- #
# 总体
# --------------------------------------------------------------------------- #
def make_pop17(d, mask=None, m=M_MAIN):
    p = T7.Pop()
    sel = np.arange(len(d["err"])) if mask is None else np.nonzero(mask)[0]
    for a, k in (("conf", "conf"), ("inl", "inl"), ("logn", "logn"), ("error", "err"), ("s_h", "s_h"), ("j", "k"),
                 ("scene", "scene"), ("cond", "cond"), ("sc", "sc"), ("crop_std", "crop_std")):
        setattr(p, a, np.asarray(d[k])[sel])
    p.deg_realized = np.asarray(d["deg_realized"], dtype=object)[sel]
    p.m = m
    p.n_scenes = len(d["scene_names"])
    p.scene_names = list(d["scene_names"])
    p.scene_train = np.ones(p.n_scenes, bool)
    p.train = np.ones(len(sel), bool)
    p.scene_rows = [np.nonzero(p.scene == s)[0] for s in range(p.n_scenes)]
    p.feats = {"f_conf_mean": p.conf, "f_inlier_ratio": p.inl, "f_log_n": p.logn}
    p.n = len(sel)
    p.kind_of_scene = np.array(["dota"] * p.n_scenes)
    return p


def sub17(pop, mask, m):
    q = T7.Pop()
    sel = np.nonzero(mask)[0]
    for a in ("conf", "inl", "logn", "error", "s_h", "j", "scene", "cond", "sc", "crop_std", "train"):
        setattr(q, a, getattr(pop, a)[sel])
    q.deg_realized = pop.deg_realized[sel]
    q.m, q.n_scenes, q.scene_names, q.scene_train = m, pop.n_scenes, pop.scene_names, pop.scene_train
    q.scene_rows = [np.nonzero(q.scene == s)[0] for s in range(q.n_scenes)]
    q.feats = {"f_conf_mean": q.conf, "f_inlier_ratio": q.inl, "f_log_n": q.logn}
    q.n = len(sel)
    q.kind_of_scene = pop.kind_of_scene
    return q


def with_score(pop, risk):
    """把评分换成 risk（S0 = 1 − conf，所以令 conf = 1 − risk）：让 run_cell11 的 S0 路径算 S1。只换 conf，特征列不动。"""
    q = T7.Pop()
    q.__dict__.update(pop.__dict__)
    q.conf = 1.0 - np.asarray(risk, float)
    return q


def viol_of(pop, tau=TAU):
    return T11.viol_of(pop, tau)


def pop_oracle(pop, tau, alpha=ALPHA):
    return T11.pop_oracle(pop, tau, alpha)


# --------------------------------------------------------------------------- #
# COND_T（§4、B8）：已知条件标签时的描述性参照
# --------------------------------------------------------------------------- #
def cond_t_keep(cT, vT, cond_all, alpha, n_cond=len(CONDS)):
    """T 上每个条件的经验违约率 v_c(T)；接受总体中 v_c(T) ≤ α 的条件的全部对；T 中没有出现的条件一律拒绝。
    返回 (keep 掩码 或 None, 缺席条件数, 满足条件的条件数)。"""
    n_c = np.bincount(cT, minlength=n_cond)
    v_c = np.bincount(cT, weights=vT, minlength=n_cond)
    ok = (n_c > 0) & (v_c / np.maximum(n_c, 1) <= alpha)
    absent = int((n_c == 0).sum())
    if not ok.any():
        return None, absent, 0
    return ok[cond_all], absent, int(ok.sum())


class RecCT(T9.Rec):
    def add_keep(self, keep, viol, why, alpha, cap):
        if keep is None or int(keep.sum()) == 0:
            e = dict(abst=1.0, cov=0.0, R=np.nan, sat=1.0, keep=None)
            why = "no_condition_satisfied" if keep is None else "empty_accept"
        else:
            k = int(keep.sum())
            R = float(viol[keep].mean())
            e = dict(abst=0.0, cov=k / len(viol), R=R, sat=float(R <= alpha), keep=keep)
        self.acc.add(e, alpha, q=None, why=why)
        self.capm.append(float(cap[e["keep"]].mean()) if e["keep"] is not None else np.nan)
        return e


def cond_t_cell(pop, *, tau, alpha, n_T, R, seed0, groups=None, keep_per_rep=True):
    """每轮的 T 与 run_cell11 完全相同（SeedSequence(seed0 + r).spawn(4) 的第一个流，有放回抽 n_T 个场景）。"""
    viol = viol_of(pop, tau)
    cap = cap_error(pop.error)
    allowed = np.arange(pop.n_scenes)
    rec = RecCT()
    absent_l, nok_l, rows_l, gstore = [], [], [], ([], [], [])
    names = masks = rho = None
    if groups:
        names, masks, rho = groups
    for r in range(R):
        c_sc = np.random.SeedSequence(seed0 + r).spawn(4)[0]
        T_sc = allowed[np.random.default_rng(c_sc).integers(0, len(allowed), n_T)]
        rows_T, _cl = T7.gather(pop, T_sc)
        keep, absent, nok = cond_t_keep(pop.cond[rows_T], viol[rows_T], pop.cond, alpha)
        e = rec.add_keep(keep, viol, "ok", alpha, cap)
        absent_l.append(absent)
        nok_l.append(nok)
        rows_l.append(int(e["keep"].sum()) if e["keep"] is not None else 0)
        if groups:
            kk, vv, ss = T9.group_stats(e["keep"], pop, viol, masks)
            gstore[0].append(kk)
            gstore[1].append(vv)
            gstore[2].append(ss)
    res = dict(summary=T9.summ9(rec), absent_conditions_mean=float(np.mean(absent_l)), conditions_ok_mean=float(np.mean(nok_l)),
               accepted_rows_mean=float(np.mean(rows_l)))
    if groups:
        res["groups"] = T9.group_summary(names, rho, {"cond_t": gstore}, rec.acc.abst)["cond_t"]
    if keep_per_rep:
        res["per_rep"] = dict(sat=rec.acc.sat, cov=rec.acc.cov, abst=rec.acc.abst, R=rec.acc.R, why=rec.acc.why, cap_err=rec.capm,
                              absent=absent_l, n_cond_ok=nok_l, accepted_rows=rows_l)
    return res, rec


def cell_rec(cell, method):
    """把 run_cell11 的逐轮记录还原成 T9.Rec（只含 sat、cov、abst、R、封顶误差），供 paired 使用。"""
    pr = cell["per_rep"]["S0"][method]
    rec = T9.Rec()
    a = rec.acc
    a.sat, a.cov, a.abst, a.R = list(pr["sat"]), list(pr["cov"]), list(pr["abst"]), list(pr["R"])
    a.q, a.why = list(pr["q"]), list(pr["why"])
    rec.capm = list(pr["cap_err"])
    return rec


def paired_vs(rec_new, rec_ref):
    return T7.paired(rec_new.acc, rec_ref.acc)


# --------------------------------------------------------------------------- #
# 评分 S1（pilot 冻结）
# --------------------------------------------------------------------------- #
def export_s1(ls, n_rows, n_pos):
    import sklearn
    return dict(
        cols=list(ls.cols), med=ls.med_.tolist(), lo=ls.lo_.tolist(), hi=ls.hi_.tolist(), mu=ls.mu_.tolist(), sd=ls.sd_.tolist(),
        keep=[bool(x) for x in ls.keep_], dropped=list(ls.dropped_), coef=[float(x) for x in ls.clf_.coef_[0]],
        intercept=float(ls.clf_.intercept_[0]), C=1.0, max_iter=2000, clip_q=list(CLIP_Q), const_sd=CONST_SD,
        n_rows=int(n_rows), n_pos=int(n_pos), n_iter=[int(x) for x in np.ravel(ls.clf_.n_iter_)],
        converged=bool(int(np.max(ls.clf_.n_iter_)) < 2000), solver=str(ls.clf_.solver), penalty=str(ls.clf_.penalty),
        sklearn=sklearn.__version__, numpy=np.__version__,
        feature_def="f_<col> 列来自 pairs.csv；X = 缺失补中位数 → 按 [lo, hi] 截尾 → (X − mu)/sd → 保留 keep 列；"
                    "decision = Z·coef + intercept；风险分数 = sigmoid(decision)；拟合 = d2r.analysis.v2prime.LogisticScore")


class FrozenS1:
    def __init__(self, st):
        self.st = st

    def decision(self, feats):
        s = self.st
        X = np.column_stack([np.asarray(feats["f_" + c], float) for c in s["cols"]])
        X = np.where(np.isnan(X), np.asarray(s["med"]), X)
        X = np.clip(X, np.asarray(s["lo"]), np.asarray(s["hi"]))
        Z = ((X - np.asarray(s["mu"])) / np.asarray(s["sd"]))[:, np.asarray(s["keep"], bool)]
        return Z @ np.asarray(s["coef"]) + s["intercept"]

    def risk(self, feats):
        return T7.sigmoid(self.decision(feats))


def fit_s1(d, mask, tau=TAU):
    """在 mask 选出的行上拟合一次（§3 第 5 条）。返回 (状态 dict 或 None, 原因)。"""
    sel = np.nonzero(mask)[0]
    cal = {"f_conf_mean": d["conf"][sel], "f_inlier_ratio": d["inl"][sel], "f_log_n": d["logn"][sel], "error_px": d["err"][sel]}
    try:
        ls = LogisticScore(T7.S1_COLS).fit(cal, tau=tau)
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:120]}"
    y = (~(d["err"][sel] <= tau)).astype(int)
    return export_s1(ls, len(sel), int(y.sum())), "ok"


# --------------------------------------------------------------------------- #
# pilot（§3、B4）
# --------------------------------------------------------------------------- #
def choose_smax(stats, cands=S_CANDS):
    """B4 第 2 条的三层规则（按点估计，机械）。stats：{匹配器: {s_max: (v_ALL, cov*)}}。返回 (s_max, 层)。"""
    ms = list(stats)

    def ok_all(pred):
        return [c for c in cands if all(pred(*stats[m][c]) for m in ms)]

    l1 = ok_all(lambda v, c: 0.15 <= v <= 0.50 and c >= 0.20)
    if l1:
        return min(l1), 1
    l2 = ok_all(lambda v, c: v > 0.10 and c >= 0.10)
    if l2:
        return min(l2), 2
    l3 = ok_all(lambda v, c: v > 0.10)
    if l3:
        best = max(min(stats[m][c][1] for m in ms) for c in l3)
        return min(c for c in l3 if min(stats[m][c][1] for m in ms) == best), 3
    return max(cands), 3


def pilot_tables(data, cands=S_CANDS, B=PILOT_B, seed=PILOT_SEED):
    """data：{匹配器: 输入字典}。只算 v_ALL、cov*、按条件违约率、异常数；加场景 bootstrap 的区间与选择频率。"""
    min_kept = default_min_kept(ALPHA, DELTA)
    out = dict(candidates=list(cands), per={}, bootstrap=dict(B=B, seed=seed))
    pops, scene_rows = {}, {}
    for m, d in data.items():
        for c in cands:
            mk = np.isclose(d["s_max"], c)
            pop = make_pop17(d, mk, m=IDX.M_PILOT)
            pops[(m, c)] = pop
        out["per"][m] = {}
        for c in cands:
            pop = pops[(m, c)]
            v = viol_of(pop)
            S0 = 1.0 - pop.conf
            by_cond = {CONDS[i]: (float(v[pop.cond == i].mean()) if (pop.cond == i).any() else None) for i in range(len(CONDS))}
            out["per"][m][f"{c:.2f}"] = dict(
                n=int(pop.n), n_scenes=int(len(np.unique(pop.scene))), v_ALL=float(v.mean()), cov_star=T7.oracle_cov(S0, v, ALPHA, min_kept),
                viol_by_condition=by_cond, n_inf=int((~np.isfinite(pop.error)).sum()),
                n_no_match=int(np.sum(np.asarray(data[m]["conf"])[np.isclose(data[m]["s_max"], c)] == 0)))
    # 场景 bootstrap：同一批重抽样用于全部候选与匹配器
    m0 = MATCHERS[0]
    scenes = np.unique(pops[(m0, cands[0])].scene)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(scenes), size=(B, len(scenes)))
    rows_of = {k: [np.nonzero(p.scene == s)[0] for s in scenes] for k, p in pops.items()}
    viol_of_k = {k: viol_of(p) for k, p in pops.items()}
    s0_of_k = {k: 1.0 - p.conf for k, p in pops.items()}
    vb = {k: np.zeros(B) for k in pops}
    cb = {k: np.zeros(B) for k in pops}
    sel_cnt = {}
    for b in range(B):
        stats = {m: {} for m in data}
        for (m, c), p in pops.items():
            rows = np.concatenate([rows_of[(m, c)][i] for i in pick[b]])
            v = viol_of_k[(m, c)][rows]
            vb[(m, c)][b] = v.mean()
            cb[(m, c)][b] = T7.oracle_cov(s0_of_k[(m, c)][rows], v, ALPHA, min_kept)
            stats[m][c] = (vb[(m, c)][b], cb[(m, c)][b])
        s, layer = choose_smax(stats, cands)
        sel_cnt[(s, layer)] = sel_cnt.get((s, layer), 0) + 1
    for (m, c), _p in pops.items():
        o = out["per"][m][f"{c:.2f}"]
        o["v_ALL_ci"] = [float(np.percentile(vb[(m, c)], 2.5)), float(np.percentile(vb[(m, c)], 97.5))]
        o["cov_star_ci"] = [float(np.percentile(cb[(m, c)], 2.5)), float(np.percentile(cb[(m, c)], 97.5))]
    out["selection_frequency"] = {f"s_max={s:.2f}|layer{l}": n / B for (s, l), n in sorted(sel_cnt.items())}
    point = {m: {c: (out["per"][m][f"{c:.2f}"]["v_ALL"], out["per"][m][f"{c:.2f}"]["cov_star"]) for c in cands} for m in data}
    out["chosen_s_max"], out["chosen_layer"] = choose_smax(point, cands)
    return out


def stage_pilot(data, meta, B=PILOT_B):
    t = pilot_tables(data, B=B)
    print("\n================ T17 pilot（预注册 16 §3、变更 1 B4；开发数据，允许打印）================")
    for m in MATCHERS:
        print(f"\n{m}")
        print(f"{'s_max':>6}{'v_ALL':>8}{'[95% CI]':>16}{'cov*':>8}{'[95% CI]':>16}{'inf':>6}{'无匹配':>7}")
        for c in S_CANDS:
            o = t["per"][m][f"{c:.2f}"]
            print(f"{c:>6.2f}{o['v_ALL']:>8.3f}{'[' + f3(o['v_ALL_ci'][0]) + ',' + f3(o['v_ALL_ci'][1]) + ']':>16}{o['cov_star']:>8.3f}"
                  f"{'[' + f3(o['cov_star_ci'][0]) + ',' + f3(o['cov_star_ci'][1]) + ']':>16}{o['n_inf']:>6}{o['n_no_match']:>7}")
    print(f"\n选定 s_max = {t['chosen_s_max']:.2f}（第 {t['chosen_layer']} 层）；选择频率（场景 bootstrap {B} 次，只描述）：")
    for k, v in t["selection_frequency"].items():
        print(f"  {k}: {v:.3f}")
    c = t["chosen_s_max"]
    s1, why = {}, {}
    for m, d in data.items():
        mk = np.isclose(d["s_max"], c)
        s1[m], why[m] = fit_s1(d, mk)
        print(f"S1 拟合（{m}，{int(mk.sum())} 行）：{why[m]}" + ("" if s1[m] is None else
              f"；保留列 {[col for col, k in zip(s1[m]['cols'], s1[m]['keep']) if k]}，剔除 {s1[m]['dropped']}，收敛 {s1[m]['converged']}"))
    return t, s1, why


# --------------------------------------------------------------------------- #
# E7 的分组
# --------------------------------------------------------------------------- #
def cond_class(c):
    return c.split(":")[0] if c not in ("clean", "mixed") else c


def parse_mixed(s):
    """'mixed[a:1>b:0]' → (算子数, 最高档)；其他返回 None。"""
    m = re.fullmatch(r"mixed\[(.+)\]", s)
    if not m:
        return None
    parts = m.group(1).split(">")
    return len(parts), max(int(p.split(":")[1]) for p in parts)


def make_groups17(pop, s_max, tau=TAU):
    """E7 与 B3、B9 的分组：17 个条件、6 类（clean 与 5 类退化，mixed 不计入类）、3 档、s 三等分、放大 / 未放大、crop_std、
    放大 × 条件、mixed 的算子数与最高档、全部。返回 (names, masks, ρ̂)。"""
    viol = viol_of(pop, tau)
    names, masks = [], []
    cond_str = np.array([CONDS[i] for i in pop.cond], dtype=object)
    for i, c in enumerate(CONDS):
        masks.append(pop.cond == i)
        names.append(f"cond:{c}")
    cls = np.array([cond_class(c) for c in cond_str], dtype=object)
    for c in CLASSES:
        masks.append(cls == c)
        names.append(f"class:{c}")
    lvl = np.array([int(c.split(":")[1]) if c.split(":")[0] in KINDS else -1 for c in cond_str])
    for lv in (0, 1, 2):
        masks.append(lvl == lv)
        names.append(f"level:{lv}")
    for i in range(3):
        lo, hi = i * s_max / 3.0, (i + 1) * s_max / 3.0
        masks.append((pop.s_h >= lo) & ((pop.s_h < hi) if i < 2 else (pop.s_h <= hi)))
        names.append(f"s:third{i}")
    up = pop.sc > 1.0
    masks.append(up)
    names.append("scale:up")
    masks.append(~up)
    names.append("scale:not_up")
    masks.append(pop.crop_std < CSTD_CUT)
    names.append("cstd:lt15")
    masks.append(pop.crop_std >= CSTD_CUT)
    names.append("cstd:ge15")
    for tag, mk_up in (("up", up), ("not_up", ~up)):
        for i, c in enumerate(CONDS):
            masks.append(mk_up & (pop.cond == i))
            names.append(f"scalecond:{tag}|{c}")
    pm = [parse_mixed(str(x)) for x in pop.deg_realized]
    for n_ops in (2, 3):
        masks.append(np.array([p is not None and p[0] == n_ops for p in pm]))
        names.append(f"mixed:n_ops={n_ops}")
    for lv in (0, 1, 2):
        masks.append(np.array([p is not None and p[1] == lv for p in pm]))
        names.append(f"mixed:max_level={lv}")
    masks.append(np.ones(pop.n, bool))
    names.append("all")
    rho = []
    for mk in masks:
        if mk.sum() < 2 or len(np.unique(pop.scene[mk])) < 2:
            rho.append(0.0)
        else:
            rho.append(float(estimate_deff(viol[mk], pop.scene[mk])[1]))
    return names, masks, np.array(rho)


def accepted_share(pop, per_rep_q, tau=TAU, top=3):
    """CB（或其他阈值方法）接受集中各条件的占比（B3/B9、§10 第 9 条）。逐轮累计：接受行数、涉及的条件数；
    正式触发量 = 全部非弃权轮次合并后占比最大的 3 个条件的合计占比 ≥ 0.90（pooled）；另报每轮的比例。"""
    S0 = 1.0 - pop.conf
    viol = viol_of(pop, tau)
    n_cond = len(CONDS)
    tot = np.zeros(n_cond)
    totv = np.zeros(n_cond)
    rows_l, nc_l, top3_l = [], [], []
    for q in per_rep_q:
        if q is None or (isinstance(q, float) and np.isnan(q)):
            continue
        keep = S0 <= q
        k = int(keep.sum())
        if k == 0:
            continue
        cnt = np.bincount(pop.cond[keep], minlength=n_cond)
        tot += cnt
        totv += np.bincount(pop.cond[keep], weights=viol[keep], minlength=n_cond)
        rows_l.append(k)
        nc_l.append(int((cnt > 0).sum()))
        top3_l.append(float(np.sort(cnt)[::-1][:top].sum() / k))
    if not rows_l:
        return dict(n_nonabst=0)
    share = tot / tot.sum()
    return dict(n_nonabst=len(rows_l), accepted_rows_mean=float(np.mean(rows_l)), n_conditions_mean=float(np.mean(nc_l)),
                share={CONDS[i]: float(share[i]) for i in range(n_cond)},
                viol_rate_by_condition={CONDS[i]: (float(totv[i] / tot[i]) if tot[i] > 0 else None) for i in range(n_cond)},
                top3_conditions=[CONDS[i] for i in np.argsort(-share)[:top]], top3_share_pooled=float(np.sort(share)[::-1][:top].sum()),
                frac_rounds_top3_ge_0_90=float(np.mean(np.array(top3_l) >= 0.90)), top3_share_per_round_mean=float(np.mean(top3_l)),
                top3_ge_0_90_pooled=bool(np.sort(share)[::-1][:top].sum() >= 0.90))


def cond_counts_by_round(pop, per_rep_q):
    """逐轮记录（§11 输出）：每轮 CB 接受集中各条件的行数（长 17 的列表）；弃权或 NaN 的轮次为 None。"""
    S0 = 1.0 - pop.conf
    out = []
    for q in per_rep_q:
        if q is None or (isinstance(q, float) and np.isnan(q)) or not (S0 <= q).any():
            out.append(None)
        else:
            out.append(np.bincount(pop.cond[S0 <= q], minlength=len(CONDS)).tolist())
    return out


def scale_cond_table(pop, per_rep_q, tau=TAU):
    """B9：放大 / 未放大 × 17 个条件：场景数、ALL 的违约率、CB 接受集占比。"""
    S0 = 1.0 - pop.conf
    viol = viol_of(pop, tau)
    up = pop.sc > 1.0
    tot = np.zeros((2, len(CONDS)))
    n_ok = 0
    for q in per_rep_q:
        if q is None or (isinstance(q, float) and np.isnan(q)):
            continue
        keep = S0 <= q
        if not keep.any():
            continue
        n_ok += 1
        for gi, mk in enumerate((up, ~up)):
            tot[gi] += np.bincount(pop.cond[keep & mk], minlength=len(CONDS))
    out = {}
    for gi, (tag, mk) in enumerate((("up", up), ("not_up", ~up))):
        for i, c in enumerate(CONDS):
            cell = mk & (pop.cond == i)
            out[f"{tag}|{c}"] = dict(n_scenes=int(len(np.unique(pop.scene[cell]))), n_rows=int(cell.sum()),
                                     viol_rate_all=float(viol[cell].mean()) if cell.any() else None,
                                     cb_accept_share=float(tot[gi, i] / tot.sum()) if tot.sum() > 0 else None)
    return out


# --------------------------------------------------------------------------- #
# 判据（沿用 T11.judge_matcher）与 G2b
# --------------------------------------------------------------------------- #
def judge17(cell, cov_star):
    feasible = bool(T11._ge(cov_star, FEAS_COV))
    j = T11.judge_matcher(cell, cov_star, ALPHA, feasible)
    j["no_feasible_point"] = not feasible
    return j


def e4_count_rule(per_b_dsat):
    """B7：Δ_b ≤ 0（含 NaN）的次数 ≤ 5。"""
    d = np.asarray(per_b_dsat, float)
    n_nonpos = int(np.sum(~(d > 0)))
    return dict(n_nonpositive=n_nonpos, B_outer=int(d.size), max_allowed=E4_MAX_NONPOS, passes=bool(n_nonpos <= E4_MAX_NONPOS))


def judge_g2b(judgments, e4):
    """§7 与 B6、B7：稳健达标 = 达标（g2_clause1）∧ L4 过 ∧ E4 计数条件。档位按个数；T3 只能降档。"""
    per = {}
    for m, j in judgments.items():
        per[m] = dict(standard=bool(j["g2_clause1"]), improve_pass=bool(j["improve_pass"]), L4=bool(j["L4"]),
                      e4_count=e4[m]["count_rule"], e4_pass=bool(e4[m]["count_rule"]["passes"]),
                      robust=bool(j["g2_clause1"] and j["L4"] and e4[m]["count_rule"]["passes"]))
    n = sum(v["robust"] for v in per.values())
    tier = {2: "方法加评测", 1: "方法加评测，主张限于该匹配器", 0: "评测类"}[n]
    return dict(per_matcher=per, n_robust=n, n_improve_pass=sum(v["improve_pass"] for v in per.values()), tier=tier,
                robust_matchers=[m for m, v in per.items() if v["robust"]],
                note="机械结果。T3 只能降档不能升档，降档理由限于 §7 第 3 条（含 §10 第 3、4、9 条的触发、E3 反向、运行或数据问题）")


# --------------------------------------------------------------------------- #
# 一个格子：run_cell11 + COND_T + 诊断
# --------------------------------------------------------------------------- #
def run_cell17(pop, *, tau=TAU, alpha=ALPHA, n_T=N_T, R, seed0=SEED0, min_scenes=None, groups=None, tag="", keep_per_rep=True,
               methods=ALL_METHODS, with_cond_t=True, cond_groups=True):
    ms = min_scenes if min_scenes is not None else int(math.ceil(n_T / 2)) if n_T != N_T else MIN_SCENES
    c = T11.run_cell11(pop, tau=tau, alpha=alpha, n_T=n_T, n_F=N_F, R=R, seed0=seed0, min_scenes=ms, scores=("S0",),
                       methods=methods, groups=groups, keep_per_rep=True, tag=tag, verbose=True)
    if with_cond_t:
        ct, rec_ct = cond_t_cell(pop, tau=tau, alpha=alpha, n_T=n_T, R=R, seed0=seed0, groups=groups if cond_groups else None,
                                 keep_per_rep=keep_per_rep)
        c["cond_t"] = ct
        rec_cb = cell_rec(c, "cb")
        c["cond_t"]["delta_sat_cb_vs_cond_t"] = paired_vs(rec_cb, rec_ct)
        c["cond_t"]["delta_sat_cond_t_vs_cp"] = paired_vs(rec_ct, cell_rec(c, "cp"))
        s = ct["summary"]
        cb = c["S0"]["cb"]
        c["cond_t"]["not_worse_than_cb"] = bool(T11._ge(s["sat"], cb["sat"]) and T11._le(s["abst"], cb["abst"]) and T11._ge(s["cov"], cb["cov"]))
    if not keep_per_rep:
        c.pop("per_rep", None)
    return c


def print_cell17(title, c, methods=MAIN_TABLE):
    T11.print_main_table(title, c, methods=methods)
    if "cond_t" in c:
        s, p = c["cond_t"]["summary"], c["params"]
        print(f"{'cond_t':<9}{f3(s['sat']):>7}{'[' + f3(s['sat_lo']) + ',' + f3(s['sat_hi']) + ']':>16}{f3(s['abst']):>7}{f3(s['cov']):>7}"
              f"{f3(s['sat_nonabst']):>11}{f3(s['U']):>7}{f3(s['cap_err_mean']):>9}{f3(s['R_mean']):>8}"
              f"   （已知条件标签的参照；T 中缺席的条件平均 {c['cond_t']['absent_conditions_mean']:.2f} 个）")
        d = c["cond_t"]["delta_sat_cb_vs_cond_t"]
        print(f"    Δsat(CB − COND_T) {f3(d['mean'])} [{f3(d['lo'])}, {f3(d['hi'])}]")


def diagnostics(pop, cell):
    """B6 第 2 条的必报列（只描述）：四类轮次、G_work/G_abst、mean(cov | 非弃权)、接受集簇数、接受行数、涉及条件数。"""
    out = {}
    for k in ("cp", "cpg", "cb"):
        s = cell["S0"][k]
        pr = cell["per_rep"]["S0"][k]
        q = np.array(pr["q"], float)
        nonabst = np.array(pr["abst"], float) == 0
        ncl = np.array(pr["ncl"], float)
        out[k] = dict(cov_nonabst=T11.cov_nonabst(s), ncl_mean=s.get("ncl_mean"), ncl_min=float(np.nanmin(ncl[nonabst])) if nonabst.any() else None,
                      nseq_mean=s.get("nseq_mean"), accepted_rows_mean=float(s["cov"] * pop.n / max(1.0 - s["abst"], 1e-12)) if s["abst"] < 1 else None)
    for ref in ("cp", "cpg"):
        d = cell["S0"]["delta_sat_cb_vs"][ref]
        out[f"cb_vs_{ref}"] = dict(G_work=d["G_work"], G_abst=d["G_abst"], n_work=d["n_work"], n_only_new_abst=d["n_only_new_abst"],
                                   n_only_ref_abst=d["n_only_ref_abst"], n_both_abst=d["n_both_abst"], delta=d["mean"])
    out["shares_cb"] = accepted_share(pop, cell["per_rep"]["S0"]["cb"]["q"])
    out["cb_cond_counts_by_round"] = cond_counts_by_round(pop, cell["per_rep"]["S0"]["cb"]["q"])
    return out


# --------------------------------------------------------------------------- #
# 阶段：main
# --------------------------------------------------------------------------- #
def meta_block(stage, args, prereg_commit, head, blob, inputs_sha, frozen=None, extra=None):
    import sklearn
    m = dict(script=ME, script_blob=blob, prereg=PREREG, prereg_commit=prereg_commit, git_head=head, stage=stage,
             synthetic=bool(getattr(args, "synthetic", False)), time=datetime.datetime.now().isoformat(timespec="seconds"),
             numpy=np.__version__, sklearn=sklearn.__version__, input_sha256=inputs_sha,
             frozen_sha256=(None if getattr(args, "synthetic", False) else sha256_file(IDX.FROZEN) if frozen is not None else None), s_max=(frozen or {}).get("s_max"),
             lib_state=None if getattr(args, "synthetic", False) else lib_state(),
             params=dict(grid="linspace(0,1,1001)", alpha=ALPHA, delta=DELTA, tau=TAU, tau_sens=TAU_SENS, n_T=N_T, n_F=N_F,
                         min_scenes=MIN_SCENES, B=B_BOOT, seed0=SEED0, R_main=R_MAIN, R_sec=R_SEC, m=M_MAIN, methods=list(ALL_METHODS),
                         main_table=list(MAIN_TABLE) + ["cond_t"], e3_seed=E3_SEED,
                         e4=dict(B_outer=E4_B_OUTER, R_inner=E4_R_INNER, seed_outer=E4_SEED_OUTER, seed_inner=E4_SEED_INNER,
                                 max_nonpositive=E4_MAX_NONPOS),
                         e5=dict(seed=E5_SEED, B=E5_B), c1=dict(seed=C1_SEED, B=C1_B), nT_list=list(NT_LIST)))
    if extra:
        m.update(extra)
    return m


def e5_s1(pop, s1_state, seed=E5_SEED, B=E5_B):
    """E5：冻结的 S1 对 S0：AURC_viol 在 P 上的值，与按场景 bootstrap 的 AURC_viol(S1) − AURC_viol(S0) 区间。"""
    from d2r.metrics.bootstrap import cluster_bootstrap_diff

    if s1_state is None:
        return dict(available=False)
    risk = FrozenS1(s1_state).risk(pop.feats)
    viol = viol_of(pop)
    S0 = 1.0 - pop.conf
    a1, a0 = aurc(risk, viol), aurc(S0, viol)
    _m, lo, hi, nok = cluster_bootstrap_diff(pop.scene, lambda idx: aurc(risk[idx], viol[idx]), lambda idx: aurc(S0[idx], viol[idx]), B=B, seed=seed)
    return dict(available=True, aurc_s1=a1, aurc_s0=a0, delta=a1 - a0, ci=[lo, hi], n_valid=nok), risk


def stage_main(pops, frozen, meta, R):
    s_max = float(frozen["s_max"])
    result = dict(meta=meta, cells={}, population={}, judgment={}, groups_def=None)
    print("\n================ T17 主分析（预注册 16 §4–§6、变更 1 B6、B8、B9）================")
    print(f"s_max = {s_max:.2f}（pilot 第 {frozen['layer']} 层，冻结）；总体 {len(MATCHERS)} 个匹配器，每个 {pops[MATCHERS[0]].n} 行 / {pops[MATCHERS[0]].n_scenes} 场景")
    cells = {}
    for m in MATCHERS:
        pop = pops[m]
        groups = make_groups17(pop, s_max)
        cov_star = pop_oracle(pop, TAU, ALPHA)
        print(f"\n{m}：可行性 F = cov*(α=0.10, τ=3) = {f3(cov_star)} → {'可行' if T11._ge(cov_star, FEAS_COV) else '没有可行工作点'}")
        c = run_cell17(pop, R=R, groups=groups, tag=f"main/{m}")
        cells[m] = c
        result["cells"][m] = c
        print_cell17(f"{m}", c)
        j = judge17(c, cov_star)
        result["judgment"][m] = j
        sc = c["strong_baseline_check"]
        print(f"  §10 第 3 条：sat、abst、cov 同时不劣于 CB 的无保证基线：{sc['not_worse_than_cb'] or '无'}；COND_T 不劣于 CB：{c['cond_t']['not_worse_than_cb']}")
        print(f"  F={j['feasible']}  L1={j['L1']}（对 CP Δ {f3(j['delta_sat_cp'])} 下界 {f3(j['delta_lo_cp'])}；对 CP_g Δ {f3(j['delta_sat_cpg'])} 下界 {f3(j['delta_lo_cpg'])}）")
        print(f"  L2={j['L2']}（abst {f3(j['cb_abst'])}，cov {f3(j['cb_cov'])}，U {f3(j['cb_U'])}）  L2b={j['L2b']}  L3={j['L3']}（sat {f3(j['cb_sat'])}）"
              f"  L4={j['L4']}（G_work {f3(j['G_work'])}，G_abst {f3(j['G_abst'])}）")
        print(f"  改善通过 = {j['improve_pass']}；达标 = {j['g2_clause1']}")
        dg = c.get("elig_diag_S0")
        if dg:
            print(f"  簇资格诊断：存在资格安全点的轮次比例 {f3(dg['frac_rounds_with_eligible_safe_point'])}")
        dgn = diagnostics(pop, c)
        sh = dgn["shares_cb"]
        if sh.get("n_nonabst"):
            print(f"  CB 接受集：涉及条件数均值 {sh['n_conditions_mean']:.1f}；占比最大的 3 个条件 {sh['top3_conditions']} 合计 {sh['top3_share_pooled']:.3f}"
                  f"（≥0.90 → {sh['top3_ge_0_90_pooled']}）")
        result.setdefault("diagnostics", {})[m] = dgn
        result.setdefault("scale_by_cond", {})[m] = scale_cond_table(pop, c["per_rep"]["S0"]["cb"]["q"])
        g = c["groups"]["cb"]
        up, nup = g.get("scale:up"), g.get("scale:not_up")
        if up and nup:
            result.setdefault("b9", {})[m] = dict(
                cb_viol_up=up["viol_rate_mean"], cb_viol_not_up=nup["viol_rate_mean"],
                flag=bool(T11._le(nup["viol_rate_mean"], ALPHA) and up["viol_rate_mean"] is not None and up["viol_rate_mean"] > ALPHA))
            print(f"  B9：CB 接受集违约率 放大 {f3(up['viol_rate_mean'])} / 未放大 {f3(nup['viol_rate_mean'])}")
        viol = viol_of(pop)
        e5 = e5_s1(pop, frozen["s1"].get(m))
        if isinstance(e5, tuple):
            e5, risk = e5
            pop1 = with_score(pop, risk)
            c1 = T11.run_cell11(pop1, alpha=ALPHA, n_T=N_T, n_F=N_F, R=R, seed0=SEED0, min_scenes=MIN_SCENES, scores=("S0",),
                                methods=ALL_METHODS, keep_per_rep=False, tag=f"main-S1/{m}")
            e5["cell_s1"] = c1
            print(f"  E5：AURC_viol(S1) − AURC_viol(S0) = {e5['delta']:+.4f} [{e5['ci'][0]:+.4f}, {e5['ci'][1]:+.4f}]（S0 {e5['aurc_s0']:.4f}，S1 {e5['aurc_s1']:.4f}）")
        else:
            print("  E5：S1 不可用（pilot 拟合失败），标「缺失」")
        result["population"][m] = dict(
            viol_rate=float(viol.mean()), cov_star=cov_star, curves_S0=T11.curves_all(pop, tau=TAU),                              # E6
            deff_rho_main=dict(zip(("deff", "rho"), map(float, estimate_deff(viol, pop.scene)))), E5=e5)                         # E8、E5
    # G2b 的前半（E4 在 secondary 里）
    result["judgment_summary"] = dict(n_standard=sum(1 for j in result["judgment"].values() if j["g2_clause1"]),
                                      n_improve_pass=sum(1 for j in result["judgment"].values() if j["improve_pass"]),
                                      n_L4=sum(1 for j in result["judgment"].values() if j["L4"]))
    print(f"\n达标 {result['judgment_summary']['n_standard']}/2，改善通过 {result['judgment_summary']['n_improve_pass']}/2，L4 过 {result['judgment_summary']['n_L4']}/2"
          "（G2b 的稳健达标还要 E4，见 secondary）")
    return result


# --------------------------------------------------------------------------- #
# 阶段：secondary
# --------------------------------------------------------------------------- #
def deploy_cell(popT, popP, *, tau, alpha, n_T, R, seed0, min_scenes):
    """E3：T 从 popT（开发校准池）的场景里有放回抽，阈值在 popP（test）上评估。每轮的流与 run_cell11 同构，S0 只用于 CP / CP_g / CB / 基线 / COND_T。"""
    viol_T, viol_P = viol_of(popT, tau), viol_of(popP, tau)
    S0_T, S0_P = 1.0 - popT.conf, 1.0 - popP.conf
    cap_P = cap_error(popP.error)
    min_kept = default_min_kept(alpha, DELTA)
    allowed = np.arange(popT.n_scenes)
    rec = {k: T11.Rec11() for k in ALL_METHODS}
    rec_ct = RecCT()
    for r in range(R):
        c_sc, c_b0, _c1, _c4 = np.random.SeedSequence(seed0 + r).spawn(4)
        T_sc = allowed[np.random.default_rng(c_sc).integers(0, len(allowed), n_T)]
        rows_T, cl_T = T7.gather(popT, T_sc)
        sT, vT = S0_T[rows_T], viol_T[rows_T]
        out, cmin = T11.select_all_ms(sT, vT, cl_T, alpha, DELTA, min_kept, B_BOOT, np.random.default_rng(c_b0), min_scenes)
        out.update(T9.baseline_q(sT, vT, alpha))
        for k in ALL_METHODS:
            q, why = out[k]
            if q is None:
                ncl = nseq = np.nan
            else:
                inside = cmin <= q
                ncl, nseq = int(inside.sum()), len(np.unique(T_sc[inside]))
            rec[k].add(S0_P, viol_P, q, why, alpha, cap_P, ncl=ncl, nseq=nseq)
        keep_T, _absent, _nok = cond_t_keep(popT.cond[rows_T], vT, popP.cond, alpha)
        rec_ct.add_keep(keep_T, viol_P, "ok", alpha, cap_P)
    res = dict(params=dict(alpha=alpha, tau=tau, n_T=n_T, R=R, seed0=seed0, min_scenes=min_scenes, n_scenes_T=popT.n_scenes,
                           n_scenes_P=popP.n_scenes, pop_viol_rate=float(viol_P.mean()), pop_cap_err_mean=float(cap_P.mean()),
                           cov_star_S0=T7.oracle_cov(S0_P, viol_P, alpha, min_kept)),
               S0={k: T9.summ9(rec[k]) for k in ALL_METHODS})
    res["S0"]["delta_sat_cb_vs"] = {ref: T7.paired(rec["cb"].acc, rec[ref].acc) for ref in ("cp", "cpg", "cbold")}
    res["cond_t"] = dict(summary=T9.summ9(rec_ct), delta_sat_cb_vs_cond_t=T7.paired(rec["cb"].acc, rec_ct.acc))
    res["per_rep"] = {"S0": {k: T11.per_rep11(rec[k]) for k in ALL_METHODS}}
    res["cond_t"]["per_rep"] = dict(sat=rec_ct.acc.sat, cov=rec_ct.acc.cov, abst=rec_ct.acc.abst, R=rec_ct.acc.R, cap_err=rec_ct.capm)
    return res


def e4_outer17(pop, B_outer, R_inner):
    rows = []
    t0 = time.time()
    for b in range(B_outer):
        ids = np.random.default_rng(E4_SEED_OUTER + b).integers(0, pop.n_scenes, size=pop.n_scenes)
        pb = T11.resample_pop(pop, ids)
        c = T11.run_cell11(pb, tau=TAU, alpha=ALPHA, n_T=N_T, n_F=N_F, R=R_inner, seed0=E4_SEED_INNER + 1000 * b, min_scenes=MIN_SCENES,
                           scores=("S0",), methods=T11.LEAN_METHODS, refs=("cp", "cpg"), keep_per_rep=False, verbose=False)
        d = c["S0"]["delta_sat_cb_vs"]
        rows.append(dict(b=b, dsat_cp=d["cp"]["mean"], dsat_cpg=d["cpg"]["mean"], sat_cb=c["S0"]["cb"]["sat"], abst_cb=c["S0"]["cb"]["abst"],
                         cov_cb=c["S0"]["cb"]["cov"], U_cb=c["S0"]["cb"]["U"], G_work=d["cp"]["G_work"], pop_viol_rate=c["params"]["pop_viol_rate"]))
        if (b + 1) % 50 == 0:
            log(f"  E4 outer {b + 1}/{B_outer}  {time.time() - t0:.0f}s")
    arr = {k: np.array([r[k] for r in rows], float) for k in ("dsat_cp", "dsat_cpg", "sat_cb", "abst_cb", "cov_cb", "U_cb", "G_work")}
    summ = {}
    for k, v in arr.items():
        v = v[~np.isnan(v)]
        summ[k] = dict(n=int(v.size), mean=float(v.mean()) if v.size else np.nan,
                       q025=float(np.quantile(v, 0.025, method="linear")) if v.size else np.nan,
                       q975=float(np.quantile(v, 0.975, method="linear")) if v.size else np.nan,
                       frac_positive=float((v > 0).mean()) if v.size else np.nan)
    return dict(B_outer=B_outer, R_inner=R_inner, alpha=ALPHA, summary=summ, per_b=rows, count_rule=e4_count_rule(arr["dsat_cp"]),
                note="外层重抽样的是这 937 个场景（有限总体的抽样不确定性），不代表地理域外有效性（B7 第 4 条）")


def writing_conditions(main, e9, e3, e1):
    """§10 的机械条件（只给 True/False 与依据；措辞由 T3 按 §10 写）。"""
    out = dict(item3={}, item4={}, item5={}, item7={}, item8={}, item9={}, item12={})
    cells = main["cells"]
    nw = {}
    for b in T9.NO_GUARANTEE:
        nw[b] = all(b in cells[m]["strong_baseline_check"]["not_worse_than_cb"] for m in MATCHERS)
    out["item3"] = dict(per_baseline=nw, triggered=[b for b, v in nw.items() if v])
    out["item4"] = dict(per_matcher={m: cells[m]["cond_t"]["not_worse_than_cb"] for m in MATCHERS},
                        triggered=bool(all(cells[m]["cond_t"]["not_worse_than_cb"] for m in MATCHERS)))
    settings = {f"{m}/main": cells[m] for m in MATCHERS}
    settings.update({f"{m}/e9": e9[m] for m in MATCHERS})
    fails = {b: bool(any(not T11._ge(c["S0"][b]["sat"], 0.85) for c in settings.values())) for b in W3_FIXED}
    cb_ok = {k: T11.cb_w3_ok(c) for k, c in settings.items()}
    out["item5"] = dict(fixed_fails_somewhere=fails, cb_ok=cb_ok, advantage_wording_allowed=bool(all(fails.values()) and all(cb_ok.values())))
    out["item7"] = {m: dict(dsat_cb_cp=e3[m]["S0"]["delta_sat_cb_vs"]["cp"]["mean"], abst_cb=e3[m]["S0"]["cb"]["abst"],
                            not_reproduced=bool(not T11._fin(e3[m]["S0"]["delta_sat_cb_vs"]["cp"]["mean"])
                                                or e3[m]["S0"]["delta_sat_cb_vs"]["cp"]["mean"] <= 0 or e3[m]["S0"]["cb"]["abst"] > 0.20))
                    for m in MATCHERS}
    out["item8"] = {m: dict(L1_main=bool(main["judgment"][m]["L1"]), sat_cp_e9=e9[m]["S0"]["cp"]["sat"],
                            dsat_cb_cp_e9=e9[m]["S0"]["delta_sat_cb_vs"]["cp"]["mean"],
                            attribution_allowed=bool(main["judgment"][m]["L1"] and T11._ge(e9[m]["S0"]["cp"]["sat"], 0.85)
                                                     and T11._lt(e9[m]["S0"]["delta_sat_cb_vs"]["cp"]["mean"], 0.05))) for m in MATCHERS}
    out["item9"] = {m: main["diagnostics"][m]["shares_cb"].get("top3_ge_0_90_pooled") for m in MATCHERS}
    out["item12"] = {m: dict(sat_cb_m5=e1[m]["5"]["S0"]["cb"]["sat"], sat_cp_m5=e1[m]["5"]["S0"]["cp"]["sat"],
                             cb_worse=bool(e1[m]["5"]["S0"]["cb"]["sat"] < e1[m]["5"]["S0"]["cp"]["sat"])) for m in MATCHERS}
    return out


def stage_secondary(pops, pops_e9, pops_dc, main_json, meta, R_e, B_outer, R_inner):
    s_max = float(main_json["meta"]["s_max"])
    result = dict(meta=meta)
    judg = main_json["judgment"]
    # E1：m 曲线（嵌套子集）
    masks = {5: lambda p: np.isin(p.j, TWIN_K), 20: lambda p: p.j % 4 == 0, 40: lambda p: p.j % 2 == 0}
    result["E1"] = {}
    for m in MATCHERS:
        d = {}
        for mm, f in masks.items():
            d[str(mm)] = run_cell17(sub17(pops[m], f(pops[m]), mm), R=R_e, tag=f"E1/{m}/m{mm}")
            print_cell17(f"E1 {m} m={mm}", d[str(mm)], methods=("cp", "cpg", "cb", "fix0.1", "vt0", "topk0.1", "topk0.2"))
        result["E1"][m] = d
    # E2：τ = 5
    result["E2"] = {}
    for m in MATCHERS:
        result["E2"][m] = run_cell17(pops[m], tau=TAU_SENS, R=R_e, tag=f"E2/{m}")
        print_cell17(f"E2 {m} τ=5", result["E2"][m], methods=("cp", "cpg", "cb", "fix0.1", "vt0", "topk0.1", "topk0.2"))
    # E3：开发校准池定阈值、test 部署
    result["E3"] = {}
    for m in MATCHERS:
        result["E3"][m] = deploy_cell(pops_dc[m], pops[m], tau=TAU, alpha=ALPHA, n_T=N_T, R=R_main_e3(R_e), seed0=E3_SEED, min_scenes=MIN_SCENES)
        e = result["E3"][m]
        d = e["S0"]["delta_sat_cb_vs"]["cp"]
        print(f"\nE3 {m}（T 来自 {pops_dc[m].n_scenes} 个开发场景，P = test）：sat(CP) {f3(e['S0']['cp']['sat'])}，sat(CB) {f3(e['S0']['cb']['sat'])}，"
              f"abst(CB) {f3(e['S0']['cb']['abst'])}，Δsat(CB−CP) {f3(d['mean'])} [{f3(d['lo'])}, {f3(d['hi'])}]；COND_T sat {f3(e['cond_t']['summary']['sat'])}")
    # E4：外层场景 bootstrap
    result["E4"] = {}
    for m in MATCHERS:
        e = e4_outer17(pops[m], B_outer, R_inner)
        result["E4"][m] = e
        s, cr = e["summary"], e["count_rule"]
        print(f"\nE4 {m}（B_o={B_outer}，R={R_inner}）：Δsat(CB−CP) 均值 {f3(s['dsat_cp']['mean'])} [{f3(s['dsat_cp']['q025'])}, {f3(s['dsat_cp']['q975'])}]；"
              f"Δ≤0 的次数 {cr['n_nonpositive']}/{cr['B_outer']}（≤{cr['max_allowed']} → {cr['passes']}）；Δsat(CB−CP_g) {f3(s['dsat_cpg']['mean'])}")
    # E9：按对条件的对照
    result["E9"] = {}
    for m in MATCHERS:
        result["E9"][m] = run_cell17(pops_e9[m], R=R_e, tag=f"E9/{m}")
        print_cell17(f"E9 {m}（按对条件，m=40）", result["E9"][m])
        viol = viol_of(pops_e9[m])
        result["E9"][m]["deff_rho"] = dict(zip(("deff", "rho"), map(float, estimate_deff(viol, pops_e9[m].scene))))
    # E10：n_T
    result["E10"] = {}
    for m in MATCHERS:
        result["E10"][m] = {}
        for nt in NT_LIST:
            c = run_cell17(pops[m], n_T=nt, R=R_e, tag=f"E10/{m}/nT{nt}", min_scenes=int(math.ceil(nt / 2)))
            result["E10"][m][str(nt)] = c
            print_cell17(f"E10 {m} n_T={nt}", c, methods=("cp", "cpg", "cb", "vt0", "topk0.2"))
    # G2b 与 §10
    result["G2b"] = judge_g2b(judg, result["E4"])
    result["writing"] = writing_conditions(main_json, result["E9"], result["E3"], result["E1"])
    g = result["G2b"]
    print("\n================ G2b 的机械结果（预注册 16 §7、变更 1 B6、B7）================")
    for m, v in g["per_matcher"].items():
        print(f"  {m}: 达标 {v['standard']}（改善通过 {v['improve_pass']}）；L4 {v['L4']}；E4 计数 {v['e4_count']['n_nonpositive']}/{v['e4_count']['B_outer']} → {v['e4_pass']}；稳健达标 = {v['robust']}")
    print(f"档位：{g['tier']}（稳健达标 {g['n_robust']}/2）。{g['note']}")
    return result


def R_main_e3(R_e):
    """E3 的 R 与主分析相同（§9：R = 1000）；--R 缩小只用于合成走通。"""
    return R_e if R_e != R_SEC else R_MAIN


# --------------------------------------------------------------------------- #
# 阶段：c1（§8、B11）
# --------------------------------------------------------------------------- #
def _c1_pairs(dm, dt, mask_main):
    """主设计里给定掩码的退化对与它们的孪生干净对，按基对 pair_id 一一配对；两侧的 pair_id 都写成基对的 id。返回 (clean, cond)。"""
    twin_by_base = {dt["twin_of"][i]: i for i in range(len(dt["twin_of"])) if dt["twin_of"][i]}
    keep_m = np.array([i for i in np.nonzero(mask_main)[0] if dm["pair_keys"][i] in twin_by_base], dtype=int)
    keep_t = np.array([twin_by_base[dm["pair_keys"][i]] for i in keep_m], dtype=int)
    ids = np.array([dm["pair_keys"][i] for i in keep_m], dtype=object)

    def pick(d, ix):
        return dict(pair_id=ids, seq_id=np.array([d["scene_names"][d["scene"][i]] for i in ix], dtype=object),
                    viol=(~(d["err"][ix] <= TAU)).astype(float), hist_n=d["hist_n"][ix], hist_c=d["hist_c"][ix], hist_c5=d["hist_c5"][ix])
    return pick(dt, keep_t), pick(dm, keep_m)


def c1_test17(dm, dt, B=C1_B, seed=C1_SEED):
    """§8：每个匹配器、每个退化类的每一档：ΔECE_w10 = ECE(退化) − ECE(孪生干净)，配对场景 bootstrap。最强档（下标 2）判 5 类；
    『达到预注册的决策条件』= 5 类中至少 2 类为正（B11）。mixed 与下标 0、1 只作描述。"""
    centers = V1._CENTERS
    out = {}
    for m in MATCHERS:
        a, t = dm[m], dt[m]
        res = dict(levels={}, mixed=None)
        in_twin_k = np.isin(a["k"], TWIN_K)
        for kind in KINDS:
            for lv in (0, 1, 2):
                cname = f"{kind}:{lv}"
                mk = in_twin_k & (a["cond"] == COND_INDEX[cname])
                clean, cond = _c1_pairs(a, t, mk)
                if len(cond["pair_id"]) == 0:
                    res["levels"][cname] = dict(n=0)
                    continue
                main = V1.compare_to_clean(dict(clean), dict(cond), B=B, seed=seed, kind=None)
                c5 = V1.compare_to_clean(dict(clean, hist_c=clean["hist_c5"]), dict(cond, hist_c=cond["hist_c5"]), B=B, seed=seed, kind=None)
                res["levels"][cname] = dict(n_pairs=int(len(cond["pair_id"])), n_scenes=int(len(set(cond["seq_id"]))), main_3px=main, sensitivity_5px=c5,
                                            positive=bool(main["degrades"]), positive_5px=bool(c5["degrades"]))
        mk = in_twin_k & (a["cond"] == COND_INDEX["mixed"])
        clean, cond = _c1_pairs(a, t, mk)
        if len(cond["pair_id"]):
            res["mixed"] = dict(n_pairs=int(len(cond["pair_id"])), main_3px=V1.compare_to_clean(dict(clean), dict(cond), B=B, seed=seed, kind=None))
        strongest = {kind: res["levels"].get(f"{kind}:2", {}).get("positive", False) for kind in KINDS}
        res["strongest_level_positive"] = strongest
        res["n_classes_positive"] = int(sum(strongest.values()))
        res["decision_condition_met"] = bool(res["n_classes_positive"] >= 2)
        # 全部孪生对
        hn, hc, hc5 = (T11._parse_hist(t[k]).sum(0) for k in ("hist_n", "hist_c", "hist_c5"))
        tot = hn.sum()
        mc = float((centers * hn).sum() / tot) if tot > 0 else float("nan")
        res["twin_all"] = dict(n_pairs=int(len(t["err"])), n_matches=int(tot), ece_w10=V1.ece_equal_width(hn, hc, 10),
                               ece_w10_c5=V1.ece_equal_width(hn, hc5, 10), mean_conf=mc, accuracy_3px=float(hc.sum() / tot) if tot > 0 else float("nan"),
                               conf_minus_acc_3px=mc - float(hc.sum() / tot) if tot > 0 else float("nan"),
                               overconfident=bool(tot > 0 and mc > hc.sum() / tot),
                               effective_bins=V1.effective_bins(hn)["effective"] if tot > 0 else None)
        res["note"] = ("『达到预注册的决策条件』，不是统计检验，也没有控制 5 类之间的总错误率（B11）；mixed 不计入 5 类；"
                       "10 箱 ECE 因箱内取中心，量化误差上界约 0.02")
        out[m] = res
    return out


def stage_c1(dm, dt, meta):
    result = dict(meta=meta, C1=c1_test17(dm, dt))
    print("\n================ T17 C1-D（预注册 16 §8、变更 1 B11）================")
    for m, r in result["C1"].items():
        print(f"\n{m}：5 类中最强档为正 {r['n_classes_positive']}/5 → 达到决策条件 = {r['decision_condition_met']}；孪生对 {r['twin_all']['n_pairs']} 对，"
              f"ECE_w10 {r['twin_all']['ece_w10']:.4f}，置信度−正确率 {r['twin_all']['conf_minus_acc_3px']:+.4f}")
        for kind in KINDS:
            for lv in (0, 1, 2):
                x = r["levels"].get(f"{kind}:{lv}")
                if x and x.get("n_pairs"):
                    mn = x["main_3px"]
                    print(f"   {kind}:{lv}  n_scenes={x['n_scenes']:>3}  Δ {mn['delta_ece_w10']:+.4f} [{mn['ci_lower']:+.4f}, {mn['ci_upper']:+.4f}] → {'正' if x['positive'] else '否'}"
                          f"（5 px：{'正' if x['positive_5px'] else '否'}）")
    return result


# --------------------------------------------------------------------------- #
# 合成数据（只用于 --selftest 与 --synthetic，不读任何真实数据）
# --------------------------------------------------------------------------- #
def _synth_scenes(n, prefix, seed):
    rng = np.random.default_rng(seed)
    return [dict(scene_key=f"{prefix}/P{i:04d}", split=prefix, zip="synthetic.zip", member=f"images/P{i:04d}.png",
                 h=int(rng.integers(700, 1800)), w=int(rng.integers(700, 1800))) for i in range(n)]


def _cond_level(c):
    if c in ("clean", "twin_clean"):
        return 0.0
    if c == "mixed":
        return 1.5
    return 0.4 + 0.5 * int(c.split(":")[1])


def synth_csv(rows, seed, strength=1.0):
    """合成一个匹配器在 rows 上的 pairs.csv 列字典：误差随 s 与退化档位增大，置信度与误差负相关。"""
    rng = np.random.default_rng(seed)
    n = len(rows)
    diff = np.array([2.5 * r["s"] + _cond_level(r["condition"]) for r in rows])
    z = rng.normal(size=n)
    err = np.exp(1.2 * strength * diff + 0.9 * z - 0.3)
    conf = 1.0 / (1.0 + np.exp((np.log(err) - 0.2) * 0.9 + 0.5 * rng.normal(size=n)))
    inl = 1.0 / (1.0 + np.exp((np.log(err) - 0.0) * 0.7 + 0.8 * rng.normal(size=n)))
    logn = np.log1p(rng.integers(50, 2000, n)) - 0.3 * diff
    p_ok = np.clip(0.8 - 0.1 * diff, 0.05, 0.95)
    hn, hc, hc5 = [], [], []
    for i in range(n):
        nn = rng.integers(0, 20, 50)
        c = rng.binomial(nn, p_ok[i])
        c5 = np.minimum(nn, c + rng.binomial(nn - c, 0.3))
        hn.append(";".join(map(str, nn)))
        hc.append(";".join(map(str, c)))
        hc5.append(";".join(map(str, c5)))
    real = []
    for r in rows:
        c = r["condition"]
        if c in ("clean", "twin_clean"):
            real.append("")
        elif c == "mixed":
            real.append("mixed[gaussian_noise:%d>jpeg:%d]" % (int(rng.integers(0, 3)), int(rng.integers(0, 3))))
        else:
            real.append(c)
    obj = lambda x: np.array(x, dtype=object)  # noqa: E731
    return dict(pair_id=obj([r["row_id"] for r in rows]), scene_key=obj([r["scene_key"] for r in rows]),
                condition=obj([r["condition"] for r in rows]), design=obj([r["design"] for r in rows]),
                seq_id=obj([r["scene_key"] for r in rows]), kind=obj([r["design"] for r in rows]), split=obj([r["split"] for r in rows]),
                s_h=np.array([r["s"] for r in rows], float), s_max=np.array([r["s_max"] for r in rows], float),
                sc=np.array([r["sc"] for r in rows], float), crop_std=10.0 + 30.0 * rng.random(n),
                match_exception=obj([""] * n), deg_realized=obj(real), f_conf_mean=conf, f_inlier_ratio=inl, f_log_n=logn,
                error_px=err, hist_n=obj(hn), hist_c=obj(hc), hist_c5=obj(hc5))


def synth_inputs(set_name, rows, seed):
    """两个匹配器各合成一份 pairs.csv，走 assemble（与真实路径相同的核对）。两个匹配器的 crop_std 与 deg_realized 必须相同。"""
    base = synth_csv(rows, seed, 1.0)
    loaded = {}
    for i, m in enumerate(MATCHERS):
        d = synth_csv(rows, seed + 100 * (i + 1), 1.0 + 0.15 * i)
        d["crop_std"], d["deg_realized"] = base["crop_std"], base["deg_realized"]
        loaded[m] = (f"synthetic_{set_name}_{m}", "synthetic", d)
    return assemble(set_name, rows, loaded, {m: [] for m in MATCHERS})


def synth_rest(n_test, n_dev, s_max, seed):
    ts = _synth_scenes(n_test, "test", seed + 2)
    ds = _synth_scenes(n_dev, "dev", seed + 3)
    mrow = IDX.build_main_rows(ts, s_max, "main")
    return dict(main=synth_inputs("main", mrow, seed + 4), twin=synth_inputs("twin", IDX.build_twin_rows(mrow), seed + 5),
                e9=synth_inputs("e9", IDX.build_e9_rows(ts, s_max), seed + 6),
                devcal=synth_inputs("devcal", IDX.build_main_rows(ds, s_max, "devcal"), seed + 7))


def synth_pilot(n_pilot, seed):
    return synth_inputs("pilot", IDX.build_pilot_rows(_synth_scenes(n_pilot, "pilot", seed)), seed + 1)


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def selftest():
    import warnings
    warnings.filterwarnings("ignore")
    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        print(("  通过  " if cond else "  失败  ") + name + (f"  [{detail}]" if (detail and not cond) else ""))
        ok_all &= bool(cond)

    rng = np.random.default_rng(1)
    print("T17 分析脚本自检（只用合成数据）")

    # 1 select_all_ms(min_scenes=15) 与 run_t7.select_all 逐项相同
    same = True
    for t in range(6):
        nT = 29
        sc_id = np.repeat(np.arange(nT), 80)
        sT = np.clip(rng.beta(2, 3, nT * 80) + 0.15 * (sc_id % 5) / 5, 0, 1)
        vT = (rng.random(nT * 80) < 0.1 + 0.3 * sT).astype(float)
        mk = default_min_kept(0.20, 0.10)
        a, ca = T11.select_all_ms(sT, vT, sc_id, 0.20, 0.10, mk, 60, np.random.default_rng(5 + t), 15)
        b, cb_ = T7.select_all(sT, vT, sc_id, 0.20, 0.10, mk, 60, np.random.default_rng(5 + t))
        same &= all(a[k] == b[k] for k in ("cp", "cpg", "cb", "cbold")) and np.array_equal(ca, cb_)
    check("select_all_ms(ms=15) 与 run_t7.select_all 逐项相同（q、原因、cmin）", same)

    # 2 COND_T
    cT = np.array([0, 0, 0, 1, 1, 1, 1, 3])
    vT = np.array([0, 0, 0, 1, 0, 1, 0, 0], float)
    cond_all = np.array([0, 1, 2, 3, 0, 3, 5])
    keep, absent, nok = cond_t_keep(cT, vT, cond_all, 0.20, n_cond=17)
    check("COND_T：违约率 ≤ α 的条件被接受，不满足的与 T 中缺席的被拒绝",
          keep.tolist() == [True, False, False, True, True, True, False] and nok == 2 and absent == 14, f"{keep.tolist()} {nok} {absent}")
    keep2, _a, n0 = cond_t_keep(np.array([1, 1]), np.array([1.0, 1.0]), cond_all, 0.10, n_cond=17)
    check("COND_T：没有条件满足时返回 None（全拒答）", keep2 is None and n0 == 0)

    # 3 选择规则
    def st(*rows):
        return {m: dict(zip(S_CANDS, rows)) for m in MATCHERS}
    r1 = st((0.05, .5), (0.12, .4), (0.2, .3), (0.3, .3), (0.4, .25), (0.6, .1))
    check("pilot 规则第 1 层：最小的满足 0.15 ≤ v ≤ 0.50 且 cov* ≥ 0.20 的 s_max", choose_smax(r1) == (0.30, 1), str(choose_smax(r1)))
    r2 = st((0.05, .5), (0.12, .15), (0.2, .12), (0.3, .05), (0.4, .02), (0.6, .0))
    check("pilot 规则第 2 层：v > 0.10 且 cov* ≥ 0.10 的最小 s_max", choose_smax(r2) == (0.20, 2), str(choose_smax(r2)))
    r3 = st((0.05, .5), (0.08, .5), (0.2, .05), (0.3, .08), (0.4, .04), (0.6, .0))
    check("pilot 规则第 3 层：v > 0.10 中 min(cov*) 最大者", choose_smax(r3) == (0.40, 3), str(choose_smax(r3)))
    r3b = st(*[(0.2, .05)] * 6)
    check("第 3 层并列取较小的 s_max", choose_smax(r3b) == (0.10, 3))
    r4 = st(*[(0.02, .9)] * 6)
    check("没有候选 v_ALL > 0.10 时取 0.60", choose_smax(r4) == (0.60, 3))
    mix = {MATCHERS[0]: dict(zip(S_CANDS, [(0.3, .3)] * 6)), MATCHERS[1]: dict(zip(S_CANDS, [(0.6, .3)] * 2 + [(0.3, .3)] * 4))}
    check("两个匹配器必须同时满足（第二个匹配器在 0.10、0.20 上 v > 0.50）", choose_smax(mix) == (0.30, 1), str(choose_smax(mix)))

    # 4 冻结的 S1 与 sklearn 一致
    n = 600
    cal = dict(f_conf_mean=rng.random(n), f_inlier_ratio=rng.random(n), f_log_n=rng.normal(size=n))
    cal["error_px"] = np.exp(2.0 * (1 - cal["f_conf_mean"]) + rng.normal(size=n))
    ls = LogisticScore(T7.S1_COLS).fit(cal, tau=TAU)
    stt = export_s1(ls, n, int((~(cal["error_px"] <= TAU)).sum()))
    new = dict(f_conf_mean=rng.random(200), f_inlier_ratio=rng.random(200), f_log_n=rng.normal(size=200) * 3)
    new["f_conf_mean"][:3] = np.nan
    fr = FrozenS1(json.loads(json.dumps(stt)))
    check("FrozenS1 经 JSON 往返后与 sklearn 的 decision_function 逐位相同（含 NaN 补中位数与截尾）",
          np.array_equal(fr.decision(new), ls.score(new)) and np.array_equal(fr.risk(new), T7.sigmoid(ls.score(new))))
    check("S1 状态含 B5 要求的字段（截尾界、均值、标准差、截距、系数、求解器、版本）",
          all(k in stt for k in ("lo", "hi", "mu", "sd", "intercept", "coef", "solver", "sklearn", "numpy", "keep", "med", "n_iter", "converged")))
    dd = dict(conf=cal["f_conf_mean"], inl=cal["f_inlier_ratio"], logn=cal["f_log_n"], err=cal["error_px"])
    s1s, _why = fit_s1(dd, np.ones(n, bool))
    check("fit_s1 与直接拟合给出相同的系数", s1s is not None and s1s["coef"] == stt["coef"] and s1s["intercept"] == stt["intercept"])
    s1bad, why_b = fit_s1(dict(dd, err=np.zeros(n)), np.ones(n, bool))
    check("校准集 viol 只有一类时 fit_s1 返回 None 与原因，不抛异常", s1bad is None and "一类" in why_b, why_b)

    # 5 E4 计数规则与 G2b 档位
    check("E4 计数：Δ ≤ 0 的次数 ≤ 5 通过，NaN 计入",
          e4_count_rule([0.1] * 195 + [0.0] * 5)["passes"] and not e4_count_rule([0.1] * 194 + [0.0] * 5 + [np.nan])["passes"]
          and e4_count_rule([0.1] * 195 + [0.0] * 5)["n_nonpositive"] == 5)
    jj = lambda std, l4, imp=True: dict(g2_clause1=std, L4=l4, improve_pass=imp)  # noqa: E731
    ee = lambda ok: dict(count_rule=dict(passes=ok, n_nonpositive=0 if ok else 9, B_outer=200))  # noqa: E731
    g = judge_g2b({MATCHERS[0]: jj(True, True), MATCHERS[1]: jj(True, True)}, {m: ee(True) for m in MATCHERS})
    check("G2b：两个匹配器都稳健达标 → 方法加评测", g["n_robust"] == 2 and g["tier"] == "方法加评测")
    g = judge_g2b({MATCHERS[0]: jj(True, False), MATCHERS[1]: jj(True, True)}, {m: ee(True) for m in MATCHERS})
    check("G2b：达标但 L4 不过 → 不算稳健达标（B6）", g["n_robust"] == 1 and g["robust_matchers"] == [MATCHERS[1]] and "限于" in g["tier"])
    g = judge_g2b({MATCHERS[0]: jj(True, True), MATCHERS[1]: jj(True, True)}, {m: ee(False) for m in MATCHERS})
    check("G2b：E4 计数不过 → 评测类（B7）", g["n_robust"] == 0 and g["tier"] == "评测类")
    g = judge_g2b({MATCHERS[0]: jj(False, True, True), MATCHERS[1]: jj(False, True, True)}, {m: ee(True) for m in MATCHERS})
    check("G2b：改善通过但 L3 不过 → 不稳健（达标是前提）", g["n_robust"] == 0 and g["n_improve_pass"] == 2)

    # 6 判据：NaN 不过
    cell = dict(S0=dict(delta_sat_cb_vs=dict(cp=dict(mean=np.nan, lo=np.nan, G_work=np.nan, G_abst=np.nan),
                                            cpg=dict(mean=0.1, lo=0.01, G_work=0.1, G_abst=0.0)),
                        cb=dict(abst=0.1, cov=0.3, U=0.2, n_nonabst=10, R_mean=0.05, cap_err_mean=1.0, sat=0.9, sat_lo=0.8, sat_hi=1.0,
                                sat_nonabst=0.9, abst_why={}), cp=dict(sat=0.5), cpg=dict(sat=0.5)),
                params=dict(pop_viol_rate=0.4, pop_cap_err_mean=3.0))
    j = judge17(cell, 0.5)
    check("judge17：Δsat(CB−CP) 为 NaN 时 L1、L4、改善通过、达标一律不过", not j["L1"] and not j["L4"] and not j["improve_pass"] and not j["g2_clause1"])
    j = judge17(cell, 0.04)
    check("judge17：cov* < 0.05 时 F 不成立（no_feasible_point）", not j["feasible"] and j["no_feasible_point"])

    # 7 合成世界：assemble、pilot、分组
    pilot = synth_pilot(24, 11)
    t = pilot_tables(pilot, B=30)
    check("pilot_tables 给出 6 个候选 × 2 个匹配器的 v_ALL、cov*，并选出 s_max", all(len(t["per"][m]) == 6 for m in MATCHERS) and t["chosen_s_max"] in S_CANDS)
    check("pilot 的 v_ALL 在 s_max = 0.60 时不小于 0.10 时（合成数据的大趋势）",
          all(t["per"][m]["0.60"]["v_ALL"] >= t["per"][m]["0.10"]["v_ALL"] for m in MATCHERS))
    check("pilot 选择频率之和 = 1", abs(sum(t["selection_frequency"].values()) - 1.0) < 1e-9)
    s_max = 0.30
    rest = synth_rest(70, 40, s_max, 11)
    dm, dt = rest["main"], rest["twin"]
    pop = make_pop17(dm[MATCHERS[0]])
    names, masks, rho = make_groups17(pop, s_max)
    gm = dict(zip(names, masks))
    cond_sum = sum(gm[f"cond:{c}"].astype(int) for c in CONDS)
    check("E7：17 个条件分组恰好划分总体", bool((cond_sum == 1).all()))
    cls_sum = sum(gm[f"class:{c}"].astype(int) for c in CLASSES) + (pop.cond == COND_INDEX["mixed"]).astype(int)
    check("E7：6 类（clean + 5 类退化）加 mixed 恰好划分总体，mixed 不在类里", bool((cls_sum == 1).all()) and "class:mixed" not in gm)
    check("E7：s 三等分、放大 / 未放大、crop_std 各自划分总体",
          int(sum(gm[f"s:third{i}"].sum() for i in range(3))) == pop.n and int(gm["scale:up"].sum() + gm["scale:not_up"].sum()) == pop.n
          and int(gm["cstd:lt15"].sum() + gm["cstd:ge15"].sum()) == pop.n and bool(gm["all"].all()))
    sc_sum = sum(gm[f"scalecond:{tg}|{c}"].astype(int) for tg in ("up", "not_up") for c in CONDS)
    check("B9：放大 × 条件的交叉组恰好划分总体", bool((sc_sum == 1).all()))
    check("mixed 的算子数 / 最高档按 deg_realized 解析", parse_mixed("mixed[gaussian_noise:1>jpeg:2]") == (2, 2) and parse_mixed("jpeg:1") is None
          and int(gm["mixed:n_ops=2"].sum()) == int((pop.cond == COND_INDEX["mixed"]).sum()))
    per_cond = [len(np.unique(pop.scene[pop.cond == i])) for i in range(len(CONDS))]
    check("每个条件的场景数相差不超过 1（assign_conditions 轮转）", max(per_cond) - min(per_cond) <= 1, str(per_cond))

    # 8 run_cell17 / COND_T / deploy 的一致性
    cellA = run_cell17(pop, R=12, tag="selftest", groups=(names, masks, rho))
    check("run_cell17 同时给出 CP、CP_g、CB、基线与 COND_T，且 COND_T 的逐轮记录齐全",
          all(k in cellA["S0"] for k in ("cp", "cpg", "cb", "all", "fix0.1", "vt0", "topk0.2")) and len(cellA["cond_t"]["per_rep"]["sat"]) == 12)
    dep = deploy_cell(pop, pop, tau=TAU, alpha=ALPHA, n_T=N_T, R=12, seed0=SEED0, min_scenes=MIN_SCENES)
    same_dep = all(dep["S0"][k]["sat"] == cellA["S0"][k]["sat"] and dep["S0"][k]["abst"] == cellA["S0"][k]["abst"] and dep["S0"][k]["cov"] == cellA["S0"][k]["cov"]
                   for k in ("cp", "cpg", "cb", "all", "vt0"))
    check("E3 部署模式在 T = P 时与 run_cell11 逐项相同（同一流、同一选择函数）", same_dep)
    check("E3：COND_T 在 T = P 时与 cond_t_cell 相同", dep["cond_t"]["summary"]["sat"] == cellA["cond_t"]["summary"]["sat"]
          and dep["cond_t"]["summary"]["cov"] == cellA["cond_t"]["summary"]["cov"])
    dg = diagnostics(pop, cellA)
    check("诊断列齐全（G_work / G_abst、cov | 非弃权、簇数、接受集占比）", all(k in dg for k in ("cp", "cpg", "cb", "cb_vs_cp", "cb_vs_cpg", "shares_cb")))
    sh = accepted_share(pop, [0.5, 0.5, np.nan, None])
    check("accepted_share：NaN 与 None 的轮次不计入，占比之和 = 1", sh.get("n_nonabst", 0) in (0, 2) and (sh.get("n_nonabst") == 0 or abs(sum(sh["share"].values()) - 1) < 1e-9))
    e5 = e5_s1(pop, stt, B=50)
    check("E5：返回 AURC 差与区间；S1 缺失时返回 available=False",
          isinstance(e5, tuple) and e5[0]["available"] and len(e5[0]["ci"]) == 2 and e5_s1(pop, None) == dict(available=False))

    # 9 孪生配对与 C1-D
    a, tw = dm[MATCHERS[0]], dt[MATCHERS[0]]
    mk = np.isin(a["k"], TWIN_K) & (a["cond"] == COND_INDEX["jpeg:2"])
    clean, cond = _c1_pairs(a, tw, mk)
    check("C1 配对：两侧 pair_id 逐项相同、来自同一场景、个数与掩码一致",
          np.array_equal(clean["pair_id"], cond["pair_id"]) and list(clean["seq_id"]) == list(cond["seq_id"]) and len(cond["pair_id"]) == int(mk.sum()))
    res = c1_test17(dm, dt, B=60)
    check("C1-D：每个匹配器 5 类 × 3 档与 mixed 都有结果，决策条件 = 5 类最强档中 ≥ 2 类为正",
          all(len([k for k in res[m]["levels"] if res[m]["levels"][k].get("n_pairs")]) == 15 for m in MATCHERS)
          and all(res[m]["decision_condition_met"] == (res[m]["n_classes_positive"] >= 2) for m in MATCHERS) and all(res[m]["mixed"] for m in MATCHERS))

    # 10 assemble 的核对会拒绝坏输入
    rows_m = IDX.build_main_rows(_synth_scenes(4, "test", 3), s_max, "main")[:240]
    nonex = {m: [] for m in MATCHERS}

    def raises(loaded, excl):
        try:
            assemble("main", rows_m, loaded, excl)
            return False
        except SystemExit:
            return True
    bad = synth_csv(rows_m, 3)
    bad["pair_id"][0] = "x"
    check("assemble：pair_id 集合与索引不一致时停下", raises({m: (m, "s", bad) for m in MATCHERS}, nonex))
    nan_ = synth_csv(rows_m, 3)
    nan_["f_conf_mean"][2] = np.nan
    check("assemble：特征含 NaN 时停下（预注册没有规定缺失处理）", raises({m: (m, "s", nan_) for m in MATCHERS}, nonex))
    check("assemble：两个匹配器的解码失败场景不同时停下",
          raises({m: (m, "s", synth_csv(rows_m, 3)) for m in MATCHERS}, {MATCHERS[0]: ["test/P0001"], MATCHERS[1]: []}))
    rows_k = [r for r in rows_m if r["scene_key"] != "test/P0001"]
    ex = assemble("main", rows_m, {m: (m, "s", synth_csv(rows_k, 3)) for m in MATCHERS}, {m: ["test/P0001"] for m in MATCHERS})
    check("assemble：共同的解码失败场景被两侧同时排除", all("test/P0001" not in ex[m]["scene_names"] and len(ex[m]["err"]) == 240 - 80 for m in MATCHERS),
          str(len(ex[MATCHERS[0]]["err"])))
    odd = synth_csv(rows_m, 3)
    odd["s_h"] = odd["s_h"] + 1e-3
    check("assemble：s_h 与索引不一致时停下", raises({m: (m, "s", odd) for m in MATCHERS}, nonex))

    # 11 分析阶段的排他登记与旁注 sha256
    import tempfile
    global ATTEMPTS
    old_att, old_td = ATTEMPTS, _tables_dir
    with tempfile.TemporaryDirectory() as td:
        ATTEMPTS = os.path.join(td, "t17_attempts.jsonl")
        globals()["_tables_dir"] = lambda: td
        ns = argparse.Namespace(technical_rerun=None)
        pth = registered("selftest", ns, dict(x=1), lambda: (dict(meta=dict(stage="x")), "t17_selftest"))
        side_ok = open(pth + ".sha256", encoding="utf-8").read().split()[0] == sha256_file(pth)
        time.sleep(1.1)
        try:
            registered("selftest", ns, dict(x=1), lambda: (dict(meta={}), "t17_selftest"))
            twice = False
        except SystemExit:
            twice = True
        time.sleep(1.1)
        pth2 = registered("selftest", argparse.Namespace(technical_rerun="测试"), dict(x=1), lambda: (dict(meta={}), "t17_selftest"))
        ev = [json.loads(x) for x in open(ATTEMPTS, encoding="utf-8") if x.strip()]
        check("分析阶段登记：写出旁注 sha256；同一阶段第二次运行被拒绝；--technical-rerun 允许并记录 parents",
              side_ok and twice and os.path.isfile(pth2) and sum(e["event"] == "end" for e in ev) == 2 and ev[-2]["parents"])
        ATTEMPTS = old_att
        globals()["_tables_dir"] = old_td

    # 12 常量
    check("守卫常量：复用脚本 SHA 与 T9 记录的 T7 一致", REUSED_SHA["d2-reliability/scripts/run_t7.py"] == T9.T7_SCRIPT_SHA)
    check("COND_INDEX 覆盖 17 个条件与 twin_clean", len(COND_INDEX) == 18 and COND_INDEX["twin_clean"] == 17)
    print("\n" + ("自检全部通过" if ok_all else "自检有失败项"))
    return ok_all


# --------------------------------------------------------------------------- #
# 合成走通（pilot 之外全部阶段，小规模）
# --------------------------------------------------------------------------- #
def run_synthetic(args):
    import warnings
    warnings.filterwarnings("ignore")
    R = args.R or 30
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    args.synthetic = True
    pilot = synth_pilot(30, 21)
    t, s1, _why = stage_pilot(pilot, None, B=40)
    frozen = dict(s_max=t["chosen_s_max"], layer=t["chosen_layer"], s1=s1)
    rest = synth_rest(60, 40, frozen["s_max"], 21)
    pops = {m: make_pop17(rest["main"][m]) for m in MATCHERS}
    pops_e9 = {m: make_pop17(rest["e9"][m], m=IDX.M_E9) for m in MATCHERS}
    pops_dc = {m: make_pop17(rest["devcal"][m]) for m in MATCHERS}
    meta = meta_block("main", args, "SYNTHETIC", "SYNTHETIC", "SYNTHETIC", {}, frozen=frozen)
    main = stage_main(pops, frozen, meta, R)
    main_json = json.loads(json.dumps(main, default=jdefault))
    sec = stage_secondary(pops, pops_e9, pops_dc, main_json, dict(meta, stage="secondary"), R, 6, max(R // 2, 5))
    c1 = stage_c1(rest["main"], rest["twin"], dict(meta, stage="c1"))
    outdir = os.path.join(ROOT, "results", "tables")
    os.makedirs(outdir, exist_ok=True)
    for name, obj in (("pilot", dict(pilot=t, s1=s1)), ("main", main), ("secondary", sec), ("c1", c1)):
        p = os.path.join(outdir, f"t17_{name}_SYNTHETIC_{ts}.json")
        dump_json(obj, p)
        print(f"[合成] 写入 {os.path.relpath(p, ROOT)}")
    print("合成走通完成：输出带 _SYNTHETIC，仅用于检查代码，不得进入论文。")


# --------------------------------------------------------------------------- #
# 真实阶段
# --------------------------------------------------------------------------- #
def _runs(args):
    runs = {}
    for s, m, r in (args.run or []):
        if s not in M17.SETS or m not in MATCHERS:
            raise SystemExit(f"--run 的参数无效：{s} {m}（集合 {sorted(M17.SETS)}，匹配器 {MATCHERS}）")
        runs.setdefault(s, {})[m] = r
    return runs


def _blob(p):
    return _git("rev-parse", f"HEAD:{p}").stdout.strip()


def _ts():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def _tables_dir():
    d = os.path.join(ROOT, "results", "tables")
    os.makedirs(d, exist_ok=True)
    return d


def _input_meta(data):
    return {m: dict(run_id=d["run_id"], pairs_csv_sha256=d["sha"], n_rows=len(d["err"]), n_scenes=len(d["scene_names"]),
                    excluded_scenes=d["excluded_scenes"]) for m, d in data.items()}


def _rel(p):
    try:
        return os.path.relpath(p, ROOT)
    except ValueError:
        return p


def write_out(result, prefix):
    p = os.path.join(_tables_dir(), f"{prefix}_{_ts()}.json")
    dump_json(result, p, exclusive=True)
    with open(p + ".sha256", "w", encoding="utf-8") as f:
        f.write(f"{sha256_file(p)}  {os.path.basename(p)}\n")
    print(f"\n已写入 {_rel(p)}（sha256 {sha256_file(p)[:16]}…）。请立即备份到仓库外。")
    return p


ATTEMPTS = os.path.join(ROOT, "results", "tables", "t17_attempts.jsonl")


def registered(stage, args, info, fn):
    """`15` A9 第 1 条：分析阶段的排他登记。fn() 返回 (结果, 文件前缀)；写出后登记 end。"""
    M11 = M17.M11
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


def real_pilot(args):
    pc, head, blob, _ = guard("pilot", need_frozen=False)
    data = load_set("pilot", _runs(args).get("pilot", {}), pc, _blob(ME_MATCH))

    def fn():
        t, s1, why = stage_pilot(data, None)
        frozen = dict(
            s_max=t["chosen_s_max"], layer=t["chosen_layer"], candidates=list(S_CANDS), pilot_table=t["per"], selection_frequency=t["selection_frequency"],
            bootstrap=t["bootstrap"], s1=s1, s1_fit_status=why, manifest_sha256=IDX.file_sha256(IDX.MANIFEST), pilot_index_sha256=IDX.file_sha256(IDX.PILOT),
            pilot_runs=_input_meta(data), lib_state=lib_state(), prereg_commit=pc, git_head=head,
            script_blobs={p: _blob(p) for p in [ME, ME_MATCH, ME_IDX] + list(REUSED_SHA) + [T9.ME]},
            time=datetime.datetime.now().isoformat(timespec="seconds"))
        dump_json(frozen, IDX.FROZEN, exclusive=True)
        print(f"\n已写入 {IDX.FROZEN_REL}（独占创建）。下一步：检查上表，提交它，再运行 t17_dota_index.py --test。pilot 只运行一次。")
        return dict(meta=dict(stage="pilot", script_blob=blob, prereg_commit=pc, git_head=head), pilot=t, frozen_file=IDX.FROZEN_REL,
                    input=_input_meta(data)), "t17_pilot"
    registered("pilot", args, dict(git_head=head, prereg_commit=pc, script_blob=blob), fn)


def _load_main_like(args, sets):
    pc, head, blob, fr = guard(args.stage, need_frozen=True)
    runs = _runs(args)
    mblob = _blob(ME_MATCH)
    data = {s: load_set(s, runs.get(s, {}), pc, mblob) for s in sets}
    for s, d in data.items():
        for m in MATCHERS:
            if not np.allclose(d[m]["s_max"], fr["s_max"]):
                raise SystemExit(f"守卫失败：{s}/{m} 的 s_max 与冻结文件的 {fr['s_max']} 不一致")
    return pc, head, blob, fr, data


def real_main(args):
    pc, head, blob, fr, data = _load_main_like(args, ["main"])
    d = data["main"]
    pops = {m: make_pop17(d[m]) for m in MATCHERS}

    def fn():
        meta = meta_block("main", args, pc, head, blob, {m: d[m]["sha"] for m in MATCHERS}, frozen=fr, extra=dict(input=_input_meta(d)))
        return stage_main(pops, fr, meta, R_MAIN), "t17_main"
    registered("main", args, dict(git_head=head, prereg_commit=pc, script_blob=blob), fn)


def check_main_json(path, blob, pc, d):
    """§11 守卫 5：main 结果文件的 SHA256（与旁注文件一致）、脚本 blob、预注册提交、输入 sha256、冻结文件必须与本次一致。"""
    check_no_void(path)
    side = path + ".sha256"
    if not os.path.isfile(side) or open(side, encoding="utf-8").read().split()[0] != sha256_file(path):
        raise SystemExit("守卫失败：main 结果文件的 SHA256 与旁注文件不一致（或缺旁注文件）")
    with open(path, encoding="utf-8") as f:
        mj = json.load(f)
    mm = mj["meta"]
    if (mm.get("stage") != "main" or mm.get("script_blob") != blob or mm.get("prereg_commit") != pc or mm.get("synthetic")
            or any(mm["input_sha256"][m] != d[m]["sha"] for m in MATCHERS) or mm.get("frozen_sha256") != sha256_file(IDX.FROZEN)
            or mm.get("lib_state") != lib_state()):
        raise SystemExit("守卫失败：主分析 JSON 的阶段、脚本 blob、预注册提交、输入、冻结文件或库状态与现在不一致")
    return mj


def real_secondary(args):
    if not args.main_json:
        raise SystemExit("--stage secondary 需要 --main-json")
    pc, head, blob, fr, data = _load_main_like(args, ["main", "e9", "devcal"])
    mj = check_main_json(args.main_json, blob, pc, data["main"])
    d = data["main"]
    pops = {m: make_pop17(d[m]) for m in MATCHERS}
    pops_e9 = {m: make_pop17(data["e9"][m], m=IDX.M_E9) for m in MATCHERS}
    pops_dc = {m: make_pop17(data["devcal"][m]) for m in MATCHERS}

    def fn():
        meta = meta_block("secondary", args, pc, head, blob, {s: {m: data[s][m]["sha"] for m in MATCHERS} for s in data}, frozen=fr,
                          extra=dict(main_json=os.path.relpath(args.main_json, ROOT), main_json_sha256=sha256_file(args.main_json),
                                     input={s: _input_meta(data[s]) for s in data}))
        return stage_secondary(pops, pops_e9, pops_dc, mj, meta, R_SEC, E4_B_OUTER, E4_R_INNER), "t17_secondary"
    registered("secondary", args, dict(git_head=head, prereg_commit=pc, script_blob=blob), fn)


def real_c1(args):
    if not args.main_json:
        raise SystemExit("--stage c1 需要 --main-json")
    pc, head, blob, fr, data = _load_main_like(args, ["main", "twin"])
    check_main_json(args.main_json, blob, pc, data["main"])

    def fn():
        meta = meta_block("c1", args, pc, head, blob, {s: {m: data[s][m]["sha"] for m in MATCHERS} for s in data}, frozen=fr,
                          extra=dict(main_json=os.path.relpath(args.main_json, ROOT), main_json_sha256=sha256_file(args.main_json),
                                     input={s: _input_meta(data[s]) for s in data}))
        return stage_c1(data["main"], data["twin"], meta), "t17_c1"
    registered("c1", args, dict(git_head=head, prereg_commit=pc, script_blob=blob), fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="只做守卫")
    ap.add_argument("--stage", choices=("pilot", "main", "secondary", "c1"))
    ap.add_argument("--run", nargs=3, action="append", metavar=("SET", "MATCHER", "RUN_ID"))
    ap.add_argument("--main-json", default=None)
    ap.add_argument("--R", type=int, default=None, help="只用于 --synthetic；正式阶段的 R 由预注册固定")
    ap.add_argument("--technical-rerun", default=None, help="技术失败后重跑某阶段的原因（写入登记与 meta；`15` A9）")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.synthetic:
        run_synthetic(args)
        return
    if not args.stage:
        ap.error("需要 --stage、--selftest 或 --synthetic")
    if args.R is not None:
        raise SystemExit("正式阶段不接受 --R：R 由预注册固定")
    if args.check_only:
        pc, head, blob, _ = guard(args.stage, need_frozen=args.stage != "pilot")
        print(f"守卫通过（{args.stage}）：预注册（提交 {pc[:8]}）、T17 三个脚本与开发集清单已提交且未改；复用脚本 SHA256 与 T11 相同；HEAD {head[:8]}；本脚本 blob {blob[:8]}")
        return
    {"pilot": real_pilot, "main": real_main, "secondary": real_secondary, "c1": real_c1}[args.stage](args)


if __name__ == "__main__":
    main()
