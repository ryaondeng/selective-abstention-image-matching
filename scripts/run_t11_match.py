# -*- coding: utf-8 -*-
"""T11：在 LLVIP 上生成图像对并运行匹配器（一次运行 = 一个匹配器 × 一种模态，2080 对）。

**定义全部以预注册为准，本脚本只实现，不决定**：
    pre-specified-llvip-protocol §2.2–§2.7、§11

图像对（§2.3）：
    xmod（主） img0 = warp(红外_t, H_w)，img1 = 可见光_t
    same（对照）img0 = warp(可见光_t, H_w)，img1 = 可见光_t
    两张图先缩放到长边 1024（1280×1024 → 1024×819），再对 img0 施加索引里的 H_w；GT（img0 → img1）= H_w⁻¹。

**纪律（§11）**：终端与日志只打印进度、耗时与异常数，不打印也不汇总任何误差、违约率或 AUC。
本脚本不提供「只跑几对」的调试开关：正式运行之前，LLVIP 上不得运行任何匹配器。
自检只用合成数据与 HPatches 校准集（开发数据）。

用法（在 d2-reliability/ 下，PYTHONIOENCODING=utf-8）：
    python scripts/run_t11_match.py --selftest            # 单应方向、合成匹配、索引一致性；不读 LLVIP 图像
    python scripts/run_t11_match.py --check-hpatches      # HPatches 校准集 5 张图的同模态 warp + LightGlue（可打印误差）
    python scripts/run_t11_match.py --check-only          # 只做守卫
    python scripts/run_t11_match.py --matcher lightglue_superpoint --modality xmod      # 正式运行
重跑：只允许技术性失败（异常、显存）后整组重跑，须给 --technical-rerun "原因"；第一次的输出保留。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(ROOT, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import t11_llvip_index as IDX  # noqa: E402

PREREG = "pre-specified-llvip-protocol"
ME = "d2-reliability/scripts/run_t11_match.py"
GUARDED = [
    "d2-reliability/scripts/t11_llvip_index.py",
    "d2-reliability/scripts/run_t11_match.py",
    "d2-reliability/scripts/run_t11.py",
    "d2-reliability/data/index/llvip_t11.jsonl",
]
MATCHERS = ("lightglue_superpoint", "tiny_roma")
MODALITIES = ("xmod", "same")
LONG_EDGE = 1024
ORIG_W, ORIG_H = 1280, 1024
SCALE = LONG_EDGE / ORIG_W          # 0.8：error_px_orig = error_px / SCALE
TAU_PRIMARY = 5.0                    # 只用于 viol 列；分析脚本从 error_px 重新计算
MATCH_CORRECT_PX = 3.0
MATCH_CORRECT_PX_C5 = 5.0            # §7 敏感性：hist_c5
HIST_BINS = 50
EXPECT_ROWS = 2080
MAX_MATCH_EXCEPTIONS = 20            # 变更 1 A9 第 4 条：超过 20 对 → NEEDS_REVIEW


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# 运行登记（变更 1 A9 第 1 条）：只追加的 jsonl；start 与 end 两种事件
# --------------------------------------------------------------------------- #
def read_attempts(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _append_event(path, ev):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def attempt_start(path, key, technical_rerun, info):
    """已有同一 key 的 start 记录（含没有 end 的）且没给 --technical-rerun 时拒绝。返回 (attempt_id, 之前的 attempt_id 列表)。"""
    prev = [e["attempt_id"] for e in read_attempts(path) if e.get("event") == "start" and e.get("key") == key]
    if prev and not technical_rerun:
        raise SystemExit(f"守卫失败：{key} 已有登记的运行 {prev}。每组只运行一次（预注册 §11、变更 1 A9）；"
                         "技术失败后整组重跑须给 --technical-rerun \"原因\"")
    aid = f"{key}@{datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    _append_event(path, dict(event="start", key=key, attempt_id=aid, time=datetime.datetime.now().isoformat(timespec="seconds"),
                             technical_rerun=technical_rerun or None, parents=prev, **info))
    return aid, prev


def attempt_end(path, key, aid, status, **info):
    _append_event(path, dict(event="end", key=key, attempt_id=aid, time=datetime.datetime.now().isoformat(timespec="seconds"),
                             status=status, **info))


def is_technical(e: BaseException) -> bool:
    """变更 1 A9 第 2 条：显存不足与 CUDA 错误是技术失败。"""
    msg = str(e).lower()
    return isinstance(e, MemoryError) or "outofmemory" in type(e).__name__.lower() or "out of memory" in msg or "cuda" in msg


# --------------------------------------------------------------------------- #
# 守卫（§11）
# --------------------------------------------------------------------------- #
def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def guard():
    """预注册与全部 T11 脚本、索引已提交且相对 HEAD 无改动。返回 (预注册 commit, HEAD, 本脚本 blob)。"""
    if not _git("log", "-1", "--format=%H", "--", PREREG).stdout.strip():
        raise SystemExit(f"守卫失败：预注册 {PREREG} 尚未提交，拒绝运行")
    if _git("diff", "--quiet", "HEAD", "--", PREREG).returncode != 0:
        raise SystemExit(f"守卫失败：预注册 {PREREG} 相对 HEAD 有未提交的改动，拒绝运行")
    for p in GUARDED:
        if not os.path.isfile(os.path.join(REPO, p)):
            raise SystemExit(f"守卫失败：缺少 {p}")
        if not _git("log", "-1", "--format=%H", "--", p).stdout.strip():
            raise SystemExit(f"守卫失败：{p} 尚未提交，拒绝运行")
        if _git("diff", "--quiet", "HEAD", "--", p).returncode != 0:
            raise SystemExit(f"守卫失败：{p} 相对 HEAD 有未提交的改动，拒绝运行")
    st = _git("status", "--porcelain", "--", "d2-reliability/d2r", "d2-reliability/scripts").stdout.strip()
    if st:
        raise SystemExit(f"守卫失败：d2r 或 scripts 下有未提交的改动：\n{st}")
    return (_git("log", "-1", "--format=%H", "--", PREREG).stdout.strip(),
            _git("rev-parse", "HEAD").stdout.strip(), _git("rev-parse", f"HEAD:{ME}").stdout.strip())


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# 图像对
# --------------------------------------------------------------------------- #
def warp_src(src: np.ndarray, Hw: np.ndarray) -> np.ndarray:
    """§2.4 第 4 步：双线性、边界填 0；输出尺寸与 src 相同。"""
    import cv2

    h, w = src.shape[:2]
    return cv2.warpPerspective(src, Hw, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def make_pair(zf, row: dict, modality: str, meta: dict):
    """读图、缩放、warp。返回 (img0, img1, H_gt)。"""
    from d2r.eval.image import read_image, resize_long_edge

    vis = read_image(zf, row["vis"])
    ir = read_image(zf, row["ir"])
    for name, im in (("可见光", vis), ("红外", ir)):
        if im.shape[:2] != (ORIG_H, ORIG_W):
            raise ValueError(f"{row['pair_id']} 的{name}尺寸 {im.shape[:2]} != ({ORIG_H}, {ORIG_W})")
    vis, _ = resize_long_edge(vis, LONG_EDGE)
    ir, _ = resize_long_edge(ir, LONG_EDGE)
    if vis.shape[:2] != (meta["height"], meta["width"]) or ir.shape[:2] != vis.shape[:2]:
        raise ValueError(f"{row['pair_id']} 缩放后尺寸 {vis.shape[:2]} 与索引假定的 {(meta['height'], meta['width'])} 不一致")
    Hw = np.array(row["H_w"], dtype=np.float64)
    src = ir if modality == "xmod" else vis
    img0 = warp_src(src, Hw)
    return img0, vis, np.linalg.inv(Hw)


def _record_cls():
    from d2r.eval.runner import PairRecord

    @dataclass
    class T11Record(PairRecord):
        s_h: float = float("nan")
        official_split: str = ""
        hist_c5: str = ""
        match_exception: str = ""        # 变更 1 A9 第 3 条：匹配器在 match 内抛出的非技术异常的类型

    return T11Record


def evaluate_one(adapter, row, modality, img0, img1, H_gt, Rec):
    """一对的匹配与记录。逻辑与 `d2r.eval.runner.evaluate_pair` 相同（单应估计、四角误差、逐点正确性、特征），
    GT 与缩放比按 §2.4 / §2.3，并多存 hist_c5。"""
    from d2r.eval.runner import _risk_score
    from d2r.features.config import pair_features
    from d2r.geometry.homography import estimate_homography, homography_corner_error

    t0 = time.perf_counter()
    size = (img0.shape[0], img0.shape[1])
    match_exc, meta_out = "", None
    try:
        result = adapter.match(img0, img1, row["pair_id"])
    except Exception as e:  # noqa: BLE001  变更 1 A9：显存 / CUDA 是技术失败（向上抛）；其余记为该对无匹配
        if is_technical(e):
            raise
        match_exc = type(e).__name__
        kpts0 = kpts1 = np.zeros((0, 2), dtype=np.float64)
        conf = np.zeros(0, dtype=np.float64)
    else:
        result.validate()                 # 接口约定不过 = 适配器缺陷 = 技术失败（A9 第 4 条），AssertionError 向上抛
        kpts0, kpts1, conf = result.kpts0, result.kpts1, result.confidence
        meta_out = result.meta
    H_est, inliers = estimate_homography(kpts0, kpts1)
    error = homography_corner_error(H_est, H_gt, size[0], size[1])
    proj = (H_gt @ np.hstack([kpts0, np.ones((len(kpts0), 1))]).T).T
    proj = proj[:, :2] / proj[:, 2:3]
    per_point_err = np.linalg.norm(proj - kpts1, axis=1)
    b = np.clip((np.asarray(conf) * HIST_BINS).astype(int), 0, HIST_BINS - 1)
    hist_n = np.bincount(b, minlength=HIST_BINS)

    def hist(thr):
        ok = per_point_err <= thr
        return np.bincount(b, weights=ok.astype(float), minlength=HIST_BINS).astype(int), ok

    hist_c, correct = hist(MATCH_CORRECT_PX)
    hist_c5, _ = hist(MATCH_CORRECT_PX_C5)
    feats = pair_features(kpts0, kpts1, conf, size, inliers)
    inl_ratio = float(inliers.mean()) if inliers.size else 0.0
    return Rec(
        pair_id=row["pair_id"], seq_id=row["prefix"], kind=modality, split="llvip",
        n_matches=int(kpts0.shape[0]), mean_conf=float(np.mean(conf)) if conf.size else 0.0,
        mma=float(correct.mean()) if correct.size else 0.0, inlier_ratio=inl_ratio,
        error_px=float(error), viol=int(not (error <= TAU_PRIMARY)),
        risk_score=_risk_score(conf, inl_ratio), runtime_ms=float((time.perf_counter() - t0) * 1000.0),
        synthetic=False, config="", condition=modality, error_px_orig=float(error) / SCALE, features=feats,
        hist_n=";".join(str(int(x)) for x in hist_n), hist_c=";".join(str(int(x)) for x in hist_c),
        s_h=float(row["s"]), official_split=row["official_split"],
        hist_c5=";".join(str(int(x)) for x in hist_c5), match_exception=match_exc,
    ), meta_out


# --------------------------------------------------------------------------- #
# 正式运行
# --------------------------------------------------------------------------- #
def find_previous(out_root, matcher, modality):
    """已有的同组结果目录（不论是否写完 manifest：中途崩溃的也算）。"""
    raw = os.path.join(out_root, "raw")
    if not os.path.isdir(raw):
        return []
    pre = f"t11_{matcher}_{modality}_"
    return sorted(d for d in os.listdir(raw) if d.startswith(pre) and os.path.isdir(os.path.join(raw, d)))


def attempts_path(out_root):
    return os.path.join(out_root, "raw", "t11_attempts.jsonl")


def run(args):
    from d2r.eval.runner import save_records
    from d2r.matchers import get_adapter

    prereg_commit, head, blob = guard()
    meta, rows = IDX.load_index(args.index)
    if len(rows) != EXPECT_ROWS:
        raise SystemExit(f"索引行数 {len(rows)} != {EXPECT_ROWS}")
    bad = IDX.check_rows(rows)
    if bad:
        raise SystemExit(f"索引检查失败：{bad[:5]}")
    prev = find_previous(args.out_root, args.matcher, args.modality)
    if prev and not args.technical_rerun:
        raise SystemExit(f"守卫失败：{args.matcher}/{args.modality} 已有结果目录 {prev}。预注册 §11：各运行一次；"
                         "技术性失败后整组重跑须给 --technical-rerun \"原因\"")
    if not os.path.isfile(args.zip):
        raise SystemExit(f"缺 {args.zip}")

    key = f"match/{args.matcher}/{args.modality}"
    run_id = f"t11_{args.matcher}_{args.modality}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    raw_dir = os.path.join(args.out_root, "raw", run_id)
    if os.path.exists(raw_dir):
        raise SystemExit(f"结果目录已存在，拒绝覆盖：{raw_dir}")
    aid, prev_att = attempt_start(attempts_path(args.out_root), key, args.technical_rerun,
                                  dict(run_id=run_id, git_head=head, prereg_commit=prereg_commit, match_script_blob=blob,
                                       index_sha256=IDX.index_sha256(args.index), device=args.device, previous_dirs=prev))
    os.makedirs(raw_dir)
    mpath = os.path.join(raw_dir, "manifest.json")
    with open(mpath, "x", encoding="utf-8") as f:            # 排他创建：status = started
        json.dump(dict(run_id=run_id, status="started", attempt_id=aid, matcher=args.matcher, modality=args.modality,
                       prereg_commit=prereg_commit, git_head=head, match_script_blob=blob), f, ensure_ascii=False, indent=1)
    log(f"[run] {run_id}：{len(rows)} 对 · {args.matcher} · {args.modality}（不打印任何误差或违约率）")

    records, exceptions, first_meta = [], [], None
    t0 = time.perf_counter()
    try:
        adapter = get_adapter(args.matcher, device=args.device)
        adapter.load()
        Rec = _record_cls()
        with zipfile.ZipFile(args.zip) as zf:
            for i, row in enumerate(rows, 1):
                try:
                    img0, img1, H_gt = make_pair(zf, row, args.modality, meta)
                    rec, mm = evaluate_one(adapter, row, args.modality, img0, img1, H_gt, Rec)
                    records.append(rec)
                    first_meta = first_meta or mm
                except Exception as e:  # noqa: BLE001  技术性失败：记录并继续，运行结束后整体判定
                    exceptions.append(dict(pair_id=row["pair_id"], type=type(e).__name__, msg=str(e)[:200]))
                    log(f"  [异常] {row['pair_id']}: {type(e).__name__}: {str(e)[:120]}")
                if i % 100 == 0 or i == len(rows):
                    n_me = sum(1 for r in records if r.match_exception)
                    log(f"  [{i}/{len(rows)}] {row['pair_id']}  已用 {time.perf_counter() - t0:.0f}s  技术异常 {len(exceptions)}  匹配器异常 {n_me}")
    except BaseException as e:                                # 崩溃、中断：登记 failed 后照常抛出
        attempt_end(attempts_path(args.out_root), key, aid, "failed", run_id=run_id, error=f"{type(e).__name__}: {str(e)[:200]}",
                    n_records=len(records), n_exceptions=len(exceptions))
        raise
    elapsed = time.perf_counter() - t0

    match_exc = {}
    for r in records:
        if r.match_exception:
            match_exc[r.match_exception] = match_exc.get(r.match_exception, 0) + 1
    n_me = sum(match_exc.values())
    if exceptions or len(records) != EXPECT_ROWS:
        status = "INCOMPLETE"
    elif n_me > MAX_MATCH_EXCEPTIONS:
        status = "NEEDS_REVIEW"
    else:
        status = "complete"
    csv_name = "pairs.csv" if status == "complete" else f"pairs_{status}.csv"
    if records:
        save_records(records, os.path.join(raw_dir, csv_name))
    manifest = dict(
        run_id=run_id, status=status, attempt_id=aid, previous_attempts=prev_att, matcher=args.matcher, modality=args.modality,
        device=args.device, n_rows=len(rows), n_records=len(records), n_exceptions=len(exceptions), exceptions=exceptions,
        n_match_exceptions=n_me, match_exception_types=match_exc,
        match_exception_pairs=[r.pair_id for r in records if r.match_exception],
        elapsed_sec=round(elapsed, 1), prereg=PREREG, prereg_commit=prereg_commit, git_head=head,
        match_script_blob=blob, index_sha256=IDX.index_sha256(args.index), index_path=os.path.relpath(args.index, ROOT),
        zip_path=os.path.relpath(args.zip, REPO), technical_rerun=args.technical_rerun or None,
        previous_runs=prev, adapter_meta={k: (list(v) if isinstance(v, tuple) else v) for k, v in (first_meta or {}).items()},
        pairs_csv=csv_name, pairs_csv_sha256=sha256_file(os.path.join(raw_dir, csv_name)) if records else None,
        tau_in_viol_column=TAU_PRIMARY, long_edge=LONG_EDGE, scale=SCALE,
        note="viol 列按 τ=5 写入仅为方便；分析脚本从 error_px 重新计算。本文件不含任何误差汇总。")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, default=str)
    attempt_end(attempts_path(args.out_root), key, aid, status, run_id=run_id, n_records=len(records),
                n_exceptions=len(exceptions), n_match_exceptions=n_me, pairs_csv_sha256=manifest["pairs_csv_sha256"])
    print(f"[完成] {run_id}：{len(records)}/{len(rows)} 对，技术异常 {len(exceptions)}，匹配器异常（记为无匹配）{n_me}，"
          f"用时 {elapsed:.0f}s，状态 {status}")
    print(f"       输出 {os.path.relpath(os.path.join(raw_dir, csv_name), ROOT)}")
    if status == "INCOMPLETE":
        print("⚠️ 有技术异常：这一组不能进分析。修好后整组重跑（--technical-rerun），并在 06 记录。")
        return 3
    if status == "NEEDS_REVIEW":
        print(f"⚠️ 匹配器异常超过 {MAX_MATCH_EXCEPTIONS} 对（变更 1 A9 第 4 条）：不进分析，在 06 记录异常类型与样例，由 T3 只依据异常信息判断。")
        return 4
    return 0


# --------------------------------------------------------------------------- #
# 自检（不读 LLVIP 图像、不运行 LLVIP 匹配）
# --------------------------------------------------------------------------- #
def _blob_image(h, w, pts, sigma=3.0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w), np.float32)
    for x, y in pts:
        img += 255.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    img = np.clip(img, 0, 255).astype(np.uint8)
    return np.repeat(img[:, :, None], 3, axis=2)


def _centroid(img, x, y, r=14):
    g = img[:, :, 0].astype(np.float64)
    x0, y0 = int(round(x)), int(round(y))
    xs, ys = np.arange(max(0, x0 - r), min(g.shape[1], x0 + r + 1)), np.arange(max(0, y0 - r), min(g.shape[0], y0 + r + 1))
    win = g[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    win = np.where(win > 20, win, 0.0)
    tot = win.sum()
    if tot <= 0:
        return np.array([np.nan, np.nan])
    return np.array([(win.sum(0) * xs).sum() / tot, (win.sum(1) * ys).sum() / tot])


def selftest():
    from PIL import Image as PILImage

    from d2r.geometry.homography import estimate_homography, homography_corner_error
    from d2r.synth.matches import synthetic_matches

    fails = []

    def check(name, cond, info=""):
        print(("  ok   " if cond else "  FAIL ") + name + (f"  {info}" if info else ""))
        if not cond:
            fails.append(name)

    print("run_t11_match 自检（只用合成数据；不读 LLVIP 图像）")
    h, w = IDX.H, IDX.W
    rng = np.random.default_rng(0)

    # 1. warp 方向：合成斑点图像经 warp_src 后，H_w⁻¹ 把 img0 上的斑点位置映回 src 上的位置；
    #    把 H_w 本身当 GT 用（方向反了）则明显对不上
    pts = np.array([[x, y] for x in (300, 450, 600, 750) for y in (250, 400, 550)], dtype=np.float64)
    src = _blob_image(h, w, pts)
    errs_ok, errs_rev, ss = [], [], []
    for k in range(12):
        pid = f"llvip/selftest/{k:06d}"
        Hw, s, _ = IDX.make_homography(pid)
        img0 = warp_src(src, Hw)
        Hinv = np.linalg.inv(Hw)
        for p in pts:
            pe = Hw @ np.array([p[0], p[1], 1.0])
            pe = pe[:2] / pe[2]
            if not (20 < pe[0] < w - 20 and 20 < pe[1] < h - 20):
                continue
            c = _centroid(img0, pe[0], pe[1])
            if np.isnan(c).any():
                continue
            back = Hinv @ np.array([c[0], c[1], 1.0])
            back = back[:2] / back[2]
            errs_ok.append(np.linalg.norm(back - p))
            wrong = Hw @ np.array([c[0], c[1], 1.0])
            wrong = wrong[:2] / wrong[2]
            errs_rev.append(np.linalg.norm(wrong - p))
            ss.append(s)
    errs_ok, errs_rev, ss = np.array(errs_ok), np.array(errs_rev), np.array(ss)
    check("warp 方向：H_w⁻¹ 把 warp 后的斑点映回原位（最大误差 < 0.6 px）", errs_ok.size > 50 and errs_ok.max() < 0.6,
          f"n={errs_ok.size} max={errs_ok.max():.3f} px")
    check("warp 方向：反向（把 H_w 当 GT）误差明显更大（s>0.05 的点，中位数 > 5 px）",
          (ss > 0.05).sum() > 10 and np.median(errs_rev[ss > 0.05]) > 5.0, f"median={np.median(errs_rev[ss > 0.05]):.1f} px")

    # 2. 合成匹配（noise_px=0、outlier_ratio=0）：按 H_gt 生成，估计后四角误差 < 1e-3 px；H_gt 换成 H_w（方向反）则明显变大
    ok_small, rev_big = [], []
    for k in range(6):
        pid = f"llvip/selftest/{k:06d}"
        Hw, s, _ = IDX.make_homography(pid)
        H_gt = np.linalg.inv(Hw)
        k0, k1, conf, _m = synthetic_matches(H_gt, (h, w), np.random.default_rng(k), noise_px=0.0, outlier_ratio=0.0)
        H_est, _ = estimate_homography(k0, k1)
        ok_small.append(homography_corner_error(H_est, H_gt, h, w))
        k0b, k1b, _c, _m = synthetic_matches(Hw, (h, w), np.random.default_rng(k), noise_px=0.0, outlier_ratio=0.0)
        H_est_b, _ = estimate_homography(k0b, k1b)
        rev_big.append((s, homography_corner_error(H_est_b, H_gt, h, w)))
    check("synthetic_matches 零噪声零外点：四角误差 < 1e-3 px", max(ok_small) < 1e-3, f"max={max(ok_small):.2e}")
    big = [e for s_, e in rev_big if s_ > 0.05]
    check("把 H_gt 换成 H_w（方向反了）时误差明显变大（> 5 px）", len(big) > 0 and min(big) > 5.0,
          f"min={min(big) if big else float('nan'):.1f}")

    # 3. 索引（读已生成的索引文件，只检查结构）
    if os.path.isfile(IDX.INDEX):
        meta, rows = IDX.load_index()
        bad = IDX.check_rows(rows)
        check("索引：26 个前缀、每个 80 行、序号差 ≥ 4、H_w 与重新生成的完全相同", not bad and len(rows) == EXPECT_ROWS, str(bad[:3]))
        data = IDX.serialize(IDX.build_rows())
        check("索引：重新生成的内容与已有索引逐字节相同", hashlib.sha256(data).hexdigest() == IDX.index_sha256())
    else:
        check("索引文件存在", False, IDX.INDEX)

    # 4. 变更 1 A8 第 2 条：走 make_pair 的实际读图、缩放、warp 与 GT 装配（内存 zip 里的合成图，不读 LLVIP）
    if os.path.isfile(IDX.INDEX):
        meta_i, rows_i = IDX.load_index()
        row = max(rows_i, key=lambda r: r["s"])
        common = [(x, y) for x in (380, 560, 740, 920) for y in (300, 480, 660)]       # 原图坐标，两种模态都有
        extra = (640, 560)                                                              # 只在红外里有
        vis_o = _blob_image(ORIG_H, ORIG_W, np.array(common, float), sigma=4.0)
        ir_o = _blob_image(ORIG_H, ORIG_W, np.array(common + [extra], float), sigma=4.0)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zw:
            for name, im in ((row["vis"], vis_o), (row["ir"], ir_o)):
                b = io.BytesIO()
                PILImage.fromarray(im).save(b, format="PNG")
                zw.writestr(name, b.getvalue())
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zr:
            out = {mod: make_pair(zr, row, mod, meta_i) for mod in MODALITIES}
        Hw = np.array(row["H_w"], float)
        ok_src, errs, errs_rev = True, [], []
        for mod, (img0, img1, H_gt) in out.items():
            ok_src &= img0.shape[:2] == (IDX.H, IDX.W) and img1.shape[:2] == (IDX.H, IDX.W)
            ok_src &= np.allclose(H_gt, np.linalg.inv(Hw))
            # 只在红外里有的地标：在 img1 坐标里的位置 → H_w → img0；xmod 必须有、same 必须没有
            ex1 = np.array([(extra[0] + 0.5) * IDX.W / ORIG_W - 0.5, (extra[1] + 0.5) * IDX.H / ORIG_H - 0.5])
            pe = Hw @ np.array([ex1[0], ex1[1], 1.0])
            pe = pe[:2] / pe[2]
            peak = img0[int(round(pe[1])) - 2:int(round(pe[1])) + 3, int(round(pe[0])) - 2:int(round(pe[0])) + 3, 0].max()
            ok_src &= (peak > 100) if mod == "xmod" else (peak < 20)
            for x, y in common:
                p1 = _centroid(img1, (x + 0.5) * IDX.W / ORIG_W - 0.5, (y + 0.5) * IDX.H / ORIG_H - 0.5)
                pe = Hw @ np.array([p1[0], p1[1], 1.0])
                pe = pe[:2] / pe[2]
                if not (20 < pe[0] < IDX.W - 20 and 20 < pe[1] < IDX.H - 20):
                    continue
                c0 = _centroid(img0, pe[0], pe[1])
                back = H_gt @ np.array([c0[0], c0[1], 1.0])
                errs.append(np.linalg.norm(back[:2] / back[2] - p1))
                wrong = Hw @ np.array([c0[0], c0[1], 1.0])
                errs_rev.append(np.linalg.norm(wrong[:2] / wrong[2] - p1))
        errs, errs_rev = np.array(errs), np.array(errs_rev)
        check(f"make_pair：尺寸 1024×819、H_gt = H_w⁻¹、xmod 的 img0 来自红外、same 来自可见光（索引中 s 最大的一行，s={row['s']:.3f}）", bool(ok_src))
        check("make_pair：img0 上的地标经 H_gt 映到 img1 上的对应地标（最大误差 < 1 px）", errs.size >= 12 and errs.max() < 1.0,
              f"n={errs.size} max={errs.max():.3f} px")
        check("make_pair：把 H_w 当 GT（方向反了）时误差明显变大（最小 > 5 px）", errs_rev.size >= 12 and errs_rev.min() > 5.0,
              f"min={errs_rev.min():.1f} px")
    # 5. 缩放比
    check("error_px_orig 的换算：1024/1280 = 0.8", abs(SCALE - 0.8) < 1e-12)
    # 6. 异常分类（变更 1 A9）
    check("技术失败的判定：显存不足、CUDA 错误是技术失败；其余匹配器异常不是",
          is_technical(RuntimeError("CUDA out of memory. Tried to allocate")) and is_technical(MemoryError())
          and is_technical(RuntimeError("CUDA error: an illegal memory access")) and not is_technical(ValueError("empty keypoints"))
          and not is_technical(IndexError("index 0 is out of bounds")))
    # 7. evaluate_one 的异常路径与 CSV 往返（假适配器，不运行任何匹配器）
    if os.path.isfile(IDX.INDEX):
        import tempfile

        from d2r.analysis.v2prime import load_pairs_csv
        from d2r.eval.runner import save_records

        class _Raise:
            def __init__(self, e):
                self.e = e

            def match(self, *a):
                raise self.e

        Rec = _record_cls()
        img = np.zeros((IDX.H, IDX.W, 3), np.uint8)
        H_gt = np.linalg.inv(np.array(row["H_w"], float))
        rec, _m = evaluate_one(_Raise(ValueError("no keypoints")), row, "xmod", img, img, H_gt, Rec)
        check("匹配器的非技术异常 → 该对记为无匹配（n=0、error=inf、viol=1、match_exception 有值）",
              rec.n_matches == 0 and np.isinf(rec.error_px) and rec.viol == 1 and rec.match_exception == "ValueError")
        try:
            evaluate_one(_Raise(RuntimeError("CUDA out of memory")), row, "xmod", img, img, H_gt, Rec)
            raised = False
        except RuntimeError:
            raised = True
        check("显存不足 → 向上抛（技术失败）", raised)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "pairs.csv")
            save_records([rec], p)
            d = load_pairs_csv(p)
            check("CSV 往返：含 s_h、official_split、hist_c5、match_exception 列，f_conf_mean 有限",
                  all(c in d for c in ("s_h", "official_split", "hist_c5", "match_exception"))
                  and np.isfinite(np.asarray(d["f_conf_mean"], float)).all(), str(sorted(d)[:40]))
    print("全部通过" if not fails else f"失败 {len(fails)} 项：{fails}")
    return not fails


def check_hpatches(args):
    """HPatches 校准集的前 5 个序列：第 1 张图 → 缩到长边 1024 → 用本文的 H_w 做同模态 warp → LightGlue → 误差。
    HPatches 校准集是开发数据，允许打印。"""
    from d2r.eval.image import read_image, resize_long_edge
    from d2r.geometry.homography import estimate_homography, homography_corner_error
    from d2r.matchers import get_adapter

    zp = os.path.join(REPO, "common", "datasets", "hpatches", "hpatches-sequences-release.zip")
    with open(os.path.join(ROOT, "data", "index", "splits", "hpatches_seed42.json"), encoding="utf-8") as f:
        cal = sorted(json.load(f)["cal"])[:5]
    adapter = get_adapter("lightglue_superpoint", device=args.device)
    adapter.load()
    res = []
    with zipfile.ZipFile(zp) as zf:
        for seq in cal:
            im = read_image(zf, f"hpatches-sequences-release/{seq}/1.ppm")
            im, _ = resize_long_edge(im, LONG_EDGE)
            h, w = im.shape[:2]
            pid = f"t11check/{seq}"
            Hw, s, _ = IDX.make_homography(pid, w, h)
            img0 = warp_src(im, Hw)
            r = adapter.match(img0, im, pid)
            r.validate()
            H_est, _ = estimate_homography(r.kpts0, r.kpts1)
            e = homography_corner_error(H_est, np.linalg.inv(Hw), h, w)
            res.append(e)
            print(f"  {seq}: s={s:.3f}  匹配 {len(r.kpts0)}  四角误差 {e:.3f} px")
    med = float(np.median(res))
    print(f"中位数 {med:.3f} px（预注册要求 < 3 px）→ {'通过' if med < 3.0 else '未通过'}")
    return med < 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-hpatches", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="只做守卫")
    ap.add_argument("--matcher", choices=MATCHERS)
    ap.add_argument("--modality", choices=MODALITIES)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index", default=IDX.INDEX)
    ap.add_argument("--zip", default=IDX.ZIP)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--technical-rerun", default=None, help="技术性失败后整组重跑的原因（写入 manifest）")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.check_hpatches:
        sys.exit(0 if check_hpatches(args) else 1)
    if args.check_only:
        pc, head, blob = guard()
        print(f"守卫通过：预注册（提交 {pc[:8]}）与 T11 脚本、索引已提交且未改动；HEAD {head[:8]}；本脚本 blob {blob[:8]}")
        return
    if not (args.matcher and args.modality):
        ap.error("正式运行需要 --matcher 与 --modality")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
