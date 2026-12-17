# -*- coding: utf-8 -*-
"""T17：在 DOTA 上生成图像对并运行匹配器（一次运行 = 一个匹配器 × 一份索引）。

**定义全部以预注册为准，本脚本只实现，不决定**：
    pre-specified-dota-protocol §2、§11，以及变更 1 的 B2、B3、B12

图像对：整图缩到短边 960 → 按索引的 (y0, x0) 取 960×960 块 → img1 = 块；
        img0 = 退化( warpPerspective(块, 索引里的 H_w) )；GT（img0 → img1）= H_w⁻¹。
几何一律读索引（B2 第 4 条），不在这里重新生成。

集合（--set）与索引、阶段（B12）：
    pilot   t17_pilot.jsonl      6 个候选 s_max × 200 场景 × 10 对；只需 prereg 与开发清单已提交
    devcal  t17_devcal.jsonl     开发校准池，E3 用；需要 t17_frozen.json 已提交
    main    t17_test_main.jsonl  test 主设计（937 × 80）
    twin    t17_test_twin.jsonl  干净孪生对（937 × 5）
    e9      t17_test_e9.jsonl    按对条件的对照（937 × 40）
    devcal、main、twin、e9 读 test 或开发校准池的像素，只在 t17_frozen.json 已提交且索引与之一致时运行。

**纪律**：终端与日志只打印进度、耗时与异常数，不打印也不汇总任何误差、违约率或 AUC；误差只写进 pairs.csv。
本脚本没有「只跑几对」的开关。自检只用合成图与内存 zip。

用法（d2-reliability/ 下，PYTHONIOENCODING=utf-8）：
    python scripts/run_t17_match.py --selftest
    python scripts/run_t17_match.py --check-only --set pilot
    python scripts/run_t17_match.py --set pilot --matcher lightglue_superpoint
重跑：只允许技术性失败（异常、显存）后整组重跑，须给 --technical-rerun "原因"；第一次的输出保留。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import math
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

import run_t11_match as M11  # noqa: E402  只用其运行登记与技术失败判定
import t17_dota_index as IDX  # noqa: E402

PREREG = IDX.PREREG
ME = "d2-reliability/scripts/run_t17_match.py"
ME_IDX = "d2-reliability/scripts/t17_dota_index.py"
ME_ANALYSIS = "d2-reliability/scripts/run_t17.py"
MATCHERS = ("lightglue_superpoint", "tiny_roma")
SETS = {   # 集合 → (索引文件, 是否需要冻结)
    "pilot": (IDX.PILOT, False),
    "devcal": (IDX.DEVCAL, True),
    "main": (IDX.TEST_MAIN, True),
    "twin": (IDX.TEST_TWIN, True),
    "e9": (IDX.TEST_E9, True),
}
TAU_PRIMARY = 3.0                      # 只用于 viol 列；分析脚本从 error_px 重新计算
MATCH_CORRECT_PX, MATCH_CORRECT_PX_C5, HIST_BINS = 3.0, 5.0, 50
NO_DEGRADE = ("clean", "twin_clean")
DEGRADE_BASE_SEED = 42


def rel(p):
    return os.path.relpath(p, REPO).replace("\\", "/")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# 图像与退化
# --------------------------------------------------------------------------- #
def decode_image(buf: bytes):
    """§2.2 第 1 条与 §2.1：OpenCV（IMREAD_COLOR → RGB，灰度复制成 3 通道、丢弃 alpha），失败再试 PIL；都失败返回 None。"""
    import cv2

    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(buf))
        im.load()
        return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return None


def resize_scene(img: np.ndarray, row: dict) -> np.ndarray:
    """§2.2 第 2 条：整图缩放到索引记录的 (nh, nw)；sc < 1 用 INTER_AREA，sc > 1 用 INTER_LINEAR；尺寸不变则不动。"""
    import cv2

    h, w = img.shape[:2]
    if (h, w) != (row["h"], row["w"]):
        raise ValueError(f"{row['scene_key']} 解码尺寸 {(h, w)} 与索引的 {(row['h'], row['w'])} 不一致")
    nh, nw = row["nh"], row["nw"]
    if (nh, nw) == (h, w):
        return img
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if row["sc"] < 1 else cv2.INTER_LINEAR)


def apply_degradation(img: np.ndarray, cond: str, pair_id: str, cfg: dict):
    """返回 (退化后的图, deg_realized)。随机数 = rng_for(pair_id, 42)。

    非 mixed：与 `apply_by_name` 完全相同。mixed：把 `apply_by_name` 与 `mixed` 的取数顺序原样展开，
    只为记录实际施加的算子与档位（B3 第 2 条），不改 ops.py；自检断言与 `apply_by_name` 逐字节相同。"""
    from d2r.degradation.ops import KINDS, apply, apply_by_name, rng_for

    if cond in NO_DEGRADE:
        return img, ""
    rng = rng_for(pair_id, DEGRADE_BASE_SEED)
    if cond != "mixed":
        return apply_by_name(img, cond, rng, cfg), cond
    n_ops = int(rng.integers(cfg["mixed"]["n_ops"][0], cfg["mixed"]["n_ops"][1] + 1))
    ops = list(rng.choice(list(KINDS), size=n_ops, replace=False))
    out, parts = img, []
    for kind in ops:
        lv = int(rng.integers(0, 3))
        out = apply(out, kind, level=lv, rng=rng, cfg=cfg)
        parts.append(f"{kind}:{lv}")
    return out, "mixed[" + ">".join(parts) + "]"


def make_pair(resized: np.ndarray, row: dict, cfg: dict):
    """返回 (img0, img1, H_gt, crop_std, deg_realized)。"""
    import cv2

    y0, x0 = row["y0"], row["x0"]
    crop = np.ascontiguousarray(resized[y0:y0 + IDX.CROP, x0:x0 + IDX.CROP])
    if crop.shape[:2] != (IDX.CROP, IDX.CROP):
        raise ValueError(f"{row['row_id']} 裁块尺寸 {crop.shape[:2]}")
    Hw = np.array(row["H_w"], dtype=np.float64)
    warped = cv2.warpPerspective(crop, Hw, (IDX.CROP, IDX.CROP), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    img0, realized = apply_degradation(warped, row["condition"], row["pair_id"], cfg)
    return img0, crop, np.linalg.inv(Hw), float(crop.std()), realized


# --------------------------------------------------------------------------- #
# 记录与一对的评估
# --------------------------------------------------------------------------- #
def _record_cls():
    from d2r.eval.runner import PairRecord

    @dataclass
    class T17Record(PairRecord):
        s_h: float = float("nan")          # 该对的几何强度 s = s_max·v
        s_max: float = float("nan")
        sc: float = float("nan")           # 整图缩放比
        crop_std: float = float("nan")
        design: str = ""
        scene_key: str = ""
        geometry_key: str = ""
        pair_key: str = ""                 # 不带候选后缀的 pair_id
        deg_realized: str = ""
        hist_c5: str = ""
        match_exception: str = ""

    return T17Record


def evaluate_one(adapter, row, img0, img1, H_gt, crop_std, realized, Rec):
    """逻辑与 run_t11_match.evaluate_one 相同（单应估计、四角误差、逐点正确性、特征），尺寸 960×960，多存几何与条件信息。"""
    from d2r.eval.runner import _risk_score
    from d2r.features.config import pair_features
    from d2r.geometry.homography import estimate_homography, homography_corner_error

    t0 = time.perf_counter()
    size = (img0.shape[0], img0.shape[1])
    match_exc, meta_out = "", None
    try:
        result = adapter.match(img0, img1, row["row_id"])
    except Exception as e:  # noqa: BLE001  显存 / CUDA 是技术失败（向上抛）；其余记为该对无匹配
        if M11.is_technical(e):
            raise
        match_exc = type(e).__name__
        kpts0 = kpts1 = np.zeros((0, 2), dtype=np.float64)
        conf = np.zeros(0, dtype=np.float64)
    else:
        result.validate()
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
        pair_id=row["row_id"], seq_id=row["scene_key"], kind=row["design"], split=row["split"],
        n_matches=int(kpts0.shape[0]), mean_conf=float(np.mean(conf)) if conf.size else 0.0,
        mma=float(correct.mean()) if correct.size else 0.0, inlier_ratio=inl_ratio,
        error_px=float(error), viol=int(not (error <= TAU_PRIMARY)),
        risk_score=_risk_score(conf, inl_ratio), runtime_ms=float((time.perf_counter() - t0) * 1000.0),
        synthetic=False, config="", condition=row["condition"], error_px_orig=float(error) / row["sc"], features=feats,
        hist_n=";".join(str(int(x)) for x in hist_n), hist_c=";".join(str(int(x)) for x in hist_c),
        s_h=float(row["s"]), s_max=float(row["s_max"]), sc=float(row["sc"]), crop_std=crop_std, design=row["design"],
        scene_key=row["scene_key"], geometry_key=row["geometry_key"], pair_key=row["pair_id"], deg_realized=realized,
        hist_c5=";".join(str(int(x)) for x in hist_c5), match_exception=match_exc,
    ), meta_out


def _progress(log_fn, done, n_rows, t0, records, exceptions, decode_failed):
    n_me = sum(1 for r in records if r.match_exception)
    log_fn(f"  [{done}/{n_rows}] 已用 {time.perf_counter() - t0:.0f}s  技术异常 {len(exceptions)}  匹配器异常 {n_me}  解码失败场景 {len(decode_failed)}")


def process(rows, adapter, open_zip, cfg, Rec, log_fn=log):
    """按场景处理：每个场景解码、缩放一次，再逐对匹配。返回 (records, exceptions, decode_failed, first_meta)。
    decode_failed：OpenCV 与 PIL 都解码失败的场景（§2.1：排除并记录，不依据任何匹配结果）。"""
    records, exceptions, decode_failed, first_meta = [], [], [], None
    t0 = time.perf_counter()
    n_rows = len(rows)
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene_key"], []).append(r)
    done = 0
    last_log = 0
    for skey, srows in by_scene.items():
        try:
            zf = open_zip(srows[0]["zip"])
            img = decode_image(zf.read(srows[0]["member"]))
            if img is None:
                decode_failed.append(dict(scene_key=skey, n_rows=len(srows)))
                done += len(srows)
                continue
            resized = resize_scene(img, srows[0])
        except Exception as e:  # noqa: BLE001  读 zip、尺寸不符等：该场景全部行记技术异常
            for r in srows:
                exceptions.append(dict(pair_id=r["row_id"], type=type(e).__name__, msg=str(e)[:200]))
            log_fn(f"  [异常] {skey}: {type(e).__name__}: {str(e)[:120]}")
            done += len(srows)
            continue
        for row in srows:
            try:
                img0, img1, H_gt, cstd, realized = make_pair(resized, row, cfg)
                rec, mm = evaluate_one(adapter, row, img0, img1, H_gt, cstd, realized, Rec)
                records.append(rec)
                first_meta = first_meta or mm
            except Exception as e:  # noqa: BLE001  技术性失败：记录并继续，运行结束后整体判定
                exceptions.append(dict(pair_id=row["row_id"], type=type(e).__name__, msg=str(e)[:200]))
                log_fn(f"  [异常] {row['row_id']}: {type(e).__name__}: {str(e)[:120]}")
            done += 1
        if done - last_log >= 500:
            last_log = done
            _progress(log_fn, done, n_rows, t0, records, exceptions, decode_failed)
    _progress(log_fn, done, n_rows, t0, records, exceptions, decode_failed)
    return records, exceptions, decode_failed, first_meta


# --------------------------------------------------------------------------- #
# 守卫（B12）
# --------------------------------------------------------------------------- #
def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def guard(set_name: str):
    """预注册与全部 T17 脚本、清单、索引已提交且相对 HEAD 无改动；需要冻结的集合还要求 t17_frozen.json 已提交且索引与之一致。
    返回 (预注册 commit, HEAD, 本脚本 blob, 索引路径)。"""
    idx_path, need_frozen = SETS[set_name]
    guarded = [PREREG, ME, ME_IDX, ME_ANALYSIS, rel(IDX.MANIFEST), rel(idx_path)]
    if need_frozen:
        guarded.append(IDX.FROZEN_REL)
    for p in guarded:
        if not os.path.isfile(os.path.join(REPO, p)):
            raise SystemExit(f"守卫失败：缺少 {p}")
        if not _git("log", "-1", "--format=%H", "--", p).stdout.strip():
            raise SystemExit(f"守卫失败：{p} 尚未提交，拒绝运行")
        if _git("diff", "--quiet", "HEAD", "--", p).returncode != 0:
            raise SystemExit(f"守卫失败：{p} 相对 HEAD 有未提交的改动，拒绝运行")
    st = _git("status", "--porcelain", "--", "d2-reliability/d2r", "d2-reliability/scripts", "d2-reliability/configs").stdout.strip()
    if st:
        raise SystemExit(f"守卫失败：d2r、scripts 或 configs 下有未提交的改动：\n{st}")
    meta, _rows = IDX.load_index(idx_path)
    man = None
    with open(IDX.MANIFEST, encoding="utf-8") as f:
        man = json.load(f)
    if set_name == "pilot":
        if man["pilot_index_sha256"] != IDX.file_sha256(idx_path):
            raise SystemExit("守卫失败：清单记录的 pilot 索引 sha256 与当前 pilot 索引不一致")
        if os.path.isfile(IDX.FROZEN):
            raise SystemExit("守卫失败：t17_frozen.json 已存在，pilot 不得在冻结之后运行（技术性重跑须先由 T3 在 06 记录并说明）")
    else:
        with open(IDX.FROZEN, encoding="utf-8") as f:
            fr = json.load(f)
        if meta.get("frozen_sha256") != IDX.file_sha256(IDX.FROZEN) or float(meta.get("s_max")) != float(fr["s_max"]):
            raise SystemExit("守卫失败：索引记录的冻结文件 sha256 或 s_max 与 t17_frozen.json 不一致")
        if meta.get("manifest_sha256") != IDX.file_sha256(IDX.MANIFEST):
            raise SystemExit("守卫失败：索引记录的清单 sha256 与当前清单不一致")
    return (_git("log", "-1", "--format=%H", "--", PREREG).stdout.strip(), _git("rev-parse", "HEAD").stdout.strip(),
            _git("rev-parse", f"HEAD:{ME}").stdout.strip(), idx_path)


def attempts_path(out_root):
    return os.path.join(out_root, "raw", "t17_attempts.jsonl")


def find_previous(out_root, set_name, matcher):
    raw = os.path.join(out_root, "raw")
    if not os.path.isdir(raw):
        return []
    pre = f"t17_{set_name}_{matcher}_"
    return sorted(d for d in os.listdir(raw) if d.startswith(pre) and os.path.isdir(os.path.join(raw, d)))


# --------------------------------------------------------------------------- #
# 正式运行
# --------------------------------------------------------------------------- #
def run(args):
    from d2r.degradation.ops import load_config
    from d2r.eval.runner import save_records
    from d2r.matchers import get_adapter

    prereg_commit, head, blob, idx_path = guard(args.set)
    meta, rows = IDX.load_index(idx_path)
    bad = IDX.check_rows(rows)
    if bad:
        raise SystemExit(f"索引检查失败：{bad[:5]}")
    prev = find_previous(args.out_root, args.set, args.matcher)
    if prev and not args.technical_rerun:
        raise SystemExit(f"守卫失败：{args.matcher}/{args.set} 已有结果目录 {prev}。预注册 §11：各运行一次；"
                         "技术性失败后整组重跑须给 --technical-rerun \"原因\"")
    key = f"match/{args.set}/{args.matcher}"
    run_id = f"t17_{args.set}_{args.matcher}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    raw_dir = os.path.join(args.out_root, "raw", run_id)
    if os.path.exists(raw_dir):
        raise SystemExit(f"结果目录已存在，拒绝覆盖：{raw_dir}")
    idx_sha = IDX.file_sha256(idx_path)
    aid, prev_att = M11.attempt_start(attempts_path(args.out_root), key, args.technical_rerun,
                                      dict(run_id=run_id, git_head=head, prereg_commit=prereg_commit, match_script_blob=blob,
                                           index_sha256=idx_sha, device=args.device, previous_dirs=prev))
    os.makedirs(raw_dir)
    mpath = os.path.join(raw_dir, "manifest.json")
    with open(mpath, "x", encoding="utf-8") as f:
        json.dump(dict(run_id=run_id, status="started", attempt_id=aid, matcher=args.matcher, set=args.set,
                       prereg_commit=prereg_commit, git_head=head, match_script_blob=blob), f, ensure_ascii=False, indent=1)
    log(f"[run] {run_id}：{len(rows)} 对 · {args.matcher} · {args.set}（不打印任何误差或违约率）")

    cfg = load_config()
    zcache = {}

    def open_zip(zrel):
        if zrel not in zcache:
            zcache[zrel] = zipfile.ZipFile(f"{args.dota_root}/{zrel}")
        return zcache[zrel]

    t0 = time.perf_counter()
    try:
        adapter = get_adapter(args.matcher, device=args.device)
        adapter.load()
        records, exceptions, decode_failed, first_meta = process(rows, adapter, open_zip, cfg, _record_cls())
    except BaseException as e:                                # 崩溃、中断：登记 failed 后照常抛出
        M11.attempt_end(attempts_path(args.out_root), key, aid, "failed", run_id=run_id, error=f"{type(e).__name__}: {str(e)[:200]}")
        raise
    finally:
        for z in zcache.values():
            z.close()
    elapsed = time.perf_counter() - t0
    n_excl = sum(d["n_rows"] for d in decode_failed)
    expect = len(rows) - n_excl
    match_exc = {}
    for r in records:
        if r.match_exception:
            match_exc[r.match_exception] = match_exc.get(r.match_exception, 0) + 1
    n_me = sum(match_exc.values())
    max_me = max(1, math.ceil(0.01 * len(rows)))              # A9：NEEDS_REVIEW 门槛 = 每组对数的 1%
    if exceptions or len(records) != expect:
        status = "INCOMPLETE"
    elif n_me > max_me:
        status = "NEEDS_REVIEW"
    else:
        status = "complete"
    csv_name = "pairs.csv" if status == "complete" else f"pairs_{status}.csv"
    if records:
        save_records(records, os.path.join(raw_dir, csv_name))
    manifest = dict(
        run_id=run_id, status=status, attempt_id=aid, previous_attempts=prev_att, matcher=args.matcher, set=args.set,
        device=args.device, n_rows=len(rows), n_records=len(records), n_expected=expect, n_exceptions=len(exceptions),
        exceptions=exceptions, decode_failed_scenes=decode_failed, n_match_exceptions=n_me, max_match_exceptions=max_me,
        match_exception_types=match_exc, match_exception_pairs=[r.pair_id for r in records if r.match_exception],
        elapsed_sec=round(elapsed, 1), prereg=PREREG, prereg_commit=prereg_commit, git_head=head, match_script_blob=blob,
        index_sha256=idx_sha, index_path=rel(idx_path), dota_root=args.dota_root, technical_rerun=args.technical_rerun or None,
        previous_runs=prev, adapter_meta={k: (list(v) if isinstance(v, tuple) else v) for k, v in (first_meta or {}).items()},
        pairs_csv=csv_name, pairs_csv_sha256=M11.sha256_file(os.path.join(raw_dir, csv_name)) if records else None,
        tau_in_viol_column=TAU_PRIMARY,
        note="viol 列按 τ=3 写入仅为方便；分析脚本从 error_px 重新计算。本文件不含任何误差汇总。")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, default=str)
    M11.attempt_end(attempts_path(args.out_root), key, aid, status, run_id=run_id, n_records=len(records), n_exceptions=len(exceptions),
                    n_match_exceptions=n_me, n_decode_failed_scenes=len(decode_failed), pairs_csv_sha256=manifest["pairs_csv_sha256"])
    print(f"[完成] {run_id}：{len(records)}/{expect} 对，技术异常 {len(exceptions)}，匹配器异常（记为无匹配）{n_me}，"
          f"解码失败场景 {len(decode_failed)}，用时 {elapsed:.0f}s，状态 {status}")
    print(f"       输出 {os.path.relpath(os.path.join(raw_dir, csv_name), ROOT)}")
    if status == "INCOMPLETE":
        print("⚠️ 有技术异常：这一组不能进分析。修好后整组重跑（--technical-rerun），并在 06 记录。")
        return 3
    if status == "NEEDS_REVIEW":
        print(f"⚠️ 匹配器异常超过 {max_me} 对（A9）：不进分析，在 06 记录异常类型与样例，由 T3 只依据异常信息判断。")
        return 4
    return 0


# --------------------------------------------------------------------------- #
# 自检（只用合成图与内存 zip；不读 DOTA 文件，不运行任何匹配器）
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
    import re
    import tempfile

    from PIL import Image as PILImage

    from d2r.degradation.ops import apply_by_name, load_config, rng_for
    from d2r.geometry.homography import estimate_homography, homography_corner_error
    from d2r.synth.matches import synthetic_matches

    fails = []

    def check(name, cond, info=""):
        print(("  ok   " if cond else "  FAIL ") + name + (f"  {info}" if info else ""))
        if not cond:
            fails.append(name)

    print("run_t17_match 自检（只用合成图；不读 DOTA 文件）")
    cfg = load_config()
    # 合成场景：两张大小不同的图（放大与缩小各一）
    scenes = {}
    for key, (h, w) in (("test/P9001", (700, 1200)), ("test/P9002", (1500, 1300))):
        pts = np.array([[x, y] for x in np.linspace(0.12 * w, 0.88 * w, 9) for y in np.linspace(0.12 * h, 0.88 * h, 7)], float)
        scenes[key] = dict(scene_key=key, split="test", zip="test/images/z.zip", member=f"images/{key.split('/')[1]}.png", h=h, w=w,
                           img=_blob_image(h, w, pts, sigma=4.0), pts=pts)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zw:
        for s in scenes.values():
            b = io.BytesIO()
            PILImage.fromarray(s["img"]).save(b, format="PNG")
            zw.writestr(s["member"], b.getvalue())
        zw.writestr("images/bad.png", b"not a png")
        g = io.BytesIO()
        PILImage.fromarray(np.full((800, 1000), 90, np.uint8)).save(g, format="PNG")       # 灰度图
        zw.writestr("images/gray.png", g.getvalue())
    zbytes = buf.getvalue()
    zf = zipfile.ZipFile(io.BytesIO(zbytes))

    def open_zip(_z):
        return zf

    sc_list = [dict(scene_key=k, split=s["split"], zip=s["zip"], member=s["member"], h=s["h"], w=s["w"]) for k, s in scenes.items()]
    main = IDX.build_main_rows(sc_list, 0.30, "main")
    twin = IDX.build_twin_rows(main)
    e9 = IDX.build_e9_rows(sc_list, 0.30)
    # 1. make_pair：地标经 GT 对上；方向反了误差明显更大；干净孪生对与基对的块和 H 相同
    errs, errs_rev = [], []
    rows_chk = [r for r in main if r["k"] in (0, 16, 32)] + [r for r in twin][:3]
    for row in rows_chk:
        s = scenes[row["scene_key"]]
        resized = resize_scene(s["img"], row)
        ok_shape = resized.shape[:2] == (row["nh"], row["nw"]) and min(resized.shape[:2]) == 960
        if not ok_shape:
            check("缩放后尺寸与索引一致、短边 960", False, str(resized.shape))
            break
        clean = dict(row, condition="clean")
        img0, img1, H_gt, cstd, _ = make_pair(resized, clean, cfg)
        Hw = np.array(row["H_w"])
        for p in s["pts"]:
            p1 = np.array([(p[0] + 0.5) * row["sc"] - 0.5 - row["x0"], (p[1] + 0.5) * row["sc"] - 0.5 - row["y0"]])
            if not (30 < p1[0] < 930 and 30 < p1[1] < 930):
                continue
            c1 = _centroid(img1, p1[0], p1[1])
            pe = Hw @ np.array([c1[0], c1[1], 1.0])
            pe = pe[:2] / pe[2]
            if not (30 < pe[0] < 930 and 30 < pe[1] < 930):
                continue
            c0 = _centroid(img0, pe[0], pe[1])
            if np.isnan(c0).any() or np.isnan(c1).any():
                continue
            back = H_gt @ np.array([c0[0], c0[1], 1.0])
            errs.append(np.linalg.norm(back[:2] / back[2] - c1))
            wrong = Hw @ np.array([c0[0], c0[1], 1.0])
            errs_rev.append(np.linalg.norm(wrong[:2] / wrong[2] - c1))
    errs, errs_rev = np.array(errs), np.array(errs_rev)
    check("make_pair：img0 上的地标经 H_gt = H_w⁻¹ 映到 img1 对应地标（最大误差 < 1 px）", errs.size >= 30 and errs.max() < 1.0,
          f"n={errs.size} max={errs.max():.3f} px")
    check("make_pair：把 H_w 当 GT（方向反了）时误差明显变大（中位数 > 3 px）", errs_rev.size >= 30 and np.median(errs_rev) > 3.0,
          f"median={np.median(errs_rev):.1f} px")
    # 2. 缩放分支：700×1200 放大（INTER_LINEAR）、1500×900 缩小（INTER_AREA）
    import cv2
    r_up = next(r for r in main if r["scene_key"] == "test/P9001")
    r_dn = next(r for r in main if r["scene_key"] == "test/P9002")
    up = resize_scene(scenes["test/P9001"]["img"], r_up)
    dn = resize_scene(scenes["test/P9002"]["img"], r_dn)
    check("放大场景 sc>1 用 INTER_LINEAR、缩小场景 sc<1 用 INTER_AREA（与 cv2.resize 逐字节相同）",
          r_up["sc"] > 1 and r_dn["sc"] < 1
          and np.array_equal(up, cv2.resize(scenes["test/P9001"]["img"], (r_up["nw"], r_up["nh"]), interpolation=cv2.INTER_LINEAR))
          and np.array_equal(dn, cv2.resize(scenes["test/P9002"]["img"], (r_dn["nw"], r_dn["nh"]), interpolation=cv2.INTER_AREA)))
    try:
        resize_scene(scenes["test/P9001"]["img"], dict(r_up, h=r_up["h"] + 1))
        raised = False
    except ValueError:
        raised = True
    check("解码尺寸与索引不符 → 抛 ValueError（技术异常）", raised)
    # 3. 退化：非 mixed 与 apply_by_name 逐字节相同；mixed 的展开版与 apply_by_name 逐字节相同，deg_realized 可解析
    base = (np.random.default_rng(1).integers(0, 255, (96, 96, 3))).astype(np.uint8)
    same_all, realized_ok, seen_comp = True, True, set()
    for i in range(12):
        for cond in ("gaussian_noise:2", "motion_blur:1", "low_light:0", "jpeg:2", "low_resolution:1", "mixed"):
            pid = f"dota/test/P{i:04d}/k03"
            out, realized = apply_degradation(base, cond, pid, cfg)
            ref = apply_by_name(base, cond, rng_for(pid, 42), cfg)
            same_all &= bool(np.array_equal(out, ref))
            if cond == "mixed":
                m = re.fullmatch(r"mixed\[((?:[a-z_]+:[012])(?:>[a-z_]+:[012]){1,2})\]", realized)
                realized_ok &= bool(m)
                seen_comp.add(realized)
            else:
                realized_ok &= realized == cond
    check("apply_degradation 与 apply_by_name 逐字节相同（5 类 + mixed，12 个 pair_id）", same_all)
    check("deg_realized：非 mixed = 条件名；mixed = mixed[算子:档>…]（2–3 个算子）；同一条件下 12 个 pair 的 mixed 组成不全相同",
          realized_ok and len(seen_comp) > 3, f"{len(seen_comp)} 种组成")
    check("clean 与 twin_clean 不退化、不消耗随机数", np.array_equal(apply_degradation(base, "clean", "x", cfg)[0], base)
          and apply_degradation(base, "twin_clean", "x", cfg)[1] == "")
    # 4. 孪生对：与基对同一块、同一 H_w，img0 不退化 → 孪生对的 img0 = warp(块)，基对（非 clean 时）img0 不同
    s0 = scenes["test/P9001"]
    res0 = resize_scene(s0["img"], r_up)
    base_row = next(r for r in main if r["scene_key"] == "test/P9001" and r["k"] == 16)
    twin_row = next(r for r in twin if r["twin_of"] == base_row["pair_id"])
    ia0, ia1, _g, _c, _ = make_pair(res0, dict(base_row, condition="gaussian_noise:2"), cfg)
    ib0, ib1, _g2, _c2, rz = make_pair(res0, twin_row, cfg)
    check("孪生对：img1（块）与基对完全相同，img0 不退化而基对退化后不同", np.array_equal(ia1, ib1) and not np.array_equal(ia0, ib0) and rz == "")
    # 5. 解码：坏文件 → None；灰度图 → 3 通道 RGB
    check("decode_image：坏文件两种解码都失败 → None", decode_image(zf.read("images/bad.png")) is None)
    gimg = decode_image(zf.read("images/gray.png"))
    check("decode_image：灰度图复制成 3 通道 uint8", gimg is not None and gimg.shape == (800, 1000, 3) and gimg.dtype == np.uint8
          and np.array_equal(gimg[:, :, 0], gimg[:, :, 2]))
    # 6. process：假适配器（按 GT 生成零噪声匹配），走完整循环；日志不含任何误差；坏文件场景记为解码失败
    class _Fake:
        def match(self, img0, img1, pair_id):
            raise AssertionError("占位")

    class _Oracle:
        """按 H_w⁻¹ 生成零噪声匹配（只为走通 process 的记录与 CSV；不是任何真实匹配器）。"""

        def __init__(self, rows):
            self.H = {r["row_id"]: np.linalg.inv(np.array(r["H_w"])) for r in rows}

        def match(self, img0, img1, pair_id):
            from d2r.matchers.base import MatchResult

            k0, k1, conf, _m = synthetic_matches(self.H[pair_id], img0.shape[:2], np.random.default_rng(7), noise_px=0.0, outlier_ratio=0.0)
            return MatchResult(kpts0=k0.astype(np.float32), kpts1=k1.astype(np.float32), confidence=conf.astype(np.float32),
                               pair_id=pair_id, meta=dict(matcher="oracle", code_commit="x", weights_sha256="x", input_size=(960, 960),
                                                          runtime_ms=0.0, confidence_source="native"))

    sub = [r for r in main if r["k"] < 6] + [r for r in e9 if r["k"] < 4]
    bad_row = dict(sub[0], scene_key="test/P9999", member="images/bad.png", row_id="dota/test/P9999/k00", pair_id="dota/test/P9999/k00")
    logs = []
    recs, exc, dfail, fm = process(sub + [bad_row], _Oracle(sub), open_zip, cfg, _record_cls(), log_fn=logs.append)
    check("process：记录数 = 行数（坏文件场景除外），无技术异常，坏文件场景记为解码失败", len(recs) == len(sub) and not exc
          and [d["scene_key"] for d in dfail] == ["test/P9999"], f"{len(recs)}/{len(sub)} exc={len(exc)} dfail={dfail}")
    check("process：零噪声匹配的四角误差都很小（只验证管道，< 0.5 px）", max(r.error_px for r in recs) < 0.5, f"max={max(r.error_px for r in recs):.3f}")
    allowed = re.compile(r"^\s*\[\d+/\d+\] 已用 \d+s  技术异常 \d+  匹配器异常 \d+  解码失败场景 \d+$")
    check("日志只含进度、耗时与异常数（不含任何误差、违约率）", all(allowed.match(l) for l in logs) and len(logs) >= 1, str(logs[:2]))
    # 7. 记录：几何、条件、deg_realized、双 hist；CSV 往返
    from d2r.analysis.v2prime import load_pairs_csv
    from d2r.eval.runner import save_records

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "pairs.csv")
        save_records(recs, p)
        d = load_pairs_csv(p)
        cols = ("s_h", "s_max", "sc", "crop_std", "design", "scene_key", "geometry_key", "pair_key", "deg_realized", "hist_c5",
                "match_exception", "condition", "seq_id", "kind", "split", "f_conf_mean", "f_inlier_ratio", "f_log_n", "error_px", "hist_n", "hist_c")
        check("CSV 往返：含全部列，pair_id 唯一，f_ 特征有限", all(c in d for c in cols) and len(set(d["pair_id"])) == len(recs)
              and np.isfinite(np.asarray(d["f_conf_mean"], float)).all(), str([c for c in cols if c not in d]))
        by = {r["row_id"]: r for r in sub}
        check("CSV：condition 与 design、s_h 与索引一致", all(d["condition"][i] == by[pid]["condition"] and float(d["s_h"][i]) == by[pid]["s"]
                                                         and d["design"][i] == by[pid]["design"] for i, pid in enumerate(d["pair_id"])))
    # 8. 技术异常与匹配器异常
    class _Raise:
        def __init__(self, e):
            self.e = e

        def match(self, *a):
            raise self.e

    Rec = _record_cls()
    rs = resize_scene(s0["img"], r_up)
    i0, i1, Hg, cs, rz = make_pair(rs, dict(r_up, condition="clean"), cfg)
    rec, _m = evaluate_one(_Raise(ValueError("no keypoints")), r_up, i0, i1, Hg, cs, rz, Rec)
    check("匹配器的非技术异常 → 该对记为无匹配（n=0、error=inf、viol=1、match_exception 有值）",
          rec.n_matches == 0 and np.isinf(rec.error_px) and rec.viol == 1 and rec.match_exception == "ValueError")
    try:
        evaluate_one(_Raise(RuntimeError("CUDA out of memory")), r_up, i0, i1, Hg, cs, rz, Rec)
        raised = False
    except RuntimeError:
        raised = True
    check("显存不足 → 向上抛（技术失败）", raised)
    # 9. 集合与索引的对应关系
    check("SETS：pilot 不需要冻结，其余四个需要冻结", [k for k, (_p, f) in SETS.items() if f] == ["devcal", "main", "twin", "e9"])
    print("全部通过" if not fails else f"失败 {len(fails)} 项：{fails}")
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="只做守卫")
    ap.add_argument("--set", choices=sorted(SETS))
    ap.add_argument("--matcher", choices=MATCHERS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dota-root", default=IDX.DOTA)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--technical-rerun", default=None, help="技术性失败后整组重跑的原因（写入 manifest）")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.set:
        ap.error("需要 --set")
    if args.check_only:
        pc, head, blob, idx_path = guard(args.set)
        print(f"守卫通过（{args.set}）：预注册（提交 {pc[:8]}）、T17 脚本、清单与索引已提交且未改动；HEAD {head[:8]}；本脚本 blob {blob[:8]}")
        return
    if not args.matcher:
        ap.error("正式运行需要 --matcher")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
