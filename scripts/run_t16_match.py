# -*- coding: utf-8 -*-
"""T16：MINIMA-LightGlue 与红外自扭曲对照 irir 在 LLVIP 上的匹配（一次运行 = 一个匹配器 × 一种条件，2080 对）。

**定义全部以预注册为准，本脚本只实现，不决定**：
    pre-specified-minima-protocol（含变更 1 的 M1–M6）
    沿用 pre-specified-llvip-protocol §2.2–§2.7、A8、A9

条件（`17` §2）：
    xmod  img0 = warp(红外_t, H_w)，img1 = 可见光_t     （同 T11）
    same  img0 = warp(可见光_t, H_w)，img1 = 可见光_t   （同 T11）
    irir  img0 = warp(红外_t, H_w)，img1 = 红外_t       （新；两张图来自同一幅红外像素，真值精确）
    其余（缩放到长边 1024、同一 H_w、GT = H_w⁻¹、记录列）全部复用 run_t11_match.py（import，不改它）。

新运行 5 组（`17` §3）：MINIMA 的 xmod、same、irir；lightglue_superpoint、tiny_roma 的 irir。
T11 的 4 份 pairs.csv 只读复用，不重跑。

**纪律**：终端与日志只打印进度、耗时与异常数，不打印也不汇总任何误差、违约率或 AUC。
本脚本不提供「只跑几对」的调试开关：正式运行之前，LLVIP 上不得运行 MINIMA，也不得运行 irir。

用法（在 d2-reliability/ 下，PYTHONIOENCODING=utf-8）：
    python scripts/run_t16_match.py --selftest
    python scripts/run_t16_match.py --check-weights            # 只算权重文件的 sha256，与 `17` §3 的值比较
    python scripts/run_t16_match.py --check-only
    python scripts/run_t16_match.py --matcher minima_lightglue --condition xmod      # 正式运行
重跑：只允许技术性失败后整组重跑，须给 --technical-rerun "原因"；第一次的输出保留。
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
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

import run_t11_match as M11  # noqa: E402
import t11_llvip_index as IDX  # noqa: E402

PREREG = "pre-specified-minima-protocol"
ME = "d2-reliability/scripts/run_t16_match.py"
ME_ANALYSIS = "d2-reliability/scripts/run_t16.py"
MINIMA_WEIGHTS_SHA = "bd981be2f5e8cdab120bb0380d132bf7d2ec20cd61499f92f283660bf2f5b126"
MATCHERS = ("minima_lightglue", "lightglue_superpoint", "tiny_roma")
CONDITIONS = ("xmod", "same", "irir")
RUNS = (("minima_lightglue", "xmod"), ("minima_lightglue", "same"), ("minima_lightglue", "irir"),
        ("lightglue_superpoint", "irir"), ("tiny_roma", "irir"))                        # `17` §3
# 复用的脚本在 T11 运行时的 SHA256（`06` §18、`16` 的复核提示词）
T11_SCRIPT_SHA = {
    "d2-reliability/scripts/run_t11_match.py": "7b20466ae59a412c9b4097eebdb5491289911c761d5ac7cf0574b743b1a92b57",
    "d2-reliability/scripts/t11_llvip_index.py": "bc5dbc865d5426df4a5e6e042bdc8864893a191b96516077a8d5d76c70e49b83",
    "d2-reliability/scripts/run_t11.py": "7ddd87bb4f79e83fd1b91cfd4b73e052f786ef5759bb6d689d6757471ec0bdfa",
    "d2-reliability/scripts/run_t7.py": "a5b1c81e83576c2854d498d6b0933df48f080507d7de96f41cafe41e39e9e2c3",
}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def sha256_file(p):
    return M11.sha256_file(p)


def guard():
    """`17` 与两个 T16 脚本已提交且未改；T11 的守卫（`15`、T11 脚本、索引）；复用脚本的 SHA256 与 T11 运行时相同。
    返回 (17 的 commit, HEAD, 本脚本 blob)。"""
    for p in (PREREG, ME, ME_ANALYSIS):
        if not os.path.isfile(os.path.join(REPO, p)):
            raise SystemExit(f"守卫失败：缺少 {p}")
        if not _git("log", "-1", "--format=%H", "--", p).stdout.strip():
            raise SystemExit(f"守卫失败：{p} 尚未提交，拒绝运行")
        if _git("diff", "--quiet", "HEAD", "--", p).returncode != 0:
            raise SystemExit(f"守卫失败：{p} 相对 HEAD 有未提交的改动，拒绝运行")
    M11.guard()
    for p, want in T11_SCRIPT_SHA.items():
        if sha256_file(os.path.join(REPO, p)) != want:
            raise SystemExit(f"守卫失败：{p} 的 SHA256 与 T11 运行时不同")
    return (_git("log", "-1", "--format=%H", "--", PREREG).stdout.strip(), _git("rev-parse", "HEAD").stdout.strip(),
            _git("rev-parse", f"HEAD:{ME}").stdout.strip())


def attempts_path(out_root):
    return os.path.join(out_root, "raw", "t16_attempts.jsonl")


def make_pair(zf, row, condition, meta):
    """xmod、same 直接用 T11 的 make_pair；irir：img0 = warp(红外)，img1 = 红外（缩放到同一尺寸）。返回 (img0, img1, H_gt)。"""
    if condition != "irir":
        return M11.make_pair(zf, row, condition, meta)
    from d2r.eval.image import read_image, resize_long_edge

    ir = read_image(zf, row["ir"])
    if ir.shape[:2] != (M11.ORIG_H, M11.ORIG_W):
        raise ValueError(f"{row['pair_id']} 的红外尺寸 {ir.shape[:2]} != ({M11.ORIG_H}, {M11.ORIG_W})")
    ir, _ = resize_long_edge(ir, M11.LONG_EDGE)
    if ir.shape[:2] != (meta["height"], meta["width"]):
        raise ValueError(f"{row['pair_id']} 缩放后尺寸 {ir.shape[:2]} 与索引假定的 {(meta['height'], meta['width'])} 不一致")
    Hw = np.array(row["H_w"], dtype=np.float64)
    return M11.warp_src(ir, Hw), ir, np.linalg.inv(Hw)


def run(args):
    from d2r.eval.runner import save_records
    from d2r.matchers import get_adapter

    if (args.matcher, args.condition) not in RUNS:
        raise SystemExit(f"{args.matcher}/{args.condition} 不在 `17` §3 的 5 个新运行组里：{RUNS}")
    prereg_commit, head, blob = guard()
    meta, rows = IDX.load_index(args.index)
    if len(rows) != M11.EXPECT_ROWS:
        raise SystemExit(f"索引行数 {len(rows)} != {M11.EXPECT_ROWS}")
    bad = IDX.check_rows(rows)
    if bad:
        raise SystemExit(f"索引检查失败：{bad[:5]}")
    raw_root = os.path.join(args.out_root, "raw")
    pre = f"t16_{args.matcher}_{args.condition}_"
    prev = sorted(d for d in os.listdir(raw_root) if d.startswith(pre) and os.path.isdir(os.path.join(raw_root, d))) if os.path.isdir(raw_root) else []
    if prev and not args.technical_rerun:
        raise SystemExit(f"守卫失败：{args.matcher}/{args.condition} 已有结果目录 {prev}。每组只运行一次；技术性失败后整组重跑须给 --technical-rerun \"原因\"")
    if not os.path.isfile(args.zip):
        raise SystemExit(f"缺 {args.zip}")
    key = f"match16/{args.matcher}/{args.condition}"
    run_id = f"t16_{args.matcher}_{args.condition}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    raw_dir = os.path.join(raw_root, run_id)
    if os.path.exists(raw_dir):
        raise SystemExit(f"结果目录已存在，拒绝覆盖：{raw_dir}")
    aid, prev_att = M11.attempt_start(attempts_path(args.out_root), key, args.technical_rerun,
                                      dict(run_id=run_id, git_head=head, prereg_commit=prereg_commit, match_script_blob=blob,
                                           index_sha256=IDX.index_sha256(args.index), device=args.device, previous_dirs=prev))
    os.makedirs(raw_dir)
    mpath = os.path.join(raw_dir, "manifest.json")
    with open(mpath, "x", encoding="utf-8") as f:
        json.dump(dict(run_id=run_id, status="started", attempt_id=aid, matcher=args.matcher, condition=args.condition,
                       prereg_commit=prereg_commit, git_head=head, match_script_blob=blob), f, ensure_ascii=False, indent=1)
    log(f"[run] {run_id}：{len(rows)} 对 · {args.matcher} · {args.condition}（不打印任何误差或违约率）")

    records, exceptions, first_meta = [], [], None
    t0 = time.perf_counter()
    try:
        adapter = get_adapter(args.matcher, device=args.device)
        adapter.load()
        Rec = M11._record_cls()
        with zipfile.ZipFile(args.zip) as zf:
            for i, row in enumerate(rows, 1):
                try:
                    img0, img1, H_gt = make_pair(zf, row, args.condition, meta)
                    rec, mm = M11.evaluate_one(adapter, row, args.condition, img0, img1, H_gt, Rec)
                    records.append(rec)
                    if first_meta is None:
                        first_meta = mm
                        if args.matcher == "minima_lightglue" and (mm or {}).get("weights_sha256") != MINIMA_WEIGHTS_SHA:
                            raise SystemExit(f"守卫失败：MINIMA 权重 sha256 = {(mm or {}).get('weights_sha256')}，应为 {MINIMA_WEIGHTS_SHA}")
                except SystemExit:
                    raise
                except Exception as e:  # noqa: BLE001
                    exceptions.append(dict(pair_id=row["pair_id"], type=type(e).__name__, msg=str(e)[:200]))
                    log(f"  [异常] {row['pair_id']}: {type(e).__name__}: {str(e)[:120]}")
                if i % 100 == 0 or i == len(rows):
                    n_me = sum(1 for r in records if r.match_exception)
                    log(f"  [{i}/{len(rows)}] {row['pair_id']}  已用 {time.perf_counter() - t0:.0f}s  技术异常 {len(exceptions)}  匹配器异常 {n_me}")
    except BaseException as e:  # noqa: BLE001
        M11.attempt_end(attempts_path(args.out_root), key, aid, "failed", run_id=run_id, error=f"{type(e).__name__}: {str(e)[:200]}",
                        n_records=len(records), n_exceptions=len(exceptions))
        raise
    elapsed = time.perf_counter() - t0
    match_exc = {}
    for r in records:
        if r.match_exception:
            match_exc[r.match_exception] = match_exc.get(r.match_exception, 0) + 1
    n_me = sum(match_exc.values())
    if exceptions or len(records) != M11.EXPECT_ROWS:
        status = "INCOMPLETE"
    elif n_me > M11.MAX_MATCH_EXCEPTIONS:
        status = "NEEDS_REVIEW"
    else:
        status = "complete"
    csv_name = "pairs.csv" if status == "complete" else f"pairs_{status}.csv"
    if records:
        save_records(records, os.path.join(raw_dir, csv_name))
    manifest = dict(
        run_id=run_id, status=status, attempt_id=aid, previous_attempts=prev_att, matcher=args.matcher, condition=args.condition,
        device=args.device, n_rows=len(rows), n_records=len(records), n_exceptions=len(exceptions), exceptions=exceptions,
        n_match_exceptions=n_me, match_exception_types=match_exc, match_exception_pairs=[r.pair_id for r in records if r.match_exception],
        elapsed_sec=round(elapsed, 1), prereg=PREREG, prereg_commit=prereg_commit, git_head=head, match_script_blob=blob,
        index_sha256=IDX.index_sha256(args.index), index_path=os.path.relpath(args.index, ROOT), zip_path=os.path.relpath(args.zip, REPO),
        technical_rerun=args.technical_rerun or None, previous_runs=prev,
        adapter_meta={k: (list(v) if isinstance(v, tuple) else v) for k, v in (first_meta or {}).items()},
        pairs_csv=csv_name, pairs_csv_sha256=sha256_file(os.path.join(raw_dir, csv_name)) if records else None,
        tau_in_viol_column=M11.TAU_PRIMARY, long_edge=M11.LONG_EDGE, scale=M11.SCALE,
        note="viol 列按 τ=5 写入仅为方便；分析脚本从 error_px 重新计算。本文件不含任何误差汇总。")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, default=str)
    M11.attempt_end(attempts_path(args.out_root), key, aid, status, run_id=run_id, n_records=len(records), n_exceptions=len(exceptions),
                    n_match_exceptions=n_me, pairs_csv_sha256=manifest["pairs_csv_sha256"])
    print(f"[完成] {run_id}：{len(records)}/{len(rows)} 对，技术异常 {len(exceptions)}，匹配器异常（记为无匹配）{n_me}，用时 {elapsed:.0f}s，状态 {status}")
    print(f"       输出 {os.path.relpath(os.path.join(raw_dir, csv_name), ROOT)}")
    if status == "INCOMPLETE":
        print("⚠️ 有技术异常：这一组不能进分析。修好后整组重跑（--technical-rerun），并在 06 记录。")
        return 3
    if status == "NEEDS_REVIEW":
        print(f"⚠️ 匹配器异常超过 {M11.MAX_MATCH_EXCEPTIONS} 对：不进分析，在 06 记录异常类型与样例，由 T3 只依据异常信息判断。")
        return 4
    return 0


# --------------------------------------------------------------------------- #
# 自检（只用合成图与内存 zip；不读 LLVIP 图像，不运行任何匹配器）
# --------------------------------------------------------------------------- #
def selftest():
    from PIL import Image as PILImage

    fails = []

    def check(name, cond, info=""):
        print(("  ok   " if cond else "  FAIL ") + name + (f"  {info}" if info else ""))
        if not cond:
            fails.append(name)

    print("run_t16_match 自检（只用合成数据；不读 LLVIP 图像，不运行匹配器）")
    check("5 个新运行组 = MINIMA × 3 个条件 + 两个原匹配器的 irir（`17` §3）",
          len(RUNS) == 5 and set(RUNS) == {("minima_lightglue", c) for c in CONDITIONS} | {("lightglue_superpoint", "irir"), ("tiny_roma", "irir")})
    check("MINIMA 权重 sha256 与 `17` §3 的值一致（常量）", MINIMA_WEIGHTS_SHA == "bd981be2f5e8cdab120bb0380d132bf7d2ec20cd61499f92f283660bf2f5b126")
    from d2r.matchers import REGISTRY as _REG  # noqa: F401
    check("minima_lightglue 已注册", "minima_lightglue" in _REG)
    meta_i, rows_i = IDX.load_index()
    check("索引：2080 行，与 T11 相同（本脚本复用）", len(rows_i) == M11.EXPECT_ROWS and not IDX.check_rows(rows_i))
    row = max(rows_i, key=lambda r: r["s"])
    common = [(x, y) for x in (380, 560, 740, 920) for y in (300, 480, 660)]
    extra = (640, 560)                                                    # 只在红外里有
    vis_o = M11._blob_image(M11.ORIG_H, M11.ORIG_W, np.array(common, float), sigma=4.0)
    ir_o = M11._blob_image(M11.ORIG_H, M11.ORIG_W, np.array(common + [extra], float), sigma=4.0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zw:
        for name, im in ((row["vis"], vis_o), (row["ir"], ir_o)):
            b = io.BytesIO()
            PILImage.fromarray(im).save(b, format="PNG")
            zw.writestr(name, b.getvalue())
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zr:
        out = {c: make_pair(zr, row, c, meta_i) for c in CONDITIONS}
    Hw = np.array(row["H_w"], float)
    ex1 = np.array([(extra[0] + 0.5) * IDX.W / M11.ORIG_W - 0.5, (extra[1] + 0.5) * IDX.H / M11.ORIG_H - 0.5])

    def peak(img, p):
        return img[int(round(p[1])) - 2:int(round(p[1])) + 3, int(round(p[0])) - 2:int(round(p[0])) + 3, 0].max()
    pe = Hw @ np.array([ex1[0], ex1[1], 1.0])
    pe = pe[:2] / pe[2]
    for c in CONDITIONS:
        img0, img1, H_gt = out[c]
        ok = img0.shape[:2] == (IDX.H, IDX.W) and img1.shape[:2] == (IDX.H, IDX.W) and np.allclose(H_gt, np.linalg.inv(Hw))
        # 只在红外里有的地标：img0 里（经 H_w）：xmod、irir 有，same 没有；img1 里：只有 irir 有
        in0 = peak(img0, pe)
        in1 = peak(img1, ex1)
        want0, want1 = {"xmod": (True, False), "same": (False, False), "irir": (True, True)}[c]
        ok &= (in0 > 100) == want0 and ((in0 < 20) if not want0 else True)
        ok &= (in1 > 100) == want1 and ((in1 < 20) if not want1 else True)
        check(f"make_pair/{c}：尺寸 1024×819、GT = H_w⁻¹、img0 与 img1 的来源符合定义（img0 红外地标 {in0:.0f}，img1 {in1:.0f}）", bool(ok))
    # irir 的几何：两张图的共同地标，经 H_gt 映回
    img0, img1, H_gt = out["irir"]
    errs, errs_rev = [], []
    for x, y in common + [extra]:
        p1 = M11._centroid(img1, (x + 0.5) * IDX.W / M11.ORIG_W - 0.5, (y + 0.5) * IDX.H / M11.ORIG_H - 0.5)
        pe_ = Hw @ np.array([p1[0], p1[1], 1.0])
        pe_ = pe_[:2] / pe_[2]
        if not (20 < pe_[0] < IDX.W - 20 and 20 < pe_[1] < IDX.H - 20):
            continue
        c0 = M11._centroid(img0, pe_[0], pe_[1])
        back = H_gt @ np.array([c0[0], c0[1], 1.0])
        errs.append(np.linalg.norm(back[:2] / back[2] - p1))
        wrong = Hw @ np.array([c0[0], c0[1], 1.0])
        errs_rev.append(np.linalg.norm(wrong[:2] / wrong[2] - p1))
    errs, errs_rev = np.array(errs), np.array(errs_rev)
    check("make_pair/irir：img0 上的地标经 H_gt 映到 img1 上的对应地标（最大误差 < 1 px）", errs.size >= 12 and errs.max() < 1.0, f"n={errs.size} max={errs.max() if errs.size else float('nan'):.3f}")
    check("make_pair/irir：把 H_w 当 GT（方向反了）时误差明显变大（最小 > 5 px）", errs_rev.size >= 12 and errs_rev.min() > 5.0,
          f"min={errs_rev.min() if errs_rev.size else float('nan'):.1f}")
    # irir 的 img0 与 img1 逐像素来自同一幅红外：img0 = warp(img1)
    check("make_pair/irir：img0 恰为 img1 的 warp（同一幅像素）", np.array_equal(out["irir"][0], M11.warp_src(out["irir"][1], Hw)))
    check("make_pair/xmod 与 T11 的结果逐字节相同（本脚本没有改动已有两种条件）",
          all(np.array_equal(a, b) for a, b in zip(out["xmod"][:2], M11.make_pair(zipfile.ZipFile(io.BytesIO(buf.getvalue())), row, "xmod", meta_i)[:2])))
    # 红外尺寸不对时报错
    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, "w") as zw:
        for name, im in ((row["vis"], vis_o), (row["ir"], vis_o[:-4])):
            b = io.BytesIO()
            PILImage.fromarray(im).save(b, format="PNG")
            zw.writestr(name, b.getvalue())
    try:
        make_pair(zipfile.ZipFile(io.BytesIO(buf2.getvalue())), row, "irir", meta_i)
        raised = False
    except ValueError:
        raised = True
    check("make_pair/irir：红外尺寸不是 1280×1024 时抛 ValueError", raised)
    print("全部通过" if not fails else f"失败 {len(fails)} 项：{fails}")
    return not fails


def check_weights():
    from d2r.matchers.adapters.minima_lightglue import DEFAULT_WEIGHTS

    p = os.environ.get("MINIMA_LG_WEIGHTS", DEFAULT_WEIGHTS)
    s = sha256_file(p)
    print(f"{p}\n  sha256 = {s}\n  {'与 `17` §3 一致' if s == MINIMA_WEIGHTS_SHA else '不一致！'}")
    return s == MINIMA_WEIGHTS_SHA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-weights", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="只做守卫")
    ap.add_argument("--matcher", choices=MATCHERS)
    ap.add_argument("--condition", choices=CONDITIONS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--index", default=IDX.INDEX)
    ap.add_argument("--zip", default=IDX.ZIP)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results"))
    ap.add_argument("--technical-rerun", default=None, help="技术性失败后整组重跑的原因（写入 manifest）")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.check_weights:
        sys.exit(0 if check_weights() else 1)
    if args.check_only:
        pc, head, blob = guard()
        print(f"守卫通过：`17`（提交 {pc[:8]}）、T16 与 T11 脚本、索引已提交且未改动；复用脚本 SHA256 与 T11 运行时相同；HEAD {head[:8]}；本脚本 blob {blob[:8]}")
        return
    if not (args.matcher and args.condition):
        ap.error("正式运行需要 --matcher 与 --condition")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
