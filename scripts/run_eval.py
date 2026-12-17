"""评测入口（protocol §9 V1 的最小可运行版本）。

    # 管道自检（无 GPU，用合成匹配；数字不入论文）
    python scripts/run_eval.py --zip ../common/datasets/hpatches/hpatches-sequences-release.zip \
        --split cal --limit 20 --allow-synthetic

    # 真匹配器（需 GPU + 权重；等 T-04 完成后可用）
    python scripts/run_eval.py --zip /path/to/hpatches-sequences-release.zip --split cal --matcher efficient_loftr

## 三条安全设计

1. **合成模式必须显式开**：不给 `--matcher` 又不给 `--allow-synthetic` 直接拒绝。
   合成结果极易被"顺手"当成实验结果写进表格。
2. **run_id 带 `_SYNTHETIC` 后缀**：即使有人拿错文件，文件名也会提醒。
3. **绝不覆盖旧结果**（protocol §10）：目录已存在则报错，不静默续写。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from d2r.data.hpatches import build_index  # noqa: E402
from d2r.data.split import assign, build_split, load_split, save_split, verify  # noqa: E402
from d2r.eval.runner import (  # noqa: E402
    TAU_PX_DEFAULT,
    aggregate_by_kind,
    evaluate_pairs,
    save_records,
    save_summary,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="HPatches 评测（V1 最小版）")
    ap.add_argument("--config", default="configs/eval/hpatches_smoke.yaml")
    ap.add_argument("--zip", required=True, help="HPatches zip 路径")
    ap.add_argument("--index", default="data/index/hpatches.jsonl")
    ap.add_argument("--split-file", default="data/index/splits/hpatches_seed42.json")
    ap.add_argument("--split", default="cal", choices=["cal", "test"])
    ap.add_argument("--matcher", default=None, help="匹配器名（configs/matchers.yaml）")
    ap.add_argument("--device", default="cuda", help="真匹配器的设备")
    ap.add_argument("--allow-synthetic", action="store_true", help="用合成匹配做管道自检")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tau", type=float, default=TAU_PX_DEFAULT)
    ap.add_argument("--long-edge", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--synth-config",
        default="well_spread",
        choices=["well_spread", "collinear", "clustered"],
        help="合成匹配的空间构型（仅 --allow-synthetic 时有效）",
    )
    ap.add_argument("--synth-noise-px", type=float, default=1.0)
    ap.add_argument(
        "--degrade",
        default=None,
        help='退化条件，如 "jpeg:2" / "gaussian_noise:0" / "mixed"；不给则跑干净图（protocol §8）',
    )
    ap.add_argument(
        "--degrade-pool",
        default=None,
        help='逗号分隔的条件池，如 "clean,jpeg:0,jpeg:1"；每对按 (seed,pair_id) 随机分配一个条件。'
        "用于构造 C3 的校准/测试集（每场景仍 5 对，protocol §2.2）；与 --degrade 互斥",
    )
    ap.add_argument("--degrade-seed", type=int, default=42, help="退化种子，与 pair_id 一起派生，可复现")
    ap.add_argument("--out-root", default="results")
    ap.add_argument("--rebuild-index", action="store_true")
    return ap.parse_args(argv)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _provenance(index_path: str, split_path: str) -> dict:
    """运行时的版本戳：代码提交、索引与划分文件的哈希。

    分析层（`v2prime.check_inputs`）据此拒绝"校准与测试来自不同代码/索引"的组合，
    也使"数字是在哪一版 GT 上跑出来的"可追溯（T3-B3）。
    """
    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:
            return ""

    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "d2r", "scripts", "configs", "data/index"))
    return {
        "git_commit": commit or "unknown",
        "git_dirty": dirty,
        "index_sha256": _sha256(index_path),
        "split_file_sha256": _sha256(split_path),
    }


def main(argv=None) -> int:
    args = parse_args(argv)

    if not args.allow_synthetic and not args.matcher:
        print("[拒绝] 既没给 --matcher 也没给 --allow-synthetic。")
        print("       合成模式只用于管道自检，必须显式开启：--allow-synthetic")
        return 2
    if args.allow_synthetic and args.matcher:
        print("[拒绝] --allow-synthetic 与 --matcher 不能同时给，避免来源混淆。")
        return 2
    if args.degrade and args.degrade_pool:
        print("[拒绝] --degrade 与 --degrade-pool 互斥。")
        return 2
    adapter = None
    if args.matcher:
        from d2r.matchers import get_adapter

        adapter = get_adapter(args.matcher, device=args.device)
        try:
            adapter.load()
        except NotImplementedError as e:
            print(f"[未实现] {e}")
            return 5

    # --- 配置 -------------------------------------------------------------
    cfg = {}
    if os.path.isfile(args.config):
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        print(f"[warn] 配置文件不存在：{args.config}，用命令行默认值")

    # --- 索引 -------------------------------------------------------------
    if args.rebuild_index or not os.path.isfile(args.index):
        print(f"[index] 生成 {args.index}")
        build_index(args.zip, args.index, verbose=False)
    with open(args.index, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    # --- 划分 -------------------------------------------------------------
    seq_ids = [e["seq_id"] for e in entries]
    if os.path.isfile(args.split_file):
        split = load_split(args.split_file)
        ok, problems = verify(seq_ids, split)
        if not ok:
            print(f"[error] 划分文件与索引不一致：{problems}")
            return 3
    else:
        print(f"[split] 划分不存在，生成 {args.split_file}")
        split = build_split(seq_ids)
        save_split(split, args.split_file)

    labels = assign(seq_ids, split)
    picked = [e for e, lab in zip(entries, labels) if lab == args.split]
    if args.limit:
        picked = picked[: args.limit]
    if not picked:
        print(f"[error] split={args.split} 下没有图像对")
        return 4

    # --- 产出路径（绝不覆盖，protocol §10）--------------------------------
    run_id = time.strftime("%Y%m%d-%H%M%S")
    if args.allow_synthetic:
        run_id += "_SYNTHETIC"
    if args.matcher:
        run_id += "_" + args.matcher
    if args.degrade:
        run_id += "_" + args.degrade.replace(":", "")
    pool = [c.strip() for c in args.degrade_pool.split(",") if c.strip()] if args.degrade_pool else None
    if pool:
        run_id += "_pool%d" % len(pool)
    raw_dir = Path(args.out_root) / "raw" / run_id
    if raw_dir.exists():
        print(f"[error] 结果目录已存在，拒绝覆盖：{raw_dir}")
        return 6
    raw_dir.mkdir(parents=True)

    print(
        f"[run] {len(picked)} 对 · split={args.split} · "
        + ("合成匹配（管道自检，数字不入论文）" if args.allow_synthetic else args.matcher)
        + f" · 条件={args.degrade or 'clean'}"
    )
    t0 = time.perf_counter()
    records = evaluate_pairs(
        picked,
        args.zip,
        args.split,
        long_edge=args.long_edge,
        tau=args.tau,
        synthetic=args.allow_synthetic,
        synth_kwargs={"config": args.synth_config, "noise_px": args.synth_noise_px},
        seed=args.seed,
        degradation=args.degrade,
        degrade_seed=args.degrade_seed,
        degrade_pool=pool,
        adapter=adapter,
    )
    elapsed = time.perf_counter() - t0

    # --- 汇总 -------------------------------------------------------------
    agg = aggregate_by_kind(records, args.tau)
    summary = {
        "run_id": run_id,
        "synthetic": bool(args.allow_synthetic),
        "matcher": args.matcher,
        "split": args.split,
        "condition": args.degrade or ("pool:" + ",".join(pool) if pool else "clean"),
        "degrade_seed": args.degrade_seed if args.degrade else None,
        "n_pairs": len(records),
        "tau_px": args.tau,
        "long_edge": args.long_edge,
        "seed": args.seed,
        "elapsed_sec": round(elapsed, 3),
        "ms_per_pair": round(1000.0 * elapsed / max(1, len(records)), 2),
        "by_kind": agg,
        "config_file": args.config,
        **_provenance(args.index, args.split_file),
        "note": "synthetic=True 的结果仅用于验证管道，不得写入论文",
    }

    save_records(records, str(raw_dir / "pairs.csv"))
    tables_dir = Path(args.out_root) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    save_summary(summary, str(tables_dir / f"{run_id}.json"))

    # --- 打印 -------------------------------------------------------------
    print(f"\n[结果] {len(records)} 对 / {elapsed:.2f}s（{summary['ms_per_pair']} ms/对）")
    for kind, a in agg.items():
        print(
            f"  {kind:13s} n={a['n_pairs']:3d}  AUC@1,3,5={a['auc_1_3_5px']:.3f}"
            f"  MMA={a['mma_mean']:.3f}  违约率={a['viol_rate']:.3f}"
            f"  AURC={a['aurc']:.3f}  AUROC={a['auroc_risk']:.3f}"
        )
    print(f"\n[输出] {raw_dir / 'pairs.csv'}")
    print(f"       {tables_dir / (run_id + '.json')}")
    if args.allow_synthetic:
        print("\n⚠️  本次为合成匹配的管道自检结果，**不得写入论文**。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
