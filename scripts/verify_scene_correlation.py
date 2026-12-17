"""场景相关性方案验证：基线 CP / A 设计效应 / B 场景级 bootstrap。

    python scripts/verify_scene_correlation.py --reps 400

## 数据生成（与 R1 遗留验证逐字一致，保证数字可比）

    分数   s ~ U(0,1)
    场景   u ~ N(0, σ²)，每 m 对共享一个 u
    违约   P(viol | s, u) = sigmoid(logit(s^slope) + u)
    真值   R(q) = P(viol | s ≤ q)，对 u 边缘化后数值积分解出（4×10⁶ 样本）

判据是**精确 R(q̂) ≤ α**（总体条件风险），不是测试集经验率 —— R1 的 F1 教训。

## 第一步是自检：基线必须复现 R1 的数字

    σ=1.5, m=10 → 85.8% ；σ=1.5, m=50 → 72.7% ；i.i.d. → 93.2%

对不上就说明样本生成与 R1 不同，后面的比较全部作废。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.calibration.cluster import (  # noqa: E402
    cluster_bootstrap_upper,
    estimate_deff,
    select_threshold_cluster_boot,
    select_threshold_cp,
    select_threshold_deff,
)
from d2r.calibration.split_conformal import select_threshold_ltt  # noqa: E402

SIGMOID = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731


def make_exact(sigma: float, slope: float = 3.0, N: int = 4_000_000, seed: int = 123):
    """R(q) 的数值解：对场景随机效应边缘化。"""
    rng = np.random.default_rng(seed)
    s = rng.random(N)
    u = rng.normal(0.0, sigma, N) if sigma > 0 else 0.0
    p0 = np.clip(s**slope, 1e-12, 1 - 1e-12)
    p = SIGMOID(np.log(p0 / (1 - p0)) + u)
    o = np.argsort(s)
    s_sorted = s[o]
    cum = np.cumsum(p[o]) / np.arange(1, N + 1)
    return lambda q: float(np.interp(q, s_sorted, cum))


def sample(rng, n: int, sigma: float, m: int, slope: float = 3.0):
    """采一批校准数据：n 对，每 m 对共享同一场景的随机效应。"""
    s = rng.random(n)
    if sigma > 0:
        u = np.repeat(rng.normal(0.0, sigma, (n + m - 1) // m), m)[:n]
    else:
        u = 0.0
    p0 = np.clip(s**slope, 1e-12, 1 - 1e-12)
    p = SIGMOID(np.log(p0 / (1 - p0)) + u)
    return s, (rng.random(n) < p).astype(np.float64)


def run_method(
    method: str,
    alpha: float,
    delta: float,
    reps: int,
    sigma: float,
    m: int,
    grid: np.ndarray,
    seed: int,
    n: int = 1000,
    B: int = 400,
) -> dict:
    rng = np.random.default_rng(seed)
    R = make_exact(sigma)
    clusters = np.repeat(np.arange((n + m - 1) // m), m)[:n]

    ok = 0
    none = 0
    qs = []
    deffs = []
    for i in range(reps):
        s, v = sample(rng, n, sigma, m)
        if method == "cp_unique":
            q = select_threshold_ltt(s, v, 0.5, alpha, delta)
        elif method == "cp_fixed":
            q = select_threshold_cp(s, v, grid, alpha, delta)
        elif method == "deff":
            deff, _ = estimate_deff(v, clusters)
            deffs.append(deff)
            q = select_threshold_deff(s, v, clusters, grid, alpha, delta)
        elif method == "cluster_boot":
            q = select_threshold_cluster_boot(
                s, v, clusters, grid, alpha, delta, B=B, rng=np.random.default_rng(seed * 1000 + i)
            )
        else:
            raise ValueError(method)

        if q is None:
            none += 1
            ok += 1  # 弃权不算违约（R1 的约定），另行报告
            continue
        qs.append(q)
        ok += R(q) <= alpha

    return {
        "method": method,
        "sigma": sigma,
        "m": m,
        "reps": reps,
        "coverage": ok / reps,
        "abstain": none / reps,
        "median_q": float(np.median(qs)) if qs else float("nan"),
        "median_deff": float(np.median(deffs)) if deffs else float("nan"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--B", type=int, default=400, help="bootstrap 重采样次数")
    ap.add_argument("--methods", default="cp_unique,cp_fixed,deff,cluster_boot")
    ap.add_argument("--out", default="results/tables/scene_correlation_r2.json")
    args = ap.parse_args(argv)

    grid = np.linspace(0.0, 1.0, 201)[1:]
    methods = args.methods.split(",")
    # (sigma, m, n_pairs)。前五组沿用 R1 的压力测试设定；
    # 末两组是**贴近本项目真实数据**的设定：HPatches 校准集 = 58 序列 × 5 对 = 290 对。
    # 这一组才决定"论文里那句话能不能这么说"，压力测试只说明方法在哪失效。
    configs = [
        (0.0, 1, 1000),
        (1.5, 10, 1000),
        (1.5, 50, 1000),
        (3.0, 10, 1000),
        (3.0, 50, 1000),
        (1.5, 5, 290),
        (3.0, 5, 290),
        # 固定 58 场景、每场景对数随"叠加退化条件数"增长（R2-F2 的决定性补充）
        (1.5, 15, 870),
        (3.0, 15, 870),
        (1.5, 30, 1740),
        (3.0, 30, 1740),
    ]

    print(f"α={args.alpha}  δ={args.delta}  reps={args.reps}  B={args.B}")
    print(f"{'σ':>5} {'m':>3} {'n':>5} {'场景':>4} " + " ".join(f"{mt:>20}" for mt in methods))

    rows = []
    t0 = time.perf_counter()
    for sigma, m, n in configs:
        cells = []
        for mt in methods:
            r = run_method(mt, args.alpha, args.delta, args.reps, sigma, m, grid,
                           seed=7, n=n, B=args.B)
            r["n_pairs"] = n
            r["n_scenes"] = (n + m - 1) // m
            rows.append(r)
            cells.append(
                f"{r['coverage']:>6.1%}(弃{r['abstain']:>4.1%},q={r['median_q']:.2f})"
            )
        print(f"{sigma:>5.1f} {m:>3d} {n:>5d} {r['n_scenes']:>4d} "
              + " ".join(f"{c:>20}" for c in cells), flush=True)

    elapsed = time.perf_counter() - t0
    print(f"\n耗时 {elapsed:.1f}s")

    # ---- 自检：基线必须复现 R1 ----
    def get(mt, sg, mm):
        for r in rows:
            if r["method"] == mt and r["sigma"] == sg and r["m"] == mm:
                return r["coverage"]
        return float("nan")

    print("\n== 自检：基线是否复现 R1 遗留验证（压力测试组）==")
    expect = {(0.0, 1): 0.932, (1.5, 10): 0.858, (1.5, 50): 0.727}
    bad = []
    for (sg, mm), want in expect.items():
        got = get("cp_unique", sg, mm)
        flag = "OK " if abs(got - want) < 0.04 else "偏差大"
        if flag != "OK ":
            bad.append((sg, mm, got, want))
        print(f"  σ={sg} m={mm}: 实测 {got:.1%}  R1 记录 {want:.1%}  -> {flag}")
    if bad:
        print("  ⚠️ 偏差超过 ±4 个百分点，样本生成与 R1 可能不同，比较结论需谨慎")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "alpha": args.alpha,
                "delta": args.delta,
                "reps": args.reps,
                                "B": args.B,
                "grid_points": int(grid.size),
                "rows": rows,
                "self_check_expect": {f"{k[0]}_{k[1]}": v for k, v in expect.items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")
    print(f"\n[输出] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
