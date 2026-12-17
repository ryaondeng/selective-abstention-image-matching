"""R2 审核后的回归测试（无需 GPU、无需数据集）。

  1. AURC：存在单应估计失败（error=inf）时不得返回 inf/nan
  2. error_px_orig = error_px / 缩放比
  3. assign_conditions：与顺序无关、可复现、各条件都被用到
  4. risk_score 的入参里没有 GT（签名级防护）
  5. min_kept 默认值接入 cluster 模块（零违约 + 少场景不得"必然通过"）

跑法：python tests/test_r2_fixes.py   或   pytest tests/test_r2_fixes.py
"""
from __future__ import annotations

import inspect
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.calibration.cluster import select_threshold_cluster_boot  # noqa: E402
from d2r.data.split import assign_conditions  # noqa: E402
from d2r.eval import runner  # noqa: E402


def _rec(i, err, orig_scale=2.0):
    return runner.PairRecord(
        pair_id=f"p{i}", seq_id=f"s{i}", kind="viewpoint", split="test", n_matches=100,
        mean_conf=0.5, mma=0.5, inlier_ratio=0.5, error_px=err, viol=int(err > 3.0),
        risk_score=0.1 * i, runtime_ms=1.0, synthetic=True, error_px_orig=err / orig_scale,
    )


def test_aggregate_with_failed_pairs_is_finite():
    recs = [_rec(i, e) for i, e in enumerate([1.0, 2.0, 3.0, float("inf"), 2.0, 9.0])]
    out = runner.aggregate(recs)
    assert np.isfinite(out["aurc"]), f"AURC={out['aurc']}"
    assert np.isfinite(out["selective_risk_090"])
    assert out["fail_rate"] > 0


def test_error_orig_column_exists_and_scales():
    r = _rec(1, 6.0, orig_scale=2.0)
    assert abs(r.error_px_orig - 3.0) < 1e-12


def test_assign_conditions_deterministic_and_order_free():
    ids = [f"hpatches/s{i // 5}/{i % 5}" for i in range(580)]
    pool = ["clean", "jpeg:0", "jpeg:1", "jpeg:2", "mixed"]
    a = assign_conditions(ids, pool, seed=42)
    assert a == assign_conditions(ids, pool, seed=42)
    assert a == assign_conditions(ids[::-1], pool, seed=42)[::-1]
    assert set(a) == set(pool)
    assert a != assign_conditions(ids, pool, seed=43)


def test_risk_score_has_no_gt_inputs():
    params = list(inspect.signature(runner._risk_score).parameters)
    assert params == ["confidence", "inlier_ratio"], params


def test_cluster_boot_needs_enough_scenes_even_when_zero_violations():
    rng = np.random.default_rng(0)
    n, m = 200, 20                       # 只有 10 个场景
    score = rng.random(n)
    viol = np.zeros(n)                   # 零违约：bootstrap 上界恒为 0
    clusters = np.repeat(np.arange(n // m), m)
    grid = np.linspace(0, 1, 101)[1:]
    q = select_threshold_cluster_boot(score, viol, clusters, grid, 0.1, 0.1, B=100,
                                      rng=np.random.default_rng(1))
    assert q is None, f"仅 10 个场景应判不通过（全拒答），实际 q={q}"


def test_homography_with_too_few_matches_is_failure_not_crash():
    """匹配数 <4 时 OpenCV USAC 会抛 cv2.error（强退化下真实出现过：motion_blur:2）。
    应记为估计失败（H=None、误差 inf），而不是让整次运行崩掉。"""
    from d2r.geometry.homography import estimate_homography, homography_corner_error

    rng = np.random.default_rng(0)
    for n in (0, 1, 2, 3):
        k0 = rng.uniform(0, 500, (n, 2)).astype(np.float32)
        H, mask = estimate_homography(k0, k0 + 3)
        assert H is None, n
        assert mask.shape == (n,) and not mask.any(), n
        assert homography_corner_error(H, np.eye(3), 100, 100) == float("inf")
    k0 = rng.uniform(0, 500, (8, 2)).astype(np.float32)
    H, mask = estimate_homography(k0, k0 + 3)  # 4 点及以上仍走原路径
    assert H is not None and mask.shape == (8,)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print(f"[OK] {f.__name__}")
    print(f"\n全部通过（{len(fns)} 项）")
