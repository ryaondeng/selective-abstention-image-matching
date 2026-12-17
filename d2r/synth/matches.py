"""【仅用于管道测试】由 GT 单应合成匹配结果。

⚠️ **本模块产出的任何数字都不得写进论文。**
它按我们设定的规律造数据，用它得出的结论是循环论证：
"构型是否有独立增量""退化下校准是否劣化"这两个问题，答案本来就被写在这个文件的参数里。

## 它唯一的用途

在没有 GPU、没有权重的条件下，把下面这条链跑通并测试：

    索引 → 读图 → 缩放 → 合成匹配 → 单应估计 → 四角误差 → 指标 → 校准 → 落盘

等真卡到手，只需把 `synthetic_matches()` 换成适配器的 `match()`，其余全部已验证。
**这就是"本地评测"能买到的东西：省掉第一天的排查时间，而不是产出结论。**

## 防误用

- 类名带 `ForPipelineTestOnly`，结果 dict 里强制带 `"synthetic": True`；
- `scripts/run_eval.py` 只有在显式传 `--allow-synthetic` 时才走这条路径，并打印醒目告警。
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

SYNTHETIC_FLAG = True


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = (H @ np.hstack([pts, np.ones((len(pts), 1))]).T).T
    return q[:, :2] / q[:, 2:3]


def synthetic_matches(
    H_gt: np.ndarray,
    size: Tuple[int, int],
    rng: np.random.Generator,
    n_inliers: int = 300,
    outlier_ratio: float = 0.3,
    noise_px: float = 1.0,
    config: str = "well_spread",
    conf_strength: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """合成一组匹配。返回 (kpts0, kpts1, confidence, meta)。

    参数
    ----
    H_gt : 3×3，img0→img1，坐标在 `size` 这一帧
    size : (height, width)
    config : 空间构型，供将来验证"构型是否有独立增量"时做受控对照
        - "well_spread"：全图均匀分布（几何条件好）
        - "collinear"  ：近似共线（单应求解退化）
        - "clustered"  ：集中在中心小块（外推能力差）
    noise_px : 内点位置噪声标准差（像素），模拟退化导致的定位精度下降
    conf_strength : 置信度与"是否内点/噪声大小"的关联强度，1.0 = 强关联

    **注意**：默认参数是"中等难度"。想造出"置信度很好/很差"的对照，
    改 `conf_strength` 与 `noise_px` 即可——这正是"结论被预设"的体现。
    """
    h, w = size
    if config == "well_spread":
        p0 = rng.uniform([0.05 * w, 0.05 * h], [0.95 * w, 0.95 * h], size=(n_inliers, 2))
    elif config == "collinear":
        t = rng.uniform(0.0, 1.0, size=(n_inliers, 1))
        a = np.array([0.10 * w, 0.20 * h])
        b = np.array([0.90 * w, 0.80 * h])
        p0 = a + t * (b - a) + rng.normal(0.0, 0.3, size=(n_inliers, 2))
    elif config == "clustered":
        center = rng.uniform([0.42 * w, 0.42 * h], [0.58 * w, 0.58 * h], size=(n_inliers, 2))
        p0 = center + rng.normal(0.0, 0.02 * min(h, w), size=(n_inliers, 2))
    else:
        raise ValueError(f"未知 config: {config}")

    p0 = np.clip(p0, [0, 0], [w - 1, h - 1])
    p1_true = _apply(H_gt, p0)
    p1 = p1_true + rng.normal(0.0, noise_px, size=p0.shape)

    # 外点：位置与真实对应无关
    n_out = int(round(n_inliers * outlier_ratio / max(1e-6, 1.0 - outlier_ratio)))
    q0 = rng.uniform([0, 0], [w - 1, h - 1], size=(n_out, 2))
    q1 = rng.uniform([0, 0], [h * 0.5, w * 0.5], size=(n_out, 2)) + 0.25 * np.array([w, h])

    kpts0 = np.vstack([p0, q0]).astype(np.float64)
    kpts1 = np.vstack([p1, q1]).astype(np.float64)

    # 置信度：内点高、外点低；内点里噪声越大整体越低（模拟退化下置信度变"虚高"时改 conf_strength）
    z_in = conf_strength * (2.2 - 0.15 * noise_px) + rng.normal(0, 0.6, n_inliers)
    z_out = -conf_strength * 2.0 + rng.normal(0, 0.8, n_out)
    z = np.concatenate([z_in, z_out])
    confidence = 1.0 / (1.0 + np.exp(-(z - 1.0)))
    confidence = np.clip(confidence, 0.0, 1.0)

    meta = {
        "matcher": "synthetic_pipeline_test_only",
        "weights_sha256": "none",
        "input_size": (h, w),
        "confidence_source": "proxy",
        "synthetic": SYNTHETIC_FLAG,
        "config": config,
        "outlier_ratio": outlier_ratio,
        "noise_px": noise_px,
    }
    return kpts0, kpts1, confidence, meta
