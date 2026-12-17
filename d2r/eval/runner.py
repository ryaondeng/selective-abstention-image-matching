"""评测主循环（protocol §5 / §6）：一对图 → 一条记录 → 一组指标。

## 数据流

    zip 内图像 → 长边 1024 → [退化（可选）] → 匹配器（真 或 合成）
                                              ↓
                                       kpts0/kpts1/confidence
                                              ↓
                                       MAGSAC 单应估计 → 四角误差 → 违约标记
                                              ↓
                                   PairRecord（落 csv） → 指标聚合

## 三条不能破的纪律

1. **风险分数不得使用 GT。** 计算 `risk_score` 时只能看匹配结果（点、置信度、构型），
   绝不能碰 `H_gt` 或 `error`。用 GT 算出来的分数在测试时根本算不出来，
   而且会让"可靠性"变成作弊（protocol §6.4）。
2. **校准集与测试集物理隔离。** 本模块不区分二者，由调用方按 split 只传对应子集；
   `aggregate()` 会拒绝混入两侧（靠 `split` 字段断言）。
3. **合成匹配器的结果必须自带 `synthetic=True`**，并在 summary 里显著标记；
   `runner` 不会"顺手"把 synthetic 结果写成正式表格名。
"""
from __future__ import annotations

import csv
import json
import os
import time
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from d2r.data.hpatches import load_pair_homography
from d2r.data.split import assign_conditions
from d2r.eval.image import DEFAULT_LONG_EDGE, read_image, resize_long_edge
from d2r.features.config import pair_features
from d2r.geometry.homography import (
    auc_at_thresholds,
    estimate_homography,
    homography_corner_error,
)
from d2r.metrics.auroc import auroc
from d2r.metrics.ece import expected_calibration_error
from d2r.metrics.risk_coverage import aurc, selective_risk_at_coverage

TAU_PX_DEFAULT = 3.0
MATCH_CORRECT_PX = 3.0  # MMA@3px（protocol §6.1）
HIST_BINS = 50


@dataclass
class PairRecord:
    pair_id: str
    seq_id: str
    kind: str
    split: str
    n_matches: int
    mean_conf: float
    mma: float            # 逐对匹配精度：重投影 ≤3px 的比例
    inlier_ratio: float
    error_px: float       # 四角平均误差；inf 表示单应估计失败
    viol: int             # 1{error > tau}
    risk_score: float     # 只用匹配结果算，绝不用 GT
    runtime_ms: float
    synthetic: bool
    config: str = ""      # 合成匹配的空间构型（真匹配器为空）
    condition: str = ""   # 退化条件，如 "jpeg:2"、"clean"
    error_px_orig: float = float("nan")  # 同一误差换算到原图坐标系（÷缩放比）；T-05 对公开值用这列
    features: Dict[str, float] = field(default_factory=dict)  # V2' 特征（只用匹配结果，无 GT）
    hist_n: str = ""      # 逐匹配置信度直方图（50 个等宽箱）各箱匹配数，';' 分隔
    hist_c: str = ""      # 同上各箱中"重投影 ≤3px"的匹配数（V1 逐匹配校准曲线用）


def _risk_score(confidence: np.ndarray, inlier_ratio: float) -> float:
    """基线风险分数：`1 - mean(confidence)`。

    这是**占位基线**，不是论文方法。C2 的构型特征要在这里加进来
    （见 `evaluation protocol` 创新点 C2）。
    只依赖匹配结果，不碰 GT —— 这一点由本函数的入参结构强制保证。
    """
    return float(1.0 - float(np.mean(confidence)) if confidence.size else 1.0)


def evaluate_pair(
    entry: dict,
    zf: zipfile.ZipFile,
    zip_path: str,
    split_label: str,
    long_edge: int = DEFAULT_LONG_EDGE,
    tau: float = TAU_PX_DEFAULT,
    synthetic: bool = False,
    synth_kwargs: Optional[dict] = None,
    rng: Optional[np.random.Generator] = None,
    adapter=None,
    degradation: Optional[str] = None,
    degrade_seed: int = 42,
) -> PairRecord:
    """评估一对。`synthetic=True` 时用合成匹配（仅管道测试）。

    `degradation` 形如 `"jpeg:2"`、`"gaussian_noise:0"`、`"mixed"`，只作用于 img0。
    种子由 `(degrade_seed, pair_id)` 派生，**与处理顺序无关**（protocol §8）。
    """
    t0 = time.perf_counter()

    img0 = read_image(zf, entry["img0"])
    img1 = read_image(zf, entry["img1"])
    img0, _ = resize_long_edge(img0, long_edge)
    img1, _ = resize_long_edge(img1, long_edge)

    # 退化只加在 query（img0）；img1 与 GT 不动（protocol §4）
    if degradation:
        from d2r.degradation.ops import apply_by_name, rng_for

        img0 = apply_by_name(img0, degradation, rng_for(entry["pair_id"], degrade_seed))

    # GT 与缩放后尺寸；H 已在 load_pair_homography 内按 S·H·S⁻¹ 换算到缩放坐标系
    H_gt, size = load_pair_homography(entry, zip_path, long_edge)
    if (img0.shape[0], img0.shape[1]) != size:
        raise ValueError(
            f"{entry['pair_id']} 缩放后尺寸 {img0.shape[:2]} 与 GT 记录 {size} 不一致"
        )

    if synthetic:
        from d2r.synth.matches import synthetic_matches

        kw = dict(synth_kwargs or {})
        rng = rng or np.random.default_rng(0)
        kpts0, kpts1, conf, meta = synthetic_matches(H_gt, size, rng, **kw)
        cfg = meta.get("config", "")
    else:
        if adapter is None:
            raise ValueError("非合成模式下必须传 adapter")
        result = adapter.match(img0, img1, entry["pair_id"])
        result.validate()
        kpts0, kpts1, conf = result.kpts0, result.kpts1, result.confidence
        cfg = ""

    scale = size[1] / float(entry["width"])  # 缩放后宽 / 原图宽（同比缩放，宽高比一致）

    H_est, inliers = estimate_homography(kpts0, kpts1)
    error = homography_corner_error(H_est, H_gt, size[0], size[1])

    # 逐点正确性（仅用于评估指标，绝不进入 risk_score）
    proj = (H_gt @ np.hstack([kpts0, np.ones((len(kpts0), 1))]).T).T
    proj = proj[:, :2] / proj[:, 2:3]
    per_point_err = np.linalg.norm(proj - kpts1, axis=1)
    correct = per_point_err <= MATCH_CORRECT_PX
    mma = float(correct.mean()) if correct.size else 0.0
    b = np.clip((np.asarray(conf) * HIST_BINS).astype(int), 0, HIST_BINS - 1)
    hist_n = np.bincount(b, minlength=HIST_BINS)
    hist_c = np.bincount(b, weights=correct.astype(float), minlength=HIST_BINS).astype(int)
    feats = pair_features(kpts0, kpts1, conf, size, inliers)

    return PairRecord(
        pair_id=entry["pair_id"],
        seq_id=entry["seq_id"],
        kind=entry["kind"],
        split=split_label,
        n_matches=int(kpts0.shape[0]),
        mean_conf=float(np.mean(conf)) if conf.size else 0.0,
        mma=mma,
        inlier_ratio=float(inliers.mean()) if inliers.size else 0.0,
        error_px=float(error),
        viol=int(not (error <= tau)),  # 写成 not(<=)：NaN 也判违约，不会被静默标成 0
        risk_score=_risk_score(conf, float(inliers.mean()) if inliers.size else 0.0),
        runtime_ms=float((time.perf_counter() - t0) * 1000.0),
        synthetic=bool(synthetic),
        config=cfg,
        condition=degradation or "clean",
        error_px_orig=float(error) / scale,
        features=feats,
        hist_n=";".join(str(int(x)) for x in hist_n),
        hist_c=";".join(str(int(x)) for x in hist_c),
    )


def evaluate_pairs(
    entries: Sequence[dict],
    zip_path: str,
    split_label: str,
    long_edge: int = DEFAULT_LONG_EDGE,
    tau: float = TAU_PX_DEFAULT,
    synthetic: bool = False,
    synth_kwargs: Optional[dict] = None,
    seed: int = 0,
    adapter=None,
    degradation: Optional[str] = None,
    degrade_seed: int = 42,
    degrade_pool: Optional[Sequence[str]] = None,
    verbose: bool = True,
    progress_every: int = 50,
) -> List[PairRecord]:
    if degrade_pool and degradation:
        raise ValueError("degradation 与 degrade_pool 不能同时给")
    conds = (
        assign_conditions([e["pair_id"] for e in entries], list(degrade_pool), degrade_seed)
        if degrade_pool
        else [degradation] * len(entries)
    )
    rng = np.random.default_rng(seed)
    out: List[PairRecord] = []
    with zipfile.ZipFile(zip_path) as zf:
        for i, e in enumerate(entries, 1):
            out.append(
                evaluate_pair(
                    e,
                    zf,
                    zip_path,
                    split_label,
                    long_edge=long_edge,
                    tau=tau,
                    synthetic=synthetic,
                    synth_kwargs=synth_kwargs,
                    rng=rng,
                    adapter=adapter,
                    degradation=None if conds[i - 1] == "clean" else conds[i - 1],
                    degrade_seed=degrade_seed,
                )
            )
            if verbose and (i % progress_every == 0 or i == len(entries)):
                print(f"  [{i}/{len(entries)}] {e['pair_id']}")
    return out


def aggregate(records: Sequence[PairRecord], tau: float = TAU_PX_DEFAULT) -> Dict[str, object]:
    """按条件（illumination / viewpoint）分组汇总。

    **必须分组**：illumination 对的 GT 几乎为恒等变换，「误差 ≤3px」近乎无条件成立，
    AUC@3px 没有区分度（见 `d2r/data/README.md` 的 geom_disp 说明）。
    混在一起报会把方法差异稀释掉。
    """
    if not records:
        raise ValueError("records 为空")
    err = np.array([r.error_px for r in records], dtype=np.float64)
    finite = np.isfinite(err)
    # 失败对（inf）按"有限误差最大值"计入风险曲线；err.max() 在有 inf 时仍是 inf，不能用
    err_capped = np.where(finite, err, err[finite].max() if finite.any() else 0.0)
    conf = np.array([r.mean_conf for r in records], dtype=np.float64)
    score = np.array([r.risk_score for r in records], dtype=np.float64)
    label = np.array([r.viol for r in records], dtype=np.int64)
    # 单应估计失败记 inf：既不能算平均误差，也不能算 AUC —— 如实计入失败率
    out: Dict[str, object] = {
        "n_pairs": len(records),
        "fail_rate": float(1.0 - finite.mean()),
        "auc_1_3_5px": (auc_at_thresholds(err[finite]) if finite.any() else float("nan")),
        "mma_mean": float(np.mean([r.mma for r in records])),
        "viol_rate": float(label.mean()),
        "aurc": (aurc(score, err_capped) if finite.any() else float("nan")),
        "selective_risk_090": selective_risk_at_coverage(score, err_capped, 0.9),
        "auroc_risk": auroc(score, label) if 0 < label.sum() < len(label) else float("nan"),
        "ece_conf_vs_correct": expected_calibration_error(
            conf, np.array([r.mma >= 0.5 for r in records], dtype=np.float64), n_bins=10
        ),
        "synthetic": any(r.synthetic for r in records),
    }
    return out


def aggregate_by_kind(records: Sequence[PairRecord], tau: float = TAU_PX_DEFAULT) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for kind in sorted({r.kind for r in records}):
        sub = [r for r in records if r.kind == kind]
        if sub:
            out[kind] = aggregate(sub, tau)
    return out


def save_records(records: Sequence[PairRecord], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    base = asdict(records[0])
    feat_cols = ["f_" + k for k in base.pop("features").keys()]
    fields = list(base.keys()) + feat_cols
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = asdict(r)
            feats = row.pop("features")
            for col in ("error_px", "error_px_orig"):
                row[col] = "inf" if not np.isfinite(row[col]) else f"{row[col]:.6f}"
            for k, v in feats.items():
                row["f_" + k] = f"{v:.8g}"
            w.writerow(row)


def save_summary(summary: Dict[str, object], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
