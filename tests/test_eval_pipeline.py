"""端到端管道验收（无需 GPU，用真实 HPatches 图像 + 合成匹配）。

跑法：python tests/test_eval_pipeline.py

## 这个测试证明什么、不证明什么

**证明**：索引 → 读 zip 图 → 缩放 → 合成匹配 → MAGSAC 单应 → 四角误差 → 指标 → 落盘，
整条链在真实图像上跑得通，字段齐全、数值范围合法、构型效应能被检出。

**不证明**：任何关于匹配器性能的结论。合成匹配的难度是我设定的，
所以"结果符合设定"是必然的——它是管道测试，不是实验。

## 5 项

1. 小样本跑通            12 对，无异常，字段范围合法
2. 违约标记与误差一致    viol 必须严格等于 1{error > tau}
3. 构型效应可检出        共线构型的误差显著大于均匀分布（这是 V2' 的机制）
4. 分组汇总可用          illumination / viewpoint 分开出数
5. 落盘可回读            csv 与 summary 写出且能读回，synthetic 标记未丢
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.data.hpatches import build_index  # noqa: E402
from d2r.data.split import assign, build_split  # noqa: E402
from d2r.eval.runner import (  # noqa: E402
    TAU_PX_DEFAULT,
    aggregate_by_kind,
    evaluate_pairs,
    save_records,
    save_summary,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def find_zip():
    for c in [
        os.environ.get("HPATCHES_ZIP", ""),
        os.path.join(REPO, "common", "datasets", "hpatches", "hpatches-sequences-release.zip"),
    ]:
        if c and os.path.isfile(c):
            return c
    return None


def main() -> int:
    zpath = find_zip()
    if zpath is None:
        print("[SKIP] 未找到 HPatches zip（设 HPATCHES_ZIP 后可跑）")
        return 0

    entries = [e.__dict__ for e in build_index(zpath, verbose=False)]
    labels = assign([e["seq_id"] for e in entries], build_split([e["seq_id"] for e in entries]))
    cal = [e for e, lab in zip(entries, labels) if lab == "cal"]

    # 视角变化对（几何上有区分度的那一半）
    vp = [e for e in cal if e["kind"] == "viewpoint"][:12]
    ill = [e for e in cal if e["kind"] == "illumination"][:6]

    # ---- 1. 跑通 ----------------------------------------------------------
    # 用「易 + 难」两档混合。为什么必须混合：只跑易档时违约率为 0，
    # AUROC / 校准 / conformal 全部退化成 nan —— 管道看着"通过"，其实没测到关键路径。
    # （第一次跑就踩到了：违约率 0.000。合成难度是我设的旋钮，这正说明它不能进论文。）
    easy = dict(n_inliers=300, outlier_ratio=0.3, noise_px=1.0)
    hard = dict(n_inliers=200, outlier_ratio=0.7, noise_px=12.0)
    recs = evaluate_pairs(
        vp + ill, zpath, "cal", synthetic=True, seed=0, verbose=False, synth_kwargs=easy
    ) + evaluate_pairs(
        vp + ill, zpath, "cal", synthetic=True, seed=1, verbose=False, synth_kwargs=hard
    )
    assert len(recs) == 2 * (len(vp) + len(ill))
    for r in recs:
        assert r.n_matches > 0
        assert 0.0 <= r.mma <= 1.0
        assert 0.0 <= r.mean_conf <= 1.0
        assert 0.0 <= r.risk_score <= 1.0
        assert 0.0 <= r.inlier_ratio <= 1.0
        assert r.runtime_ms >= 0.0
        assert r.synthetic is True
    n_fail = sum(1 for r in recs if not np.isfinite(r.error_px))
    n_viol = sum(r.viol for r in recs)
    assert 0 < n_viol < len(recs), f"违约数 {n_viol}/{len(recs)}，校准路径未被走到"
    print(
        f"[1] OK  {len(recs)} 对跑通（估计失败 {n_fail} 对，违约 {n_viol} 对），字段范围合法"
    )

    # ---- 2. 违约标记一致 --------------------------------------------------
    for r in recs:
        expect = 1 if r.error_px > TAU_PX_DEFAULT else 0
        assert r.viol == expect, f"{r.pair_id}: viol={r.viol} 但 error={r.error_px}"
    print(f"[2] OK  viol 严格等于 1{{error > {TAU_PX_DEFAULT}px}}")

    # ---- 3. 构型效应可检出（V2' 的机制在这里） ---------------------------
    kw = {"n_inliers": 300, "outlier_ratio": 0.3, "noise_px": 1.0, "config": "well_spread"}
    r_spread = evaluate_pairs(vp, zpath, "cal", synthetic=True, seed=1, verbose=False, synth_kwargs=kw)
    kw2 = dict(kw, config="collinear")
    r_col = evaluate_pairs(vp, zpath, "cal", synthetic=True, seed=1, verbose=False, synth_kwargs=kw2)
    kw3 = dict(kw, config="clustered")
    r_clu = evaluate_pairs(vp, zpath, "cal", synthetic=True, seed=1, verbose=False, synth_kwargs=kw3)

    def med(rs):
        vals = np.array([r.error_px for r in rs if np.isfinite(r.error_px)])
        return float(np.median(vals)) if vals.size else float("nan")

    m_sp, m_col, m_clu = med(r_spread), med(r_col), med(r_clu)
    assert m_col > m_sp * 2, f"共线构型误差应明显更大：均匀 {m_sp:.1f} vs 共线 {m_col:.1f}"
    print(
        f"[3] OK  四角误差中位数：均匀 {m_sp:.1f}px · 聚类 {m_clu:.1f}px · 共线 {m_col:.1f}px"
        f"  → 构型效应可被管道检出（{m_col / max(m_sp, 1e-9):.1f}×）"
    )

    # ---- 4. 分组汇总 ------------------------------------------------------
    agg = aggregate_by_kind(recs, TAU_PX_DEFAULT)
    assert set(agg) == {"illumination", "viewpoint"}, agg.keys()
    for kind, a in agg.items():
        print(
            f"      {kind:13s} n={a['n_pairs']:2d}  AUC@1,3,5={a['auc_1_3_5px']:.3f}"
            f"  MMA={a['mma_mean']:.3f}  违约率={a['viol_rate']:.3f}  AUROC={a['auroc_risk']:.3f}"
        )
    assert agg["viewpoint"]["synthetic"] is True
    print("[4] OK  按 kind 分组汇总可用，synthetic 标记透传")

    # ---- 5. 落盘可回读 ----------------------------------------------------
    tmp = tempfile.mkdtemp(prefix="d2r_eval_")
    csv_path = os.path.join(tmp, "pairs.csv")
    json_path = os.path.join(tmp, "summary.json")
    save_records(recs, csv_path)
    save_summary({"by_kind": agg, "tau": TAU_PX_DEFAULT}, json_path)

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(recs)
    assert rows[0]["synthetic"] == "True"
    with open(json_path, encoding="utf-8") as f:
        back = json.load(f)
    assert back["tau"] == TAU_PX_DEFAULT and "viewpoint" in back["by_kind"]
    print(f"[5] OK  csv {len(rows)} 行 / summary 可回读（{tmp}）")

    print("\n全部通过（评测管道可验收；数字仅用于自检，不得入论文）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
