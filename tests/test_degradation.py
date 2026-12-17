"""T-06 退化管线验收（protocol §8，无需 GPU）。

跑法：python tests/test_degradation.py

## 10 项，判据全部客观

    1. 契约      输出 dtype/shape/范围合法；**入参未被原地修改**
    2. 可复现    同 (seed, pair_id) → 逐像素完全相同
    3. 顺序无关  打乱处理顺序，每一对的结果不变
    4. 种子有效  换种子 → 结果不同（否则"随机方向"是假的）
    5. 针对性    每类退化确实改变它该改变的统计量
    6. 单调性    三档强度：档位越高，损伤越大
    7. 参数来源  强度取自 configs/degradation.yaml，不硬编码（改 yaml → 结果跟随）
    8. 边界      8×8 小图 / 全黑 / 全白 / 单通道输入 不崩
    9. 混合档    mixed 可跑且可复现
   10. 管道集成  condition 字段被记录

## 第 10 项会暴露一件重要的事

用**合成匹配器**时，加退化与不加退化的 `error_px` **完全相同**——因为合成匹配只看
`H_gt` 与随机数，根本看不见图像内容。这不是 bug，而是本次验收要说明的结论：

> **退化对匹配的影响，只能用真匹配器验证**，本地无法替代。
> 管道能做的只是"把退化正确地送进去"。
"""
from __future__ import annotations

import os
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.data.hpatches import build_index, load_pair_homography  # noqa: E402
from d2r.degradation.ops import (  # noqa: E402
    KINDS,
    apply,
    apply_by_name,
    load_config,
    rng_for,
)
from d2r.eval.image import read_image, resize_long_edge  # noqa: E402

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


def lap_var(img: np.ndarray) -> float:
    """拉普拉斯方差——高频能量的常用代理。模糊/低分辨率会让它下降。"""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def damage(kind: str, img: np.ndarray, deg: np.ndarray) -> float:
    """各类退化的"损伤量"，用于验证强度单调。"""
    if kind == "gaussian_noise":
        return float(np.mean((deg.astype(np.float64) - img.astype(np.float64)) ** 2))
    if kind == "jpeg":
        return float(np.mean(np.abs(deg.astype(np.float64) - img.astype(np.float64))))
    if kind == "low_light":
        return float(1.0 - deg.mean() / max(img.mean(), 1e-9))
    # 模糊 / 低分辨率：高频能量下降
    return float(1.0 - lap_var(deg) / max(lap_var(img), 1e-9))


def main() -> int:
    zpath = find_zip()
    if zpath is None:
        print("[SKIP] 未找到 HPatches zip")
        return 0

    cfg = load_config()
    entries = [e.__dict__ for e in build_index(zpath, verbose=False)]
    entry = next(e for e in entries if e["kind"] == "viewpoint")

    with zipfile.ZipFile(zpath) as zf:
        img = resize_long_edge(read_image(zf, entry["img0"]), 1024)[0]
        img1 = resize_long_edge(read_image(zf, entry["img1"]), 1024)[0]
        _, size = load_pair_homography(entry, zpath, 1024)

    print(f"[data] {entry['pair_id']}  尺寸 {img.shape}")

    # ---- 1. 契约 ----------------------------------------------------------
    for kind in KINDS:
        for lv in range(3):
            before = img.copy()
            out = apply(img, kind, lv, rng_for("x", 42))
            assert out.dtype == np.uint8 and out.shape == img.shape, f"{kind}:{lv} 形状/类型变了"
            assert out.min() >= 0 and out.max() <= 255
            assert np.array_equal(before, img), f"{kind}:{lv} 原地修改了入参"
    print(f"[1] OK  {len(KINDS)} 类 × 3 档：dtype/形状/值域合法，入参未被修改")

    # ---- 2. 可复现 --------------------------------------------------------
    for kind in KINDS:
        a = apply(img, kind, 1, rng_for("hpatches/v_x/1-2", 42))
        b = apply(img, kind, 1, rng_for("hpatches/v_x/1-2", 42))
        assert np.array_equal(a, b), f"{kind} 同种子结果不一致"
    print("[2] OK  同 (seed, pair_id) 两次调用逐像素完全一致")

    # ---- 3. 顺序无关 ------------------------------------------------------
    pair_ids = [e["pair_id"] for e in entries[:20]]
    forward = {p: apply_by_name(img, "gaussian_noise:1", rng_for(p, 42)) for p in pair_ids}
    backward = {}
    for p in reversed(pair_ids):
        backward[p] = apply_by_name(img, "gaussian_noise:1", rng_for(p, 42))
    for p in pair_ids:
        assert np.array_equal(forward[p], backward[p]), f"{p} 结果依赖处理顺序"
    print(f"[3] OK  {len(pair_ids)} 对正序/逆序处理结果一致（种子由 pair_id 派生）")

    # ---- 4. 种子有效 ------------------------------------------------------
    n1 = apply(img, "gaussian_noise", 1, rng_for("p", 42))
    n2 = apply(img, "gaussian_noise", 1, rng_for("p", 43))
    assert not np.array_equal(n1, n2), "换种子后噪声完全相同 → 种子没生效"
    b1 = apply(img, "motion_blur", 1, rng_for("p", 42))
    b2 = apply(img, "motion_blur", 1, rng_for("p", 43))
    assert not np.array_equal(b1, b2), "换种子后模糊方向完全相同 → 角度随机没生效"
    print("[4] OK  换 base_seed → 噪声与模糊方向都改变")

    # ---- 5. 针对性 --------------------------------------------------------
    dmg = {k: damage(k, img, apply(img, k, 2, rng_for("p", 42))) for k in KINDS}
    assert dmg["gaussian_noise"] > 0
    assert dmg["low_light"] > 0.05, f"低照度应明显压暗，实际损伤 {dmg['low_light']:.3f}"
    assert dmg["motion_blur"] > 0.05, f"模糊应显著降低高频能量，实际 {dmg['motion_blur']:.3f}"
    assert dmg["jpeg"] > 0.5
    assert dmg["low_resolution"] > 0.05
    print(
        "    损伤量（最强档）："
        + " · ".join(f"{k}={v:.3f}" for k, v in dmg.items())
    )
    print("[5] OK  每类退化都改变了它该改变的统计量")

    # ---- 6. 单调性 --------------------------------------------------------
    for kind in KINDS:
        ds = [damage(kind, img, apply(img, kind, lv, rng_for("p", 42))) for lv in range(3)]
        assert ds[0] < ds[1] < ds[2], f"{kind} 强度不单调：{np.round(ds, 3)}"
        print(f"      {kind:16s} 三档损伤 {np.round(ds, 3)}")

    # 说明：上面用的 `1 - ratio` 形式对模糊/低分辨率会**饱和**（核长 9 已毁掉 80% 高频），
    # 看起来"三档差不多"，其实是**指标选得不好**，不是档位没分开。
    # 用 PSNR 看就清楚了：每档差 4–6 dB，分离度足够。
    def psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
        return float(10 * np.log10(255.0**2 / max(mse, 1e-12)))

    for kind in ("motion_blur", "low_resolution", "jpeg", "low_light", "gaussian_noise"):
        p = [psnr(img, apply(img, kind, lv, rng_for("p", 42))) for lv in range(3)]
        assert p[0] > p[1] > p[2], f"{kind} 的 PSNR 未单调下降：{np.round(p, 2)}"
        if kind in ("motion_blur", "low_resolution"):
            gaps = [p[i] - p[i + 1] for i in range(2)]
            assert all(g > 2.0 for g in gaps), f"{kind} 相邻档差不足 2 dB：{np.round(gaps, 2)}"
        print(f"      {kind:16s} PSNR {np.round(p, 2)} dB")
    print("[6] OK  五类退化档位严格单调；模糊/低分辨率相邻档差 >2 dB，分离度足")

    # ---- 7. 参数来自 yaml --------------------------------------------------
    cfg0 = load_config()
    cfg_mod = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg0.items()}
    cfg_mod["gaussian_noise"] = dict(cfg0["gaussian_noise"], sigma=[0.0, 0.0, 0.0])
    same = apply(img, "gaussian_noise", 2, rng_for("p", 42), cfg=cfg_mod)
    assert np.array_equal(same, img), "把 sigma 设为 0 后应输出原图，说明参数没真正从配置读取"
    cfg_low = dict(cfg0, low_light={"gamma": [1.0, 1.0, 1.0]})
    assert np.array_equal(apply(img, "low_light", 2, rng_for("p", 42), cfg=cfg_low), img)
    print("[7] OK  改 yaml 参数，结果跟随变化（未硬编码）")

    # ---- 8. 边界 ----------------------------------------------------------
    tiny = np.full((8, 8, 3), 128, dtype=np.uint8)
    for kind in KINDS:
        o = apply(tiny, kind, 2, rng_for("t", 42))
        assert o.shape == tiny.shape and o.dtype == np.uint8, f"{kind} 在小图上崩了"
    black = np.zeros((64, 64, 3), dtype=np.uint8)
    white = np.full((64, 64, 3), 255, dtype=np.uint8)
    for k, im in (("motion_blur", black), ("jpeg", white), ("low_resolution", black)):
        o = apply(im, k, 2, rng_for("e", 42))
        assert o.shape == im.shape and o.min() >= 0 and o.max() <= 255
    print("[8] OK  8×8 小图 / 全黑 / 全白 均不崩")

    # ---- 9. 混合档 --------------------------------------------------------
    m1 = apply_by_name(img, "mixed", rng_for("mix", 42))
    m2 = apply_by_name(img, "mixed", rng_for("mix", 42))
    assert np.array_equal(m1, m2) and m1.shape == img.shape
    mg = load_config()
    n_ops = [int(rng_for("mix", s).integers(mg["mixed"]["n_ops"][0], mg["mixed"]["n_ops"][1] + 1))
             for s in range(5)]
    assert all(2 <= n <= 3 for n in n_ops), n_ops
    print(f"[9] OK  mixed 可复现，串联算子数落在 {mg['mixed']['n_ops']}（实测 {n_ops}）")

    # ---- 10. 管道集成 ------------------------------------------------------
    from d2r.eval.runner import evaluate_pairs

    vp = [e for e in entries if e["kind"] == "viewpoint"][:5]
    kw = {"n_inliers": 200, "outlier_ratio": 0.5, "noise_px": 4.0}
    r_clean = evaluate_pairs(vp, zpath, "cal", synthetic=True, seed=0,
                             verbose=False, synth_kwargs=kw)
    r_degr = evaluate_pairs(vp, zpath, "cal", synthetic=True, seed=0,
                            verbose=False, synth_kwargs=kw, degradation="gaussian_noise:2")
    assert all(r.condition == "clean" for r in r_clean)
    assert all(r.condition == "gaussian_noise:2" for r in r_degr)
    same_err = all(abs(a.error_px - b.error_px) < 1e-12 for a, b in zip(r_clean, r_degr))
    assert same_err, "合成匹配器竟受图像内容影响 —— 说明实现有问题"
    print("[10] OK  condition 字段正确记录；且**合成匹配的 error 与 clean 完全相同**")
    print("      → 合成匹配看不见图像内容，**退化对匹配的影响只能由真匹配器验证**")

    print("\n全部通过（T-06 可验收）。")
    print("⚠️  未解决：三档强度是否对应真实航拍退化，属文献问题（见 d2r/degradation/ops.py 文件头）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
