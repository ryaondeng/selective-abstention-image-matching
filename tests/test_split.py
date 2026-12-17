"""T-03 验收：HPatches 索引 + 58/58 划分（protocol §2.2，无需 GPU）。

跑法：
    python tests/test_split.py

覆盖 9 项，其中 3 项是**真实的物理检查**，不是自证：

  1. 索引规模           116 序列 / 580 对（116 × 5）
  2. 划分规模           58 校准 / 58 测试
  3. 交集为空           硬要求，违反则整篇论文的覆盖率无效
  4. 并集完整           没有序列被静默丢掉
  5. 可复现             两次生成逐字节一致
  6. 与输入顺序无关     打乱输入，结果不变
  7. **GT 方向**        用真实数据验证 H 是 img0→img1：把点映射过去必须落在图内；
                        方向反了，落点会大量飞出图像
  8. **缩放换算**       同一物理变换在「原图帧」与「1024 帧」下必须一致到机器精度
  9. fingerprint 护栏   手工改过划分文件会被检出

第 7、8 项是重点：HPatches 给的是 `H_1_k`（1→k），而我们要 img0→img1，必须取逆。
这一步错了，所有误差数字都是垃圾，而且不会报错——只会 quietly 错。
"""
from __future__ import annotations

import io
import os
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.data import hpatches as hp  # noqa: E402
from d2r.data import split as sp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def find_zip() -> str | None:
    cands = [
        os.environ.get("HPATCHES_ZIP", ""),
        os.path.join(os.path.dirname(HERE), "data", "raw", "hpatches", "hpatches-sequences-release.zip"),
        os.path.join(os.path.dirname(HERE), "data", "raw", "hpatches-sequences-release.zip"),
    ]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def _inside_frac(pts: np.ndarray, h: int, w: int) -> float:
    return float(
        ((pts[:, 0] >= 0) & (pts[:, 0] <= w) & (pts[:, 1] >= 0) & (pts[:, 1] <= h)).mean()
    )


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ones = np.ones((len(pts), 1))
    q = (H @ np.hstack([pts, ones]).T).T
    return q[:, :2] / q[:, 2:3]


def main() -> int:
    zpath = find_zip()
    if zpath is None:
        print("[SKIP] 未找到 HPatches zip。设环境变量 HPATCHES_ZIP 指向它后可跑完整验收。")
        print("       这只说明本机没有数据集，不代表代码有问题。")
        return 0

    print(f"[data] {zpath}")

    # ---- 1. 索引规模 -------------------------------------------------------
    entries = hp.build_index(zpath, out_jsonl=None, verbose=False)
    seqs = sorted({e.seq_id for e in entries})
    n_ill = sum(1 for e in entries if e.kind == "illumination")
    n_vp = sum(1 for e in entries if e.kind == "viewpoint")
    assert len(seqs) == 116, f"序列数应为 116，实际 {len(seqs)}"
    assert len(entries) == 580, f"图像对应为 580，实际 {len(entries)}"
    assert n_ill + n_vp == 580, f"kind 分类不全：{n_ill}+{n_vp}"
    per_seq = {}
    for e in entries:
        per_seq[e.seq_id] = per_seq.get(e.seq_id, 0) + 1
    assert set(per_seq.values()) == {5}, f"每序列应为 5 对，实际出现 {set(per_seq.values())}"
    print(f"[1] OK  116 序列 / 580 对（illumination {n_ill} · viewpoint {n_vp}，每序列 5 对）")

    pair_seqs = [e.seq_id for e in entries]

    # ---- 2..6. 划分 --------------------------------------------------------
    s = sp.build_split(pair_seqs, seed=sp.DEFAULT_SEED)
    assert s["n_cal"] == 58 and s["n_test"] == 58, f"应为 58/58，实际 {s['n_cal']}/{s['n_test']}"
    print(f"[2] OK  {s['n_cal']} 校准序列 / {s['n_test']} 测试序列")

    assert not (set(s["cal"]) & set(s["test"])), "校准与测试序列有交集！"
    print("[3] OK  cal ∩ test = ∅")

    # 分层：光照/视角序列在校准与测试两侧各占一半（至多差 1）
    for pre in ("i_", "v_"):
        nc = sum(x.startswith(pre) for x in s["cal"])
        nt = sum(x.startswith(pre) for x in s["test"])
        assert abs(nc - nt) <= 1, f"{pre} 序列在 cal/test 分布失衡：{nc}/{nt}"
    print("[3b] OK 按 kind 分层：光照/视角序列两侧各半（差≤1）")

    assert set(s["cal"]) | set(s["test"]) == set(seqs), "有序列未被划分覆盖"
    print("[4] OK  cal ∪ test = 全部 116 序列")

    s2 = sp.build_split(pair_seqs, seed=sp.DEFAULT_SEED)
    assert s2 == s, "两次生成不一致"
    assert s2["fingerprint"] == s["fingerprint"]
    print(f"[5] OK  可复现，fingerprint={s['fingerprint']}")

    shuffled = list(pair_seqs)
    np.random.default_rng(7).shuffle(shuffled)
    s3 = sp.build_split(shuffled, seed=sp.DEFAULT_SEED)
    assert s3 == s, "结果依赖输入顺序 —— 排序步骤失效"
    print("[6] OK  与输入顺序无关")

    c = sp.counts(pair_seqs, s)
    assert c["cal_pairs"] + c["test_pairs"] == 580
    print(f"      校准 {c['cal_pairs']} 对 / 测试 {c['test_pairs']} 对")

    ok, problems = sp.verify(pair_seqs, s)
    assert ok, f"verify 未通过：{problems}"
    tampered = dict(s)
    tampered["cal"] = s["cal"][:-1] + [s["test"][0]]
    ok2, _ = sp.verify(pair_seqs, tampered)
    assert not ok2, "篡改划分未被 verify 检出"
    print("[9] OK  verify 通过；手工篡改可被检出")

    # ---- 7. GT 方向：真实数据物理检查 --------------------------------------
    # 判别依据不是"点是否在图内"（光照变化对的变换近似恒等，两个方向都落在图内，
    # 无法区分），而是**整图对齐**：把 image1 按 H 变换过去，与 image k 做相关。
    # 方向对了相关系数高（0.6~0.95），方向反了会明显更低。这是真判定，不是自证。
    z = zipfile.ZipFile(zpath)

    def _load_gray(name: str, long_edge: int = 256) -> np.ndarray:
        from PIL import Image

        img = Image.open(io.BytesIO(z.read(name))).convert("L")
        w0, h0 = img.size
        s = long_edge / max(w0, h0)
        img = img.resize((max(1, round(w0 * s)), max(1, round(h0 * s))), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)

    def _align_ncc(arr_a: np.ndarray, arr_b: np.ndarray, H_ab: np.ndarray) -> float:
        """把 a 按 H_ab 变换到 b 的画布上，算重叠区的归一化互相关。"""
        hh, ww = arr_b.shape
        warped = cv2.warpPerspective(arr_a, H_ab, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(
            np.ones_like(arr_a), H_ab, (ww, hh), flags=cv2.INTER_NEAREST, borderValue=0
        ) > 0
        if mask.sum() < 100:
            return float("nan")
        x = warped[mask] - warped[mask].mean()
        y = arr_b[mask] - arr_b[mask].mean()
        d = np.sqrt((x * x).sum() * (y * y).sum())
        return float((x * y).sum() / d) if d > 0 else float("nan")

    ncc_right, ncc_wrong, used = [], [], []

    # 方向只在**变换明显偏离恒等**时可判别。光照变化序列（i_*，同视角）的 H≈I，
    # 正反两个方向几乎是同一个变换，测不出方向。所以按「四角位移」排序，
    # 取位移最大的 20 对——这些是真正的视角变化对。
    def _displacement(e) -> float:
        H_1k = hp.parse_hpatches_homography(z.read(e.H_gt).decode("utf-8", "replace"))
        h, w = e.height1, e.width1  # H_1k 在图 1 的坐标里定义，四角取图 1 的尺寸
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        moved = _apply(H_1k, corners)
        return float(np.linalg.norm(moved - corners, axis=1).mean() / max(h, w))

    ranked = sorted(entries, key=_displacement, reverse=True)[:20]

    for e in ranked:
        H_1k = hp.parse_hpatches_homography(z.read(e.H_gt).decode("utf-8", "replace"))
        H_k1 = np.linalg.inv(H_1k)
        H_k1 = H_k1 / H_k1[2, 2]

        orig_k = (e.height, e.width)    # 图 k（img0）原始尺寸
        orig_1 = (e.height1, e.width1)  # 图 1（img1）原始尺寸
        a1 = _load_gray(e.img1)
        ak = _load_gray(e.img0)
        small_1 = (a1.shape[0], a1.shape[1])
        small_k = (ak.shape[0], ak.shape[1])
        # H_1k：图 1 → 图 k；H_k1：图 k → 图 1。源端、目标端各用自己的原始尺寸与缩小后尺寸。
        H_1k_s = hp.rescale_homography_general(H_1k, orig_1, small_1, orig_k, small_k)
        H_k1_s = hp.rescale_homography_general(H_k1, orig_k, small_k, orig_1, small_1)

        r = _align_ncc(a1, ak, H_1k_s)   # 正确方向：image1 --H_1k--> image k
        w_ = _align_ncc(a1, ak, H_k1_s)  # 方向反了
        if np.isfinite(r) and np.isfinite(w_):
            ncc_right.append(r)
            ncc_wrong.append(w_)
            used.append((e.pair_id, e.kind, r, w_))

    assert len(ncc_right) >= 15, f"有效检验对数太少（{len(ncc_right)}）"
    mr, mw = float(np.mean(ncc_right)), float(np.mean(ncc_wrong))
    assert mr > 0.5, f"正确方向的平均对齐相关只有 {mr:.3f}，解析或方向有问题"
    assert mr > mw + 0.2, f"正/反方向相关差别不足（{mr:.3f} vs {mw:.3f}），方向判定不可靠"
    print(
        f"[7] OK  {len(ncc_right)} 对强视角变化整图对齐：正确方向 NCC={mr:.3f}，反向 NCC={mw:.3f}"
        f"（差 {mr - mw:+.3f}）→ H_1_k 确为 1→k，入库须取逆"
    )
    for pid, kind, r, w_ in used[:3]:
        print(f"      {pid:26s} {kind:12s} 正确 {r:.3f} / 反向 {w_:.3f}")

    # ---- 8. 缩放换算：原图帧 vs 1024 帧 ------------------------------------
    e0 = entries[0]
    H_1k = hp.parse_hpatches_homography(z.read(e0.H_gt).decode("utf-8", "replace"))
    H_k1 = np.linalg.inv(H_1k)
    H_k1 = H_k1 / H_k1[2, 2]
    orig = (e0.height, e0.width)
    new = hp.resized_size(orig[0], orig[1], 1024)
    H_res = hp.rescale_homography_general(H_k1, orig, new, orig, new)

    rng = np.random.default_rng(1)
    p_orig = rng.uniform([0, 0], [orig[1] - 1, orig[0] - 1], size=(50, 2))
    y_orig = _apply(H_k1, p_orig)

    s_y, s_x = new[0] / orig[0], new[1] / orig[1]
    p_res = p_orig * np.array([s_x, s_y])
    y_res = _apply(H_res, p_res)
    y_expect = y_orig * np.array([s_x, s_y])

    err = float(np.abs(y_res - y_expect).max())
    assert err < 1e-6, f"缩放换算不一致，最大偏差 {err:.3e} px"

    # 注意：S = diag(s, s, 1) 不是 s·I，同比缩放时 H 也**不**保持不变（只有恒等 H 例外；
    # entries[0] 是光照对、H≈I，旧断言"漂移<1e-9"是靠它碰巧通过的）。
    # 这里用一个明显非恒等的 H，对照"逐点映射"的独立算法。
    H_ni = np.array([[1.0, 0.1, 30.0], [0.05, 1.0, -20.0], [1e-4, 2e-4, 1.0]])
    H_ni_res = hp.rescale_homography_general(H_ni, orig, new, orig, new)
    pts = rng.uniform([0, 0], [orig[1] - 1, orig[0] - 1], size=(50, 2))
    want = _apply(H_ni, pts) * np.array([s_x, s_y])
    got = _apply(H_ni_res, pts * np.array([s_x, s_y]))
    assert float(np.abs(got - want).max()) < 1e-6, "非恒等 H 的缩放换算与逐点映射不一致"
    assert not np.allclose(H_ni_res, H_ni / H_ni[2, 2]), "非恒等 H 缩放后不应保持不变"
    print(f"[8] OK  缩放换算误差 {err:.2e} px；非恒等 H 与逐点映射一致（且缩放后 H 确实改变）")

    # ---- 8b. 图 1 与图 k 原始尺寸不同的对（2026-11-18 发现的 bug：两端曾共用一个尺寸）-------------
    # [8] 取 entries[0]（光照对、两图同尺寸），本来就测不出这个问题。这里正面检验。
    unequal = [e for e in entries if (e.height, e.width) != (e.height1, e.width1)]
    assert len(unequal) == 51, f"尺寸不同的对应为 51（11 个序列），实际 {len(unequal)}"
    assert all(e.kind == "viewpoint" for e in unequal), "尺寸不同的对应全是视角序列"
    assert len({e.seq_id for e in unequal}) == 11
    # (a) 逐点：独立算法（原图坐标 → H_k1 → 目标原图坐标 → 各自缩放）对照 load_pair_homography
    rng_b = np.random.default_rng(3)
    worst = 0.0
    entries_json = [dict(pair_id=e.pair_id, **{k: getattr(e, k) for k in e.__dataclass_fields__ if k != 'pair_id'}) for e in unequal]
    for ej in entries_json:
        H_1k_b = hp.parse_hpatches_homography(z.read(ej["H_gt"]).decode("utf-8", "replace"))
        H_k1_b = np.linalg.inv(H_1k_b)
        H_k1_b = H_k1_b / H_k1_b[2, 2]
        h0, w0, h1, w1 = ej["height"], ej["width"], ej["height1"], ej["width1"]
        n0 = hp.resized_size(h0, w0, 1024)
        n1 = hp.resized_size(h1, w1, 1024)
        pts0 = rng_b.uniform([0, 0], [w0 - 1, h0 - 1], size=(40, 2))              # img0 原图像素
        want = _apply(H_k1_b, pts0) * np.array([n1[1] / w1, n1[0] / h1])           # → img1 原图像素 → img1 缩放后
        H_res, new0 = hp.load_pair_homography(ej, zpath)
        got = _apply(H_res, pts0 * np.array([n0[1] / w0, n0[0] / h0]))
        assert new0 == n0, f"{ej['pair_id']}: 返回尺寸应为 img0 缩放后尺寸"
        worst = max(worst, float(np.abs(got - want).max()))
    assert worst < 1e-6, f"尺寸不同的对：逐点映射不一致，最大偏差 {worst:.3e} px（两端是否又共用了一个尺寸？）"
    # (b) 物理：整图对齐 NCC。bug 时这些对约 -0.07..0.5；修复后中位应 >0.85
    nccs_b = []
    for ej in entries_json:
        a_ = _load_gray(ej["img0"], 512)
        b_ = _load_gray(ej["img1"], 512)
        H512, _ = hp.load_pair_homography(ej, zpath, resize_long_edge=512)
        # H512 把 img0（缩到长边 512）映射到 img1（缩到长边 512）；_align_ncc 需要 a→b 的 H，把 b 变到 a 的画布
        r_ = _align_ncc(b_, a_, np.linalg.inv(H512))
        if np.isfinite(r_):
            nccs_b.append(r_)
    assert len(nccs_b) >= 40, f"有效对齐检验对数太少 {len(nccs_b)}"
    med_b, min_b = float(np.median(nccs_b)), float(np.min(nccs_b))
    assert med_b > 0.85, f"尺寸不同的对整图对齐 NCC 中位只有 {med_b:.3f}，GT 缩放仍有问题"
    assert min_b > 0.3, f"尺寸不同的对里有 NCC={min_b:.3f} 的异常对"
    print(f"[8b] OK 图1与图k尺寸不同的 {len(unequal)} 对（11 序列）：逐点映射偏差 {worst:.2e} px；"
          f"整图对齐 NCC 中位 {med_b:.3f}、最小 {min_b:.3f}")

    # ---- 10. 几何位移分布：一个会改变实验设计的事实 -------------------------
    # HPatches 的 i_* 是「同视角、只变光照」序列，GT 单应几乎就是单位阵。
    # 这类对上「四角误差 ≤ 3px」几乎无条件成立 → AUC@3px 没有区分度。
    # 不把这个分开，主表会被 285 个"送分题"稀释，方法间差异被抹平。
    d_ill = np.array([e.geom_disp for e in entries if e.kind == "illumination"])
    d_vp = np.array([e.geom_disp for e in entries if e.kind == "viewpoint"])
    assert d_ill.size + d_vp.size == 580
    assert np.median(d_ill) < 0.01, f"i_* 的中位位移应≈0，实际 {np.median(d_ill):.4f}"
    assert np.median(d_vp) > 0.1, f"v_* 的中位位移应明显 >0，实际 {np.median(d_vp):.4f}"
    trivial = int((d_ill < 0.02).sum())
    print(
        f"[10] OK  位移中位数：illumination={np.median(d_ill):.4f}（{trivial}/285 对几乎为恒等变换）"
        f" · viewpoint={np.median(d_vp):.4f}"
    )
    print("      → 主指标必须 illum/viewpoint 分开报（protocol §6.2 已要求分组），否则区分度被稀释")

    z.close()
    print("\n全部通过（T-03 可验收）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
