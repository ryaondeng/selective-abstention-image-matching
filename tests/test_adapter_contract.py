"""适配器契约测试（T-04 验收）：对 3 张样例对跑每个**本机可用**的匹配器。

  1. `result.validate()` 通过（置信度 ∈ [0,1]、meta 必填键齐全）
  2. 点坐标落在缩放后图像范围内（长边 1024 帧）
  3. `save_npz` 后重读，字段一致
  4. 匹配数 > 0，且同一对重复跑结果一致（确定性；差异即报告，不静默）

某个匹配器的库/权重/GPU 不可用时 **SKIP 并打印原因**（不算通过，也不算失败）。
合成假匹配器 `_Fake` 始终参与，用来验证契约测试本身。

跑法：python tests/test_adapter_contract.py  [--device cuda|cpu]
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from d2r.data.hpatches import load_pair_homography  # noqa: E402,F401
from d2r.eval.image import read_image, resize_long_edge  # noqa: E402
from d2r.matchers.base import MatcherAdapter, MatchResult  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ZIP = os.path.join(os.path.dirname(ROOT), "common", "datasets", "hpatches", "hpatches-sequences-release.zip")


class _Fake(MatcherAdapter):
    name = "fake_contract_check"

    def load(self):
        pass

    def match(self, img0, img1, pair_id):
        rng = np.random.default_rng(0)
        h, w = img0.shape[:2]
        k = rng.uniform([0, 0], [w - 1, h - 1], (50, 2)).astype(np.float32)
        return MatchResult(k, k + 1, rng.random(50).astype(np.float32), pair_id, {
            "matcher": self.name, "weights_sha256": "none", "input_size": (h, w),
            "confidence_source": "proxy", "runtime_ms": 0.0, "code_commit": "none"})


def _samples(n=3):
    ents = [json.loads(x) for x in open(os.path.join(ROOT, "data", "index", "hpatches.jsonl"), encoding="utf-8") if x.strip()]
    picks = [e for e in ents if e["kind"] == "viewpoint"][:: max(1, len(ents) // 20)][:n]
    out = []
    with zipfile.ZipFile(ZIP) as zf:
        for e in picks:
            a, _ = resize_long_edge(read_image(zf, e["img0"]))
            b, _ = resize_long_edge(read_image(zf, e["img1"]))
            out.append((e["pair_id"], a, b))
    return out


def check_adapter(ad: MatcherAdapter, samples) -> str:
    for pid, a, b in samples:
        r = ad.match(a, b, pid).validate()
        h, w = a.shape[:2]
        assert r.kpts0.shape[0] > 0, f"{pid}: 零匹配"
        h1, w1 = b.shape[:2]
        # 坐标须在图像帧内。稠密匹配器（tiny-RoMa）的 warp 回归会略越过边缘（实测最多约 6 px、<0.3% 的点），
        # 所以判据是：≥99% 的点在 [-1, 边长] 内，且全部点不超出边长的 2%。
        # 坐标系错误（归一化坐标未还原、宽高互换）会偏离几百 px，仍会被抓到。
        for name, v, lim in (("kpts0 x", r.kpts0[:, 0], w), ("kpts0 y", r.kpts0[:, 1], h),
                             ("kpts1 x", r.kpts1[:, 0], w1), ("kpts1 y", r.kpts1[:, 1], h1)):
            assert ((v >= -1) & (v <= lim)).mean() >= 0.99, f"{pid}: {name} 越界点超过 1%"
            assert (v >= -0.02 * lim).all() and (v <= 1.02 * lim).all(), f"{pid}: {name} 越界超过边长 2%"
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "r.npz")
            r.save_npz(p)
            with np.load(p, allow_pickle=True) as z:  # Windows 下必须关闭句柄才能删临时目录
                assert np.allclose(z["kpts0"], r.kpts0) and np.allclose(z["confidence"], r.confidence)
                assert str(z["pair_id"]) == pid
        r2 = ad.match(a, b, pid)
        same = r2.kpts0.shape == r.kpts0.shape and np.allclose(r2.kpts0, r.kpts0, atol=1e-3)
        if not same:
            print(f"      [注意] {ad.name} {pid}: 重复运行结果不完全一致（{r.kpts0.shape[0]} vs {r2.kpts0.shape[0]} 个匹配）")
    last = ad.match(samples[0][1], samples[0][2], samples[0][0])
    return (f"n_matches(样例1)={last.kpts0.shape[0]} conf[{last.confidence.min():.2f},{last.confidence.max():.2f}] "
            f"{last.meta.get('runtime_ms', 0):.0f}ms src={last.meta['confidence_source']}")


def main() -> int:
    device = "cuda"
    if "--device" in sys.argv:
        device = sys.argv[sys.argv.index("--device") + 1]
    if not os.path.isfile(ZIP):
        print("[SKIP] 无 HPatches zip")
        return 0
    samples = _samples()
    from d2r.matchers import REGISTRY

    names = ["fake"] + sorted(REGISTRY)
    ok, skipped = 0, []
    for n in names:
        try:
            ad = _Fake() if n == "fake" else REGISTRY[n](device=device)
            ad.load()
        except NotImplementedError as e:
            skipped.append((n, "未实现"))
            continue
        except Exception as e:  # 缺库 / 缺权重 / 无 GPU
            skipped.append((n, f"{type(e).__name__}: {str(e)[:120]}"))
            continue
        info = check_adapter(ad, samples)
        print(f"[OK]   {n:22s} {info}")
        ok += 1
    for n, why in skipped:
        print(f"[SKIP] {n:22s} {why}")
    print(f"\n通过 {ok} 个，跳过 {len(skipped)} 个（跳过 ≠ 通过）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
