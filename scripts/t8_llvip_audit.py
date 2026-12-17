"""T8：LLVIP 抽检（只读 zip，不解压）。

检查三件事：
1. 官方 train/test 的文件名前缀（场景/视频编号）是否不相交；
2. 红外与可见光文件是否一一对应、尺寸是否一致；
3. 随机抽 N 对（默认 20，种子 42，取自 test），用梯度幅值的归一化互相关在 ±MAXSHIFT 像素
   范围内搜索最佳平移，量化「同视点对齐」；并输出叠加图供人工目视检查。

用法（仓库根）：
  PYTHONIOENCODING=utf-8 D:/DevSoftware/Miniconda/envs/d2r/python.exe scripts/t8_llvip_audit.py
输出：_scratch/t8_llvip/ 下的叠加图与 summary.json（图是临时产物；结论写进 06）。
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np

ZIP = "common/datasets/llvip/LLVIP.zip"


def read_img(z: zipfile.ZipFile, name: str, flags=cv2.IMREAD_UNCHANGED):
    buf = np.frombuffer(z.read(name), np.uint8)
    return cv2.imdecode(buf, flags)


def grad_mag(g: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return np.sqrt(gx * gx + gy * gy)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def best_shift(a: np.ndarray, b: np.ndarray, maxshift: int, step: int = 1):
    """在 ±maxshift 内找使 NCC 最大的 (dx, dy)；返回 (dx, dy, ncc_best, ncc_at_zero)。"""
    h, w = a.shape
    m = maxshift
    ac = a[m : h - m, m : w - m]
    best = (-2.0, 0, 0)
    zero = None
    for dy in range(-m, m + 1, step):
        for dx in range(-m, m + 1, step):
            bs = b[m + dy : h - m + dy, m + dx : w - m + dx]
            v = ncc(ac, bs)
            if dx == 0 and dy == 0:
                zero = v
            if v > best[0]:
                best = (v, dx, dy)
    return best[1], best[2], best[0], zero


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="test")
    ap.add_argument("--maxshift", type=int, default=24)
    ap.add_argument("--out", default="_scratch/t8_llvip")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(ZIP)

    files = {"visible": {"train": [], "test": []}, "infrared": {"train": [], "test": []}}
    for n in z.namelist():
        p = n.split("/")
        if len(p) == 4 and p[1] in files and p[2] in files[p[1]] and p[3]:
            files[p[1]][p[2]].append(p[3])

    summary = {"zip": ZIP, "seed": a.seed, "split": a.split}
    # 1) 划分是否按场景前缀切开
    pre = {s: collections.Counter(f[:2] for f in files["visible"][s]) for s in ("train", "test")}
    summary["prefix_train"] = dict(sorted(pre["train"].items()))
    summary["prefix_test"] = dict(sorted(pre["test"].items()))
    summary["prefix_overlap"] = sorted(set(pre["train"]) & set(pre["test"]))
    # 2) 一一对应
    summary["pairing_ok"] = {
        s: sorted(files["visible"][s]) == sorted(files["infrared"][s]) for s in ("train", "test")
    }

    # 3) 抽样
    pool = sorted(files["visible"][a.split])
    rng = random.Random(a.seed)
    picks = sorted(rng.sample(pool, a.n))
    rows = []
    for f in picks:
        vis = read_img(z, f"LLVIP/visible/{a.split}/{f}", cv2.IMREAD_COLOR)
        ir = read_img(z, f"LLVIP/infrared/{a.split}/{f}", cv2.IMREAD_UNCHANGED)
        ir_ch = 1 if ir.ndim == 2 else ir.shape[2]
        irg = ir if ir.ndim == 2 else cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
        visg = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)
        same_size = vis.shape[:2] == irg.shape[:2]
        row = {"file": f, "scene": f[:2], "vis_hw": list(vis.shape[:2]), "ir_hw": list(irg.shape[:2]),
               "ir_channels": ir_ch, "same_size": same_size}
        if same_size:
            ga, gb = grad_mag(visg), grad_mag(irg)
            dx, dy, nb, nz = best_shift(ga, gb, a.maxshift, step=2)
            row.update(best_dx=dx, best_dy=dy, ncc_best=round(nb, 4), ncc_zero=round(nz, 4))
            # 叠加图：可见光边缘（绿）+ 红外边缘（红）
            e1 = cv2.Canny(visg, 60, 150)
            e2 = cv2.Canny(irg, 40, 120)
            ov = np.zeros_like(vis)
            ov[..., 1] = e1
            ov[..., 2] = e2
            base = (vis * 0.5).astype(np.uint8)
            ov = cv2.addWeighted(base, 1.0, ov, 1.0, 0)
            irc = cv2.cvtColor(irg, cv2.COLOR_GRAY2BGR)
            tile = np.concatenate([vis, irc, ov], axis=1)
            tile = cv2.resize(tile, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"{f[:-4]}.jpg"), tile)
        rows.append(row)
    summary["samples"] = rows
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("prefix overlap:", summary["prefix_overlap"], "| pairing_ok:", summary["pairing_ok"])
    print("file        scene vis_hw    ir_hw     ch  best(dx,dy)  ncc_best  ncc_zero")
    for r in rows:
        print(r["file"], r["scene"], r["vis_hw"], r["ir_hw"], r["ir_channels"],
              (r.get("best_dx"), r.get("best_dy")), r.get("ncc_best"), r.get("ncc_zero"))


if __name__ == "__main__":
    main()
