"""HPatches 索引构建与 GT 单应读取（protocol §2.1 / §4 / §10）。

任务卡 T-03 的实现。**无需 GPU、无需解压**：直接读 zip。

## 三个必须写死的约定（写错任何一个，后面所有数字都是垃圾）

1. **img0 = query（施加退化侧）= 第 k 张图，img1 = reference（干净）= 第 1 张图。**
   HPatches 提供的 `H_1_k` 把**第 1 张的坐标映射到第 k 张**（1→k）。
   而我们的 `estimate_homography(kpts0, kpts1)` 返回的 H 满足 `kpts1 ≈ H @ kpts0`，
   即 img0→img1。所以入库的 H 必须是 `inv(H_1_k)`。
   → `load_pair_homography()` 负责这一步，**不要在别处自己转**。

2. **坐标统一在缩放后（长边 1024）的坐标系**（protocol §4）。
   H 的换算是 `S1·H·S0⁻¹`，S = diag(w_ratio, h_ratio, 1)，**两端各用自己的原始尺寸**。
   注意 S 的末项是 1 不是 s，所以即使两图同比缩放，H 也**不**保持不变（只有恒等 H 例外）。
   **HPatches 里有 11 个序列的图 1 与图 k 原始尺寸不同**（共 51 对，cal 25 / test 26），
   必须两端分别用各自尺寸；2026-11-18 之前的实现把两端写成同一个尺寸，导致这些对的 GT 与图像对不上
   （见 `experiment record` §7）。索引因此记录 img1 的尺寸 `height1/width1`。

3. **height/width 记的是 img0（query，图 k）缩放前的原图尺寸，height1/width1 记 img1（reference，图 1）的**
   （protocol §10）。计算四角误差时需要缩放后尺寸，用 `resized_size()` 换算；误差在 img0 的四角上量。

## 用法

    python -m d2r.data.hpatches --zip common/datasets/hpatches/hpatches-sequences-release.zip \
        --out data/index/hpatches.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import zipfile
from dataclasses import asdict, dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

HPATCHES_ROOT = "hpatches-sequences-release"
DEFAULT_RESIZE_LONG_EDGE = 1024  # protocol §4, LOCKED


# --------------------------------------------------------------------------- #
# 基础解析
# --------------------------------------------------------------------------- #
def parse_hpatches_homography(text: str) -> np.ndarray:
    """解析 HPatches 的 `H_1_k` 文件：9 个浮点数（3 行 × 3 列），返回 3×3。

    文件里是**行优先**的 3×3 矩阵，映射方向为 image1 → image k。
    """
    vals = np.array([float(x) for x in text.split()], dtype=np.float64)
    if vals.size != 9:
        raise ValueError(f"H_1_k 应含 9 个数，实际 {vals.size} 个")
    H = vals.reshape(3, 3)
    if abs(H[2, 2]) < 1e-12:
        raise ValueError("H[2,2] 为 0，无法归一化")
    return H / H[2, 2]


def ppm_size(data: bytes) -> Tuple[int, int]:
    """从二进制 PPM(P6) 头部读 (width, height)，不解码像素。

    HPatches 用的是 P6。只解析头部，为的是 696 张图能在 1 秒内扫完。
    """
    if data[:2] != b"P6":
        raise ValueError(f"不是 P6 PPM，头部为 {data[:2]!r}")
    tokens: List[int] = []
    i, n = 2, len(data)
    while len(tokens) < 3:
        while i < n and data[i : i + 1].isspace():
            i += 1
        if i < n and data[i : i + 1] == b"#":
            while i < n and data[i : i + 1] not in (b"\n", b"\r"):
                i += 1
            continue
        j = i
        while j < n and not data[j : j + 1].isspace():
            j += 1
        if j == i:
            raise ValueError("PPM 头部解析失败")
        tokens.append(int(data[i:j]))
        i = j
    w, h = tokens[0], tokens[1]
    return int(w), int(h)


def resized_size(height: int, width: int, long_edge: int = DEFAULT_RESIZE_LONG_EDGE) -> Tuple[int, int]:
    """长边缩放到 long_edge，保持长宽比（protocol §4）。返回 (new_h, new_w)。

    用 round 而非 floor：与 cv2.resize 的常用口径一致；测试里对 4 个真实尺寸做过核对。
    """
    s = float(long_edge) / float(max(height, width))
    return int(round(height * s)), int(round(width * s))


def rescale_homography_general(
    H: np.ndarray,
    src_from: Tuple[int, int],
    src_to: Tuple[int, int],
    dst_from: Tuple[int, int],
    dst_to: Tuple[int, int],
) -> np.ndarray:
    """一般情形：H 把 `src` 坐标系映射到 `dst` 坐标系，两端各自缩放。

        H_new = S_dst · H · S_src⁻¹,  S = diag(w_ratio, h_ratio, 1)

    参数均为 (height, width)。注意 S 的末项是 1 而不是 s，所以两图同比缩放时
    H_new **并不等于**原 H：平移项乘 s，透视项除以 s。只有恒等 H 不变。
    """
    sh = np.diag([src_to[1] / src_from[1], src_to[0] / src_from[0], 1.0])
    sd = np.diag([dst_to[1] / dst_from[1], dst_to[0] / dst_from[0], 1.0])
    out = sd @ H @ np.linalg.inv(sh)
    return out / out[2, 2]


# --------------------------------------------------------------------------- #
# 索引条目
# --------------------------------------------------------------------------- #
@dataclass
class PairEntry:
    """一行索引（字段与 `d2r/data/README.md` 的 schema 对齐）。"""

    pair_id: str          # "hpatches/{seq}/1-{k}"
    dataset: str          # "hpatches"
    seq_id: str           # 划分单位（protocol §2.2）
    kind: str             # "illumination" | "viewpoint"（来自 i_/v_ 前缀）
    img0: str             # query，施加退化侧，= {k}.ppm（zip 内路径）
    img1: str             # reference，干净，= 1.ppm
    H_gt: str             # GT 单应文件（zip 内路径），方向 1→k
    h_direction: str      # 固定 "file_maps_img1_to_imgK"；入库用前须取逆
    height: int           # 原图高（缩放前）
    width: int            # 原图宽（缩放前）
    geom_disp: float      # 四角平均位移 / 长边（0 = GT 为恒等变换）
    height1: int = 0      # img1（reference，图 1）原图高；0 表示老索引没记，须从 zip 读头
    width1: int = 0       # img1 原图宽


def _corner_displacement(H_1k: np.ndarray, height: int, width: int) -> float:
    """GT 变换对四角的平均位移，除以长边归一化。0 表示 GT 为恒等变换。

    `H_1k` 把图 1（img1）的点映射到图 k，所以四角取**图 1 的尺寸** `(height, width)`。
    2026-11-18 前传入的是图 k 的尺寸，对图 1 与图 k 尺寸不同的 51 对，geom_disp 数值是错的。

    **为什么索引要记这个**：HPatches 的 i_* 序列是「同视角、只变光照」，
    其 GT 单应几乎就是单位阵（实测 285 个 i_ 对的中位位移 = 0.0000）。
    在这些对上，「四角误差 ≤ 3px」几乎无条件成立，任何大致为恒等的 H 都能过，
    AUC@3px 因此**几乎没有区分度**。下游必须能按此字段筛选/分组，否则主表会被
    这批"送分题"稀释。详见 `tests/test_split.py` 第 10 项。
    """
    h, w = height, width
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    ones = np.ones((4, 1))
    q = (H_1k @ np.hstack([corners, ones]).T).T
    q = q[:, :2] / q[:, 2:3]
    return float(np.linalg.norm(q - corners, axis=1).mean() / max(h, w))


def _seq_kind(seq: str) -> str:
    if seq.startswith("i_"):
        return "illumination"
    if seq.startswith("v_"):
        return "viewpoint"
    return "unknown"


def build_index(zip_path: str, out_jsonl: Optional[str] = None, verbose: bool = True) -> List[PairEntry]:
    """扫描 HPatches zip，生成 580 对索引。不写文件时只返回列表。"""
    entries: List[PairEntry] = []
    skipped: List[str] = []

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        by_seq: Dict[str, Dict[str, str]] = {}
        for n in names:
            if not n.startswith(HPATCHES_ROOT + "/") or n.endswith("/"):
                continue
            parts = n.split("/")
            if len(parts) != 3:
                continue
            seq, fname = parts[1], parts[2]
            by_seq.setdefault(seq, {})[fname] = n

        for seq in sorted(by_seq):
            files = by_seq[seq]
            if "1.ppm" not in files:
                skipped.append(f"{seq}: 缺 1.ppm")
                continue
            for k in range(2, 7):
                hname = f"H_1_{k}"
                if f"{k}.ppm" not in files or hname not in files:
                    skipped.append(f"{seq}: 缺 {k}.ppm 或 {hname}")
                    continue
                w, h = ppm_size(z.read(files[f"{k}.ppm"], ))
                w1, h1 = ppm_size(z.read(files["1.ppm"]))
                # 快速校验 GT 文件可解析（坏文件当场暴露，不要留到实验时才炸）
                H_1k = parse_hpatches_homography(z.read(files[hname]).decode("utf-8", "replace"))
                entries.append(
                    PairEntry(
                        pair_id=f"hpatches/{seq}/1-{k}",
                        dataset="hpatches",
                        seq_id=seq,
                        kind=_seq_kind(seq),
                        img0=files[f"{k}.ppm"],
                        img1=files["1.ppm"],
                        H_gt=files[hname],
                        h_direction="file_maps_img1_to_imgK",
                        height=h,
                        width=w,
                        geom_disp=round(_corner_displacement(H_1k, h1, w1), 6),
                        height1=h1,
                        width1=w1,
                    )
                )

    if verbose:
        seqs = {e.seq_id for e in entries}
        print(f"[build_index] 序列 {len(seqs)} 个 / 图像对 {len(entries)} 对 / 跳过 {len(skipped)} 处")
        if skipped:
            for s in skipped[:5]:
                print(f"  跳过 {s}")

    if out_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        if verbose:
            print(f"[build_index] 已写 {out_jsonl}")
    return entries


def iter_pairs(index_path: str) -> Iterator[dict]:
    with open(index_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# --------------------------------------------------------------------------- #
# 取 GT（唯一样本入口，方向在此统一）
# --------------------------------------------------------------------------- #
def load_pair_homography(
    entry, zip_path: str, resize_long_edge: int = DEFAULT_RESIZE_LONG_EDGE
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """返回 (H, (h_new, w_new))。

    `entry` 可以是 :class:`PairEntry` 或它的 dict 形式（JSONL 读出来就是 dict），两种都收。

    H 满足 `kpts1 ≈ H @ kpts0`（img0→img1），坐标在**缩放后**坐标系；
    尺寸是缩放后 img0 的 (height, width)，直接喂给 `homography_corner_error`。

    内部顺序（唯一正确顺序）：读 1→k 的 H → 取逆得 k→1 = img0→img1 → 同比换算到 1024。
    """
    if not isinstance(entry, dict):
        entry = asdict(entry)
    with zipfile.ZipFile(zip_path) as z:
        H_1k = parse_hpatches_homography(z.read(entry["H_gt"]).decode("utf-8", "replace"))

    H_k1 = np.linalg.inv(H_1k)
    H_k1 = H_k1 / H_k1[2, 2]

    orig0 = (entry["height"], entry["width"])           # img0（query，图 k）
    h1, w1 = entry.get("height1", 0), entry.get("width1", 0)
    if not (h1 and w1):
        # 老索引没记 img1 尺寸：从 zip 里读 1.ppm 的头（只解析头部，不解码像素）
        with zipfile.ZipFile(zip_path) as z:
            w1, h1 = ppm_size(z.read(entry["img1"]))
    orig1 = (h1, w1)                                      # img1（reference，图 1）
    new0 = resized_size(orig0[0], orig0[1], resize_long_edge)
    new1 = resized_size(orig1[0], orig1[1], resize_long_edge)

    # H_k1 把 img0 的点映射到 img1：源端用 img0 的尺寸，目标端用 img1 的尺寸。
    # HPatches 有 11 个序列两图尺寸不同，两端不能共用一个尺寸（06 §7）。
    H_resized = rescale_homography_general(H_k1, orig0, new0, orig1, new1)
    return H_resized, new0


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="构建 HPatches 索引（T-03）")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="data/index/hpatches.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 对，调试用")
    args = ap.parse_args()

    entries = build_index(args.zip, args.out)
    if args.limit:
        print(f"[main] 提示：--limit 仅影响后续读取，索引已全量写入 {len(entries)} 行")
    # 自检：随机取一对，确认能读出 H 与尺寸
    if entries:
        H, size = load_pair_homography(entries[0], args.zip)
        print(f"[main] 抽样 {entries[0].pair_id}  H=\n{np.round(H, 4)}\n  缩放后尺寸={size}")


if __name__ == "__main__":
    main()
