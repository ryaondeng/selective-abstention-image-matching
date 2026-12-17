# -*- coding: utf-8 -*-
"""T11：生成 LLVIP 的确认性实验索引（只读 zip 文件名，不读图像，不运行任何匹配器）。

**定义全部以预注册为准，本脚本只实现，不决定**：
    pre-specified-llvip-protocol §2.1–§2.4

做什么：
    * 场景 = 文件名前两位的前缀；26 个前缀全部进总体（官方 train 19 个、test 7 个只作标记）；
    * 每个前缀的文件（可见光与红外都存在的）按文件名排序，共 N_p 个，取第 round(j·(N_p−1)/79) 个，
      j = 0..79。round 取「四舍五入、0.5 向上」，用整数运算：(2·j·(N_p−1) + 79) // 158（预注册没有规定 0.5 的
      处理，这里固定，写入输出的 meta 行）；
    * 每个选中帧生成合成单应 H_w（§2.4），写入索引；
    * 嵌套子集标记：in_m20 = (j % 4 == 0)，in_m5 = (j % 16 == 0)。

用法（仓库根或 d2-reliability/ 下都可以）：
    PYTHONIOENCODING=utf-8 python d2-reliability/scripts/t11_llvip_index.py            # 写索引
    PYTHONIOENCODING=utf-8 python d2-reliability/scripts/t11_llvip_index.py --check    # 只检查已有索引与重新生成的一致
索引：d2-reliability/data/index/llvip_t11.jsonl（随脚本一起提交；第一行是 meta 行）。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(ROOT, ".."))

ZIP = os.path.join(REPO, "common", "datasets", "llvip", "LLVIP.zip")
INDEX = os.path.join(ROOT, "data", "index", "llvip_t11.jsonl")

M = 80                   # 每个场景的帧数（§2.2）
W, H = 1024, 819         # 长边缩放到 1024 后的尺寸（1280×1024 → 1024×819）（§2.3）
S_MAX = 0.15             # 单应强度上限（§2.4）
MIN_GAP = 4              # 相邻选中帧的最小序号差（§2.2）
EXPECT_PREFIXES = 26
EXPECT_SPLIT = {"train": 19, "test": 7}


def pair_rng(pair_id: str) -> np.random.Generator:
    """§2.4 第 1 步：每对的随机数生成器。"""
    seed = int(hashlib.sha256(("t11H|" + pair_id).encode()).hexdigest()[:16], 16)
    return np.random.default_rng(seed)


def make_homography(pair_id: str, w: int = W, h: int = H):
    """§2.4：返回 (H_w 3×3 float64, s, 四边形是否为凸)。

    先抽强度 s ~ U(0, 0.15)，再依次抽 4 个角各自的 (u_x, u_y) ~ U(−1, 1)²；
    c'_k = c_k + s·(u_x·W, u_y·H)；H_w = getPerspectiveTransform(c, c')。
    H_w 的方向：src 坐标 → 变换后 img0 坐标；GT（img0 → img1）= H_w⁻¹。
    """
    import cv2

    rng = pair_rng(pair_id)
    s = float(rng.uniform(0.0, S_MAX))
    c = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    cp = c.astype(np.float64).copy()
    for k in range(4):
        u = rng.uniform(-1.0, 1.0, size=2)
        cp[k] = c[k].astype(np.float64) + s * np.array([u[0] * w, u[1] * h])
    Hw = cv2.getPerspectiveTransform(c, cp.astype(np.float32))
    # 凸性：沿边的叉积同号
    crs = []
    for k in range(4):
        a, b, d = cp[k], cp[(k + 1) % 4], cp[(k + 2) % 4]
        crs.append((b[0] - a[0]) * (d[1] - b[1]) - (b[1] - a[1]) * (d[0] - b[0]))
    convex = bool(all(x > 0 for x in crs) or all(x < 0 for x in crs))
    return Hw.astype(np.float64), s, convex


def pick_positions(n_p: int, m: int = M) -> list:
    """第 j 个选中帧在该前缀排序文件中的位置：round(j·(N_p−1)/(m−1))，0.5 向上，整数运算。"""
    d = m - 1
    return [(2 * j * (n_p - 1) + d) // (2 * d) for j in range(m)]


def read_names(zip_path: str):
    """返回 {split: {prefix: sorted [文件名]}}，只含可见光与红外都存在的文件。"""
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
    files = {"visible": {"train": set(), "test": set()}, "infrared": {"train": set(), "test": set()}}
    for n in names:
        p = n.split("/")
        if len(p) == 4 and p[0] == "LLVIP" and p[1] in files and p[2] in files[p[1]] and p[3].endswith(".jpg"):
            files[p[1]][p[2]].add(p[3])
    out = {}
    for sp in ("train", "test"):
        vis, ir = files["visible"][sp], files["infrared"][sp]
        if vis != ir:
            raise SystemExit(f"{sp}：可见光与红外文件名集合不一致（只在可见光 {len(vis - ir)}，只在红外 {len(ir - vis)}）")
        pre = collections.defaultdict(list)
        for f in sorted(vis):
            pre[f[:2]].append(f)
        out[sp] = dict(pre)
    return out


def build_rows(zip_path: str = ZIP):
    by_split = read_names(zip_path)
    prefixes = {}
    for sp, d in by_split.items():
        for p, fl in d.items():
            if p in prefixes:
                raise SystemExit(f"前缀 {p} 同时出现在 train 与 test")
            prefixes[p] = (sp, fl)
    if len(prefixes) != EXPECT_PREFIXES:
        raise SystemExit(f"前缀数 {len(prefixes)} != {EXPECT_PREFIXES}")
    cnt = collections.Counter(sp for sp, _ in prefixes.values())
    if dict(cnt) != EXPECT_SPLIT:
        raise SystemExit(f"官方划分的前缀数 {dict(cnt)} != {EXPECT_SPLIT}")
    rows = []
    for p in sorted(prefixes):
        sp, fl = prefixes[p]
        n_p = len(fl)
        pos = pick_positions(n_p)
        if any(b - a < MIN_GAP for a, b in zip(pos[:-1], pos[1:])):
            raise SystemExit(f"前缀 {p}（N_p={n_p}）选中帧的序号差 < {MIN_GAP}")
        if len(set(pos)) != M or pos[0] != 0 or pos[-1] != n_p - 1:
            raise SystemExit(f"前缀 {p}：选取位置异常")
        for j, k in enumerate(pos):
            f = fl[k]
            stem = f[:-4]
            pair_id = f"llvip/{p}/{stem}"
            Hw, s, convex = make_homography(pair_id)
            rows.append(dict(
                pair_id=pair_id, prefix=p, official_split=sp, file=f,
                vis=f"LLVIP/visible/{sp}/{f}", ir=f"LLVIP/infrared/{sp}/{f}",
                j=j, frame_pos=k, n_prefix_frames=n_p, s=s, convex=convex,
                in_m20=bool(j % 4 == 0), in_m5=bool(j % 16 == 0),
                H_w=[[float(x) for x in r] for r in Hw],
            ))
    return rows


def serialize(rows) -> bytes:
    meta = dict(meta=dict(
        script="d2-reliability/scripts/t11_llvip_index.py", prereg="pre-specified-llvip-protocol",
        m=M, width=W, height=H, s_max=S_MAX, min_gap=MIN_GAP, rounding="half_up_integer: (2*j*(N-1)+79)//158",
        n_rows=len(rows), n_prefixes=len({r["prefix"] for r in rows}),
        seed_rule='int(sha256(("t11H|"+pair_id).encode()).hexdigest()[:16],16) -> np.random.default_rng',
        nested=dict(m20="j % 4 == 0", m5="j % 16 == 0"),
    ))
    lines = [json.dumps(meta, ensure_ascii=False)] + [json.dumps(r, ensure_ascii=False) for r in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def index_sha256(path: str = INDEX) -> str:
    """索引内容的 sha256（行尾 CRLF 先归一为 LF，避免 git 的换行转换改变哈希）。"""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def load_index(path: str = INDEX):
    """读索引，返回 (meta, rows)。"""
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(x) for x in f if x.strip()]
    return lines[0]["meta"], lines[1:]


def check_rows(rows) -> list:
    """索引的内部一致性检查（§11 自检 3）。返回问题列表。"""
    bad = []
    pre = collections.defaultdict(list)
    for r in rows:
        pre[r["prefix"]].append(r)
    if len(pre) != EXPECT_PREFIXES:
        bad.append(f"前缀数 {len(pre)}")
    for p, rs in pre.items():
        if len(rs) != M:
            bad.append(f"{p}: 行数 {len(rs)}")
        pos = [r["frame_pos"] for r in rs]
        if any(b - a < MIN_GAP for a, b in zip(pos[:-1], pos[1:])):
            bad.append(f"{p}: 序号差 < {MIN_GAP}")
        if [r["j"] for r in rs] != list(range(M)):
            bad.append(f"{p}: j 不是 0..{M - 1}")
        if len({r["official_split"] for r in rs}) != 1:
            bad.append(f"{p}: 官方划分不唯一")
        if sum(r["in_m20"] for r in rs) != 20 or sum(r["in_m5"] for r in rs) != 5:
            bad.append(f"{p}: 嵌套子集大小异常")
    if len({r["pair_id"] for r in rows}) != len(rows):
        bad.append("pair_id 有重复")
    for r in rows:
        Hw, s, convex = make_homography(r["pair_id"])
        if not np.array_equal(Hw, np.array(r["H_w"])) or s != r["s"] or convex != r["convex"]:
            bad.append(f"{r['pair_id']}: H_w 与重新生成的不一致")
            break
        if not (0.0 <= r["s"] <= S_MAX):
            bad.append(f"{r['pair_id']}: s 越界")
            break
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--out", default=INDEX)
    ap.add_argument("--check", action="store_true", help="不写文件：重新生成并与已有索引逐字节比较")
    args = ap.parse_args()

    rows = build_rows(args.zip)
    data = serialize(rows)
    sha = hashlib.sha256(data).hexdigest()
    bad = check_rows(rows)
    if bad:
        print("内部检查失败：", bad[:10])
        sys.exit(2)
    n_nonconvex = sum(not r["convex"] for r in rows)
    smax = max(r["s"] for r in rows)
    print(f"前缀 {len({r['prefix'] for r in rows})} 个，共 {len(rows)} 行；train 前缀 "
          f"{len({r['prefix'] for r in rows if r['official_split'] == 'train'})} 个、test 前缀 "
          f"{len({r['prefix'] for r in rows if r['official_split'] == 'test'})} 个")
    print(f"s 的最大值 {smax:.4f}；四边形非凸的行数 {n_nonconvex}（预注册没有拒绝采样规则，只记录）")
    print("各前缀帧数 N_p：" + ", ".join(f"{p}:{rs}" for p, rs in sorted(
        {r["prefix"]: r["n_prefix_frames"] for r in rows}.items())))
    print(f"索引 sha256 = {sha}")
    if args.check:
        with open(args.out, "rb") as f:
            old = f.read().replace(b"\r\n", b"\n")
        same = old == data
        print("与已有索引逐字节" + ("一致" if same else "不一致"))
        sys.exit(0 if same else 3)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(data)
    print("已写入", os.path.relpath(args.out, REPO))


if __name__ == "__main__":
    main()
