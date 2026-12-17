# -*- coding: utf-8 -*-
"""T17：DOTA 索引与开发集清单（只读 zip 目录与 PNG 文件头，不解码像素，不运行任何匹配器）。

**定义全部以预注册为准，本脚本只实现，不决定**：
    pre-specified-dota-protocol §2、§3，以及变更 1 的 B1、B2、B3、B12

阶段（B12）：
    --dev    只读 train、val 两个 zip 的目录与 PNG 文件头；写开发集清单（t17_dev_manifest.json）与 pilot 索引
             （t17_pilot.jsonl，6 个候选 s_max）。之后才能运行 pilot 匹配。
    --test   只在 configs/t17_frozen.json 已提交且未改时运行；只读 test 的 zip 目录与 PNG 文件头；
             写 test 的 main / twin / E9 三份索引与开发校准池索引（t17_devcal.jsonl）。
    --check  不写文件：重新生成并与已有文件逐字节比较。
    --selftest  只用合成条目，不读 DOTA 的任何文件。

索引是唯一权威记录：每行写 y0、x0、sc、新尺寸、s、尝试次数与 H_w（Python repr 可无损读回），
匹配脚本与分析脚本只读索引里的 H_w，不重新生成（B2 第 4 条）。

用法（d2-reliability/ 下，PYTHONIOENCODING=utf-8）：
    python scripts/t17_dota_index.py --selftest
    python scripts/t17_dota_index.py --dev
    python scripts/t17_dota_index.py --test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO = os.path.normpath(os.path.join(ROOT, ".."))

PREREG = "pre-specified-dota-protocol"
DOTA = "E:/BaiduNetdiskDownload/DOTA-V1.0"
PARTS = {"train": ["part1.zip", "part2.zip", "part3.zip"], "val": ["part1.zip"], "test": ["part1.zip", "part2.zip"]}
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".bmp")
IDX_DIR = os.path.join(ROOT, "data", "index")
MANIFEST = os.path.join(IDX_DIR, "t17_dev_manifest.json")
PILOT = os.path.join(IDX_DIR, "t17_pilot.jsonl")
DEVCAL = os.path.join(IDX_DIR, "t17_devcal.jsonl")
TEST_MAIN = os.path.join(IDX_DIR, "t17_test_main.jsonl")
TEST_TWIN = os.path.join(IDX_DIR, "t17_test_twin.jsonl")
TEST_E9 = os.path.join(IDX_DIR, "t17_test_e9.jsonl")
FROZEN = os.path.join(ROOT, "configs", "t17_frozen.json")
FROZEN_REL = "d2-reliability/configs/t17_frozen.json"

CROP = 960
CONDS = ("clean", "gaussian_noise:0", "gaussian_noise:1", "gaussian_noise:2", "motion_blur:0", "motion_blur:1",
         "motion_blur:2", "low_light:0", "low_light:1", "low_light:2", "jpeg:0", "jpeg:1", "jpeg:2",
         "low_resolution:0", "low_resolution:1", "low_resolution:2", "mixed")                    # §2.4
S_CANDIDATES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)                                          # B4
N_PILOT_SCENES, N_DEVCAL_SCENES = 200, 200
M_PILOT, M_MAIN, M_E9 = 10, 80, 40
TWIN_K = (0, 16, 32, 48, 64)
N_DEV, N_TEST = 1869, 937
EXCLUDE_SEEDS = dict(t17a=20261122, t17b=20261123)                                           # 两个开发脚本的抽样种子
T17A_N, T17B_N = 30, 100
MAX_ATTEMPTS = 200


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def sha_hex(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# 读 zip 目录与 PNG 文件头
# --------------------------------------------------------------------------- #
def png_size(head: bytes):
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", head[16:24])
    return int(w), int(h)


def read_entries(split: str, root: str = DOTA):
    """返回 [(zip_rel, member, h, w)]，顺序 = 各 zip 目录顺序（与 t17a 的 entries 同序）。"""
    out = []
    for p in PARTS[split]:
        zrel = f"{split}/images/{p}"
        with zipfile.ZipFile(f"{root}/{zrel}") as z:
            for info in z.infolist():
                if info.is_dir() or not info.filename.lower().endswith(IMG_EXT):
                    continue
                with z.open(info) as f:
                    head = f.read(64)
                wh = png_size(head)
                if wh is None:
                    raise SystemExit(f"{zrel}:{info.filename} 不是 PNG 或文件头异常")
                out.append((zrel, info.filename, wh[1], wh[0]))
    return out


def scene_key(split: str, member: str) -> str:
    return f"{split}/{os.path.splitext(os.path.basename(member))[0]}"


def to_scene(split, e):
    zrel, member, h, w = e
    return dict(scene_key=scene_key(split, member), split=split, zip=zrel, member=member, h=h, w=w)


# --------------------------------------------------------------------------- #
# 开发集清单（B1）
# --------------------------------------------------------------------------- #
def recompute_dev_samples(dev_entries):
    """dev_entries：train 的 entries 接 val 的 entries（zip 目录顺序）。返回 (t17a 名单, t17b 名单)。
    t17a：`random.Random(20261122).sample(dev, 30)`，dev = train+val 的 entries（zip 顺序）；
    t17b：`random.Random(20261123).sample(dev, 100)`，dev = 全部 .png 按成员名排序（稳定排序）。
    sample 只依赖总体长度，所以按同样的顺序给出同样长度的列表即得到同样的元素。"""
    a = [e[1] for e in random.Random(EXCLUDE_SEEDS["t17a"]).sample(dev_entries, T17A_N)]
    dev_sorted = sorted([e for e in dev_entries if e[1].lower().endswith(".png")], key=lambda e: e[1])
    b = [e[1] for e in random.Random(EXCLUDE_SEEDS["t17b"]).sample(dev_sorted, T17B_N)]
    return a, b


def load_recorded_names(root=ROOT):
    import csv
    p_a = os.path.join(root, "results", "t17a", "audit.json")
    with open(p_a, encoding="utf-8") as f:
        a = [r["name"] for r in json.load(f)["sample"]]
    b = {}
    for m in ("lightglue_superpoint", "tiny_roma"):
        with open(os.path.join(root, "results", "t17b", f"probe_{m}.csv"), encoding="utf-8") as f:
            b[m] = sorted({r["name"] for r in csv.DictReader(f)})
    return a, b


def build_dev_split(dev_scenes, excluded_members):
    """dev_scenes：开发全体的 scene dict 列表；excluded_members：排除的成员名集合。
    返回 (按 sha256 升序排列的剩余场景列表（每项含 hash）, pilot 集, 开发校准池)。"""
    rest = [dict(s, hash=sha_hex("t17dev|" + s["scene_key"])) for s in dev_scenes if s["member"] not in excluded_members]
    rest.sort(key=lambda s: s["hash"])
    return rest, rest[:N_PILOT_SCENES], rest[N_PILOT_SCENES:N_PILOT_SCENES + N_DEVCAL_SCENES]


# --------------------------------------------------------------------------- #
# 几何（B2）
# --------------------------------------------------------------------------- #
CORNERS = np.array([[0, 0], [959, 0], [959, 959], [0, 959]], dtype=np.float64)


def is_convex(cp: np.ndarray) -> bool:
    """四个相邻边的叉积（float64）全部 > 0 或全部 < 0（等于 0 算不凸）。"""
    crs = []
    for k in range(4):
        a, b, d = cp[k], cp[(k + 1) % 4], cp[(k + 2) % 4]
        crs.append((b[0] - a[0]) * (d[1] - b[1]) - (b[1] - a[1]) * (d[0] - b[0]))
    return bool(all(x > 0 for x in crs) or all(x < 0 for x in crs))


def pair_rng(pair_id: str) -> np.random.Generator:
    return np.random.default_rng(int(sha_hex("t17pair|" + pair_id)[:16], 16))


def pair_geometry(pair_id: str, s_max: float):
    """§2.3 与 B2：a、b、v，再最多 200 次抽 4 个角。返回 dict(a, b, v, s, attempts, H_w)；200 次都不凸则抛 RuntimeError。"""
    import cv2

    rng = pair_rng(pair_id)
    a = float(rng.random())
    b = float(rng.random())
    v = float(rng.random())
    s = s_max * v
    for attempt in range(1, MAX_ATTEMPTS + 1):
        u = rng.uniform(-1.0, 1.0, size=(4, 2))
        cp = CORNERS + s * (u * 960.0)
        if is_convex(cp):
            Hw = cv2.getPerspectiveTransform(CORNERS.astype(np.float32), cp.astype(np.float32)).astype(np.float64)
            return dict(a=a, b=b, v=v, s=float(s), attempts=attempt, H_w=[[float(x) for x in r] for r in Hw])
    raise RuntimeError(f"{pair_id}: {MAX_ATTEMPTS} 次都不凸")


def crop_pos(a: float, b: float, nh: int, nw: int):
    """§2.2 第 3 条。"""
    y0 = min(int(np.floor(a * (nh - 959))), nh - 960)
    x0 = min(int(np.floor(b * (nw - 959))), nw - 960)
    return y0, x0


def scene_scale(h: int, w: int):
    """§2.2 第 2 条：返回 (sc, nh, nw)。"""
    sc = CROP / min(h, w)
    return sc, max(CROP, int(round(h * sc))), max(CROP, int(round(w * sc)))


def assign_conditions(scene_keys):
    """§2.4：按 sha256("t17cond|"+键) 升序，第 i 个分到 CONDS[i mod 17]。"""
    order = sorted(scene_keys, key=lambda k: sha_hex("t17cond|" + k))
    return {k: CONDS[i % len(CONDS)] for i, k in enumerate(order)}


def e9_condition(pair_id: str) -> str:
    return CONDS[int(sha_hex("t17pl|" + pair_id)[:16], 16) % len(CONDS)]


# --------------------------------------------------------------------------- #
# 行生成
# --------------------------------------------------------------------------- #
def base_row(sc, pair_id, s_max, cond, design, k, row_id=None):
    sc_, nh, nw = scene_scale(sc["h"], sc["w"])
    g = pair_geometry(pair_id, s_max)
    y0, x0 = crop_pos(g["a"], g["b"], nh, nw)
    return dict(
        row_id=row_id or pair_id, pair_id=pair_id, geometry_key=pair_id, scene_key=sc["scene_key"], split=sc["split"],
        zip=sc["zip"], member=sc["member"], h=sc["h"], w=sc["w"], sc=sc_, nh=nh, nw=nw, y0=y0, x0=x0,
        s_max=s_max, a=g["a"], b=g["b"], v=g["v"], s=g["s"], attempts=g["attempts"], H_w=g["H_w"],
        condition=cond, design=design, k=k,
        in_m40=bool(k % 2 == 0), in_m20=bool(k % 4 == 0), in_m5=bool(k in TWIN_K),
    )


def build_pilot_rows(pilot_scenes):
    cond = assign_conditions([s["scene_key"] for s in pilot_scenes])
    rows = []
    for s_max in S_CANDIDATES:
        for sc in pilot_scenes:
            for k in range(M_PILOT):
                pid = f"dota/{sc['scene_key']}/k{k:02d}"
                rows.append(base_row(sc, pid, s_max, cond[sc["scene_key"]], "pilot", k, row_id=f"{pid}|s{s_max:.2f}"))
    return rows


def build_main_rows(scenes, s_max, design):
    cond = assign_conditions([s["scene_key"] for s in scenes])
    rows = []
    for sc in sorted(scenes, key=lambda s: s["scene_key"]):
        for k in range(M_MAIN):
            pid = f"dota/{sc['scene_key']}/k{k:02d}"
            rows.append(base_row(sc, pid, s_max, cond[sc["scene_key"]], design, k))
    return rows


def build_twin_rows(main_rows):
    """B2 第 7 条：孪生对复制基对的 y0、x0、H_w，不重新生成；condition = twin_clean。"""
    rows = []
    for r in main_rows:
        if r["k"] in TWIN_K:
            t = dict(r)
            t.update(pair_id=r["pair_id"] + "/twin", row_id=r["pair_id"] + "/twin", geometry_key=r["pair_id"],
                     condition="twin_clean", design="twin", twin_of=r["pair_id"], base_condition=r["condition"])
            rows.append(t)
    return rows


def build_e9_rows(scenes, s_max):
    rows = []
    for sc in sorted(scenes, key=lambda s: s["scene_key"]):
        for k in range(M_E9):
            pid = f"dota/{sc['scene_key']}/p{k:02d}"
            rows.append(base_row(sc, pid, s_max, e9_condition(pid), "e9", k))
    return rows


def check_twins(main_rows, twin_rows):
    """孪生对与基对的 y0、x0、H_w、s 逐项相同（JSON 值逐字相等）。返回问题列表。"""
    by = {r["pair_id"]: r for r in main_rows}
    bad = []
    for t in twin_rows:
        b = by.get(t["twin_of"])
        if b is None:
            bad.append(f"{t['pair_id']}: 找不到基对")
            continue
        for f in ("y0", "x0", "H_w", "s", "a", "b", "v", "attempts", "sc", "nh", "nw", "scene_key", "member"):
            if json.dumps(t[f]) != json.dumps(b[f]):
                bad.append(f"{t['pair_id']}: {f} 与基对不同")
        if t["geometry_key"] != b["pair_id"]:
            bad.append(f"{t['pair_id']}: geometry_key 不是基对的 pair_id")
        if t["condition"] != "twin_clean":
            bad.append(f"{t['pair_id']}: condition")
    return bad


def check_rows(rows) -> list:
    """索引内部一致性：row_id 唯一、H_w 的凸性与角点映射、裁块在范围内、几何可由 pair_id 重新生成。"""
    bad = []
    if len({r["row_id"] for r in rows}) != len(rows):
        bad.append("row_id 有重复")
    for r in rows:
        if r["design"] == "twin":
            continue
        g = pair_geometry(r["pair_id"], r["s_max"])
        if json.dumps(g["H_w"]) != json.dumps(r["H_w"]) or g["s"] != r["s"] or g["attempts"] != r["attempts"]:
            bad.append(f"{r['row_id']}: 几何与重新生成的不一致")
            break
        if not (0 <= r["y0"] <= r["nh"] - CROP and 0 <= r["x0"] <= r["nw"] - CROP):
            bad.append(f"{r['row_id']}: 裁块越界")
            break
    return bad


# --------------------------------------------------------------------------- #
# 序列化
# --------------------------------------------------------------------------- #
SCENE_FIELDS = ("scene_key", "split", "zip", "member", "h", "w", "sc", "nh", "nw")
DERIVED_FIELDS = ("a", "b", "v", "in_m40", "in_m20", "in_m5")      # 可由 pair_id、s_max、k 重新得到，不存


def _compact(rows):
    """全行 → (场景表, 紧凑行)。紧凑行只存会变的量；design 与（常量）s_max 进 meta。"""
    scenes, pos, out = [], {}, []
    for r in rows:
        key = r["scene_key"]
        if key not in pos:
            pos[key] = len(scenes)
            scenes.append({f: r[f] for f in SCENE_FIELDS})
        c = {k: v for k, v in r.items() if k not in SCENE_FIELDS and k not in DERIVED_FIELDS and k != "design"}
        c["si"] = pos[key]
        if c.get("row_id") == c["pair_id"]:
            del c["row_id"]
        if c.get("geometry_key") == c["pair_id"]:
            del c["geometry_key"]
        out.append(c)
    return scenes, out


def serialize_index(rows, meta_extra) -> bytes:
    designs = {r["design"] for r in rows}
    smax = {r["s_max"] for r in rows}
    if len(designs) != 1:
        raise ValueError(f"一份索引只能有一种 design：{designs}")
    scenes, comp = _compact(rows)
    if len(smax) == 1:
        for c in comp:
            del c["s_max"]
    meta = dict(meta=dict(
        script="d2-reliability/scripts/t17_dota_index.py", prereg=PREREG, crop=CROP, n_rows=len(rows), design=designs.pop(),
        s_max=(smax.pop() if len(smax) == 1 else None),
        seed_rule='int(sha256(("t17pair|"+pair_id).encode()).hexdigest()[:16],16) -> np.random.default_rng；a,b,v=rng.random()；'
                  '角：rng.uniform(-1,1,size=(4,2))，cp = c + s*(u*960.0)，s = s_max*v，凸性 = 4 个叉积同号且非零，至多 200 次',
        corners="(0,0),(959,0),(959,959),(0,959) float64；H_w = getPerspectiveTransform(float32 角点).astype(float64)",
        crop_rule="y0=min(floor(a*(nh-959)),nh-960)；x0 同理；nh=max(960,int(round(h*sc)))，sc=960/min(h,w)",
        cond_rule='场景按 sha256("t17cond|"+键) 升序，第 i 个 → CONDS[i mod 17]；E9：int(sha256("t17pl|"+pair_id)[:16],16) mod 17',
        compact="行里省略：场景字段（见 scenes，行内 si 为下标）、design、常量 s_max、a/b/v、in_m40/20/5（由 k 得到）、row_id（= pair_id 时）、geometry_key（= pair_id 时）",
        conds=list(CONDS), scenes=scenes, **{k: v for k, v in meta_extra.items() if k != "s_max"}))
    lines = [json.dumps(meta, ensure_ascii=False)] + [json.dumps(r, ensure_ascii=False) for r in comp]
    return ("\n".join(lines) + "\n").encode("utf-8")


def file_sha256(path: str) -> str:
    """CRLF 先归一为 LF，避免 git 的换行转换改变哈希。"""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def load_index(path):
    """读索引，返回 (meta, 展开后的全行)。展开后 a、b、v 重新计算（pair_geometry 的前三个数，不依赖 s_max）。"""
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(x) for x in f if x.strip()]
    meta, comp = lines[0]["meta"], lines[1:]
    rows = []
    for c in comp:
        r = dict(meta["scenes"][c["si"]])
        r.update({k: v for k, v in c.items() if k != "si"})
        r.setdefault("row_id", r["pair_id"])
        r.setdefault("geometry_key", r["pair_id"])
        r.setdefault("s_max", meta["s_max"])
        r["design"] = meta["design"]
        k = r["k"]
        r.update(in_m40=bool(k % 2 == 0), in_m20=bool(k % 4 == 0), in_m5=bool(k in TWIN_K))
        rows.append(r)
    return meta, rows


def test_vectors(pair_ids, s_max):
    return [dict(pair_id=p, s_max=s_max, **pair_geometry(p, s_max)) for p in pair_ids]


# --------------------------------------------------------------------------- #
# 守卫（B12）
# --------------------------------------------------------------------------- #
def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, encoding="utf-8")


def guard_prereg():
    if not _git("log", "-1", "--format=%H", "--", PREREG).stdout.strip():
        raise SystemExit(f"守卫失败：预注册 {PREREG} 尚未提交")
    if _git("diff", "--quiet", "HEAD", "--", PREREG).returncode != 0:
        raise SystemExit(f"守卫失败：预注册 {PREREG} 相对 HEAD 有未提交的改动")


def guard_frozen():
    guard_prereg()
    if not os.path.isfile(FROZEN):
        raise SystemExit(f"守卫失败：缺少 {FROZEN_REL}（--test 只在 pilot 冻结之后运行）")
    if not _git("log", "-1", "--format=%H", "--", FROZEN_REL).stdout.strip():
        raise SystemExit(f"守卫失败：{FROZEN_REL} 尚未提交")
    if _git("diff", "--quiet", "HEAD", "--", FROZEN_REL).returncode != 0:
        raise SystemExit(f"守卫失败：{FROZEN_REL} 相对 HEAD 有未提交的改动")
    with open(FROZEN, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# --dev
# --------------------------------------------------------------------------- #
def dev_stage(check_only=False):
    guard_prereg()
    tr, va = read_entries("train"), read_entries("val")
    dev_entries = tr + va
    if len(dev_entries) != N_DEV:
        raise SystemExit(f"开发集 {len(dev_entries)} 张 != {N_DEV}")
    dev_scenes = [to_scene("train", e) for e in tr] + [to_scene("val", e) for e in va]
    if len({s["scene_key"] for s in dev_scenes}) != N_DEV:
        raise SystemExit("开发集场景键有重复")
    a_re, b_re = recompute_dev_samples(dev_entries)
    a_rec, b_rec = load_recorded_names()
    mism = dict(t17a_recomputed_vs_recorded=sorted(set(a_re) ^ set(a_rec)),
                t17b_recomputed_vs_recorded={m: sorted(set(b_re) ^ set(v)) for m, v in b_rec.items()})
    excluded = set(a_re) | set(b_re) | set(a_rec)
    for v in b_rec.values():
        excluded |= set(v)
    rest, pilot_sc, devcal_sc = build_dev_split(dev_scenes, excluded)
    if len(rest) + len(excluded) != N_DEV:
        raise SystemExit(f"排除集 {len(excluded)} 张与剩余 {len(rest)} 张之和不是 {N_DEV}")
    pilot_rows = build_pilot_rows(pilot_sc)
    bad = check_rows(pilot_rows)
    if bad:
        raise SystemExit(f"pilot 索引内部检查失败：{bad[:3]}")
    pdata = serialize_index(pilot_rows, dict(stage="pilot", candidates=list(S_CANDIDATES), m=M_PILOT,
                                              n_scenes=len(pilot_sc)))
    manifest = dict(
        script="d2-reliability/scripts/t17_dota_index.py", prereg=PREREG, n_dev=N_DEV,
        excluded=dict(
            t17a_recomputed=sorted(a_re), t17b_recomputed=sorted(b_re), t17a_recorded=sorted(a_rec),
            t17b_recorded={m: v for m, v in b_rec.items()}, union=sorted(excluded), n_union=len(excluded),
            mismatches=mism, rule="排除集 = 重算名单与记录名单的并集（B1 第 2 条，不一致时按并集排除）"),
        n_rest=len(rest), sorted_rest=[[s["scene_key"], s["hash"][:16]] for s in rest],
        pilot_scenes=[s["scene_key"] for s in pilot_sc], devcal_scenes=[s["scene_key"] for s in devcal_sc],
        scene_info={s["scene_key"]: dict(split=s["split"], zip=s["zip"], member=s["member"], h=s["h"], w=s["w"])
                    for s in pilot_sc + devcal_sc},
        pilot_index_sha256=hashlib.sha256(pdata).hexdigest(),
        test_vectors=test_vectors([f"dota/{pilot_sc[i]['scene_key']}/k0{j}" for i, j in ((0, 0), (1, 3), (2, 7), (3, 1), (4, 9))], 0.30),
        note="s_max = 0.30 的 5 个测试向量，供另一个实现核对（B2 第 5 条）；pilot 的 6 个候选共用同一 pair_id，只有 s_max 不同")
    mdata = (json.dumps(manifest, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    print(f"开发集 {N_DEV} 张；排除并集 {len(excluded)} 张（t17a 重算 {len(a_re)}/记录 {len(a_rec)}，t17b 重算 {len(b_re)}）；"
          f"重算与记录不一致：{mism}")
    print(f"剩余 {len(rest)} 张；pilot {len(pilot_sc)} 个场景、开发校准池 {len(devcal_sc)} 个场景；pilot 索引 {len(pilot_rows)} 行")
    print(f"pilot 索引 sha256 = {hashlib.sha256(pdata).hexdigest()}")
    if check_only:
        for p, d in ((MANIFEST, mdata), (PILOT, pdata)):
            with open(p, "rb") as f:
                same = f.read().replace(b"\r\n", b"\n") == d
            print(f"{os.path.basename(p)} 与重新生成的逐字节{'一致' if same else '不一致'}")
        return
    os.makedirs(IDX_DIR, exist_ok=True)
    for p, d in ((MANIFEST, mdata), (PILOT, pdata)):
        with open(p, "wb") as f:
            f.write(d)
        print("已写入", os.path.relpath(p, REPO))


# --------------------------------------------------------------------------- #
# --test
# --------------------------------------------------------------------------- #
def test_stage(check_only=False):
    fr = guard_frozen()
    s_max = float(fr["s_max"])
    if s_max not in S_CANDIDATES:
        raise SystemExit(f"冻结的 s_max {s_max} 不在候选 {S_CANDIDATES} 中")
    with open(MANIFEST, encoding="utf-8") as f:
        man = json.load(f)
    if fr.get("manifest_sha256") != file_sha256(MANIFEST):
        raise SystemExit("守卫失败：t17_frozen.json 记录的清单 sha256 与当前清单不一致")
    te = read_entries("test")
    if len(te) != N_TEST:
        raise SystemExit(f"test {len(te)} 张 != {N_TEST}")
    test_scenes = [to_scene("test", e) for e in te]
    if len({s["scene_key"] for s in test_scenes}) != N_TEST:
        raise SystemExit("test 场景键有重复")
    devcal_sc = [dict(scene_key=k, **man["scene_info"][k]) for k in man["devcal_scenes"]]
    main_rows = build_main_rows(test_scenes, s_max, "main")
    twin_rows = build_twin_rows(main_rows)
    e9_rows = build_e9_rows(test_scenes, s_max)
    dc_rows = build_main_rows(devcal_sc, s_max, "devcal")
    bad = check_twins(main_rows, twin_rows) + check_rows(main_rows) + check_rows(e9_rows) + check_rows(dc_rows)
    if bad:
        raise SystemExit(f"索引内部检查失败：{bad[:5]}")
    ids = [f"dota/{test_scenes[i]['scene_key']}/k0{j}" for i, j in ((0, 0), (100, 3), (300, 7), (500, 1), (900, 9))]
    extra = dict(s_max=s_max, frozen_sha256=file_sha256(FROZEN), manifest_sha256=file_sha256(MANIFEST), test_vectors=test_vectors(ids, s_max))
    out = [(TEST_MAIN, serialize_index(main_rows, dict(stage="test_main", m=M_MAIN, n_scenes=N_TEST, **extra))),
           (TEST_TWIN, serialize_index(twin_rows, dict(stage="test_twin", n_scenes=N_TEST, **extra))),
           (TEST_E9, serialize_index(e9_rows, dict(stage="test_e9", m=M_E9, n_scenes=N_TEST, **extra))),
           (DEVCAL, serialize_index(dc_rows, dict(stage="devcal", m=M_MAIN, n_scenes=len(devcal_sc), **extra)))]
    cnt = {}
    for r in main_rows:
        cnt.setdefault(r["condition"], set()).add(r["scene_key"])
    print(f"s_max = {s_max}（冻结）；test 场景 {len(test_scenes)}；main {len(main_rows)} 行、twin {len(twin_rows)} 行、"
          f"E9 {len(e9_rows)} 行、开发校准池 {len(dc_rows)} 行")
    print("各条件场景数：" + ", ".join(f"{c}:{len(v)}" for c, v in sorted(cnt.items())))
    for p, d in out:
        print(f"{os.path.basename(p)}  sha256 = {hashlib.sha256(d).hexdigest()}")
    if check_only:
        for p, d in out:
            with open(p, "rb") as f:
                same = f.read().replace(b"\r\n", b"\n") == d
            print(f"{os.path.basename(p)} 与重新生成的逐字节{'一致' if same else '不一致'}")
        return
    for p, d in out:
        with open(p, "wb") as f:
            f.write(d)
        print("已写入", os.path.relpath(p, REPO))


# --------------------------------------------------------------------------- #
# 自检（只用合成条目；不读 DOTA 的任何文件）
# --------------------------------------------------------------------------- #
def selftest():
    fails = []

    def check(name, cond, info=""):
        print(("  ok   " if cond else "  FAIL ") + name + (f"  {info}" if info else ""))
        if not cond:
            fails.append(name)

    print("t17_dota_index 自检（合成条目，不读 DOTA 文件）")
    rng = np.random.default_rng(0)
    # 合成 test：937 个场景，尺寸随机（含短边 < 960 与长边 > 5000）
    scenes = []
    for i in range(N_TEST):
        h = int(rng.integers(500, 6000)); w = int(rng.integers(500, 6000))
        scenes.append(dict(scene_key=f"test/P{i:04d}", split="test", zip="test/images/part1.zip", member=f"images/P{i:04d}.png", h=h, w=w))
    main = build_main_rows(scenes[:60], 0.30, "main")        # 60 个场景（全 937 个太慢，下面单独测分配）
    twin = build_twin_rows(main)
    check("main 行数 = 场景数 × 80", len(main) == 60 * M_MAIN)
    check("孪生对 = 每场景 5 对", len(twin) == 60 * 5)
    check("孪生对与基对的 y0、x0、H_w 逐字相同（B2 第 7 条）", not check_twins(main, twin), str(check_twins(main, twin)[:2]))
    bad_twin = [dict(t) for t in twin]
    bad_twin[0] = dict(bad_twin[0], H_w=[[x + 1e-9 for x in r] for r in bad_twin[0]["H_w"]])
    check("孪生对的 H_w 被改动时检查能发现", bool(check_twins(main, bad_twin)))
    check("索引内部检查通过", not check_rows(main), str(check_rows(main)[:2]))
    # 条件分配：937 个场景 → 每条件 55 或 56 个
    cond = assign_conditions([s["scene_key"] for s in scenes])
    cnt = {c: sum(1 for v in cond.values() if v == c) for c in CONDS}
    check("937 个场景的条件分配：每个条件 55 或 56 个", set(cnt.values()) <= {55, 56} and sum(cnt.values()) == N_TEST, str(sorted(set(cnt.values()))))
    check("条件分配与顺序无关（打乱输入顺序结果相同）",
          assign_conditions([s["scene_key"] for s in reversed(scenes)]) == cond)
    # 几何
    g1, g2 = pair_geometry("dota/test/P0001/k00", 0.3), pair_geometry("dota/test/P0001/k00", 0.3)
    check("pair_geometry 确定性", json.dumps(g1) == json.dumps(g2))
    ok_all, max_corner_err, n_att = True, 0.0, []
    for i in range(300):
        s_max = S_CANDIDATES[i % 6]
        g = pair_geometry(f"dota/test/P{i:04d}/k03", s_max)
        Hw = np.array(g["H_w"])
        n_att.append(g["attempts"])
        ok_all &= 0.0 <= g["a"] < 1.0 and 0.0 <= g["b"] < 1.0 and 0.0 <= g["v"] < 1.0 and abs(g["s"] - s_max * g["v"]) < 1e-15
        # H_w 把 4 个角映到 cp：与重新抽样得到的 cp 对比
        rng_ = pair_rng(f"dota/test/P{i:04d}/k03"); rng_.random(); rng_.random(); rng_.random()
        for att in range(g["attempts"]):
            u = rng_.uniform(-1.0, 1.0, size=(4, 2))
        cp = CORNERS + g["s"] * (u * 960.0)
        ok_all &= is_convex(cp)
        pc = (Hw @ np.hstack([CORNERS, np.ones((4, 1))]).T).T
        pc = pc[:, :2] / pc[:, 2:3]
        max_corner_err = max(max_corner_err, float(np.abs(pc - cp).max()))
    check("几何：a、b、v ∈ [0,1)、s = s_max·v、cp 严格凸", bool(ok_all))
    check("H_w 把四个角映到 cp（最大误差 < 0.01 px，float32 构造）", max_corner_err < 0.01, f"max={max_corner_err:.2e}")
    check("凸性重抽：尝试次数 ≥ 1 且 ≤ 200", min(n_att) >= 1 and max(n_att) <= 200, f"max={max(n_att)}")
    check("is_convex：凹四边形与退化（共线）四边形为否",
          not is_convex(np.array([[0, 0], [10, 0], [2, 2], [0, 10]], float)) and not is_convex(np.array([[0, 0], [10, 0], [20, 0], [0, 10]], float))
          and is_convex(np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)))
    check("pair_geometry：s_max 不同时 a、b、v 相同（候选共用随机数，B2 第 8 条）",
          all(pair_geometry("dota/test/P0007/k05", s)["v"] == pair_geometry("dota/test/P0007/k05", 0.10)["v"] for s in S_CANDIDATES))
    # 缩放与裁块
    for (h, w) in ((500, 800), (960, 960), (1500, 4000), (6000, 5500), (959, 5000)):
        sc, nh, nw = scene_scale(h, w)
        ok = min(nh, nw) == CROP
        yy = [crop_pos(a, b, nh, nw) for a in (0.0, 0.5, 0.999999999, 1.0 - 1e-16) for b in (0.0, 0.5, 0.999999999, 1.0 - 1e-16)]
        inb = all(0 <= y <= nh - CROP and 0 <= x <= nw - CROP for y, x in yy)
        check(f"尺寸 {h}×{w}：sc={sc:.3f} → {nh}×{nw}，短边 ≥ 960，裁块位置在范围内", ok and inb)
    check("scene_scale：短边恰为 960 时 sc = 1、尺寸不变", scene_scale(960, 1500) == (1.0, 960, 1500))
    # E9 条件
    e9 = build_e9_rows(scenes[:5], 0.30)
    c9 = [r["condition"] for r in e9]
    check("E9：每对自己的条件，5 个场景 × 40 行；同一场景内条件不全相同", len(e9) == 200 and len(set(c9[:40])) > 3)
    check("E9 的几何用自己的 pair_id（pXX），与 main 的 kXX 不同", e9[0]["pair_id"].endswith("/p00") and e9[0]["H_w"] != main[0]["H_w"])
    # pilot
    pil = build_pilot_rows(scenes[:20])
    check("pilot：6 个候选 × 20 场景 × 10 对，row_id 唯一，同一 pair_id 的 a、b、v 相同、s_max 不同",
          len(pil) == 6 * 20 * 10 and len({r["row_id"] for r in pil}) == len(pil)
          and len({(r["pair_id"], r["v"]) for r in pil}) == 20 * 10)
    check("pilot 内部检查通过", not check_rows(pil))
    # 序列化往返
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        def roundtrip(rows_, name):
            data_ = serialize_index(rows_, dict(stage="x"))
            p_ = os.path.join(td, name)
            with open(p_, "wb") as f:
                f.write(data_)
            meta_, back = load_index(p_)
            same = len(back) == len(rows_) and all(all(r[k] == o[k] for k in r) for r, o in zip(back, rows_))
            return data_, p_, same, back
        for nm, rs in (("main", main[:50]), ("twin", twin[:20]), ("e9", e9), ("pilot", pil)):
            data_, p_, same, back = roundtrip(rs, nm + ".jsonl")
            check(f"序列化往返（{nm}）：展开后全部字段与原行一致（H_w 无损；a、b、v 不存）", same)
            check(f"序列化往返（{nm}）：展开后的行通过 check_rows", nm == "twin" or not check_rows(back))
        data_, p_, same, back = roundtrip(main[:10], "m10.jsonl")
        check("序列化：meta_extra 带 s_max 时不冲突，meta.s_max 取自行（test 阶段调用方式）",
              json.loads(serialize_index(main[:10], dict(stage="x", s_max=main[0]["s_max"])).decode("utf-8").split(chr(10), 1)[0])["meta"]["s_max"] == main[0]["s_max"])
        check("file_sha256 = 内容的 sha256", file_sha256(p_) == hashlib.sha256(data_).hexdigest())
        crlf = os.path.join(td, "y.jsonl")
        with open(crlf, "wb") as f:
            f.write(data_.replace(b"\n", b"\r\n"))
        check("file_sha256：CRLF 与 LF 哈希相同", file_sha256(crlf) == hashlib.sha256(data_).hexdigest())
        check("紧凑格式：每行不含场景字段（zip、member）", b'"member"' not in data_.split(b"\n", 1)[1])
    # 清单与排除集的逻辑（合成）
    dev = [dict(scene_key=f"train/P{i:04d}", split="train", zip="z", member=f"images/P{i:04d}.png", h=1000, w=1200) for i in range(1000)]
    exc = {f"images/P{i:04d}.png" for i in range(0, 1000, 7)}
    rest, pil_s, dc_s = build_dev_split(dev, exc)
    check("开发集划分：pilot 200、校准池 200、与排除集及彼此都不相交",
          len(pil_s) == 200 and len(dc_s) == 200 and not ({s["member"] for s in pil_s + dc_s} & exc)
          and not ({s["scene_key"] for s in pil_s} & {s["scene_key"] for s in dc_s}) and len(rest) == 1000 - len(exc))
    check("开发集划分：按哈希升序", [s["hash"] for s in rest] == sorted(s["hash"] for s in rest))
    # 与两个开发脚本的抽样一致（只用合成条目的顺序；sample 只依赖总体长度）
    fake = [("z", f"images/P{i:04d}.png", 1, 1) for i in range(N_DEV)]
    a, b = recompute_dev_samples(fake)
    check("重算名单：t17a 30 个、t17b 100 个、各自无重复", len(a) == 30 and len(set(a)) == 30 and len(b) == 100 and len(set(b)) == 100)
    # 若本机有 t17a、t17b 的记录，名单能与它们对上 → 对真实 zip 才有意义，这里只检查文件能读
    if os.path.isfile(os.path.join(ROOT, "results", "t17a", "audit.json")):
        ra, rb = load_recorded_names()
        check("记录的名单：t17a 30 个、t17b 100 个（两个匹配器相同）", len(ra) == 30 and all(len(v) == 100 for v in rb.values())
              and rb["lightglue_superpoint"] == rb["tiny_roma"])
    print("全部通过" if not fails else f"失败 {len(fails)} 项：{fails}")
    return not fails


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--dev", action="store_true")
    g.add_argument("--test", action="store_true")
    ap.add_argument("--check", action="store_true", help="不写文件：重新生成并与已有文件逐字节比较")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.dev:
        dev_stage(check_only=args.check)
    else:
        test_stage(check_only=args.check)


if __name__ == "__main__":
    main()
