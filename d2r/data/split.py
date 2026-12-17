"""校准/测试划分（protocol §2.2）——conformal 的命脉。

规则只有一条，但违反它整篇论文作废：

    **按场景/序列划分，不按图像对随机划分。**

原因：同一序列的 5 个对共享同一张参考图、同一份光照/视角条件，彼此强相关。
若随机分对，测试集里会出现"校准集见过的序列"，校准集与测试集不再独立，
conformal 的交换性假设被破坏，覆盖率数字全是虚的。

HPatches：116 个序列 → 58 校准 + 58 测试，种子 42，**只生成一次，之后视作协议的一部分**。
改动必须写入 `evaluation protocol specification` §12 变更日志。
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

DEFAULT_SEED = 42
DEFAULT_CAL_FRAC = 0.5


def _stratum(seq_id: str) -> str:
    """HPatches 序列前缀：i_* = 光照，v_* = 视角；其他归 'other'。"""
    return seq_id[:2] if seq_id[:2] in ("i_", "v_") else "other"


def build_split(
    seq_ids: Iterable[str],
    seed: int = DEFAULT_SEED,
    cal_frac: float = DEFAULT_CAL_FRAC,
    stratify: bool = True,
) -> Dict[str, object]:
    """按序列划分，默认**按 kind（光照/视角）分层**，每层各取 cal_frac 进校准集。

    输入先排序再打乱，保证「与调用顺序无关」且跨平台可复现。
    分层的理由：illumination 对几乎全是送分题（违约≈0），随机划分可能让两侧
    kind 比例失衡，使校准集与测试集的违约率分布不同（protocol §12 · R2-F4）。
    """
    seqs = sorted(set(seq_ids))
    if not seqs:
        raise ValueError("seq_ids 为空")
    n = len(seqs)
    n_cal_total = int(round(n * cal_frac))
    if not 0 < n_cal_total < n:
        raise ValueError(f"cal_frac={cal_frac} 在 n={n} 时会产生空的一侧")

    rng = np.random.default_rng(seed)
    if stratify:
        strata: Dict[str, List[str]] = {}
        for sq in seqs:
            strata.setdefault(_stratum(sq), []).append(sq)
        cal_l: List[str] = []
        test_l: List[str] = []
        for key in sorted(strata):
            group = strata[key]
            k = int(round(len(group) * cal_frac))
            perm = rng.permutation(len(group))
            cal_l += [group[i] for i in perm[:k]]
            test_l += [group[i] for i in perm[k:]]
        cal, test = sorted(cal_l), sorted(test_l)
    else:
        perm = rng.permutation(n)
        cal = sorted(seqs[i] for i in perm[:n_cal_total])
        test = sorted(seqs[i] for i in perm[n_cal_total:])

    # 硬断言：交集必须为空、并集必须完整。任何一条不成立，宁可当场炸也不要写出文件。
    assert not (set(cal) & set(test)), "cal/test 序列有交集 —— 划分逻辑错误"
    assert set(cal) | set(test) == set(seqs), "cal/test 未覆盖全部序列"

    return {
        "dataset": "hpatches",
        "seed": seed,
        "cal_frac": cal_frac,
        "stratified_by_kind": bool(stratify),
        "n_cal": len(cal),
        "n_test": len(test),
        "cal": cal,
        "test": test,
        # 指纹：序列集合变了就该报警（协议变更的护栏）
        "fingerprint": fingerprint(cal, test),
        "note": "生成一次即固定；改动须写入 evaluation protocol specification §12",
    }


def assign_conditions(pair_ids: Sequence[str], pool: Sequence[str], seed: int = DEFAULT_SEED) -> List[str]:
    """给每对随机分配一个退化条件（由 seed 与 pair_id 哈希决定，与处理顺序无关）。

    校准集里每个场景因此仍只有 5 对而不是 5×条件数 对，避免同场景对数膨胀
    （R2-F2：m 增大时按对 CP 的满足率从 92% 掉到 71–88%）。`"clean"` 表示不退化。
    """
    if not pool:
        raise ValueError("pool 为空")
    out: List[str] = []
    for pid in pair_ids:
        h = hashlib.sha256(f"{seed}:{pid}:assign".encode("utf-8")).digest()
        out.append(pool[int.from_bytes(h[:8], "big") % len(pool)])
    return out


def fingerprint(cal: Sequence[str], test: Sequence[str]) -> str:
    """对划分内容取短哈希，用于跨机器/跨会话核对是否同一份划分。"""
    blob = "\n".join(["CAL"] + sorted(cal) + ["TEST"] + sorted(test)).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def save_split(split: Dict[str, object], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_split(path: str) -> Dict[str, object]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def assign(pair_seq_ids: Sequence[str], split: Dict[str, object]) -> np.ndarray:
    """给每对打上 'cal' / 'test' 标签。遇到不在划分里的序列直接报错（不静默丢弃）。"""
    cal, test = set(split["cal"]), set(split["test"])
    out: List[str] = []
    for s in pair_seq_ids:
        if s in cal:
            out.append("cal")
        elif s in test:
            out.append("test")
        else:
            raise KeyError(f"序列 {s!r} 不在划分中 —— 索引与划分文件不同步")
    return np.array(out, dtype=object)


def counts(pair_seq_ids: Sequence[str], split: Dict[str, object]) -> Dict[str, int]:
    lab = assign(pair_seq_ids, split)
    return {"cal_pairs": int((lab == "cal").sum()), "test_pairs": int((lab == "test").sum())}


def verify(pair_seq_ids: Sequence[str], split: Dict[str, object]) -> Tuple[bool, List[str]]:
    """返回 (是否通过, 问题清单)。给验收脚本和 CI 用。"""
    problems: List[str] = []
    cal, test = set(split["cal"]), set(split["test"])

    if cal & test:
        problems.append(f"cal/test 交集非空：{sorted(cal & test)[:5]}")
    all_seqs = set(pair_seq_ids)
    if not all_seqs <= (cal | test):
        problems.append(f"有序列不在划分里：{sorted(all_seqs - cal - test)[:5]}")
    if (cal | test) - all_seqs:
        problems.append(f"划分里有索引中不存在的序列：{sorted((cal | test) - all_seqs)[:5]}")
    if split.get("fingerprint") and split["fingerprint"] != fingerprint(split["cal"], split["test"]):
        problems.append("fingerprint 与内容不符（划分被手工改过？）")
    return (len(problems) == 0), problems


if __name__ == "__main__":
    import argparse

    from d2r.data.hpatches import build_index

    ap = argparse.ArgumentParser(description="生成 HPatches 58/58 划分（T-03）")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--index", default="data/index/hpatches.jsonl")
    ap.add_argument("--out", default="data/index/splits/hpatches_seed42.json")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    entries = build_index(args.zip, args.index, verbose=False)
    split = build_split([e.seq_id for e in entries], seed=args.seed)
    save_split(split, args.out)
    c = counts([e.seq_id for e in entries], split)
    print(f"[split] {split['n_cal']} 校准序列 / {split['n_test']} 测试序列")
    print(f"[split] {c['cal_pairs']} 校准对 / {c['test_pairs']} 测试对  （合计 {sum(c.values())}）")
    print(f"[split] fingerprint={split['fingerprint']}  ->  {args.out}")
