# -*- coding: utf-8 -*-
"""T5：在测试集上算 V2' 与 V1，给出 G1 的机械结果（判据见 experiment record §5「T5 分析计划」）。

- 校准集：每个 (匹配器, 条件) 取最后一次 split=cal 的运行；测试集：同上取 split=test 的运行（T4 每个条件只有一次）。
- 测试集同一 (匹配器, 条件) 若有多于一次运行，直接报错退出（"只准看一次"）。
- 结果写 results/tables/g1_<时间>.json，并在 stdout 打印汇总表。

用法：python scripts/run_g1.py [--B 1000] [--seed 0]
"""
import argparse
import datetime
import glob
import json
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from d2r.analysis.v1 import compare_to_clean, condition_summary  # noqa: E402
from d2r.analysis.v2prime import aggregate_g1, load_run, run_v2prime  # noqa: E402

MATCHERS = ["lightglue_superpoint", "tiny_roma"]
TYPES = ["gaussian_noise", "motion_blur", "low_light", "jpeg", "low_resolution"]
SINGLES = ["clean"] + [f"{t}:{l}" for t in TYPES for l in (0, 1, 2)]
POOL = "pool17"


def _cond(rid, meta):
    if rid.endswith("_pool17"):
        return POOL
    c = meta.get("condition")
    return c if c else "clean"


def index_runs():
    """返回 {(matcher, split, cond): [(key, run_id), ...]}。"""
    out = {}
    for f in glob.glob(os.path.join(ROOT, "results", "tables", "*.json")):
        rid = os.path.basename(f)[:-5]
        mm = re.match(r"^(\d{8})-(\d{6})_(.+)$", rid)
        if not mm:
            continue
        meta = json.load(open(f, encoding="utf-8"))
        if meta.get("synthetic") or meta.get("matcher") not in MATCHERS:
            continue
        if not os.path.isfile(os.path.join(ROOT, "results", "raw", rid, "pairs.csv")):
            continue
        k = (meta["matcher"], meta.get("split"), _cond(rid, meta))
        out.setdefault(k, []).append((mm.group(1) + mm.group(2), rid))
    return out


def pick(runs, matcher, split, cond):
    lst = sorted(runs.get((matcher, split, cond), []))
    if not lst:
        raise SystemExit(f"缺运行：{matcher} {split} {cond}")
    if split == "test" and len(lst) != 1:
        raise SystemExit(f"测试集 {matcher} {cond} 有 {len(lst)} 次运行，违反「只准看一次」")
    if split == "cal" and lst[-1][0] < "20261118205100":
        raise SystemExit(f"校准集 {matcher} {cond} 最后一次运行早于 G0 修复：{lst[-1][1]}")
    return lst[-1][1]


def load(rid):
    return load_run(os.path.join(ROOT, "results", "raw", rid, "pairs.csv"))


def slim(r):
    """去掉 bootstrap 分布等大字段，只留判据相关的数。"""
    return json.loads(json.dumps(r, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = index_runs()
    res = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "B": a.B, "seed": a.seed,
           "runs": {}, "v2prime": {}, "v2prime_sens": {}, "v2prime_by_condition": {}, "v1": {}}

    # ---------------- V2' 主分析：pool17 ----------------
    main_res = {}
    for m in MATCHERS:
        rc, rt = pick(runs, m, "cal", POOL), pick(runs, m, "test", POOL)
        res["runs"][f"{m}|{POOL}"] = {"cal": rc, "test": rt}
        (cal, cm), (test, tm) = load(rc), load(rt)
        r = run_v2prime(cal, test, B=a.B, seed=a.seed, kind="viewpoint", cal_meta=cm, test_meta=tm)
        main_res[m] = r
        res["v2prime"][m] = slim(r)
        sens = {}
        for tau in (5.0, 10.0):
            sens[f"tau{int(tau)}"] = slim(run_v2prime(cal, test, B=a.B, seed=a.seed, kind="viewpoint", tau=tau,
                                                      cal_meta=cm, test_meta=tm))
        sens["illumination"] = slim(run_v2prime(cal, test, B=a.B, seed=a.seed, kind="illumination",
                                                cal_meta=cm, test_meta=tm))
        res["v2prime_sens"][m] = sens
    agg = aggregate_g1(main_res)
    pa = [m for m in MATCHERS if main_res[m]["passes_primary"] and main_res[m]["passes_aux"]]
    sa = [m for m in MATCHERS if main_res[m]["passes_strong"] and main_res[m]["passes_aux"]]
    agg.update({"primary_and_aux_pass": pa, "strong_and_aux_pass": sa,
                "g1_A": len(pa) >= 2, "g1_A_strong": len(sa) >= 2})
    res["g1_aggregate"] = agg

    # ---------------- V2' 逐条件（描述） ----------------
    for m in MATCHERS:
        per = {}
        for c in SINGLES:
            rc, rt = pick(runs, m, "cal", c), pick(runs, m, "test", c)
            res["runs"][f"{m}|{c}"] = {"cal": rc, "test": rt}
            (cal, cm), (test, tm) = load(rc), load(rt)
            try:
                r = run_v2prime(cal, test, B=a.B, seed=a.seed, kind="viewpoint", cal_meta=cm, test_meta=tm)
                per[c] = {k: r[k] for k in ("n_pos", "n_neg", "warn_few_positives", "auroc", "D_vs_Afit", "C_vs_B",
                                            "AURC_viol_eqfull_minus_eqconf", "passes_primary", "passes_controlled",
                                            "passes_aux", "dropped_cols")}
                per[c] = slim(per[c])
            except Exception as e:  # 单类标签等：记录，不中断
                per[c] = {"error": f"{type(e).__name__}: {e}"}
        res["v2prime_by_condition"][m] = per

    # ---------------- V1：测试集，退化 vs clean ----------------
    v1_pos = {}
    for m in MATCHERS:
        clean, _ = load(pick(runs, m, "test", "clean"))
        out = {"clean": slim(condition_summary(clean, B=a.B, seed=a.seed))}
        for c in SINGLES[1:] + [POOL]:
            d, _ = load(pick(runs, m, "test", c))
            out[c] = {"summary": slim(condition_summary(d, B=a.B, seed=a.seed)),
                      "vs_clean": slim(compare_to_clean(clean, d, B=a.B, seed=a.seed))}
        strong_types = [t for t in TYPES if out[f"{t}:2"]["vs_clean"]["degrades"]]
        v1_pos[m] = {"types_degraded_at_level2": strong_types, "positive": len(strong_types) >= 2}
        res["v1"][m] = out
    res["v1_decision"] = {"per_matcher": v1_pos, "V1_positive": all(v["positive"] for v in v1_pos.values())}

    g = "A" if agg["g1_A"] else ("B" if res["v1_decision"]["V1_positive"] else "C")
    res["g1_mechanical"] = g

    tag = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(ROOT, "results", "tables", f"g1_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)

    # ---------------- 打印 ----------------
    def ci(x):
        return f"{x['delta']:+.4f} [{x['ci_lower']:+.4f}, {x['ci_upper']:+.4f}]"

    print("## V2' 主分析（pool17，viewpoint，τ=3）")
    for m in MATCHERS:
        r = main_res[m]
        print(f"[{m}] n_test={r['n_test']} scenes={r['n_scenes_test']} pos={r['n_pos']} neg={r['n_neg']} dropped={r['dropped_cols']}")
        print("   AUROC:", {k: round(v, 4) for k, v in r["auroc"].items()})
        print("   D−A_fit:", ci(r["D_vs_Afit"]), "pass", r["passes_primary"])
        print("   C−B    :", ci(r["C_vs_B"]), "pass", r["passes_controlled"])
        print("   C−B(n箱):", ci(r["C_vs_B_within_n_bins"]), "n_bins", r["n_bins_effective"])
        print("   C−A 描述:", ci(r["C_vs_A_descriptive"]))
        x = r["AURC_viol_eqfull_minus_eqconf"]
        print("   ΔAURC_viol(EQ_full−EQ_conf):", ci(x), "pass", x["passes"])
        print("   ΔAURC_viol(EQ_full−A) 描述:", ci(r["AURC_viol_eqfull_minus_A"]))
        print("   cal 单变量 AUROC:", {k: round(v, 3) for k, v in r["cal_univariate_auroc"].items()})
        for s, rr in res["v2prime_sens"][m].items():
            print(f"   敏感性 {s}: D−A_fit {ci(rr['D_vs_Afit'])} C−B {ci(rr['C_vs_B'])} pos={rr['n_pos']}/{rr['n_test']}")
    print("G1 aggregate:", agg)
    print("\n## V2' 逐条件（描述）D−A_fit / C−B")
    for m in MATCHERS:
        for c, r in res["v2prime_by_condition"][m].items():
            if "error" in r:
                print(f"  {m} {c}: {r['error']}")
            else:
                print(f"  {m} {c}: pos={r['n_pos']}/{r['n_pos'] + r['n_neg']} D−A {ci(r['D_vs_Afit'])} C−B {ci(r['C_vs_B'])} "
                      f"P={int(r['passes_primary'])} Ctl={int(r['passes_controlled'])} Aux={int(r['passes_aux'])}")
    print("\n## V1（测试集 viewpoint，ΔECE_w10 vs clean）")
    for m in MATCHERS:
        cl = res["v1"][m]["clean"]
        print(f"[{m}] clean ece_w10={cl['ece_w10']:.4f} CI={cl['ece_w10_ci']} eff={cl['effective_bins']} viol={cl['viol_rate']:.3f}")
        for c in SINGLES[1:] + [POOL]:
            v = res["v1"][m][c]["vs_clean"]
            s = res["v1"][m][c]["summary"]
            print(f"   {c:18s} ece_w10={s['ece_w10']:.4f} Δ={v['delta_ece_w10']:+.4f} [{v['ci_lower']:+.4f},{v['ci_upper']:+.4f}] "
                  f"deg={int(v['degrades'])} Δmass10={v['delta_ece_mass10']:+.4f} viol={s['viol_rate']:.3f} eff={s['effective_bins']}")
    print("V1 decision:", res["v1_decision"])
    print("G1 mechanical:", g)
    print("saved:", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
