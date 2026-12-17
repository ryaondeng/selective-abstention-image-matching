# -*- coding: utf-8 -*-
"""T17 校准预算表（描述性，只读已有结果 JSON；不重跑任何东西，不改任何判据）。

n_T = 29 取主分析（R = 1000，min_scenes = 15）；n_T = 19、58、116 取 E10（R = 500，min_scenes = ⌈n_T / 2⌉）。
用法（在 d2-reliability/ 下）：python scripts/t17_budget_table.py <t17_main.json> <t17_secondary.json>
"""
import json
import sys

LINE = 0.85


def row(c):
    cb, cp = c["S0"]["cb"], c["S0"]["cp"]
    return dict(n=cb["n"], cb=cb["sat"], lo=cb["sat_lo"], hi=cb["sat_hi"], abst=cb["abst"], cov=cb["cov"], U=cb["U"],
                ncl=cb["ncl_mean"], cp=cp["sat"], cp_abst=cp["abst"])


def main(main_path, sec_path):
    with open(main_path, encoding="utf-8") as f:
        m = json.load(f)
    with open(sec_path, encoding="utf-8") as f:
        s = json.load(f)
    print(f"T17 校准预算表（描述性；参考线 sat = {LINE}，名义 1 − δ = 0.90）。n_T = 29 为预注册主设计，其余为 E10 敏感性。")
    for mt in ("lightglue_superpoint", "tiny_roma"):
        print(f"\n{mt}")
        print("n_T  min_scenes  R     sat(CB) [MC 95%]        abst(CB)  cov(CB)  U(CB)   簇数均值  sat(CP)  abst(CP)  是否 ≥ 0.85")
        cells = [(19, s["E10"][mt]["19"]), (29, m["cells"][mt]), (58, s["E10"][mt]["58"]), (116, s["E10"][mt]["116"])]
        for nT, c in cells:
            r = row(c)
            ms = c["params"]["min_scenes"]
            print(f"{nT:<4} {ms:<11} {r['n']:<5} {r['cb']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]   {r['abst']:.3f}     {r['cov']:.3f}    {r['U']:.3f}   {r['ncl']:.1f}      "
                  f"{r['cp']:.3f}    {r['cp_abst']:.3f}     {'是' if r['cb'] >= LINE else '否'}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
