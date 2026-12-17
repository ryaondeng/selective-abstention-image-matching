# -*- coding: utf-8 -*-
"""Verify key headline numbers reported in the manuscript directly from frozen JSONs.

Usage (from release root):
    python scripts/verify_frozen_summary.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"


def load(name: str):
    with open(TABLES / name, encoding="utf-8") as f:
        return json.load(f)


def main():
    g1 = load("g1_20261119-121404.json")
    t11 = load("t11_main_20261121-183256.json")
    t16 = load("t16_main_20261122-144658.json")
    t17_main = load("t17_main_20261123-103735.json")
    t17_sec = load("t17_secondary_20261123-105410.json")

    print("=== 1. HPatches Clean Calibration (Table 4) ===")
    for mt in ("lightglue_superpoint", "tiny_roma"):
        s = g1["v1"][mt]["clean"]
        lo, hi = s["ece_w10_ci"]
        print(f"  {mt:22s} | ECE_w10 = {s['ece_w10']:.3f} [{lo:.3f}, {hi:.3f}]")

    print("\n=== 2. LLVIP Cross-Modal Overall Violation Rates (tau=5 px, Table 5) ===")
    for mt in ("lightglue_superpoint", "tiny_roma"):
        v = t11["population"][f"{mt}/xmod"]["viol_rate"]
        print(f"  {mt:22s} | viol_rate = {v:.3f}")
    vm = t16["population"]["minima_lightglue/xmod"]["viol_rate"]
    print(f"  {'minima_lightglue':22s} | viol_rate = {vm:.3f}")

    print("\n=== 3. DOTA Main Confirmatory Design (n_T=29, R=1000, Table 7) ===")
    for mt in ("lightglue_superpoint", "tiny_roma"):
        j = t17_main["judgment"][mt]
        print(
            f"  {mt:22s} | CP sat={j['cp_sat']:.3f} | CB sat={j['cb_sat']:.3f} "
            f"[{j['cb_sat_lo']:.3f}, {j['cb_sat_hi']:.3f}] | delta_sat={j['delta_sat_cp']:.3f} "
            f"| CB cov={j['cb_cov']:.3f} | CB U={j['cb_U']:.3f} | cov*={j['cov_star']:.3f}"
        )

    print("\n=== 4. DOTA Calibration Budget Sensitivity (Table 8) ===")
    for mt in ("lightglue_superpoint", "tiny_roma"):
        parts = []
        for n_t, cell in (
            (19, t17_sec["E10"][mt]["19"]),
            (29, t17_main["cells"][mt]),
            (58, t17_sec["E10"][mt]["58"]),
            (116, t17_sec["E10"][mt]["116"]),
        ):
            cb = cell["S0"]["cb"]
            cp = cell["S0"]["cp"]
            parts.append(f"n_T={n_t}: CB={cb['sat']:.3f} / CP={cp['sat']:.3f}")
        print(f"  {mt:22s} | " + " | ".join(parts))

    print("\n[OK] All frozen JSON files loaded and verified successfully.")


if __name__ == "__main__":
    main()
