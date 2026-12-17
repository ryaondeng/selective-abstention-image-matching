# Selective Abstention in Learned Image Matching

Official code, pre-specified protocol indices, and frozen evaluation results for:

> **Selective Abstention in Learned Image Matching: An Empirical Evaluation Under Degradation, Scene Correlation, and Cross-Modal Shifts**  
> Yu Deng, Yunfei Cai*  
> School of Computer Science and Engineering, Nanjing University of Science and Technology, Nanjing 210094, China  
> (*Corresponding author: `cyf@njust.edu.cn`)

---

## Overview

This repository provides a reusable empirical evaluation protocol for pair-level confidence calibration and statistically controlled selective abstention in learned image matching (`LightGlue+SuperPoint`, `tiny-RoMa`, and `MINIMA-LightGlue`) across three benchmarks:

1. **HPatches (Viewpoint sequences, 29 test scenes)**: Pair-level confidence calibration under clean images and five synthetic degradations (Gaussian noise, motion blur, low light, JPEG compression, low resolution).
2. **DOTA (937 test scenes, 80 pairs/scene, 17 scene-shared degradations)**: Confirmatory comparison of per-pair Clopper–Pearson fixed-sequence testing (**CP**, not conformal prediction) versus scene-level cluster bootstrap (**CB**), plus budget sensitivity ($n_T \in \{19, 29, 58, 116\}$), pairs-per-scene sensitivity ($m \in \{5, 20, 40, 80\}$), and heuristic baselines.
3. **LLVIP (Infrared–visible pairs & same-modality probes)**: Cross-modal feasibility under proxy ground truth ($\tau \in \{3, 5, 10\}$ px) and calibration-shift decomposition.

---

## Repository Structure

```text
.
├── configs/                  # Degradation, matcher, and frozen DOTA protocol configs
├── d2r/                      # Core Python package (calibration, degradation, geometry, matchers, metrics)
├── data/index/               # Pre-specified dataset pair indices and stratified HPatches split
├── results/
│   ├── tables/               # Nine frozen JSON outputs backing Tables 4–10 and Figs. 2–6
│   └── raw/                  # Gzip-compressed DOTA per-pair evaluation CSVs (for Fig. 4)
├── scripts/
│   ├── verify_frozen_summary.py   # Offline verification of key reported metrics from frozen JSONs
│   ├── reproduce_figures.py       # Offline regeneration of Figs. 1–6 (PNG + PDF) from frozen results
│   └── run_*.py                   # End-to-end matching and calibration evaluation runners
├── tests/                    # Pytest unit tests for calibration, metrics, splits, and degradations
├── environment.yml           # Conda environment specification
├── CITATION.cff              # Machine-readable citation metadata
└── LICENSE                   # MIT License
```

*(Note: Frozen JSON outputs and core source modules retain original study comments/audit metadata so that frozen numbers remain directly traceable to the original evaluation runs.)*

---

## Quick Start (Offline Reproduction Without Raw Datasets)

All paper summary metrics and Figs. 1–6 can be verified and regenerated directly from the frozen result files included in `results/` (no GPU or raw dataset download required):

```bash
# 1. Run unit tests (calibration, metrics, degradation operators, data splits)
pytest tests -q

# 2. Verify all headline metrics reported in the paper against frozen JSONs
python scripts/verify_frozen_summary.py

# 3. Regenerate Figs. 1–6 (PNG + PDF) into results/figures/
python scripts/reproduce_figures.py --out results/figures
```

*(Note: Fig. 7 displays qualitative image overlays from DOTA and LLVIP and therefore requires downloading the original public datasets.)*

---

## Full End-to-End Reproduction (With Public Datasets)

The three public benchmarks are distributed by their original publishers and are **not** bundled in this repository:

- **HPatches**: Balntas et al., CVPR 2017 (`hpatches-sequences-release`)
- **LLVIP**: Jia et al., ICCVW 2021 (`LLVIP`)
- **DOTA**: Xia et al., CVPR 2018 (`DOTA v1.0` test split)

Create the environment using `environment.yml`:

```bash
conda env create -f environment.yml
conda activate d2r
```

Then run the index/matching/evaluation scripts in `scripts/` (see `run_g1.py`, `run_t11_match.py`, `run_t11.py`, `run_t16_match.py`, `run_t16.py`, `run_t17_match.py`, `run_t17.py`, and `verify_scene_correlation.py`).

---

## License & Citation

Code and protocol artifacts are released under the [MIT License](LICENSE). Please cite this work using `CITATION.cff` if you use the protocol or scripts.
