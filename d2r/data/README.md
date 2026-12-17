# Dataset Indices and Split Protocol

This package reads pre-specified JSONL pair indices under `data/index/` without bundling any raw benchmark images:

- `data/index/hpatches.jsonl` + `data/index/splits/hpatches_seed42.json`: Stratified 50/50 split of HPatches sequences (seed=42; 58 calibration scenes / 58 test scenes, with 29 viewpoint test scenes used in Table 4).
- `data/index/llvip_t11.jsonl`: Pre-specified 26 consecutive LLVIP scenes x 80 injected homographies per scene (2,080 pairs).
- `data/index/t17_*.jsonl` + `data/index/t17_dev_manifest.json`: Pre-specified DOTA development/pilot/test indices (937 test scenes x 80 pairs/scene, 17 scene-shared degradations, `s_max = 0.40`).

Raw benchmarks must be obtained from their original publishers (HPatches, LLVIP, and DOTA v1.0).
