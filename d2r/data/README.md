# 数据集索引规范（protocol §2 / §10）

代码只读**索引文件**，不直接扫数据集目录。索引用 JSONL（每行一对图像）：

```json
{"pair_id": "hpatches/v_abstract/1", "img0": "raw/hpatches/v_abstract/1.ppm", "img1": "raw/hpatches/v_abstract/2.ppm", "H_gt": "raw/hpatches/v_abstract/H_1_2", "seq_id": "v_abstract", "height": 480, "width": 640}
```

| 字段 | 说明 |
|---|---|
| pair_id | 全局唯一 `{dataset}/{seq}/{pair}`，MatchResult 里沿用 |
| img0 / img1 | 相对 `data/` 的路径；img0 = query（退化施加在这侧） |
| H_gt | GT 单应文件路径（img0→img1）；位姿数据集换成 K/E/T 字段（待定，poselib 接入时定稿） |
| h_direction | HPatches 固定为 `file_maps_img1_to_imgK`——**文件里的 H 是 1→k，入库前必须取逆**。取 GT 一律走 `hpatches.load_pair_homography()`，别自己转 |
| seq_id | **校准/测试按它划分**（protocol §2.2，防止同序列泄漏） |
| height / width | 缩放前原始尺寸（GT 单应换算用） |
| **geom_disp** | 四角平均位移 / 长边（归一化）。0 = GT 为恒等变换。**illumination 对几乎全为 0（282/285），这类对上的「误差 ≤3px」近乎无条件成立，主指标必须与 viewpoint 分开报**（2026-11-18 实测） |

## 文件位置

```
data/
├── index/
│   ├── hpatches.jsonl            # 580 对
│   ├── megadepth1500.jsonl       # 1500 对
│   ├── mscm.jsonl                # 跨模态（最终选哪个集见 protocol §13）
│   └── splits/
│       ├── hpatches_seed42.json  # {"cal": [...seq_ids], "test": [...seq_ids]}（生成一次，固定）
│       └── ...
└── raw/                          # 原始数据集（软链接到大盘，不进 git）
    ├── hpatches/
    ├── megadepth/
    └── mscm/
```

## 数据集获取（部署时执行，AUTHOR_INPUT_NEEDED 处需按实际渠道回填）

- **HPatches**：官方发布页或 kornia 自带下载（`kornia.datasets.HPatches`）；约 1 GB。
- **MegaDepth-1500**：使用 LoFTR 系论文标准的 test pairs 列表 + MegaDepth v1 图像与深度；⚠️ 不同仓库的预处理版本坐标定义不同，**锁定一个来源**（建议跟随 image-matching-models 的评测配置），来源 URL 回填到这里。
- **跨模态集（默认 MSCM）**：聚合 LLVIP/M3FD/MSRS/KAIST/FLIR 等 7083 对 IR-VIS；配对标注质量参差，索引生成后**人工抽检 20 对**并记录。
- **ScanNet-1500**（可选）：需签协议，部署第一天提交申请。

索引生成脚本：`d2r/data/hpatches.py`（✅ 2026-11-18 已实现，无 GPU 可跑）：

```bash
cd d2-reliability
python -m d2r.data.hpatches --zip ../common/datasets/hpatches/hpatches-sequences-release.zip \
    --out data/index/hpatches.jsonl
python -m d2r.data.split   --zip ../common/datasets/hpatches/hpatches-sequences-release.zip
python tests/test_split.py        # 10 项验收
```

实测产物：580 对 / 116 序列；划分 58/58 序列（290/290 对），fingerprint `c99fdd923be8b0e2`。
