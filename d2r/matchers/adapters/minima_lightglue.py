"""MINIMA-LightGlue 适配器：SuperPoint（官方权重）+ LightGlue 结构，载入 MINIMA 微调的 LightGlue 权重。

权重：`lsxi77777/MINIMA` 的 `minima_lightglue.pth`（Hugging Face，apache-2.0），默认放在
`~/.cache/minima/weights/`，可用环境变量 `MINIMA_LG_WEIGHTS` 覆盖。载入方式照 MINIMA 官方 `load_model.py::load_sp_lg`：
旧键名重命名后载入；与官方不同之处是这里要求除缓冲区 confidence_thresholds 外**没有缺失键**（官方用 strict=False，会悄悄漏载）。
SuperPoint 配置与官方一致（nms 4、阈值 0.0005、边界 4、最多 2048 点），LightGlue 取 9 层、过滤阈值 0.1。
置信度 = LightGlue 匹配分数，属 native。
"""
from __future__ import annotations

import hashlib
import os
from importlib import metadata

from d2r.matchers.adapters.lightglue_sp import LightGlueSuperPoint

DEFAULT_WEIGHTS = os.path.join(os.path.expanduser("~"), ".cache", "minima", "weights", "minima_lightglue.pth")


class MinimaLightGlue(LightGlueSuperPoint):
    name = "minima_lightglue"

    def load(self) -> None:
        import torch
        from lightglue import LightGlue, SuperPoint

        path = os.environ.get("MINIMA_LG_WEIGHTS", DEFAULT_WEIGHTS)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"缺 MINIMA LightGlue 权重：{path}")
        self.torch = torch
        self.extractor = SuperPoint(max_num_keypoints=self.max_keypoints, nms_radius=4, detection_threshold=0.0005,
                                    remove_borders=4).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint", n_layers=9, filter_threshold=0.1).eval().to(self.device)
        sd = torch.load(path, map_location=self.device)
        for i in range(9):
            for a, b in ((f"self_attn.{i}", f"transformers.{i}.self_attn"), (f"cross_attn.{i}", f"transformers.{i}.cross_attn")):
                sd = {k.replace(a, b): v for k, v in sd.items()}
        res = self.matcher.load_state_dict(sd, strict=False)
        # confidence_thresholds 是由 n_layers 算出的缓冲区（早停阈值），不在权重文件里，初始化值即所需
        missing = [k for k in res.missing_keys if k != "confidence_thresholds"]
        if missing:
            raise RuntimeError(f"MINIMA 权重缺少键（未载入）：{missing[:5]}…共 {len(missing)}")
        self.unexpected_keys = list(res.unexpected_keys)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        self.weights_sha256 = h.hexdigest()
        self.code_version = "lightglue==" + metadata.version("lightglue") + "; minima_lightglue.pth"
        self._ready = True
