"""SuperPoint + LightGlue 适配器（官方 `cvg/LightGlue` 包，官方权重，冻结）。

置信度 = LightGlue 的匹配分数（`scores`，∈[0,1]），属 `native`。
使用库默认的 `filter_threshold=0.1`（官方默认，不调）。
"""
from __future__ import annotations

import hashlib
import time
from importlib import metadata
from pathlib import Path
from typing import Optional

import numpy as np

from d2r.matchers.base import MatcherAdapter, MatchResult


def _sha256_of_hub_files(*names: str) -> str:
    import torch

    d = Path(torch.hub.get_dir()) / "checkpoints"
    h = hashlib.sha256()
    found = 0
    for n in names:
        for p in sorted(d.glob(f"{n}*")):
            h.update(p.read_bytes())
            found += 1
    return h.hexdigest() if found else "unknown"


class LightGlueSuperPoint(MatcherAdapter):
    name = "lightglue_superpoint"

    def __init__(self, device: str = "cuda", max_keypoints: int = 2048, **kwargs):
        super().__init__(device, **kwargs)
        self.max_keypoints = max_keypoints
        self._ready = False

    def load(self) -> None:
        import torch
        from lightglue import LightGlue, SuperPoint

        self.torch = torch
        self.extractor = SuperPoint(max_num_keypoints=self.max_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint").eval().to(self.device)
        self.weights_sha256 = _sha256_of_hub_files("superpoint_v1", "superpoint_lightglue")
        self.code_version = "lightglue==" + metadata.version("lightglue")
        self._ready = True

    @staticmethod
    def _to_tensor(img: np.ndarray, torch, device):
        return torch.from_numpy(np.ascontiguousarray(img).copy()).permute(2, 0, 1).float().div(255.0).to(device)

    def match(self, img0: np.ndarray, img1: np.ndarray, pair_id: str) -> MatchResult:
        if not self._ready:
            self.load()
        torch = self.torch
        t0 = time.perf_counter()
        with torch.no_grad():
            f0 = self.extractor.extract(self._to_tensor(img0, torch, self.device))
            f1 = self.extractor.extract(self._to_tensor(img1, torch, self.device))
            out = self.matcher({"image0": f0, "image1": f1})
            m = out["matches"][0]                     # (M, 2)
            scores = out["scores"][0]                 # (M,)
            k0 = f0["keypoints"][0][m[:, 0]]
            k1 = f1["keypoints"][0][m[:, 1]]
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        conf = scores.clamp(0, 1).cpu().numpy().astype(np.float32)
        return MatchResult(
            kpts0=k0.cpu().numpy().astype(np.float32),
            kpts1=k1.cpu().numpy().astype(np.float32),
            confidence=conf,
            pair_id=pair_id,
            meta={
                "matcher": self.name,
                "code_commit": self.code_version,
                "weights_sha256": self.weights_sha256,
                "input_size": (int(img0.shape[0]), int(img0.shape[1])),
                "runtime_ms": ms,
                "confidence_source": "native",
                "max_keypoints": self.max_keypoints,
            },
        )
