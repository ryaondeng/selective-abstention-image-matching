"""tiny-RoMa 适配器（官方 `Parskatt/RoMa` 的 `tiny_roma_v1_outdoor`，官方权重，冻结）。

稠密匹配器：先得到稠密 warp + certainty，再按库默认的 `sample(num=5000)` 采样出稀疏匹配。
采样本身是随机的（multinomial），这里**用 pair_id 派生的种子固定**，保证同一对重复运行结果一致。
置信度 = certainty（sigmoid，∈[0,1]，native）。
"""
from __future__ import annotations

import hashlib
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from d2r.matchers.base import MatcherAdapter, MatchResult


def _seed_for(pair_id: str) -> int:
    return int.from_bytes(hashlib.sha256(pair_id.encode("utf-8")).digest()[:4], "big")


def _hub_sha(*patterns: str) -> str:
    import torch

    d = Path(torch.hub.get_dir()) / "checkpoints"
    h = hashlib.sha256()
    found = 0
    for pat in patterns:
        for p in sorted(d.glob(pat)):
            h.update(p.read_bytes())
            found += 1
    return h.hexdigest() if found else "unknown"


class TinyRoMa(MatcherAdapter):
    name = "tiny_roma"

    def __init__(self, device: str = "cuda", num_samples: int = 5000, **kwargs):
        super().__init__(device, **kwargs)
        self.num_samples = num_samples
        self._ready = False

    def load(self) -> None:
        import torch
        from romatch import tiny_roma_v1_outdoor

        self.torch = torch
        self.model = tiny_roma_v1_outdoor(device=self.device).eval()
        self.weights_sha256 = _hub_sha("tiny_roma*", "xfeat*")
        try:
            ver = metadata.version("romatch")
        except metadata.PackageNotFoundError:
            ver = "git"
        self.code_version = f"romatch=={ver}"
        self._ready = True

    def match(self, img0: np.ndarray, img1: np.ndarray, pair_id: str) -> MatchResult:
        if not self._ready:
            self.load()
        from PIL import Image

        torch = self.torch
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]
        torch.manual_seed(_seed_for(pair_id))
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(_seed_for(pair_id))
        t0 = time.perf_counter()
        with torch.no_grad():
            warp, cert = self.model.match(Image.fromarray(img0), Image.fromarray(img1))
            matches, c = self.model.sample(warp, cert, num=self.num_samples)
            k0, k1 = self.model.to_pixel_coordinates(matches, h0, w0, h1, w1)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return MatchResult(
            kpts0=k0.cpu().numpy().astype(np.float32),
            kpts1=k1.cpu().numpy().astype(np.float32),
            confidence=c.clamp(0, 1).cpu().numpy().astype(np.float32),
            pair_id=pair_id,
            meta={
                "matcher": self.name,
                "code_commit": self.code_version,
                "weights_sha256": self.weights_sha256,
                "input_size": (h0, w0),
                "runtime_ms": ms,
                "confidence_source": "native",
                "num_samples": self.num_samples,
            },
        )
