"""EfficientLoFTR 适配器：Hugging Face `transformers` 的官方移植（`zju-community/efficientloftr`，作者团队发布）。

选用 transformers 而不是 `zju3dv/efficientloftr` 原仓库：原仓库权重放在 Google Drive、需克隆源码，
服务器上常下不下来；HF 版 `pip` 即装、权重走 HF Hub 且可固定 revision。
**这是协议层面的实现选择**（规约 §3 写的是"官方推理代码"），已记入 `experiment record`，需用户确认。

- 输入：协议 §4 的长边 1024 图；该模型要求边长为 32 的倍数，故内部把两图缩放到最近的 32 倍数，
  再把点坐标按比例映回 1024 帧（偏差 ≤ 约 1.5%，与匹配器无关地写入 meta）。
- 置信度 = 模型 `matching_scores`（native，∈[0,1]）。
"""
from __future__ import annotations

import hashlib
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from d2r.matchers.base import MatcherAdapter, MatchResult

REPO = "zju-community/efficientloftr"
REVISION = "face1a79050ffa3e9da28720d1cf93aaf2e8f421"  # 固定提交，保证权重可复现
FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def _ensure_weights(dest: Path) -> Path:
    """直接按固定 revision 下载到本地目录（不用 hf_hub_download：旧版 hub 客户端在新重定向下报错）。"""
    import urllib.request

    dest.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        p = dest / f
        if not p.is_file() or p.stat().st_size == 0:
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{f}"
            tmp = p.with_suffix(p.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(p)
    return dest


def _round32(x: int) -> int:
    return max(32, int(round(x / 32.0)) * 32)


class EfficientLoFTR(MatcherAdapter):
    name = "efficient_loftr"

    def __init__(self, device: str = "cuda", weights_dir: str = "", threshold: float = 0.0, **kwargs):
        super().__init__(device, **kwargs)
        self.weights_dir = Path(weights_dir) if weights_dir else Path.home() / ".cache" / "d2r_weights" / "efficientloftr"
        self.threshold = threshold
        self._ready = False

    def load(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForKeypointMatching

        self.torch = torch
        wdir = _ensure_weights(self.weights_dir)
        self.processor = AutoImageProcessor.from_pretrained(str(wdir))
        self.model = AutoModelForKeypointMatching.from_pretrained(str(wdir)).eval().to(self.device)
        h = hashlib.sha256()
        with open(wdir / "model.safetensors", "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.weights_sha256 = h.hexdigest()
        self.code_version = f"transformers=={metadata.version('transformers')}@{REVISION[:12]}"
        self._ready = True

    def match(self, img0: np.ndarray, img1: np.ndarray, pair_id: str) -> MatchResult:
        if not self._ready:
            self.load()
        from PIL import Image

        torch = self.torch
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]
        size = {"height": _round32(h0), "width": _round32(w0)}
        t0 = time.perf_counter()
        pil = [Image.fromarray(img0), Image.fromarray(img1)]
        inputs = self.processor(pil, size=size, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        res = self.processor.post_process_keypoint_matching(
            out, [[(h0, w0), (h1, w1)]], threshold=self.threshold
        )[0]
        ms = (time.perf_counter() - t0) * 1000.0
        conf = res["matching_scores"].clamp(0, 1).cpu().numpy().astype(np.float32)
        return MatchResult(
            kpts0=res["keypoints0"].cpu().numpy().astype(np.float32),
            kpts1=res["keypoints1"].cpu().numpy().astype(np.float32),
            confidence=conf,
            pair_id=pair_id,
            meta={
                "matcher": self.name,
                "code_commit": self.code_version,
                "weights_sha256": self.weights_sha256,
                "input_size": (h0, w0),
                "runtime_ms": ms,
                "confidence_source": "native",
                "internal_size": (size["height"], size["width"]),
                "implementation": "transformers",
            },
        )
