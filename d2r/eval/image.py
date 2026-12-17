"""图像读取与预处理（protocol §4）。

只做两件事，但都必须严格：
1. **长边缩放到 1024**（保持长宽比，双线性）——所有匹配器同一输入，否则对比不公；
2. 统一成 RGB uint8 `(H, W, 3)`。

直接从 zip 读，不解压 1.2 GB，也不往磁盘写中间文件。
"""
from __future__ import annotations

import io
import zipfile
from typing import Tuple

import numpy as np
from PIL import Image

DEFAULT_LONG_EDGE = 1024  # protocol §4, LOCKED


def read_image(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    """从 zip 内读一张图，返回 RGB uint8 (H, W, 3)。"""
    with zf.open(name) as f:
        img = Image.open(io.BytesIO(f.read()))
        img = img.convert("RGB")
        return np.asarray(img, dtype=np.uint8)


def resize_long_edge(
    img: np.ndarray, long_edge: int = DEFAULT_LONG_EDGE
) -> Tuple[np.ndarray, float]:
    """长边缩放到 `long_edge`，返回 (缩放后图像, 实际缩放因子)。

    缩放因子 = long_edge / 原长边。**两张图必须各自用同一规则缩放**；
    HPatches 同序列内两图同尺寸，故缩放比一致；H 需按 S·H·S⁻¹ 换算（S=diag(s,s,1)），
    见 `d2r/data/hpatches.rescale_homography_general`。
    """
    h, w = img.shape[:2]
    scale = float(long_edge) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if (new_h, new_w) == (h, w):
        return img, 1.0
    out = np.asarray(
        Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8
    )
    return out, scale
