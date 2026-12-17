"""退化算子（protocol §8）。五类 × 三档，参数全部来自 `configs/degradation.yaml`。

## 四条硬规则

1. **只施加在 query（img0）上**，img1 与 GT 单应不变（protocol §4）。
2. **同种子逐像素可复现**，且**与调用顺序无关**：种子由 `(base_seed, pair_id)` 派生，
   不依赖迭代到第几个。否则"重跑一次"就会得到不同退化，实验无法复现。
3. **不修改入参**（返回新数组）。原地修改会让"img1 没被改"这个断言失效。
4. **输出恒为 uint8 / HxWx3 / [0,255]**，与输入同尺寸（低分辨率档也要放大回原尺寸）。

## 参数的科学性问题（**未解决，不要在论文里当成已验证**）

三档强度（噪声 σ=10/25/50、核长 9/17/31、JPEG q=50/30/10、缩尺 0.5/0.25/0.125）
取自 `evaluation protocol specification` §8，但**没有核对这些数值对应哪种真实航拍退化**
（高度、速度、曝光、压缩链路各是什么档）。这是文献问题，不是代码问题。
在写 Method 之前必须补一次文献依据，否则审稿人问"凭什么选这三档"会答不上来。
"""
from __future__ import annotations

import hashlib
import io
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image

DEFAULT_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "configs",
    "degradation.yaml",
)

KINDS = ("gaussian_noise", "motion_blur", "low_light", "jpeg", "low_resolution")


# --------------------------------------------------------------------------- #
# 种子派生：保证「同一对图像 → 同一份退化」，与处理顺序无关
# --------------------------------------------------------------------------- #
def rng_for(pair_id: str, base_seed: int, tag: str = "degrade") -> np.random.Generator:
    """由 (base_seed, pair_id, tag) 派生独立随机流。

    用 sha256 而不是 Python 内置 hash()：后者带进程级随机盐，
    换个进程就变，跨机器更不可能一致。
    """
    key = f"{base_seed}|{pair_id}|{tag}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    seed = int.from_bytes(digest[:8], "big", signed=False) % (2**32)
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# 单类算子：入参 img uint8 HxWx3，返回新数组
# --------------------------------------------------------------------------- #
def gaussian_noise(img: np.ndarray, sigma_norm: float, rng: np.random.Generator) -> np.ndarray:
    """高斯噪声。`sigma_norm` 是归一化到 [0,1] 的标准差。"""
    x = img.astype(np.float64) / 255.0
    x = x + rng.normal(0.0, sigma_norm, size=x.shape)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    """长度为 `length` 的线性运动模糊核（方向 `angle_deg`），归一化和为 1。"""
    length = int(length)
    if length % 2 == 0:
        length += 1  # 奇数边长，线才落在中心
    k = np.zeros((length, length), dtype=np.float64)
    c = (length - 1) / 2.0
    rad = np.deg2rad(float(angle_deg))
    dx, dy = c * np.cos(rad), c * np.sin(rad)
    cv2.line(
        k,
        (int(round(c - dx)), int(round(c - dy))),
        (int(round(c + dx)), int(round(c + dy))),
        1.0,
        thickness=1,
        lineType=cv2.LINE_AA,
    )
    s = k.sum()
    if s <= 0:  # 极端角度导致栅格化失败时退化为恒等核，宁可不变也不要崩
        return np.zeros((1, 1), dtype=np.float64) + 1.0
    return k / s


def motion_blur(img: np.ndarray, kernel_length: int, angle_deg: float) -> np.ndarray:
    """线性运动模糊。边界用 BORDER_REFLECT，避免黑边把"图像变暗"混进来。"""
    k = _motion_blur_kernel(kernel_length, angle_deg).astype(np.float32)
    out = cv2.filter2D(img, ddepth=-1, kernel=k, borderType=cv2.BORDER_REFLECT)
    return np.clip(out, 0, 255).astype(np.uint8)


def low_light(img: np.ndarray, gamma: float, gain: float = 1.0) -> np.ndarray:
    """低照度：`(x/255)^gamma * gain`。gamma > 1 压暗，暗部压得更狠。"""
    x = np.power(img.astype(np.float64) / 255.0, float(gamma)) * float(gain)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def jpeg_compress(img: np.ndarray, quality: int) -> np.ndarray:
    """真 JPEG 编码-解码，产生真实的 8×8 块效应（用公式模拟不出来的那种）。"""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality), subsampling=2)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def low_resolution(img: np.ndarray, scale: float) -> np.ndarray:
    """下采样再双线性放大回原尺寸（信息真实丢失，不是简单插值）。"""
    h, w = img.shape[:2]
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0, 255).astype(np.uint8)


def mixed(img: np.ndarray, ops: List[str], rng: np.random.Generator, cfg: Dict) -> np.ndarray:
    """随机串联 2–3 种退化，顺序随机。

    强度档也随机取（每类独立抽一档）——这是协议 §8 的"混合"定义。
    注意：这意味着 mixed 的强度不可控，做强度对照实验时**不要用 mixed**。
    """
    out = img
    for kind in ops:
        out = apply(out, kind, level=int(rng.integers(0, 3)), rng=rng, cfg=cfg)
    return out


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def load_config(path: Optional[str] = None) -> Dict:
    p = path or DEFAULT_CONFIG
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply(
    img: np.ndarray,
    kind: str,
    level: int,
    rng: np.random.Generator,
    cfg: Optional[Dict] = None,
    base_seed: int = 42,
) -> np.ndarray:
    """施加一类退化的一档。`level` ∈ {0,1,2}，对应 config 里的三档。

    入参 `img` 不会被修改（所有算子里都做了 `astype` 复制）。
    """
    cfg = cfg or load_config()
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"期望 uint8 HxWx3，实际 {img.dtype} {img.shape}")
    if kind not in KINDS:
        raise ValueError(f"未知退化类型 {kind!r}，可选 {KINDS}")
    if level not in (0, 1, 2):
        raise ValueError(f"level 必须是 0/1/2，实际 {level}")

    if kind == "gaussian_noise":
        return gaussian_noise(img, cfg["gaussian_noise"]["sigma"][level], rng)
    if kind == "motion_blur":
        length = cfg["motion_blur"]["kernel_length"][level]
        angle = float(rng.uniform(0.0, 180.0))
        return motion_blur(img, length, angle)
    if kind == "low_light":
        return low_light(img, cfg["low_light"]["gamma"][level])
    if kind == "jpeg":
        return jpeg_compress(img, cfg["jpeg"]["quality"][level])
    if kind == "low_resolution":
        return low_resolution(img, cfg["low_resolution"]["scale"][level])
    raise AssertionError("unreachable")


def apply_by_name(
    img: np.ndarray,
    spec: str,
    rng: np.random.Generator,
    cfg: Optional[Dict] = None,
) -> np.ndarray:
    """`spec` 形如 `"gaussian_noise:2"`、`"mixed"`。

    `mixed` 按 config 的 `n_ops` 随机抽 2–3 类，顺序随机。
    """
    cfg = cfg or load_config()
    spec = spec.strip()
    if spec == "mixed":
        n_ops = int(rng.integers(cfg["mixed"]["n_ops"][0], cfg["mixed"]["n_ops"][1] + 1))
        ops = list(rng.choice(list(KINDS), size=n_ops, replace=False))
        return mixed(img, ops, rng, cfg)
    if ":" in spec:
        kind, lv = spec.split(":", 1)
        return apply(img, kind.strip(), int(lv), rng, cfg)
    # 只给类名：默认中间档
    return apply(img, spec, 1, rng, cfg)
