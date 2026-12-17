"""Matcher adapter contract -- the single most important interface in this repo.

Per protocol (evaluation protocol specification §3): every matcher wrapper must convert its
native output into MatchResult. Evaluation code NEVER touches matcher internals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass
class MatchResult:
    """Unified output for ONE image pair (protocol section 3).

    Attributes
    ----------
    kpts0, kpts1 : (N, 2) float32
        Matched keypoint xy coordinates in the RESIZED image coordinate frame
        (resize rule: long edge 1024, see protocol section 4).
    confidence : (N,) float32
        Per-correspondence confidence clipped to [0, 1]. If the matcher has no
        native score, use a proxy (e.g. softmax of NN similarity) and mark
        meta["confidence_source"] = "proxy".
    pair_id : str
        Globally unique "{dataset}/{seq}/{pair}".
    meta : dict
        Must contain at least: matcher (str), code_commit (str),
        weights_sha256 (str), input_size (tuple), runtime_ms (float),
        confidence_source ("native" | "proxy").
    """

    kpts0: np.ndarray
    kpts1: np.ndarray
    confidence: np.ndarray
    pair_id: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "MatchResult":
        n = self.kpts0.shape[0]
        assert self.kpts0.shape == (n, 2), "kpts0 must be (N, 2)"
        assert self.kpts1.shape == (n, 2), "kpts1 must be (N, 2)"
        assert self.confidence.shape == (n,), "confidence must be (N,)"
        assert np.all((self.confidence >= 0) & (self.confidence <= 1)), "confidence must be in [0, 1]"
        assert self.pair_id, "pair_id must be non-empty"
        for key in ("matcher", "weights_sha256", "input_size", "confidence_source"):
            assert key in self.meta, f"meta missing required key: {key}"
        return self

    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            kpts0=self.kpts0.astype(np.float32),
            kpts1=self.kpts1.astype(np.float32),
            confidence=self.confidence.astype(np.float32),
            pair_id=self.pair_id,
            meta=np.array([self.meta], dtype=object),
        )


class MatcherAdapter:
    """Base class for all matcher wrappers. Subclass and implement load/match."""

    name: str = "abstract"

    def __init__(self, device: str = "cuda", **kwargs: Any) -> None:
        self.device = device
        self.kwargs = kwargs

    def load(self) -> None:
        """Load weights (download or from local path). Called once."""
        raise NotImplementedError

    def match(self, img0: np.ndarray, img1: np.ndarray, pair_id: str) -> MatchResult:
        """Run matching on one pair.

        Parameters
        ----------
        img0, img1 : (H, W, 3) uint8 RGB, ALREADY resized per protocol section 4.
        pair_id    : unique pair identifier.
        """
        raise NotImplementedError
