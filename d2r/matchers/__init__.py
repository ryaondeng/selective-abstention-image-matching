"""Matcher registry. Adapters are added here as they get implemented.

Recommended path per protocol section 3: wrap `image-matching-models`
(https://github.com/GrumpyZhou/image-matching-models) which already unifies
dozens of matchers behind one API -- we only need to convert its output to
MatchResult and record the required meta fields.
"""
from __future__ import annotations

from typing import Dict, Type

from .adapters.efficient_loftr_hf import EfficientLoFTR
from .adapters.lightglue_sp import LightGlueSuperPoint
from .adapters.minima_lightglue import MinimaLightGlue
from .adapters.tiny_roma import TinyRoMa
from .base import MatcherAdapter


class _PlaceholderAdapter(MatcherAdapter):
    def load(self) -> None:
        raise NotImplementedError(
            f"Adapter '{self.name}' not implemented yet. "
            "Implement d2r/matchers/adapters/<name>.py and register it here."
        )


REGISTRY: Dict[str, Type[MatcherAdapter]] = {
    # smoke set (protocol section 1.1) -- TODO: replace placeholders with real adapters
    "efficient_loftr": EfficientLoFTR,
    "lightglue_superpoint": LightGlueSuperPoint,
    "tiny_roma": TinyRoMa,
    "minima_lightglue": MinimaLightGlue,
}


def get_adapter(name: str, **kwargs) -> MatcherAdapter:
    if name not in REGISTRY:
        raise KeyError(f"unknown matcher '{name}'. registered: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)
