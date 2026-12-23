"""Format-independent scene data and sampled animation tracks."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scene:
    """RGB in [0,1], dense near-to-far pixel labels and corresponding disparities."""

    rgb: np.ndarray
    labels: np.ndarray
    deltas: np.ndarray


@dataclass(frozen=True)
class Animation:
    """Output-independent camera tracks and filled layer assets."""

    scene: Scene
    motion: dict
    layers: list[dict]
    offsets: np.ndarray  # (frames+1, layers, 2), in pixels
    scales: np.ndarray  # (frames+1, layers)
    margin: int
    radii: list[float]
