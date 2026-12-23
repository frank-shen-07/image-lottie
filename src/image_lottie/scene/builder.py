"""Reusable scene data and motion-dependent layer preparation."""

import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..motion.camera import layer_motion
from ..motion.spec import PRESETS, choose_motion, validate_motion
from .depth import guess_disparity, load_disparity
from .layers import make_layers
from .models import Animation, Scene
from .occlusion import build_layers


def prepare_scene(image: str | Path, *, disparity=None, depth=None, layers=5) -> Scene:
    """Read the image and quantise the map once for repeated animations."""
    if depth is not None and disparity is not None:
        raise ValueError("choose either depth or disparity")
    if not isinstance(layers, int) or layers < 1:
        raise ValueError("layers must be a positive integer")
    with Image.open(image) as source:
        rgb = np.asarray(source.convert("RGB"), np.float32) / 255.0
    h, w = rgb.shape[:2]
    if disparity is not None:
        disp = load_disparity(disparity, (w, h))
    elif depth is not None:
        disp = load_disparity(depth, (w, h), is_depth=True)
    else:
        disp = guess_disparity(h, w)
    labels, deltas = make_layers(disp, layers)
    return Scene(rgb, labels, deltas)


def animate_scene(
    scene: Scene, *, preset="float", frames=90, motion=None, timings=None
) -> Animation:
    """Apply a preset or a complete motion request, rebuilding only motion-dependent data."""
    start = time.perf_counter()
    h, w = scene.labels.shape
    if motion is None:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}")
        motion = choose_motion(scene.labels, preset, frames)
    request = validate_motion(motion, len(scene.deltas), w)
    d, s = layer_motion(request, scene.deltas, w, h)
    sampled = time.perf_counter()
    layers, margin, radii = build_layers(scene.rgb, scene.labels, scene.deltas, d, s)
    if 2 * margin >= min(h, w):
        raise ValueError("motion leaves no visible canvas; reduce parallax_px")
    if timings is not None:
        timings.update(motion=sampled - start, bands_and_fill=time.perf_counter() - sampled)
    return Animation(scene, request, layers, d, s, margin, radii)
