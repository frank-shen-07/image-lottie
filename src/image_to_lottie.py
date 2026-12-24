"""Compatibility entry point. New clients can import image_lottie directly.

Running this file runs ``itl``, for example ``python src/image_to_lottie.py demo``.
"""

from image_lottie.cli import main
from image_lottie.scene.depth import guess_disparity, load_disparity
from image_lottie.exporters.lottie import animated, png_data_url, write_lottie
from image_lottie.motion.keyframes import select_keyframes
from image_lottie.scene.layers import despeckle, kmeans_1d_dp, make_layers, neighbours
from image_lottie.motion.camera import layer_motion
from image_lottie.motion.easing import EASE_IN_OUT, bezier_ease
from image_lottie.motion.spec import PRESETS, choose_motion, validate_motion
from image_lottie.scene.occlusion import (
    build_layers,
    dilate,
    erode,
    grow_labels,
    push_pull_fill,
    similarity_bound,
)

__all__ = [
    "EASE_IN_OUT",
    "PRESETS",
    "animated",
    "bezier_ease",
    "build_layers",
    "choose_motion",
    "despeckle",
    "dilate",
    "erode",
    "grow_labels",
    "guess_disparity",
    "kmeans_1d_dp",
    "layer_motion",
    "load_disparity",
    "main",
    "make_layers",
    "neighbours",
    "png_data_url",
    "push_pull_fill",
    "select_keyframes",
    "similarity_bound",
    "validate_motion",
    "write_lottie",
]
if __name__ == "__main__":
    raise SystemExit(main())
