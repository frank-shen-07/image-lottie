"""Generate depth-aware 2D image animations."""

from .exporters.lottie import export_lottie
from .motion.spec import PRESETS
from .pipeline import Compilation, compile_image
from .scene import Animation, Scene, animate_scene, prepare_scene

__all__ = [
    "PRESETS",
    "Animation",
    "Compilation",
    "Scene",
    "animate_scene",
    "compile_image",
    "export_lottie",
    "prepare_scene",
]
