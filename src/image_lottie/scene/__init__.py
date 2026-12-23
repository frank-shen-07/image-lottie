"""Prepare a static scene, then build one or more camera animations."""

from .builder import animate_scene, prepare_scene
from .models import Animation, Scene

__all__ = ["Animation", "Scene", "animate_scene", "prepare_scene"]
