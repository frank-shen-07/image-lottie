"""Shared image and disparity fixtures for pipeline and command tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from image_lottie import compile_image


class SceneCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.source = self.tmp / "scene.png"
        self.map = self.tmp / "map.png"
        y, x = np.mgrid[:60, :100]
        rgb = np.stack((2 * x, 3 * y, x + y), axis=2).astype("uint8")
        Image.fromarray(rgb).save(self.source)
        self.save_map((y // 20 * 100).astype("uint8"))

    def save_map(self, values):
        Image.fromarray(values).save(self.map)

    def compile(self, **kwargs):
        return compile_image(self.source, disparity=self.map, frames=30, **kwargs)
