"""Shared pictures, depth maps and masks for the tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from image_lottie import DepthMap, SavedMasks, Scene, compile_spec


class SceneCase(unittest.TestCase):
    """A 100 x 60 gradient picture with a 3-band disparity map (white = near at the
    bottom), and a mask folder with a 'box' part and an 'eye' inside it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.source = self.tmp / "scene.png"
        self.map = self.tmp / "map.png"
        y, x = np.mgrid[:60, :100]
        self.rgb = np.stack((2 * x, 3 * y, x + y), axis=2).astype("uint8")
        Image.fromarray(self.rgb).save(self.source)
        self.save_map((y // 20 * 100).astype("uint8"))
        self.masks = self.tmp / "masks"
        self.masks.mkdir()
        box = np.zeros((60, 100), bool)
        box[20:45, 30:70] = True
        eye = np.zeros((60, 100), bool)
        eye[28:34, 40:48] = True
        for name, m in (("box", box), ("eye", eye)):
            Image.fromarray(m.astype("uint8") * 255).save(self.masks / f"{name}.png")

    def save_map(self, values):
        Image.fromarray(values).save(self.map)

    def scene(self, **kw):
        kw.setdefault("depth", DepthMap(self.map))
        kw.setdefault("cutter", SavedMasks(self.masks))
        return Scene(self.source, **kw)

    def compile(self, spec, **kw):
        kw.setdefault("frames", 30)
        return compile_spec(self.scene(), spec, **kw)

    def assertPasses(self, result):
        c = result.check
        self.assertEqual(c["structure"], [], c)
        self.assertEqual((c["rest_error"], c["min_alpha"]), (0, 255), c)
        self.assertLess(c["loop_error"], 1e-6)
        self.assertTrue(c["passed"])
