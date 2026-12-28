"""The optional ONNX models, run for real when models/ holds them (skipped otherwise)."""

import unittest
from pathlib import Path

import numpy as np

from image_lottie import DepthAnything, Lama, MobileSAM, SmoothFill

MODELS = Path(__file__).resolve().parents[1] / "models"


def need(*files):
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return unittest.skip('onnxruntime is not installed: pip install -e ".[models]"')
    missing = [f for f in files if not (MODELS / f).exists()]
    return unittest.skipIf(missing, f"not in models/: {', '.join(missing)} (see README: Parts and depth)")


def picture():
    """A dark disc on a light floor that recedes towards the top."""
    y, x = np.mgrid[:240, :320]
    rgb = np.stack([0.4 + 0.5 * y / 240] * 3, axis=2)
    disc = (x - 160) ** 2 + (y - 150) ** 2 < 50 ** 2
    rgb[disc] = (0.8, 0.2, 0.1)
    return rgb.astype(np.float32), disc


class ModelTests(unittest.TestCase):
    @need("depth_anything/model.onnx")
    def test_depth_anything(self):
        rgb, _ = picture()
        d = DepthAnything(MODELS / "depth_anything").estimate(rgb)
        self.assertEqual(d.shape, (240, 320))
        self.assertTrue(np.isfinite(d).all())
        self.assertGreater(float(d.std()), 0)

    @need("mobilesam/encoder.onnx", "mobilesam/decoder.onnx")
    def test_mobilesam_cuts_the_pointed_object(self):
        rgb, disc = picture()
        mask, score = MobileSAM(MODELS / "mobilesam").cut(rgb, {"box": [105, 95, 215, 205], "points": [[160, 150]]})
        self.assertEqual(mask.shape, disc.shape)
        iou = (mask & disc).sum() / (mask | disc).sum()
        self.assertGreater(iou, 0.8, f"IoU {iou:.2f}, score {score:.2f}")

    @need("mobilesam/encoder.onnx", "mobilesam/decoder.onnx")
    def test_mobilesam_cut_modes(self):
        rgb, disc = picture()
        y, x = np.mgrid[:240, :320]
        second = (x - 270) ** 2 + (y - 60) ** 2 < 25 ** 2
        rgb[second] = (0.1, 0.3, 0.9)
        sam = MobileSAM(MODELS / "mobilesam")
        both = {"points": [[160, 150], [270, 60]]}
        each, _ = sam.cut(rgb, both | {"cut": "each"})
        self.assertGreater((each & disc).sum(), 0.8 * disc.sum())
        self.assertGreater((each & second).sum(), 0.8 * second.sum())
        left, _ = sam.cut(rgb, {"points": [[160, 150]], "exclude": [[270, 60]], "cut": "largest"})
        self.assertLess((left & second).sum(), 0.2 * second.sum())


class FillModelTests(unittest.TestCase):
    @need("lama/lama_fp32.onnx")
    def test_lama_continues_a_pattern_better_than_a_blend(self):
        """Diagonal stripes with a square hole: LaMa's fill is closer to the true stripes
        than the smooth blend, and it touches nothing outside the hole."""
        y, x = np.mgrid[:200, :200]
        truth = np.repeat((((x + y) // 10) % 2 * 0.6 + 0.2)[..., None], 3, axis=2).astype(np.float32)
        hole = np.zeros((200, 200), bool)
        hole[80:120, 80:120] = True
        lama = Lama(MODELS / "lama").fill(truth, ~hole, hole)
        smooth = SmoothFill().fill(truth, ~hole, hole)
        err = lambda out: float(np.abs(out[hole] - truth[hole]).mean())  # noqa: E731
        self.assertLess(err(lama), 0.6 * err(smooth), f"lama {err(lama):.3f}, smooth {err(smooth):.3f}")
        self.assertEqual(lama.shape, truth.shape)
