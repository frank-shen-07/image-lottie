"""Check malformed documents and optional real-player rendering."""

import json

from image_lottie.validation import check_structure
from image_lottie.validation.player import inspect_animation

from .fixtures import SceneCase


class ValidationTests(SceneCase):
    def test_checker_rejects_corruption(self):
        self.assertTrue(check_structure({}))
        doc = self.compile(preset="swing").document
        layer = next(l for l in doc["layers"] if l["ks"]["p"]["a"])
        layer["ks"]["p"]["k"][1]["t"] = 0
        layer["refId"] = "absent"
        errors = check_structure(doc)
        self.assertTrue(any("times" in e for e in errors))
        self.assertTrue(any("refId" in e for e in errors))

    def test_optional_player(self):
        try:
            from rlottie_python import LottieAnimation
        except ImportError:
            self.skipTest("install the preview extra for rlottie")
        doc = self.compile(preset="swing").document
        player = LottieAnimation.from_data(json.dumps(doc))
        seen = []
        result = inspect_animation(
            doc, self.source, player=player, on_frame=lambda f, im: seen.append(f)
        )
        self.assertEqual(seen, list(range(30)))
        self.assertGreater(result.min_psnr, 25)
