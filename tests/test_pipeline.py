"""Exercise scene preparation and round trips through the public API."""

import json

import numpy as np

from image_lottie import PRESETS, animate_scene, export_lottie, prepare_scene
from image_lottie.validation import check_structure
from image_lottie.validation.player import inspect_animation
from image_lottie.validation.reference import value_at

from .fixtures import SceneCase


class PipelineTests(SceneCase):
    def test_all_presets_roundtrip(self):
        scene = prepare_scene(self.source, disparity=self.map)
        self.assertEqual(len(scene.deltas), 3)
        original = scene.labels.copy()
        for preset in PRESETS:
            with self.subTest(preset=preset):
                animation = animate_scene(scene, preset=preset, frames=30)
                doc, stats = export_lottie(animation)
                self.assertEqual(doc, self.compile(preset=preset).document)
                self.assertEqual(len(stats), 3)
                self.assertEqual(check_structure(doc), [])
                metrics = inspect_animation(doc, self.source)
                self.assertEqual((metrics.rest_error, metrics.min_alpha), (0, 255))
                for layer in doc["layers"]:
                    for key in ("p", "s"):
                        p = layer["ks"][key]
                        np.testing.assert_allclose(value_at(p, 0), value_at(p, 30))
                if preset != "push_in":
                    np.testing.assert_allclose(
                        animation.offsets[:, animation.motion["subject_layer"]], 0
                    )
        np.testing.assert_array_equal(scene.labels, original)

    def test_flat_disparity_is_static(self):
        self.save_map(np.full((60, 100), 83, dtype="uint8"))
        with np.errstate(all="raise"):
            doc = self.compile(preset="push_in").document
        self.assertEqual(len(doc["layers"]), 1)
        self.assertEqual(doc["layers"][0]["ks"]["s"], {"a": 0, "k": [100, 100]})
        json.dumps(doc, allow_nan=False)

    def test_despeckle_removes_middle_layer(self):
        a = np.zeros((60, 100), dtype="uint8")
        a[30:] = 255
        a[12, 10] = 80
        self.save_map(a)
        scene = prepare_scene(self.source, disparity=self.map)
        np.testing.assert_array_equal(np.unique(scene.labels), [0, 1])
        np.testing.assert_allclose(scene.deltas, [1, 0])
        for p in PRESETS:
            self.assertEqual(len(self.compile(preset=p).document["layers"]), 2)

    def test_relative_map_direction(self):
        near = prepare_scene(self.source, disparity=self.map)
        far = prepare_scene(self.source, depth=self.map)
        np.testing.assert_array_equal(near.labels, 2 - far.labels)

    def test_invalid_inputs(self):
        for opts in (
            {"layers": 0},
            {"tau": -1},
            {"fps": 0},
            {"motion": {"parallax_px": float("nan")}},
            {"depth": self.map},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.compile(**opts)

    def test_report_is_deterministic(self):
        first, second = self.compile(preset="swing"), self.compile(preset="swing")
        self.assertNotIn("seconds", first.report)
        self.assertEqual(first.report, second.report)

    def test_motion_object_and_odd_swing(self):
        req = {"preset": "swing", "frames": 31, "parallax_px": 50, "subject_layer": 50}
        result = self.compile(motion=req)
        self.assertEqual(result.report["motion"]["subject_layer"], 1)
        self.assertEqual(result.report["motion"]["parallax_px"], 3)
        self.assertEqual(result.document["op"], 31)
        self.assertEqual(check_structure(result.document), [])
