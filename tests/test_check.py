"""The independent checker: it refuses what it cannot draw, and its renderer agrees with
hand-computed transforms (not with the engine's own maths)."""

import base64
import io
import json
import unittest

import numpy as np
from PIL import Image

from image_lottie import check_structure, default_spec, inspect
from image_lottie.check import decode_images, render

from .fixtures import SceneCase


def png(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def static(v):
    return {"a": 0, "k": v}


def hand_doc(rotation_keys):
    """A 3 x 1 red bar hanging from a null that turns about (10, 10)."""
    bar = np.zeros((1, 3, 4), np.uint8)
    bar[..., 0], bar[..., 3] = 255, 255
    ks_null = {"a": static([10, 10]), "p": static([10, 10]), "s": static([100, 100]),
               "r": rotation_keys, "o": static(100)}
    ks_img = {"a": static([0, 0]), "p": static([10, 10]), "s": static([100, 100]), "r": static(0),
              "o": static(100)}
    common = {"ddd": 0, "sr": 1, "ao": 0, "ip": 0, "op": 4, "st": 0, "bm": 0}
    return {"v": "5.7.0", "fr": 4, "ip": 0, "op": 4, "w": 21, "h": 21, "ddd": 0,
            "assets": [{"id": "bar", "w": 3, "h": 1, "u": "", "p": png(bar), "e": 1}],
            "layers": [{**common, "ind": 2, "ty": 2, "nm": "bar", "refId": "bar", "ks": ks_img, "parent": 1},
                       {**common, "ind": 1, "ty": 3, "nm": "turn", "ks": ks_null}]}


class RendererTests(unittest.TestCase):
    def test_parented_rotation_by_hand(self):
        """At frame 2 the null has turned 90 degrees clockwise about (10, 10), so the bar
        that ran right from (10, 10) now runs down from it."""
        keys = {"a": 1, "k": [{"t": 0, "s": [0], "o": {"x": [0], "y": [0]}, "i": {"x": [1], "y": [1]}},
                              {"t": 2, "s": [90], "o": {"x": [0], "y": [0]}, "i": {"x": [1], "y": [1]}},
                              {"t": 4, "s": [0]}]}
        doc = hand_doc(keys)
        self.assertEqual(check_structure(doc), [])
        images = decode_images(doc)
        a0 = np.asarray(render(doc, images, 0))[..., 3]
        a2 = np.asarray(render(doc, images, 2))[..., 3]
        self.assertEqual([tuple(p) for p in np.argwhere(a0 == 255)], [(10, 10), (10, 11), (10, 12)])
        self.assertEqual([tuple(p) for p in np.argwhere(a2 == 255)], [(10, 9), (11, 9), (12, 9)])

    def test_uneven_scale_by_hand(self):
        """Scale [200, 100] about (10, 10) doubles the bar's length and keeps its height:
        cols 10-15 on row 10, fully opaque away from its two filtered ends."""
        doc = hand_doc(static(0))
        doc["layers"][1]["ks"]["s"] = static([200, 100])
        alpha = np.asarray(render(doc, decode_images(doc), 0))[..., 3]
        rows, cols = np.nonzero(alpha)
        self.assertEqual((set(rows.tolist()), cols.min(), cols.max()), ({10}, 10, 15))
        self.assertTrue((alpha[10, 11:15] == 255).all())

    def test_opacity_halves_alpha(self):
        doc = hand_doc(static(0))
        doc["layers"][0]["ks"]["o"] = static(50)
        alpha = np.asarray(render(doc, decode_images(doc), 0))[..., 3]
        self.assertEqual(int(alpha.max()), 128)


class StructureTests(SceneCase):
    def doc(self):
        return self.compile({"parts": [{"name": "box", "box": [30, 20, 70, 45]}],
                             "moves": [{"target": "box", "type": "turn"}]}).document

    def test_valid_document(self):
        self.assertEqual(check_structure(self.doc()), [])

    def test_unsupported_features_are_errors_not_ignored(self):
        cases = {
            "matte": lambda d: d["layers"][0].update(tt=1),
            "mask": lambda d: d["layers"][0].update(hasMask=True, masksProperties=[]),
            "effect": lambda d: d["layers"][0].update(ef=[]),
            "skew": lambda d: d["layers"][0]["ks"].update(sk=static(5)),
            "hold key": lambda d: next(lay for lay in d["layers"] if lay["ks"]["r"]["a"])["ks"]["r"]["k"][0].update(h=1),
            "3d": lambda d: d["layers"][0].update(ddd=1),
            "shape layer": lambda d: d["layers"][0].update(ty=4),
            "blend": lambda d: d["layers"][0].update(bm=3),
            "expression": lambda d: d["layers"][0]["ks"]["p"].update(x="time"),
        }
        for name, corrupt in cases.items():
            doc = self.doc()
            corrupt(doc)
            with self.subTest(name=name):
                self.assertTrue(check_structure(doc))

    def test_broken_references(self):
        doc = self.doc()
        doc["layers"][0]["parent"] = 999
        doc["layers"][-1]["refId"] = "absent"
        errors = " ".join(check_structure(doc))
        self.assertIn("unknown parent", errors)
        doc = self.doc()
        a, b = doc["layers"][0], doc["layers"][1]
        a["parent"], b["parent"] = b["ind"], a["ind"]
        self.assertIn("parent cycle", " ".join(check_structure(doc)))
        self.assertTrue(check_structure({}))

    def test_bad_keyframe_times(self):
        doc = self.doc()
        key = next(lay for lay in doc["layers"] if lay["ks"]["r"]["a"])["ks"]["r"]["k"]
        key[1]["t"] = 0
        self.assertTrue(any("times" in e for e in check_structure(doc)))

    def test_inspect_catches_a_wrong_rest_frame_and_a_hole(self):
        doc = self.doc()
        source = self.rgb.copy()
        source[0, 0] = (source[0, 0] + 9) % 255
        self.assertFalse(inspect(doc, source)["passed"])
        holed = self.compile(default_spec()).document
        holed["layers"] = [lay for lay in holed["layers"] if lay["nm"] != "depth 2 image"]
        result = inspect(holed, self.rgb)
        self.assertLess(result["min_alpha"], 255)
        self.assertFalse(result["passed"])


class PlayerTests(SceneCase):
    def test_rlottie_agrees_with_the_reference(self):
        try:
            from rlottie_python import LottieAnimation
        except ImportError:
            self.skipTest('install the preview extra for rlottie: pip install -e ".[preview]"')
        doc = self.compile({"parts": [{"name": "box", "box": [30, 20, 70, 45]}],
                            "moves": [{"target": "all", "type": "camera", "path": "swing"},
                                      {"target": "box", "type": "turn", "deg": 6}]}).document
        seen = []
        result = inspect(doc, self.rgb, player=LottieAnimation.from_data(json.dumps(doc)),
                         on_frame=lambda f, im: seen.append(f))
        self.assertEqual(seen, list(range(30)))
        self.assertGreater(result["player_psnr_min"], 25)
