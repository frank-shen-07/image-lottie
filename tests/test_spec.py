"""The spec checker, the registry-built schema and coordinate rescaling."""

import json
import unittest

from image_lottie import MOVES, SpecError, default_spec, normalise, schema
from image_lottie.moves import Choice, Num, curve
from image_lottie.spec import rescale
from image_lottie.writer import system_text

BOX = {"name": "box", "box": [30, 20, 70, 45]}


class NormaliseTests(unittest.TestCase):
    def test_defaults_fill_in(self):
        clean, notes = normalise({"parts": [BOX], "moves": [{"target": "box", "type": "turn"}]}, 100, 60)
        self.assertEqual(notes, [])
        self.assertEqual(clean["moves"][0], {"target": "box", "type": "turn", "deg": 3.0, "pivot": "centre",
                                             "shape": "sine", "cycles": 1, "phase": 0.0})
        self.assertEqual(clean["duration_s"], 3.0)

    def test_everything_out_of_range_is_clamped_and_noted(self):
        clean, notes = normalise({"duration_s": 99, "parts": [BOX, {"name": "box"}, {"box": [1, 2, 3, 4]}],
                                  "moves": [{"target": "box", "type": "move", "dx": 900, "wobble": 1},
                                            {"target": "ghost", "type": "move"},
                                            {"target": "all", "type": "fade"},
                                            {"target": "box", "type": "camera"},
                                            {"type": "warp"},
                                            {"target": "all", "type": "camera", "parallax_px": 500, "layers": 3},
                                            {"target": "all", "type": "camera"},
                                            {"target": "box", "type": "turn", "pivot": "elbow", "cycles": "two"}],
                                  "extra": 1}, 100, 60)
        self.assertEqual(clean["duration_s"], 10)
        move = clean["moves"][0]
        self.assertEqual(move["dx"], 4.8)  # 8% of the short side
        camera = clean["moves"][1]
        self.assertEqual((camera["parallax_px"], camera["layers"]), (3.0, 3))  # 3% of the width
        turn = clean["moves"][2]
        self.assertEqual((turn["pivot"], turn["cycles"]), ("centre", 1))
        self.assertEqual(len(clean["moves"]), 3)
        text = "\n".join(notes)
        for fragment in ("duration_s: 99 -> 10", "name 'box' is taken", "a part needs a name",
                         "no field 'wobble'", "no part named 'ghost'", "fade cannot target the whole",
                         "camera cannot target a part", "unknown move 'warp'", "only one camera",
                         "'elbow' is not one of", "'two' is not a number", "unknown field 'extra'"):
            self.assertIn(fragment, text)

    def test_parts_are_clamped_to_the_picture(self):
        clean, _ = normalise({"parts": [{"name": "p", "box": [90, 50, -5, 80], "points": [[200, -3]]}],
                              "moves": [{"target": "p", "type": "move"}]}, 100, 60)
        self.assertEqual(clean["parts"][0], {"name": "p", "box": [0, 50, 90, 60], "points": [[99, 0]]})

    def test_cut_options(self):
        clean, notes = normalise({"parts": [{"name": "hair", "box": [0, 0, 50, 50], "points": [[10, 10]],
                                             "exclude": [[20, 20], "bad"], "cut": "largest"},
                                            {"name": "p", "box": [0, 0, 9, 9], "cut": "biggest"}],
                                  "moves": [{"target": "hair", "type": "turn"}, {"target": "p", "type": "turn"}]},
                                 100, 60)
        self.assertEqual(clean["parts"][0]["exclude"], [[20, 20]])
        self.assertEqual(clean["parts"][0]["cut"], "largest")
        self.assertNotIn("cut", clean["parts"][1])  # best is the default and left out
        self.assertIn("cut 'biggest' is not one of best, largest, each", "\n".join(notes))
        self.assertEqual(rescale(clean, 2)["parts"][0]["exclude"], [[40, 40]])

    def test_unused_parts_are_dropped(self):
        clean, notes = normalise({"parts": [BOX], "moves": [{"target": "all", "type": "camera"}]}, 100, 60)
        self.assertEqual(clean["parts"], [])
        self.assertIn("no move targets it", notes[0])

    def test_front_parts_are_kept_without_a_move(self):
        clean, notes = normalise({"parts": [BOX, {"name": "hood", "box": [0, 0, 20, 20], "front": True},
                                            {"name": "odd", "box": [0, 0, 9, 9], "front": "yes"}],
                                  "moves": [{"target": "box", "type": "turn"}]}, 100, 60)
        self.assertEqual([p["name"] for p in clean["parts"]], ["box", "hood"])
        self.assertIs(clean["parts"][1]["front"], True)
        self.assertNotIn("front", clean["parts"][0])  # false is the default and left out
        text = "\n".join(notes)
        self.assertIn("odd: front must be true or false", text)
        self.assertIn("part odd: no move targets it", text)
        self.assertIn("front", schema()["properties"]["parts"]["items"]["properties"])

    def test_blink_drop_is_capped_and_rescaled(self):
        clean, notes = normalise({"parts": [BOX], "moves": [{"target": "box", "type": "blink", "drop": 50}]},
                                 100, 60)
        self.assertEqual(clean["moves"][0]["drop"], 9.0)  # 15% of the short side
        self.assertIn("drop: 50 -> 9.0", "\n".join(notes))
        self.assertEqual(rescale(clean, 2)["moves"][0]["drop"], 18.0)

    def test_nothing_to_compile(self):
        for spec in ([], {"moves": "x"}, {"moves": [{"type": "warp"}]}, {"parts": 3, "moves": []}):
            with self.subTest(spec=spec), self.assertRaises(SpecError):
                normalise(spec, 100, 60)

    def test_default_spec_is_a_camera(self):
        clean, notes = normalise(default_spec("push_in"), 100, 60)
        self.assertEqual((clean["moves"][0]["type"], clean["moves"][0]["path"], notes), ("camera", "push_in", []))


class CurveTests(unittest.TestCase):
    def test_every_curve_rests_at_both_ends(self):
        for shape in ("sine", "pulse"):
            for phase in (0.0, 0.3, 0.75):
                u = curve({"shape": shape, "cycles": 3, "phase": phase}, 47)
                with self.subTest(shape=shape, phase=phase):
                    self.assertEqual((u[0], u[-1]), (0.0, 0.0))
                    self.assertAlmostEqual(float(abs(u).max()), 1.0)


class RegistryTests(unittest.TestCase):
    def test_schema_and_instructions_come_from_the_registry(self):
        s = schema()
        variants = s["properties"]["moves"]["items"]["anyOf"]
        self.assertEqual([v["properties"]["type"]["const"] for v in variants], list(MOVES))
        text = system_text()
        for name, move in MOVES.items():
            self.assertIn(f"- {name} [", text)
            variant = next(v for v in variants if v["properties"]["type"]["const"] == name)
            self.assertEqual(set(variant["properties"]) - {"type", "target"}, set(move.params))

    def test_schema_is_strict(self):
        def walk(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    self.assertIs(node.get("additionalProperties"), False)
                for key in ("minimum", "maximum", "minLength"):
                    self.assertNotIn(key, node)  # not supported by structured outputs
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
        walk(schema())
        json.dumps(schema())

    def test_every_move_rests_at_both_ends(self):
        """The loop guarantee for any registered move, at its defaults and at its limits."""
        import numpy as np
        for name, move in MOVES.items():
            if move.layered:  # the camera's layer motion is checked by the compile tests
                continue
            for pick in ("default", "high", "low"):
                raw = {k: (getattr(p, pick) if isinstance(p, Num) and pick != "default" else p.default)
                       for k, p in move.params.items()}
                raw["cycles"], raw["phase"] = (3, 0.4) if "cycles" in raw else (None, None)
                spec = {"parts": [BOX], "moves": [{"target": "box", "type": name,
                                                   **{k: v for k, v in raw.items() if v is not None}}]}
                params = normalise(spec, 100, 60)[0]["moves"][0]
                t = move.tracks(params, 40)
                with self.subTest(move=name, pick=pick):
                    for track, rest in ((t.offset, 0), (t.rotation, 0), (t.scale, 1), (t.opacity, 1)):
                        np.testing.assert_allclose(np.asarray(track)[[0, -1]], rest, atol=1e-12)

    def test_every_param_is_declared_once(self):
        for move in MOVES.values():
            for key, p in move.params.items():
                self.assertIsInstance(p, (Num, Choice), f"{move.name}.{key}")


class RescaleTests(unittest.TestCase):
    def test_pixels_scale_and_nothing_else(self):
        spec = {"duration_s": 4, "parts": [{"name": "p", "box": [10, 20, 30, 40], "points": [[15, 25]]}],
                "moves": [{"target": "p", "type": "move", "dx": 10, "dy": -4, "cycles": 2},
                          {"target": "p", "type": "turn", "deg": 5},
                          {"target": "all", "type": "camera", "parallax_px": 6, "layers": 4},
                          {"target": "all", "type": "camera", "parallax_px": None}]}
        out = rescale(spec, 2)
        self.assertEqual(out["parts"][0], {"name": "p", "box": [20, 40, 60, 80], "points": [[30, 50]]})
        self.assertEqual((out["moves"][0]["dx"], out["moves"][0]["dy"], out["moves"][0]["cycles"]), (20, -8, 2))
        self.assertEqual(out["moves"][1]["deg"], 5)
        self.assertEqual((out["moves"][2]["parallax_px"], out["moves"][2]["layers"]), (12, 4))
        self.assertIsNone(out["moves"][3]["parallax_px"])
        self.assertEqual(out["duration_s"], 4)
        self.assertEqual(spec["parts"][0]["box"], [10, 20, 30, 40])  # the input is untouched
