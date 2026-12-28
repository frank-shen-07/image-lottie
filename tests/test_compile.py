"""Compile specs end to end and check the guarantees on the documents."""

import json

import numpy as np

from image_lottie import Scene, compile_spec, default_spec
from image_lottie.check import value_at, world_matrices
from image_lottie.moves.camera import PATHS

from .fixtures import SceneCase

BOX = {"name": "box", "box": [30, 20, 70, 45]}
EYE = {"name": "eye", "box": [38, 26, 50, 36]}


def layer(doc, name):
    return next(lay for lay in doc["layers"] if lay["nm"] == name)


class CameraTests(SceneCase):
    def test_every_path_passes_and_closes(self):
        scene = self.scene()
        for path in PATHS:
            with self.subTest(path=path):
                result = compile_spec(scene, default_spec(path), frames=30)
                self.assertPasses(result)
                doc = result.document
                self.assertEqual((doc["w"], doc["h"], doc["op"]), (100, 60, 30))  # no crop
                for lay in doc["layers"]:  # every track is back at its frame-0 value at op
                    for key in "psro":
                        np.testing.assert_allclose(value_at(lay["ks"][key], 0), value_at(lay["ks"][key], 30))
                if path != "push_in":  # subject pinning: the subject layer's null never moves
                    subject = result.report["camera"]["subject_layer"]
                    self.assertEqual(layer(doc, f"depth {subject}")["ks"]["p"]["a"], 0)

    def test_frame_zero_is_identity_and_differs_from_mid_loop(self):
        """Identity reconstruction (frame 0) is tested apart from a displayed frame that moves."""
        doc = compile_spec(self.scene(), default_spec("swing"), frames=30).document
        m0 = world_matrices(doc, 0)
        for ind, m in m0.items():
            np.testing.assert_allclose(m[:2, :2], np.eye(2), atol=1e-12)
        m_mid = world_matrices(doc, 8)
        self.assertTrue(any(np.abs(m_mid[k] - m0[k]).max() > 0.1 for k in m0))

    def test_flat_depth_is_still(self):
        self.save_map(np.full((60, 100), 83, dtype="uint8"))
        with np.errstate(all="raise"):
            result = self.compile(default_spec("push_in"))
        self.assertPasses(result)
        self.assertEqual(result.report["camera"]["layers"], 1)
        self.assertTrue(all(p["a"] == 0 for lay in result.document["layers"] for p in lay["ks"].values()))
        json.dumps(result.document, allow_nan=False)

    def test_depth_map_direction_changes_the_layers(self):
        from image_lottie import DepthMap
        near = compile_spec(self.scene(), default_spec(), frames=30).document
        far = compile_spec(self.scene(depth=DepthMap(self.map, white="far")), default_spec(), frames=30).document
        # the nearest layer (drawn last) holds the bottom band with a disparity map, the top with a depth map
        top_of = lambda doc: value_at(layer(doc, "depth 0 image")["ks"]["p"], 0)[1]  # noqa: E731
        self.assertGreater(top_of(near), 30)
        self.assertLess(top_of(far), 10)


class PartTests(SceneCase):
    def test_each_rigid_move_on_a_part(self):
        scene = self.scene()
        for move in ({"type": "move", "dx": 4}, {"type": "turn", "deg": 8, "pivot": "bottom"},
                     {"type": "scale", "amount": -0.2}, {"type": "fade", "amount": 1.0, "cycles": 2}):
            with self.subTest(move=move["type"]):
                result = compile_spec(scene, {"parts": [BOX], "moves": [{"target": "box", **move}]}, frames=30)
                self.assertPasses(result)
                self.assertEqual(result.report["cut"][0]["pixels"], 1000)

    def test_nested_part_rides_with_its_container(self):
        result = self.compile({"parts": [BOX, EYE], "moves": [{"target": "box", "type": "turn", "deg": 10},
                                                              {"target": "eye", "type": "fade", "amount": 1}]})
        self.assertPasses(result)
        self.assertEqual(result.report["parts"]["eye"]["inside"], "box")
        doc = result.document
        by_ind = {lay["ind"]: lay for lay in doc["layers"]}
        self.assertEqual(by_ind[layer(doc, "eye")["parent"]]["nm"], "box")
        # the fading eye's image fades; the box's does not
        self.assertEqual(layer(doc, "eye image")["ks"]["o"]["a"], 1)
        self.assertEqual(layer(doc, "box image")["ks"]["o"], {"a": 0, "k": 100})

    def test_fading_container_fades_what_is_inside(self):
        doc = self.compile({"parts": [BOX, EYE], "moves": [{"target": "box", "type": "fade", "amount": 0.5},
                                                           {"target": "eye", "type": "move", "dx": 1}]}).document
        self.assertEqual(layer(doc, "eye image")["ks"]["o"]["a"], 1)

    def test_camera_and_part_moves_together(self):
        result = self.compile({"parts": [BOX], "moves": [{"target": "all", "type": "camera", "path": "float"},
                                                         {"target": "box", "type": "turn", "deg": 6}]})
        self.assertPasses(result)
        depth_layer = result.report["parts"]["box"]["depth_layer"]
        doc = result.document
        by_ind = {lay["ind"]: lay for lay in doc["layers"]}
        self.assertEqual(by_ind[layer(doc, "box")["parent"]]["nm"], f"depth {depth_layer}")

    def test_whole_picture_moves_zoom_only_as_needed(self):
        result = self.compile({"moves": [{"target": "all", "type": "turn", "deg": 3},
                                         {"target": "all", "type": "move", "dx": 2}]})
        self.assertPasses(result)
        s = layer(result.document, "all")["ks"]["s"]
        self.assertEqual(value_at(s, 0)[0], 100)
        self.assertGreater(result.report["zoom_max"], 1)

    def test_whatever_the_filler_paints_frame_zero_is_exact(self):
        """A filler that paints magenta: only hidden pixels may change, so the rest frame
        is still the picture, and the filler is asked only about the hole."""
        asked = []

        class Magenta:
            name = "magenta"

            def fill(self, rgb, known, hole):
                asked.append(int(hole.sum()))
                out = rgb.copy()
                out[...] = (1.0, 0.0, 1.0)
                return out

        from image_lottie import Scene, compile_spec
        scene = Scene(self.source, cutter=self.scene().cutter, depth=self.scene().depth, filler=Magenta())
        result = compile_spec(scene, {"parts": [BOX], "moves": [{"target": "all", "type": "camera"},
                                                                {"target": "box", "type": "move", "dx": 3}]},
                              frames=30)
        self.assertPasses(result)
        self.assertEqual(result.report["fill"], "magenta")
        self.assertTrue(asked and all(0 < n < 100 * 60 for n in asked))

    def test_blink_squashes_only_the_height_and_drops(self):
        result = self.compile({"parts": [BOX], "moves": [{"target": "box", "type": "blink", "amount": 0.9,
                                                          "drop": 4, "pivot": "bottom", "phase": 0.5}]})
        self.assertPasses(result)
        ks = layer(result.document, "box")["ks"]
        np.testing.assert_allclose(value_at(ks["s"], 15), [100, 10], atol=0.5)  # the peak, mid-loop
        np.testing.assert_allclose(value_at(ks["s"], 5), [100, 100])  # at rest outside the blink
        self.assertAlmostEqual(value_at(ks["p"], 15)[1] - value_at(ks["p"], 0)[1], 4, places=3)
        self.assertEqual(result.report["parts"]["box"]["pivot"][1], 45)  # the box's bottom edge

    def test_front_part_stays_still_above_and_unfilled(self):
        holes = []

        class Counting:
            name = "counting"

            def fill(self, rgb, known, hole):
                holes.append(int(hole.sum()))
                return rgb.copy()

        from image_lottie import Scene, compile_spec

        def run(front):
            holes.clear()
            scene = Scene(self.source, cutter=self.scene().cutter, depth=self.scene().depth, filler=Counting())
            eye = {**EYE, "front": True} if front else EYE
            moves = [{"target": "box", "type": "turn", "deg": 6}]
            if not front:
                moves.append({"target": "eye", "type": "move", "dx": 0.0})
            return compile_spec(scene, {"parts": [BOX, eye], "moves": moves}, frames=30), list(holes)

        nested, nested_holes = run(False)
        front, front_holes = run(True)
        self.assertPasses(front)
        self.assertEqual(nested.report["parts"]["eye"]["inside"], "box")
        eye = front.report["parts"]["eye"]
        self.assertEqual((eye["inside"], eye["front"], eye["still"]), (None, True, True))
        names = [lay["nm"] for lay in front.document["layers"]]  # top first
        self.assertLess(names.index("eye image"), names.index("box image"))
        self.assertEqual(layer(front.document, "eye")["ks"]["p"]["a"], 0)
        # the box's hole leaves out the eye it no longer owns, and nothing is filled under the eye
        self.assertEqual(len(front_holes), 1)
        self.assertLess(front_holes[0], nested_holes[0] - 30)

    def test_scene_reuse_cuts_once(self):
        cuts = []
        scene = self.scene()
        real = scene.cutter.cut
        scene.cutter.cut = lambda rgb, part: cuts.append(part["name"]) or real(rgb, part)
        for deg in (2, 5):
            compile_spec(scene, {"parts": [BOX], "moves": [{"target": "box", "type": "turn", "deg": deg}]},
                         frames=30, check=False)
        self.assertEqual(cuts, ["box"])

    def test_an_empty_cut_is_reported_not_fatal(self):
        from PIL import Image
        Image.new("L", (100, 60)).save(self.masks / "nothing.png")
        result = self.compile({"parts": [BOX, {"name": "nothing", "box": [0, 0, 5, 5]}],
                               "moves": [{"target": "box", "type": "move", "dx": 2},
                                         {"target": "nothing", "type": "move", "dx": 2}]})
        self.assertPasses(result)
        self.assertTrue(any("nothing" in n and "empty" in n for n in result.report["notes"]))


class ReportTests(SceneCase):
    def test_report_is_deterministic_and_has_no_timings(self):
        spec = {"parts": [BOX], "moves": [{"target": "box", "type": "turn"}]}
        first, second = self.compile(spec), self.compile(spec)
        self.assertNotIn("seconds", first.report)
        self.assertEqual(first.report, second.report)
        self.assertEqual(first.document, second.document)

    def test_frames_fps_and_tau(self):
        result = compile_spec(self.scene(), default_spec(), frames=31, fps=24, tau=1.0)
        self.assertEqual((result.document["op"], result.document["fr"]), (31, 24))
        self.assertAlmostEqual(result.report["spec"]["duration_s"], 31 / 24, places=3)
        for kw in ({"frames": 10}, {"fps": 0}, {"tau": -1}, {"tau": float("nan")}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                compile_spec(self.scene(), default_spec(), **kw)

    def test_picture_becomes_opaque_rgb(self):
        rgba = np.zeros((20, 30, 4), np.uint8)
        rgba[..., 0] = 200
        result = compile_spec(Scene(rgba), default_spec(), frames=30)
        self.assertPasses(result)


class RunTests(SceneCase):
    """save_run writes what itl writes, so Python callers need no command line."""

    SPEC = {"parts": [BOX], "moves": [{"target": "box", "type": "turn", "deg": 5}]}

    def test_run_folder_layout(self):
        from image_lottie import animate, run_folder
        folder = run_folder(self.tmp / "runs", "scene")
        self.assertEqual(run_folder(self.tmp / "runs", "scene").name, "scene-2")  # never reused
        result = animate(self.source, previous=self.SPEC, scene=self.scene(), frames=30, preview=64)
        paths = result.save_run(folder)
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["animation.json", "parts.png", "preview.gif", "report.json", "spec.json"])
        self.assertEqual(set(paths), {"animation", "spec", "report", "parts", "preview"})
        report = json.loads(paths["report"].read_text())
        self.assertEqual(report, json.loads(json.dumps(result.run_report())))
        self.assertTrue(report["check"]["passed"])
        self.assertNotIn("structure", report["check"])
        self.assertEqual(report["seconds"]["total"], result.seconds)
        self.assertNotIn("seconds", result.report)  # the compile report stays deterministic
        again = animate(self.source, previous=paths["spec"], scene=self.scene(), frames=30)
        self.assertEqual(again.spec, result.spec)  # the saved spec reads back as previous=

    def test_json_target_puts_the_rest_beside_it(self):
        out = self.tmp / "out" / "anim.json"
        paths = compile_spec(self.scene(), default_spec(), frames=30).save_run(out)
        self.assertEqual(sorted(p.name for p in out.parent.iterdir()),
                         ["anim.json", "anim.report.json", "anim.spec.json"])  # no parts, no preview asked
        self.assertEqual(paths["animation"], out)

    def test_preview_frames_and_on_frame_both_run(self):
        seen = []
        result = compile_spec(self.scene(), default_spec(), frames=30, preview=32,
                              on_frame=lambda f, im: seen.append(f))
        self.assertEqual(len(result.preview), len(seen))
        self.assertLessEqual(max(result.preview[0].size), 32)

    def test_fallback_notes_are_reported_only_when_parts_are_cut(self):
        from image_lottie import make_filler
        filler, note = make_filler("auto", self.tmp / "no-lama")
        self.assertIsNotNone(note)
        scene = self.scene(filler=filler)
        self.assertEqual(compile_spec(scene, self.SPEC, frames=30).report["notes"][0], note)
        self.assertNotIn(note, compile_spec(scene, default_spec(), frames=30).report["notes"])
