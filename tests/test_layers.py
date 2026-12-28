"""Depth quantisation, depth sources and fills against small known cases."""

import unittest

import numpy as np

from image_lottie import DepthMap, RowGuess, Scene
from image_lottie.depth import nearness
from image_lottie.layers import box_blur, drop_slivers, grow_nearer, kmeans_1d_dp, make_layers, smooth_fill
from image_lottie.parts import ColourFill, SavedMasks, cut_parts, fill_holes, snap_to_colour

from .fixtures import SceneCase


class QuantiseTests(unittest.TestCase):
    def test_kmeans_weights(self):
        ends, centres = kmeans_1d_dp(np.array([0.0, 1.0, 9.0, 10.0]), np.array([1, 3, 1, 3]), 2)
        self.assertEqual(ends, [2, 4])
        np.testing.assert_allclose(centres, [0.75, 9.75])

    def test_uneven_histogram_is_weighted_by_pixel_count(self):
        """Four occupied bins, one holding almost every pixel. The two-layer split is
        {0, b} | {c, 1}, and the far layer's centre sits next to the heavy bin b, as a
        pixel-weighted mean; an unweighted mean of the bins would be b / 2."""
        b, c = 77 / 255, 179 / 255
        disp = np.full((40, 40), b)
        disp[0, :10], disp[0, 10:20], disp[0, 20:30] = 0.0, c, 1.0
        labels, deltas = make_layers(disp, 2)
        heavy = 40 * 40 - 30
        self.assertAlmostEqual(deltas[1], heavy * b / (heavy + 10), places=6)
        self.assertAlmostEqual(deltas[0], (10 * c + 10 * 1.0) / 20, places=6)
        self.assertEqual(int((labels == 0).sum()), 20)

    def test_labels_dense_and_nearest_first(self):
        disp = np.zeros((60, 100))
        disp[30:] = 1.0
        disp[12, 10] = 0.3  # a speck that despeckling removes
        labels, deltas = make_layers(disp, 3)
        np.testing.assert_array_equal(np.unique(labels), [0, 1])
        np.testing.assert_allclose(deltas, [1, 0])
        self.assertTrue((labels[30:] == 0).all())


    def test_thin_outline_layers_are_absorbed(self):
        """A 2 px ring of middle depth round a near disc goes to its neighbours; the disc
        and the background keep their pixels."""
        y, x = np.mgrid[:80, :80]
        r = np.hypot(x - 40, y - 40)
        labels = np.where(r < 20, 0, np.where(r < 22, 1, 2))
        out = drop_slivers(labels, 3)
        self.assertFalse((out == 1).any())
        np.testing.assert_array_equal(out[r < 18], 0)
        np.testing.assert_array_equal(out[r > 24], 2)
        np.testing.assert_array_equal(drop_slivers(labels, 0), labels)


class CutTests(SceneCase):
    def test_colour_cut_leaves_out_excluded_areas(self):
        rgb = np.zeros((20, 40, 3), np.float32)
        rgb[:, 20:] = 0.05  # two halves of nearly the same colour join into one fill
        part = {"name": "p", "box": [0, 0, 40, 20], "points": [[5, 5]]}
        self.assertEqual(int(ColourFill().cut(rgb, part)[0].sum()), 800)
        right = ColourFill(tol=0.01).cut(rgb, part | {"exclude": [[30, 5]]})[0]
        self.assertEqual(int(right.sum()), 400)
        self.assertFalse(right[:, 20:].any())

    def test_box_is_a_guide_not_a_wall(self):
        """The saved 'box' mask covers x 30-70, y 20-45. A box 5 px short of it on each side
        keeps all of it (within the room); a tiny box drops most of it and says so."""
        rgb = self.rgb.astype(np.float32) / 255
        notes = []
        roomy = cut_parts(rgb, [{"name": "box", "box": [35, 25, 65, 40]}], SavedMasks(self.masks), notes)
        self.assertEqual((roomy["box"].area, notes), (1000, []))
        tiny = cut_parts(rgb, [{"name": "box", "box": [48, 30, 52, 34]}], SavedMasks(self.masks), notes)
        self.assertEqual(tiny["box"].area, 400)  # the box grown by 8 px each side
        self.assertTrue(any("60% of the cut lay well outside its box" in n for n in notes), notes)


    def test_nearer_layers_reach_into_farther_ones(self):
        labels = np.full((20, 20), 2)
        labels[5:15, 5:15] = 0
        out = grow_nearer(labels, 2)
        np.testing.assert_array_equal(np.argwhere(out == 0).min(0), [3, 3])
        self.assertEqual(int((out == 2).sum()), 400 - 14 * 14)


class SnapTests(unittest.TestCase):
    def test_cut_grows_to_the_colour_edge_and_no_further(self):
        """A dark disc on a grey floor, cut 4 px too small: the snap recovers the rim and
        stops at the edge; with fewer steps it grows only that far."""
        y, x = np.mgrid[:80, :80]
        r = np.hypot(x - 40, y - 40)
        rgb = np.where((r < 20)[..., None], 0.1, 0.7).astype(np.float32) * np.ones(3, np.float32)
        out = snap_to_colour(rgb, r < 16, 8)
        np.testing.assert_array_equal(out, r < 20)
        self.assertLess(int(snap_to_colour(rgb, r < 16, 2).sum()), int((r < 20).sum()))

    def test_similar_colours_do_not_join(self):
        rgb = np.full((40, 40, 3), 0.5, np.float32)
        mask = np.zeros((40, 40), bool)
        mask[10:30, 10:30] = True
        np.testing.assert_array_equal(snap_to_colour(rgb, mask, 6), mask)


class DepthTests(SceneCase):
    def test_disparity_and_depth_maps_are_opposite(self):
        near = nearness(self.rgb, DepthMap(self.map))
        far = nearness(self.rgb, DepthMap(self.map, white="far"))
        np.testing.assert_allclose(near, 1 - far, atol=1e-6)
        self.assertGreater(near[-1, 0], near[0, 0])  # white (bottom band) is near

    def test_row_guess_is_nearer_lower_down(self):
        d = nearness(self.rgb, RowGuess())
        self.assertEqual((d[0, 0], d[-1, 0]), (0.0, 1.0))

    def test_scene_estimates_depth_once(self):
        calls = []

        class Counting:
            name = "counting"

            def estimate(self, rgb):
                calls.append(1)
                return np.zeros(rgb.shape[:2])

        scene = Scene(self.source, depth=Counting())
        for _ in range(2):
            scene.estimate(scene.rgb)
        self.assertEqual(len(calls), 1)


class FillTests(unittest.TestCase):
    def test_box_blur_matches_brute_force(self):
        a = np.random.default_rng(0).random((7, 9, 3)).astype(np.float32)
        p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
        ref = sum(p[dy:dy + 7, dx:dx + 9] for dy in range(3) for dx in range(3)) / 9
        np.testing.assert_allclose(box_blur(a, 1), ref, atol=1e-6)

    def test_smooth_fill_keeps_known_and_stays_in_range(self):
        rgb = np.zeros((32, 32, 3), np.float32)
        rgb[:, 16:] = 1.0
        known = np.ones((32, 32), bool)
        known[8:24, 8:24] = False
        out = smooth_fill(rgb, known)
        np.testing.assert_array_equal(out[known], rgb[known])
        self.assertTrue(((out >= 0) & (out <= 1)).all())
        self.assertLess(out[16, 9, 0], out[16, 22, 0])  # left of the hole darker than right

    def test_fill_holes_small_gaps_only(self):
        ring = np.zeros((40, 40), bool)
        ring[5:35, 5:35] = True
        small = ring.copy()
        small[15:25, 15:25] = False  # 100 px gap in 800 px: a window, filled
        big = ring.copy()
        big[8:32, 8:32] = False  # 576 px opening in 324 px: a ring, kept
        self.assertEqual(int(fill_holes(small).sum()), 900)
        np.testing.assert_array_equal(fill_holes(big), big)
