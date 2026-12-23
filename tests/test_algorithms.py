"""Check quantisation and keyframe selection against small known cases."""

import unittest

import numpy as np

from image_lottie.motion.keyframes import select_keyframes
from image_lottie.scene.layers import kmeans_1d_dp


class AlgorithmTests(unittest.TestCase):
    def test_kmeans(self):
        ends, centers = kmeans_1d_dp(np.array([0.0, 1.0, 9.0, 10.0]), np.array([1, 3, 1, 3]), 2)
        self.assertEqual(ends, [2, 4])
        np.testing.assert_allclose(centers, [0.75, 9.75])

    def test_keyframe_tolerance(self):
        p = np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]])
        self.assertEqual(select_keyframes(p, np.ones(3), 10, 0.5), [0, 2])
        self.assertEqual(select_keyframes(p, np.ones(3), 10, 0.49), [0, 1, 2])
