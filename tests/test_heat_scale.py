import hashlib
import unittest

import numpy as np

from simpilot.heat_scale import benchmark
from simpilot.multifidelity import solve


class HeatScaleTests(unittest.TestCase):
    def test_partial_batch_matches_scalar_solver(self):
        values = [solve(0.02 + 0.18*(i+.5)/7, "high")[0] for i in range(7)]
        expected = hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()
        self.assertEqual(benchmark(7, 6144)["sha256"], expected)

    def test_rejects_insufficient_workspace(self):
        with self.assertRaises(ValueError):
            benchmark(1, 2047)
