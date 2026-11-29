"""Dependency and resource invariants for the A/B queue feasibility model."""

import unittest

import numpy as np

from study_ab_queue import simulate


class QueueModelTests(unittest.TestCase):
    def setUp(self):
        self.cost = dict(attention_ms=0.1, a_ms=0.2, b_ms=0.1,
                         launch_ms=0.01, dma_start_ms=0.01,
                         dma_per_miss_ms=0.1)

    def test_no_cold_demand_needs_no_dma(self):
        cold = np.zeros((3, 2, 2), dtype=int)
        serial = simulate(cold, prefetch_b=False, **self.cost)
        early = simulate(cold, prefetch_b=True, **self.cost)
        self.assertEqual(serial, early)
        self.assertEqual(serial["dma_busy_ms"], 0)
        self.assertEqual(serial["gpu_launches"], 6)

    def test_b_copy_can_overlap_a_work(self):
        cold = np.array([[[0, 5]], [[0, 0]]])
        serial = simulate(cold, prefetch_b=False, **self.cost)
        early = simulate(cold, prefetch_b=True, **self.cost)
        self.assertLess(early["makespan_ms"], serial["makespan_ms"])
        self.assertEqual(early["dma_busy_ms"], serial["dma_busy_ms"])
        self.assertEqual(early["gpu_busy_ms"], serial["gpu_busy_ms"])

    def test_mixed_cold_traces_progress_and_use_one_dma(self):
        rng = np.random.default_rng(20261130)
        for _ in range(32):
            cold = rng.integers(0, 5, size=(8, 6, 2))
            expected_dma = sum(self.cost["dma_start_ms"] + misses * self.cost["dma_per_miss_ms"]
                               for misses in cold.flat if misses)
            for barrier in (False, True):
                for prefetch in (False, True):
                    result = simulate(cold, prefetch_b=prefetch,
                                      barrier=barrier, **self.cost)
                    self.assertTrue(all(np.isfinite(result["completion_ms"])))
                    self.assertAlmostEqual(result["dma_busy_ms"], expected_dma)
                    self.assertGreaterEqual(result["makespan_ms"],
                                            result["dma_busy_ms"])


if __name__ == "__main__":
    unittest.main()
