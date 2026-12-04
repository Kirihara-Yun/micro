"""Independent small-state checks for the cache-policy research probes."""

import itertools
import random
import unittest
from functools import lru_cache

from analyze_cache_optimality import offline_misses
from analyze_online_frequency import frequency_misses
from replay_expert_cache import replay_frequency_keys


def exhaustive_misses(events, slots):
    """Enumerate every feasible retained set after each batch event."""
    @lru_cache(None)
    def solve(position, resident):
        if position == len(events):
            return 0
        needed = set(events[position])
        old = set(resident) - needed
        cost = len(needed - set(resident))
        choices = []
        for keep in range(min(len(old), slots - len(needed)) + 1):
            for subset in itertools.combinations(old, keep):
                after = tuple(sorted(needed | set(subset)))
                choices.append(cost + solve(position + 1, after))
        return min(choices)

    return solve(0, ())


class CachePolicyResearchTest(unittest.TestCase):
    def test_future_aware_matches_small_exhaustive_search(self):
        rng = random.Random(20261204)
        for _ in range(50):
            events = [rng.sample(range(5), rng.randint(1, 2)) for _ in range(7)]
            self.assertEqual(sum(offline_misses(events, 3)),
                             exhaustive_misses(events, 3))

    def test_frequency_slot_replay_matches_independent_counter(self):
        rng = random.Random(20261204)
        for _ in range(50):
            events = []
            keys = []
            for _ in range(35):
                layer = rng.randint(1, 3)
                experts = rng.sample(range(8), rng.randint(1, 4))
                events.append({"layer": layer, "expert_ids": [experts]})
                keys.append([(layer, expert) for expert in experts])
            measured = [len(row) for row in replay_frequency_keys(events, 7)]
            expected = frequency_misses(keys, 7)
            self.assertEqual(measured, expected)


if __name__ == "__main__":
    unittest.main()
