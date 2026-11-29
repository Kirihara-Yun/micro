"""Single-GPU queue policy adapted from StreamInfer's defragging scheduler.

Source: USC-NSL/StreamInfer commit 08594f5, csrc/muhelper/layer.cpp.
Licensed under Apache-2.0 (see baselines/StreamEP-Artifact/StreamInfer/LICENSE.txt).
This adapter expands the original attention/expert pipeline to attention/A/B.
"""

from collections import deque


class DefragPolicy:
    def __init__(self, layers, *, lookback=4, lookahead=3, decay=0.5):
        if layers < 1 or lookback < 0 or lookahead < 1 or not 0 <= decay <= 1:
            raise ValueError("invalid scheduler configuration")
        self.layers = layers
        self.nodes = 3 * layers
        self.lookback = lookback
        self.lookahead = lookahead
        self.decay = decay
        self.history = [deque(maxlen=lookback) for _ in range(self.nodes)]

    def choose(self, ready_counts):
        """Choose a ready node; indices 3*l, 3*l+1, 3*l+2 mean attention, A, B."""
        if len(ready_counts) != self.nodes or any(n < 0 for n in ready_counts):
            raise ValueError("one nonnegative ready count is required per node")
        scores = []
        for node, immediate in enumerate(ready_counts):
            if not immediate:
                scores.append(float("-inf"))
                continue
            score = float(immediate)
            weight = self.decay
            for offset in range(1, self.lookahead):
                future = (node + offset) % self.nodes
                hist = self.history[future]
                score += weight * (ready_counts[future] +
                                   (sum(hist) / len(hist) if hist else 0.0))
                weight *= self.decay
            scores.append(score)
        chosen = max(range(self.nodes), key=scores.__getitem__)
        if scores[chosen] == float("-inf"):
            return None
        if self.lookback:
            for hist, count in zip(self.history, ready_counts):
                hist.append(count)
        return chosen
