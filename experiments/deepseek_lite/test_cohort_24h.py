"""End-to-end client logic check with a fake router and fake streamed service."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cohort_24h as study


class CohortWorkflowTest(unittest.TestCase):
    def test_trace_grouping_and_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker = root / "worker"
            worker.mkdir()
            output = root / "output"

            def fake_post(_url, payload):
                texts = payload["text"]
                n = payload["sampling_params"]["max_new_tokens"]
                lines = []
                for layer in range(1, 27):
                    lines.append(json.dumps({"layer": layer, "expert_ids": [[0]] * (len(texts) + 1)}))
                    for step in range(n):
                        lines.append(json.dumps({
                            "layer": layer,
                            "expert_ids": [[(sum(map(ord, text)) + layer + step) % 64]
                                           for text in texts],
                        }))
                (worker / "topk-1.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
                return [{"output_ids": [sum(map(ord, text)) % 100] * n} for text in texts]

            with patch.object(study, "post", side_effect=fake_post):
                study.collect_trace("http://fake", worker, output, 7, 4)
            groups = json.loads((output / "groups.json").read_text())
            self.assertEqual(set(groups), {"random", "semantic", "route_affinity"})
            for partition in groups.values():
                self.assertEqual(sorted(sum(partition, [])), list(range(32)))
                self.assertEqual(list(map(len, partition)), [8] * 4)
            for policy in groups:
                self.assertEqual(len((output / f"{policy}_merged.jsonl").read_text().splitlines()),
                                 4 * 26 * 4)
            self.assertTrue(all(json.loads((output / "trace_summary.json").read_text())
                                ["output_parity"].values()))

            def fake_stream(_url, prompt, n, _barrier):
                return {"ttft_ms": 10.0, "tpot_ms": 2.0, "sse_events": n,
                        "output_ids": [sum(map(ord, prompt)) % 100] * n}

            with patch.object(study, "stream_one", side_effect=fake_stream):
                study.collect_timing("http://fake", output, 4, 2)
            summary = json.loads((output / "timing_summary.json").read_text())
            self.assertTrue(summary["output_hashes_identical"])
            self.assertEqual(summary["route_affinity"]["tpot_p50_ms"], 2.0)


if __name__ == "__main__":
    unittest.main()
