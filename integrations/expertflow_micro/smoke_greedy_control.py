"""Check greedy benchmark control flow with tiny CPU model stubs."""

from types import SimpleNamespace

import torch

from benchmark_greedy import generate_batch


class FakeModel:
    def __call__(self, input_ids, **kwargs):
        batch, length = input_ids.shape
        logits = torch.zeros((batch, length, 128))
        next_ids = (input_ids[:, -1] + 1) % 128
        logits[torch.arange(batch), length - 1, next_ids] = 1
        return SimpleNamespace(logits=logits, past_key_values=None)


class FakePredictor:
    def __call__(self, input_ids, **kwargs):
        batch = input_ids.shape[0]
        logits = torch.zeros((batch, 1, 32 * 8))
        logits[..., 0::8] = 2
        logits[..., 1::8] = 1
        return SimpleNamespace(
            logits=logits,
            past_key_values=None,
            encoder_last_hidden_state=torch.zeros((batch, 1, 4)),
            encoder_hidden_states=None,
            encoder_attentions=None,
        )


class FakeCache:
    def __init__(self):
        self.prefetch_count = 0

    def prefetch(self, pattern):
        assert pattern.shape == (32, 8)
        self.prefetch_count += 1


def main() -> None:
    original_sync = torch.cuda.synchronize
    torch.cuda.synchronize = lambda: None
    try:
        outputs = []
        for online in (False, True):
            cache = FakeCache()
            result = generate_batch(
                FakeModel(),
                cache,
                FakePredictor(),
                torch.tensor([[1, 2, 3], [4, 5, 6]]),
                torch.ones((2, 3), dtype=torch.long),
                new_tokens=4,
                online_predict=online,
            )
            assert cache.prefetch_count == (3 if online else 0)
            assert result["first_output_ids"] == [4, 7]
            outputs.append(result["output_sha256"])
        assert outputs[0] == outputs[1]
        print("greedy control smoke passed")
    finally:
        torch.cuda.synchronize = original_sync


if __name__ == "__main__":
    main()
