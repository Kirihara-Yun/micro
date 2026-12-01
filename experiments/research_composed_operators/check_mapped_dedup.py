"""Check exact BF16 output parity for batch-aware mapped delivery."""

import torch

from mapped_bank import select_mapped, select_mapped_dedup


def main():
    torch.manual_seed(20261201)
    bank = torch.randn(2, 8, 16, 256, 256, dtype=torch.bfloat16).pin_memory()
    for batch, sequence in ((1, 1), (8, 1), (8, 4)):
        ids = torch.randint(0, 16, (batch, sequence, 8), device="cuda")
        if batch == 8:
            ids[4:] = ids[:4]
        for stage in (0, 1):
            expected = select_mapped(bank, ids, stage)
            actual = select_mapped_dedup(bank, ids, stage)
            torch.cuda.synchronize()
            if not torch.equal(expected, actual):
                raise AssertionError(f"Mismatch for batch={batch}, sequence={sequence}, stage={stage}")
            print(f"batch={batch} sequence={sequence} stage={stage}: bit-exact")


if __name__ == "__main__":
    main()
