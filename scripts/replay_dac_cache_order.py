"""Replay the DAC LRU transitions with physical movement counted at each tier."""

import argparse
from collections import Counter, OrderedDict
import json
from math import ceil
from pathlib import Path
from statistics import mean

import torch

from dac_cache_order import CACHE_ORDERS, batch_indices, request_groups
from probe_expert_delivery import sha256


class CacheModel:
    def __init__(self, ranked, hbm_slots, host_slots):
        self.hbm_slots = hbm_slots
        self.host_slots = host_slots
        self.gpu = OrderedDict.fromkeys(ranked[:hbm_slots])
        self.cpu = OrderedDict.fromkeys(ranked[hbm_slots:hbm_slots + host_slots])

    def promote(self, key):
        self.cpu.pop(key, None)
        self.gpu[key] = None
        self.gpu.move_to_end(key)
        if len(self.gpu) > self.hbm_slots:
            victim, _ = self.gpu.popitem(last=False)
            if self.host_slots:
                self.cpu[victim] = None
                self.cpu.move_to_end(victim)
                if len(self.cpu) > self.host_slots:
                    self.cpu.popitem(last=False)

    def dispatch(self, keys, order):
        disk_min = sum(key not in self.cpu and key not in self.gpu for key in keys)
        h2d_min = sum(key not in self.gpu for key in keys)
        disk, h2d = 0, 0
        for group in request_groups(keys, self.gpu, self.cpu, (), order):
            # DAC may eagerly promote a small batch of CPU hits before yielding
            # any expert. Count those copies even when its access log says HBM.
            eager = [key for key in group if key in self.cpu]
            if len(eager) <= self.hbm_slots:
                for key in eager:
                    self.promote(key)
                    h2d += 1
            for key in group:
                if key in self.gpu:
                    self.gpu.move_to_end(key)
                else:
                    disk += key not in self.cpu
                    h2d += 1
                    self.promote(key)
        if disk < disk_min or h2d < h2d_min or len(self.gpu) > self.hbm_slots or len(self.cpu) > self.host_slots:
            raise RuntimeError("A transition failed its movement or residency invariant")
        if order == "resident-first" and (disk, h2d) != (disk_min, h2d_min):
            raise RuntimeError("Tier ordering did not attain the initial-state movement bound")
        return dict(disk=disk, h2d=h2d, extra_disk=disk-disk_min, extra_h2d=h2d-h2d_min)


def summarize(rows):
    report = {}
    for name in rows[0]:
        samples = sorted(row[name] for row in rows)
        count = ceil(0.05 * len(samples))
        report[name] = dict(mean=mean(samples), p95=samples[ceil(.95*len(samples))-1],
                            p99=samples[ceil(.99*len(samples))-1], tail_mean=mean(samples[-count:]),
                            total=sum(samples))
    return report


def run(capture, fit_requests, sizes, batch, dispatch, layout):
    lengths = capture["prompt_lengths"]
    if capture["schema"] != "micro-mixtral-prefix-v1" or not 0 < fit_requests < len(lengths):
        raise ValueError("Use a Mixtral capture with complete calibration and held-out requests")
    experts = capture["num_experts"]
    split = sum(lengths[:fit_requests])
    indices = batch_indices(lengths[fit_requests:], batch, layout)
    batches = {}
    for layer, route in sorted(capture["routes"].items()):
        ranking = Counter(route[:split].flatten().tolist())
        ranked = sorted(range(experts), key=lambda expert: (-ranking[expert], expert))
        heldout = route[split:].tolist()
        chunks = [list(dict.fromkeys(key for i in ids for key in heldout[i])) for ids in indices]
        if dispatch == "id":
            chunks = [sorted(keys) for keys in chunks]
        batches[layer] = (ranked, chunks)
    num_batches = len(next(iter(batches.values()))[1])
    outcomes = {}
    for hbm, host in sizes:
        outcomes[f"{hbm}+{host}"] = {}
        for order in CACHE_ORDERS:
            totals = [Counter() for _ in range(num_batches)]
            for ranked, chunks in batches.values():
                cache = CacheModel(ranked, hbm, host)
                for report, keys in zip(totals, chunks):
                    report.update(cache.dispatch(keys, order))
            outcomes[f"{hbm}+{host}"][order] = summarize(totals)
    return dict(schema="micro-dac-cache-order-v1", batch=batch, dispatch=dispatch, layout=layout,
                fit_tokens=split, eval_tokens=sum(lengths)-split, num_batches=num_batches,
                layers=list(batches), outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--fit-requests", type=int, required=True)
    parser.add_argument("--sizes", nargs="+", default=("1+1", "1+2", "2+2", "2+4", "4+2"))
    parser.add_argument("--batches", nargs="+", type=int, default=(1, 2, 4, 8))
    args = parser.parse_args()
    try:
        sizes = [tuple(int(size) for size in pair.split("+")) for pair in args.sizes]
    except ValueError:
        parser.error("Use integer HBM+CPU slot counts")
    if any(len(pair) != 2 or min(pair) < 1 for pair in sizes) or min(args.batches) < 1:
        parser.error("Use positive slot counts and batch sizes")
    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    records = [run(capture, args.fit_requests, sizes, batch, dispatch, layout)
               for batch in args.batches for layout in (("interleaved",) if batch == 1 else ("interleaved", "consecutive"))
               for dispatch in ("id", "route")]
    print(json.dumps(dict(capture_sha256=sha256(args.capture), records=records), indent=2))


if __name__ == "__main__":
    main()
