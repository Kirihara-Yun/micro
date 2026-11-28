"""Control submission order for one exact routed expert set in DAC."""


CACHE_ORDERS = ("native", "hbm-first", "resident-first")


def batch_indices(lengths, batch, layout):
    """Form consecutive calls or pair the same decode step across requests."""
    if batch < 1 or not lengths or min(lengths) < 1 or layout not in ("consecutive", "interleaved"):
        raise ValueError("Expected positive request lengths and a supported batch layout")
    if layout == "consecutive":
        stop = sum(lengths)
        return [list(range(i, min(i+batch, stop))) for i in range(0, stop, batch)]
    offset = 0
    result = []
    for i in range(0, len(lengths), batch):
        active = []
        for length in lengths[i:i+batch]:
            active.append((offset, length))
            offset += length
        result.extend([[start+step for start, length in active if length > step]
                       for step in range(max(length for _, length in active))])
    return result


def request_groups(keys, gpu, cpu, static_cpu, order):
    """Snapshot residency before the first promotion mutates the cache."""
    if order == "native":
        return (keys,)
    if order not in CACHE_ORDERS:
        raise ValueError(f"Unknown cache order {order}")
    hbm = [key for key in keys if key in gpu]
    remaining = [key for key in keys if key not in gpu]
    if order == "hbm-first":
        return (hbm, remaining)
    host = [key for key in remaining if key in cpu or key in static_cpu]
    cold = [key for key in remaining if key not in cpu and key not in static_cpu]
    return (hbm, host, cold)


def load_ordered(cache, keys, order):
    for group in request_groups(keys, cache.gpu, cache.cpu, cache.static_cpu, order):
        if group:
            yield from cache.load_experts(*group, unordered=False)


def metered_cache_type(cache_type):
    """Count expert copies at both native H2D submission sites."""
    class MeteredCache(cache_type):
        def __init__(self, *args, **kwargs):
            self.h2d_experts = 0
            super().__init__(*args, **kwargs)

        def _to_gpu(self, weights):
            self.h2d_experts += weights.w1.device.type == "cpu" and self.device.type == "cuda"
            return super()._to_gpu(weights)

        def batch_prefetch(self, cpu_uids):
            super().batch_prefetch(cpu_uids)
            if cpu_uids and self._copy_stream is not None:
                self.h2d_experts += len(self._prefetch_buf)

    return MeteredCache
