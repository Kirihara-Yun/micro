"""Exact routing and placement controls for the composed FFNs."""

import os
from threading import get_ident

import numpy as np

import torch
from torch import nn
from torch.nn import functional as F

from model import _router_top1, _swiglu


POLICIES = ("resident", "stage-copy", "cpu-blocks", "joint-copy")
CUDA_POLICIES = (
    "stage-pinned", "joint-pinned", "async-copy",
    "staged-joint-pinned", "staged-async-copy", "mapped-pull", "mapped-serial", "mapped-hot", "mapped-dedup",
)
MAPPED_POLICY = "mapped-pull"
MAPPED_SERIAL_POLICY = "mapped-serial"
MAPPED_HOT_POLICY = "mapped-hot"
MAPPED_DEDUP_POLICY = "mapped-dedup"
STAGED_POLICIES = ("staged-joint-pinned", "staged-async-copy")
EXCHANGE_POLICY = "resident-fused-exchange"
FUSED_POLICIES = ("resident-fused-router", "resident-fused-projections", EXCHANGE_POLICY)
GRAPH_POLICY = "resident-graph"
RESIDENT_POLICIES = ("resident", *FUSED_POLICIES, GRAPH_POLICY)
SHARED_A_POLICIES = (
    "resident", "mapped-pull", "mapped-dedup",
    "mapped-runahead", "mapped-runahead-dedup",
)


def select_into_staging(bank, ids, *, pin_memory, out=None):
    """Gather one selected block per stage/group into a fresh contiguous buffer.

    The route indices have shape [stages, batch, sequence, groups]. A fresh pinned
    buffer keeps its contents stable while an asynchronous H2D copy is in flight.
    """
    stages, groups, candidates, width, _ = bank.shape
    if (ids.ndim != 4 or ids.shape[0] != stages or ids.shape[3] != groups
            or ids.device.type != "cpu"):
        raise ValueError("Staged selection requires CPU route indices")
    batch, sequence = ids.shape[1:3]
    offsets = (
        torch.arange(stages).reshape(stages, 1, 1, 1) * groups * candidates
        + torch.arange(groups).reshape(1, 1, 1, groups) * candidates
        + ids
    ).reshape(-1)
    shape = (stages * batch * sequence * groups, width, width)
    selected = torch.empty(shape, dtype=bank.dtype, pin_memory=pin_memory) if out is None else out
    if selected.shape != shape or selected.dtype != bank.dtype or selected.is_pinned() != pin_memory:
        raise ValueError("Staging output has the wrong shape, dtype or pin state")
    torch.index_select(bank.reshape(-1, width, width), 0, offsets, out=selected)
    return selected.reshape(stages, batch, sequence, groups, width, width)


class RoutedFFN(nn.Module):
    def __init__(self, ffn, policy, dtype, *, hot_keys=None):
        super().__init__()
        self.cfg = ffn.cfg
        self.policy = policy
        self.w_out = ffn.w_out
        dual = hasattr(ffn, "router2")
        routers = (ffn.router1, ffn.router2) if dual else (ffn.router,)
        self.stages = len(routers)
        self.fused_router = policy in ("resident-fused-router", "resident-fused-projections") and dual
        self.fused_projections = policy == "resident-fused-projections"
        if policy == EXCHANGE_POLICY:
            if not dual:
                raise ValueError("Fused exchange requires a two-stage FFN")
            from composed_cuda import project_exchange

            self.project_exchange = project_exchange
        if self.fused_router:
            self.register_buffer("router_weight", torch.cat(
                tuple(router.weight.detach() for router in routers)
            ), persistent=False)
        else:
            self.routers = nn.ModuleList(routers)
        if self.fused_projections:
            self.register_buffer("input_weight", torch.cat(
                (ffn.w_gate.weight.detach(), ffn.w_up.weight.detach())
            ), persistent=False)
        else:
            self.w_gate, self.w_up = ffn.w_gate, ffn.w_up
        self.register_buffer("swap_idx", ffn.swap_idx if dual else None, persistent=False)
        tables = (ffn.blocks1, ffn.blocks2) if dual else (ffn.blocks,)
        bank = torch.stack(tuple(table.detach().to(device="cpu", dtype=dtype) for table in tables))
        if policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY, MAPPED_HOT_POLICY, MAPPED_DEDUP_POLICY):
            bank = bank.pin_memory()
        if policy in RESIDENT_POLICIES:
            self.register_buffer("bank", bank, persistent=False)
        else:
            # Kept as an ordinary tensor so module.to(cuda) leaves it on the host.
            self.bank = bank
        if policy == MAPPED_HOT_POLICY:
            if dtype != torch.bfloat16 or hot_keys is None:
                raise ValueError("mapped-hot requires BF16 and explicit hot candidate keys")
            keys = torch.as_tensor(hot_keys, dtype=torch.int64).flatten()
            bank_blocks = bank.size(0) * bank.size(1) * bank.size(2)
            if (keys.numel() == 0 or keys.unique().numel() != keys.numel()
                    or keys.min() < 0 or keys.max() >= bank_blocks):
                raise ValueError("Invalid hot candidate layout")
            slots = torch.full(bank.shape[:3], -1, dtype=torch.int32)
            slots.flatten()[keys] = torch.arange(keys.numel(), dtype=torch.int32)
            hot = bank.reshape(bank_blocks, *bank.shape[-2:]).index_select(0, keys)
            self.register_buffer("hot_bank", hot, persistent=False)
            self.register_buffer("hot_slots", slots, persistent=False)
        groups = torch.arange(self.cfg.n_groups)
        self.register_buffer("groups", groups, persistent=False)
        self.host_groups = groups
        self.host_stages = torch.arange(len(tables)).view(-1, 1, 1, 1)
        self.copy_stream = None

    def route(self, x, router):
        logits = router(x).unflatten(-1, (self.cfg.n_groups, self.cfg.n_candidates))
        prob, ids = _router_top1(logits, self.cfg.router_temp)
        return ids, prob.gather(-1, ids.unsqueeze(-1))

    def apply_stage(self, h, stage, ids):
        if self.policy in RESIDENT_POLICIES:
            selected = self.bank[stage, self.groups, ids]
        else:
            selected = self.bank[stage, self.host_groups, ids.to("cpu")]
            if self.policy == "cpu-blocks":
                return self.multiply(h.to("cpu"), selected).to(h.device)
            selected = selected.to(h.device)
        return self.multiply(h, selected)

    @staticmethod
    def multiply(h, selected):
        return torch.einsum("bsgi,bsgio->bsgo", h, selected)

    def forward(self, x):
        jointly_routed = self.policy in ("joint-copy", *CUDA_POLICIES)
        pinned_decode = self.policy in CUDA_POLICIES and x.is_cuda and x.ndim == 3 and x.size(1) == 1
        early_async = pinned_decode and self.policy == "staged-async-copy"
        mapped_pull = self.policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY, MAPPED_HOT_POLICY, MAPPED_DEDUP_POLICY) and x.is_cuda
        if mapped_pull:
            if self.policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY, MAPPED_DEDUP_POLICY):
                from mapped_bank import select_mapped, select_mapped_dedup
            else:
                from mapped_hot import select_mapped_hot

            routes = [self.route(x, router) for router in self.routers]
            if self.copy_stream is None:
                self.copy_stream = torch.cuda.Stream(device=x.device)
            self.copy_stream.wait_stream(torch.cuda.current_stream(x.device))
            mapped_weights, mapped_ready = [], []
            with torch.cuda.stream(self.copy_stream):
                for stage, route in enumerate(routes[:1] if self.policy == MAPPED_SERIAL_POLICY else routes):
                    if self.policy == MAPPED_HOT_POLICY:
                        weights = select_mapped_hot(
                            self.bank, route[0], stage, self.hot_bank, self.hot_slots
                        )
                    elif self.policy == MAPPED_DEDUP_POLICY:
                        weights = select_mapped_dedup(self.bank, route[0], stage)
                    else:
                        weights = select_mapped(self.bank, route[0], stage)
                    mapped_weights.append(weights)
                    mapped_ready.append(self.copy_stream.record_event())
        if early_async:
            # Both routes depend on x, so issue the copies before the shared
            # projections. They can now overlap those projections and stage A.
            routes = [self.route(x, router) for router in self.routers]
            ids = torch.stack([route[0] for route in routes]).to("cpu")
            selected = select_into_staging(self.bank, ids, pin_memory=True)
            in_flight = self.enqueue_stages(selected, x.device)
        if self.fused_projections:
            gate, up = F.linear(x, self.input_weight).chunk(2, dim=-1)
        else:
            gate, up = self.w_gate(x), self.w_up(x)
        h = _swiglu(gate, up).unflatten(-1, (self.cfg.n_groups, self.cfg.group_dim))
        if self.policy == EXCHANGE_POLICY:
            routes = [self.route(x, router) for router in self.routers]
            ids = torch.stack([route[0] for route in routes], dim=-2)
            scores = torch.stack([route[1] for route in routes], dim=-3)
            h = self.project_exchange(h, self.bank, ids, scores, self.swap_idx)
            return self.w_out(h.flatten(-2))
        if jointly_routed and not early_async and not mapped_pull:
            routes = [self.route(x, router) for router in self.routers]
            ids = torch.stack([route[0] for route in routes]).to("cpu")
            if x.is_cuda and self.policy in STAGED_POLICIES:
                selected = select_into_staging(self.bank, ids, pin_memory=True)
            else:
                selected = self.bank[self.host_stages, self.host_groups, ids]
            if pinned_decode and self.policy not in STAGED_POLICIES:
                selected = selected.pin_memory()
            if not pinned_decode or self.policy in ("joint-pinned", "staged-joint-pinned"):
                selected = selected.to(x.device)
            elif self.policy in ("async-copy", "staged-async-copy"):
                in_flight = self.enqueue_stages(selected, x.device)
        if self.fused_router:
            logits = F.linear(x, self.router_weight).unflatten(
                -1, (self.stages, self.cfg.n_groups, self.cfg.n_candidates)
            )
            prob, ids = _router_top1(logits, self.cfg.router_temp)
            scores = prob.gather(-1, ids.unsqueeze(-1))
        for stage in range(self.stages):
            if stage:
                h = h.flatten(-2).index_select(-1, self.swap_idx).reshape_as(h)
            if mapped_pull:
                stream = torch.cuda.current_stream(x.device)
                if stage == 1 and self.policy == MAPPED_SERIAL_POLICY:
                    # Causal control: issue B only after A compute has been
                    # submitted. Both policies route the same IDs and read
                    # the same bytes; only the B delivery deadline differs.
                    self.copy_stream.wait_stream(stream)
                    with torch.cuda.stream(self.copy_stream):
                        weights = select_mapped(self.bank, routes[stage][0], stage)
                        mapped_weights.append(weights)
                        mapped_ready.append(self.copy_stream.record_event())
                stream.wait_event(mapped_ready[stage])
                mapped_weights[stage].record_stream(stream)
                h = self.multiply(h, mapped_weights[stage]) * routes[stage][1]
            elif jointly_routed:
                if pinned_decode and self.policy in ("async-copy", "staged-async-copy"):
                    weights, ready = in_flight[stage]
                    stream = torch.cuda.current_stream(x.device)
                    stream.wait_event(ready)
                    weights.record_stream(stream)
                else:
                    weights = selected[stage]
                    if pinned_decode and self.policy == "stage-pinned":
                        weights = weights.to(x.device)
                h = self.multiply(h, weights) * routes[stage][1]
            else:
                if self.fused_router:
                    stage_ids, weight = ids[:, :, stage], scores[:, :, stage]
                else:
                    stage_ids, weight = self.route(x, self.routers[stage])
                h = self.apply_stage(h, stage, stage_ids) * weight
        return self.w_out(h.flatten(-2))

    def enqueue_stages(self, selected, device):
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(device=device)
        pending = []
        with torch.cuda.stream(self.copy_stream):
            for host_weights in selected.unbind():
                # PyTorch tracks the pinned source allocation for nonblocking copies.
                weights = host_weights.to(device, non_blocking=True)
                ready = self.copy_stream.record_event()
                pending.append((weights, ready))
        return pending


class SharedARoutedFFN(nn.Module):
    """Resident shared A with resident or mapped conditional B weights."""

    def __init__(self, ffn, policy, dtype):
        super().__init__()
        if policy not in SHARED_A_POLICIES:
            raise ValueError("Unsupported shared-A policy")
        self.policy = policy
        self.cfg = ffn.cfg
        self.w_gate, self.w_up, self.w_out = ffn.w_gate, ffn.w_up, ffn.w_out
        self.router1 = ffn.router1
        self.router2 = ffn.router2
        self.register_buffer("swap_idx", ffn.swap_idx, persistent=False)
        self.register_buffer("blocks1", ffn.blocks1.detach().to(dtype=dtype), persistent=False)
        if policy == "resident":
            self.register_buffer("blocks2", ffn.blocks2.detach().to(dtype=dtype), persistent=False)
        else:
            if dtype != torch.bfloat16:
                raise ValueError("Mapped shared-A execution requires BF16")
            # Ordinary tensor: model.to(cuda) leaves the pinned B bank on CPU.
            self.blocks2 = ffn.blocks2.detach().to(device="cpu", dtype=dtype).unsqueeze(0).contiguous().pin_memory()
        self.register_buffer("groups", torch.arange(ffn.cfg.n_groups), persistent=False)
        self.copy_stream = None

    def forward(self, x):
        batch, length, _ = x.shape
        early = self.policy in ("mapped-runahead", "mapped-runahead-dedup")
        if early:
            from mapped_bank import select_mapped, select_mapped_dedup

            logits = self.router2(x).unflatten(-1, (self.cfg.n_groups, self.cfg.n_candidates))
            probabilities, ids = _router_top1(logits, self.cfg.router_temp)
            current = torch.cuda.current_stream(x.device)
            if self.copy_stream is None:
                self.copy_stream = torch.cuda.Stream(device=x.device)
            self.copy_stream.wait_stream(current)
            with torch.cuda.stream(self.copy_stream):
                pull = select_mapped_dedup if self.policy == "mapped-runahead-dedup" else select_mapped
                selected = pull(self.blocks2, ids, 0)
                ready = self.copy_stream.record_event()
        hidden = _swiglu(self.w_gate(x), self.w_up(x))
        hidden = hidden.reshape(batch, length, self.cfg.n_groups, self.cfg.group_dim)
        if self.router1 is None:
            first = torch.einsum("bsgi,gio->bsgo", hidden, self.blocks1)
        else:
            a_candidates = self.blocks1.shape[1]
            a_logits = self.router1(x).unflatten(-1, (self.cfg.n_groups, a_candidates))
            a_probabilities, a_ids = _router_top1(a_logits, self.cfg.router_temp)
            a_selected = self.blocks1[self.groups, a_ids]
            a_weight = a_probabilities.gather(-1, a_ids.unsqueeze(-1))
            first = torch.einsum("bsgi,bsgio->bsgo", hidden, a_selected) * a_weight
        exchanged = first.flatten(-2).index_select(-1, self.swap_idx).reshape_as(first)
        if early:
            current.wait_event(ready)
            selected.record_stream(current)
        else:
            logits = self.router2(x).unflatten(-1, (self.cfg.n_groups, self.cfg.n_candidates))
            probabilities, ids = _router_top1(logits, self.cfg.router_temp)
            if self.policy == "resident":
                selected = self.blocks2[self.groups, ids]
            elif self.policy == "mapped-dedup":
                from mapped_bank import select_mapped_dedup
                selected = select_mapped_dedup(self.blocks2, ids, 0)
            else:
                from mapped_bank import select_mapped
                selected = select_mapped(self.blocks2, ids, 0)
        weight = probabilities.gather(-1, ids.unsqueeze(-1))
        second = torch.einsum("bsgi,bsgio->bsgo", exchanged, selected) * weight
        return self.w_out(second.flatten(-2))


class GraphDecodeFFN(nn.Module):
    """Replay resident FFN operations on one decode stream and shape."""

    def __init__(self, ffn):
        super().__init__()
        self.ffn = ffn
        self.owner_thread = get_ident()
        self.captured = None

    def _apply(self, fn, recurse=True):
        # A device or dtype move can replace captured weight addresses.
        self.captured = None
        return super()._apply(fn, recurse=recurse)

    def capture(self, x, caller):
        inputs = x.clone()
        warmup = torch.cuda.Stream(device=x.device)
        warmup.wait_stream(caller)
        with torch.cuda.stream(warmup):
            for _ in range(3):
                self.ffn(inputs)
        caller.wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warmup):
            output = self.ffn(inputs)
        return graph, inputs, output, caller

    def forward(self, x):
        if (self.training or not x.is_cuda or x.ndim != 3 or x.shape[:2] != (1, 1)
                or not torch.is_inference_mode_enabled() or get_ident() != self.owner_thread):
            return self.ffn(x)
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return self.ffn(x)
            current = torch.cuda.current_stream()
            if self.captured is None:
                self.captured = self.capture(x, current)
            graph, inputs, output, stream = self.captured
            if current != stream or (x.shape, x.dtype, x.device) != (inputs.shape, inputs.dtype, inputs.device):
                return self.ffn(x)
            inputs.copy_(x)
            graph.replay()
            # Each caller owns its result rather than the next replay's buffer.
            return output.clone()


def install_policy(model, kind, dtype, *, policy):
    if kind in ("two_shared_a", "two_a4"):
        for layer in model.layers:
            layer.ffn = SharedARoutedFFN(layer.ffn, policy, dtype)
        return
    if kind not in ("single", "two", "two_no_swap") or policy not in (
        *POLICIES, *CUDA_POLICIES, *FUSED_POLICIES, GRAPH_POLICY
    ):
        raise ValueError("Unsupported model kind or execution policy")
    layout = None
    if policy == MAPPED_HOT_POLICY:
        path = os.environ.get("MICRO_HOT_LAYOUT")
        if not path:
            raise ValueError("Set MICRO_HOT_LAYOUT to a fitted static-hot NPZ")
        with np.load(path, allow_pickle=False) as archive:
            layout = archive["selected"].copy()
        if layout.ndim != 2 or layout.shape[0] != len(model.layers):
            raise ValueError("Hot layout layer count does not match model")
    for index, layer in enumerate(model.layers):
        ffn = RoutedFFN(layer.ffn, "resident" if policy == GRAPH_POLICY else policy,
                        dtype, hot_keys=None if layout is None else layout[index])
        layer.ffn = GraphDecodeFFN(ffn) if policy == GRAPH_POLICY else ffn


def host_weight_bytes(model):
    return sum(
        layer.ffn.bank.numel() * layer.ffn.bank.element_size()
        for layer in model.layers
        if isinstance(layer.ffn, RoutedFFN) and layer.ffn.policy not in RESIDENT_POLICIES
    )


def logical_transfer_bytes(model, dtype, policy, batch=1):
    """Explicit FFN payload per incremental token on a CUDA device."""
    if policy in ("reference", *RESIDENT_POLICIES):
        return dict(device_to_host=0, host_to_device=0)
    bytes_per_value = torch.empty((), dtype=dtype).element_size()
    keys = batch * sum(layer.ffn.stages * layer.ffn.cfg.n_groups for layer in model.layers)
    elements = sum(
        batch * layer.ffn.stages * layer.ffn.cfg.n_groups
        * layer.ffn.cfg.group_dim ** (1 if policy == "cpu-blocks" else 2)
        for layer in model.layers
    )
    payload = elements * bytes_per_value
    if policy == MAPPED_HOT_POLICY:
        return dict(device_to_host=0, host_to_device=0,
                    kernel_read_bytes_upper_bound=payload)
    if policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY):
        return dict(device_to_host=0, host_to_device=0, kernel_read_bytes=payload)
    return dict(device_to_host=8 * keys + (payload if policy == "cpu-blocks" else 0),
                host_to_device=payload)
