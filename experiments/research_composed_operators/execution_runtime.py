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
    "staged-joint-pinned", "staged-async-copy", "mapped-pull", "mapped-serial", "mapped-hot",
    "mapped-hot-dedup", "mapped-hot-small", "mapped-hot-fused-input",
    "mapped-hot-paired-input", "mapped-hot-packed-input", "mapped-hot-compact", "mapped-dedup",
)
MAPPED_POLICY = "mapped-pull"
MAPPED_SERIAL_POLICY = "mapped-serial"
MAPPED_HOT_POLICY = "mapped-hot"
MAPPED_HOT_DEDUP_POLICY = "mapped-hot-dedup"
MAPPED_HOT_SMALL_POLICY = "mapped-hot-small"
MAPPED_HOT_FUSED_INPUT_POLICY = "mapped-hot-fused-input"
MAPPED_HOT_PAIRED_INPUT_POLICY = "mapped-hot-paired-input"
MAPPED_HOT_PACKED_INPUT_POLICY = "mapped-hot-packed-input"
MAPPED_HOT_COMPACT_POLICY = "mapped-hot-compact"
MAPPED_HOT_POLICIES = (
    MAPPED_HOT_POLICY, MAPPED_HOT_DEDUP_POLICY, MAPPED_HOT_SMALL_POLICY,
    MAPPED_HOT_FUSED_INPUT_POLICY, MAPPED_HOT_PAIRED_INPUT_POLICY, MAPPED_HOT_PACKED_INPUT_POLICY,
    MAPPED_HOT_COMPACT_POLICY,
)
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


class SharedMappedStaging:
    """Reusable decode and compact prefill weight staging across layers."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.storage = None
        self.compact_storage = None
        self.copy_streams = {}

    def shared_copy_stream(self, device, group=0):
        if group not in self.copy_streams:
            self.copy_streams[group] = torch.cuda.Stream(device=device)
        return self.copy_streams[group]

    def views(self, x, bank):
        batch, length = x.shape[:2]
        tokens = batch * length
        if tokens > self.capacity:
            return None
        stages, groups, _, width, _ = bank.shape
        if self.storage is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up shared mapped staging before CUDA Graph capture")
            self.storage = torch.empty((stages, self.capacity, groups, width, width),
                                       device=x.device, dtype=bank.dtype)
        return [space[:tokens].view(batch, length, groups, width, width) for space in self.storage]

    def compact_views(self, x, bank, *, single=False):
        if self.compact_storage is None:
            shape = (1 if single else bank.shape[0], *bank.shape[1:])
            self.compact_storage = torch.empty(shape, device=x.device, dtype=bank.dtype)
        if single:
            return (self.compact_storage[0],) * bank.shape[0]
        return self.compact_storage.unbind(0)


class RoutedFFN(nn.Module):
    def __init__(self, ffn, policy, dtype, *, hot_keys=None):
        super().__init__()
        self.cfg = ffn.cfg
        self.policy = policy
        self.w_out = ffn.w_out
        pre_fused = hasattr(ffn, "input_and_route_weight")
        dual = pre_fused or hasattr(ffn, "router2")
        routers = () if pre_fused else (ffn.router1, ffn.router2) if dual else (ffn.router,)
        self.stages = 2 if pre_fused else len(routers)
        self.fused_input = policy in (MAPPED_HOT_FUSED_INPUT_POLICY, MAPPED_HOT_PAIRED_INPUT_POLICY,
                                      MAPPED_HOT_PACKED_INPUT_POLICY)
        self.fused_router = policy in ("resident-fused-router", "resident-fused-projections") and dual
        self.fused_projections = policy == "resident-fused-projections"
        if policy == EXCHANGE_POLICY:
            if not dual:
                raise ValueError("Fused exchange requires a two-stage FFN")
            from composed_cuda import project_exchange

            self.project_exchange = project_exchange
        if self.fused_input:
            fused_weight = (ffn.input_and_route_weight.detach() if pre_fused else torch.cat(
                (ffn.w_gate.weight.detach(), ffn.w_up.weight.detach(),
                 *(router.weight.detach() for router in routers))
            ))
            self.register_buffer("input_and_route_weight", fused_weight, persistent=False)
        elif self.fused_router:
            self.register_buffer("router_weight", torch.cat(
                tuple(router.weight.detach() for router in routers)
            ), persistent=False)
        else:
            self.routers = nn.ModuleList(routers)
        if self.fused_projections:
            self.register_buffer("input_weight", torch.cat(
                (ffn.w_gate.weight.detach(), ffn.w_up.weight.detach())
            ), persistent=False)
        elif not self.fused_input:
            self.w_gate, self.w_up = ffn.w_gate, ffn.w_up
        self.register_buffer("swap_idx", ffn.swap_idx if dual else None, persistent=False)
        tables = (ffn.blocks1, ffn.blocks2) if dual else (ffn.blocks,)
        bank = torch.stack(tuple(table.detach().to(device="cpu", dtype=dtype) for table in tables))
        if policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY, *MAPPED_HOT_POLICIES, MAPPED_DEDUP_POLICY):
            bank = bank.pin_memory()
        if policy in RESIDENT_POLICIES:
            self.register_buffer("bank", bank, persistent=False)
        else:
            # Kept as an ordinary tensor so module.to(cuda) leaves it on the host.
            self.bank = bank
        if policy in MAPPED_HOT_POLICIES:
            if dtype != torch.bfloat16 or hot_keys is None:
                raise ValueError("mapped-hot requires BF16 and explicit hot candidate keys")
            keys = torch.as_tensor(hot_keys, dtype=torch.int64).flatten()
            bank_blocks = bank.size(0) * bank.size(1) * bank.size(2)
            if (keys.numel() == 0 or keys.unique().numel() != keys.numel()
                    or keys.min() < 0 or keys.max() >= bank_blocks):
                raise ValueError("Invalid hot candidate layout")
            self.all_hot = keys.numel() == bank_blocks
            slots = torch.full(bank.shape[:3], -1, dtype=torch.int32)
            slots.flatten()[keys] = torch.arange(keys.numel(), dtype=torch.int32)
            hot = bank.reshape(bank_blocks, *bank.shape[-2:]).index_select(0, keys)
            self.register_buffer("hot_bank", hot, persistent=False)
            self.register_buffer("hot_slots", slots, persistent=False)
        if policy == MAPPED_HOT_PACKED_INPUT_POLICY:
            from bf16_row_codec import WIDTH, encode_rows, extension

            if bank.size(-1) != WIDTH:
                raise ValueError("Packed mapped delivery requires width-256 matrices")
            packed, offsets = encode_rows(bank.view(-1, WIDTH))
            if packed.numel() >= torch.iinfo(torch.int32).max:
                raise ValueError("Packed bank exceeds the device offset range")
            self.packed_bank = packed.pin_memory()
            self.register_buffer("packed_offsets", offsets[:-1].to(torch.int32), persistent=False)
            self.select_packed = extension().select_rows
            self.codec_mode = {"row": 1, "1": 1, "warp": 2}.get(
                os.environ.get("MICRO_AB_CODEC_COALESCE"), 0
            )
        groups = torch.arange(self.cfg.n_groups)
        self.register_buffer("groups", groups, persistent=False)
        self.host_groups = groups
        self.host_stages = torch.arange(len(tables)).view(-1, 1, 1, 1)
        self.copy_stream = None
        self.copy_stream_group = 0
        self.shared_staging = None
        self.prefill_tile = int(os.environ.get("MICRO_AB_PREFILL_TILE", "0")) if self.fused_input else 0
        self.grouped_prefill = self.fused_input and os.environ.get("MICRO_AB_GROUPED_PREFILL") == "1"
        self.direct_hot_prefill = self.grouped_prefill and os.environ.get("MICRO_AB_DIRECT_HOT_PREFILL") == "1"
        self.shared_prefill = self.grouped_prefill and os.environ.get("MICRO_AB_SHARED_PREFILL") == "1"
        self.single_prefill_arena = (self.shared_prefill and
                                     os.environ.get("MICRO_AB_SINGLE_PREFILL_ARENA") == "1")
        self.indirect_decode = (policy == MAPPED_HOT_FUSED_INPUT_POLICY and
                                os.environ.get("MICRO_AB_INDIRECT_DECODE") == "1")
        self.fused_decode_router = self.fused_input and os.environ.get("MICRO_AB_FUSED_DECODE_ROUTER") == "1"
        self.fused_decode_exchange = (self.fused_input and self.stages == 2 and
                                      os.environ.get("MICRO_AB_FUSED_DECODE_EXCHANGE") == "1")
        self.triton_decode_mv = self.fused_input and os.environ.get("MICRO_AB_TRITON_DECODE_MV") == "1"
        self.triton_swiglu = self.fused_input and os.environ.get("MICRO_AB_TRITON_SWIGLU") == "1"

    def route(self, x, router):
        logits = router(x).unflatten(-1, (self.cfg.n_groups, self.cfg.n_candidates))
        prob, ids = _router_top1(logits, self.cfg.router_temp)
        return ids, prob.gather(-1, ids.unsqueeze(-1))

    def prefetch_vertical_a(self, route):
        """Issue the next layer's A delivery while the preceding layer runs.

        This path owns a separate output allocation so the existing shared
        staging arena cannot be overwritten by the preceding layer's B copy.
        The caller uses it only for short incremental decode requests.
        """
        if self.policy != MAPPED_HOT_FUSED_INPUT_POLICY:
            return
        from mapped_hot import select_mapped_hot

        ids = route[0]
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(device=ids.device)
        self.copy_stream.wait_stream(torch.cuda.current_stream(ids.device))
        with torch.cuda.stream(self.copy_stream):
            weights = select_mapped_hot(
                self.bank, ids, 0, self.hot_bank, self.hot_slots,
                dedup=True, small_batch=True,
            )
            ready = self.copy_stream.record_event()
        if getattr(self, "_vertical_pending_a", None) is not None:
            raise RuntimeError("The previous vertical A delivery was not consumed")
        self._vertical_pending_a = weights, ready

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

    def multiply_compact(self, h, bank, routes):
        groups, width = h.shape[-2:]
        values = h.reshape(-1, 1, groups, width)
        routes = routes.reshape(-1, 1, groups)
        chunks = []
        for hidden, ids in zip(values.split(self.prefill_tile), routes.split(self.prefill_tile)):
            selected = bank[self.groups, ids]
            chunks.append(self.multiply(hidden, selected))
        return torch.cat(chunks).view_as(h)

    def forward(self, x, *, carried=None, next_ffn=None, early_prefetch=False):
        vertical = carried is not None or next_ffn is not None
        if vertical and self.stages != 2:
            raise ValueError("Vertical routing requires a two-stage A/B FFN")
        if early_prefetch and not vertical:
            raise ValueError("Early A delivery requires vertical routing")
        if self.fused_input and not x.is_cuda:
            raise ValueError("mapped-hot-fused-input requires CUDA")
        jointly_routed = self.policy in ("joint-copy", *CUDA_POLICIES)
        pinned_decode = self.policy in CUDA_POLICIES and x.is_cuda and x.ndim == 3 and x.size(1) == 1
        early_async = pinned_decode and self.policy == "staged-async-copy"
        mapped_pull = self.policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY, *MAPPED_HOT_POLICIES, MAPPED_DEDUP_POLICY) and x.is_cuda
        tiled_prefill = self.prefill_tile > 0 and x.size(0)*x.size(1) > self.prefill_tile
        direct_hot_prefill = tiled_prefill and self.direct_hot_prefill
        single_prefill = (tiled_prefill and self.single_prefill_arena and self.stages == 2 and
                          self.shared_staging is not None and
                          not (direct_hot_prefill and self.all_hot))
        use_indirect = self.indirect_decode and not tiled_prefill and x.size(1) == 1 and 2 <= x.size(0) <= 4
        fuse_exchange = self.fused_decode_exchange and not tiled_prefill and x.size(0)*x.size(1) <= 4
        if mapped_pull:
            if self.policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY, MAPPED_DEDUP_POLICY):
                from mapped_bank import select_mapped, select_mapped_dedup
            else:
                from mapped_hot import select_mapped_hot

            if self.fused_input:
                d = self.cfg.d_model
                projected = F.linear(x, self.input_and_route_weight)
                gate, up, logits = projected.split((d, d, projected.size(-1) - 2*d), dim=-1)
                logits = logits.unflatten(-1, (self.stages, self.cfg.n_groups, self.cfg.n_candidates))
                if self.fused_decode_router and not tiled_prefill and x.size(0)*x.size(1) <= 4:
                    from composed_cuda import top1_score

                    route_ids, route_scores = top1_score(logits, self.cfg.router_temp)
                else:
                    prob, route_ids = _router_top1(logits, self.cfg.router_temp)
                    route_scores = prob.gather(-1, route_ids.unsqueeze(-1))
                routes = [(route_ids[..., stage, :], route_scores[..., stage, :, :])
                          for stage in range(self.stages)]
            else:
                routes = [self.route(x, router) for router in self.routers]
            if vertical:
                if carried is not None:
                    routes[0] = carried
                if (early_prefetch and next_ffn is not None and x.size(1) == 1
                        and x.size(0) <= 4):
                    next_ffn.prefetch_vertical_a(routes[1])
            if self.copy_stream is None:
                self.copy_stream = (self.shared_staging.shared_copy_stream(x.device, self.copy_stream_group)
                                    if self.shared_staging is not None and
                                    (os.environ.get("MICRO_AB_SHARED_COPY_STREAM") == "1" or
                                     int(os.environ.get("MICRO_AB_COPY_STREAM_POOL", "0")) > 0) else
                                    torch.cuda.Stream(device=x.device))
            self.copy_stream.wait_stream(torch.cuda.current_stream(x.device))
            pending_a = getattr(self, "_vertical_pending_a", None) if vertical else None
            if pending_a is not None:
                if tiled_prefill or self.policy != MAPPED_HOT_FUSED_INPUT_POLICY:
                    raise RuntimeError("Early A delivery is only valid for short mapped decode")
                self._vertical_pending_a = None
            mapped_weights = [pending_a[0]] if pending_a is not None else []
            mapped_ready = [pending_a[1]] if pending_a is not None else []
            paired = (self.policy == MAPPED_HOT_PAIRED_INPUT_POLICY and self.stages == 2
                      and x.size(0) == x.size(1) == 1)
            staging = self.shared_staging.views(x, self.bank) if self.shared_staging else None
            if staging is None:
                staging = [None] * self.stages
            compact_staging = [None] * self.stages
            if tiled_prefill and self.shared_prefill and self.shared_staging is not None:
                if not (direct_hot_prefill and self.all_hot):
                    # This layer's copy stream already waits for the previous
                    # layer's compute, including its last read of this arena.
                    compact_staging = self.shared_staging.compact_views(
                        x, self.bank, single=single_prefill)
            with torch.cuda.stream(self.copy_stream):
                if paired:
                    weights = select_mapped_hot(self.bank, route_ids.reshape(2, 1, -1), -1,
                                                self.hot_bank, self.hot_slots)
                    mapped_weights.extend(weights.split(1))
                    mapped_ready.extend((self.copy_stream.record_event(),) * self.stages)
                for stage, route in enumerate(
                    () if paired else routes[:1] if (self.policy == MAPPED_SERIAL_POLICY or
                                                     single_prefill) else routes
                ):
                    if stage == 0 and pending_a is not None:
                        continue
                    if direct_hot_prefill and self.all_hot:
                        weights = self.hot_bank
                    elif use_indirect:
                        from mapped_hot import select_indirect

                        weights = select_indirect(self.bank, route[0], stage, self.hot_bank,
                                                  self.hot_slots, staging[stage])
                    elif (self.policy == MAPPED_HOT_PACKED_INPUT_POLICY and not tiled_prefill and
                            route[0].size(0) * route[0].size(1) <= 16):
                        weights = self.select_packed(self.packed_bank, self.packed_offsets,
                                                     route[0].contiguous(), stage,
                                                     self.hot_bank, self.hot_slots, staging[stage],
                                                     self.codec_mode)
                    elif self.policy in MAPPED_HOT_POLICIES:
                        weights = select_mapped_hot(
                            self.bank, route[0], stage, self.hot_bank, self.hot_slots,
                            dedup=self.policy in (MAPPED_HOT_DEDUP_POLICY, MAPPED_HOT_SMALL_POLICY,
                                                 MAPPED_HOT_FUSED_INPUT_POLICY,
                                                 MAPPED_HOT_PAIRED_INPUT_POLICY,
                                                 MAPPED_HOT_PACKED_INPUT_POLICY),
                            compact=self.policy == MAPPED_HOT_COMPACT_POLICY or tiled_prefill,
                            small_batch=self.policy in (MAPPED_HOT_SMALL_POLICY,
                                                        MAPPED_HOT_FUSED_INPUT_POLICY,
                                                        MAPPED_HOT_PAIRED_INPUT_POLICY),
                            staging=compact_staging[stage] if tiled_prefill else staging[stage],
                            cold_only=direct_hot_prefill,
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
        elif not self.fused_input:
            gate, up = self.w_gate(x), self.w_up(x)
        if self.triton_swiglu and not tiled_prefill and x.size(0)*x.size(1) <= 4:
            from composed_cuda import swiglu_projected

            h = swiglu_projected(projected, self.cfg.d_model)
        else:
            h = _swiglu(gate, up)
        h = h.unflatten(-1, (self.cfg.n_groups, self.cfg.group_dim))
        if self.policy == EXCHANGE_POLICY:
            routes = [self.route(x, router) for router in self.routers]
            ids = torch.stack([route[0] for route in routes], dim=-2)
            scores = torch.stack([route[1] for route in routes], dim=-3)
            h = self.project_exchange(h, self.bank, ids, scores, self.swap_idx)
            return self.w_out(h.flatten(-2))
        if vertical and not mapped_pull and not jointly_routed:
            routes = [carried if carried is not None else self.route(x, self.routers[0]),
                      self.route(x, self.routers[1])]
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
            if stage and not fuse_exchange:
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
                elif stage == 1 and single_prefill:
                    # A and B reuse one compact GPU table. Wait until A's
                    # final compute before B overwrites the table.
                    self.copy_stream.wait_stream(stream)
                    with torch.cuda.stream(self.copy_stream):
                        weights = select_mapped_hot(
                            self.bank, routes[stage][0], stage, self.hot_bank, self.hot_slots,
                            dedup=True, compact=True, small_batch=True,
                            staging=compact_staging[stage], cold_only=direct_hot_prefill)
                        mapped_weights.append(weights)
                        mapped_ready.append(self.copy_stream.record_event())
                stream.wait_event(mapped_ready[stage])
                weights = mapped_weights[stage]
                if use_indirect:
                    from mapped_hot import project_indirect

                    pointers, storage = weights
                    pointers.record_stream(stream)
                    storage.record_stream(stream)
                    h = project_indirect(h, pointers)
                elif tiled_prefill:
                    weights.record_stream(stream)
                    if self.grouped_prefill:
                        from grouped_prefill import project_grouped

                        if direct_hot_prefill:
                            h = project_grouped(h, None if self.all_hot else weights, routes[stage][0],
                                                hot=self.hot_bank, slots=self.hot_slots[stage])
                        else:
                            h = project_grouped(h, weights, routes[stage][0])
                    else:
                        h = self.multiply_compact(h, mapped_weights[stage], routes[stage][0])
                elif self.policy == MAPPED_HOT_COMPACT_POLICY:
                    from composed_cuda import project_compact

                    weights.record_stream(stream)
                    h = project_compact(h, mapped_weights[stage], routes[stage][0])
                elif self.triton_decode_mv and x.size(1) == 1 and x.size(0) <= 4:
                    from composed_cuda import project_selected

                    weights.record_stream(stream)
                    h = project_selected(h.contiguous(), weights)
                else:
                    weights.record_stream(stream)
                    h = self.multiply(h, weights)
                if fuse_exchange and stage == 0:
                    from composed_cuda import scale_exchange

                    h = scale_exchange(h, routes[stage][1], self.swap_idx)
                else:
                    h = h * routes[stage][1]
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
                    stage_ids, weight = (routes[stage] if vertical else
                                         self.route(x, self.routers[stage]))
                h = self.apply_stage(h, stage, stage_ids) * weight
        output = self.w_out(h.flatten(-2))
        return (output, routes[1]) if vertical else output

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
            a_candidates = self.cfg.n_candidates if self.blocks1.ndim == 3 else self.blocks1.shape[1]
            a_logits = self.router1(x).unflatten(-1, (self.cfg.n_groups, a_candidates))
            a_probabilities, a_ids = _router_top1(a_logits, self.cfg.router_temp)
            a_weight = a_probabilities.gather(-1, a_ids.unsqueeze(-1))
            if self.blocks1.ndim == 3:
                first = torch.einsum("bsgi,gio->bsgo", hidden, self.blocks1) * a_weight
            else:
                a_selected = self.blocks1[self.groups, a_ids]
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
    if kind in ("two_shared_a", "two_routed_shared_a", "two_a4"):
        for layer in model.layers:
            layer.ffn = SharedARoutedFFN(layer.ffn, policy, dtype)
        return
    if kind not in ("single", "two", "two_no_swap") or policy not in (
        *POLICIES, *CUDA_POLICIES, *FUSED_POLICIES, GRAPH_POLICY
    ):
        raise ValueError("Unsupported model kind or execution policy")
    layout = None
    if policy in MAPPED_HOT_POLICIES:
        path = os.environ.get("MICRO_HOT_LAYOUT")
        if not path:
            raise ValueError("Set MICRO_HOT_LAYOUT to a fitted static-hot NPZ")
        with np.load(path, allow_pickle=False) as archive:
            layout = archive["selected"].copy()
        if layout.ndim != 2 or layout.shape[0] != len(model.layers) or layout.dtype.kind not in "iu":
            raise ValueError("Hot layout layer count does not match model")
    capacity = int(os.environ.get("MICRO_AB_SHARED_STAGING", "0"))
    copy_stream_pool = int(os.environ.get("MICRO_AB_COPY_STREAM_POOL", "0"))
    if copy_stream_pool < 0:
        raise ValueError("MICRO_AB_COPY_STREAM_POOL must be nonnegative")
    staging = (SharedMappedStaging(capacity) if capacity > 0 and policy in
               (MAPPED_HOT_FUSED_INPUT_POLICY, MAPPED_HOT_PACKED_INPUT_POLICY) else None)
    for index, layer in enumerate(model.layers):
        keys = None if layout is None else layout[index][layout[index] != -1]
        ffn = RoutedFFN(layer.ffn, "resident" if policy == GRAPH_POLICY else policy,
                        dtype, hot_keys=keys)
        ffn.shared_staging = staging
        if copy_stream_pool:
            ffn.copy_stream_group = index % copy_stream_pool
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
    if policy in MAPPED_HOT_POLICIES:
        return dict(device_to_host=0, host_to_device=0,
                    kernel_read_bytes_upper_bound=payload)
    if policy in (MAPPED_POLICY, MAPPED_SERIAL_POLICY):
        return dict(device_to_host=0, host_to_device=0, kernel_read_bytes=payload)
    return dict(device_to_host=8 * keys + (payload if policy == "cpu-blocks" else 0),
                host_to_device=payload)
