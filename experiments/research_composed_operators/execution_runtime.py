"""Exact routing and placement controls for the composed FFNs."""

import torch
from torch import nn

from model import _router_top1, _swiglu


POLICIES = ("resident", "stage-copy", "cpu-blocks", "joint-copy")
CUDA_POLICIES = ("stage-pinned", "joint-pinned", "async-copy")


class RoutedFFN(nn.Module):
    def __init__(self, ffn, policy, dtype):
        super().__init__()
        self.cfg = ffn.cfg
        self.policy = policy
        self.w_gate, self.w_up, self.w_out = ffn.w_gate, ffn.w_up, ffn.w_out
        dual = hasattr(ffn, "router2")
        self.routers = nn.ModuleList((ffn.router1, ffn.router2) if dual else (ffn.router,))
        self.register_buffer("swap_idx", ffn.swap_idx if dual else None, persistent=False)
        tables = (ffn.blocks1, ffn.blocks2) if dual else (ffn.blocks,)
        bank = torch.stack(tuple(table.detach().to(device="cpu", dtype=dtype) for table in tables))
        if policy == "resident":
            self.register_buffer("bank", bank, persistent=False)
        else:
            # Kept as an ordinary tensor so module.to(cuda) leaves it on the host.
            self.bank = bank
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
        if self.policy == "resident":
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
        h = _swiglu(self.w_gate(x), self.w_up(x)).unflatten(-1, (
            self.cfg.n_groups, self.cfg.group_dim
        ))
        jointly_routed = self.policy in ("joint-copy", *CUDA_POLICIES)
        pinned_decode = self.policy in CUDA_POLICIES and x.is_cuda and x.numel() == x.shape[-1]
        if jointly_routed:
            routes = [self.route(x, router) for router in self.routers]
            ids = torch.stack([route[0] for route in routes]).to("cpu")
            selected = self.bank[self.host_stages, self.host_groups, ids]
            if pinned_decode:
                selected = selected.pin_memory()
            if not pinned_decode or self.policy == "joint-pinned":
                selected = selected.to(x.device)
            elif self.policy == "async-copy":
                in_flight = self.enqueue_stages(selected, x.device)
        for stage, router in enumerate(self.routers):
            if stage:
                h = h.flatten(-2).index_select(-1, self.swap_idx).reshape_as(h)
            if jointly_routed:
                if pinned_decode and self.policy == "async-copy":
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
                ids, weight = self.route(x, router)
                h = self.apply_stage(h, stage, ids) * weight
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


def install_policy(model, kind, dtype, *, policy):
    if kind not in ("single", "two", "two_no_swap") or policy not in (*POLICIES, *CUDA_POLICIES):
        raise ValueError("Unsupported model kind or execution policy")
    for layer in model.layers:
        layer.ffn = RoutedFFN(layer.ffn, policy, dtype)


def host_weight_bytes(model):
    return sum(
        layer.ffn.bank.numel() * layer.ffn.bank.element_size()
        for layer in model.layers
        if isinstance(layer.ffn, RoutedFFN) and layer.ffn.policy != "resident"
    )


def logical_transfer_bytes(model, dtype, policy):
    """Explicit FFN payload per incremental token on a CUDA device."""
    if policy in ("reference", "resident"):
        return dict(device_to_host=0, host_to_device=0)
    bytes_per_value = torch.empty((), dtype=dtype).element_size()
    keys = sum(len(layer.ffn.routers) * layer.ffn.cfg.n_groups for layer in model.layers)
    elements = sum(
        len(layer.ffn.routers) * layer.ffn.cfg.n_groups
        * layer.ffn.cfg.group_dim ** (1 if policy == "cpu-blocks" else 2)
        for layer in model.layers
    )
    payload = elements * bytes_per_value
    return dict(device_to_host=8 * keys + (payload if policy == "cpu-blocks" else 0),
                host_to_device=payload)
