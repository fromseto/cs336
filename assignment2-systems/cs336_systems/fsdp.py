from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from cs336_basics.model import Embedding as BasicsEmbedding
from cs336_basics.model import Linear as BasicsLinear

SHARDED_MODULE_TYPES = (BasicsLinear, BasicsEmbedding, nn.Linear, nn.Embedding)


@dataclass
class _ShardMeta:
    index: int
    name: str
    module: nn.Module
    param: nn.Parameter
    orig_shape: tuple[int, ...]
    orig_numel: int
    shard_numel: int
    padded_numel: int
    shard_shape: tuple[int, ...]
    master_dtype: torch.dtype
    shard: torch.Tensor
    # Active in-flight or materialized gathered weight state:
    # (work_handle | None, gather_flat_buf, send_buf_ref)
    pending_gather: tuple[dist.Work | None, torch.Tensor, torch.Tensor] | None = None
    active_full_weight: torch.Tensor | None = None
    active_storage_ptr: int = 0


@dataclass
class _PendingGradSync:
    param: nn.Parameter
    meta: _ShardMeta | None  # None for replicated parameters (e.g. RMSNorm, bias)
    handle: dist.Work | None
    recv_buf: torch.Tensor | None
    send_buf: torch.Tensor | None  # Keep alive until handle.wait() prevents allocator reuse race


class FSDP(nn.Module):
    """
    Fully-Sharded Data Parallel (FSDP) wrapper for single-node multi-process training.

    - Shards the `weight` parameter of every `Linear` and `Embedding` layer (`1 / world_size` per rank)
      while keeping smaller parameters (e.g., `RMSNorm` weights, biases) replicated and synced via
      async `all_reduce`.
    - Keeps master weight shards and optimizer gradients/updates in each parameter's original dtype
      (typically `torch.float32`). When `compute_dtype` is provided, casts shards to `compute_dtype`
      before `all_gather`, forward/backward compute, and `reduce_scatter`.
    - Forward prefetching: starts async `all_gather` for layer `i + 2` immediately after layer `i`
      completes its forward pass (so at most 2 layers' gathered weights are in-flight/live at once).
    - Backward prefetching: starts async `all_gather` in reverse order and frees each gathered weight
      immediately once its gradient hook launches async `reduce_scatter`.
    """

    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype

        if dist.is_available() and dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
        else:
            self.world_size = 1
            self.rank = 0

        self._metas: list[_ShardMeta] = []
        self._param_id_to_meta: dict[int, _ShardMeta] = {}
        self._active_storage_to_meta: dict[int, _ShardMeta] = {}
        self._hook_handles: list[Any] = []
        self._pending_grad_syncs: list[_PendingGradSync] = []

        # Optional per-layer forward prefetch wait telemetry (CUDA events, off by default)
        self.record_prefetch_stats: bool = False
        self.last_fwd_wait_ms: list[tuple[str, float]] = []

        # 1. Ensure all ranks start from identical parameters & buffers before sharding.
        self._broadcast_initial_state()

        # 2. Identify Linear / Embedding weight tensors and replace param.data with 1/N master shards.
        self._shard_eligible_layers()

        # 3. Register forward, backward-pre, and post-accumulate-grad hooks (using weakref).
        self._register_hooks()

    def _is_distributed(self) -> bool:
        return self.world_size > 1 and dist.is_available() and dist.is_initialized()

    def _broadcast_initial_state(self) -> None:
        if not self._is_distributed():
            return
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param.data, src=0)
            for buf in self.module.buffers():
                dist.broadcast(buf.data, src=0)

    def _shard_eligible_layers(self) -> None:
        seen_param_ids: set[int] = set()
        for mod_name, mod in self.module.named_modules():
            if not isinstance(mod, SHARDED_MODULE_TYPES):
                continue
            weight = getattr(mod, "weight", None)
            if not isinstance(weight, nn.Parameter):
                continue
            pid = id(weight)
            if pid in seen_param_ids:
                continue
            seen_param_ids.add(pid)

            orig_shape = tuple(weight.shape)
            orig_numel = weight.numel()
            master_dtype = weight.dtype

            if self.world_size > 1:
                shard_numel = math.ceil(orig_numel / self.world_size)
                padded_numel = shard_numel * self.world_size
                flat = weight.data.contiguous().view(-1)
                start = self.rank * shard_numel
                end = start + shard_numel
                if end <= orig_numel:
                    shard_1d = flat[start:end].clone()
                else:
                    shard_1d = torch.zeros(shard_numel, dtype=master_dtype, device=weight.device)
                    valid = max(0, orig_numel - start)
                    if valid > 0:
                        shard_1d[:valid].copy_(flat[start : start + valid])

                if orig_shape[0] % self.world_size == 0 and padded_numel == orig_numel:
                    shard_shape = (orig_shape[0] // self.world_size, *orig_shape[1:])
                else:
                    shard_shape = (shard_numel,)
                shard = shard_1d.view(shard_shape)
                # .clone() / torch.zeros() owns fresh 1/N storage so the full weight tensor can be freed.
                weight.data = shard
            else:
                shard_numel = orig_numel
                padded_numel = orig_numel
                shard_shape = orig_shape
                shard = weight.data

            meta = _ShardMeta(
                index=len(self._metas),
                name=f"{mod_name}.weight" if mod_name else "weight",
                module=mod,
                param=weight,
                orig_shape=orig_shape,
                orig_numel=orig_numel,
                shard_numel=shard_numel,
                padded_numel=padded_numel,
                shard_shape=shard_shape,
                master_dtype=master_dtype,
                shard=shard,
            )
            self._metas.append(meta)
            self._param_id_to_meta[pid] = meta

    def _comm_dtype(self, meta: _ShardMeta) -> torch.dtype:
        return self.compute_dtype if self.compute_dtype is not None else meta.master_dtype

    def _start_all_gather(self, meta: _ShardMeta) -> None:
        if meta.pending_gather is not None or meta.active_full_weight is not None:
            return
        comm_dt = self._comm_dtype(meta)
        # Always pull latest master shard (in case optimizer replaced param.data in-place).
        shard_flat = meta.shard.contiguous().view(-1)
        send_buf = shard_flat.to(dtype=comm_dt) if shard_flat.dtype != comm_dt else shard_flat

        if not self._is_distributed():
            meta.pending_gather = (None, send_buf, send_buf)
            return

        gather_buf = torch.empty(meta.padded_numel, dtype=comm_dt, device=send_buf.device)
        handle = dist.all_gather_into_tensor(gather_buf, send_buf, async_op=True)
        meta.pending_gather = (handle, gather_buf, send_buf)

    def _finish_all_gather(self, meta: _ShardMeta, track_wait: bool = False) -> None:
        if meta.active_full_weight is not None:
            meta.param.data = meta.active_full_weight
            return
        if meta.pending_gather is None:
            self._start_all_gather(meta)
        assert meta.pending_gather is not None
        handle, gather_buf, _send_buf = meta.pending_gather
        meta.pending_gather = None

        if handle is not None:
            if track_wait and self.record_prefetch_stats and gather_buf.is_cuda:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                handle.wait()
                ev1.record()
                ev1.synchronize()
                self.last_fwd_wait_ms.append((meta.name, float(ev0.elapsed_time(ev1))))
            else:
                handle.wait()

        full_weight = gather_buf[: meta.orig_numel].view(meta.orig_shape)
        meta.active_full_weight = full_weight
        ptr = full_weight.untyped_storage().data_ptr()
        meta.active_storage_ptr = ptr
        if ptr:
            self._active_storage_to_meta[ptr] = meta
        meta.param.data = full_weight

    def _free_gathered_weight(self, meta: _ShardMeta) -> None:
        meta.param.data = meta.shard
        if meta.active_storage_ptr:
            self._active_storage_to_meta.pop(meta.active_storage_ptr, None)
            meta.active_storage_ptr = 0
        meta.active_full_weight = None
        if meta.pending_gather is not None:
            handle, _, _ = meta.pending_gather
            if handle is not None:
                handle.wait()
            meta.pending_gather = None

    def _drain_completed_grad_syncs(self) -> None:
        """Finalize and release send/recv buffers for any reduce-scatter/all-reduce already completed."""
        still_pending: list[_PendingGradSync] = []
        for item in self._pending_grad_syncs:
            if item.handle is None or item.handle.is_completed():
                if item.handle is not None:
                    item.handle.wait()
                if item.meta is not None and item.recv_buf is not None:
                    grad_shard = item.recv_buf.view(item.meta.shard_shape)
                    if grad_shard.dtype != item.meta.master_dtype:
                        grad_shard = grad_shard.to(dtype=item.meta.master_dtype)
                    item.param.grad = grad_shard
                elif item.param.grad is not None and item.param.grad.dtype != item.param.data.dtype:
                    item.param.grad = item.param.grad.to(dtype=item.param.data.dtype)
            else:
                still_pending.append(item)
        self._pending_grad_syncs = still_pending

    def _prepare_module_backward(self, layer_idx: int) -> None:
        m = self._metas[layer_idx]
        if layer_idx == len(self._metas) - 1 and layer_idx - 1 >= 0:
            self._start_all_gather(self._metas[layer_idx - 1])
        self._finish_all_gather(m, track_wait=False)
        m.param.grad = None

    def _register_hooks(self) -> None:
        self_ref = weakref.ref(self)

        for meta in self._metas:
            idx = meta.index
            is_embedding = isinstance(meta.module, (BasicsEmbedding, nn.Embedding))

            def _make_fwd_pre(layer_idx: int):
                def _fwd_pre(_mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
                    owner = self_ref()
                    if owner is None:
                        return
                    m = owner._metas[layer_idx]
                    m.shard = m.param.data if m.active_full_weight is None else m.shard
                    owner._finish_all_gather(m, track_wait=True)

                return _fwd_pre

            def _make_fwd_post(layer_idx: int, attach_output_bwd_hook: bool):
                def _fwd_post(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                    owner = self_ref()
                    if owner is None:
                        return
                    m = owner._metas[layer_idx]
                    # Free this layer's gathered full weight immediately after forward use.
                    owner._free_gathered_weight(m)
                    # For Embedding (integer inputs with requires_grad=False), hook the output tensor
                    # directly instead of register_full_backward_pre_hook to avoid PyTorch UserWarning.
                    if attach_output_bwd_hook and isinstance(output, torch.Tensor) and output.requires_grad:
                        def _out_grad_hook(_grad: torch.Tensor) -> None:
                            own = self_ref()
                            if own is not None:
                                own._prepare_module_backward(layer_idx)

                        output.register_hook(_out_grad_hook)
                    # Prefetch the layer two ahead ("after the layer two before the current one completes").
                    next_idx = layer_idx + 2
                    if next_idx < len(owner._metas):
                        owner._start_all_gather(owner._metas[next_idx])

                return _fwd_post

            def _make_bwd_pre(layer_idx: int):
                def _bwd_pre(_mod: nn.Module, _grad_outputs: tuple[Any, ...]) -> None:
                    owner = self_ref()
                    if owner is not None:
                        owner._prepare_module_backward(layer_idx)

                return _bwd_pre

            def _make_sharded_grad_hook(layer_idx: int):
                def _grad_hook(param: nn.Parameter) -> None:
                    owner = self_ref()
                    if owner is None:
                        return
                    # Free already-completed reduce-scatter full_grad send buffers so peak VRAM stays low.
                    owner._drain_completed_grad_syncs()
                    m = owner._metas[layer_idx]
                    full_grad = param.grad
                    # Restore sharded FP32 master weight immediately & release full gathered weight.
                    owner._free_gathered_weight(m)
                    param.grad = None

                    # Prefetch the layer two before in backward order.
                    prev_idx = layer_idx - 2
                    if prev_idx >= 0:
                        owner._start_all_gather(owner._metas[prev_idx])

                    if full_grad is None:
                        return

                    comm_dt = owner._comm_dtype(m)
                    grad_flat = full_grad.detach().contiguous().view(-1)
                    if grad_flat.dtype != comm_dt:
                        grad_flat = grad_flat.to(dtype=comm_dt)

                    if not owner._is_distributed():
                        owner._pending_grad_syncs.append(
                            _PendingGradSync(param=param, meta=m, handle=None, recv_buf=grad_flat, send_buf=grad_flat)
                        )
                        return

                    if m.padded_numel > m.orig_numel:
                        send_buf = torch.zeros(m.padded_numel, dtype=comm_dt, device=grad_flat.device)
                        send_buf[: m.orig_numel].copy_(grad_flat)
                    else:
                        send_buf = grad_flat

                    recv_buf = torch.empty(m.shard_numel, dtype=comm_dt, device=send_buf.device)
                    handle = dist.reduce_scatter_tensor(recv_buf, send_buf, op=dist.ReduceOp.AVG, async_op=True)
                    owner._pending_grad_syncs.append(
                        _PendingGradSync(param=param, meta=m, handle=handle, recv_buf=recv_buf, send_buf=send_buf)
                    )

                return _grad_hook

            self._hook_handles.append(meta.module.register_forward_pre_hook(_make_fwd_pre(idx)))
            self._hook_handles.append(meta.module.register_forward_hook(_make_fwd_post(idx, is_embedding)))
            if not is_embedding:
                self._hook_handles.append(meta.module.register_full_backward_pre_hook(_make_bwd_pre(idx)))
            if meta.param.requires_grad:
                self._hook_handles.append(meta.param.register_post_accumulate_grad_hook(_make_sharded_grad_hook(idx)))

        # Replicated (non-sharded) parameters (e.g., RMSNorm weights, biases): sync via async all_reduce.
        for param in self.module.parameters():
            if not param.requires_grad or id(param) in self._param_id_to_meta:
                continue

            def _replicated_grad_hook(p: nn.Parameter) -> None:
                owner = self_ref()
                if owner is None or p.grad is None:
                    return
                if not owner._is_distributed():
                    return
                handle = dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True)
                owner._pending_grad_syncs.append(
                    _PendingGradSync(param=p, meta=None, handle=handle, recv_buf=None, send_buf=None)
                )

            self._hook_handles.append(param.register_post_accumulate_grad_hook(_replicated_grad_hook))

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        self.last_fwd_wait_ms.clear()
        # Refresh shard references before forward in case an optimizer swapped param.data.
        for meta in self._metas:
            if meta.active_full_weight is None:
                meta.shard = meta.param.data

        # Kick off prefetch for the first two layers (which have no layer i-2 before them);
        # all subsequent layers k >= 2 start gathering only after layer k-2 finishes forward.
        if len(self._metas) >= 1:
            self._start_all_gather(self._metas[0])
        if len(self._metas) >= 2:
            self._start_all_gather(self._metas[1])

        self_ref = weakref.ref(self)

        def _pack_hook(tensor: torch.Tensor) -> Any:
            owner = self_ref()
            if owner is not None and owner._is_distributed() and tensor.numel() > 0:
                ptr = tensor.untyped_storage().data_ptr()
                meta = owner._active_storage_to_meta.get(ptr)
                if meta is not None and meta.active_full_weight is not None and tensor.dtype == meta.active_full_weight.dtype:
                    # Drop the strong reference to the gathered weight storage (e.g., weight.t() saved by einsum/mm)
                    # so forward_post_hook actually frees the gathered GPU memory immediately.
                    return (
                        "__fsdp_weight__",
                        meta.index,
                        tuple(tensor.shape),
                        tuple(tensor.stride()),
                        int(tensor.storage_offset()),
                    )
            return tensor

        def _unpack_hook(packed: Any) -> torch.Tensor:
            if isinstance(packed, tuple) and len(packed) == 5 and packed[0] == "__fsdp_weight__":
                _, layer_idx, shape, stride, offset = packed
                owner = self_ref()
                assert owner is not None
                meta = owner._metas[layer_idx]
                if meta.active_full_weight is None:
                    owner._finish_all_gather(meta, track_wait=False)
                assert meta.active_full_weight is not None
                view = torch.empty(0, dtype=meta.active_full_weight.dtype, device=meta.active_full_weight.device)
                return view.set_(meta.active_full_weight.untyped_storage(), offset, shape, stride)
            return packed

        with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
            return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        """Wait for all async reduce-scatters and all-reduces, finalizing FP32 sharded gradients."""
        try:
            for item in self._pending_grad_syncs:
                if item.handle is not None:
                    item.handle.wait()
                if item.meta is not None and item.recv_buf is not None:
                    grad_shard = item.recv_buf.view(item.meta.shard_shape)
                    if grad_shard.dtype != item.meta.master_dtype:
                        grad_shard = grad_shard.to(dtype=item.meta.master_dtype)
                    item.param.grad = grad_shard
                elif item.param.grad is not None and item.param.grad.dtype != item.param.data.dtype:
                    item.param.grad = item.param.grad.to(dtype=item.param.data.dtype)
        finally:
            self._pending_grad_syncs.clear()
            for meta in self._metas:
                self._free_gathered_weight(meta)

    @torch.no_grad()
    def gather_full_params(self) -> dict[str, torch.Tensor]:
        """Reconstruct full unsharded master parameters (keys match `self.module.named_parameters()`)."""
        full_state: dict[str, torch.Tensor] = {}
        for name, param in self.module.named_parameters():
            meta = self._param_id_to_meta.get(id(param))
            if meta is None:
                full_state[name] = param.data.detach().clone()
                continue

            shard = meta.shard if meta.active_full_weight is not None else param.data
            shard_flat = shard.detach().contiguous().view(-1)
            if not self._is_distributed():
                full_state[name] = shard_flat[: meta.orig_numel].view(meta.orig_shape).clone()
            else:
                gather_buf = torch.empty(meta.padded_numel, dtype=shard_flat.dtype, device=shard_flat.device)
                dist.all_gather_into_tensor(gather_buf, shard_flat)
                full_state[name] = gather_buf[: meta.orig_numel].view(meta.orig_shape).clone()
        return full_state

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "_modules" in self.__dict__ and "module" in self._modules:
                return getattr(self.module, name)
            raise
