from __future__ import annotations

import weakref
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class DDP(nn.Module):
    """
    Distributed Data Parallel (DDP) container for single-node multi-process training.

    Modes:
        - "overlap" (default): Registers post-accumulate gradient hooks to launch async
          per-parameter all-reduces during the backward pass, overlapping communication
          with backward computation.
        - "naive": Synchronously all-reduces each parameter's gradient individually after
          the backward pass completes.
        - "flat": Flattens all parameter gradients (grouped by dtype) into a single dense
          tensor and issues one synchronous all-reduce after the backward pass.
    """

    def __init__(self, module: nn.Module, mode: str = "overlap"):
        super().__init__()
        if mode not in ("overlap", "naive", "flat"):
            raise ValueError(f"Unknown DDP mode: {mode!r}. Expected 'overlap', 'naive', or 'flat'.")
        self.module = module
        self.mode = mode
        self._handles: list[dist.Work] = []
        self._hook_handles: list[Any] = []

        self._broadcast_parameters()

        if self.mode == "overlap":
            self._register_hooks()

    @staticmethod
    def _is_distributed() -> bool:
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    def _broadcast_parameters(self) -> None:
        """Broadcast initial parameters and buffers from rank 0 to all other ranks."""
        if not self._is_distributed():
            return
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param.data, src=0)
            for buffer in self.module.buffers():
                dist.broadcast(buffer.data, src=0)

    def _register_hooks(self) -> None:
        """Register post-accumulate gradient hooks using a weakref to avoid C++ hook reference cycles."""
        self_ref = weakref.ref(self)

        def _hook(param: nn.Parameter) -> None:
            owner = self_ref()
            if owner is not None:
                owner._on_grad_ready(param)

        for param in self.module.parameters():
            if param.requires_grad:
                hook_handle = param.register_post_accumulate_grad_hook(_hook)
                self._hook_handles.append(hook_handle)

    def remove_hooks(self) -> None:
        """Remove registered backward hooks."""
        for hook_handle in self._hook_handles:
            hook_handle.remove()
        self._hook_handles.clear()

    def _on_grad_ready(self, param: nn.Parameter) -> None:
        if self._is_distributed() and param.grad is not None:
            handle = dist.all_reduce(param.grad, op=dist.ReduceOp.AVG, async_op=True)
            if handle is not None:
                self._handles.append(handle)

    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        """
        Ensure all gradient all-reduce operations are queued and ordered on the GPU
        before optimizer.step() runs (without forcing an unnecessary CPU host sync).
        """
        if self.mode == "overlap":
            try:
                for handle in self._handles:
                    handle.wait()
            finally:
                self._handles.clear()
        elif self.mode == "naive":
            if self._is_distributed():
                for param in self.module.parameters():
                    if param.requires_grad and param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.AVG, async_op=False)
        elif self.mode == "flat":
            if self._is_distributed():
                grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
                for param in self.module.parameters():
                    if param.requires_grad and param.grad is not None:
                        grads_by_dtype.setdefault(param.grad.dtype, []).append(param.grad)
                for grads in grads_by_dtype.values():
                    flat_grads = _flatten_dense_tensors(grads)
                    dist.all_reduce(flat_grads, op=dist.ReduceOp.AVG, async_op=False)
                    for orig_grad, synced_grad in zip(grads, _unflatten_dense_tensors(flat_grads, grads), strict=True):
                        orig_grad.copy_(synced_grad)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "_modules" in self.__dict__ and "module" in self._modules:
                return getattr(self.module, name)
            raise
