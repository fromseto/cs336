from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    """
    Optimizer wrapper that shards optimizer states across distributed data-parallel ranks.

    Each unique parameter tensor is deterministically assigned to a single owner rank using
    greedy load balancing by element count (`param.numel()`), so every rank stores and updates
    roughly `1 / world_size` of the optimizer states (e.g., AdamW momentum and variance buffers).
    After each local `step()`, every owner rank broadcasts its updated parameters to all ranks.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        optimizer_cls: type[Optimizer],
        **kwargs: Any,
    ) -> None:
        self._optimizer_cls = optimizer_cls
        self._optimizer_kwargs = dict(kwargs)
        self._optimizer: Optimizer | None = None

        if dist.is_available() and dist.is_initialized():
            self._world_size = dist.get_world_size()
            self._rank = dist.get_rank()
        else:
            self._world_size = 1
            self._rank = 0

        self._rank_loads: list[int] = [0] * self._world_size
        self._param_to_rank: dict[int, int] = {}
        self._rank_to_params: list[list[torch.nn.Parameter]] = [[] for _ in range(self._world_size)]
        self._group_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

        # Calls self.add_param_group() for each parameter group in `params`.
        super().__init__(params, dict(kwargs))

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """
        Register a parameter group, deterministically shard new parameters across ranks,
        and forward this rank's owned subset to the wrapped optimizer.
        """
        super().add_param_group(param_group)
        outer_group = self.param_groups[-1]

        local_params: list[torch.nn.Parameter] = []
        for param in outer_group["params"]:
            pid = id(param)
            if pid not in self._param_to_rank:
                # Deterministic greedy assignment: identical on every rank with zero communication.
                owner = min(range(self._world_size), key=lambda r: (self._rank_loads[r], r))
                self._param_to_rank[pid] = owner
                self._rank_to_params[owner].append(param)
                if param.requires_grad:
                    self._rank_loads[owner] += param.numel()
            if self._param_to_rank[pid] == self._rank:
                local_params.append(param)

        if not local_params:
            return

        local_group = {k: v for k, v in outer_group.items() if k != "params"}
        local_group["params"] = local_params

        if self._optimizer is None:
            self._optimizer = self._optimizer_cls([local_group], **self._optimizer_kwargs)
            registered_local_group = self._optimizer.param_groups[-1]
        else:
            self._optimizer.add_param_group(local_group)
            registered_local_group = self._optimizer.param_groups[-1]

        self._group_pairs.append((outer_group, registered_local_group))

    def _sync_hyperparams_to_inner(self) -> None:
        """Propagate any external param_group edits (e.g., from LR schedulers) to the wrapped optimizer."""
        for outer_group, local_group in self._group_pairs:
            for k, v in outer_group.items():
                if k != "params":
                    local_group[k] = v

    @property
    def wrapped_optimizer(self) -> Optimizer | None:
        return self._optimizer

    @property
    def rank_param_counts(self) -> list[int]:
        return list(self._rank_loads)

    def step(self, closure: Callable[[], float] | None = None, **kwargs: Any) -> float | None:
        """
        Step the wrapped optimizer on this rank's parameter shard, then broadcast
        updated parameters from each owner rank to all other ranks.
        """
        self._sync_hyperparams_to_inner()

        loss: float | None = None
        if self._optimizer is not None:
            loss = self._optimizer.step(closure=closure, **kwargs)
        elif closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self._world_size > 1 and dist.is_available() and dist.is_initialized():
            with torch.no_grad():
                handles: list[dist.Work] = []
                for src_rank, params in enumerate(self._rank_to_params):
                    for param in params:
                        if param.requires_grad:
                            handle = dist.broadcast(param.data, src=src_rank, async_op=True)
                            if handle is not None:
                                handles.append(handle)
                for handle in handles:
                    handle.wait()

        return loss
