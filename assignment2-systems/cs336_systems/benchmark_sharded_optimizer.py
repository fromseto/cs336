from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import socket
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim

from cs336_basics.model import BasicsTransformerLM
from cs336_systems.ddp import DDP
from cs336_systems.sharded_optimizer import ShardedOptimizer

MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    "xl": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
    "toy": {"d_model": 128, "d_ff": 512, "num_layers": 2, "num_heads": 4},
}

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _barrier(backend: str, local_rank: int | None) -> None:
    if backend == "nccl" and local_rank is not None:
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


def _create_model(
    model_size: str,
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int = 10000,
    context_length: int = 512,
) -> nn.Module:
    cfg = MODEL_CONFIGS[model_size]
    with torch.device(device):
        model = BasicsTransformerLM(
            vocab_size=vocab_size,
            context_length=context_length,
            d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            d_ff=cfg["d_ff"],
        )
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    return model


def _optimizer_state_bytes(optimizer: optim.Optimizer) -> int:
    inner = optimizer.wrapped_optimizer if isinstance(optimizer, ShardedOptimizer) else optimizer
    if inner is None:
        return 0
    total = 0
    for state in inner.state.values():
        if isinstance(state, dict):
            for v in state.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
    return total


def _gib(num_bytes: int) -> float:
    return num_bytes / (1024**3)


def _worker(
    rank: int,
    world_size: int,
    model_size: str,
    local_batch_size: int,
    context_length: int,
    vocab_size: int,
    dtype_name: str,
    ddp_mode: str,
    backend: str,
    sharded: bool,
    warmup: int,
    iters: int,
    master_port: int,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for optimizer state sharding accounting.")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    device_name = torch.cuda.get_device_name(rank)
    dtype = DTYPE_MAP[dtype_name]

    if backend == "nccl":
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size, device_id=device)
    else:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    try:
        _barrier(backend, rank)
        loss_fn = nn.CrossEntropyLoss()
        label = "sharded" if sharded else "unsharded"

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        torch.manual_seed(42 + rank)
        base_model = _create_model(model_size, device, dtype, vocab_size=vocab_size, context_length=context_length)
        ddp_model = DDP(base_model, mode=ddp_mode)

        if sharded:
            optimizer: optim.Optimizer = ShardedOptimizer(ddp_model.parameters(), optim.AdamW, lr=1e-4)
        else:
            optimizer = optim.AdamW(ddp_model.parameters(), lr=1e-4)

        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mem_after_init_alloc = _gib(torch.cuda.memory_allocated(device))
        mem_after_init_peak = _gib(torch.cuda.max_memory_allocated(device))

        param_bytes = sum(p.numel() * p.element_size() for p in ddp_model.parameters())
        num_params = sum(p.numel() for p in ddp_model.parameters())

        x = torch.randint(0, vocab_size, (local_batch_size, context_length), device=device)
        y = torch.randint(0, vocab_size, (local_batch_size, context_length), device=device)

        # --- Step 1 (cold optimizer: AdamW allocates m, v during optimizer.step()) ---
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        out = ddp_model(x)
        loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
        loss.backward()
        ddp_model.finish_gradient_synchronization()
        del out, loss
        torch.cuda.synchronize(device)

        step1_before_opt_alloc = _gib(torch.cuda.memory_allocated(device))
        step1_before_opt_peak = _gib(torch.cuda.max_memory_allocated(device))
        grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in ddp_model.parameters() if p.grad is not None)

        torch.cuda.reset_peak_memory_stats(device)
        optimizer.step()
        torch.cuda.synchronize(device)

        step1_after_opt_alloc = _gib(torch.cuda.memory_allocated(device))
        step1_after_opt_peak = _gib(torch.cuda.max_memory_allocated(device))
        opt_state_bytes = _optimizer_state_bytes(optimizer)

        # --- Additional warmup steps ---
        for _ in range(max(0, warmup - 1)):
            optimizer.zero_grad(set_to_none=True)
            out = ddp_model(x)
            loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
            loss.backward()
            ddp_model.finish_gradient_synchronization()
            optimizer.step()
        torch.cuda.synchronize(device)
        _barrier(backend, rank)

        # --- Steady-state memory snapshot (with AdamW states already allocated) ---
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        out = ddp_model(x)
        loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
        loss.backward()
        ddp_model.finish_gradient_synchronization()
        del out, loss
        torch.cuda.synchronize(device)

        steady_before_opt_alloc = _gib(torch.cuda.memory_allocated(device))
        steady_before_opt_peak = _gib(torch.cuda.max_memory_allocated(device))

        torch.cuda.reset_peak_memory_stats(device)
        optimizer.step()
        torch.cuda.synchronize(device)

        steady_after_opt_alloc = _gib(torch.cuda.memory_allocated(device))
        steady_after_opt_peak = _gib(torch.cuda.max_memory_allocated(device))

        # --- Steady-state iteration timing ---
        step_times_ms: list[float] = []
        fwd_bwd_sync_times_ms: list[float] = []
        optim_times_ms: list[float] = []

        for _ in range(iters):
            _barrier(backend, rank)
            torch.cuda.synchronize(device)

            ev_fbs_start = torch.cuda.Event(enable_timing=True)
            ev_fbs_end = torch.cuda.Event(enable_timing=True)
            ev_opt_start = torch.cuda.Event(enable_timing=True)
            ev_opt_end = torch.cuda.Event(enable_timing=True)

            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)

            ev_fbs_start.record()
            out = ddp_model(x)
            loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
            loss.backward()
            ddp_model.finish_gradient_synchronization()
            ev_fbs_end.record()

            ev_opt_start.record()
            optimizer.step()
            ev_opt_end.record()

            torch.cuda.synchronize(device)
            t1 = time.perf_counter()

            step_times_ms.append((t1 - t0) * 1000.0)
            fwd_bwd_sync_times_ms.append(ev_fbs_start.elapsed_time(ev_fbs_end))
            optim_times_ms.append(ev_opt_start.elapsed_time(ev_opt_end))

        owned_params = optimizer.rank_param_counts[rank] if isinstance(optimizer, ShardedOptimizer) else num_params

        rank_result = {
            "rank": rank,
            "config": label,
            "sharded": sharded,
            "model_size": model_size,
            "dtype": dtype_name,
            "ddp_mode": ddp_mode,
            "device_name": device_name,
            "world_size": world_size,
            "local_batch_size": local_batch_size,
            "global_batch_size": local_batch_size * world_size,
            "context_length": context_length,
            "num_params": num_params,
            "owned_params": owned_params,
            "param_gib": _gib(param_bytes),
            "grad_gib": _gib(grad_bytes),
            "opt_state_gib": _gib(opt_state_bytes),
            "after_init_alloc_gib": mem_after_init_alloc,
            "after_init_peak_gib": mem_after_init_peak,
            "step1_before_opt_alloc_gib": step1_before_opt_alloc,
            "step1_before_opt_peak_gib": step1_before_opt_peak,
            "step1_after_opt_alloc_gib": step1_after_opt_alloc,
            "step1_after_opt_peak_gib": step1_after_opt_peak,
            "steady_before_opt_alloc_gib": steady_before_opt_alloc,
            "steady_before_opt_peak_gib": steady_before_opt_peak,
            "steady_after_opt_alloc_gib": steady_after_opt_alloc,
            "steady_after_opt_peak_gib": steady_after_opt_peak,
            "step_times_ms": step_times_ms,
            "fwd_bwd_sync_times_ms": fwd_bwd_sync_times_ms,
            "optim_times_ms": optim_times_ms,
        }

        gathered: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rank_result)

        if rank == 0:
            entries = gathered
            first = entries[0]

            def _agg_time(key: str) -> tuple[float, float]:
                vals = [v for e in entries for v in e[key]]
                return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

            step_mean, step_std = _agg_time("step_times_ms")
            fbs_mean, fbs_std = _agg_time("fwd_bwd_sync_times_ms")
            opt_mean, opt_std = _agg_time("optim_times_ms")

            row = {
                "model_size": first["model_size"],
                "config": label,
                "dtype": first["dtype"],
                "ddp_mode": first["ddp_mode"],
                "device_name": first["device_name"],
                "world_size": first["world_size"],
                "local_batch_size": first["local_batch_size"],
                "global_batch_size": first["global_batch_size"],
                "context_length": first["context_length"],
                "num_params": first["num_params"],
                "rank0_owned_params": entries[0]["owned_params"],
                "rank1_owned_params": entries[1]["owned_params"] if world_size > 1 else 0,
                "param_gib": max(e["param_gib"] for e in entries),
                "grad_gib": max(e["grad_gib"] for e in entries),
                "opt_state_gib": max(e["opt_state_gib"] for e in entries),
                "after_init_alloc_gib": max(e["after_init_alloc_gib"] for e in entries),
                "after_init_peak_gib": max(e["after_init_peak_gib"] for e in entries),
                "step1_before_opt_alloc_gib": max(e["step1_before_opt_alloc_gib"] for e in entries),
                "step1_before_opt_peak_gib": max(e["step1_before_opt_peak_gib"] for e in entries),
                "step1_after_opt_alloc_gib": max(e["step1_after_opt_alloc_gib"] for e in entries),
                "step1_after_opt_peak_gib": max(e["step1_after_opt_peak_gib"] for e in entries),
                "steady_before_opt_alloc_gib": max(e["steady_before_opt_alloc_gib"] for e in entries),
                "steady_before_opt_peak_gib": max(e["steady_before_opt_peak_gib"] for e in entries),
                "steady_after_opt_alloc_gib": max(e["steady_after_opt_alloc_gib"] for e in entries),
                "steady_after_opt_peak_gib": max(e["steady_after_opt_peak_gib"] for e in entries),
                "step_mean_ms": step_mean,
                "step_std_ms": step_std,
                "fwd_bwd_sync_mean_ms": fbs_mean,
                "fwd_bwd_sync_std_ms": fbs_std,
                "optim_mean_ms": opt_mean,
                "optim_std_ms": opt_std,
            }
            result_queue.put(row)

        _barrier(backend, rank)
    finally:
        dist.destroy_process_group()


def _print_tables(rows: list[dict[str, Any]]) -> None:
    r0 = rows[0]
    print(
        f"\n=== Optimizer State Sharding Accounting: {r0['model_size']} ({r0['num_params']/1e6:.2f}M params) | "
        f"{r0['dtype']} | DDP={r0['ddp_mode']} | N={r0['world_size']} ({r0['device_name']}) | "
        f"Batch={r0['global_batch_size']} ({r0['local_batch_size']}/GPU), Ctx={r0['context_length']} ==="
    )
    print("\n[Memory Breakdown (max across ranks, GiB)]")
    hdr = (
        f"{'Config':<11} | {'Params':<7} | {'Grads':<7} | {'OptState':<8} | "
        f"{'Init Peak':<9} | {'S1 Pre-Opt':<10} | {'S1 Post-Opt':<11} | "
        f"{'SS Pre-Opt':<10} | {'SS Post-Opt':<11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['config']:<11} | {r['param_gib']:<7.2f} | {r['grad_gib']:<7.2f} | {r['opt_state_gib']:<8.2f} | "
            f"{r['after_init_peak_gib']:<9.2f} | {r['step1_before_opt_peak_gib']:<10.2f} | {r['step1_after_opt_peak_gib']:<11.2f} | "
            f"{r['steady_before_opt_peak_gib']:<10.2f} | {r['steady_after_opt_peak_gib']:<11.2f}"
        )
    print(
        f"  Sharded param balance: rank0={rows[1]['rank0_owned_params']/1e6:.2f}M "
        f"({rows[1]['rank0_owned_params']/r0['num_params']*100:.2f}%), "
        f"rank1={rows[1]['rank1_owned_params']/1e6:.2f}M "
        f"({rows[1]['rank1_owned_params']/r0['num_params']*100:.2f}%)"
    )

    print("\n[Iteration Timing (mean ± std across ranks & iters, ms)]")
    thdr = f"{'Config':<11} | {'Total Step (ms)':<19} | {'Fwd+Bwd+Sync (ms)':<19} | {'Optim (+Bcast) (ms)':<19}"
    print(thdr)
    print("-" * len(thdr))
    for r in rows:
        s_str = f"{r['step_mean_ms']:.2f} ± {r['step_std_ms']:.2f}"
        f_str = f"{r['fwd_bwd_sync_mean_ms']:.2f} ± {r['fwd_bwd_sync_std_ms']:.2f}"
        o_str = f"{r['optim_mean_ms']:.2f} ± {r['optim_std_ms']:.2f}"
        print(f"{r['config']:<11} | {s_str:<19} | {f_str:<19} | {o_str:<19}")
    print()


def plot_accounting(rows: list[dict[str, Any]], output_plot: Path, title: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    unsh, sh = rows[0], rows[1]

    fig, (ax_mem, ax_time) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=160)

    # Panel 1: Peak memory checkpoints (GiB)
    labels = ["After Init", "Step 1\nPre-Optim", "Step 1\nPost-Optim", "Steady\nPre-Optim", "Steady\nPost-Optim"]
    u_vals = [
        unsh["after_init_peak_gib"],
        unsh["step1_before_opt_peak_gib"],
        unsh["step1_after_opt_peak_gib"],
        unsh["steady_before_opt_peak_gib"],
        unsh["steady_after_opt_peak_gib"],
    ]
    s_vals = [
        sh["after_init_peak_gib"],
        sh["step1_before_opt_peak_gib"],
        sh["step1_after_opt_peak_gib"],
        sh["steady_before_opt_peak_gib"],
        sh["steady_after_opt_peak_gib"],
    ]

    x = list(range(len(labels)))
    w = 0.36
    b1 = ax_mem.bar([i - w / 2 for i in x], u_vals, w, label="Unsharded AdamW", color="#64748b")
    b2 = ax_mem.bar([i + w / 2 for i in x], s_vals, w, label="ShardedOptimizer (N=2)", color="#2563eb")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_mem.text(bar.get_x() + bar.get_width() / 2, h + max(u_vals) * 0.015, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels(labels, fontsize=8.5)
    ax_mem.set_ylabel("Peak Allocated GPU Memory (GiB)")
    ax_mem.set_ylim(0, max(u_vals) * 1.18)
    ax_mem.set_title("Peak Memory at Checkpoints")
    ax_mem.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_mem.legend(frameon=True, fontsize=8.5)

    # Panel 2: Iteration time breakdown (ms)
    t_labels = ["Unsharded\nAdamW", "ShardedOptimizer\n(N=2)"]
    fbs = [unsh["fwd_bwd_sync_mean_ms"], sh["fwd_bwd_sync_mean_ms"]]
    opt = [unsh["optim_mean_ms"], sh["optim_mean_ms"]]
    tot = [unsh["step_mean_ms"], sh["step_mean_ms"]]
    std = [unsh["step_std_ms"], sh["step_std_ms"]]

    tx = [0, 1]
    tw = 0.48
    ax_time.bar(tx, fbs, tw, label="Fwd + Bwd + Grad Sync", color="#6366f1")
    ax_time.bar(tx, opt, tw, bottom=fbs, label="Optimizer Step (+ Param Bcast)", color="#10b981")
    ax_time.errorbar(tx, tot, yerr=std, fmt="none", ecolor="black", capsize=4, linewidth=1.2)
    for xi, total_ms, opt_ms in zip(tx, tot, opt, strict=True):
        ax_time.text(xi, total_ms + max(tot) * 0.025, f"{total_ms:.1f} ms\n(opt: {opt_ms:.1f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_time.set_xticks(tx)
    ax_time.set_xticklabels(t_labels, fontsize=9.5)
    ax_time.set_ylabel("Mean Time per Training Step (ms)")
    ax_time.set_ylim(0, max(tot) * 1.24)
    ax_time.set_title("Training Step Speed Comparison")
    ax_time.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_time.legend(frameon=True, fontsize=8.5, loc="lower right")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {output_plot}")


def save_csv(rows: list[dict[str, Any]], output_csv: Path, append: bool = False) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    write_header = not append or not output_csv.exists() or output_csv.stat().st_size == 0
    with output_csv.open("a" if append else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark memory and runtime of Optimizer State Sharding")
    parser.add_argument("--model_size", type=str, default="xl", choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2, help="Per-GPU local batch size")
    parser.add_argument("--context_length", type=int, default=512)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP.keys()))
    parser.add_argument("--ddp_mode", type=str, default="overlap", choices=["naive", "flat", "overlap"])
    parser.add_argument("--backend", type=str, default="nccl", choices=["nccl", "gloo"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--master_port", type=int, default=0)
    parser.add_argument("--output_csv", type=Path, default=None)
    parser.add_argument("--append_csv", action="store_true")
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--output_plot", type=Path, default=None)
    parser.add_argument("--plot_title", type=str, default=None)
    args = parser.parse_args()

    ctx = mp.get_context("spawn")
    rows: list[dict[str, Any]] = []
    for sharded in (False, True):
        port = args.master_port if args.master_port > 0 else _find_free_port()
        q = ctx.Queue()
        mp.spawn(
            _worker,
            args=(
                args.world_size,
                args.model_size,
                args.batch_size,
                args.context_length,
                args.vocab_size,
                args.dtype,
                args.ddp_mode,
                args.backend,
                sharded,
                args.warmup,
                args.iters,
                port,
                q,
            ),
            nprocs=args.world_size,
            join=True,
        )
        rows.append(q.get())

    _print_tables(rows)

    if args.output_csv:
        save_csv(rows, args.output_csv, append=args.append_csv)
        print(f"Saved CSV to {args.output_csv}")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rows, indent=2))
        print(f"Saved JSON to {args.output_json}")
    if args.output_plot:
        plot_accounting(rows, args.output_plot, title=args.plot_title)


if __name__ == "__main__":
    main()
