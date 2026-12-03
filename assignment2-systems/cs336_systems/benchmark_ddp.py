from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import statistics
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim

from cs336_basics.model import BasicsTransformerLM
from cs336_systems.ddp import DDP

# Model configurations from Section 2.1.2 Table 1
MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    "xl": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
    "10B": {"d_model": 4608, "d_ff": 12288, "num_layers": 50, "num_heads": 36},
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


def create_model(
    model_size: str,
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int = 10000,
    context_length: int = 512,
) -> nn.Module:
    cfg = MODEL_CONFIGS[model_size]
    # Construct directly on target device so large models (e.g. xl) initialize quickly without huge CPU RAM overhead.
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


def _nvtx(enabled: bool, label: str):
    if enabled:
        return torch.cuda.nvtx.range(label)
    return nullcontext()


def _benchmark_worker(
    rank: int,
    world_size: int,
    model_size: str,
    modes: list[str],
    local_batch_size: int,
    context_length: int,
    vocab_size: int,
    dtype_name: str,
    optimizer_name: str,
    backend: str,
    device_type: str,
    warmup: int,
    iters: int,
    profile_nsys: bool,
    profile_trace_dir: str | None,
    master_port: int,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)

    is_cuda = device_type == "cuda"
    local_rank: int | None = None

    if is_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda), but torch.cuda.is_available() is False.")
        device_count = torch.cuda.device_count()
        if backend == "nccl" and rank >= device_count:
            raise RuntimeError(
                f"Rank {rank} needs GPU {rank}, but only {device_count} GPU(s) are available for NCCL."
            )
        local_rank = rank if backend == "nccl" else rank % device_count
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        device_name = torch.cuda.get_device_name(local_rank)
    else:
        device = torch.device("cpu")
        device_name = "CPU"

    dtype = DTYPE_MAP[dtype_name]

    if backend == "nccl" and is_cuda:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size, device_id=device)
    else:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    try:
        _barrier(backend, local_rank)
        loss_fn = nn.CrossEntropyLoss()
        use_nvtx = is_cuda and profile_nsys

        results_by_mode: dict[str, dict[str, Any]] = {}

        for mode in modes:
            torch.manual_seed(42 + rank)
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)

            base_model = create_model(
                model_size=model_size,
                device=device,
                dtype=dtype,
                vocab_size=vocab_size,
                context_length=context_length,
            )
            num_params = sum(p.numel() for p in base_model.parameters())
            num_param_tensors = sum(1 for p in base_model.parameters() if p.requires_grad)

            ddp_model = DDP(base_model, mode=mode)
            if optimizer_name == "adamw":
                optimizer: optim.Optimizer = optim.AdamW(ddp_model.parameters(), lr=1e-4)
            else:
                optimizer = optim.SGD(ddp_model.parameters(), lr=1e-4)

            x = torch.randint(0, vocab_size, (local_batch_size, context_length), device=device)
            y = torch.randint(0, vocab_size, (local_batch_size, context_length), device=device)

            # Warmup steps
            for _ in range(warmup):
                optimizer.zero_grad(set_to_none=True)
                out = ddp_model(x)
                loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
                loss.backward()
                ddp_model.finish_gradient_synchronization()
                optimizer.step()

            if is_cuda:
                torch.cuda.synchronize(device)
            _barrier(backend, local_rank)

            step_times_ms: list[float] = []
            fwd_times_ms: list[float] = []
            bwd_times_ms: list[float] = []
            comm_times_ms: list[float] = []
            bwd_plus_comm_times_ms: list[float] = []
            optim_times_ms: list[float] = []

            for it in range(iters):
                _barrier(backend, local_rank)
                if is_cuda:
                    torch.cuda.synchronize(device)

                    ev_step_start = torch.cuda.Event(enable_timing=True)
                    ev_fwd_start = torch.cuda.Event(enable_timing=True)
                    ev_fwd_end = torch.cuda.Event(enable_timing=True)
                    ev_bwd_start = torch.cuda.Event(enable_timing=True)
                    ev_bwd_end = torch.cuda.Event(enable_timing=True)
                    ev_comm_start = torch.cuda.Event(enable_timing=True)
                    ev_comm_end = torch.cuda.Event(enable_timing=True)
                    ev_opt_start = torch.cuda.Event(enable_timing=True)
                    ev_opt_end = torch.cuda.Event(enable_timing=True)

                    t_step_start = time.perf_counter()
                    with _nvtx(use_nvtx, f"{mode}_step_{it}"):
                        ev_step_start.record()
                        optimizer.zero_grad(set_to_none=True)

                        with _nvtx(use_nvtx, f"{mode}_forward"):
                            ev_fwd_start.record()
                            out = ddp_model(x)
                            loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
                            ev_fwd_end.record()

                        with _nvtx(use_nvtx, f"{mode}_backward"):
                            ev_bwd_start.record()
                            loss.backward()
                            ev_bwd_end.record()

                        with _nvtx(use_nvtx, f"{mode}_grad_sync"):
                            ev_comm_start.record()
                            ddp_model.finish_gradient_synchronization()
                            ev_comm_end.record()

                        with _nvtx(use_nvtx, f"{mode}_optimizer"):
                            ev_opt_start.record()
                            optimizer.step()
                            ev_opt_end.record()

                    torch.cuda.synchronize(device)
                    t_step_end = time.perf_counter()

                    step_times_ms.append((t_step_end - t_step_start) * 1000.0)
                    fwd_times_ms.append(ev_fwd_start.elapsed_time(ev_fwd_end))
                    bwd_times_ms.append(ev_bwd_start.elapsed_time(ev_bwd_end))
                    comm_times_ms.append(ev_comm_start.elapsed_time(ev_comm_end))
                    bwd_plus_comm_times_ms.append(ev_bwd_start.elapsed_time(ev_comm_end))
                    optim_times_ms.append(ev_opt_start.elapsed_time(ev_opt_end))
                else:
                    t0 = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    tf0 = time.perf_counter()
                    out = ddp_model(x)
                    loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
                    tf1 = time.perf_counter()
                    loss.backward()
                    tb1 = time.perf_counter()
                    ddp_model.finish_gradient_synchronization()
                    tc1 = time.perf_counter()
                    optimizer.step()
                    to1 = time.perf_counter()

                    step_times_ms.append((to1 - t0) * 1000.0)
                    fwd_times_ms.append((tf1 - tf0) * 1000.0)
                    bwd_times_ms.append((tb1 - tf1) * 1000.0)
                    comm_times_ms.append((tc1 - tb1) * 1000.0)
                    bwd_plus_comm_times_ms.append((tc1 - tf1) * 1000.0)
                    optim_times_ms.append((to1 - tc1) * 1000.0)

            peak_mem_gib = torch.cuda.max_memory_allocated(device) / (1024**3) if is_cuda else 0.0

            # Optional single-step PyTorch profiler trace for visual compute-vs-NCCL timeline verification
            if profile_trace_dir is not None and is_cuda:
                _barrier(backend, local_rank)
                torch.cuda.synchronize(device)
                prof_ctx = (
                    torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=False,
                        with_stack=False,
                    )
                    if rank == 0
                    else nullcontext()
                )
                with prof_ctx as prof:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.profiler.record_function("ddp_forward"):
                        out = ddp_model(x)
                        loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
                    with torch.profiler.record_function("ddp_backward"):
                        loss.backward()
                    with torch.profiler.record_function("ddp_grad_sync"):
                        ddp_model.finish_gradient_synchronization()
                    with torch.profiler.record_function("ddp_optimizer"):
                        optimizer.step()
                    torch.cuda.synchronize(device)
                if rank == 0 and prof is not None:
                    trace_dir = Path(profile_trace_dir)
                    trace_dir.mkdir(parents=True, exist_ok=True)
                    trace_path = trace_dir / f"trace_{model_size}_{dtype_name}_{mode}.json"
                    prof.export_chrome_trace(str(trace_path))
                    print(f"Saved PyTorch profiler Chrome trace to {trace_path}")

            results_by_mode[mode] = {
                "rank": rank,
                "model_size": model_size,
                "mode": mode,
                "backend": backend,
                "device_type": device_type,
                "device_name": device_name,
                "dtype": dtype_name,
                "optimizer": optimizer_name,
                "world_size": world_size,
                "local_batch_size": local_batch_size,
                "global_batch_size": local_batch_size * world_size,
                "context_length": context_length,
                "vocab_size": vocab_size,
                "num_params": num_params,
                "num_param_tensors": num_param_tensors,
                "warmup": warmup,
                "iters": iters,
                "peak_mem_gib": peak_mem_gib,
                "step_times_ms": step_times_ms,
                "fwd_times_ms": fwd_times_ms,
                "bwd_times_ms": bwd_times_ms,
                "comm_times_ms": comm_times_ms,
                "bwd_plus_comm_times_ms": bwd_plus_comm_times_ms,
                "optim_times_ms": optim_times_ms,
            }

            del ddp_model, base_model, optimizer, x, y, out, loss
            if is_cuda:
                torch.cuda.empty_cache()
            _barrier(backend, local_rank)

        gathered: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, results_by_mode)

        if rank == 0:
            summary_rows: list[dict[str, Any]] = []
            for mode in modes:
                entries = [gathered[r][mode] for r in range(world_size)]
                first = entries[0]

                def _agg(key: str) -> tuple[float, float]:
                    vals = [v for e in entries for v in e[key]]
                    mean_v = statistics.mean(vals)
                    std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
                    return mean_v, std_v

                step_mean, step_std = _agg("step_times_ms")
                fwd_mean, fwd_std = _agg("fwd_times_ms")
                bwd_mean, bwd_std = _agg("bwd_times_ms")
                comm_mean, comm_std = _agg("comm_times_ms")
                bc_mean, bc_std = _agg("bwd_plus_comm_times_ms")
                opt_mean, opt_std = _agg("optim_times_ms")
                peak_mem = max(e["peak_mem_gib"] for e in entries)

                comm_ratio_pct = (comm_mean / step_mean) * 100.0 if step_mean > 0 else 0.0

                summary_rows.append(
                    {
                        "model_size": first["model_size"],
                        "mode": mode,
                        "backend": first["backend"],
                        "device_type": first["device_type"],
                        "device_name": first["device_name"],
                        "dtype": first["dtype"],
                        "optimizer": first["optimizer"],
                        "world_size": first["world_size"],
                        "local_batch_size": first["local_batch_size"],
                        "global_batch_size": first["global_batch_size"],
                        "context_length": first["context_length"],
                        "num_params": first["num_params"],
                        "num_param_tensors": first["num_param_tensors"],
                        "warmup": first["warmup"],
                        "iters": first["iters"],
                        "peak_mem_gib": peak_mem,
                        "step_mean_ms": step_mean,
                        "step_std_ms": step_std,
                        "fwd_mean_ms": fwd_mean,
                        "fwd_std_ms": fwd_std,
                        "bwd_mean_ms": bwd_mean,
                        "bwd_std_ms": bwd_std,
                        "comm_mean_ms": comm_mean,
                        "comm_std_ms": comm_std,
                        "bwd_plus_comm_mean_ms": bc_mean,
                        "bwd_plus_comm_std_ms": bc_std,
                        "optim_mean_ms": opt_mean,
                        "optim_std_ms": opt_std,
                        "comm_ratio_pct": comm_ratio_pct,
                    }
                )

            _print_summary(summary_rows)
            result_queue.put(summary_rows)

        _barrier(backend, local_rank)
    finally:
        dist.destroy_process_group()


def _print_summary(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    r0 = rows[0]
    print(
        f"\n--- Model: {r0['model_size']} ({r0['num_params']/1e6:.2f}M params, {r0['num_param_tensors']} tensors) | "
        f"Dtype: {r0['dtype']} | Optim: {r0['optimizer']} | N={r0['world_size']} ({r0['backend']}/{r0['device_name']}) | "
        f"Batch={r0['global_batch_size']} ({r0['local_batch_size']}/GPU), Ctx={r0['context_length']} ---"
    )
    header = (
        f"{'Mode':<9} | {'Step (ms)':<18} | {'Fwd (ms)':<10} | {'Bwd (ms)':<10} | "
        f"{'Sync/Tail (ms)':<17} | {'Bwd+Sync (ms)':<14} | {'Optim (ms)':<10} | {'Sync %':<8} | {'Peak GiB':<8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        step_s = f"{r['step_mean_ms']:.2f} ± {r['step_std_ms']:.2f}"
        comm_s = f"{r['comm_mean_ms']:.2f} ± {r['comm_std_ms']:.2f}"
        print(
            f"{r['mode']:<9} | {step_s:<18} | {r['fwd_mean_ms']:<10.2f} | {r['bwd_mean_ms']:<10.2f} | "
            f"{comm_s:<17} | {r['bwd_plus_comm_mean_ms']:<14.2f} | {r['optim_mean_ms']:<10.2f} | "
            f"{r['comm_ratio_pct']:<8.2f} | {r['peak_mem_gib']:<8.2f}"
        )
    print(
        "Note: In 'overlap' mode, 'Sync/Tail' is the exposed communication wait remaining after backward compute completes; "
        "compare 'Bwd+Sync (ms)' and 'Step (ms)' directly across all three modes.\n"
    )


def render_profiler_timeline(
    trace_paths: dict[str, Path],
    output_plot: Path,
    title: str = "DDP GPU Stream Timeline: Compute vs. NCCL Communication",
) -> None:
    """Render a side-by-side GPU hardware stream timeline comparing naive, flat, and overlap traces."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    mode_order = [m for m in ("naive", "flat", "overlap") if m in trace_paths]
    if not mode_order:
        return

    parsed_modes: dict[str, dict[str, Any]] = {}
    max_dur_ms = 0.0

    for mode in mode_order:
        data = json.loads(trace_paths[mode].read_text())
        events = data.get("traceEvents", [])

        gpu_kernels = [
            ev
            for ev in events
            if ev.get("ph") == "X"
            and ev.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
            and ev.get("dur", 0) > 0
        ]
        cpu_phases = [
            ev
            for ev in events
            if ev.get("ph") == "X"
            and ev.get("name") in ("ddp_forward", "ddp_backward", "ddp_grad_sync", "ddp_optimizer")
            and ev.get("dur", 0) > 0
        ]
        if not gpu_kernels:
            continue

        t_min = min(ev["ts"] for ev in gpu_kernels)
        t_max = max(ev["ts"] + ev["dur"] for ev in gpu_kernels)
        dur_ms = (t_max - t_min) / 1000.0
        max_dur_ms = max(max_dur_ms, dur_ms)

        nccl_bars: list[tuple[float, float]] = []
        compute_bars: list[tuple[float, float]] = []
        copy_bars: list[tuple[float, float]] = []

        for ev in gpu_kernels:
            name = str(ev.get("name", ""))
            start_ms = (ev["ts"] - t_min) / 1000.0
            width_ms = ev["dur"] / 1000.0
            if "nccl" in name.lower():
                nccl_bars.append((start_ms, width_ms))
            elif ev.get("cat") in ("gpu_memcpy", "gpu_memset") or "copy" in name.lower():
                copy_bars.append((start_ms, width_ms))
            else:
                compute_bars.append((start_ms, width_ms))

        # Compute exact overlap duration between compute kernels and NCCL kernels
        def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
            if not intervals:
                return []
            pts = sorted((s, s + w) for s, w in intervals)
            merged = [pts[0]]
            for s, e in pts[1:]:
                if s <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            return merged

        m_comp = _merge_intervals(compute_bars)
        m_nccl = _merge_intervals(nccl_bars)
        nccl_total_ms = sum(e - s for s, e in m_nccl)
        overlap_ms = 0.0
        i = j = 0
        while i < len(m_comp) and j < len(m_nccl):
            lo = max(m_comp[i][0], m_nccl[j][0])
            hi = min(m_comp[i][1], m_nccl[j][1])
            if hi > lo:
                overlap_ms += hi - lo
            if m_comp[i][1] < m_nccl[j][1]:
                i += 1
            else:
                j += 1

        phase_spans = [
            (ev["name"].replace("ddp_", ""), (ev["ts"] - t_min) / 1000.0, ev["dur"] / 1000.0)
            for ev in cpu_phases
        ]

        parsed_modes[mode] = {
            "dur_ms": dur_ms,
            "compute_bars": compute_bars,
            "copy_bars": copy_bars,
            "nccl_bars": nccl_bars,
            "nccl_count": len(nccl_bars),
            "nccl_total_ms": nccl_total_ms,
            "overlap_ms": overlap_ms,
            "overlap_pct": (overlap_ms / nccl_total_ms * 100.0) if nccl_total_ms > 0 else 0.0,
            "phase_spans": phase_spans,
        }

    fig, axes = plt.subplots(len(parsed_modes), 1, figsize=(13.5, 2.75 * len(parsed_modes)), dpi=170, sharex=True)
    if len(parsed_modes) == 1:
        axes = [axes]

    for ax, mode in zip(axes, parsed_modes.keys(), strict=True):
        info = parsed_modes[mode]
        if info["compute_bars"]:
            ax.broken_barh(info["compute_bars"], (1.15, 0.7), facecolors="#2563eb", edgecolors="none", alpha=0.92)
        if info["copy_bars"]:
            ax.broken_barh(info["copy_bars"], (1.15, 0.7), facecolors="#0ea5e9", edgecolors="none", alpha=0.85)
        if info["nccl_bars"]:
            ax.broken_barh(info["nccl_bars"], (0.15, 0.7), facecolors="#dc2626", edgecolors="none", alpha=0.95)

        ax.set_yticks([0.5, 1.5])
        ax.set_yticklabels(["NCCL Stream\n(All-Reduce)", "Compute Stream\n(Fwd/Bwd/Opt)"], fontsize=9)
        ax.set_ylim(0, 2.1)
        ax.set_xlim(0, max_dur_ms * 1.03)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.set_title(
            f"{mode.upper()} DDP — GPU Step: {info['dur_ms']:.1f} ms | "
            f"NCCL Kernels: {info['nccl_count']} ({info['nccl_total_ms']:.1f} ms active) | "
            f"Overlapped w/ Compute: {info['overlap_ms']:.1f} ms ({info['overlap_pct']:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
            loc="left",
        )

    axes[-1].set_xlabel("Time since first GPU kernel in training step (ms)", fontsize=10)
    legend_handles = [
        mpatches.Patch(color="#2563eb", label="CUDA Compute Kernels (Fwd / Bwd / Optim)"),
        mpatches.Patch(color="#0ea5e9", label="CUDA Memcpy / Flatten Copy"),
        mpatches.Patch(color="#dc2626", label="NCCL All-Reduce Kernels"),
    ]
    axes[0].legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=8.5)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved GPU stream timeline plot to {output_plot}")


def plot_ddp_breakdown(rows: list[dict[str, Any]], output_plot: Path, title: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = [r["mode"] for r in rows]
    fwd = [r["fwd_mean_ms"] for r in rows]
    bwd = [r["bwd_mean_ms"] for r in rows]
    comm = [r["comm_mean_ms"] for r in rows]
    opt = [r["optim_mean_ms"] for r in rows]
    step = [r["step_mean_ms"] for r in rows]
    step_std = [r["step_std_ms"] for r in rows]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    x = list(range(len(modes)))
    w = 0.55

    p1 = ax.bar(x, fwd, w, label="Forward", color="#3b82f6")
    b_bwd = fwd
    p2 = ax.bar(x, bwd, w, bottom=b_bwd, label="Backward (Compute Stream)", color="#6366f1")
    b_comm = [f + b for f, b in zip(fwd, bwd, strict=True)]
    p3 = ax.bar(x, comm, w, bottom=b_comm, label="Exposed Grad Sync / All-Reduce", color="#ef4444")
    b_opt = [c0 + c for c0, c in zip(b_comm, comm, strict=True)]
    p4 = ax.bar(x, opt, w, bottom=b_opt, label="Optimizer Step", color="#10b981")

    ax.errorbar(x, step, yerr=step_std, fmt="none", ecolor="black", capsize=4, linewidth=1.2)
    for xi, total_ms in zip(x, step, strict=True):
        ax.text(xi, total_ms + max(step) * 0.025, f"{total_ms:.1f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in modes], fontsize=10.5)
    ax.set_ylabel("Mean Time per Training Step (ms)")
    ax.set_ylim(0, max(step) * 1.18)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(handles=[p1, p2, p3, p4], frameon=True)
    ax.set_title(title or f"DDP Step Breakdown ({rows[0]['model_size']}, {rows[0]['dtype']}, N={rows[0]['world_size']})")

    fig.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved DDP breakdown plot to {output_plot}")


CSV_FIELDS = [
    "model_size",
    "mode",
    "backend",
    "device_type",
    "device_name",
    "dtype",
    "optimizer",
    "world_size",
    "local_batch_size",
    "global_batch_size",
    "context_length",
    "num_params",
    "num_param_tensors",
    "warmup",
    "iters",
    "peak_mem_gib",
    "step_mean_ms",
    "step_std_ms",
    "fwd_mean_ms",
    "fwd_std_ms",
    "bwd_mean_ms",
    "bwd_std_ms",
    "comm_mean_ms",
    "comm_std_ms",
    "bwd_plus_comm_mean_ms",
    "bwd_plus_comm_std_ms",
    "optim_mean_ms",
    "optim_std_ms",
    "comm_ratio_pct",
]


def save_csv(rows: list[dict[str, Any]], output_csv: Path, append: bool = False) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not append or not output_csv.exists() or output_csv.stat().st_size == 0
    with output_csv.open("a" if append else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)


def benchmark_ddp(
    model_size: str = "xl",
    modes: list[str] | None = None,
    world_size: int = 2,
    local_batch_size: int = 2,
    context_length: int = 512,
    vocab_size: int = 10000,
    dtype_name: str = "float32",
    optimizer_name: str = "adamw",
    backend: str = "nccl",
    device_type: str = "cuda",
    warmup: int = 5,
    iters: int = 10,
    profile_nsys: bool = False,
    profile_trace_dir: Path | None = None,
    master_port: int = 0,
) -> list[dict[str, Any]]:
    if modes is None:
        modes = ["naive", "flat", "overlap"]

    port = master_port if master_port > 0 else _find_free_port()
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    mp.spawn(
        _benchmark_worker,
        args=(
            world_size,
            model_size,
            modes,
            local_batch_size,
            context_length,
            vocab_size,
            dtype_name,
            optimizer_name,
            backend,
            device_type,
            warmup,
            iters,
            profile_nsys,
            str(profile_trace_dir) if profile_trace_dir else None,
            port,
            result_queue,
        ),
        nprocs=world_size,
        join=True,
    )
    return result_queue.get()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark DDP modes (naive, flat, overlap)")
    parser.add_argument("--model_size", type=str, default="xl", choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument(
        "--modes",
        type=str,
        nargs="+",
        default=["naive", "flat", "overlap"],
        choices=["naive", "flat", "overlap"],
    )
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2, help="Per-GPU local batch size (global = batch_size * world_size)")
    parser.add_argument("--context_length", type=int, default=512)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--dtype", type=str, default="float32", choices=list(DTYPE_MAP.keys()))
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    parser.add_argument("--backend", type=str, default="nccl", choices=["gloo", "nccl"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--master_port", type=int, default=0)
    parser.add_argument("--profile_nsys", action="store_true", help="Emit NVTX ranges for Nsight Systems profiling")
    parser.add_argument("--profile_trace_dir", type=Path, default=None, help="Directory to save rank-0 PyTorch profiler Chrome traces")
    parser.add_argument("--timeline_plot", type=Path, default=None, help="Output PNG path for GPU stream timeline plot (requires --profile_trace_dir)")
    parser.add_argument("--output_csv", type=Path, default=None)
    parser.add_argument("--append_csv", action="store_true")
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--output_plot", type=Path, default=None)
    parser.add_argument("--plot_title", type=str, default=None)

    args = parser.parse_args()

    rows = benchmark_ddp(
        model_size=args.model_size,
        modes=args.modes,
        world_size=args.world_size,
        local_batch_size=args.batch_size,
        context_length=args.context_length,
        vocab_size=args.vocab_size,
        dtype_name=args.dtype,
        optimizer_name=args.optimizer,
        backend=args.backend,
        device_type=args.device,
        warmup=args.warmup,
        iters=args.iters,
        profile_nsys=args.profile_nsys,
        profile_trace_dir=args.profile_trace_dir,
        master_port=args.master_port,
    )

    if args.output_csv:
        save_csv(rows, args.output_csv, append=args.append_csv)
        print(f"Saved CSV to {args.output_csv}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rows, indent=2))
        print(f"Saved JSON to {args.output_json}")

    if args.output_plot:
        plot_ddp_breakdown(rows, args.output_plot, title=args.plot_title)

    if args.timeline_plot and args.profile_trace_dir:
        trace_paths = {
            m: args.profile_trace_dir / f"trace_{args.model_size}_{args.dtype}_{m}.json"
            for m in args.modes
            if (args.profile_trace_dir / f"trace_{args.model_size}_{args.dtype}_{m}.json").exists()
        }
        render_profiler_timeline(
            trace_paths,
            args.timeline_plot,
            title=args.plot_title or f"GPU Stream Timeline: {args.model_size} ({args.dtype}, 2× A100 NV12, NCCL)",
        )


if __name__ == "__main__":
    main()
