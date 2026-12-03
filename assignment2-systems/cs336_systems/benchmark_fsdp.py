from __future__ import annotations

import argparse
import csv
import gc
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
from cs336_systems.fsdp import FSDP

MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    "xl": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
    "toy": {"d_model": 128, "d_ff": 512, "num_layers": 2, "num_heads": 4},
}

DTYPE_MAP: dict[str, torch.dtype | None] = {
    "none": None,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _barrier(backend: str, rank: int) -> None:
    if backend == "nccl":
        dist.barrier(device_ids=[rank])
    else:
        dist.barrier()


def _gib(num_bytes: int) -> float:
    return num_bytes / (1024**3)


def _create_model(
    model_size: str,
    device: torch.device,
    master_dtype: torch.dtype,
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
    if master_dtype != torch.float32:
        model = model.to(dtype=master_dtype)
    return model


def _optimizer_state_bytes(optimizer: optim.Optimizer) -> int:
    total = 0
    for state in optimizer.state.values():
        if isinstance(state, dict):
            for v in state.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
    return total


def _worker(
    rank: int,
    world_size: int,
    model_size: str,
    master_dtype_name: str,
    compute_dtype_name: str,
    local_batch_size: int,
    context_length: int,
    vocab_size: int,
    backend: str,
    warmup: int,
    iters: int,
    profile_nsys: bool,
    trace_path_str: str | None,
    master_port: int,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    device_name = torch.cuda.get_device_name(rank)
    master_dtype = DTYPE_MAP[master_dtype_name]
    assert master_dtype is not None
    compute_dtype = DTYPE_MAP[compute_dtype_name]

    if backend == "nccl":
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size, device_id=device)
    else:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    try:
        _barrier(backend, rank)
        torch.manual_seed(42 + rank)
        base_model = _create_model(model_size, device, master_dtype, vocab_size=vocab_size, context_length=context_length)
        full_num_params = sum(p.numel() for p in base_model.parameters())

        fsdp_model = FSDP(base_model, compute_dtype=compute_dtype)
        optimizer = optim.AdamW(fsdp_model.parameters(), lr=1e-4)

        del base_model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        sharded_param_bytes = sum(p.numel() * p.element_size() for p in fsdp_model.parameters())
        after_init_alloc_gib = _gib(torch.cuda.memory_allocated(device))
        after_init_peak_gib = _gib(torch.cuda.max_memory_allocated(device))

        x = torch.randint(0, vocab_size, (local_batch_size, context_length), device=device)
        y = torch.randint(0, vocab_size, (local_batch_size, context_length), device=device)
        loss_fn = nn.CrossEntropyLoss()

        def _autocast():
            if compute_dtype is not None:
                return torch.amp.autocast("cuda", dtype=compute_dtype)
            return nullcontext()

        # Warmup steps
        for _ in range(warmup):
            optimizer.zero_grad(set_to_none=True)
            with _autocast():
                out = fsdp_model(x)
                loss = loss_fn(out.view(-1, vocab_size).float(), y.view(-1))
            loss.backward()
            fsdp_model.finish_gradient_synchronization()
            optimizer.step()

        torch.cuda.synchronize(device)
        _barrier(backend, rank)

        # Steady-state memory snapshot
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast():
            out = fsdp_model(x)
            loss = loss_fn(out.view(-1, vocab_size).float(), y.view(-1))
        loss.backward()
        fsdp_model.finish_gradient_synchronization()
        del out, loss
        torch.cuda.synchronize(device)

        steady_pre_opt_alloc_gib = _gib(torch.cuda.memory_allocated(device))
        steady_pre_opt_peak_gib = _gib(torch.cuda.max_memory_allocated(device))
        grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in fsdp_model.parameters() if p.grad is not None)

        torch.cuda.reset_peak_memory_stats(device)
        optimizer.step()
        torch.cuda.synchronize(device)

        steady_post_opt_alloc_gib = _gib(torch.cuda.memory_allocated(device))
        steady_post_opt_peak_gib = _gib(torch.cuda.max_memory_allocated(device))
        opt_state_bytes = _optimizer_state_bytes(optimizer)

        # Timed steady-state iterations (no intermediate syncs)
        step_times_ms: list[float] = []
        fwd_times_ms: list[float] = []
        bwd_times_ms: list[float] = []
        sync_times_ms: list[float] = []
        opt_times_ms: list[float] = []

        for it in range(iters):
            _barrier(backend, rank)
            torch.cuda.synchronize(device)

            ev_f0 = torch.cuda.Event(enable_timing=True)
            ev_f1 = torch.cuda.Event(enable_timing=True)
            ev_b1 = torch.cuda.Event(enable_timing=True)
            ev_s1 = torch.cuda.Event(enable_timing=True)
            ev_o1 = torch.cuda.Event(enable_timing=True)

            t0 = time.perf_counter()
            step_ctx = torch.cuda.nvtx.range(f"fsdp_step_{it}") if profile_nsys else nullcontext()
            with step_ctx:
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.nvtx.range("fsdp_forward") if profile_nsys else nullcontext():
                    ev_f0.record()
                    with _autocast():
                        out = fsdp_model(x)
                        loss = loss_fn(out.view(-1, vocab_size).float(), y.view(-1))
                    ev_f1.record()
                with torch.cuda.nvtx.range("fsdp_backward") if profile_nsys else nullcontext():
                    loss.backward()
                    ev_b1.record()
                with torch.cuda.nvtx.range("fsdp_grad_sync") if profile_nsys else nullcontext():
                    fsdp_model.finish_gradient_synchronization()
                    ev_s1.record()
                with torch.cuda.nvtx.range("fsdp_optimizer") if profile_nsys else nullcontext():
                    optimizer.step()
                    ev_o1.record()

            torch.cuda.synchronize(device)
            t1 = time.perf_counter()

            step_times_ms.append((t1 - t0) * 1000.0)
            fwd_times_ms.append(ev_f0.elapsed_time(ev_f1))
            bwd_times_ms.append(ev_f1.elapsed_time(ev_b1))
            sync_times_ms.append(ev_b1.elapsed_time(ev_s1))
            opt_times_ms.append(ev_s1.elapsed_time(ev_o1))

        # Single profiled iteration (CUDA-only profiler avoids inflating CPU hook dispatch latency)
        if trace_path_str is not None:
            _barrier(backend, rank)
            torch.cuda.synchronize(device)
            prof_ctx = (
                torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False,
                    with_stack=False,
                )
                if rank == 0
                else nullcontext()
            )
            with prof_ctx as prof:
                optimizer.zero_grad(set_to_none=True)
                with _autocast():
                    out = fsdp_model(x)
                    loss = loss_fn(out.view(-1, vocab_size).float(), y.view(-1))
                loss.backward()
                fsdp_model.finish_gradient_synchronization()
                optimizer.step()
                torch.cuda.synchronize(device)
            if rank == 0 and prof is not None:
                tp = Path(trace_path_str)
                tp.parent.mkdir(parents=True, exist_ok=True)
                prof.export_chrome_trace(str(tp))
                print(f"Saved FSDP Chrome trace to {tp}")

        rank_result = {
            "rank": rank,
            "model_size": model_size,
            "master_dtype": master_dtype_name,
            "compute_dtype": compute_dtype_name,
            "device_name": device_name,
            "world_size": world_size,
            "local_batch_size": local_batch_size,
            "global_batch_size": local_batch_size * world_size,
            "context_length": context_length,
            "full_num_params": full_num_params,
            "param_gib": _gib(sharded_param_bytes),
            "grad_gib": _gib(grad_bytes),
            "opt_state_gib": _gib(opt_state_bytes),
            "after_init_alloc_gib": after_init_alloc_gib,
            "after_init_peak_gib": after_init_peak_gib,
            "steady_pre_opt_alloc_gib": steady_pre_opt_alloc_gib,
            "steady_pre_opt_peak_gib": steady_pre_opt_peak_gib,
            "steady_post_opt_alloc_gib": steady_post_opt_alloc_gib,
            "steady_post_opt_peak_gib": steady_post_opt_peak_gib,
            "step_times_ms": step_times_ms,
            "fwd_times_ms": fwd_times_ms,
            "bwd_times_ms": bwd_times_ms,
            "sync_times_ms": sync_times_ms,
            "opt_times_ms": opt_times_ms,
        }

        gathered: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rank_result)

        if rank == 0:
            def _agg(key: str) -> tuple[float, float]:
                vals = [v for e in gathered for v in e[key]]
                return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

            step_m, step_s = _agg("step_times_ms")
            fwd_m, fwd_s = _agg("fwd_times_ms")
            bwd_m, bwd_s = _agg("bwd_times_ms")
            sync_m, sync_s = _agg("sync_times_ms")
            opt_m, opt_s = _agg("opt_times_ms")

            row = {
                "model_size": model_size,
                "master_dtype": master_dtype_name,
                "compute_dtype": compute_dtype_name,
                "device_name": device_name,
                "world_size": world_size,
                "local_batch_size": local_batch_size,
                "global_batch_size": local_batch_size * world_size,
                "context_length": context_length,
                "full_num_params": full_num_params,
                "param_gib": max(e["param_gib"] for e in gathered),
                "grad_gib": max(e["grad_gib"] for e in gathered),
                "opt_state_gib": max(e["opt_state_gib"] for e in gathered),
                "after_init_alloc_gib": max(e["after_init_alloc_gib"] for e in gathered),
                "after_init_peak_gib": max(e["after_init_peak_gib"] for e in gathered),
                "steady_pre_opt_alloc_gib": max(e["steady_pre_opt_alloc_gib"] for e in gathered),
                "steady_pre_opt_peak_gib": max(e["steady_pre_opt_peak_gib"] for e in gathered),
                "steady_post_opt_alloc_gib": max(e["steady_post_opt_alloc_gib"] for e in gathered),
                "steady_post_opt_peak_gib": max(e["steady_post_opt_peak_gib"] for e in gathered),
                "overall_peak_gib": max(
                    max(e["steady_pre_opt_peak_gib"] for e in gathered),
                    max(e["steady_post_opt_peak_gib"] for e in gathered),
                ),
                "step_mean_ms": step_m,
                "step_std_ms": step_s,
                "fwd_mean_ms": fwd_m,
                "fwd_std_ms": fwd_s,
                "bwd_mean_ms": bwd_m,
                "bwd_std_ms": bwd_s,
                "sync_mean_ms": sync_m,
                "sync_std_ms": sync_s,
                "opt_mean_ms": opt_m,
                "opt_std_ms": opt_s,
            }
            _print_row(row)
            result_queue.put(row)

        _barrier(backend, rank)
    finally:
        dist.destroy_process_group()


def _print_row(r: dict[str, Any]) -> None:
    print(
        f"\n=== FSDP Benchmark: {r['model_size']} ({r['full_num_params']/1e6:.2f}M params) | "
        f"master={r['master_dtype']}, compute={r['compute_dtype']} | N={r['world_size']} ({r['device_name']}) | "
        f"Batch={r['global_batch_size']} ({r['local_batch_size']}/GPU), Ctx={r['context_length']} ==="
    )
    print(
        f"  Memory (GiB): params={r['param_gib']:.2f}, grads={r['grad_gib']:.2f}, opt_state={r['opt_state_gib']:.2f} | "
        f"init={r['after_init_peak_gib']:.2f}, pre_opt_peak={r['steady_pre_opt_peak_gib']:.2f} (live {r['steady_pre_opt_alloc_gib']:.2f}), "
        f"post_opt_peak={r['steady_post_opt_peak_gib']:.2f} (live {r['steady_post_opt_alloc_gib']:.2f}), overall_peak={r['overall_peak_gib']:.2f}"
    )
    print(
        f"  Timing (ms):  step={r['step_mean_ms']:.2f} ± {r['step_std_ms']:.2f} | "
        f"fwd={r['fwd_mean_ms']:.2f}, bwd={r['bwd_mean_ms']:.2f}, sync_tail={r['sync_mean_ms']:.2f}, opt={r['opt_mean_ms']:.2f}\n"
    )


def analyze_and_plot_trace(trace_path: Path, output_plot: Path, title: str) -> dict[str, Any]:
    """
    Analyze rank-0 Chrome trace for forward all-gather overlap vs compute stalls,
    and render a 2-panel timeline (full step + zoomed-in forward pass).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    data = json.loads(trace_path.read_text())
    events = data.get("traceEvents", [])

    gpu_kernels = [
        ev
        for ev in events
        if ev.get("ph") == "X"
        and ev.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        and ev.get("dur", 0) > 0
    ]
    cpu_phases = {
        ev["name"]: (ev["ts"], ev["ts"] + ev["dur"])
        for ev in events
        if ev.get("ph") == "X"
        and ev.get("name") in ("fsdp_forward", "fsdp_backward", "fsdp_grad_sync", "fsdp_optimizer")
    }

    t_min = min(ev["ts"] for ev in gpu_kernels)
    t_max = max(ev["ts"] + ev["dur"] for ev in gpu_kernels)
    total_ms = (t_max - t_min) / 1000.0

    compute_bars: list[tuple[float, float]] = []
    ag_bars: list[tuple[float, float]] = []
    rs_bars: list[tuple[float, float]] = []
    ar_bars: list[tuple[float, float]] = []

    for ev in gpu_kernels:
        name = str(ev.get("name", "")).lower()
        s = (ev["ts"] - t_min) / 1000.0
        w = ev["dur"] / 1000.0
        if "nccl" in name:
            if "allgather" in name or "all_gather" in name:
                ag_bars.append((s, w))
            elif "reducescatter" in name or "reduce_scatter" in name:
                rs_bars.append((s, w))
            else:
                ar_bars.append((s, w))
        else:
            compute_bars.append((s, w))

    def _merge(bars: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not bars:
            return []
        pts = sorted((s, s + w) for s, w in bars)
        out = [pts[0]]
        for s, e in pts[1:]:
            if s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        return out

    def _overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
        i = j = 0
        tot = 0.0
        while i < len(a) and j < len(b):
            lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
            if hi > lo:
                tot += hi - lo
            if a[i][1] < b[j][1]:
                i += 1
            else:
                j += 1
        return tot

    # Locate the forward pass window using the first reduce_scatter (marks start of backward)
    # or CPU fsdp_backward start timestamp.
    fwd_end_ms = (
        min(s for s, _ in rs_bars)
        if rs_bars
        else ((cpu_phases["fsdp_forward"][1] - t_min) / 1000.0 if "fsdp_forward" in cpu_phases else total_ms * 0.3)
    )

    fwd_comp = _merge([(s, w) for s, w in compute_bars if s < fwd_end_ms])
    fwd_ag = _merge([(s, w) for s, w in ag_bars if s < fwd_end_ms])
    fwd_ag_total = sum(e - s for s, e in fwd_ag)
    fwd_comp_total = sum(e - s for s, e in fwd_comp)
    fwd_ag_overlapped = _overlap(fwd_comp, fwd_ag)
    fwd_ag_exposed = fwd_ag_total - fwd_ag_overlapped

    all_comp = _merge(compute_bars)
    all_ag = _merge(ag_bars)
    all_rs = _merge(rs_bars)
    ag_total = sum(e - s for s, e in all_ag)
    ag_overlap = _overlap(all_comp, all_ag)
    rs_total = sum(e - s for s, e in all_rs)
    rs_overlap = _overlap(all_comp, all_rs)

    # Measure gaps on compute stream where an all-gather is running alone (true stall waiting for AG!)
    stall_gaps: list[tuple[float, float]] = []
    for k in range(len(fwd_comp) - 1):
        g_start, g_end = fwd_comp[k][1], fwd_comp[k + 1][0]
        if g_end - g_start > 0.02:
            ov = _overlap([(g_start, g_end)], fwd_ag)
            if ov > 0.01:
                stall_gaps.append((g_start, g_end - g_start))

    stats = {
        "total_gpu_ms": total_ms,
        "fwd_window_ms": fwd_end_ms,
        "fwd_compute_busy_ms": fwd_comp_total,
        "fwd_ag_count": sum(1 for s, _ in ag_bars if s < fwd_end_ms),
        "fwd_ag_active_ms": fwd_ag_total,
        "fwd_ag_overlapped_ms": fwd_ag_overlapped,
        "fwd_ag_overlapped_pct": (fwd_ag_overlapped / fwd_ag_total * 100.0) if fwd_ag_total > 0 else 0.0,
        "fwd_ag_exposed_ms": fwd_ag_exposed,
        "fwd_stall_count": len(stall_gaps),
        "total_ag_active_ms": ag_total,
        "total_ag_overlapped_pct": (ag_overlap / ag_total * 100.0) if ag_total > 0 else 0.0,
        "total_rs_active_ms": rs_total,
        "total_rs_overlapped_pct": (rs_overlap / rs_total * 100.0) if rs_total > 0 else 0.0,
    }
    print(f"Trace stats ({trace_path.name}): {json.dumps(stats, indent=2)}")

    fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(13.8, 6.2), dpi=170)

    for ax in (ax_full, ax_zoom):
        if compute_bars:
            ax.broken_barh(compute_bars, (2.15, 0.7), facecolors="#2563eb", edgecolors="none", alpha=0.92)
        if ag_bars:
            ax.broken_barh(ag_bars, (1.15, 0.7), facecolors="#ea580c", edgecolors="none", alpha=0.95)
        if rs_bars:
            ax.broken_barh(rs_bars, (0.15, 0.7), facecolors="#dc2626", edgecolors="none", alpha=0.95)
        if ar_bars:
            ax.broken_barh(ar_bars, (0.15, 0.7), facecolors="#9333ea", edgecolors="none", alpha=0.95)
        ax.set_yticks([0.5, 1.5, 2.5])
        ax.set_yticklabels(["NCCL Reduce-Scatter\n/ Norm All-Reduce", "NCCL All-Gather\n(Weight Prefetch)", "Compute Stream\n(Fwd / Bwd / Opt)"], fontsize=8.8)
        ax.set_ylim(0, 3.1)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    ax_full.set_xlim(0, total_ms * 1.02)
    ax_full.axvline(fwd_end_ms, color="#0f172a", linestyle=":", linewidth=1.3)
    ax_full.text(fwd_end_ms + total_ms * 0.005, 2.9, "← Fwd | Bwd →", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax_full.set_title(
        f"Full Step ({total_ms:.1f} ms) — All-Gather: {ag_total:.1f} ms ({stats['total_ag_overlapped_pct']:.1f}% overlapped) | "
        f"Reduce-Scatter: {rs_total:.1f} ms ({stats['total_rs_overlapped_pct']:.1f}% overlapped)",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
    )

    zoom_hi = min(fwd_end_ms * 1.05, total_ms)
    zoom_lo = 0.0
    if zoom_hi > 45.0:
        # Zoom into a crisp 35 ms window in the middle of the forward pass so individual layers are clearly visible
        mid = fwd_end_ms * 0.45
        zoom_lo = max(0.0, mid - 17.5)
        zoom_hi = min(fwd_end_ms, mid + 17.5)
    ax_zoom.set_xlim(zoom_lo, zoom_hi)
    ax_zoom.set_xlabel("Time since first GPU kernel in training step (ms)", fontsize=10)
    ax_zoom.set_title(
        f"Forward Pass Zoom ({zoom_lo:.1f}–{zoom_hi:.1f} ms) — Full Fwd Window: {fwd_end_ms:.1f} ms | "
        f"Fwd Compute Busy: {fwd_comp_total:.1f} ms | Fwd All-Gather: {fwd_ag_total:.1f} ms "
        f"({stats['fwd_ag_overlapped_pct']:.1f}% overlapped, {fwd_ag_exposed:.1f} ms exposed)",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
    )

    handles = [
        mpatches.Patch(color="#2563eb", label="CUDA Compute Kernels"),
        mpatches.Patch(color="#ea580c", label="NCCL All-Gather (Weights)"),
        mpatches.Patch(color="#dc2626", label="NCCL Reduce-Scatter (Grads)"),
        mpatches.Patch(color="#9333ea", label="NCCL All-Reduce (RMSNorm)"),
    ]
    ax_full.legend(handles=handles, loc="upper right", frameon=True, fontsize=8.3, ncol=2)

    fig.suptitle(title, fontsize=12.2, fontweight="bold")
    fig.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved FSDP timeline plot to {output_plot}")
    return stats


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
    parser = argparse.ArgumentParser(description="Benchmark and profile FSDP memory, speed, and all-gather overlap")
    parser.add_argument("--model_size", type=str, default="xl", choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--master_dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--compute_dtype", type=str, default="bfloat16", choices=["none", "float32", "bfloat16", "float16"])
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--context_length", type=int, default=512)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--backend", type=str, default="nccl", choices=["nccl", "gloo"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--master_port", type=int, default=0)
    parser.add_argument("--profile_nsys", action="store_true")
    parser.add_argument("--trace_path", type=Path, default=None)
    parser.add_argument("--timeline_plot", type=Path, default=None)
    parser.add_argument("--output_csv", type=Path, default=None)
    parser.add_argument("--append_csv", action="store_true")
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--plot_title", type=str, default=None)
    args = parser.parse_args()

    port = args.master_port if args.master_port > 0 else _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(
        _worker,
        args=(
            args.world_size,
            args.model_size,
            args.master_dtype,
            args.compute_dtype,
            args.batch_size,
            args.context_length,
            args.vocab_size,
            args.backend,
            args.warmup,
            args.iters,
            args.profile_nsys,
            str(args.trace_path) if args.trace_path else None,
            port,
            q,
        ),
        nprocs=args.world_size,
        join=True,
    )
    row = q.get()

    if args.trace_path and args.timeline_plot and args.trace_path.exists():
        stats = analyze_and_plot_trace(
            args.trace_path,
            args.timeline_plot,
            title=args.plot_title
            or f"FSDP Timeline: {args.model_size} (master={args.master_dtype}, compute={args.compute_dtype}, 2× A100 NV12)",
        )
        row.update({f"trace_{k}": v for k, v in stats.items()})

    if args.output_csv:
        save_csv([row], args.output_csv, append=args.append_csv)
        print(f"Saved CSV to {args.output_csv}")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(row, indent=2))
        print(f"Saved JSON to {args.output_json}")


if __name__ == "__main__":
    main()
