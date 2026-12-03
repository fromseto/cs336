from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _size_to_bytes(size_mb: float, size_unit: str) -> int:
    base = 1024 * 1024 if size_unit == "binary" else 1_000_000
    return int(round(size_mb * base))


def _format_size_label(size_mb: float, size_unit: str) -> str:
    if size_unit == "binary":
        if math.isclose(size_mb, 1024.0, rel_tol=1e-6):
            return "1 GiB (1024 MiB)"
        return f"{size_mb:g} MiB"
    if math.isclose(size_mb, 1000.0, rel_tol=1e-6):
        return "1 GB (1000 MB)"
    return f"{size_mb:g} MB"


def _barrier(backend: str, local_rank: int | None) -> None:
    if backend == "nccl" and local_rank is not None:
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


def _benchmark_worker(
    rank: int,
    world_size: int,
    sizes_mb: list[float],
    size_unit: str,
    dtype_name: str,
    backend: str,
    device_type: str,
    warmup: int,
    iters: int,
    master_port: int,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)

    is_cuda = device_type == "cuda"
    local_rank: int | None = None

    if is_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
        num_devices = torch.cuda.device_count()
        if backend == "nccl":
            if rank >= num_devices:
                raise RuntimeError(
                    f"Rank {rank} attempted to use GPU {rank}, but only {num_devices} GPU(s) are available. "
                    "NCCL requires 1 distinct physical GPU per process."
                )
            local_rank = rank
        else:
            local_rank = rank % num_devices

        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        device_name = torch.cuda.get_device_name(local_rank)
    else:
        device = torch.device("cpu")
        device_name = "CPU"

    dtype = DTYPE_MAP[dtype_name]
    elem_size = torch.empty((), dtype=dtype).element_size()

    if backend == "nccl" and is_cuda:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size, device_id=device)
    else:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    try:
        _barrier(backend, local_rank)

        # Periodically refill tensor so repeated in-place SUM all-reduces cannot overflow to inf.
        max_finite = torch.finfo(dtype).max
        safe_steps = max(1, int(math.log(max_finite / max(world_size, 2), max(world_size, 2))) - 2)
        reset_every = min(safe_steps, 16)

        rank_measurements: list[dict[str, Any]] = []

        for size_mb in sizes_mb:
            target_bytes = _size_to_bytes(size_mb, size_unit)
            num_elements = max(1, target_bytes // elem_size)
            actual_bytes = num_elements * elem_size

            tensor = torch.full((num_elements,), float(rank + 1), dtype=dtype, device=device)

            # Warmup steps (also verify correctness on the first call)
            expected_sum = float(world_size * (world_size + 1) // 2)
            for step in range(warmup):
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=False)
                if step == 0:
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    first_val = float(tensor[0].item())
                    last_val = float(tensor[-1].item())
                    if not (math.isclose(first_val, expected_sum, rel_tol=1e-2) and math.isclose(last_val, expected_sum, rel_tol=1e-2)):
                        raise AssertionError(
                            f"All-reduce verification failed on rank {rank}: got ({first_val}, {last_val}), expected {expected_sum}"
                        )
                if (step + 1) % reset_every == 0:
                    tensor.fill_(1.0)

            tensor.fill_(1.0)
            if is_cuda:
                torch.cuda.synchronize(device)
            _barrier(backend, local_rank)

            wall_times_s: list[float] = []
            cuda_event_times_s: list[float] = []

            for step in range(iters):
                if step > 0 and step % reset_every == 0:
                    tensor.fill_(1.0)

                if is_cuda:
                    # Align ranks on both CPU and GPU before recording start of collective
                    _barrier(backend, local_rank)
                    torch.cuda.synchronize(device)

                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)

                    t0 = time.perf_counter()
                    start_event.record()
                    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=False)
                    end_event.record()
                    torch.cuda.synchronize(device)
                    t1 = time.perf_counter()

                    wall_times_s.append(t1 - t0)
                    cuda_event_times_s.append(start_event.elapsed_time(end_event) / 1000.0)
                else:
                    _barrier(backend, local_rank)
                    t0 = time.perf_counter()
                    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=False)
                    t1 = time.perf_counter()
                    wall_times_s.append(t1 - t0)

            rank_measurements.append(
                {
                    "rank": rank,
                    "size_mb": size_mb,
                    "size_label": _format_size_label(size_mb, size_unit),
                    "size_bytes": actual_bytes,
                    "num_elements": num_elements,
                    "wall_times_s": wall_times_s,
                    "cuda_event_times_s": cuda_event_times_s,
                }
            )

            del tensor
            if is_cuda:
                torch.cuda.empty_cache()

        gathered: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rank_measurements)

        if rank == 0:
            rows: list[dict[str, Any]] = []
            for idx, size_mb in enumerate(sizes_mb):
                per_rank_entries = [gathered[r][idx] for r in range(world_size)]
                actual_bytes = per_rank_entries[0]["size_bytes"]
                size_label = per_rank_entries[0]["size_label"]
                num_elements = per_rank_entries[0]["num_elements"]

                all_wall_ms = [t * 1000.0 for entry in per_rank_entries for t in entry["wall_times_s"]]
                per_rank_wall_means_ms = [statistics.mean(entry["wall_times_s"]) * 1000.0 for entry in per_rank_entries]
                # Step-level max across ranks captures true collective completion time per iteration
                step_max_wall_ms = [
                    max(per_rank_entries[r]["wall_times_s"][it] for r in range(world_size)) * 1000.0
                    for it in range(iters)
                ]

                wall_mean_ms = statistics.mean(all_wall_ms)
                wall_std_ms = statistics.stdev(all_wall_ms) if len(all_wall_ms) > 1 else 0.0
                wall_median_ms = statistics.median(all_wall_ms)
                wall_min_ms = min(all_wall_ms)
                wall_max_ms = max(all_wall_ms)
                step_max_mean_ms = statistics.mean(step_max_wall_ms)

                if is_cuda:
                    all_evt_ms = [t * 1000.0 for entry in per_rank_entries for t in entry["cuda_event_times_s"]]
                    cuda_mean_ms: float | None = statistics.mean(all_evt_ms)
                    cuda_std_ms: float | None = statistics.stdev(all_evt_ms) if len(all_evt_ms) > 1 else 0.0
                    cuda_median_ms: float | None = statistics.median(all_evt_ms)
                else:
                    cuda_mean_ms = None
                    cuda_std_ms = None
                    cuda_median_ms = None

                # Algorithmic BW = S / t (GB/s, decimal 1e9 per nccl-tests convention)
                # Bus BW = 2 * (N - 1) / N * AlgBW (matches ring all-reduce 2*(N-1)/N * S/W)
                primary_time_s = (cuda_mean_ms if cuda_mean_ms is not None else wall_mean_ms) / 1000.0
                alg_bw_gbps = (actual_bytes / primary_time_s) / 1e9
                bus_bw_factor = 2.0 * (world_size - 1) / world_size
                bus_bw_gbps = bus_bw_factor * alg_bw_gbps

                wall_alg_bw_gbps = (actual_bytes / (wall_mean_ms / 1000.0)) / 1e9
                wall_bus_bw_gbps = bus_bw_factor * wall_alg_bw_gbps

                rows.append(
                    {
                        "backend": backend,
                        "device_type": device_type,
                        "device_name": device_name,
                        "dtype": dtype_name,
                        "world_size": world_size,
                        "size_mb": size_mb,
                        "size_unit": size_unit,
                        "size_label": size_label,
                        "size_bytes": actual_bytes,
                        "num_elements": num_elements,
                        "warmup": warmup,
                        "iters": iters,
                        "wall_mean_ms": wall_mean_ms,
                        "wall_std_ms": wall_std_ms,
                        "wall_median_ms": wall_median_ms,
                        "wall_min_ms": wall_min_ms,
                        "wall_max_ms": wall_max_ms,
                        "step_max_mean_ms": step_max_mean_ms,
                        "per_rank_wall_means_ms": per_rank_wall_means_ms,
                        "cuda_mean_ms": cuda_mean_ms,
                        "cuda_std_ms": cuda_std_ms,
                        "cuda_median_ms": cuda_median_ms,
                        "alg_bw_gbps": alg_bw_gbps,
                        "bus_bw_gbps": bus_bw_gbps,
                        "wall_alg_bw_gbps": wall_alg_bw_gbps,
                        "wall_bus_bw_gbps": wall_bus_bw_gbps,
                    }
                )

            _print_table(rows, world_size, backend, device_type, device_name, is_cuda)
            result_queue.put(rows)

        _barrier(backend, local_rank)
    finally:
        dist.destroy_process_group()


def _print_table(
    rows: list[dict[str, Any]],
    world_size: int,
    backend: str,
    device_type: str,
    device_name: str,
    is_cuda: bool,
) -> None:
    print(f"\n--- World Size: {world_size} | Backend: {backend} | Device: {device_type} ({device_name}) ---")
    if is_cuda:
        header = (
            f"{'Size':<18} | {'CUDA Event (ms)':<19} | {'Wall Sync (ms)':<19} | "
            f"{'Alg BW (GB/s)':<14} | {'Bus BW (GB/s)':<14}"
        )
        print(header)
        print("-" * len(header))
        for r in rows:
            cuda_str = f"{r['cuda_mean_ms']:.4f} ± {r['cuda_std_ms']:.4f}"
            wall_str = f"{r['wall_mean_ms']:.4f} ± {r['wall_std_ms']:.4f}"
            print(
                f"{r['size_label']:<18} | {cuda_str:<19} | {wall_str:<19} | "
                f"{r['alg_bw_gbps']:<14.2f} | {r['bus_bw_gbps']:<14.2f}"
            )
    else:
        header = (
            f"{'Size':<18} | {'Wall Mean ± Std (ms)':<22} | {'Median (ms)':<12} | "
            f"{'Alg BW (GB/s)':<14} | {'Bus BW (GB/s)':<14}"
        )
        print(header)
        print("-" * len(header))
        for r in rows:
            wall_str = f"{r['wall_mean_ms']:.3f} ± {r['wall_std_ms']:.3f}"
            print(
                f"{r['size_label']:<18} | {wall_str:<22} | {r['wall_median_ms']:<12.3f} | "
                f"{r['alg_bw_gbps']:<14.3f} | {r['bus_bw_gbps']:<14.3f}"
            )
    print()


CSV_FIELDS = [
    "backend",
    "device_type",
    "device_name",
    "dtype",
    "world_size",
    "size_mb",
    "size_unit",
    "size_label",
    "size_bytes",
    "num_elements",
    "warmup",
    "iters",
    "wall_mean_ms",
    "wall_std_ms",
    "wall_median_ms",
    "wall_min_ms",
    "wall_max_ms",
    "step_max_mean_ms",
    "cuda_mean_ms",
    "cuda_std_ms",
    "cuda_median_ms",
    "alg_bw_gbps",
    "bus_bw_gbps",
    "wall_alg_bw_gbps",
    "wall_bus_bw_gbps",
]


def save_csv(rows: list[dict[str, Any]], output_csv: Path, append: bool = False) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not append or not output_csv.exists() or output_csv.stat().st_size == 0
    mode = "a" if append else "w"
    with output_csv.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_csv(csv_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    float_fields = {
        "size_mb",
        "wall_mean_ms",
        "wall_std_ms",
        "wall_median_ms",
        "wall_min_ms",
        "wall_max_ms",
        "step_max_mean_ms",
        "cuda_mean_ms",
        "cuda_std_ms",
        "cuda_median_ms",
        "alg_bw_gbps",
        "bus_bw_gbps",
        "wall_alg_bw_gbps",
        "wall_bus_bw_gbps",
    }
    int_fields = {"world_size", "size_bytes", "num_elements", "warmup", "iters"}
    for path in csv_paths:
        with path.open("r", newline="") as f:
            for raw in csv.DictReader(f):
                parsed: dict[str, Any] = dict(raw)
                for k in int_fields:
                    if parsed.get(k):
                        parsed[k] = int(parsed[k])
                for k in float_fields:
                    val = parsed.get(k, "")
                    parsed[k] = float(val) if val not in ("", "None", None) else None
                rows.append(parsed)
    return rows


def plot_results(rows: list[dict[str, Any]], output_plot: Path, title: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["backend"]), str(row["device_type"]), int(row["world_size"]))
        groups.setdefault(key, []).append(row)

    fig, (ax_lat, ax_bw) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)

    for (backend, device_type, ws), grp in sorted(groups.items()):
        grp_sorted = sorted(grp, key=lambda r: r["size_bytes"])
        sizes_mib = [r["size_bytes"] / (1024 * 1024) for r in grp_sorted]
        use_cuda_evt = device_type == "cuda" and all(r.get("cuda_mean_ms") is not None for r in grp_sorted)
        lat_ms = [r["cuda_mean_ms"] if use_cuda_evt else r["wall_mean_ms"] for r in grp_sorted]
        lat_std = [r["cuda_std_ms"] if use_cuda_evt else r["wall_std_ms"] for r in grp_sorted]
        bus_bw = [r["bus_bw_gbps"] for r in grp_sorted]

        label = f"{backend.upper()} / {device_type.upper()} (N={ws})"
        ax_lat.errorbar(sizes_mib, lat_ms, yerr=lat_std, marker="o", linewidth=2, capsize=3, label=label)
        ax_bw.plot(sizes_mib, bus_bw, marker="s", linewidth=2, label=label)

    unique_sizes = sorted({r["size_bytes"] / (1024 * 1024) for r in rows})
    tick_labels = ["1 GiB" if math.isclose(s, 1024.0, rel_tol=1e-3) else f"{s:g} MiB" for s in unique_sizes]

    ax_lat.set_xscale("log")
    ax_lat.set_yscale("log")
    ax_lat.set_xticks(unique_sizes)
    ax_lat.set_xticklabels(tick_labels)
    ax_lat.set_xlabel("Tensor Size (float32)")
    ax_lat.set_ylabel("Mean All-Reduce Latency (ms)")
    ax_lat.set_title("All-Reduce Latency vs. Tensor Size")
    ax_lat.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_lat.legend(frameon=True)

    ax_bw.set_xscale("log")
    ax_bw.set_xticks(unique_sizes)
    ax_bw.set_xticklabels(tick_labels)
    max_bw = max(r["bus_bw_gbps"] for r in rows)
    min_bw = min(r["bus_bw_gbps"] for r in rows)
    if min_bw > 0 and max_bw / min_bw > 30:
        ax_bw.set_yscale("log")
    ax_bw.set_xlabel("Tensor Size (float32)")
    ax_bw.set_ylabel("Effective Bus Bandwidth (GB/s)")
    ax_bw.set_title("Effective Bus Bandwidth (2·(N−1)/N · S/t)")
    ax_bw.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_bw.legend(frameon=True)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {output_plot}")


def benchmark_all_reduce(
    world_sizes: list[int],
    sizes_mb: list[float],
    backend: str = "nccl",
    device_type: str = "cuda",
    size_unit: str = "binary",
    dtype_name: str = "float32",
    warmup: int = 5,
    iters: int = 20,
    master_port: int = 0,
) -> list[dict[str, Any]]:
    print("\n=====================================================================")
    print("Benchmarking Single-Node All-Reduce")
    print(f"Backend: {backend} | Device: {device_type} | Dtype: {dtype_name} | Unit: {size_unit}")
    print(f"Sizes: {[_format_size_label(s, size_unit) for s in sizes_mb]}")
    print(f"World sizes: {world_sizes} | Warmup: {warmup} | Iters: {iters}")
    print("=====================================================================")

    if device_type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested (--device cuda), but torch.cuda.is_available() is False.")
        device_count = torch.cuda.device_count()
        if backend == "nccl":
            for ws in world_sizes:
                if ws > device_count:
                    names = ", ".join(torch.cuda.get_device_name(i) for i in range(device_count))
                    raise ValueError(
                        f"\n[Hardware Limitation] Requested NCCL benchmark with world_size={ws}, "
                        f"but this machine only has {device_count} physical GPU(s) visible ({names}).\n"
                        "NVIDIA NCCL strictly requires 1 distinct physical GPU per process.\n"
                        "Options:\n"
                        f"1. Run NCCL up to available GPUs: --backend nccl --device cuda --world_sizes {' '.join(str(x) for x in world_sizes if x <= device_count) or '2'}\n"
                        "2. Compare multi-process scaling (2, 4, 6) on CPU with: --backend gloo --device cpu --world_sizes 2 4 6\n"
                        "3. Run NCCL with 4 or 6 GPUs on a node with >=6 GPUs."
                    )

    ctx = mp.get_context("spawn")
    all_rows: list[dict[str, Any]] = []

    for ws in world_sizes:
        port = master_port if master_port > 0 else _find_free_port()
        result_queue = ctx.Queue()
        mp.spawn(
            _benchmark_worker,
            args=(ws, sizes_mb, size_unit, dtype_name, backend, device_type, warmup, iters, port, result_queue),
            nprocs=ws,
            join=True,
        )
        rows = result_queue.get()
        all_rows.extend(rows)

    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-node multi-process PyTorch all-reduce benchmark")
    parser.add_argument("--backend", type=str, default="nccl", choices=["gloo", "nccl"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", type=str, default="float32", choices=list(DTYPE_MAP.keys()))
    parser.add_argument("--world_sizes", type=int, nargs="+", default=[2], help="List of world sizes (e.g. 2 4 6)")
    parser.add_argument(
        "--sizes_mb",
        type=float,
        nargs="+",
        default=[1.0, 10.0, 100.0, 1024.0],
        help="Tensor sizes in MiB (binary, default: 1 10 100 1024 for 1 MiB..1 GiB) or MB (decimal)",
    )
    parser.add_argument("--size_unit", type=str, default="binary", choices=["binary", "decimal"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--master_port", type=int, default=0, help="Master port (0 = auto-select free port)")
    parser.add_argument("--output_csv", type=Path, default=None, help="Optional CSV output path")
    parser.add_argument("--append_csv", action="store_true", help="Append to --output_csv instead of overwriting")
    parser.add_argument("--output_json", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--output_plot", type=Path, default=None, help="Optional matplotlib plot path (.png/.pdf)")
    parser.add_argument("--plot_title", type=str, default=None, help="Optional title for --output_plot")
    parser.add_argument(
        "--plot_from_csv",
        type=Path,
        nargs="+",
        default=None,
        help="Skip benchmarking and render --output_plot from one or more CSV files",
    )

    args = parser.parse_args()

    if args.plot_from_csv:
        if not args.output_plot:
            raise ValueError("--output_plot is required when using --plot_from_csv")
        rows = load_csv(args.plot_from_csv)
        plot_results(rows, args.output_plot, title=args.plot_title)
        return

    rows = benchmark_all_reduce(
        world_sizes=args.world_sizes,
        sizes_mb=args.sizes_mb,
        backend=args.backend,
        device_type=args.device,
        size_unit=args.size_unit,
        dtype_name=args.dtype,
        warmup=args.warmup,
        iters=args.iters,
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
        plot_results(rows, args.output_plot, title=args.plot_title)


if __name__ == "__main__":
    main()
