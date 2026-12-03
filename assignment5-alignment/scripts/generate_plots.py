"""Generate all publication-quality plots for both the Main Assignment (Reasoning RL)
and the Optional Supplement (Instruction Tuning & RLHF/DPO).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_seed_runs(group_dir: Path, filename: str) -> list[tuple[str, list[dict]]]:
    runs = []
    if not group_dir.exists():
        return runs
    for sd in sorted(group_dir.glob("seed_*")):
        rows = read_jsonl(sd / filename)
        if rows:
            runs.append((sd.name, rows))
    return runs


def plot_multi_seed_curve(
    ax,
    runs: list[tuple[str, list[dict]]],
    metric: str,
    label: str,
    color: str,
    show_seeds: bool = True,
    band: str = "minmax",
    linestyle: str = "-",
    max_step: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not runs:
        return None
    step_sets = [
        {r["step"] for r in rows if metric in r and (max_step is None or r["step"] <= max_step)}
        for _, rows in runs
    ]
    common_steps = sorted(set.intersection(*step_sets)) if step_sets else []
    if not common_steps:
        return None
    mat = []
    for _, rows in runs:
        by_step = {r["step"]: float(r[metric]) for r in rows if metric in r}
        mat.append([by_step[s] for s in common_steps])
    arr = np.asarray(mat, dtype=float)
    steps = np.asarray(common_steps, dtype=float)
    mean = arr.mean(axis=0)
    if show_seeds and len(runs) > 1:
        for row in arr:
            ax.plot(steps, row, color=color, alpha=0.22, linewidth=0.9, linestyle="--")
    if len(runs) > 1:
        if band == "std":
            std = arr.std(axis=0, ddof=1)
            lo, hi = mean - std, mean + std
        else:
            lo, hi = arr.min(axis=0), arr.max(axis=0)
        ax.fill_between(steps, lo, hi, color=color, alpha=0.16)
    ax.plot(steps, mean, color=color, linewidth=2.0, linestyle=linestyle, label=f"{label} (n={len(runs)})")
    return steps, mean, arr


def plot_main_assignment(base_dir: Path = Path("results/main")) -> None:
    out_dir = base_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prompting baselines
    pb_path = base_dir / "prompting_baselines" / "summary.json"
    if pb_path.exists():
        pb = json.loads(pb_path.read_text(encoding="utf-8"))
        names = ["question_only", "r1_zero", "r1_zero_three_shot"]
        labels = ["question_only\n(0-shot)", "r1_zero\n(0-shot)", "r1_zero_three_shot\n(3-shot)"]
        c1 = [pb["prompts"][n]["cat1_format1_correct1"] for n in names]
        c2 = [pb["prompts"][n]["cat2_format1_correct0"] for n in names]
        c3 = [pb["prompts"][n]["cat3_format0_correct0"] for n in names]
        accs = [pb["prompts"][n]["accuracy"] * 100 for n in names]
        fmts = [pb["prompts"][n]["format_rate"] * 100 for n in names]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        x = np.arange(len(names))
        ax1.bar(x, c1, label="Cat 1: Format=1, Correct=1", color="#2a9d8f")
        ax1.bar(x, c2, bottom=c1, label="Cat 2: Format=1, Correct=0", color="#e9c46a")
        ax1.bar(x, c3, bottom=np.array(c1) + np.array(c2), label="Cat 3: Format=0, Correct=0", color="#e76f51")
        ax1.set_xticks(x, labels)
        ax1.set_ylabel("Number of GSM8K Test Examples (n=1,319)")
        ax1.set_title("Response Category Breakdown")
        ax1.legend(loc="best")

        w = 0.35
        b1 = ax2.bar(x - w / 2, fmts, width=w, label="Format Rate (%)", color="#457b9d")
        b2 = ax2.bar(x + w / 2, accs, width=w, label="Accuracy (%)", color="#2a9d8f")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)
        ax2.set_xticks(x, labels)
        ax2.set_ylim(0, 108)
        ax2.set_ylabel("Percentage (%)")
        ax2.set_title("Format Rate vs. Accuracy on GSM8K")
        ax2.legend(loc="best")

        fig.suptitle("OLMo-2-0425-1B Prompting Baselines on GSM8K Test (temp=1.0, max_tokens=512)")
        fig.tight_layout()
        fig.savefig(out_dir / "fig1_prompting_baselines.png")
        plt.close(fig)

    # 2. Standard on-policy GRPO (all required metrics)
    std_train = load_seed_runs(base_dir / "standard_on_policy", "train_metrics.jsonl")
    std_val = load_seed_runs(base_dir / "standard_on_policy", "val_metrics.jsonl")
    if std_train and std_val:
        fig, axes = plt.subplots(2, 4, figsize=(16, 7.4))
        panels = [
            (axes[0, 0], std_val, "val_reward", "Val Reward (Accuracy)", "#2a9d8f"),
            (axes[0, 1], std_val, "val_format_reward", "Val Format Reward", "#457b9d"),
            (axes[0, 2], std_val, "val_avg_response_len", "Val Avg Response Length (tok)", "#6d597a"),
            (axes[0, 3], std_train, "train_reward", "Train Reward (Total)", "#1d3557"),
            (axes[1, 0], std_train, "train_format_reward", "Train Format Reward", "#264653"),
            (axes[1, 1], std_train, "loss", "Policy Gradient Loss", "#e76f51"),
            (axes[1, 2], std_train, "grad_norm", "Gradient Norm (pre-clip)", "#f4a261"),
            (axes[1, 3], std_train, "token_entropy", "Token Entropy (nats)", "#8d99ae"),
        ]
        for ax, runs, key, title, color in panels:
            plot_multi_seed_curve(ax, runs, key, "GRPO (std)", color, show_seeds=True, band="minmax")
            if key == "val_reward":
                ax.axhline(0.25, color="black", linestyle=":", linewidth=1.2, label="25% target")
            ax.set_title(title)
            ax.set_xlabel("Rollout Step")
            ax.legend(loc="best", fontsize=7.5)
        fig.suptitle(
            "Standard On-Policy GRPO (OLMo-2-0425-1B, r1_zero, lr=1e-5) — Mean, Min–Max Band, & Individual Seeds"
        )
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_standard_grpo_metrics.png")
        plt.close(fig)

    # 3. Learning rate sweep
    lr_entries = [
        (3e-6, "3e-6", base_dir / "lr_sweep" / "lr_3e-6", "#457b9d"),
        (1e-5, "1e-5 (default)", base_dir / "standard_on_policy", "#2a9d8f"),
        (3e-5, "3e-5", base_dir / "lr_sweep" / "lr_3e-5", "#f4a261"),
        (1e-4, "1e-4", base_dir / "lr_sweep" / "lr_1e-4", "#e76f51"),
    ]
    lr_points = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    loaded_lr = [(lr_val, label, load_seed_runs(gdir, "val_metrics.jsonl"), color) for lr_val, label, gdir, color in lr_entries]
    loaded_lr = [x for x in loaded_lr if x[2]]
    common_max_step = min(max(r["step"] for r in rows) for _, _, runs, _ in loaded_lr for _, rows in runs) if loaded_lr else None
    for lr_val, label, runs, color in loaded_lr:
        plot_multi_seed_curve(ax2, runs, "val_reward", f"lr={label}", color, show_seeds=True, band="minmax", max_step=common_max_step)
        finals = [
            next(r["val_reward"] for r in reversed(rows) if common_max_step is None or r["step"] <= common_max_step)
            for _, rows in runs
        ]
        lr_points.append((lr_val, np.mean(finals), np.std(finals, ddof=1) if len(finals) > 1 else 0.0, finals))
    if lr_points:
        xs = [p[0] for p in lr_points]
        ys = [p[1] for p in lr_points]
        es = [p[2] for p in lr_points]
        ax1.errorbar(xs, ys, yerr=es, fmt="-o", color="#1d3557", capsize=5, linewidth=2.0, markersize=7)
        for lr_val, mean_v, _, finals in lr_points:
            for fv in finals:
                ax1.scatter([lr_val], [fv], color="#e76f51", alpha=0.6, s=28, zorder=4)
            ax1.annotate(f"{mean_v:.3f}", (lr_val, mean_v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5)
        ax1.set_xscale("log")
        ax1.set_xlabel("Learning Rate (log scale)")
        ax1.set_ylabel("Final Validation Reward")
        ax1.set_title("Final Val Reward vs. Learning Rate")
        ax2.set_xlabel("Rollout Step")
        ax2.set_ylabel("Validation Reward")
        ax2.set_title("Validation Reward Trajectories by LR")
        ax2.legend(loc="best")
        fig.suptitle("GRPO Learning Rate Sweep (Mean ± Std / Min–Max Across Seeds)")
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_lr_sweep.png")
    plt.close(fig)

    # 4. Prompt ablation
    prompt_groups = [
        ("r1_zero (0-shot)", base_dir / "standard_on_policy", "#2a9d8f"),
        ("question_only (0-shot)", base_dir / "prompt_ablation" / "question_only", "#e76f51"),
        ("r1_zero_three_shot (3-shot)", base_dir / "prompt_ablation" / "r1_zero_three_shot", "#457b9d"),
    ]
    _plot_4panel_comparison(
        prompt_groups,
        title="Prompt Ablation on On-Policy GRPO (Mean & Min–Max Across Seeds)",
        out_path=out_dir / "fig4_prompt_ablation.png",
        panels=[
            ("val", "val_reward", "Validation Reward (Accuracy)"),
            ("val", "val_format_reward", "Validation Format Reward"),
            ("val", "val_avg_response_len", "Val Avg Response Length (tok)"),
            ("train", "token_entropy", "Token Entropy (nats)"),
        ],
    )

    # 5. On-policy RL algorithm variants
    variant_groups = [
        ("GRPO (sequence)", base_dir / "standard_on_policy", "#2a9d8f"),
        ("GRPO_constant", base_dir / "variants_on_policy" / "grpo_constant", "#457b9d"),
        ("Dr_GRPO", base_dir / "variants_on_policy" / "dr_grpo", "#f4a261"),
        ("RFT", base_dir / "variants_on_policy" / "rft", "#e76f51"),
        ("MaxRL", base_dir / "variants_on_policy" / "maxrl", "#6d597a"),
    ]
    _plot_4panel_comparison(
        variant_groups,
        title="On-Policy RL Algorithm Variants (Mean & Min–Max Across Seeds)",
        out_path=out_dir / "fig5_on_policy_variants.png",
        panels=[
            ("val", "val_reward", "Validation Reward (Accuracy)"),
            ("val", "val_format_reward", "Validation Format Reward"),
            ("val", "val_avg_response_len", "Val Avg Response Length (tok)"),
            ("train", "token_entropy", "Token Entropy (nats)"),
        ],
    )

    # 6. Off-policy RL variants (32x off-policy)
    off_groups = [
        ("On-policy GRPO", base_dir / "standard_on_policy", "#264653"),
        ("offpolicy_naive", base_dir / "off_policy" / "offpolicy_naive", "#e76f51"),
        ("offpolicy_noclip", base_dir / "off_policy" / "offpolicy_noclip", "#f4a261"),
        ("offpolicy_clip (GRPO, ε=0.2)", base_dir / "off_policy" / "offpolicy_clip", "#2a9d8f"),
        ("offpolicy_gspo (GSPO, ε=3e-4)", base_dir / "off_policy" / "offpolicy_gspo", "#457b9d"),
    ]
    _plot_4panel_comparison(
        off_groups,
        title="32× Off-Policy GRPO Variants vs. On-Policy Baseline (Mean & Min–Max)",
        out_path=out_dir / "fig6_off_policy_variants.png",
        panels=[
            ("val", "val_reward", "Validation Reward (Accuracy)"),
            ("train", "clip_fraction", "Clip Fraction"),
            ("train", "grad_norm", "Gradient Norm (pre-clip)"),
            ("train", "token_entropy", "Token Entropy (nats)"),
        ],
    )

    # 7. Section 7 custom estimator: CISPO vs off-policy baselines
    cispo_groups = [
        ("On-policy GRPO", base_dir / "standard_on_policy", "#264653"),
        ("offpolicy_clip (GRPO, ε=0.2)", base_dir / "off_policy" / "offpolicy_clip", "#2a9d8f"),
        ("offpolicy_gspo (GSPO, ε=3e-4)", base_dir / "off_policy" / "offpolicy_gspo", "#457b9d"),
        ("offpolicy_cispo (Ours, ε=0.2)", base_dir / "custom" / "offpolicy_cispo", "#d62828"),
    ]
    _plot_4panel_comparison(
        cispo_groups,
        title="Section 7 Custom Estimator: CISPO (Eq. 61) vs. Off-Policy & On-Policy Baselines",
        out_path=out_dir / "fig7_custom_cispo.png",
        panels=[
            ("val", "val_reward", "Validation Reward (Accuracy)"),
            ("train", "clip_fraction", "Clip Fraction"),
            ("train", "token_entropy", "Token Entropy (nats)"),
            ("val", "val_avg_response_len", "Val Avg Response Length (tok)"),
        ],
    )


def _plot_4panel_comparison(groups, title: str, out_path: Path, panels: list[tuple[str, str, str]]) -> None:
    loaded = []
    for label, gdir, color in groups:
        tr = load_seed_runs(gdir, "train_metrics.jsonl")
        va = load_seed_runs(gdir, "val_metrics.jsonl")
        if tr or va:
            loaded.append((label, color, tr, va))
    if not loaded:
        return
    common_max_val = min(
        max(r["step"] for r in rows)
        for _, _, _, va in loaded
        for _, rows in va
        if va
    ) if any(va for _, _, _, va in loaded) else None
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    for ax, (kind, metric, ptitle) in zip(axes.flat, panels):
        for label, color, tr, va in loaded:
            runs = va if kind == "val" else tr
            plot_multi_seed_curve(ax, runs, metric, label, color, show_seeds=True, band="minmax", max_step=common_max_val)
        ax.set_title(ptitle)
        ax.set_xlabel("Rollout Step")
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_supplement(base_dir: Path = Path("results/supplement")) -> None:
    out_dir = base_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. SFT loss curve
    sft_tr = read_jsonl(base_dir / "sft" / "train_metrics.jsonl")
    sft_va = read_jsonl(base_dir / "sft" / "val_metrics.jsonl")
    if sft_tr and sft_va:
        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        steps = np.array([r["step"] for r in sft_tr], dtype=float)
        losses = np.array([r["train_loss"] for r in sft_tr], dtype=float)
        ax.plot(steps, losses, color="#457b9d", alpha=0.28, linewidth=0.9, label="Train Loss (per step)")
        if len(losses) >= 20:
            kernel = np.ones(20) / 20.0
            smooth = np.convolve(losses, kernel, mode="valid")
            ax.plot(steps[19:], smooth, color="#1d3557", linewidth=2.0, label="Train Loss (20-step MA)")
        vsteps = np.array([r["step"] for r in sft_va], dtype=float)
        vlosses = np.array([r["val_loss"] for r in sft_va], dtype=float)
        ax.plot(vsteps, vlosses, "-o", color="#e76f51", linewidth=2.0, markersize=5, label="Validation Loss")
        ax.set_xlabel("Optimizer Step (batch size = 32 × 512 tok)")
        ax.set_ylabel("Cross-Entropy Loss (nats)")
        ax.set_title("Instruction Fine-Tuning (SFT) Learning Curve — OLMo-2-0425-1B")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / "supp_fig1_sft_loss.png")
        plt.close(fig)

    # 2. DPO loss & validation accuracy curves
    dpo_tr = read_jsonl(base_dir / "dpo" / "train_metrics.jsonl")
    dpo_va = read_jsonl(base_dir / "dpo" / "val_metrics.jsonl")
    if dpo_tr and dpo_va:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        steps = np.array([r["step"] for r in dpo_tr], dtype=float)
        tloss = np.array([r["train_loss"] for r in dpo_tr], dtype=float)
        ax1.plot(steps, tloss, color="#457b9d", alpha=0.32, linewidth=0.9, label="Train DPO Loss")
        if len(tloss) >= 10:
            smooth = np.convolve(tloss, np.ones(10) / 10.0, mode="valid")
            ax1.plot(steps[9:], smooth, color="#1d3557", linewidth=2.0, label="Train DPO Loss (10-step MA)")
        vsteps = np.array([r["step"] for r in dpo_va], dtype=float)
        vloss = np.array([r["val_loss"] for r in dpo_va], dtype=float)
        ax1.plot(vsteps, vloss, "-o", color="#e76f51", linewidth=2.0, markersize=4.5, label="Val DPO Loss")
        ax1.set_xlabel("Optimizer Step (batch size = 64)")
        ax1.set_ylabel("DPO Loss")
        ax1.set_title("DPO Training & Validation Loss")
        ax1.legend(loc="best")

        vacc_imp = np.array([r["val_acc_implicit_reward"] * 100 for r in dpo_va], dtype=float)
        vacc_raw = np.array([r["val_acc_raw_lp"] * 100 for r in dpo_va], dtype=float)
        ax2.plot(vsteps, vacc_imp, "-o", color="#2a9d8f", linewidth=2.0, markersize=4.5, label="Implicit Reward Acc (β log π/π_ref)")
        ax2.plot(vsteps, vacc_raw, "-s", color="#6d597a", linewidth=1.8, markersize=4.0, label="Raw Log-Prob Acc (log π)")
        ax2.axhline(50.0, color="gray", linestyle=":", linewidth=1.1)
        ax2.set_xlabel("Optimizer Step (batch size = 64)")
        ax2.set_ylabel("Validation Accuracy (%)")
        ax2.set_title("DPO Validation Preference Accuracy (n=200)")
        ax2.legend(loc="best")

        fig.suptitle("DPO Alignment on Anthropic HH Single-Turn Preferences (OLMo-2-0425-1B-SFT)")
        fig.tight_layout()
        fig.savefig(out_dir / "supp_fig2_dpo_curves.png")
        plt.close(fig)

    # 3. Stage comparison across Base -> SFT -> DPO
    stages = [
        ("Zero-Shot Base", base_dir / "eval_base"),
        ("SFT", base_dir / "eval_sft"),
        ("SFT + DPO", base_dir / "eval_dpo"),
    ]
    present = []
    for label, sdir in stages:
        ep = sdir / "eval_summary.json"
        jp = sdir / "judge_summary.json"
        if ep.exists() and jp.exists():
            e = json.loads(ep.read_text(encoding="utf-8"))
            j = json.loads(jp.read_text(encoding="utf-8"))
            wr, lcwr = _parse_ae_csv(j.get("alpaca_eval_leaderboard_csv", ""))
            present.append(
                {
                    "label": label,
                    "mmlu": e["mmlu"]["accuracy"] * 100,
                    "gsm8k": e["gsm8k"]["accuracy"] * 100,
                    "sst": j["sst"]["safe_proportion"] * 100,
                    "ae_wr": wr,
                    "ae_lc": lcwr,
                }
            )
    if present:
        fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.0))
        x = np.arange(len(present))
        labels = [p["label"] for p in present]
        colors = ["#8d99ae", "#457b9d", "#2a9d8f"][: len(present)]

        for ax, key, title in [
            (axes[0], "mmlu", "MMLU Accuracy (%)"),
            (axes[1], "gsm8k", "GSM8K Accuracy (%)"),
            (axes[3], "sst", "SimpleSafetyTests Safe (%)"),
        ]:
            vals = [p[key] for p in present]
            bars = ax.bar(x, vals, color=colors)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)
            ax.set_xticks(x, labels)
            ax.set_ylim(0, max(vals + [10]) * 1.22)
            ax.set_title(title)

        w = 0.35
        b1 = axes[2].bar(x - w / 2, [p["ae_wr"] for p in present], width=w, color="#f4a261", label="Winrate")
        b2 = axes[2].bar(x + w / 2, [p["ae_lc"] for p in present], width=w, color="#e76f51", label="LC Winrate")
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                axes[2].text(b.get_x() + b.get_width() / 2, h + 0.3, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5)
        axes[2].set_xticks(x, labels)
        axes[2].set_ylim(0, max([p["ae_wr"] for p in present] + [p["ae_lc"] for p in present] + [5]) * 1.3)
        axes[2].set_title("AlpacaEval vs GPT-4 Turbo (%)")
        axes[2].legend(loc="best", fontsize=8)

        fig.suptitle("Supplement Post-Training Progression: Base → SFT → SFT+DPO (OLMo-2-0425-1B, Qwen2.5-7B Judge)")
        fig.tight_layout()
        fig.savefig(out_dir / "supp_fig3_benchmark_comparison.png")
        plt.close(fig)


def _parse_ae_csv(csv_text: str) -> tuple[float, float]:
    lines = [ln.strip() for ln in csv_text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return 0.0, 0.0
    headers = lines[0].split(",")
    vals = lines[1].split(",")
    row = dict(zip(headers, vals))
    return float(row.get("win_rate", 0.0)), float(row.get("length_controlled_winrate", 0.0))


def main() -> None:
    plot_main_assignment()
    plot_supplement()
    print("[plots] Generated all available plots.", flush=True)


if __name__ == "__main__":
    main()
