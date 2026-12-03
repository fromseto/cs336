"""Generate clean SVG figures (learning curve and filtering funnel) for writeup.md with zero extra deps."""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_SHARED = REPO_ROOT / "local-shared-data"
FIG_DIR = REPO_ROOT / "figures"


def _svg_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_learning_curve_svg(metrics_path: Path, out_svg: Path) -> None:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    train_hist = data["train_history"]
    eval_hist = data["eval_history"]

    w, h = 920, 420
    pad_l, pad_r, pad_t, pad_b = 75, 45, 50, 62
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    max_step = max(e["step"] for e in eval_hist)
    train_plot = [t for t in train_hist if t["step"] >= 25]
    all_losses = [t["train_loss"] for t in train_plot] + [e["val_loss"] for e in eval_hist if e["step"] > 0]
    y_min = max(0.0, math.floor(min(all_losses) - 0.3))
    y_max = math.ceil(max(all_losses) + 0.3)

    def sx(step: float) -> float:
        return pad_l + (step / max(max_step, 1)) * pw

    def sy(loss: float) -> float:
        clamped = min(max(loss, y_min), y_max)
        return pad_t + (1.0 - (clamped - y_min) / max(y_max - y_min, 1e-6)) * ph

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }</style>',
    ]

    # Grid lines
    n_yticks = int(round(y_max - y_min)) if (y_max - y_min) >= 3 else 6
    for i in range(n_yticks + 1):
        yv = y_min + i * (y_max - y_min) / n_yticks
        yp = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{yv:.1f}</text>')

    n_xticks = 5
    tok_per_step = data["local_args"]["tokens_per_step"]
    for i in range(n_xticks + 1):
        sv = int(round(i * max_step / n_xticks))
        xp = sx(sv)
        lines.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{h - pad_b}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{xp:.1f}" y="{h - pad_b + 18}" text-anchor="middle" font-size="11" fill="#4b5563">{sv:,}</text>')
        tok_m = sv * tok_per_step / 1e6
        lines.append(f'<text x="{xp:.1f}" y="{h - pad_b + 33}" text-anchor="middle" font-size="10" fill="#9ca3af">({tok_m:.0f}M tok)</text>')

    # Axes
    lines.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>')

    # Training loss polyline (starting from step >= 25 to avoid compressing scale with step-0/1 init ~10.84)
    train_pts = " ".join(f"{sx(t['step']):.1f},{sy(t['train_loss']):.1f}" for t in train_plot)
    lines.append(f'<polyline fill="none" stroke="#93c5fd" stroke-width="1.8" points="{train_pts}"/>')

    # Smoothed EMA train loss
    ema = None
    ema_pts = []
    for t in train_plot:
        v = t["train_loss"]
        ema = v if ema is None else 0.75 * ema + 0.25 * v
        ema_pts.append(f"{sx(t['step']):.1f},{sy(ema):.1f}")
    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="{" ".join(ema_pts)}"/>')

    # Validation loss polyline (excluding step 0 init ~10.8 if off-scale)
    val_plot = [e for e in eval_hist if e["step"] > 0]
    val_pts = " ".join(f"{sx(e['step']):.1f},{sy(e['val_loss']):.1f}" for e in val_plot)
    lines.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.6" points="{val_pts}"/>')
    for e in val_plot:
        cx, cy = sx(e["step"]), sy(e["val_loss"])
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#dc2626" stroke="#ffffff" stroke-width="1.2"/>')

    # Annotate best validation loss
    best_e = min(eval_hist, key=lambda x: x["val_loss"])
    bx, by = sx(best_e["step"]), sy(best_e["val_loss"])
    lines.append(
        f'<text x="{bx - 8:.1f}" y="{by - 12:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#991b1b">'
        f'Best Val: {best_e["val_loss"]:.4f} (PPL {best_e["val_ppl"]:.2f}) @ step {best_e["step"]:,}</text>'
    )

    # Title & axis labels
    lines.append(
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="15" font-weight="700" fill="#111827">'
        f'430M GPT-2 Training &amp; Paloma C4-100 Validation Loss Curve (2× A100-40GB)</text>'
    )
    lines.append(
        f'<text x="{w / 2:.1f}" y="{h - 8}" text-anchor="middle" font-size="12" fill="#374151">'
        f'Optimization Step (Cumulative Tokens Sampled)</text>'
    )
    lines.append(
        f'<text x="20" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="#374151" '
        f'transform="rotate(-90 20 {pad_t + ph / 2:.1f})">Cross-Entropy Loss (nats/token)</text>'
    )

    # Legend
    lx, ly = w - pad_r - 225, pad_t + 16
    lines.append(f'<rect x="{lx}" y="{ly}" width="212" height="72" rx="6" fill="#f9fafb" stroke="#e5e7eb"/>')
    lines.append(f'<line x1="{lx + 12}" y1="{ly + 20}" x2="{lx + 36}" y2="{ly + 20}" stroke="#93c5fd" stroke-width="2"/>')
    lines.append(f'<text x="{lx + 44}" y="{ly + 24}" font-size="11" fill="#374151">Train loss (raw)</text>')
    lines.append(f'<line x1="{lx + 12}" y1="{ly + 40}" x2="{lx + 36}" y2="{ly + 40}" stroke="#2563eb" stroke-width="2.4"/>')
    lines.append(f'<text x="{lx + 44}" y="{ly + 44}" font-size="11" fill="#374151">Train loss (EMA)</text>')
    lines.append(f'<line x1="{lx + 12}" y1="{ly + 60}" x2="{lx + 36}" y2="{ly + 60}" stroke="#dc2626" stroke-width="2.6"/>')
    lines.append(f'<circle cx="{lx + 24}" cy="{ly + 60}" r="3.5" fill="#dc2626"/>')
    lines.append(f'<text x="{lx + 44}" y="{ly + 64}" font-size="11" fill="#374151">Paloma C4-100 Val loss</text>')

    lines.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_svg}")


def make_filter_funnel_svg(stats_path: Path, out_svg: Path) -> None:
    s = json.loads(stats_path.read_text(encoding="utf-8"))
    sc = s["stage_counts"]
    dc = s["dedup_counts"]

    total = sc["total_records"]
    after_url = total - sc.get("drop_url_filter", 0)
    after_short = after_url - sc.get("drop_short_pre", 0)
    after_en = sc.get("pass_english", 0)
    after_lc = after_en - sc.get("drop_line_cleaning", 0)
    after_gopher = after_lc - sc.get("drop_gopher", 0)
    after_extra = after_gopher - sc.get("drop_extra_heuristics", 0)
    after_harm = after_extra - sc.get("drop_nsfw", 0) - sc.get("drop_toxic", 0)
    after_qual = sc.get("kept_pre_dedup", 0)
    after_decontam = after_qual - dc.get("drop_paloma_decontam", 0)
    after_exact = after_decontam - dc.get("drop_after_exact_line_dedup", 0)
    final_docs = dc.get("final_docs", 0)

    stages = [
        ("Raw WET records", total, "#64748b"),
        ("After URL filter", after_url, "#475569"),
        ("After >=50 words pre-check", after_short, "#3b82f6"),
        ("After English LID (>=0.70)", after_en, "#2563eb"),
        ("After line boilerplate clean", after_lc, "#1d4ed8"),
        ("After Gopher quality filter", after_gopher, "#0891b2"),
        ("After extra heuristics", after_extra, "#0d9488"),
        ("After NSFW & Toxic filters", after_harm, "#059669"),
        ("After Wiki+Paloma classifiers", after_qual, "#16a34a"),
        ("After Paloma 13-gram decontam", after_decontam, "#65a30d"),
        ("After exact line dedup", after_exact, "#ca8a04"),
        ("Final after MinHash+LSH dedup", final_docs, "#ea580c"),
    ]

    w, h = 920, 440
    pad_l, pad_r, pad_t = 235, 130, 52
    bar_h, gap = 22, 9
    max_bar_w = w - pad_l - pad_r

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }</style>',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="15" font-weight="700" fill="#111827">'
        f'Document Retention Funnel Across {s["n_files_processed"]} Common Crawl WET Files ({s["crawl_id"]})</text>',
    ]

    for i, (label, val, color) in enumerate(stages):
        y = pad_t + i * (bar_h + gap)
        bw = max(2.0, (val / max(total, 1)) * max_bar_w)
        pct = 100.0 * val / max(total, 1)
        lines.append(f'<text x="{pad_l - 10}" y="{y + 15}" text-anchor="end" font-size="11.5" fill="#1f2937">{_svg_escape(label)}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" fill="{color}"/>')
        lines.append(f'<text x="{pad_l + bw + 8:.1f}" y="{y + 15}" font-size="11" fill="#374151">{val:,} ({pct:.1f}%)</text>')

    lines.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_svg}")


def main() -> None:
    stats_path = LOCAL_SHARED / "filtered/filter_stats.json"
    if stats_path.exists():
        make_filter_funnel_svg(stats_path, FIG_DIR / "filter_funnel.svg")
    metrics_path = LOCAL_SHARED / "output/gpt2_430m_local/train_metrics.json"
    if metrics_path.exists():
        make_learning_curve_svg(metrics_path, FIG_DIR / "learning_curve.svg")


if __name__ == "__main__":
    main()
