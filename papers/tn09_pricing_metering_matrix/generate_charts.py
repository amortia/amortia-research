#!/usr/bin/env python3
"""Generate TN-09 publication figures (dark PNG for web + light vector PDF for LaTeX)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "benchmarks" / "tn09_pricing_metering_matrix" / "tn09_results.json"
OUT_DIR = Path(__file__).resolve().parent


def _style(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "fig_bg": "#070B16",
            "ax_bg": "#0D1528",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "grid": "#1E293B",
            "spine": "#334155",
            "fifo": "#64748B",
            "fixed": "#94A3B8",
            "tiered": "#CBD5E1",
            "eip1559": "#F59E0B",
            "latency_pid": "#A78BFA",
            "priority_lanes": "#38BDF8",
            "amm": "#10B981",
            "red": "#F87171",
        }
    return {
        "fig_bg": "#FFFFFF",
        "ax_bg": "#F8FAFC",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "#E2E8F0",
        "spine": "#CBD5E1",
        "fifo": "#64748B",
        "fixed": "#94A3B8",
        "tiered": "#475569",
        "eip1559": "#D97706",
        "latency_pid": "#7C3AED",
        "priority_lanes": "#0284C7",
        "amm": "#059669",
        "red": "#DC2626",
    }


def make_fig1_welfare_matrix(data: dict, dark: bool) -> None:
    c = _style(dark)
    regimes = [
        ("homogeneous_surge", "Homogeneous\nSurge (160/s)"),
        ("flash_microburst", "Flash Micro-Burst\n(0.75s @ 280/s)"),
        ("heavy_tailed_reasoning", "Heavy-Tailed\nReasoning (38%)"),
        ("saturated_multiclass", "Saturated Multi-Class\nOverload (120/s)"),
    ]
    engines = [
        ("fifo", "FIFO / Fixed / Tiered", c["fifo"]),
        ("eip1559", "EIP-1559 (Call-Count)", c["eip1559"]),
        ("latency_pid", "LatencyPID (v0.5.0)", c["latency_pid"]),
        ("priority_lanes", "Priority Lanes", c["priority_lanes"]),
        ("amm", "Virtual AMM (Slots)", c["amm"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=180)
    fig.patch.set_facecolor(c["fig_bg"])

    x = np.arange(len(regimes))
    width = 0.155
    offsets = (np.arange(len(engines)) - (len(engines) - 1) / 2.0) * width

    for ax, metric_key, title, ylabel in [
        (ax1, "welfare_eff_pct", "A. Clairvoyant Oracle Welfare Efficiency (%)", "% of Omniscient Oracle Welfare"),
        (ax2, "urgent_sla_pct", "B. Urgent-Class SLA Goodput (% <= 1.2 s)", "Urgent Requests Meeting SLA (%)"),
    ]:
        ax.set_facecolor(c["ax_bg"])
        for idx, (ekey, label, color) in enumerate(engines):
            means = [data["part_a_pricing"]["regimes"][r][ekey][metric_key]["mean"] for r, _ in regimes]
            cis = [data["part_a_pricing"]["regimes"][r][ekey][metric_key]["ci95"] for r, _ in regimes]
            bars = ax.bar(
                x + offsets[idx],
                means,
                width=width * 0.92,
                yerr=cis,
                capsize=2.2,
                error_kw={"elinewidth": 0.9, "ecolor": c["text"], "alpha": 0.75},
                color=color,
                label=label,
                zorder=3,
            )
            # Annotate top bar(s) cleanly
            if ekey in ("amm", "priority_lanes"):
                dx_nudge = -0.025 if ekey == "priority_lanes" else 0.025
                for b, m in zip(bars, means):
                    if m >= 65.0:
                        ax.text(
                            b.get_x() + b.get_width() / 2.0 + dx_nudge,
                            m + 2.4,
                            f"{m:.0f}",
                            ha="center",
                            va="bottom",
                            fontsize=6.8,
                            fontweight="bold",
                            color=color,
                        )

        ax.axhline(100.0, linestyle="--", linewidth=0.9, color=c["muted"], alpha=0.6, zorder=2)
        ax.set_ylim(0, 114)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=8.5, color=c["text"])
        ax.set_ylabel(ylabel, fontsize=9.2, color=c["text"], fontweight="bold")
        ax.set_title(title, fontsize=10.5, color=c["text"], fontweight="bold", pad=10)
        ax.tick_params(axis="y", colors=c["muted"], labelsize=8.5)
        ax.grid(axis="y", color=c["grid"], linewidth=0.7, zorder=1)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(c["spine"])

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=False,
        fontsize=8.6,
        labelcolor=c["text"],
    )
    fig.text(
        0.5,
        0.012,
        "Note: At calm-accessible list pricing (BASE_PRICE=50), Fixed and volume-discount Tiered match FIFO during surges (55.2% macro avg). Error bars: 95% Student-t CI (10 seeds).",
        ha="center",
        fontsize=7.8,
        color=c["muted"],
    )
    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.91])
    suffix = "dark.png" if dark else "light.pdf"
    out = OUT_DIR / f"pricing-welfare-matrix-{suffix}"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out.name}")


def make_fig2_timeseries(data: dict, dark: bool) -> None:
    c = _style(dark)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), dpi=180)
    fig.patch.set_facecolor(c["fig_bg"])

    # Panel A: Flash Micro-Burst price reaction (t = 10..40s)
    ts_flash = data["part_a_pricing"]["timeseries"]["flash_microburst"]
    ax1.set_facecolor(c["ax_bg"])
    for start in (12.0, 23.0, 34.0):
        ax1.axvspan(start, start + 0.75, color=c["red"], alpha=0.14, zorder=1)
    for ekey, label, color, ls in [
        ("amm", "Virtual AMM (Zero Epoch Lag)", c["amm"], "-"),
        ("eip1559", "EIP-1559 (1 s Epoch)", c["eip1559"], "--"),
        ("latency_pid", "LatencyPID (1 s Epoch)", c["latency_pid"], "-."),
    ]:
        pts = [p for p in ts_flash[ekey] if 10.0 <= p["t_s"] <= 40.0]
        ax1.plot(
            [p["t_s"] for p in pts],
            [min(p["price"], 650.0) for p in pts],
            label=label,
            color=color,
            linestyle=ls,
            linewidth=1.9,
            zorder=3,
        )
    ax1.set_title("A. Flash Micro-Burst Price Reaction (0.75 s @ 280 req/s)", fontsize=10.2, fontweight="bold", color=c["text"], pad=9)
    ax1.set_xlabel("Simulation Time (s) — Shaded: 0.75 s Flash Spikes", fontsize=8.8, color=c["text"])
    ax1.set_ylabel("Quoted Unit Price", fontsize=9.0, fontweight="bold", color=c["text"])
    ax1.set_ylim(20, 620)
    ax1.grid(True, color=c["grid"], linewidth=0.7)
    ax1.tick_params(colors=c["muted"], labelsize=8.4)
    ax1.legend(loc="upper right", frameon=True, facecolor=c["fig_bg"], edgecolor=c["spine"], fontsize=8.0, labelcolor=c["text"])

    # Panel B: Heavy-Tailed Reasoning Wave price & responsiveness (t = 15..110s)
    ts_heavy = data["part_a_pricing"]["timeseries"]["heavy_tailed_reasoning"]
    ax2.set_facecolor(c["ax_bg"])
    ax2.axvspan(25.0, 95.0, color=c["eip1559"], alpha=0.08, zorder=1)
    for ekey, label, color, ls in [
        ("amm", "Virtual AMM (Little's-Law Slots)", c["amm"], "-"),
        ("latency_pid", "LatencyPID (Tail-Latency Control)", c["latency_pid"], "-"),
        ("eip1559", "EIP-1559 (Blind: 40/s < 54/s Target)", c["eip1559"], "--"),
    ]:
        pts = [p for p in ts_heavy[ekey] if 15.0 <= p["t_s"] <= 110.0]
        ax2.plot(
            [p["t_s"] for p in pts],
            [min(p["price"], 650.0) for p in pts],
            label=label,
            color=color,
            linestyle=ls,
            linewidth=1.9,
            zorder=3,
        )
    ax2.set_title("B. Heavy-Tailed Reasoning Wave (38% Heavy @ 40 req/s)", fontsize=10.2, fontweight="bold", color=c["text"], pad=9)
    ax2.set_xlabel("Simulation Time (s) — Shaded: Heavy Reasoning Wave", fontsize=8.8, color=c["text"])
    ax2.set_ylabel("Quoted Unit Price", fontsize=9.0, fontweight="bold", color=c["text"])
    ax2.set_ylim(20, 760)
    ax2.grid(True, color=c["grid"], linewidth=0.7)
    ax2.tick_params(colors=c["muted"], labelsize=8.4)
    ax2.legend(loc="upper right", frameon=True, facecolor=c["fig_bg"], edgecolor=c["spine"], fontsize=8.0, labelcolor=c["text"])

    for ax in (ax1, ax2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(c["spine"])

    plt.tight_layout()
    suffix = "dark.png" if dark else "light.pdf"
    out = OUT_DIR / f"pricing-dynamics-timeseries-{suffix}"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out.name}")


def make_fig3_metering(data: dict, dark: bool) -> None:
    c = _style(dark)
    modes = [
        ("per_call", "per_call"),
        ("legacy_output", "legacy_out"),
        ("per_tool", "per_tool"),
        ("token_asymmetric", "token_asym"),
        ("cost_plus", "cost_plus"),
        ("outcome", "outcome"),
    ]
    md = data["part_b_metering"]["modes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=180)
    fig.patch.set_facecolor(c["fig_bg"])

    x = np.arange(len(modes))
    w = 0.36

    # Panel A: Provider Margin Volatility (Std %) & Under-Recovery Rate (%) + R^2 badge
    ax1.set_facecolor(c["ax_bg"])
    m_std = [md[m]["margin_std_pct"]["mean"] for m, _ in modes]
    u_rec = [md[m]["under_recovery_pct"]["mean"] for m, _ in modes]
    r2s = [md[m]["r2_cost_alignment"]["mean"] for m, _ in modes]

    b1 = ax1.bar(x - w / 2, m_std, width=w, color=c["eip1559"], label="Margin Volatility (Std %)", zorder=3)
    b2 = ax1.bar(x + w / 2, u_rec, width=w, color=c["red"], label="Under-Recovery Calls (%)", zorder=3)
    for i, (bar_s, bar_u, r2) in enumerate(zip(b1, b2, r2s)):
        top_y = max(bar_s.get_height(), bar_u.get_height())
        ax1.text(
            x[i],
            top_y + 2.8,
            f"R²={r2:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=c["amm"] if r2 >= 0.99 else c["text"],
        )
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in modes], fontsize=8.6, color=c["text"])
    ax1.set_ylabel("Percentage (%)", fontsize=9.0, fontweight="bold", color=c["text"])
    ax1.set_title("A. Provider Margin Risk & Cost Alignment (Equal 16.7% Margin)", fontsize=10.1, fontweight="bold", color=c["text"], pad=10)
    ax1.grid(axis="y", color=c["grid"], linewidth=0.7, zorder=1)
    ax1.tick_params(axis="y", colors=c["muted"], labelsize=8.5)
    ax1.legend(loc="upper right", frameon=True, facecolor=c["fig_bg"], edgecolor=c["spine"], fontsize=8.1, labelcolor=c["text"])

    # Panel B: Buyer Fault-Waste (%) & Metering CPU Latency (us/call)
    ax2.set_facecolor(c["ax_bg"])
    waste = [md[m]["buyer_fault_waste_pct"]["mean"] for m, _ in modes]
    cpus = [md[m]["cpu_us_per_call"]["mean"] for m, _ in modes]
    bar_colors = [c["amm"] if m == "outcome" else c["priority_lanes"] for m, _ in modes]
    bars_w = ax2.bar(x, waste, width=0.52, color=bar_colors, zorder=3, label="Buyer Spend Wasted on Faults (%)")
    for b, wv, cu in zip(bars_w, waste, cpus):
        label_txt = "0.00% (Protected)" if wv == 0.0 else f"{wv:.1f}%"
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            wv + 0.45,
            f"{label_txt}\n({cu:.2f} µs)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold" if wv == 0.0 else "normal",
            color=c["amm"] if wv == 0.0 else c["text"],
        )
    ax2.set_ylim(0, 15.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in modes], fontsize=8.6, color=c["text"])
    ax2.set_ylabel("Buyer Fault-Waste (% of Spend)", fontsize=9.0, fontweight="bold", color=c["text"])
    ax2.set_title("B. Buyer Fault-Waste (12% Injected Faults) & Live CPU Latency", fontsize=10.1, fontweight="bold", color=c["text"], pad=10)
    ax2.grid(axis="y", color=c["grid"], linewidth=0.7, zorder=1)
    ax2.tick_params(axis="y", colors=c["muted"], labelsize=8.5)

    for ax in (ax1, ax2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(c["spine"])

    plt.tight_layout()
    suffix = "dark.png" if dark else "light.pdf"
    out = OUT_DIR / f"metering-alignment-margin-{suffix}"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out.name}")


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    for dark in (True, False):
        make_fig1_welfare_matrix(data, dark)
        make_fig2_timeseries(data, dark)
        make_fig3_metering(data, dark)


if __name__ == "__main__":
    main()
