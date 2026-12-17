#!/usr/bin/env python3
"""Generate dark (web PNG) and light (LaTeX vector PDF) charts for TN-05 (unified 42 req/s baseline)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_PATH = ROOT / "benchmarks" / "tn05_latency_pid" / "tn05_results.json"
PAPER_DIR = Path(__file__).resolve().parent

data = json.loads(RES_PATH.read_text())
reg = data["regimes"]
abl = data["ablation_pid"]
traces = data["representative_traces"]


def build_fig1_wave_and_regimes(dark: bool, out_path: Path) -> None:
    if dark:
        bg, panel_bg, fg, muted, grid, leg_bg = "#070B16", "#0F172A", "#F8FAFC", "#94A3B8", "#1E293B", "#0B1120"
        c_fixed, c_fifo, c_1559, c_pid, c_sla, c_wave = "#64748B", "#F59E0B", "#FB7185", "#10B981", "#38BDF8", "#A78BFA"
    else:
        bg, panel_bg, fg, muted, grid, leg_bg = "#FFFFFF", "#F8FAFC", "#0F172A", "#475569", "#E2E8F0", "#FFFFFF"
        c_fixed, c_fifo, c_1559, c_pid, c_sla, c_wave = "#94A3B8", "#D97706", "#E11D48", "#059669", "#0052FF", "#7C3AED"

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": grid, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.patch.set_facecolor(bg)

    # --- Panel A: Reasoning Wave Live p95 Trace (Seed 42) ---
    ax1.set_facecolor(panel_bg)
    t = np.arange(len(traces["eip1559"]["epoch_p95_ms"]))
    p95_1559 = np.array(traces["eip1559"]["epoch_p95_ms"]) / 1000.0
    p95_pid = np.array(traces["latency_pid"]["epoch_p95_ms"]) / 1000.0

    ax1.axvspan(60, 150, color=c_wave, alpha=0.12 if dark else 0.09, label="Reasoning wave (8%->44% heavy @ 50±12 req/s)", zorder=1)
    ax1.axhline(1.0, color=c_sla, linestyle="--", linewidth=1.4, label="Hard SLA target L* = 1.0 s", zorder=3)
    ax1.plot(t, p95_1559, color=c_1559, linewidth=2.1, label="Call-Count EIP-1559 (42 req/s target)", zorder=4)
    ax1.plot(t, p95_pid, color=c_pid, linewidth=2.1, label="LatencyPID (Velocity-Form PI, 0.75 L*)", zorder=5)

    ax1.annotate(
        "EIP-1559 saturates to 15s\n(42/s > 31.6/s heavy capacity)",
        xy=(115, 15.1), xytext=(8, 11.4),
        fontsize=8.0, fontweight="bold", color=c_1559,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_1559, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=c_1559, lw=1.2),
        zorder=6,
    )
    ax1.annotate(
        "LatencyPID overall p95: 0.70s\n(97.4% req SLA, 8.3s recovery)",
        xy=(110, float(np.median(p95_pid[95:125]))), xytext=(116, 5.8),
        fontsize=8.0, fontweight="bold", color=c_pid,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_pid, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=c_pid, lw=1.2),
        zorder=6,
    )

    ax1.set_title("A. Live p95 Tail Latency Under Reasoning Wave (Seed 42)", fontsize=10.9, fontweight="bold", color=fg, pad=12)
    ax1.set_xlabel("Simulation Time (seconds · 1 Hz Control Epochs)", fontsize=9.5, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylabel("Epoch p95 End-to-End Latency (seconds)", fontsize=9.5, fontweight="bold", color=fg, labelpad=7)
    ax1.set_xlim(0, 240)
    ax1.set_ylim(0, 21.2)
    ax1.grid(True, linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg1 = ax1.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg1.get_texts():
        txt.set_color(fg)

    # --- Panel B: Urgent SLA-Compliant Goodput Across 3 Regimes (All 4 Bars Distinct!) ---
    ax2.set_facecolor(panel_bg)
    reg_keys = ["homogeneous_burst", "heavy_tailed_mix", "reasoning_wave"]
    reg_labels = [
        "Homogeneous Burst\n(5% heavy · 108±18/s)",
        "Heavy-Tailed Mix\n(30% heavy · 52±14/s)",
        "Reasoning Wave\n(8%->44% · 50±12/s)",
    ]
    x = np.arange(len(reg_keys))
    w = 0.195

    vals_fixed = [reg[k]["fixed"]["urgent_sla_goodput_pct"]["mean"] for k in reg_keys]
    vals_fifo = [reg[k]["fifo_cap"]["urgent_sla_goodput_pct"]["mean"] for k in reg_keys]
    vals_1559 = [reg[k]["eip1559"]["urgent_sla_goodput_pct"]["mean"] for k in reg_keys]
    vals_pid = [reg[k]["latency_pid"]["urgent_sla_goodput_pct"]["mean"] for k in reg_keys]

    bfix = ax2.bar(x - 1.5 * w, vals_fixed, width=w, color=c_fixed, label="Fixed List Price", zorder=3)
    bfifo = ax2.bar(x - 0.5 * w, vals_fifo, width=w, color=c_fifo, label="FIFO Rate Cap (42/s)", zorder=3)
    b1559 = ax2.bar(x + 0.5 * w, vals_1559, width=w, color=c_1559, label="Call-Count EIP-1559 (42/s)", zorder=3)
    bpid = ax2.bar(x + 1.5 * w, vals_pid, width=w, color=c_pid, label="LatencyPID (Amortia)", zorder=4)

    for bars, vals, col in [
        (bfix, vals_fixed, muted),
        (bfifo, vals_fifo, c_fifo),
        (b1559, vals_1559, c_1559),
        (bpid, vals_pid, c_pid),
    ]:
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2, v + 1.5,
                f"{v:.0f}%" if v >= 10 else f"{v:.1f}%",
                ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=col, zorder=5
            )

    ax2.set_title("B. Urgent SLA-Compliant Goodput (Unified 42/s Server · 10 Seeds)", fontsize=10.7, fontweight="bold", color=fg, pad=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_labels, fontsize=8.3, color=muted)
    ax2.set_ylabel("High-Urgency SLA Goodput (% within 1.0s)", fontsize=9.5, fontweight="bold", color=fg, labelpad=7)
    ax2.set_ylim(0, 122)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg2.get_texts():
        txt.set_color(fg)

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def build_fig2_ablation(dark: bool, out_path: Path) -> None:
    if dark:
        bg, panel_bg, fg, muted, grid, leg_bg = "#070B16", "#0F172A", "#F8FAFC", "#94A3B8", "#1E293B", "#0B1120"
        c_freeze, c_uncl, c_cl, c_vp1, c_vp2, c_wave = "#FB7185", "#F59E0B", "#A78BFA", "#38BDF8", "#10B981", "#A78BFA"
    else:
        bg, panel_bg, fg, muted, grid, leg_bg = "#FFFFFF", "#F8FAFC", "#0F172A", "#475569", "#E2E8F0", "#FFFFFF"
        c_freeze, c_uncl, c_cl, c_vp1, c_vp2, c_wave = "#E11D48", "#D97706", "#7C3AED", "#0052FF", "#059669", "#7C3AED"

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": grid, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor(bg)

    ax1.set_facecolor(panel_bg)
    keys = ["per_call_unthrottled", "double_int_unclamped", "double_int_clamped", "vel_pi_no_headroom", "vel_pi_headroom"]
    lbls = [
        "Per-Call\nUnthrottled",
        "Double-Int\nUnclamped",
        "Double-Int\nClamped",
        "Velocity-PI\n(L_ctrl = L*)",
        "Velocity-PI\n(0.75 L*)",
    ]
    colors = [c_freeze, c_uncl, c_cl, c_vp1, c_vp2]
    urg_vals = [abl[k]["urgent_sla_goodput_pct"]["mean"] for k in keys]
    wave_p95s = [abl[k]["wave_p95_ms"]["mean"] / 1000.0 for k in keys]

    y = np.arange(len(keys))
    bars = ax1.barh(y, urg_vals, height=0.58, color=colors, alpha=0.92, zorder=3)
    for bar, u, wp in zip(bars, urg_vals, wave_p95s):
        ax1.text(
            u + 1.4, bar.get_y() + bar.get_height() / 2,
            f"{u:.1f}%  (wave p95: {wp:.2f}s)",
            va="center", ha="left", fontsize=8.1, fontweight="bold", color=fg, zorder=5
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.4, fontweight="bold", color=fg)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 146)
    ax1.set_title("A. Control-Law Ablation on Reasoning Wave (10 Seeds)", fontsize=10.8, fontweight="bold", color=fg, pad=11)
    ax1.set_xlabel("High-Urgency SLA Goodput (% within 1.0s)", fontsize=9.4, fontweight="bold", color=fg, labelpad=6)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_facecolor(panel_bg)
    t = np.arange(len(traces["ablation_vel_pi_headroom"]["epoch_prices"]))
    pr_freeze = np.array(traces["ablation_per_call_unthrottled"]["epoch_prices"]) / 100.0
    pr_uncl = np.array(traces["ablation_double_int_unclamped"]["epoch_prices"]) / 100.0
    pr_vel = np.array(traces["ablation_vel_pi_headroom"]["epoch_prices"]) / 100.0

    ax2.axvspan(60, 150, color=c_wave, alpha=0.11 if dark else 0.08, zorder=1)
    ax2.plot(t, pr_freeze, color=c_freeze, linewidth=2.0, linestyle="--", label="Per-Call Unthrottled (frozen at 10x: 0 post-wave calls)", zorder=3)
    ax2.plot(t, pr_uncl, color=c_uncl, linewidth=1.8, alpha=0.9, label="Double-Integrator Unclamped (sawtooth CV=1.10)", zorder=4)
    ax2.plot(t, pr_vel, color=c_vp2, linewidth=2.3, label="Velocity-Form PI + Idle Decay (smooth, 8.3s recovery)", zorder=5)

    ax2.annotate(
        "Zero-traffic freeze:\nprice locked > max WTP\n(0 completions forever)",
        xy=(195, 10.0), xytext=(148, 6.2),
        fontsize=7.9, fontweight="bold", color=c_freeze,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_freeze, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=c_freeze, lw=1.1),
        zorder=6,
    )

    ax2.set_title("B. Quoted Price Dynamics: Freeze vs. Oscillation vs. Damped Tracking", fontsize=10.8, fontweight="bold", color=fg, pad=11)
    ax2.set_xlabel("Simulation Time (seconds · Wave Active t = 60..150s)", fontsize=9.4, fontweight="bold", color=fg, labelpad=6)
    ax2.set_ylabel("Quoted Unit Price Multiplier (p_t / p_0)", fontsize=9.4, fontweight="bold", color=fg, labelpad=6)
    ax2.set_xlim(0, 240)
    ax2.set_ylim(0.5, 13.4)
    ax2.grid(True, linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(loc="upper left", fontsize=7.7, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg2.get_texts():
        txt.set_color(fg)

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


build_fig1_wave_and_regimes(dark=True, out_path=PAPER_DIR / "latency-pid-wave-dark.png")
build_fig1_wave_and_regimes(dark=False, out_path=PAPER_DIR / "latency-pid-wave-light.pdf")
build_fig2_ablation(dark=True, out_path=PAPER_DIR / "latency-pid-ablation-dark.png")
build_fig2_ablation(dark=False, out_path=PAPER_DIR / "latency-pid-ablation-light.pdf")
