#!/usr/bin/env python3
"""Generate dark (web PNG) and light (LaTeX vector PDF) charts for TN-06."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_PATH = ROOT / "benchmarks" / "tn06_priority_lanes" / "tn06_results.json"
PAPER_DIR = Path(__file__).resolve().parent

data = json.loads(RES_PATH.read_text())
util = data["utilization_sweep"]
eq = data["tip_equilibrium"]
live = data["live_asyncio_gate"]


def build_fig1_isolation(dark: bool, out_path: Path) -> None:
    if dark:
        bg, panel_bg, fg, muted, grid, leg_bg = "#070B16", "#0F172A", "#F8FAFC", "#94A3B8", "#1E293B", "#0B1120"
        c_fifo, c_part, c_aged, c_strict, c_amortia, c_sla = (
            "#64748B", "#F59E0B", "#A78BFA", "#FB7185", "#10B981", "#38BDF8"
        )
    else:
        bg, panel_bg, fg, muted, grid, leg_bg = "#FFFFFF", "#F8FAFC", "#0F172A", "#475569", "#E2E8F0", "#FFFFFF"
        c_fifo, c_part, c_aged, c_strict, c_amortia, c_sla = (
            "#64748B", "#D97706", "#7C3AED", "#E11D48", "#059669", "#0052FF"
        )

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": grid, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor(bg)

    # --- Panel A: Urgent p95 Latency across Utilization Sweep (Log scale so 180ms..8000ms is crystal clear!) ---
    ax1.set_facecolor(panel_bg)
    rkeys = ["0.50", "0.70", "0.85", "0.95", "1.15", "1.35"]
    rhos = [float(r) for r in rkeys]

    series = [
        ("fifo_flat", "FIFO Flat (HoL blocking)", c_fifo, "o", "--", 1.8),
        ("aged_priority_flat", "Aged Priority (overload inversion)", c_aged, "s", "-.", 1.9),
        ("static_partition", "Static Partition (2/3/3 slots)", c_part, "^", ":", 2.0),
        ("strict_priority_flat", "Strict Priority (no shedding)", c_strict, "D", "-", 1.9),
        ("amortia_priority_eip1559", "Amortia PriorityLanes + EIP-1559", c_amortia, "o", "-", 2.4),
    ]

    ax1.axhline(300.0, color=c_sla, linestyle="--", linewidth=1.35, label="Urgent Hard SLA (300 ms)", zorder=2)
    for pol, label, col, mk, ls, lw in series:
        ys = [util[r][pol]["urgent_p95_ms"][0] for r in rkeys]
        ax1.plot(rhos, ys, color=col, marker=mk, markersize=5.5, linestyle=ls, linewidth=lw, label=label, zorder=4 if pol != "amortia_priority_eip1559" else 5)

    ax1.annotate(
        "FIFO & Aged Priority\ncollapse to 8,000 ms timeout",
        xy=(1.13, 7600), xytext=(0.49, 1050),
        fontsize=7.8, fontweight="bold", color=c_aged,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_aged, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_aged, lw=1.2),
        zorder=6,
    )
    ax1.annotate(
        "Amortia PriorityLanes:\n190.5 ms p95 @ 135% load\n(99.8% Urgent SLA)",
        xy=(1.35, 190.5), xytext=(0.94, 88),
        fontsize=7.8, fontweight="bold", color=c_amortia,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_amortia, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_amortia, lw=1.2),
        zorder=6,
    )

    ax1.set_yscale("log")
    ax1.set_yticks([100, 200, 300, 500, 1000, 2500, 8000])
    ax1.set_yticklabels(["100", "200", "300", "500", "1,000", "2,500", "8,000"])
    ax1.set_ylim(68, 12500)
    ax1.set_xlim(0.46, 1.39)
    ax1.set_xticks(rhos)
    ax1.set_xticklabels([f"{r:.2f}" for r in rhos])
    ax1.set_title("A. Urgent p95 Tail Latency Across Fleet Load (10 Seeds)", fontsize=10.7, fontweight="bold", color=fg, pad=12)
    ax1.set_xlabel("Offered Fleet Utilization (ρ = λ / μS)", fontsize=9.5, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylabel("Urgent Lane p95 Latency (ms, log scale)", fontsize=9.5, fontweight="bold", color=fg, labelpad=7)
    ax1.grid(True, linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=8.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg1 = ax1.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg1.get_texts():
        txt.set_color(fg)

    # --- Panel B: Overload Breakdown at rho = 1.35 (All 5 Policies Distinct!) ---
    ax2.set_facecolor(panel_bg)
    pol_order = [
        ("fifo_flat", "FIFO\nFlat"),
        ("aged_priority_flat", "Aged\nPriority"),
        ("static_partition", "Static\nPartition"),
        ("strict_priority_flat", "Strict\nPriority"),
        ("amortia_priority_eip1559", "Amortia\nLanes+1559"),
    ]
    x = np.arange(len(pol_order))
    w = 0.26

    u_sla = [util["1.35"][p]["urgent_sla_goodput_pct"][0] for p, _ in pol_order]
    e_surv = [100.0 - util["1.35"][p]["economy_timeout_pct"][0] for p, _ in pol_order]
    welf = [util["1.35"][p]["welfare_eff_pct"][0] for p, _ in pol_order]

    b1 = ax2.bar(x - w, u_sla, width=w, color=c_amortia, label="Urgent SLA Goodput (% ≤300ms)", zorder=3)
    b2 = ax2.bar(x, e_surv, width=w, color=c_sla, label="Admitted Econ Completion (% non-TO)", zorder=3)
    b3 = ax2.bar(x + w, welf, width=w, color=c_part, label="Total Fleet Welfare Efficiency (%)", zorder=3)

    for bars, col in [(b1, c_amortia), (b2, c_sla), (b3, c_part)]:
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, v + 1.5,
                f"{v:.0f}%" if v >= 10 else f"{v:.1f}%",
                ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col, zorder=5,
            )

    ax2.annotate(
        "Strict Priority starves\n65.1% of Economy!",
        xy=(3.0, 35.5), xytext=(1.55, 84),
        fontsize=7.7, fontweight="bold", color=c_strict,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=leg_bg, edgecolor=c_strict, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_strict, lw=1.2),
        zorder=6,
    )

    ax2.set_title("B. Sustained 135% Overload Breakdown (Isolation vs. Starvation)", fontsize=10.6, fontweight="bold", color=fg, pad=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in pol_order], fontsize=8.3, color=muted)
    ax2.set_ylabel("Percentage (%)", fontsize=9.5, fontweight="bold", color=fg, labelpad=7)
    ax2.set_ylim(0, 122)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=8.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg2.get_texts():
        txt.set_color(fg)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)


def build_fig2_equilibrium_and_live(dark: bool, out_path: Path) -> None:
    if dark:
        bg, panel_bg, fg, muted, grid, leg_bg = "#070B16", "#0F172A", "#F8FAFC", "#94A3B8", "#1E293B", "#0B1120"
        c_sla, c_adopt, c_def, c_rev, c_fifo, c_gate, c_zone = (
            "#10B981", "#38BDF8", "#FB7185", "#F59E0B", "#64748B", "#10B981", "#10B981"
        )
    else:
        bg, panel_bg, fg, muted, grid, leg_bg = "#FFFFFF", "#F8FAFC", "#0F172A", "#475569", "#E2E8F0", "#FFFFFF"
        c_sla, c_adopt, c_def, c_rev, c_fifo, c_gate, c_zone = (
            "#059669", "#0052FF", "#E11D48", "#D97706", "#94A3B8", "#059669", "#059669"
        )

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": grid, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=220, gridspec_kw={"width_ratios": [1.18, 0.96]})
    fig.patch.set_facecolor(bg)

    # --- Panel A: Tip-Spread Equilibrium Sweep ---
    ax1.set_facecolor(panel_bg)
    keys = sorted(eq.keys(), key=lambda s: float(s))
    taus = [float(k) for k in keys]
    u_sla = [eq[k]["urgent_sla_goodput_pct"][0] for k in keys]
    u_adopt = [eq[k]["urgent_adoption_pct"][0] for k in keys]
    s_def = [eq[k]["standard_defection_pct"][0] for k in keys]
    rev_k = [eq[k]["revenue"][0] / 1000.0 for k in keys]

    # Highlight Optimal Equilibrium Band
    ax1.axvspan(1.0, 2.5, color=c_zone, alpha=0.11 if dark else 0.08, label="IC Separating Equilibrium Band (τ ∈ [1.0, 2.5])", zorder=1)
    ax1.axvline(1.0, color=c_sla, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)

    l1, = ax1.plot(taus, u_sla, color=c_sla, marker="o", ms=5.5, lw=2.3, label="Urgent SLA Goodput (% ≤300ms)", zorder=5)
    l2, = ax1.plot(taus, u_adopt, color=c_adopt, marker="^", ms=5.0, lw=1.9, ls="--", label="Urgent Lane Adoption (%)", zorder=4)
    l3, = ax1.plot(taus, s_def, color=c_def, marker="s", ms=4.8, lw=1.8, ls="-.", label="Standard Defection into Urgent (%)", zorder=4)

    ax1b = ax1.twinx()
    l4, = ax1b.plot(taus, rev_k, color=c_rev, marker="D", ms=4.6, lw=1.9, ls=":", label="Provider Revenue (×1,000 units)", zorder=3)
    ax1b.set_ylabel("Provider Revenue (×1,000 base units)", fontsize=9.0, fontweight="bold", color=c_rev, labelpad=7)
    ax1b.tick_params(axis="y", colors=c_rev, labelsize=8.5)
    ax1b.set_ylim(0, max(rev_k) * 1.32)
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_color(c_rev)

    ax1.annotate(
        "Lane Collapse:\nStandard floods Urgent\n(0.7%–9.0% SLA)",
        xy=(0.40, u_sla[keys.index("0.40")] + 1.5), xytext=(0.68, 11),
        fontsize=7.3, fontweight="bold", color=c_def,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=leg_bg, edgecolor=c_def, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=c_def, lw=1.1),
        zorder=6,
    )
    ax1.annotate(
        "Amortia Default (τ=1.0)\n96.5% SLA · Peak Rev",
        xy=(1.02, u_sla[keys.index("1.00")]), xytext=(1.65, 111),
        fontsize=7.4, fontweight="bold", color=c_sla,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=leg_bg, edgecolor=c_sla, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=c_sla, lw=1.1),
        zorder=6,
    )
    ax1.annotate(
        "Deadweight Exclusion\n(26.7% adoption @ τ=6)",
        xy=(5.95, u_sla[keys.index("6.00")] + 2), xytext=(3.95, 98),
        fontsize=7.3, fontweight="bold", color=c_adopt,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=leg_bg, edgecolor=c_adopt, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=c_adopt, lw=1.1),
        zorder=6,
    )

    ax1.set_title("A. Rational Tip-Spread Equilibrium (Contested Fleet ρ = 1.20)", fontsize=10.6, fontweight="bold", color=fg, pad=12)
    ax1.set_xlabel("Urgent Priority Tip Multiplier τ_urgent (τ_std ≤ 0.25, τ_econ = 0)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylabel("Lane Rate / Goodput (%)", fontsize=9.3, fontweight="bold", color=fg, labelpad=7)
    ax1.set_xlim(-0.18, max(taus) + 0.28)
    ax1.set_ylim(-4, 127)
    ax1.grid(True, linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=8.6)
    ax1.spines["top"].set_visible(False)

    # Combined legend cleanly at upper right / bottom right
    handles = [l1, l2, l3, l4]
    labels = [h.get_label() for h in handles]
    leg1 = ax1.legend(handles, labels, loc="lower right", fontsize=7.1, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg1.get_texts():
        txt.set_color(fg)

    # --- Panel B: Live Production asyncio AsyncPriorityGate Benchmark ---
    ax2.set_facecolor(panel_bg)
    lanes = ["Urgent\n(rank 0)", "Standard\n(rank 1)", "Economy\n(rank 2)"]
    x2 = np.arange(len(lanes))
    w2 = 0.34

    fifo_vals = [
        live["fifo_live"]["urgent_p95_ms"],
        live["fifo_live"]["standard_p95_ms"],
        live["fifo_live"]["economy_p95_ms"],
    ]
    gate_vals = [
        live["priority_gate_live"]["urgent_p95_ms"],
        live["priority_gate_live"]["standard_p95_ms"],
        live["priority_gate_live"]["economy_p95_ms"],
    ]

    bf = ax2.bar(x2 - w2 / 2, fifo_vals, width=w2, color=c_fifo, label="FIFO Semaphore (all rank=0)", zorder=3)
    bg_bar = ax2.bar(x2 + w2 / 2, gate_vals, width=w2, color=c_gate, label="AsyncPriorityGate (amortia v0.4.1)", zorder=4)

    for bar in bf:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 6, f"{v:.1f} ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=muted, zorder=5)
    for bar in bg_bar:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 6, f"{v:.1f} ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=c_gate, zorder=5)

    speedup = live["urgent_p95_speedup_x"]
    oh_us = live["gate_overhead_us_per_op"]
    ax2.annotate(
        f"{speedup:.2f}× lower Urgent p95\n(gate overhead: {oh_us:.2f} µs/op,\nidentical wall throughput)",
        xy=(0.17, gate_vals[0] + 18), xytext=(-0.05, 250),
        fontsize=7.8, fontweight="bold", color=c_gate,
        bbox=dict(boxstyle="round,pad=0.36", facecolor=leg_bg, edgecolor=c_gate, lw=1.05),
        arrowprops=dict(arrowstyle="->", color=c_gate, lw=1.25),
        zorder=6,
    )

    ax2.set_title("B. Live asyncio AsyncPriorityGate (240 Concurrent Tasks)", fontsize=10.5, fontweight="bold", color=fg, pad=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lanes, fontsize=8.8, color=muted)
    ax2.set_ylabel("Real Wall-Clock p95 Latency (ms)", fontsize=9.3, fontweight="bold", color=fg, labelpad=7)
    ax2.set_ylim(0, max(gate_vals) * 1.24)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=8.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg2.get_texts():
        txt.set_color(fg)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_fig1_isolation(dark=True, out_path=PAPER_DIR / "priority-lanes-isolation-dark.png")
    build_fig1_isolation(dark=False, out_path=PAPER_DIR / "priority-lanes-isolation-light.pdf")
    build_fig2_equilibrium_and_live(dark=True, out_path=PAPER_DIR / "priority-lanes-equilibrium-dark.png")
    build_fig2_equilibrium_and_live(dark=False, out_path=PAPER_DIR / "priority-lanes-equilibrium-light.pdf")
    print("Generated TN-06 dark PNGs and light vector PDFs successfully.")
