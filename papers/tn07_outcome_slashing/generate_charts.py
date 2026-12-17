#!/usr/bin/env python3
"""Generate dark (web PNG) and light (LaTeX vector PDF) charts for TN-07."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_PATH = ROOT / "benchmarks" / "tn07_outcome_slashing" / "tn07_results.json"
PAPER_DIR = Path(__file__).resolve().parent

data = json.loads(RES_PATH.read_text())
proxy = data["live_proxy_faults"]
foundry = data["foundry_gas"]
econ = data["deterrence_model"]


def build_fig1_proxy_and_gas(dark: bool, out_path: Path) -> None:
    if dark:
        bg, panel_bg, fg, muted, grid, leg_bg = "#070B16", "#0F172A", "#F8FAFC", "#94A3B8", "#1E293B", "#0B1120"
        c_good, c_waste, c_out, c_sky, c_amber, c_rose, c_purple = (
            "#38BDF8", "#FB7185", "#10B981", "#38BDF8", "#F59E0B", "#FB7185", "#A78BFA"
        )
    else:
        bg, panel_bg, fg, muted, grid, leg_bg = "#FFFFFF", "#F8FAFC", "#0F172A", "#475569", "#E2E8F0", "#FFFFFF"
        c_good, c_waste, c_out, c_sky, c_amber, c_rose, c_purple = (
            "#0052FF", "#E11D48", "#059669", "#0052FF", "#D97706", "#E11D48", "#7C3AED"
        )

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": grid, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.15), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.05]})
    fig.patch.set_facecolor(bg)

    # --- Panel A: Live Proxy Spend Breakdown (per_call vs. outcome across 4 fault regimes) ---
    ax1.set_facecolor(panel_bg)
    reg_keys = ["clean_baseline", "http_and_deadline", "schema_hallucination", "production_mix"]
    reg_labels = [
        "Clean\n(0% fault)",
        "503 + Deadline\n(25% fault)",
        "Schema Halluc.\n(25% fault)",
        "Prod. Mix\n(35% fault)",
    ]
    x = np.arange(len(reg_keys))
    w = 0.34

    pc_good = [proxy[k]["per_call"]["good_billed_wei"] / 1000.0 for k in reg_keys]
    pc_waste = [proxy[k]["per_call"]["wasted_bad_billed_wei"] / 1000.0 for k in reg_keys]
    oc_good = [proxy[k]["outcome"]["good_billed_wei"] / 1000.0 for k in reg_keys]
    oc_waste = [proxy[k]["outcome"]["wasted_bad_billed_wei"] / 1000.0 for k in reg_keys]

    ax1.bar(x - w / 2, pc_good, width=w, color=c_good, alpha=0.85, label="per_call: Valid Deliveries", zorder=3)
    ax1.bar(x - w / 2, pc_waste, bottom=pc_good, width=w, color=c_waste, label="per_call: Wasted Fault Billing", zorder=4)
    ax1.bar(x + w / 2, oc_good, width=w, color=c_out, label="outcome: Valid Deliveries (0 wei on faults)", zorder=3)
    ax1.bar(x + w / 2, oc_waste, bottom=oc_good, width=w, color=c_amber, zorder=4)

    for i, k in enumerate(reg_keys):
        tot_pc = pc_good[i] + pc_waste[i]
        tot_oc = oc_good[i] + oc_waste[i]
        if pc_waste[i] > 0:
            ax1.text(x[i] - w / 2, tot_pc + 2.0, f"{tot_pc:.0f}k\n({pc_waste[i]:.0f}k waste)", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=c_waste, zorder=5)
            ax1.text(x[i] + w / 2, tot_oc + 2.0, f"{tot_oc:.0f}k\n(0 waste)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_out, zorder=5)
        else:
            ax1.text(x[i] - w / 2, tot_pc + 2.0, f"{tot_pc:.0f}k", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=c_good, zorder=5)
            ax1.text(x[i] + w / 2, tot_oc + 2.0, f"{tot_oc:.0f}k", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=c_out, zorder=5)

    ax1.set_title("A. Live Proxy Fault-Injection Billing (100 Signed Calls/Regime)", fontsize=10.5, fontweight="bold", color=fg, pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels, fontsize=8.4, color=muted)
    ax1.set_ylabel("Total Billed Cost (×1,000 base units / wei)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylim(0, 128)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=8.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg1 = ax1.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg1.get_texts():
        txt.set_color(fg)

    # --- Panel B: Real Foundry EVM Gas Breakdown (StakeSlashingAdapter.sol) ---
    ax2.set_facecolor(panel_bg)
    sg = foundry["summary_gas"]
    ops = [
        ("unstake()\n(withdraw bond)", sg["unstake_cold"], c_sky),
        ("stake()\n(1-time bond)", sg["stake_cold"], c_sky),
        ("refuteChallenge()\n(honest defense)", sg["refute_challenge_cold"], c_out),
        ("finalizeSlash()\n(50/50 + ERC-8004)", sg["finalize_slash_median"], c_amber),
        ("openSLAChallenge()\n(client dispute)", sg["open_challenge_median"], c_rose),
    ]
    y_pos = np.arange(len(ops))
    gas_vals = [o[1] / 1000.0 for o in ops]
    cols = [o[2] for o in ops]

    bars = ax2.barh(y_pos, gas_vals, height=0.56, color=cols, zorder=3)
    for bar, (_, g, col) in zip(bars, ops):
        usd_base = g * 0.01e-9 * 3000.0
        ax2.text(
            bar.get_width() + 4.0,
            bar.get_y() + bar.get_height() / 2,
            f"{g:,} gas (${usd_base:.4f} Base)",
            va="center", ha="left", fontsize=7.6, fontweight="bold", color=fg, zorder=5,
        )

    ratio = sg["open_to_refute_gas_ratio"]
    ax2.annotate(
        f"{ratio:.2f}× asymmetric defense:\nOpening a false challenge costs\n3.7× more gas than refuting it",
        xy=(sg["refute_challenge_cold"] / 1000.0 + 95, 1.80),
        xytext=(162, 0.28),
        fontsize=7.5, fontweight="bold", color=c_out,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_out, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_out, lw=1.2),
        zorder=6,
    )

    ax2.set_title("B. StakeSlashingAdapter.sol EVM Gas (Foundry · Solc 0.8.26)", fontsize=10.4, fontweight="bold", color=fg, pad=12)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([o[0] for o in ops], fontsize=8.3, color=muted)
    ax2.set_xlabel("Measured EVM Gas (×1,000 gas units · 256 Fuzz Runs)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax2.set_xlim(0, 315)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=8.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)


def build_fig2_amortization_and_deterrence(dark: bool, out_path: Path) -> None:
    if dark:
        bg, panel_bg, fg, muted, grid, leg_bg = "#070B16", "#0F172A", "#F8FAFC", "#94A3B8", "#1E293B", "#0B1120"
        c_pess, c_opt, c_l5, c_l10, c_l20, c_l50 = (
            "#FB7185", "#10B981", "#64748B", "#F59E0B", "#10B981", "#38BDF8"
        )
    else:
        bg, panel_bg, fg, muted, grid, leg_bg = "#FFFFFF", "#F8FAFC", "#0F172A", "#475569", "#E2E8F0", "#FFFFFF"
        c_pess, c_opt, c_l5, c_l10, c_l20, c_l50 = (
            "#E11D48", "#059669", "#64748B", "#D97706", "#059669", "#0052FF"
        )

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": grid, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.05), dpi=220)
    fig.patch.set_facecolor(bg)

    # --- Panel A: Optimistic vs Pessimistic Amortized Gas per Call (log-log) ---
    ax1.set_facecolor(panel_bg)
    curve = foundry["amortization_curve"]
    q_pct = [r["dispute_rate_pct"] for r in curve]
    opt_gas = [r["optimistic_gas_per_call"] for r in curve]
    pess_gas = [r["pessimistic_gas_per_call"] for r in curve]

    ax1.plot(q_pct, pess_gas, color=c_pess, ls="--", lw=2.1, marker="s", ms=4.8, label="Pessimistic On-Chain Verification (115k gas/call)", zorder=3)
    ax1.plot(q_pct, opt_gas, color=c_opt, ls="-", lw=2.4, marker="o", ms=5.5, label="Amortia Optimistic StakeSlashingAdapter", zorder=4)
    ax1.fill_between(q_pct, opt_gas, pess_gas, color=c_opt, alpha=0.10 if dark else 0.08, zorder=2)

    # Annotate q = 0.1% (1e-3) and q = 0.01% (1e-4)
    r_01 = next(r for r in curve if abs(r["dispute_rate"] - 1e-3) < 1e-9)
    r_001 = next(r for r in curve if abs(r["dispute_rate"] - 1e-4) < 1e-9)
    ax1.annotate(
        f"q = 0.1% SLA disputes:\n{r_01['optimistic_gas_per_call']:.0f} gas/call ({r_01['gas_reduction_x']:.0f}× cheaper)\n${r_01['optimistic_usd_per_1m_calls_base']:.2f} / 1M calls on Base",
        xy=(0.1, r_01["optimistic_gas_per_call"]), xytext=(0.0025, 4200),
        fontsize=7.6, fontweight="bold", color=c_opt,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_opt, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_opt, lw=1.2),
        zorder=6,
    )
    ax1.annotate(
        f"q = 0.01%: {r_001['gas_reduction_x']:,.0f}× cut\n({r_001['optimistic_gas_per_call']:.1f} gas/call)",
        xy=(0.01, r_001["optimistic_gas_per_call"]), xytext=(0.08, 12),
        fontsize=7.5, fontweight="bold", color=c_opt,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=leg_bg, edgecolor=c_opt, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=c_opt, lw=1.1),
        zorder=6,
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(7e-4, 15.0)
    ax1.set_ylim(1.5, 450000)
    ax1.set_title("A. Optimistic vs. Pessimistic On-Chain SLA Gas Scaling", fontsize=10.5, fontweight="bold", color=fg, pad=12)
    ax1.set_xlabel("On-Chain SLA Dispute Rate q (% of Calls Challenged)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylabel("Amortized EVM Gas per Call (log scale)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax1.grid(True, which="both", linestyle="--", alpha=0.40, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=8.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg1 = ax1.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg1.get_texts():
        txt.set_color(fg)

    # --- Panel B: Minimum Deterrence Stake K_min(lambda, p_det) for $5 Burst Shirking Window ---
    ax2.set_facecolor(panel_bg)
    dc = econ["deterrence_curves"]
    specs = [
        ("lambda_5pct", "λ = 5% slash (500 bps)", c_l5, ":", "^", 1.8),
        ("lambda_10pct", "λ = 10% slash (1000 bps)", c_l10, "-.", "s", 1.9),
        ("lambda_20pct", "λ = 20% slash (Amortia Default · 2000 bps)", c_l20, "-", "o", 2.4),
        ("lambda_50pct", "λ = 50% slash (5000 bps)", c_l50, "--", "D", 1.9),
    ]
    for k, lbl, col, ls, mk, lw in specs:
        pts = dc[k]
        xs = [p["p_det"] * 100.0 for p in pts]
        ys = [p["k_min_burst_usd"] for p in pts]
        ax2.plot(xs, ys, color=col, ls=ls, marker=mk, ms=5.0, lw=lw, label=lbl, zorder=4 if k == "lambda_20pct" else 3)

    # Annotate default lambda=20% at p_det=50%
    p50 = next(p for p in dc["lambda_20pct"] if abs(p["p_det"] - 0.50) < 1e-9)
    p50_5 = next(p for p in dc["lambda_5pct"] if abs(p["p_det"] - 0.50) < 1e-9)
    ax2.annotate(
        f"Default λ=20% @ p_det=50%:\nK_min = ${p50['k_min_burst_usd']:.0f} bond\n(4× less capital than λ=5%: ${p50_5['k_min_burst_usd']:.0f})",
        xy=(50.0, p50["k_min_burst_usd"]), xytext=(42.0, 320.0),
        fontsize=7.5, fontweight="bold", color=c_l20,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_l20, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_l20, lw=1.2),
        zorder=6,
    )

    ax2.set_yscale("log")
    ax2.set_xlim(2, 104)
    ax2.set_ylim(6, 3500)
    ax2.set_title("B. Minimum Deterrence Stake K_min (100-Call $5 Burst Window)", fontsize=10.3, fontweight="bold", color=fg, pad=12)
    ax2.set_xlabel("Client Breach Detection & Challenge Probability p_det (%)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax2.set_ylabel("Minimum Required Provider Bond K_min (USD, log)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax2.grid(True, which="both", linestyle="--", alpha=0.40, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=8.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg2.get_texts():
        txt.set_color(fg)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_fig1_proxy_and_gas(dark=True, out_path=PAPER_DIR / "outcome-billing-overhead-dark.png")
    build_fig1_proxy_and_gas(dark=False, out_path=PAPER_DIR / "outcome-billing-overhead-light.pdf")
    build_fig2_amortization_and_deterrence(dark=True, out_path=PAPER_DIR / "outcome-slashing-economics-dark.png")
    build_fig2_amortization_and_deterrence(dark=False, out_path=PAPER_DIR / "outcome-slashing-economics-light.pdf")
    print("Generated TN-07 dark PNGs and light vector PDFs successfully.")
