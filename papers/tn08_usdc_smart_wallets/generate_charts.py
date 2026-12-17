#!/usr/bin/env python3
"""Generate dark (web PNG) and light (LaTeX vector PDF) charts for TN-08."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_PATH = ROOT / "benchmarks" / "tn08_usdc_smart_wallets" / "tn08_results.json"
PAPER_DIR = Path(__file__).resolve().parent

data = json.loads(RES_PATH.read_text())
bs = data["batch_scaling"]
ov = data["k50_warm_overhead"]
amort = data["calls_amortization_k50_warm"]
onb = data["onboarding"]
dos = data["dos_isolation"]


def build_fig1_scaling_and_overhead(dark: bool, out_path: Path) -> None:
    if dark:
        bg, panel_bg, fg, muted, grid, leg_bg = "#070B16", "#0F172A", "#F8FAFC", "#94A3B8", "#1E293B", "#0B1120"
        c_eoa, c_1of1, c_sess, c_safe, c_base = "#38BDF8", "#10B981", "#A78BFA", "#F59E0B", "#FB7185"
    else:
        bg, panel_bg, fg, muted, grid, leg_bg = "#FFFFFF", "#F8FAFC", "#0F172A", "#475569", "#E2E8F0", "#FFFFFF"
        c_eoa, c_1of1, c_sess, c_safe, c_base = "#0052FF", "#059669", "#7C3AED", "#D97706", "#E11D48"

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": grid, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.05]})
    fig.patch.set_facecolor(bg)

    # --- Panel A: Multi-Tenant Batch Scaling (Gas per Settled USDC Tenant, K=1..100 Warm) ---
    ax1.set_facecolor(panel_bg)
    ks = [1, 5, 10, 25, 50, 100]
    x_idx = np.arange(len(ks))
    specs = [
        ("eoa_eip712", "EOA EIP-712 (ecrecover)", c_eoa, "o", "-", 2.2),
        ("erc1271_1of1", "ERC-1271 1-of-1 (CDP Smart Wallet)", c_1of1, "^", "--", 2.1),
        ("erc1271_session_key", "ERC-1271 Session-Key Wallet", c_sess, "s", "-.", 2.1),
        ("erc1271_2of3_safe", "ERC-1271 2-of-3 Enterprise Safe", c_safe, "D", "-", 2.2),
    ]
    for s, lbl, col, mk, ls, lw in specs:
        ys = [bs[s]["warm"][str(k)]["gas_per_tenant"] / 1000.0 for k in ks]
        ax1.plot(x_idx, ys, color=col, marker=mk, ms=5.5, ls=ls, lw=lw, label=lbl, zorder=4)

    ax1.annotate(
        "K=50 warm multi-tenant batch:\nEOA: 32.0k · 1-of-1: 33.6k (+5.0%)\nSession: 35.9k (+12%) · 2/3 Safe: 39.5k (+23%)",
        xy=(4, 39.5), xytext=(1.45, 58.0),
        fontsize=7.4, fontweight="bold", color=fg,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_1of1, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_1of1, lw=1.2),
        zorder=6,
    )

    ax1.set_title("A. Multi-Tenant USDC Settlement Scaling (Solc 0.8.26 · Warm)", fontsize=10.5, fontweight="bold", color=fg, pad=12)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"K={k}" for k in ks], fontsize=8.8, color=muted)
    ax1.set_xlabel("Distinct Client Tenants Settled in One settleBatchTokenSafe() Tx", fontsize=9.1, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylabel("Gas per Settled Tenant (×1,000 EVM gas)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylim(22, 108)
    ax1.grid(True, linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=8.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg1 = ax1.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg1.get_texts():
        txt.set_color(fg)

    # --- Panel B: Amortized Indifference — Base Mainnet USD per 1M MCP Calls (Log-Log) ---
    ax2.set_facecolor(panel_bg)
    for s, lbl, col, mk, ls, lw in specs:
        pts = amort[s]
        ns = [p["calls_per_channel"] for p in pts]
        usds = [p["usd_per_1m_calls_base"] for p in pts]
        ax2.plot(ns, usds, color=col, marker=mk, ms=5.0, ls=ls, lw=lw, label=lbl, zorder=4)

    # Annotate at N=500 calls/channel
    ax2.axvline(500, color=muted, ls=":", lw=1.1, alpha=0.75, zorder=2)
    ax2.annotate(
        "At N = 500 calls/channel (K=50):\nEOA: $1.92/1M · CDP 1-of-1: $2.02\nSession Key: $2.15 · 2/3 Safe: $2.37\n(Enterprise custody premium < $0.45/1M!)",
        xy=(500, 2.37), xytext=(3.8, 1.15),
        fontsize=7.3, fontweight="bold", color=c_1of1, parse_math=False,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_1of1, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_1of1, lw=1.2),
        zorder=6,
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.75, 7000)
    ax2.set_ylim(0.14, 2400)
    ax2.set_title("B. Amortized Indifference: Base USDC Cost per 1M Calls", fontsize=10.5, fontweight="bold", color=fg, pad=12)
    ax2.set_xlabel("Off-Chain MCP/A2A Calls Batched per Channel (N, log scale)", fontsize=9.1, fontweight="bold", color=fg, labelpad=7)
    ax2.set_ylabel("Base Mainnet Settlement Cost ($ / 1M Calls, log)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax2.grid(True, which="both", linestyle="--", alpha=0.40, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=8.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg2.get_texts():
        txt.set_color(fg)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)


def build_fig2_onboarding_and_dos(dark: bool, out_path: Path) -> None:
    if dark:
        bg, panel_bg, fg, muted, grid, leg_bg = "#070B16", "#0F172A", "#F8FAFC", "#94A3B8", "#1E293B", "#0B1120"
        c_eoa, c_sw, c_claim, c_safe, c_naive = "#38BDF8", "#10B981", "#A78BFA", "#10B981", "#FB7185"
    else:
        bg, panel_bg, fg, muted, grid, leg_bg = "#FFFFFF", "#F8FAFC", "#0F172A", "#475569", "#E2E8F0", "#FFFFFF"
        c_eoa, c_sw, c_claim, c_safe, c_naive = "#0052FF", "#059669", "#7C3AED", "#059669", "#E11D48"

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": grid, "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.95), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.patch.set_facecolor(bg)

    # --- Panel A: Onboarding & Provider O(1) Claim Gas Comparison ---
    ax1.set_facecolor(panel_bg)
    labels = [
        "Provider O(1) Claim\nclaimAllTokenRevenue()\n(50 tenants -> 1 tx)",
        "EOA Onboarding\napprove + depositToken\n(2 txs · needs ETH)",
        "ERC-4337 Paymaster\nexecuteBatch([app,dep])\n(1 gasless sig · 0 ETH)",
    ]
    gases = [
        onb["provider_o1_claim_usdc_gas"] / 1000.0,
        onb["eoa_two_tx_gas"] / 1000.0,
        onb["erc4337_atomic_paymaster_gas"] / 1000.0,
    ]
    usds = [
        onb["provider_o1_claim_usdc_gas"] * 3e-8,
        onb["eoa_two_tx_usd_base"],
        onb["erc4337_atomic_paymaster_usd_base"],
    ]
    cols = [c_claim, c_eoa, c_sw]
    x1 = np.arange(len(labels))
    bars = ax1.bar(x1, gases, width=0.52, color=cols, zorder=3)
    for bar, g, u, col in zip(bars, gases, usds, cols):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, g + 6.0,
            f"{g*1000:,.0f} gas\n(${u:.4f} Base)",
            ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col, zorder=5,
        )

    ax1.annotate(
        f"Gasless UX premium:\nonly +${onb['paymaster_extra_usd_base']:.4f} (+0.11¢) one-time\nfor zero-ETH agent onboarding!",
        xy=(2.0, gases[2] + 35), xytext=(0.15, 255),
        fontsize=7.6, fontweight="bold", color=c_sw,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_sw, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_sw, lw=1.2),
        zorder=6,
    )

    ax1.set_title("A. One-Time Onboarding & O(1) Provider Claim (Base L2)", fontsize=10.5, fontweight="bold", color=fg, pad=12)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels, fontsize=8.0, color=muted)
    ax1.set_ylabel("Total Transaction Gas (×1,000 EVM gas)", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylim(0, 320)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=8.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Gas-Bomb Smart Wallet DoS Isolation in 50-Tenant Batch ---
    ax2.set_facecolor(panel_bg)
    cats = ["Naive Unbounded\nERC-1271 Batch\n(49 Honest + 1 Bomb)", "Amortia V2 Safe\nstaticcall{gas: 50k}\n(49 Honest + 1 Bomb)"]
    x2 = np.arange(len(cats))
    w2 = 0.34
    honest_settled = [dos["naive_reverted_all_50"]["settled"], dos["safe_49_honest_1_bomb"]["settled"]]
    blocked_or_skipped = [dos["naive_reverted_all_50"]["skipped"], dos["safe_49_honest_1_bomb"]["skipped"]]

    b_ok = ax2.bar(x2 - w2 / 2, honest_settled, width=w2, color=c_safe, label="Honest Tenants Settled (of 49)", zorder=3)
    b_fail = ax2.bar(x2 + w2 / 2, blocked_or_skipped, width=w2, color=c_naive, label="Reverted / Skipped Vouchers", zorder=3)

    for bar, col in [(b_ok[0], c_safe), (b_ok[1], c_safe), (b_fail[0], c_naive), (b_fail[1], c_naive)]:
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2, v + 1.2,
            f"{v:.0f} / 50",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col, zorder=5,
        )

    ax2.annotate(
        "100% honest liveness (49/49 settled):\nGas-bomb wallet skipped after 50k gas ($0.0015 cap)",
        xy=(0.83, 52.5), xytext=(-0.18, 60.5),
        fontsize=7.4, fontweight="bold", color=c_safe, parse_math=False,
        bbox=dict(boxstyle="round,pad=0.34", facecolor=leg_bg, edgecolor=c_safe, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=c_safe, lw=1.2),
        zorder=6,
    )

    ax2.set_title("B. Adversarial GasBombSmartWallet Isolation (50-Tenant Batch)", fontsize=10.3, fontweight="bold", color=fg, pad=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.4, color=muted)
    ax2.set_ylabel("Tenants in Shared USDC Settlement Batch", fontsize=9.2, fontweight="bold", color=fg, labelpad=7)
    ax2.set_ylim(0, 77)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.50, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=8.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(loc="upper center", ncol=2, fontsize=7.4, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg2.get_texts():
        txt.set_color(fg)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_fig1_scaling_and_overhead(dark=True, out_path=PAPER_DIR / "usdc-smart-wallet-scaling-dark.png")
    build_fig1_scaling_and_overhead(dark=False, out_path=PAPER_DIR / "usdc-smart-wallet-scaling-light.pdf")
    build_fig2_onboarding_and_dos(dark=True, out_path=PAPER_DIR / "usdc-paymaster-dos-dark.png")
    build_fig2_onboarding_and_dos(dark=False, out_path=PAPER_DIR / "usdc-paymaster-dos-light.pdf")
    print("Generated TN-08 dark PNGs and light vector PDFs successfully.")
