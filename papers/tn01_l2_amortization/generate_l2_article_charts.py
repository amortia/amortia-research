"""Generate dark-mode web figure and light-mode vector PDF figure from real Base Sepolia results."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA_DIR = Path(os.environ.get("AMORTIA_DATA_DIR", str(REPO_ROOT / "benchmarks" / "tn01_l2_amortization")))
SITE_ASSETS = Path(os.environ.get("AMORTIA_SITE_ASSETS", str(REPO_ROOT.parent / "amortia" / "site" / "research" / "assets")))

DATA_PATH = DATA_DIR / "axis3_l2_scaling_results.json"
DARK_OUT = SITE_ASSETS / "l2-gas-scaling-dark.png"
LIGHT_OUT = HERE / "l2-gas-scaling-light.pdf"
DARK_OUT.parent.mkdir(parents=True, exist_ok=True)

data = json.loads(DATA_PATH.read_text())
batches = data["batches"]
C = np.array([b["channels"] for b in batches], dtype=float)
gas_total = np.array([b["gas_used"] for b in batches], dtype=float)
gas_per_call = np.array([b["gas_per_call"] for b in batches], dtype=float)
amort = np.array([b["amortization_vs_x402"] for b in batches], dtype=float)
fit = data["scaling_fit"]
claim_gas = float(data["claim_all_revenue"]["gas_used"])


def render(theme: str, out_path: Path) -> None:
    dark = theme == "dark"
    bg = "#0B1120" if dark else "#FFFFFF"
    panel_bg = "#0F172A" if dark else "#F8FAFC"
    fg = "#F1F5F9" if dark else "#0F172A"
    muted = "#94A3B8" if dark else "#475569"
    grid = "#1E293B" if dark else "#E2E8F0"
    sky = "#38BDF8" if dark else "#0284C7"
    blue = "#3B82F6" if dark else "#0052FF"
    emerald = "#10B981" if dark else "#059669"
    amber = "#F59E0B" if dark else "#D97706"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": grid,
            "axes.linewidth": 1.0,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=220)
    fig.patch.set_facecolor(bg)

    # Panel A: Gas per off-chain call & Amortization factor
    ax1.set_facecolor(panel_bg)
    x_pos = np.arange(len(C))
    bars = ax1.bar(
        x_pos,
        gas_per_call,
        width=0.56,
        color=[sky if i < len(C) - 1 else emerald for i in range(len(C))],
        edgecolor="none",
        zorder=3,
    )
    ax1.grid(axis="y", color=grid, linestyle="--", linewidth=0.8, zorder=0)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"C={int(c)}\n({int(c*500):,} calls)" for c in C], color=muted, fontsize=8.8)
    ax1.tick_params(axis="y", colors=muted, labelsize=9)
    ax1.set_ylabel("L2 Execution Gas / Off-Chain Call", color=fg, fontsize=10, fontweight="bold")
    ax1.set_title("A. Per-Call Gas Amortization (K = 500 calls/ch)", color=fg, fontsize=11, fontweight="bold", pad=12)
    ax1.set_ylim(0, 225)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, g, am in zip(bars, gas_per_call, amort, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            g + 6,
            f"{g:.1f} gas\n({am:,.0f}x)",
            ha="center",
            va="bottom",
            color=fg,
            fontsize=8.2,
            fontweight="bold",
        )

    ax1.text(
        0.97,
        0.92,
        "Unbatched x402 baseline: 89,132 gas/call",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color=amber,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg, edgecolor=amber, alpha=0.92, linewidth=0.9),
    )

    # Panel B: Linear OLS gas fit G(C) + O(1) claimAllRevenue
    ax2.set_facecolor(panel_bg)
    c_line = np.linspace(0, 16, 100)
    g_fit = (fit["fixed_tx_gas_intercept"] + fit["marginal_gas_per_channel"] * c_line) / 1000.0
    ax2.plot(c_line, g_fit, color=sky, linewidth=2.0, linestyle="--", label="OLS fit: 42.9k + 36.4k·C  (R²=0.9991)", zorder=2)
    ax2.scatter(C, gas_total / 1000.0, s=64, color=blue, edgecolors=fg, linewidths=1.0, zorder=4, label="Measured settleBatch() on Base Sepolia")
    ax2.axhline(
        claim_gas / 1000.0,
        color=emerald,
        linewidth=2.0,
        linestyle="-",
        zorder=3,
        label="O(1) claimAllRevenue() [33 ch]: 37.5k gas",
    )

    for c_val, g_val in zip(C, gas_total / 1000.0, strict=True):
        offset_y = 22 if c_val != 2 else -36
        ax2.annotate(
            f"{g_val:.1f}k",
            (c_val, g_val),
            textcoords="offset points",
            xytext=(0, 8 if offset_y > 0 else -16),
            ha="center",
            color=fg,
            fontsize=8.2,
            fontweight="bold",
        )

    ax2.grid(True, color=grid, linestyle="--", linewidth=0.8, zorder=0)
    ax2.set_xlim(0, 16.5)
    ax2.set_ylim(0, 690)
    ax2.tick_params(colors=muted, labelsize=9)
    ax2.set_xlabel("Channels Settled in Single Batch (C)", color=fg, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Total L2 Execution Gas (thousands)", color=fg, fontsize=10, fontweight="bold")
    ax2.set_title("B. Batch Scaling Linearity & O(1) Provider Claim", color=fg, fontsize=11, fontweight="bold", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg = ax2.legend(loc="upper left", frameon=True, fontsize=8.0, facecolor=bg, edgecolor=grid)
    for t in leg.get_texts():
        t.set_color(fg)

    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {theme} chart -> {out_path}")


if __name__ == "__main__":
    render("dark", DARK_OUT)
    render("light", LIGHT_OUT)
