import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA_DIR = Path(os.environ.get("AMORTIA_DATA_DIR", str(REPO_ROOT / "benchmarks" / "tn04_usdc_depeg")))
SITE_ASSETS = Path(os.environ.get("AMORTIA_SITE_ASSETS", str(REPO_ROOT.parent / "amortia" / "site" / "research" / "assets")))

BENCH_PATH = DATA_DIR / "altcoin_bankrun_results.json"
DARK_OUT = SITE_ASSETS / "usdc-depeg-solvency-dark.png"
LIGHT_OUT = HERE / "usdc-depeg-solvency-light.pdf"

data = json.loads(BENCH_PATH.read_text())
by_id = {e["event_id"]: e for e in data["events"]}

usdc_path = np.array(by_id["usdc_svb_depeg_2023"]["normalized_price_path"], dtype=float)
ape_path = np.array(by_id["ape_otherdeed_2022"]["normalized_price_path"], dtype=float)
wluna_path = np.array(by_id["wluna_terra_2022"]["normalized_price_path"], dtype=float)


def build_figure(dark: bool, out_path: Path):
    if dark:
        bg = "#070B16"
        panel_bg = "#0F172A"
        fg = "#F8FAFC"
        muted = "#94A3B8"
        grid = "#1E293B"
        leg_bg = "#0B1120"
        c_usdc = "#10B981"
        c_ape = "#F59E0B"
        c_wluna = "#FB7185"
        c_pepe = "#A78BFA"
        c_bar_mean = "#38BDF8"
        c_bar_worst = "#FB7185"
    else:
        bg = "#FFFFFF"
        panel_bg = "#F8FAFC"
        fg = "#0F172A"
        muted = "#475569"
        grid = "#E2E8F0"
        leg_bg = "#FFFFFF"
        c_usdc = "#059669"
        c_ape = "#D97706"
        c_wluna = "#E11D48"
        c_pepe = "#7C3AED"
        c_bar_mean = "#0052FF"
        c_bar_worst = "#E11D48"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": grid,
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.patch.set_facecolor(bg)

    # --- Panel A: Normalized Real Uniswap V2 Crisis Trajectories ---
    ax1.set_facecolor(panel_bg)
    x_u = np.linspace(0, 100, len(usdc_path))
    x_a = np.linspace(0, 100, len(ape_path))
    x_w = np.linspace(0, 100, len(wluna_path))

    ax1.axhline(1.0, color=muted, linestyle=":", linewidth=1.1, zorder=2)
    ax1.plot(x_u, usdc_path, color=c_usdc, linewidth=2.3, label="USDC/USDT SVB Depeg (trough -11.7%)", zorder=5)
    ax1.plot(x_a, ape_path, color=c_ape, linewidth=1.9, linestyle="--", label="APE/WETH Otherdeed (trough -19.7%)", zorder=4)
    ax1.plot(x_w, wluna_path, color=c_wluna, linewidth=2.1, label="WLUNA/WETH Collapse (trough -99.8%)", zorder=4)
    ax1.fill_between(x_w, 0, wluna_path, color=c_wluna, alpha=0.10 if dark else 0.08, zorder=2)

    # Annotate USDC resilience & WLUNA wipeout
    ax1.annotate(
        "USDC rebounds\n(worst 18-ep: -4.7%)",
        xy=(80, float(usdc_path[int(0.80 * len(usdc_path))])),
        xytext=(48, 0.62),
        fontsize=8.1, fontweight="bold", color=c_usdc,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_usdc, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=c_usdc, lw=1.2),
        zorder=6,
    )
    ax1.annotate(
        "WLUNA -> 0.002\n(worst 18-ep: -98.9%)",
        xy=(64, float(wluna_path[int(0.64 * len(wluna_path))])),
        xytext=(54, 0.25),
        fontsize=8.1, fontweight="bold", color=c_wluna,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=leg_bg, edgecolor=c_wluna, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=c_wluna, lw=1.2),
        zorder=6,
    )

    ax1.set_title("A. Real Uniswap V2 Crisis Paths (276,937 Sync Events)", fontsize=11.0, fontweight="bold", color=fg, pad=12)
    ax1.set_xlabel("Normalized Crisis Window Progress (% of 180 Epochs)", fontsize=9.6, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylabel("Normalized Settlement Asset Value (P_t / P_0)", fontsize=9.6, fontweight="bold", color=fg, labelpad=7)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.04, 1.50)
    ax1.grid(True, linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg1 = ax1.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for t in leg1.get_texts():
        t.set_color(fg)

    # --- Panel B: 18-Epoch Provider Settlement Haircut Across All 4 Crises ---
    ax2.set_facecolor(panel_bg)
    crises = [
        "USDC/USDT\nSVB Depeg\n(Mar 2023)",
        "APE/WETH\nOtherdeed\n(May 2022)",
        "PEPE/WETH\nSurge +163x\n(Apr 2023)",
        "WLUNA/WETH\nCollapse\n(May 2022)",
    ]
    mean_down = [1.44, 3.02, 0.64, 38.33]
    worst_cut = [4.73, 11.11, 15.09, 98.93]

    x = np.arange(len(crises))
    w = 0.34
    b_mean = ax2.bar(x - w / 2, mean_down, width=w, color=c_bar_mean, label="Mean Downside Haircut (%)", zorder=3)
    worst_colors = [c_usdc, c_ape, c_pepe, c_bar_worst]
    b_worst = ax2.bar(x + w / 2, worst_cut, width=w, color=worst_colors, label="Worst 18-Epoch Voucher Haircut (%)", zorder=4)

    for bar, val in zip(b_mean, mean_down):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 1.5,
            f"-{val:.1f}%", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=c_bar_mean, zorder=5
        )
    for bar, val, col in zip(b_worst, worst_cut, worst_colors):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 1.5,
            f"-{val:.1f}%", ha="center", va="bottom",
            fontsize=8.4, fontweight="bold", color=col, zorder=5
        )

    # Highlight 21x safer comparison cleanly
    ax2.annotate(
        "USDC 21x lower worst-case\ninsolvency vs. WLUNA\n(-0.07 pp eff. delta only)",
        xy=(0 + w / 2, 10.5),
        xytext=(0.35, 62.0),
        fontsize=8.2, fontweight="bold", color=fg,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=leg_bg, edgecolor=c_usdc, linewidth=1.1),
        arrowprops=dict(arrowstyle="->", color=c_usdc, lw=1.2),
        zorder=6,
    )
    # Note PEPE upside client damage
    ax2.annotate(
        "Upside shock crushes clients:\n+39.1 pp budget exhaustion\n(-16.4 pp welfare drop)",
        xy=(2 + w / 2, 21.5),
        xytext=(1.10, 34.0),
        fontsize=7.9, fontweight="bold", color=fg,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=leg_bg, edgecolor=c_pepe, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=c_pepe, lw=1.1),
        zorder=6,
    )

    ax2.set_title("B. Provider Settlement Haircut Magnitude (H = 18 Epochs)", fontsize=11.0, fontweight="bold", color=fg, pad=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(crises, fontsize=8.4, color=muted)
    ax2.set_ylabel("Mark-to-Market Provider Loss Magnitude (%)", fontsize=9.6, fontweight="bold", color=fg, labelpad=7)
    ax2.set_ylim(0, 114)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg2 = ax2.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for t in leg2.get_texts():
        t.set_color(fg)

    plt.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


build_figure(dark=True, out_path=DARK_OUT)
build_figure(dark=False, out_path=LIGHT_OUT)
