# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Julius Lhamo Landes (Amortia)
"""Generate TN-11 dark PNG (web) and light PDF (LaTeX) figures from real NVIDIA L4 vLLM results."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES_PATH = HERE.parents[1] / "benchmarks" / "tn11_live_vllm_a100" / "tn11_results_l4_14b.json"
WEB_ASSETS = Path(
    os.environ.get("AMORTIA_SITE_ASSETS", str(HERE.parents[2] / "amortia" / "site" / "research" / "assets"))
)

THEMES = {
    "dark": {
        "fig_bg": "#070B16",
        "ax_bg": "#0F172A",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "grid": "#1E293B",
        "spine": "#334155",
        "slate": "#64748B",
        "amber": "#F59E0B",
        "purple": "#A78BFA",
        "sky": "#38BDF8",
        "emerald": "#10B981",
        "rose": "#FB7185",
        "ext": "png",
    },
    "light": {
        "fig_bg": "#FFFFFF",
        "ax_bg": "#F8FAFC",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "#E2E8F0",
        "spine": "#CBD5E1",
        "slate": "#64748B",
        "amber": "#D97706",
        "purple": "#7C3AED",
        "sky": "#0284C7",
        "emerald": "#059669",
        "rose": "#E11D48",
        "ext": "pdf",
    },
}


def _style_ax(ax: plt.Axes, t: dict[str, str]) -> None:
    ax.set_facecolor(t["ax_bg"])
    ax.tick_params(colors=t["text"], labelsize=9.3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(t["spine"])
    ax.grid(True, linestyle="--", alpha=0.45, color=t["grid"])
    ax.set_axisbelow(True)


def fig1_policy_and_overhead(data: dict, theme: str) -> None:
    t = THEMES[theme]
    pols = data["live_vllm_policies"]
    labels = [
        "FIFO\n(Unpriced)",
        "EIP-1559\n(Calls)",
        "Latency\nPID",
        "Priority\nLanes",
        "AMM\n(R0=24*)",
        "AMM\n(R0=48)",
        "AMM\n(R0=60)",
    ]
    sla = [p["urgent_sla_pct"] for p in pols]
    wel = [p["welfare_pct_of_ideal"] for p in pols]
    oh_ms = [p["proxy_mean_overhead_ms"] for p in pols]
    oh_pct = [p["proxy_overhead_pct"] for p in pols]
    up_s = [p["vllm_mean_latency_ms"] / 1000.0 for p in pols]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=220)
    fig.patch.set_facecolor(t["fig_bg"])

    # Panel A: Urgent SLA & Realized Welfare
    _style_ax(ax1, t)
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax1.bar(x - w / 2, sla, w, color=t["sky"], label="Urgent SLA Goodput (% <= 1.84 s)")
    b2 = ax1.bar(x + w / 2, wel, w, color=t["emerald"], label="Realized Economic Welfare (% Ideal)")

    for bar, v in zip(b1, sla, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, color=t["sky"], fontweight="bold")
    for bar, v in zip(b2, wel, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, color=t["emerald"], fontweight="bold")

    ax1.annotate(
        "#1 Overall\n(75.8% SLA / 81.4% Wel)",
        xy=(3, 83.5),
        xytext=(2.5, 98.0),
        ha="center",
        color=t["emerald"],
        fontsize=8.2,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": t["emerald"], "lw": 1.3},
    )
    ax1.annotate(
        "Prop. 2 Verified Live!\nR0=24 -> 60: +60.6 pp SLA,\n4.3x Welfare, -40% vLLM lat",
        xy=(6, 73.5),
        xytext=(5.15, 91.5),
        ha="center",
        color=t["amber"],
        fontsize=7.8,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": t["amber"], "lw": 1.2},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.9)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Percentage (%)", color=t["text"], fontsize=10, fontweight="bold")
    ax1.set_title("A. Live NVIDIA L4 vLLM (Qwen2.5-14B-AWQ, C=32)", color=t["text"], fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=t["fig_bg"], edgecolor=t["spine"], fontsize=7.8, labelcolor=t["text"])

    # Panel B: Sidecar Overhead vs Live vLLM Latency
    _style_ax(ax2, t)
    bar_colors = [t["slate"], t["amber"], t["purple"], t["sky"], t["rose"], t["emerald"], t["emerald"]]
    bars = ax2.bar(x, oh_ms, width=0.56, color=bar_colors)
    for bar, ms, pct, up in zip(bars, oh_ms, oh_pct, up_s, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            ms + 0.06,
            f"{ms:.2f}ms\n({pct:.3f}%)",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=t["text"],
            fontweight="bold",
        )
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            0.10,
            f"vLLM:\n{up:.1f}s",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=t["fig_bg"] if theme == "dark" else "#FFFFFF",
            fontweight="bold",
        )

    ax2.text(
        0.5,
        0.95,
        "amortia v0.5.2 (CoinCurveECCBackend + Keep-Alive + SQLite WAL)\n"
        "Overhead: 1.61-1.89 ms (0.014%-0.034% of vLLM) | Errors: 0 | Audit: 506/506 (100%)",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=7.9,
        family="monospace",
        color=t["text"],
        bbox={"boxstyle": "round,pad=0.45", "facecolor": t["fig_bg"], "edgecolor": t["emerald"], "lw": 1.1},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.9)
    ax2.set_ylim(0, 2.95)
    ax2.set_ylabel("Mean Sidecar Overhead (ms, Prometheus)", color=t["text"], fontsize=10, fontweight="bold")
    ax2.set_title("B. Real Sidecar Overhead vs. Live vLLM Latency (-40% on AMM R0=60)", color=t["text"], fontsize=10.5, fontweight="bold", pad=10)

    fig.text(
        0.5,
        0.01,
        "Measured live on Google Colab Pro NVIDIA L4 (22 GB VRAM, sm_89), vLLM awq_marlin, 96 mixed requests/policy x 7 runs (506 signed receipts, 0 errors).",
        ha="center",
        fontsize=8.1,
        color=t["muted"],
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    out = HERE / f"vllm-l4-policy-comparison-{theme}.{t['ext']}"
    fig.savefig(out, facecolor=t["fig_bg"], dpi=220)
    if theme == "dark":
        fig.savefig(WEB_ASSETS / "vllm-l4-policy-comparison-dark.png", facecolor=t["fig_bg"], dpi=220)
    plt.close(fig)


def fig2_amm_sizing_and_sse(data: dict, theme: str) -> None:
    t = THEMES[theme]
    m = data["meta"]
    sse = data["live_vllm_sse_token_asymmetric"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=220)
    fig.patch.set_facecolor(t["fig_bg"])

    # Panel A: Proposition 2 AMM Urgent-Survival Capacity Bound
    _style_ax(ax1, t)
    n_grid = np.linspace(0, 44, 300)

    def _mult(r0: float, n: np.ndarray) -> np.ndarray:
        r = np.maximum(0.05 * r0, r0 - n)
        return (r0 / r) ** 2

    ax1.plot(n_grid, _mult(24.0, n_grid), "-", color=t["rose"], lw=2.4, label="R_0 = 24 (Tested Herd: Crosses Urgent WTP @ N=17.1)")
    ax1.plot(n_grid, _mult(48.0, n_grid), "--", color=t["sky"], lw=2.3, label="R_0 = 48 (Sized Bound: Crosses Urgent WTP @ N=34.1)")
    ax1.plot(n_grid, _mult(60.0, n_grid), "-.", color=t["emerald"], lw=2.3, label="R_0 = 60 (TN-09 Safe: Crosses Urgent WTP @ N=42.7)")

    ax1.axhline(12.0, color=t["emerald"], linestyle=":", lw=1.4)
    ax1.text(0.8, 13.0, "Urgent WTP Ceiling (12.0x p_0 = 600)", fontsize=8.2, color=t["emerald"], fontweight="bold")
    ax1.axhline(3.6, color=t["sky"], linestyle=":", lw=1.2)
    ax1.text(0.8, 4.1, "Standard WTP (3.6x)", fontsize=8.0, color=t["sky"])
    ax1.axhline(1.5, color=t["amber"], linestyle=":", lw=1.2)
    ax1.text(0.8, 1.7, "Economy Heavy WTP (1.5x)", fontsize=8.0, color=t["amber"])

    ax1.axvline(32.0, color=t["muted"], linestyle="--", lw=1.2)
    ax1.text(32.4, 38.0, "C = 32\nLive Herd", fontsize=8.2, color=t["muted"], fontweight="bold")

    ax1.scatter([17.07, 34.14], [12.0, 12.0], s=60, color=[t["rose"], t["sky"]], zorder=6)
    ax1.set_yscale("log")
    ax1.set_xlim(0, 44)
    ax1.set_ylim(0.8, 1200)
    ax1.set_xlabel("Instantaneous In-Flight Concurrency N(t)", color=t["text"], fontsize=10, fontweight="bold")
    ax1.set_ylabel("AMM Spot Price Multiplier p(N) / p_0 (log)", color=t["text"], fontsize=10, fontweight="bold")
    ax1.set_title("A. Proposition 2: VirtualAMMPool Urgent-Survival Bound", color=t["text"], fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=t["fig_bg"], edgecolor=t["spine"], fontsize=7.8, labelcolor=t["text"])

    # Panel B: Live vLLM Latency Spectrum + Streaming SSE Metering
    _style_ax(ax2, t)
    cats = [
        "Proxy Overhead\n(amortia v0.5.2)",
        "SSE TTFB\n(12 Parallel)",
        "Calm Fast\n(16 tok)",
        "SSE Total\n(96 tok, 12x)",
        "Calm Heavy\n(384 tok)",
    ]
    vals = [
        1.83,
        sse["p50_ttfb_ms"],
        m["calm_fast_ms"],
        sse["p50_total_ms"],
        m["calm_heavy_ms"],
    ]
    colors = [t["emerald"], t["sky"], t["purple"], t["amber"], t["rose"]]
    x2 = np.arange(len(cats))
    bars = ax2.bar(x2, vals, width=0.55, color=colors)
    ax2.set_yscale("log")
    ax2.set_ylim(0.8, 160000)

    for bar, v in zip(bars, vals, strict=True):
        lbl = f"{v:.2f} ms" if v < 10 else f"{v:,.0f} ms"
        ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.22, lbl, ha="center", va="bottom", fontsize=8.8, color=t["text"], fontweight="bold")

    sse_box = (
        f"Live vLLM SSE (token_asymmetric 4x + AMM):\n"
        f"  Streams: {sse['n_streams']}  |  Avg output: {sse['avg_output_tokens']:.0f} tok\n"
        f"  Signed trailers: {sse['verified_trailers']}/{sse['n_streams']} (100%) | Leaked: {sse['post_leaked_amm_slots']:.1f}\n"
        f"  Heavy/Fast: {m['calm_heavy_ms']/m['calm_fast_ms']:.1f}x -> v0.5.3 60s timeout"
    )
    ax2.text(
        0.03,
        0.96,
        sse_box,
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        family="monospace",
        color=t["text"],
        bbox={"boxstyle": "round,pad=0.45", "facecolor": t["fig_bg"], "edgecolor": t["sky"], "lw": 1.1},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylabel("Observed Latency (ms, log scale)", color=t["text"], fontsize=10, fontweight="bold")
    ax2.set_title("B. Live L4 Latency Spectrum & 12-Stream SSE Metering", color=t["text"], fontsize=10.8, fontweight="bold", pad=10)

    plt.tight_layout()
    out = HERE / f"vllm-l4-amm-sizing-and-sse-{theme}.{t['ext']}"
    fig.savefig(out, facecolor=t["fig_bg"], dpi=220)
    if theme == "dark":
        fig.savefig(WEB_ASSETS / "vllm-l4-amm-sizing-and-sse-dark.png", facecolor=t["fig_bg"], dpi=220)
    plt.close(fig)


def main() -> None:
    data = json.loads(RES_PATH.read_text())
    for theme in ("dark", "light"):
        fig1_policy_and_overhead(data, theme)
        fig2_amm_sizing_and_sse(data, theme)
    print("Generated all 4 TN-11 dark PNG + light PDF figures.")


if __name__ == "__main__":
    main()
