# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Julius Lhamo Landes (Amortia)
"""Generate TN-10 dark PNG (web) and light PDF (LaTeX) publication figures from tn10_results.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES_PATH = HERE.parents[1] / "benchmarks" / "tn10_live_http_sidecar" / "tn10_results.json"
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
        "direct": "#94A3B8",
        "v052_mem": "#10B981",
        "v052_sql": "#38BDF8",
        "v052_pool": "#A78BFA",
        "v051": "#F59E0B",
        "accent": "#F43F5E",
        "ext": "png",
    },
    "light": {
        "fig_bg": "#FFFFFF",
        "ax_bg": "#F8FAFC",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "#E2E8F0",
        "spine": "#CBD5E1",
        "direct": "#64748B",
        "v052_mem": "#059669",
        "v052_sql": "#0284C7",
        "v052_pool": "#7C3AED",
        "v051": "#D97706",
        "accent": "#E11D48",
        "ext": "pdf",
    },
}


def _style_ax(ax: plt.Axes, t: dict[str, str]) -> None:
    ax.set_facecolor(t["ax_bg"])
    ax.tick_params(colors=t["text"], labelsize=9.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(t["spine"])
    ax.grid(True, linestyle="--", alpha=0.45, color=t["grid"])
    ax.set_axisbelow(True)


def fig1_throughput_latency(data: dict, theme: str) -> None:
    t = THEMES[theme]
    b = data["v051_baseline"]["exp1_concurrency_sweep"]
    p = data["v052_pooled_pyecc"]["exp1_concurrency_sweep"]
    c = data["v052_coincurve"]["exp1_concurrency_sweep"]

    conc = b["concurrency_levels"]
    x = np.arange(len(conc))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220)
    fig.patch.set_facecolor(t["fig_bg"])

    # Panel A: Sustained Throughput (req/s)
    _style_ax(ax1, t)
    ax1.plot(x, [r["rps"] for r in c["direct"]], "--o", color=t["direct"], lw=2.0, ms=5.5, label="Direct Unmodified MCP (No Proxy)")
    ax1.plot(x, [r["rps"] for r in c["proxy_memory"]], "-s", color=t["v052_mem"], lw=2.6, ms=6.5, label="v0.5.2 Pooled + C libsecp256k1 (Memory)")
    ax1.plot(x, [r["rps"] for r in c["proxy_sqlite"]], "-^", color=t["v052_sql"], lw=2.2, ms=6.0, label="v0.5.2 Pooled + C libsecp256k1 (SQLite WAL)")
    ax1.plot(x, [r["rps"] for r in p["proxy_memory"]], "-.d", color=t["v052_pool"], lw=1.9, ms=5.5, label="v0.5.2-a HTTP Pooling Only (Pure-Py ECC)")
    ax1.plot(x, [r["rps"] for r in b["proxy_memory"]], ":v", color=t["v051"], lw=2.0, ms=5.5, label="v0.5.1 Baseline (Unpooled + Pure-Py ECC)")

    ax1.annotate(
        "1,275 req/s peak\n(14.4x vs. v0.5.1)",
        xy=(1, c["proxy_memory"][1]["rps"]),
        xytext=(0.02, 1780),
        color=t["v052_mem"],
        fontsize=9.0,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": t["v052_mem"], "lw": 1.3},
    )
    ax1.annotate(
        "84.3% of raw upstream\n@ C=100 (0 errors)",
        xy=(5, c["proxy_memory"][5]["rps"]),
        xytext=(3.05, 1450),
        color=t["v052_sql"],
        fontsize=8.8,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": t["v052_sql"], "lw": 1.2},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(v) for v in conc])
    ax1.set_xlabel("Concurrent Agent Wallets (C)", color=t["text"], fontsize=10, fontweight="bold")
    ax1.set_ylabel("Sustained Throughput (req/s)", color=t["text"], fontsize=10, fontweight="bold")
    ax1.set_title("A. Real Multi-Process TCP Throughput (Single Worker)", color=t["text"], fontsize=11.2, fontweight="bold", pad=10)
    ax1.set_ylim(0, 3900)

    # Panel B: End-to-End p50 Latency (ms, log scale)
    _style_ax(ax2, t)
    ax2.plot(x, [r["latency_ms"]["p50"] for r in c["direct"]], "--o", color=t["direct"], lw=2.0, ms=5.5, label="Direct Unmodified MCP")
    ax2.plot(x, [r["latency_ms"]["p50"] for r in c["proxy_memory"]], "-s", color=t["v052_mem"], lw=2.6, ms=6.5, label="v0.5.2 (Memory)")
    ax2.plot(x, [r["latency_ms"]["p50"] for r in c["proxy_sqlite"]], "-^", color=t["v052_sql"], lw=2.2, ms=6.0, label="v0.5.2 (SQLite WAL)")
    ax2.plot(x, [r["latency_ms"]["p50"] for r in p["proxy_memory"]], "-.d", color=t["v052_pool"], lw=1.9, ms=5.5, label="v0.5.2-a (Pooling Only)")
    ax2.plot(x, [r["latency_ms"]["p50"] for r in b["proxy_memory"]], ":v", color=t["v051"], lw=2.0, ms=5.5, label="v0.5.1 Baseline")

    ax2.set_yscale("log")
    ax2.set_ylim(0.25, 2500)
    ax2.annotate(
        "1.37 ms p50 (+0.98 ms\nadded vs. 0.39 ms Direct)",
        xy=(0, c["proxy_memory"][0]["latency_ms"]["p50"]),
        xytext=(0.8, 0.55),
        color=t["v052_mem"],
        fontsize=8.8,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": t["v052_mem"], "lw": 1.3},
    )
    ax2.annotate(
        "12.3x lower p50 @ C=100\n(1,067 ms -> 87.0 ms)",
        xy=(5, c["proxy_memory"][5]["latency_ms"]["p50"]),
        xytext=(1.05, 720),
        color=t["v051"],
        fontsize=8.8,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": t["v051"], "lw": 1.2},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(v) for v in conc])
    ax2.set_xlabel("Concurrent Agent Wallets (C)", color=t["text"], fontsize=10, fontweight="bold")
    ax2.set_ylabel("End-to-End p50 Latency (ms, log scale)", color=t["text"], fontsize=10, fontweight="bold")
    ax2.set_title("B. Median Latency Scaling Under 1-100 Concurrent Agents", color=t["text"], fontsize=11.2, fontweight="bold", pad=10)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        fontsize=8.8,
        labelcolor=t["text"],
    )
    fig.text(
        0.5,
        0.01,
        "400 calls/level x 6 concurrency levels (4,800 live signed TCP calls per run, 0 HTTP errors, 0 overcharges). Apple Silicon M-series local TCP loopback.",
        ha="center",
        fontsize=8.3,
        color=t["muted"],
    )
    plt.tight_layout(rect=(0, 0.04, 1, 0.88))
    out = HERE / f"sidecar-throughput-latency-{theme}.{t['ext']}"
    fig.savefig(out, facecolor=t["fig_bg"], dpi=220)
    if theme == "dark":
        fig.savefig(WEB_ASSETS / f"sidecar-throughput-latency-dark.png", facecolor=t["fig_bg"], dpi=220)
    plt.close(fig)


def fig2_crypto_attribution(data: dict, theme: str) -> None:
    t = THEMES[theme]
    b0 = data["v051_baseline"]["exp0_micro_attribution"]
    c0 = data["v052_coincurve"]["exp0_micro_attribution"]
    b1 = data["v051_baseline"]["exp1_concurrency_sweep"]
    p1 = data["v052_pooled_pyecc"]["exp1_concurrency_sweep"]
    c1 = data["v052_coincurve"]["exp1_concurrency_sweep"]
    b4 = data["v051_baseline"]["exp4_audit_integrity"]
    c4 = data["v052_coincurve"]["exp4_audit_integrity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=220)
    fig.patch.set_facecolor(t["fig_bg"])

    # Panel A: Primitive CPU Latency (us, log scale)
    _style_ax(ax1, t)
    labels = [
        "Client\nEIP-712 Sign",
        "Proxy\necrecover",
        "Proxy\nReceipt Sign",
        "Client\nReceipt Verify",
        "SQLite WAL\nUpsert",
        "VirtualAMM\nSlot Hold",
    ]
    py_us = [
        b0["client_eip712_sign_ms"]["p50"] * 1000,
        b0["proxy_eip712_ecrecover_ms"]["p50"] * 1000,
        b0["proxy_eip191_receipt_sign_ms"]["p50"] * 1000,
        b0["client_eip191_receipt_verify_ms"]["p50"] * 1000,
        b0["proxy_sqlite_wal_upsert_ms"]["p50"] * 1000,
        b0["proxy_amm_hold_capacity_ms"]["p50"] * 1000,
    ]
    cc_us = [
        c0["client_eip712_sign_ms"]["p50"] * 1000,
        c0["proxy_eip712_ecrecover_ms"]["p50"] * 1000,
        c0["proxy_eip191_receipt_sign_ms"]["p50"] * 1000,
        c0["client_eip191_receipt_verify_ms"]["p50"] * 1000,
        c0["proxy_sqlite_wal_upsert_ms"]["p50"] * 1000,
        c0["proxy_amm_hold_capacity_ms"]["p50"] * 1000,
    ]
    x = np.arange(len(labels))
    w = 0.36
    bars1 = ax1.bar(x - w / 2, py_us, w, color=t["v051"], label="v0.5.1 Pure-Python ECC (NativeECCBackend)")
    bars2 = ax1.bar(x + w / 2, cc_us, w, color=t["v052_mem"], label="v0.5.2 C libsecp256k1 (CoinCurveECCBackend)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 28000)

    speedups = [py / cc for py, cc in zip(py_us, cc_us, strict=True)]
    for idx, (b_py, b_cc, sp) in enumerate(zip(bars1, bars2, speedups, strict=True)):
        ax1.text(b_cc.get_x() + b_cc.get_width() / 2, cc_us[idx] * 1.18, f"{cc_us[idx]:.0f}us" if cc_us[idx] >= 5 else f"{cc_us[idx]:.1f}us", ha="center", va="bottom", fontsize=7.8, color=t["v052_mem"], fontweight="bold")
        if idx < 4:
            ax1.text(b_py.get_x() + b_py.get_width() / 2, py_us[idx] * 1.18, f"{sp:.0f}x", ha="center", va="bottom", fontsize=8.0, color=t["v051"], fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Median Primitive Latency (us, log scale)", color=t["text"], fontsize=10, fontweight="bold")
    ax1.set_title("A. Hot-Path Crypto & Storage Micro-Attribution (N=1,000)", color=t["text"], fontsize=11.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor=t["fig_bg"], edgecolor=t["spine"], fontsize=8.2, labelcolor=t["text"])

    # Panel B: C=1 Latency Ablation Ladder + Offline Audit Verification
    _style_ax(ax2, t)
    stages = [
        "Direct\nUpstream",
        "v0.5.1\nBaseline\n(Unpooled)",
        "v0.5.2-a\n+HTTP\nKeep-Alive",
        "v0.5.2\n+coincurve\n(Memory)",
        "v0.5.2\n+coincurve\n(SQLite WAL)",
    ]
    vals = [
        c1["direct"][0]["latency_ms"]["p50"],
        b1["proxy_memory"][0]["latency_ms"]["p50"],
        p1["proxy_memory"][0]["latency_ms"]["p50"],
        c1["proxy_memory"][0]["latency_ms"]["p50"],
        c1["proxy_sqlite"][0]["latency_ms"]["p50"],
    ]
    colors = [t["direct"], t["v051"], t["v052_pool"], t["v052_mem"], t["v052_sql"]]
    x2 = np.arange(len(stages))
    b_lad = ax2.bar(x2, vals, width=0.56, color=colors)
    for bar, v in zip(b_lad, vals, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9.0, color=t["text"], fontweight="bold")

    # Inset callout for Offline Audit Verify Speedup
    audit_box = (
        f"Offline amortia-audit verify (2,591 records, 191 ledgers):\n"
        f"  v0.5.1 Pure-Py ECC: {b4['verify_wall_ms']/1000:.2f} s ({2591/(b4['verify_wall_ms']/1000):.0f} rec/s)\n"
        f"  v0.5.2 C libsecp256k1: {c4['verify_wall_ms']/1000:.2f} s ({2591/(c4['verify_wall_ms']/1000):.0f} rec/s) -> {b4['verify_wall_ms']/c4['verify_wall_ms']:.1f}x faster\n"
        f"  Chain intact: 100%  |  SQLite ledger diff: 0 wei"
    )
    ax2.text(
        0.97,
        0.95,
        audit_box,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        family="monospace",
        color=t["text"],
        bbox={"boxstyle": "round,pad=0.55", "facecolor": t["fig_bg"], "edgecolor": t["v052_mem"], "lw": 1.2},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages, fontsize=8.4)
    ax2.set_ylabel("End-to-End p50 Latency @ C=1 (ms)", color=t["text"], fontsize=10, fontweight="bold")
    ax2.set_title("B. Ablation Ladder: 14.75 ms -> 1.37 ms (10.8x Faster)", color=t["text"], fontsize=11.0, fontweight="bold", pad=10)
    ax2.set_ylim(0, 19.5)

    plt.tight_layout()
    out = HERE / f"sidecar-crypto-attribution-{theme}.{t['ext']}"
    fig.savefig(out, facecolor=t["fig_bg"], dpi=220)
    if theme == "dark":
        fig.savefig(WEB_ASSETS / f"sidecar-crypto-attribution-dark.png", facecolor=t["fig_bg"], dpi=220)
    plt.close(fig)


def fig3_amm_and_sse_live(data: dict, theme: str) -> None:
    t = THEMES[theme]
    e2 = data["v052_coincurve"]["exp2_live_amm_littles_law"]
    b3 = data["v051_baseline"]["exp3_live_sse_streams"]
    p3 = data["v052_pooled_pyecc"]["exp3_live_sse_streams"]
    c3 = data["v052_coincurve"]["exp3_live_sse_streams"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=220)
    fig.patch.set_facecolor(t["fig_bg"])

    # Panel A: Live TCP VirtualAMMPool Proposition 1 vs Theory
    _style_ax(ax1, t)
    r0 = e2["r0"]
    n_cont = np.linspace(0, 50, 200)
    theo_mult = (r0 / (r0 - n_cont)) ** 2
    obs_n = [r["observed_peak_in_flight"] for r in e2["bursts"]]
    obs_m = [r["observed_multiplier"] for r in e2["bursts"]]

    ax1.plot(n_cont, theo_mult, "-", color=t["v052_sql"], lw=2.3, label=r"TN-09 Prop. 1 Theory: $(R_0 / (R_0 - N))^2$")
    ax1.scatter(obs_n, obs_m, s=75, color=t["v052_mem"], edgecolor=t["fig_bg"], lw=1.2, zorder=5, label="Live TCP /econ/status Spot Price (v0.5.2)")

    for n_val, m_val in zip(obs_n, obs_m, strict=True):
        if n_val in (10, 20, 30, 40, 48):
            if n_val == 48:
                offset_x, offset_y = -4.2, -1.6
            elif n_val == 40:
                offset_x, offset_y = 1.0, -1.5
            elif n_val == 30:
                offset_x, offset_y = -3.6, 1.0
            else:
                offset_x, offset_y = 0.5, 1.0
            ax1.text(n_val + offset_x, m_val + offset_y, f"{m_val:.1f}x", fontsize=8.5, color=t["v052_mem"], fontweight="bold")

    ax1.text(
        0.04,
        0.72,
        f"Max relative error: {e2['max_relative_error_pct']:.4f}%\n"
        f"Post-burst leaked slots: {e2['total_leaked_slots']:.0f} / 154 calls\n"
        f"HTTP 5xx errors: {e2['total_http_5xx']}",
        transform=ax1.transAxes,
        fontsize=8.6,
        family="monospace",
        color=t["text"],
        bbox={"boxstyle": "round,pad=0.5", "facecolor": t["fig_bg"], "edgecolor": t["v052_mem"], "lw": 1.2},
    )
    ax1.set_xlabel("Concurrent In-Flight Agent Calls N (R_0 = 60 Slots)", color=t["text"], fontsize=10, fontweight="bold")
    ax1.set_ylabel("Live Quoted Spot Price Multiplier (p / p_0)", color=t["text"], fontsize=10, fontweight="bold")
    ax1.set_title("A. Live TCP Validation of TN-09 Prop. 1 (VirtualAMMPool)", color=t["text"], fontsize=11.0, fontweight="bold", pad=10)
    ax1.set_xlim(-1, 52)
    ax1.set_ylim(0, 29)
    ax1.legend(loc="upper left", frameon=True, facecolor=t["fig_bg"], edgecolor=t["spine"], fontsize=8.4, labelcolor=t["text"])

    # Panel B: 20 Parallel SSE Streams Added Overhead (TTFB & Total)
    _style_ax(ax2, t)
    cats = ["v0.5.1 Baseline\n(Unpooled + PyECC)", "v0.5.2-a\n(+HTTP Keep-Alive)", "v0.5.2 Full\n(+Keep-Alive + C ECC)"]
    ttfb_vals = [b3["added_ttfb_p50_ms"], p3["added_ttfb_p50_ms"], c3["added_ttfb_p50_ms"]]
    tot_vals = [b3["added_total_p50_ms"], p3["added_total_p50_ms"], c3["added_total_p50_ms"]]
    x2 = np.arange(len(cats))
    w = 0.35
    b_t = ax2.bar(x2 - w / 2, ttfb_vals, w, color=t["v052_sql"], label="Added SSE TTFB Overhead (p50 ms)")
    b_tot = ax2.bar(x2 + w / 2, tot_vals, w, color=t["v052_mem"], label="Added Full Stream Overhead (p50 ms)")

    for bar, v in zip(b_t, ttfb_vals, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"+{v:.1f} ms", ha="center", va="bottom", fontsize=8.8, color=t["v052_sql"], fontweight="bold")
    for bar, v in zip(b_tot, tot_vals, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 3.0, f"+{v:.1f} ms", ha="center", va="bottom", fontsize=8.8, color=t["v052_mem"], fontweight="bold")

    ax2.annotate(
        "5.8x lower TTFB\n20/20 signed trailers\n0 leaked AMM slots",
        xy=(2 - w / 2, ttfb_vals[2] + 13.0),
        xytext=(1.32, 118),
        color=t["v052_mem"],
        fontsize=8.6,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": t["v052_mem"], "lw": 1.3},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("Added Overhead vs. Direct SSE (p50 ms)", color=t["text"], fontsize=10, fontweight="bold")
    ax2.set_title("B. 20 Concurrent Live SSE Streams (5 Chunks + Signed Trailer)", color=t["text"], fontsize=11.0, fontweight="bold", pad=10)
    ax2.set_ylim(0, 185)
    ax2.legend(loc="upper right", frameon=True, facecolor=t["fig_bg"], edgecolor=t["spine"], fontsize=8.4, labelcolor=t["text"])

    plt.tight_layout()
    out = HERE / f"sidecar-amm-littles-law-live-{theme}.{t['ext']}"
    fig.savefig(out, facecolor=t["fig_bg"], dpi=220)
    if theme == "dark":
        fig.savefig(WEB_ASSETS / f"sidecar-amm-littles-law-live-dark.png", facecolor=t["fig_bg"], dpi=220)
    plt.close(fig)


def main() -> None:
    data = json.loads(RES_PATH.read_text())
    for theme in ("dark", "light"):
        fig1_throughput_latency(data, theme)
        fig2_crypto_attribution(data, theme)
        fig3_amm_and_sse_live(data, theme)
    print("Generated all 6 TN-10 dark PNG + light PDF figures.")


if __name__ == "__main__":
    main()
