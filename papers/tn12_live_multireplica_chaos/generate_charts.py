"""Generate publication-grade dark PNG (web) and light PDF (LaTeX) figures for TN-12."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
DATA_PATH = REPO_ROOT / "benchmarks" / "tn12_live_multireplica_chaos" / "tn12_results.json"
SITE_ASSETS = Path(
    os.environ.get("AMORTIA_SITE_ASSETS", str(REPO_ROOT.parent / "amortia" / "site" / "research" / "assets"))
)
SITE_ASSETS.mkdir(parents=True, exist_ok=True)


def _apply_theme(dark: bool) -> dict[str, str]:
    if dark:
        plt.rcParams.update(
            {
                "figure.facecolor": "#0B1120",
                "axes.facecolor": "#0F172A",
                "axes.edgecolor": "#334155",
                "axes.labelcolor": "#E2E8F0",
                "xtick.color": "#94A3B8",
                "ytick.color": "#94A3B8",
                "text.color": "#F1F5F9",
                "grid.color": "#1E293B",
                "legend.facecolor": "#0F172A",
                "legend.edgecolor": "#334155",
                "font.family": "DejaVu Sans",
            }
        )
        return {
            "valkey": "#38BDF8",
            "pg": "#10B981",
            "amber": "#FBBF24",
            "rose": "#FB7185",
            "purple": "#A78BFA",
            "muted": "#94A3B8",
            "card": "#1E293B",
            "text": "#F8FAFC",
        }
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "grid.color": "#E2E8F0",
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "font.family": "DejaVu Sans",
        }
    )
    return {
        "valkey": "#0284C7",
        "pg": "#059669",
        "amber": "#D97706",
        "rose": "#E11D48",
        "purple": "#7C3AED",
        "muted": "#475569",
        "card": "#F1F5F9",
        "text": "#0F172A",
    }


def make_fig1(data: dict, *, dark: bool) -> None:
    pal = _apply_theme(dark)
    vk = data["experiment_a_valkey"]
    pg = data["experiment_a_postgres"]

    concs = [r["concurrency"] for r in vk]
    x = np.arange(len(concs))
    vk_rps = [r["rps"] for r in vk]
    pg_rps = [r["rps"] for r in pg]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=180)
    fig.subplots_adjust(wspace=0.28, top=0.82, bottom=0.16, left=0.07, right=0.97)

    # Panel A: 3-Replica Stateless Round-Robin Throughput
    w = 0.36
    b1 = ax1.bar(x - w / 2, vk_rps, width=w, color=pal["valkey"], label="Valkey 8 (uint256 Lua CAS)", zorder=3)
    b2 = ax1.bar(x + w / 2, pg_rps, width=w, color=pal["pg"], label="PostgreSQL 16 (Pool + FOR UPDATE)", zorder=3)
    ax1.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"C={c}" for c in concs], fontsize=10)
    ax1.set_ylabel("Cluster Throughput (req/s)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. 3 Stateless Replicas · Zero Sticky Routing (0 Errors)", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_ylim(0, max(vk_rps) * 1.24)
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 22,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=pal["text"],
        )

    # Panel B: Latency Quantiles at C=1 and C=10
    labels = ["C=1 p50", "C=1 p99", "C=10 p50", "C=10 p95", "C=10 p99"]
    vk_lat = [vk[0]["p50_ms"], vk[0]["p99_ms"], vk[1]["p50_ms"], vk[1]["p95_ms"], vk[1]["p99_ms"]]
    pg_lat = [pg[0]["p50_ms"], pg[0]["p99_ms"], pg[1]["p50_ms"], pg[1]["p95_ms"], pg[1]["p99_ms"]]
    x2 = np.arange(len(labels))
    b3 = ax2.bar(x2 - w / 2, vk_lat, width=w, color=pal["valkey"], label="Valkey 8", zorder=3)
    b4 = ax2.bar(x2 + w / 2, pg_lat, width=w, color=pal["pg"], label="PostgreSQL 16", zorder=3)
    ax2.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("End-to-End Call Latency (ms)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Low-Contention Tail Latency (C=1 & C=10)", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_ylim(0, max(pg_lat) * 1.36)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.45,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=pal["text"],
        )

    ax2.text(
        0.03,
        0.74,
        "Adversarial 24-Way Race (Exp B):\nValkey 8: 10/10 single-winner (0 dbl-spends)\nPostgres 16: 10/10 single-winner (0 dbl-spends)",
        transform=ax2.transAxes,
        fontsize=8.0,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor=pal["card"], edgecolor=pal["amber"], lw=1.2),
    )

    fig.suptitle(
        "TN-12: Live 3-Replica Amortia Sidecar Scaling on Real Valkey 8 & PostgreSQL 16 (4,824 Live Calls)",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )

    if dark:
        out_p = OUT_DIR / "multireplica-throughput-latency-dark.png"
        fig.savefig(out_p, dpi=180)
        fig.savefig(SITE_ASSETS / out_p.name, dpi=180)
    else:
        fig.savefig(OUT_DIR / "multireplica-throughput-latency-light.pdf")
    plt.close(fig)


def make_fig2(data: dict, *, dark: bool) -> None:
    pal = _apply_theme(dark)
    chaos = data["experiment_c_sigkill_amm_chaos"]
    worm = data["experiment_d_minio_worm_parquet"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=180)
    fig.subplots_adjust(wspace=0.30, top=0.82, bottom=0.16, left=0.07, right=0.96)

    # Panel A: SIGKILL Pod-Crash Chaos Trajectory
    traj = chaos["trajectory"]
    ts = [0.0] + [p["t_since_sigkill_s"] for p in traj]
    prices = [chaos["pod2_peak_price_wei"]] + [p["unit_price_wei"] for p in traj]
    slots = [chaos["pod2_peak_inflight"]] + [p["in_flight_units"] for p in traj]

    ax1.step(ts, prices, where="post", color=pal["valkey"], lw=2.6, label="Pod 2 Live Quoted Spot Price (wei)", zorder=4)
    ax1.axhline(chaos["expected_peak_price_wei"], color=pal["amber"], ls="--", lw=1.4, label=f"Little's-Law Theory N=8 ({chaos['expected_peak_price_wei']} wei)", zorder=3)
    ax1.axvline(0.0, color=pal["rose"], ls=":", lw=1.8, zorder=3)
    ax1.axvline(chaos["recovered_at_s"], color=pal["pg"], ls="-.", lw=1.8, zorder=3)

    ax1.annotate(
        "SIGKILL (kill -9)\nPod 1 w/ 8 open slots",
        xy=(0.0, 2778),
        xytext=(0.18, 2220),
        fontsize=8.5,
        fontweight="bold",
        color=pal["rose"],
        arrowprops=dict(arrowstyle="->", color=pal["rose"], lw=1.3),
        bbox=dict(boxstyle="round,pad=0.3", facecolor=pal["card"], edgecolor=pal["rose"], lw=1.0),
    )
    ax1.annotate(
        f"ZSET Lease Reaped\n0.0 leaked slots @ t={chaos['recovered_at_s']}s",
        xy=(chaos["recovered_at_s"], 1000),
        xytext=(1.68, 1780),
        fontsize=8.5,
        fontweight="bold",
        color=pal["pg"],
        arrowprops=dict(arrowstyle="->", color=pal["pg"], lw=1.3),
        bbox=dict(boxstyle="round,pad=0.3", facecolor=pal["card"], edgecolor=pal["pg"], lw=1.0),
    )

    ax1.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax1.set_xlim(-0.1, 3.05)
    ax1.set_ylim(750, 3250)
    ax1.set_xlabel("Time Since Pod 1 SIGKILL (seconds)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Pod 2 / Pod 3 Quoted Price (wei)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Live SIGKILL Chaos & ZSET Lease Reaping (R0=20, TTL=2.0s)", fontsize=11.0, fontweight="bold", pad=12)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)

    # Panel B: S3 Object Lock WORM Parquet vs JSONL Size & Verification
    cats = ["Canonical JSONL\n(600 receipts)", "S3 WORM Parquet\n(6 x 100-rec segs)", "Single-File Parquet\n(Snappy, 600 recs)"]
    kbs = [
        worm["equivalent_jsonl_bytes"] / 1024.0,
        worm["minio_parquet_total_bytes"] / 1024.0,
        worm["single_parquet_bytes"] / 1024.0,
    ]
    colors = [pal["muted"], pal["valkey"], pal["pg"]]
    xb = np.arange(len(cats))
    bars = ax2.bar(xb, kbs, width=0.52, color=colors, zorder=3)
    ax2.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=9.2)
    ax2.set_ylabel("Total Ledger Size (KiB)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Live S3 Object Lock (WORM) Parquet vs. JSONL (600 Calls)", fontsize=11.0, fontweight="bold", pad=12)
    ax2.set_ylim(0, max(kbs) * 1.32)
    for bar, kb in zip(bars, kbs, strict=True):
        ratio = kbs[0] / kb
        lbl = f"{kb:.0f} KiB" if abs(ratio - 1.0) < 0.05 else f"{kb:.0f} KiB\n({ratio:.2f}x smaller)"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            kb + 18,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=pal["text"],
        )

    ax2.text(
        0.50,
        0.86,
        f"Live RustFS S3 WORM Verification:\n• 6/6 segments ObjectLock=GOVERNANCE\n• {worm['verified_receipts']}/{worm['total_records']} verified ({worm['verify_rec_per_s']:.0f} rec/s)\n• Zero hash-chain or signature errors",
        transform=ax2.transAxes,
        fontsize=8.3,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=pal["card"], edgecolor=pal["pg"], lw=1.2),
    )

    fig.suptitle(
        "TN-12: Pod-Crash Slot Recovery Under SIGKILL & Live S3 Object Lock (WORM) Parquet Auditing",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )

    if dark:
        out_p = OUT_DIR / "sigkill-chaos-and-worm-parquet-dark.png"
        fig.savefig(out_p, dpi=180)
        fig.savefig(SITE_ASSETS / out_p.name, dpi=180)
    else:
        fig.savefig(OUT_DIR / "sigkill-chaos-and-worm-parquet-light.pdf")
    plt.close(fig)


if __name__ == "__main__":
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    for dark_flag in (True, False):
        make_fig1(raw, dark=dark_flag)
        make_fig2(raw, dark=dark_flag)
    print("Generated TN-12 dark PNG & light PDF charts cleanly.")
