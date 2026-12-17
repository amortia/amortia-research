import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
BENCH_DIR = Path(os.environ.get("AMORTIA_DATA_DIR", str(REPO_ROOT / "benchmarks" / "tn03_llm_retry_storm")))
WEB_ASSETS = Path(os.environ.get("AMORTIA_SITE_ASSETS", str(REPO_ROOT.parent / "amortia" / "site" / "research" / "assets")))
SCRATCH = HERE

axis4 = json.loads((BENCH_DIR / "axis4_vllm_results.json").read_text())
stab = json.loads((BENCH_DIR / "stability_results.json").read_text())

models = axis4["models"]
labels = [m["short_label"] for m in models]
params = np.array([m["param_billions"] for m in models], dtype=float)
families = [m["model_family"] for m in models]
overheads = np.array([m["experiment_a_routing"]["mean_overhead_vs_llm_pct"] for m in models], dtype=float)
cuts = np.array([m["experiment_b_retry_storm"]["spend_reduction_factor"] for m in models], dtype=float)
tok_sav = np.array([m["experiment_b_retry_storm"]["llm_tokens_saved_pct"] for m in models], dtype=float)


def build_llm_figure(dark: bool, out_path: Path):
    if dark:
        bg = "#070B16"
        panel_bg = "#0F172A"
        fg = "#F8FAFC"
        muted = "#94A3B8"
        grid = "#1E293B"
        leg_bg = "#0B1120"
        fam_colors = {
            "Qwen2.5": "#38BDF8",
            "Llama-3.2": "#A78BFA",
            "Phi-3.5": "#F59E0B",
            "Mistral": "#FB7185",
        }
        fit_c = "#10B981"
        bar_c = "#0052FF"
        bar_hi = "#10B981"
        thresh_c = "#10B981"
    else:
        bg = "#FFFFFF"
        panel_bg = "#F8FAFC"
        fg = "#0F172A"
        muted = "#475569"
        grid = "#E2E8F0"
        leg_bg = "#FFFFFF"
        fam_colors = {
            "Qwen2.5": "#0052FF",
            "Llama-3.2": "#7C3AED",
            "Phi-3.5": "#D97706",
            "Mistral": "#E11D48",
        }
        fit_c = "#059669"
        bar_c = "#0052FF"
        bar_hi = "#059669"
        thresh_c = "#059669"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": grid,
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor(bg)

    # --- Panel A: Power-Law Sidecar Overhead Decay ---
    ax1.set_facecolor(panel_bg)
    x_fit = np.linspace(1.3, 16.5, 200)
    y_fit = 21.001 * (x_fit ** -1.246)
    ax1.plot(x_fit, y_fit, linestyle="--", linewidth=2.0, color=fit_c, label=r"Power-law fit: $21.0 \cdot N^{-1.25}\%$ ($R^2=0.917$)", zorder=3)
    ax1.axhline(1.0, color=thresh_c, linestyle=":", linewidth=1.3, alpha=0.85, label="Sub-1% overhead threshold", zorder=2)

    seen_fams = set()
    # Custom label offsets to guarantee zero overlap
    offsets = {
        "Qwen2.5-1.5B": (10, -2),
        "Qwen2.5-3B": (-66, -16),
        "Llama-3.2-3B": (10, 4),
        "Phi-3.5-mini": (10, 0),
        "Mistral-7B": (10, 12),
        "Qwen2.5-7B": (-66, -24),
        "Qwen2.5-14B": (-74, 28),
    }
    for lbl, p, ovh, fam in zip(labels, params, overheads, families):
        c = fam_colors[fam]
        ax1.scatter(
            p, ovh, s=78, color=c, edgecolor=fg if dark else "#FFFFFF", linewidth=1.1,
            label=fam if fam not in seen_fams else None, zorder=5
        )
        seen_fams.add(fam)
        dx, dy = offsets[lbl]
        arrow = dict(arrowstyle="->", color=fit_c, lw=1.1) if lbl == "Qwen2.5-14B" else None
        ax1.annotate(
            f"{lbl}\n({ovh:.2f}%)",
            xy=(p, ovh), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.7, fontweight="bold" if lbl == "Qwen2.5-14B" else "normal",
            color=fit_c if lbl == "Qwen2.5-14B" else fg,
            arrowprops=arrow,
            zorder=6,
        )

    ax1.set_title("A. End-to-End Proxy Overhead vs. Model Scale (7 Live LLMs)", fontsize=11.0, fontweight="bold", color=fg, pad=12)
    ax1.set_xlabel("Model Parameter Count N (Billions, 4-bit MLX / vllm-metal)", fontsize=9.6, fontweight="bold", color=fg, labelpad=7)
    ax1.set_ylabel("Amortia Sidecar Overhead (% of LLM Latency)", fontsize=9.6, fontweight="bold", color=fg, labelpad=7)
    ax1.set_xlim(0.8, 16.5)
    ax1.set_ylim(0, 10.8)
    ax1.grid(True, linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax1.tick_params(colors=muted, labelsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    leg1 = ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for t in leg1.get_texts():
        t.set_color(fg)

    # --- Panel B: Horizontal Bar Chart of Retry-Storm Spend Containment ---
    ax2.set_facecolor(panel_bg)
    y_pos = np.arange(len(labels))
    bar_colors = [bar_hi if c >= 30.0 else bar_c for c in cuts]
    bars = ax2.barh(y_pos, cuts, height=0.58, color=bar_colors, alpha=0.92, zorder=3)

    for bar, cut, ts in zip(bars, cuts, tok_sav):
        ax2.text(
            cut + 0.55, bar.get_y() + bar.get_height() / 2,
            f"{cut:.1f}x  ({ts:.1f}% tokens saved)",
            va="center", ha="left", fontsize=8.4, fontweight="bold",
            color=bar_hi if cut >= 30.0 else fg, zorder=5
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.0, fontweight="bold", color=fg)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 48.0)
    ax2.set_title("B. Runaway LLM Retry-Storm Containment (Spend & Token Cut)", fontsize=11.0, fontweight="bold", color=fg, pad=12)
    ax2.set_xlabel("Spend Reduction Factor vs. Unprotected Loop (x) · 14/14 Halted", fontsize=9.6, fontweight="bold", color=fg, labelpad=7)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax2.tick_params(colors=muted, labelsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def build_stability_figure(dark: bool, out_path: Path):
    if dark:
        bg = "#070B16"
        panel_bg = "#0F172A"
        fg = "#F8FAFC"
        muted = "#94A3B8"
        grid = "#1E293B"
        leg_bg = "#0B1120"
        c_mono = "#10B981"
        c_damp = "#38BDF8"
        c_cyc = "#FB7185"
    else:
        bg = "#FFFFFF"
        panel_bg = "#F8FAFC"
        fg = "#0F172A"
        muted = "#475569"
        grid = "#E2E8F0"
        leg_bg = "#FFFFFF"
        c_mono = "#059669"
        c_damp = "#0052FF"
        c_cyc = "#E11D48"

    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=220)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(panel_bg)

    t = np.arange(30)
    mono = stab["regimes"]["monotone"]["prices"][:30]
    damp = stab["regimes"]["damped"]["prices"][:30]
    cyc = stab["regimes"]["limit_cycle"]["prices"][:30]

    ax.axhline(stab["p_star"], color=muted, linestyle=":", linewidth=1.2, label=r"Market-clearing equilibrium $p^* = 0.050$", zorder=2)
    ax.plot(t, mono, color=c_mono, linewidth=2.2, marker="o", markersize=3.5, label=r"Monotone stable ($\delta=0.08, \eta=8 \Rightarrow \delta\eta=0.64 < 1$)", zorder=4)
    ax.plot(t, damp, color=c_damp, linewidth=2.0, linestyle="--", marker="s", markersize=3.2, label=r"Damped oscillatory ($\delta=0.20, \eta=8 \Rightarrow \delta\eta=1.60 < 2$)", zorder=4)
    ax.plot(t, cyc, color=c_cyc, linewidth=1.9, marker="^", markersize=3.8, label=r"Unstable period-2 limit cycle ($\delta=0.30, \eta=8 \Rightarrow \delta\eta=2.40 > 2$)", zorder=3)

    ax.set_title(r"EIP-1559 Dynamic Pricing Stability Regimes ($\delta\eta < 2$ Contraction Boundary)", fontsize=11.0, fontweight="bold", color=fg, pad=11)
    ax.set_xlabel("Controller Epoch t", fontsize=9.6, fontweight="bold", color=fg, labelpad=6)
    ax.set_ylabel("Quoted Unit Price p(t)", fontsize=9.6, fontweight="bold", color=fg, labelpad=6)
    ax.set_xlim(0, 29)
    ax.set_ylim(0.0435, 0.0695)
    ax.grid(True, linestyle="--", alpha=0.55, color=grid, zorder=1)
    ax.tick_params(colors=muted, labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    leg = ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor=leg_bg, edgecolor=grid)
    for txt in leg.get_texts():
        txt.set_color(fg)

    plt.tight_layout(pad=1.2)
    fig.savefig(out_path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


build_llm_figure(dark=True, out_path=WEB_ASSETS / "llm-retry-storm-dark.png")
build_llm_figure(dark=False, out_path=SCRATCH / "llm-retry-storm-light.pdf")
build_stability_figure(dark=True, out_path=WEB_ASSETS / "eip1559-stability-dark.png")
build_stability_figure(dark=False, out_path=SCRATCH / "eip1559-stability-light.pdf")
