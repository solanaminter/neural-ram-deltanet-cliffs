"""Generate 5 publication-quality figures (PNG 300 DPI + SVG) from real GPU results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Editorial scientific typography & styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#E2E8F0",
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
})

COLORS = {
    "deltanet_32": "#60A5FA",
    "deltanet_64": "#2563EB",
    "deltanet_128": "#1E3A8A",
    "gla": "#EA580C",
    "kvcache": "#059669",
    "cliff": "#DC2626",
    "ortho": "#7C3AED",
    "corr": "#D97706",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    png_path = FIGURES_DIR / f"{name}.png"
    svg_path = FIGURES_DIR / f"{name}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path} and {svg_path}")


def make_fig1_phase_transition(exp_a: dict, exp_b: dict) -> None:
    df_a = pd.DataFrame(exp_a["summary"])
    df_b = pd.DataFrame(exp_b["summary"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left panel: Exp A exact recall vs rho across d in {32, 64, 128}
    ax1.axvspan(0.625, 0.71, color=COLORS["cliff"], alpha=0.10, label=r"Critical Cliff Zone ($\rho_c \approx 0.63 - 0.71$)")
    for d, col, mk in [(32, COLORS["deltanet_32"], "o"), (64, COLORS["deltanet_64"], "s"), (128, COLORS["deltanet_128"], "^")]:
        sub = df_a[(df_a["arch"] == "deltanet") & (df_a["d"] == d)].sort_values("rho")
        fit = exp_a["phase_fits"][f"deltanet_d{d}"]
        ax1.plot(sub["rho"], sub["recall_mean"] * 100, marker=mk, lw=2.2, ms=5.5, color=col,
                 label=f"Gated DeltaNet d={d} ($\\rho_c$={fit['rho_c']:.2f})")
        ax1.fill_between(
            sub["rho"],
            np.clip((sub["recall_mean"] - sub["recall_std"]) * 100, 0, 100),
            np.clip((sub["recall_mean"] + sub["recall_std"]) * 100, 0, 100),
            color=col, alpha=0.14,
        )

    sub_kv = df_a[(df_a["arch"] == "kvcache") & (df_a["d"] == 64)].sort_values("rho")
    ax1.plot(sub_kv["rho"], sub_kv["recall_mean"] * 100, marker="D", lw=2.4, ms=5, ls="--",
             color=COLORS["kvcache"], label="Softmax KV-Cache (d=32..128)")

    sub_gla = df_a[(df_a["arch"] == "gla") & (df_a["d"] == 64)].sort_values("rho")
    ax1.plot(sub_gla["rho"], sub_gla["recall_mean"] * 100, marker="x", lw=2.0, ms=6, ls=":",
             color=COLORS["gla"], label="GLA / Mamba SSM (d=64)")
    ax1.fill_between(
        sub_gla["rho"],
        np.clip((sub_gla["recall_mean"] - sub_gla["recall_std"]) * 100, 0, 100),
        np.clip((sub_gla["recall_mean"] + sub_gla["recall_std"]) * 100, 0, 100),
        color=COLORS["gla"], alpha=0.12,
    )

    ax1.set_title("A. Exact 8-Bit Register Recall vs. Load Ratio (L=512)")
    ax1.set_xlabel(r"Register Load Ratio $\rho = N_{\mathrm{regs}} / d$")
    ax1.set_ylabel("Exact Register Recall (%)")
    ax1.set_xlim(0.1, 1.28)
    ax1.set_ylim(-2, 106)
    ax1.legend(loc="lower left", fontsize=8.3)

    # Right panel: Exp B end-to-end trained PyTorch models (d=32 and d=64)
    ax2.axvspan(0.625, 0.85, color=COLORS["cliff"], alpha=0.09, label="Trained Model Drop Zone")
    for arch, d, col, ls, mk, lbl in [
        ("kvcache", 32, COLORS["kvcache"], "--", "D", "Softmax KV-Cache (d=32, 39.6k params)"),
        ("deltanet", 64, COLORS["deltanet_64"], "-", "s", "Gated DeltaNet (d=64, 112.2k params)"),
        ("deltanet", 32, COLORS["deltanet_32"], "-", "o", "Gated DeltaNet (d=32, 39.7k params)"),
        ("gla", 64, COLORS["gla"], ":", "^", "GLA / Mamba SSM (d=64, 112.2k params)"),
    ]:
        sub = df_b[(df_b["arch"] == arch) & (df_b["d"] == d)].sort_values("rho")
        ax2.plot(sub["rho"], sub["accuracy_mean"] * 100, marker=mk, lw=2.2, ms=5.5, ls=ls, color=col, label=lbl)
        ax2.fill_between(
            sub["rho"],
            np.clip((sub["accuracy_mean"] - sub["accuracy_std"]) * 100, 0, 100),
            np.clip((sub["accuracy_mean"] + sub["accuracy_std"]) * 100, 0, 100),
            color=col, alpha=0.14,
        )

    ax2.set_title("B. End-to-End Trained PyTorch Models (3 Seeds)")
    ax2.set_xlabel(r"Register Load Ratio $\rho = N_{\mathrm{regs}} / d$")
    ax2.set_ylabel("Held-Out Bytecode Query Accuracy (%)")
    ax2.set_xlim(0.22, 1.28)
    ax2.set_ylim(15, 98)
    ax2.legend(loc="lower left", fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, "fig1_phase_transition")


def make_fig2_spectral_topography(exp_a: dict) -> None:
    df_a = pd.DataFrame(exp_a["summary"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Full singular-value spectrum of S_t at d=64 across rho
    sub64 = df_a[(df_a["arch"] == "deltanet") & (df_a["d"] == 64)]
    rhos_show = [0.125, 0.375, 0.625, 0.875, 1.25]
    cmap = plt.cm.viridis(np.linspace(0.15, 0.92, len(rhos_show)))
    for rho, col in zip(rhos_show, cmap):
        row = sub64[np.isclose(sub64["rho"], rho)].iloc[0]
        sv = np.array(row["svd_mean"])
        ax1.plot(np.arange(1, len(sv) + 1), sv, lw=2.2, color=col,
                 label=f"$\\rho={rho:.3f}$ ($N={int(row['num_regs'])}$)")

    ax1.set_title(r"A. Singular-Value Spectrum $\sigma_i(S_t)$ of Gated DeltaNet ($d=64$)")
    ax1.set_xlabel("Singular Value Index $i$")
    ax1.set_ylabel(r"Singular Value $\sigma_i$")
    ax1.set_xlim(1, 32)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right: Normalized effective rank & spectral entropy vs rho
    for d, col, mk in [(32, COLORS["deltanet_32"], "o"), (64, COLORS["deltanet_64"], "s"), (128, COLORS["deltanet_128"], "^")]:
        sub = df_a[(df_a["arch"] == "deltanet") & (df_a["d"] == d)].sort_values("rho")
        ax2.plot(sub["rho"], sub["spec_entropy_mean"], marker=mk, lw=2.2, ms=5, color=col,
                 label=f"DeltaNet d={d} Entropy (bits)")
    sub_gla64 = df_a[(df_a["arch"] == "gla") & (df_a["d"] == 64)].sort_values("rho")
    ax2.plot(sub_gla64["rho"], sub_gla64["spec_entropy_mean"], marker="x", lw=2.0, ms=6, ls=":",
             color=COLORS["gla"], label="GLA/Mamba d=64 Entropy (bits)")

    ax2.axvline(0.632, color=COLORS["cliff"], ls="--", lw=1.5, alpha=0.8, label=r"Cliff $\rho_c$ (d=64)")
    ax2.set_title(r"B. Spectral Entropy $H_{\mathrm{spec}}(S_t)$ Saturation Across Load")
    ax2.set_xlabel(r"Register Load Ratio $\rho = N_{\mathrm{regs}} / d$")
    ax2.set_ylabel("Spectral Entropy (bits)")
    ax2.set_xlim(0.1, 1.28)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig2_spectral_topography")


def make_fig3_shannon_capacity(exp_a: dict, exp_c: dict) -> None:
    df_a = pd.DataFrame(exp_a["summary"])
    df_al = pd.DataFrame(exp_c["alpha_ablation"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Effective Shannon bits per state-matrix parameter vs rho
    for d, col, mk in [(32, COLORS["deltanet_32"], "o"), (64, COLORS["deltanet_64"], "s"), (128, COLORS["deltanet_128"], "^")]:
        sub = df_a[(df_a["arch"] == "deltanet") & (df_a["d"] == d)].sort_values("rho")
        ax1.plot(sub["rho"], sub["shannon_bpp_mean"], marker=mk, lw=2.2, ms=5, color=col,
                 label=f"Gated DeltaNet d={d}")
        ax1.fill_between(
            sub["rho"],
            np.clip(sub["shannon_bpp_mean"] - sub["shannon_bpp_std"], 0, None),
            sub["shannon_bpp_mean"] + sub["shannon_bpp_std"],
            color=col, alpha=0.14,
        )

    sub_gla = df_a[(df_a["arch"] == "gla") & (df_a["d"] == 64)].sort_values("rho")
    ax1.plot(sub_gla["rho"], sub_gla["shannon_bpp_mean"], marker="x", lw=2.0, ls=":", color=COLORS["gla"],
             label="GLA / Mamba SSM (d=64)")

    sub_kv = df_a[(df_a["arch"] == "kvcache") & (df_a["d"] == 64)].sort_values("rho")
    ax1.plot(sub_kv["rho"], sub_kv["shannon_bpp_mean"], marker="D", lw=2.2, ls="--", ms=4.5, color=COLORS["kvcache"],
             label="Softmax KV-Cache (d=64, L=512)")

    ax1.set_title("A. Effective Shannon Capacity per State Parameter")
    ax1.set_xlabel(r"Register Load Ratio $\rho = N_{\mathrm{regs}} / d$")
    ax1.set_ylabel("Shannon Information (bits / float param)")
    ax1.set_xlim(0.1, 1.28)
    ax1.legend(loc="upper left", fontsize=8.4)

    # Right: Forgetting gate alpha ablation (d=64)
    cfgs = ["alpha=1.000", "alpha=0.999", "adaptive", "alpha=0.990", "alpha=0.980", "alpha=0.950"]
    palette = ["#1E3A8A", "#2563EB", "#7C3AED", "#0EA5E9", "#F59E0B", "#DC2626"]
    for cfg, col in zip(cfgs, palette):
        sub = df_al[df_al["config"] == cfg].sort_values("rho")
        lw = 2.6 if cfg in ("alpha=0.999", "adaptive") else 1.8
        ls = "--" if cfg == "adaptive" else "-"
        ax2.plot(sub["rho"], sub["recall_mean"] * 100, marker="o", ms=4.5, lw=lw, ls=ls, color=col, label=cfg)

    ax2.set_title(r"B. Forgetting-Gate $\alpha$ Dynamics & Retention Trade-off ($d=64$)")
    ax2.set_xlabel(r"Register Load Ratio $\rho = N_{\mathrm{regs}} / d$")
    ax2.set_ylabel("Exact Register Recall (%)")
    ax2.set_xlim(0.22, 1.03)
    ax2.set_ylim(0, 88)
    ax2.legend(loc="upper right", fontsize=8.4)

    fig.tight_layout()
    save_fig(fig, "fig3_shannon_capacity")


def make_fig4_bitflip_bursts_pointer(exp_a: dict) -> None:
    df_a = pd.DataFrame(exp_a["summary"])
    sub_dn = df_a[(df_a["arch"] == "deltanet") & (df_a["d"] == 64)].sort_values("rho")
    sub_gla = df_a[(df_a["arch"] == "gla") & (df_a["d"] == 64)].sort_values("rho")
    sub_kv = df_a[(df_a["arch"] == "kvcache") & (df_a["d"] == 64)].sort_values("rho")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Bit-flip burst size vs rho
    ax1.plot(sub_dn["rho"], sub_dn["mean_burst_bits"], marker="s", lw=2.3, color=COLORS["deltanet_64"],
             label="DeltaNet Mean Burst (bits / collision)")
    ax1.plot(sub_dn["rho"], sub_dn["max_burst_bits"], marker="^", lw=2.0, ls="--", color=COLORS["cliff"],
             label="DeltaNet Peak Burst (max bits / step)")
    ax1.plot(sub_gla["rho"], sub_gla["mean_burst_bits"], marker="x", lw=2.0, ls=":", color=COLORS["gla"],
             label="GLA / Mamba Mean Burst")
    ax1.plot(sub_kv["rho"], sub_kv["mean_burst_bits"], marker="D", lw=2.0, ls="-.", color=COLORS["kvcache"],
             label="Softmax KV-Cache (0 bursts)")

    ax1.axvline(0.632, color=COLORS["cliff"], ls="--", lw=1.3, alpha=0.7)
    ax1.annotate("16.5x burst surge\nby $\\rho=0.75$", xy=(0.75, 23.26), xytext=(0.45, 55),
                 arrowprops=dict(arrowstyle="->", color=COLORS["cliff"], lw=1.3),
                 fontsize=8.8, fontweight="bold", color=COLORS["cliff"])

    ax1.set_title("A. Associative Bit-Flip Error Bursts per Write ($d=64$)")
    ax1.set_xlabel(r"Register Load Ratio $\rho = N_{\mathrm{regs}} / d$")
    ax1.set_ylabel("Newly Flipped Bits per Collision Event")
    ax1.set_xlim(0.1, 1.28)
    ax1.legend(loc="upper left", fontsize=8.3)

    # Right: Multi-hop pointer chasing (1-hop, 2-hop, 3-hop)
    ax2.plot(sub_dn["rho"], sub_dn["ptr_hop1_mean"] * 100, marker="o", lw=2.2, color="#3B82F6", label="DeltaNet 1-Hop DEREF")
    ax2.plot(sub_dn["rho"], sub_dn["ptr_hop2_mean"] * 100, marker="s", lw=2.2, color="#7C3AED", label="DeltaNet 2-Hop DEREF")
    ax2.plot(sub_dn["rho"], sub_dn["ptr_hop3_mean"] * 100, marker="^", lw=2.4, color=COLORS["cliff"], label="DeltaNet 3-Hop DEREF")
    ax2.plot(sub_kv["rho"], sub_kv["ptr_hop3_mean"] * 100, marker="D", lw=2.2, ls="--", color=COLORS["kvcache"], label="KV-Cache 1–3 Hop DEREF")

    ax2.set_title("B. Multi-Hop Pointer-Chasing Cascade Collapse ($d=64$)")
    ax2.set_xlabel(r"Register Load Ratio $\rho = N_{\mathrm{regs}} / d$")
    ax2.set_ylabel("Exact Dereference Accuracy (%)")
    ax2.set_xlim(0.1, 1.28)
    ax2.set_ylim(-4, 106)
    ax2.legend(loc="upper right", fontsize=8.4)

    fig.tight_layout()
    save_fig(fig, "fig4_bitflip_bursts_pointer")


def make_fig5_ablations(exp_c: dict) -> None:
    df_key = pd.DataFrame(exp_c["key_ablation"])
    df_len = pd.DataFrame(exp_c["length_ablation"])
    df_beta = pd.DataFrame(exp_c["beta_ablation"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel 1: Key geometry ablation
    for geom, col, mk, lbl in [
        ("orthonormal", COLORS["ortho"], "D", "Orthonormal Keys (QR)"),
        ("isotropic", COLORS["deltanet_64"], "s", "Isotropic Random Keys"),
        ("correlated", COLORS["corr"], "^", "Correlated Keys ($\\rho_k=0.25$)"),
    ]:
        sub = df_key[df_key["key_geometry"] == geom].sort_values("rho")
        ax1.plot(sub["rho"], sub["recall_mean"] * 100, marker=mk, lw=2.3, ms=5.5, color=col, label=lbl)
        ax1.fill_between(
            sub["rho"],
            np.clip((sub["recall_mean"] - sub["recall_std"]) * 100, 0, 100),
            np.clip((sub["recall_mean"] + sub["recall_std"]) * 100, 0, 100),
            color=col, alpha=0.14,
        )
    ax1.axvline(1.0, color="#64748B", ls="--", lw=1.2)
    ax1.set_title("A. Key Geometry Ablation ($d=64$)")
    ax1.set_xlabel(r"Register Load Ratio $\rho = N/d$")
    ax1.set_ylabel("Exact Register Recall (%)")
    ax1.set_ylim(-2, 106)
    ax1.legend(loc="lower left", fontsize=8.0)

    # Panel 2: Program length / overwrite depth scaling at rho=0.625
    for arch, col, mk, lbl in [
        ("kvcache", COLORS["kvcache"], "D", "Softmax KV-Cache"),
        ("deltanet", COLORS["deltanet_64"], "s", "Gated DeltaNet"),
        ("gla", COLORS["gla"], "x", "GLA / Mamba SSM"),
    ]:
        sub = df_len[df_len["arch"] == arch].sort_values("length")
        ax2.plot(sub["length"], sub["recall_mean"] * 100, marker=mk, lw=2.3, ms=5.5, color=col, label=lbl)
        ax2.fill_between(
            sub["length"],
            np.clip((sub["recall_mean"] - sub["recall_std"]) * 100, 0, 100),
            np.clip((sub["recall_mean"] + sub["recall_std"]) * 100, 0, 100),
            color=col, alpha=0.14,
        )
    ax2.set_title(r"B. Program Length Scaling ($\rho=0.625$)")
    ax2.set_xlabel("Program Length $L$ (instructions)")
    ax2.set_ylabel("Exact Register Recall (%)")
    ax2.set_xticks([64, 128, 256, 512])
    ax2.set_ylim(-2, 106)
    ax2.legend(loc="center right", fontsize=8.2)

    # Panel 3: Kaczmarz write step-size beta ablation (dual axis)
    sub_b = df_beta.sort_values("beta")
    l1 = ax3.plot(sub_b["beta"], sub_b["recall_mean"] * 100, marker="s", lw=2.3, color=COLORS["deltanet_64"], label="Exact Recall (%)")
    ax3.fill_between(
        sub_b["beta"],
        np.clip((sub_b["recall_mean"] - sub_b["recall_std"]) * 100, 0, 100),
        np.clip((sub_b["recall_mean"] + sub_b["recall_std"]) * 100, 0, 100),
        color=COLORS["deltanet_64"], alpha=0.15,
    )
    ax3.set_title(r"C. Write Step-Size $\beta$ Stability ($\rho=0.75$)")
    ax3.set_xlabel(r"Delta-Rule Step Size $\beta$")
    ax3.set_ylabel("Exact Register Recall (%)", color=COLORS["deltanet_64"])
    ax3.set_ylim(0, 60)

    ax3b = ax3.twinx()
    ax3b.spines["top"].set_visible(False)
    l2 = ax3b.plot(sub_b["beta"], sub_b["frobenius_norm"], marker="^", lw=2.1, ls="--", color=COLORS["cliff"], label=r"$\|S_t\|_F$ Norm")
    ax3b.set_ylabel(r"State Frobenius Norm $\|S_t\|_F$", color=COLORS["cliff"])
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc="upper left", fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig5_ablations")


def main() -> None:
    exp_a = json.loads((RESULTS_DIR / "exp_a_phase_transition.json").read_text())
    exp_b = json.loads((RESULTS_DIR / "exp_b_trained_models.json").read_text())
    exp_c = json.loads((RESULTS_DIR / "exp_c_ablations.json").read_text())

    make_fig1_phase_transition(exp_a, exp_b)
    make_fig2_spectral_topography(exp_a)
    make_fig3_shannon_capacity(exp_a, exp_c)
    make_fig4_bitflip_bursts_pointer(exp_a)
    make_fig5_ablations(exp_c)
    print("All 5 publication figures generated in PNG + SVG!")


if __name__ == "__main__":
    main()
