from __future__ import annotations

import argparse
import os
from pathlib import Path

# Use a project-local Matplotlib cache to avoid Colab/shared-home font-cache locks.
os.environ.setdefault('MPLCONFIGDIR', str(Path.cwd() / '.mplconfig'))
(Path.cwd() / '.mplconfig').mkdir(exist_ok=True)

# Make the project package importable when this file is executed by path,
# e.g. `python experiments/train_models.py` from Colab. Without this,
# Python puts `experiments/` on sys.path instead of the project root.
import sys
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from verihyq.utils import ensure_dir, load_yaml


def _save(fig, path: Path):
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make paper-ready figures from VeriHyQ CSV outputs.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    out = Path(cfg.get("output_dir", "outputs"))
    csv_dir = out / "csv"
    fig_dir = ensure_dir(out / "figures")
    latex_dir = ensure_dir(out / "latex")


    va = csv_dir / "verification_anchor_summary.csv"
    if va.exists():
        adf = pd.read_csv(va)
        if {"dataset", "input_tv", "robust_bound", "radius_l2"}.issubset(adf.columns):
            for dataset, g in adf.groupby("dataset"):
                fig, ax = plt.subplots(figsize=(6.2, 5.0))
                for radius, gg in g.groupby("radius_l2"):
                    ax.scatter(gg["input_tv"], gg["robust_bound"], s=28, alpha=0.75, label=f"r={radius}")
                max_v = max(float(g["input_tv"].max()), float(g["robust_bound"].max()), 1e-8)
                ax.plot([0, max_v], [0, max_v], linestyle="--", linewidth=1.0, label="y=x")
                ax.set_xlabel("Empirical robustness TV")
                ax.set_ylabel("Certified robustness upper bound")
                ax.set_title(f"Robustness certificate tightness: {dataset}")
                ax.legend(fontsize=8)
                _save(fig, fig_dir / f"robustness_tightness_scatter_{dataset}.png")

    vt = csv_dir / "verification_target_summary.csv"
    if vt.exists():
        df = pd.read_csv(vt)
        for dataset, g in df.groupby("dataset"):
            fig, ax = plt.subplots(figsize=(7.0, 4.2))
            gg = g.groupby("radius_l2").agg(mean_integrated_tv=("mean_integrated_tv", "mean"), mean_max_isolated_tv=("mean_max_isolated_tv", "mean")).reset_index()
            ax.plot(gg["radius_l2"], gg["mean_integrated_tv"], marker="o", label="Integrated")
            ax.plot(gg["radius_l2"], gg["mean_max_isolated_tv"], marker="s", label="Max isolated")
            ax.set_xlabel("L2 input radius")
            ax.set_ylabel("Mean total variation")
            ax.set_title(f"Integrated vs isolated audit: {dataset}")
            ax.legend()
            _save(fig, fig_dir / f"integrated_vs_isolated_{dataset}.png")
        df.to_latex(latex_dir / "verification_target_summary.tex", index=False, float_format="%.4f")

    cross = csv_dir / "stability_reliability_crossing.csv"
    if cross.exists():
        df = pd.read_csv(cross)
        for dataset, g in df.groupby("dataset"):
            fig, ax = plt.subplots(figsize=(7.0, 4.2))
            for frac, gg in g.groupby("parameter_drift_frac"):
                gg = gg.sort_values("noise_p_dep")
                ax.plot(gg["noise_p_dep"], gg["mean_reliability_tv"], marker="o", label=f"rel, sigma={frac}")
            ax.set_xlabel("Deployment depolarizing p")
            ax.set_ylabel("Mean reliability TV")
            ax.set_title(f"Reliability branch under independent stability grid: {dataset}")
            ax.legend(fontsize=8)
            _save(fig, fig_dir / f"crossing_reliability_{dataset}.png")
        df.to_latex(latex_dir / "stability_reliability_crossing.tex", index=False, float_format="%.4f")

        # Empirical pass/fail heatmap for the logical-independence story.
        cell_to_code = {
            "S=PASS;R=PASS": 0,
            "S=PASS;R=WARN": 1,
            "S=PASS;R=FAIL": 1,
            "S=WARN;R=PASS": 2,
            "S=FAIL;R=PASS": 2,
            "S=WARN;R=WARN": 3,
            "S=WARN;R=FAIL": 3,
            "S=FAIL;R=WARN": 3,
            "S=FAIL;R=FAIL": 3,
        }
        if "empirical_logical_cell" in df.columns:
            for dataset, g in df.groupby("dataset"):
                sigmas = sorted(g["parameter_drift_frac"].unique())
                ps = sorted(g["noise_p_dep"].unique())
                grid = np.full((len(sigmas), len(ps)), np.nan)
                labels = [["" for _ in ps] for _ in sigmas]
                for si, sigma in enumerate(sigmas):
                    for pi, pval in enumerate(ps):
                        row = g[(g["parameter_drift_frac"] == sigma) & (g["noise_p_dep"] == pval)]
                        if not row.empty:
                            lab = str(row.iloc[0]["empirical_logical_cell"])
                            grid[si, pi] = cell_to_code.get(lab, np.nan)
                            labels[si][pi] = lab.replace(";", "\n")
                fig, ax = plt.subplots(figsize=(max(6.0, 0.8 * len(ps)), max(4.0, 0.55 * len(sigmas))))
                im = ax.imshow(grid, aspect="auto")
                ax.set_xticks(range(len(ps)))
                ax.set_xticklabels([str(p) for p in ps], rotation=45, ha="right")
                ax.set_yticks(range(len(sigmas)))
                ax.set_yticklabels([str(sigma) for sigma in sigmas])
                for si in range(len(sigmas)):
                    for pi in range(len(ps)):
                        ax.text(pi, si, labels[si][pi], ha="center", va="center", fontsize=7)
                ax.set_xlabel("Deployment depolarizing p")
                ax.set_ylabel("Parameter drift fraction σ")
                ax.set_title(f"Stability/reliability crossing cells: {dataset}")
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_ticks([0, 1, 2, 3])
                cbar.set_ticklabels(["S pass/R pass", "S pass/R fail", "S fail/R pass", "S fail/R fail"])
                _save(fig, fig_dir / f"crossing_pass_fail_heatmap_{dataset}.png")

    rel = csv_dir / "reliability_sweep_grouped.csv"
    if rel.exists():
        df = pd.read_csv(rel)
        for dataset, g in df.groupby("dataset"):
            fig, ax = plt.subplots(figsize=(7.0, 4.2))
            gg = g.groupby("noise_p_dep").agg(exact_tv_mean=("exact_tv_mean", "mean"), finite_shot_tv_mean=("finite_shot_tv_mean", "mean")).reset_index()
            ax.plot(gg["noise_p_dep"], gg["exact_tv_mean"], marker="o", label="Exact simulated")
            ax.plot(gg["noise_p_dep"], gg["finite_shot_tv_mean"], marker="s", label="Finite shot")
            ax.set_xlabel("Deployment depolarizing p")
            ax.set_ylabel("Mean reliability TV")
            ax.set_title(f"Simulated reliability sweep: {dataset}")
            ax.legend()
            _save(fig, fig_dir / f"reliability_sweep_{dataset}.png")
        df.to_latex(latex_dir / "reliability_sweep_grouped.tex", index=False, float_format="%.4f")

    print(f"Figures written to {fig_dir}")
    print(f"LaTeX tables written to {latex_dir}")


if __name__ == "__main__":
    main()
