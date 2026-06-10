from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from verihyq.utils import ensure_dir


def parse_prob_json(s):
    try:
        return np.asarray(json.loads(s), dtype=float)
    except Exception:
        return np.asarray([], dtype=float)


def main():
    out = Path("/content/drive/MyDrive/verihyq_runs/main_outputs")
    csv_path = out / "csv" / "qiskit_hardware_reliability_grid.csv"
    fig_dir = ensure_dir(out / "figures")
    table_dir = ensure_dir(out / "tables")

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")

    df = pd.read_csv(csv_path)
    df = df[df["mode"] == "hardware_grid"].copy()
    if df.empty:
        raise RuntimeError("No hardware_grid rows found.")

    # Drop exact duplicate rows if a run was accidentally appended twice.
    dedup_cols = ["dataset", "seed", "n_qubits", "depth", "anchor_index", "backend", "shots"]
    df = df.drop_duplicates(subset=dedup_cols, keep="last").copy()

    tv_col = "delta_hw_to_alg_direct"

    # Summary table.
    summary = (
        df.groupby(["backend", "dataset", "n_qubits", "depth", "shots"])
        .agg(
            anchors=(tv_col, "count"),
            tv_mean=(tv_col, "mean"),
            tv_std=(tv_col, "std"),
            tv_min=(tv_col, "min"),
            tv_max=(tv_col, "max"),
            semantic_mean=("delta_semantic_equivalence", "mean"),
            agreement_rate=("prediction_agreement", "mean"),
            elapsed_total=("hardware_elapsed_seconds", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(out / "csv" / "qiskit_hardware_reliability_grid_summary_clean.csv", index=False)

    # Figure 1: TV by anchor, separated by shot budget.
    plt.figure(figsize=(8.0, 4.8))
    for shots, g in sorted(df.groupby("shots")):
        g = g.sort_values("anchor_index")
        plt.plot(
            g["anchor_index"].to_numpy(),
            g[tv_col].to_numpy(),
            marker="o",
            linewidth=1.5,
            label=f"{shots} shots",
        )
    plt.xlabel("Boundary anchor index")
    plt.ylabel(r"$d_{\mathrm{TV}}(P_{\mathrm{hw}},P_{\mathrm{alg}})$")
    plt.title("IBM hardware reliability across boundary anchors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ibm_hardware_tv_by_anchor.png", dpi=300)
    plt.savefig(fig_dir / "ibm_hardware_tv_by_anchor.pdf")
    plt.close()

    # Figure 2: TV vs reference margin.
    plt.figure(figsize=(7.0, 4.8))
    for shots, g in sorted(df.groupby("shots")):
        plt.scatter(
            g["reference_margin"].to_numpy(),
            g[tv_col].to_numpy(),
            label=f"{shots} shots",
            alpha=0.85,
        )
    plt.xlabel("Algorithmic reference margin")
    plt.ylabel(r"$d_{\mathrm{TV}}(P_{\mathrm{hw}},P_{\mathrm{alg}})$")
    plt.title("Hardware reliability versus reference margin")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ibm_hardware_tv_vs_margin.png", dpi=300)
    plt.savefig(fig_dir / "ibm_hardware_tv_vs_margin.pdf")
    plt.close()

    # Figure 3: probability scatter for class 1.
    rows = []
    for _, r in df.iterrows():
        p_alg = parse_prob_json(r["p_qiskit_logical_json"])
        p_hw = parse_prob_json(r["p_hardware_json"])
        if len(p_alg) >= 2 and len(p_hw) >= 2:
            rows.append(
                {
                    "shots": int(r["shots"]),
                    "p_alg_class1": float(p_alg[1]),
                    "p_hw_class1": float(p_hw[1]),
                }
            )
    sdf = pd.DataFrame(rows)

    plt.figure(figsize=(5.8, 5.8))
    if not sdf.empty:
        for shots, g in sorted(sdf.groupby("shots")):
            plt.scatter(
                g["p_alg_class1"].to_numpy(),
                g["p_hw_class1"].to_numpy(),
                label=f"{shots} shots",
                alpha=0.85,
            )
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0)
    plt.xlabel(r"Algorithmic reference $P(y=1)$")
    plt.ylabel(r"Hardware $P(y=1)$")
    plt.title("IBM hardware versus algorithmic label probabilities")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "ibm_hardware_probability_scatter.png", dpi=300)
    plt.savefig(fig_dir / "ibm_hardware_probability_scatter.pdf")
    plt.close()

    # Figure 4: shot-budget summary curve.
    shot_summary = (
        df.groupby("shots")
        .agg(
            mean_tv=(tv_col, "mean"),
            std_tv=(tv_col, "std"),
            n=(tv_col, "count"),
        )
        .reset_index()
        .sort_values("shots")
    )
    shot_summary["sem_tv"] = shot_summary["std_tv"] / np.sqrt(shot_summary["n"].clip(lower=1))

    plt.figure(figsize=(6.6, 4.6))
    plt.errorbar(
        shot_summary["shots"].to_numpy(),
        shot_summary["mean_tv"].to_numpy(),
        yerr=shot_summary["sem_tv"].fillna(0.0).to_numpy(),
        marker="o",
        capsize=4,
    )
    plt.xscale("log", base=2)
    plt.xlabel("Shots per anchor")
    plt.ylabel(r"Mean $d_{\mathrm{TV}}(P_{\mathrm{hw}},P_{\mathrm{alg}})$")
    plt.title("Shot-budget sensitivity of hardware reliability")
    plt.tight_layout()
    plt.savefig(fig_dir / "ibm_hardware_shot_budget_curve.png", dpi=300)
    plt.savefig(fig_dir / "ibm_hardware_shot_budget_curve.pdf")
    plt.close()

    # LaTeX table.
    table_path = table_dir / "ibm_hardware_reliability_grid_table.tex"
    with open(table_path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{IBM Quantum real-device reliability grid on MNIST 3-vs-8. The reported gap is direct hardware-to-algorithmic total variation distance over boundary anchors.}\n")
        f.write("\\label{tab:ibm_hardware_grid}\n")
        f.write("\\begin{tabular}{lccccc}\n")
        f.write("\\toprule\n")
        f.write("Backend & Shots & Anchors & Mean TV $\\pm$ Std. & Range & Agreement \\\\\n")
        f.write("\\midrule\n")
        for _, r in summary.sort_values("shots").iterrows():
            backend = str(r["backend"]).replace("_", "\\_")
            shots = int(r["shots"])
            anchors = int(r["anchors"])
            mean = float(r["tv_mean"])
            std = 0.0 if pd.isna(r["tv_std"]) else float(r["tv_std"])
            mn = float(r["tv_min"])
            mx = float(r["tv_max"])
            agree = float(r["agreement_rate"])
            f.write(
                f"\\texttt{{{backend}}} & {shots} & {anchors} & "
                f"${mean:.5f} \\pm {std:.5f}$ & "
                f"$[{mn:.5f},{mx:.5f}]$ & {agree:.2f} \\\\\n"
            )
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    print("Wrote figures:")
    for p in sorted(fig_dir.glob("ibm_hardware_*")):
        print(" ", p)
    print("Wrote table:", table_path)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
