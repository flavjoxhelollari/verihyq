"""Certified robustness radius table across trained checkpoints.

For each checkpoint and each tolerance tau, computes the largest input
radius r* for which the robustness certificate passes:

    r*(tau) = tau / (C_readout * C_meas * eta * L_encoder * L_feature).

This converts the fixed-radius FAIL wall into a positive deliverable: every
checkpoint passes at its own r*, and the table shows how r* varies with
architecture, dataset, and the encoder/softmax constant modes.

    PYTHONPATH=. python experiments/run_certified_radius.py --config configs/smoke.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from verihyq.bounds import certified_radius, legacy_robust_bound
from verihyq.certificates import robust_bound
from verihyq.models import load_checkpoint_model
from verihyq.utils import ensure_dir, get_device, load_yaml, print_header, save_json


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def main() -> None:
    parser = argparse.ArgumentParser(description="Certified robustness radii r*(tau) for all checkpoints.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--taus", type=str, default=None, help="comma-separated tolerances; default from config")
    parser.add_argument("--checkpoints_dir", type=str, default=None,
                        help="override checkpoint directory (default {output_dir}/checkpoints)")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    vcfg = cfg.get("verification", {})
    out = Path(cfg.get("output_dir", "outputs"))
    ckpt_dir = Path(args.checkpoints_dir) if args.checkpoints_dir else out / "checkpoints"
    csv_dir = ensure_dir(out / "csv")
    latex_dir = ensure_dir(out / "latex")
    device = get_device(cfg.get("device", "auto"))

    if args.taus:
        taus = [float(t) for t in args.taus.split(",")]
    else:
        taus = [float(t) for t in _as_list(vcfg.get("certified_radius_taus",
                                                    [vcfg.get("tau_robust", 0.05), 0.10, 0.20]))]
    encoder_mode = str(vcfg.get("encoder_mode", "pure_state_tight"))
    softmax_mode = str(vcfg.get("softmax_mode", "tight"))
    eval_radius = float(_as_list(vcfg.get("radii_l2", [0.1]))[0])

    print_header(f"Certified radii for checkpoints under {ckpt_dir} (taus={taus})")
    ckpts = sorted(ckpt_dir.glob("*.pt"))
    if not ckpts:
        print(f"no checkpoints found under {ckpt_dir}", flush=True)
        return

    rows = []
    for ckpt in ckpts:
        model, payload = load_checkpoint_model(str(ckpt), device)
        meta = payload.get("dataset_meta", {}) or {}
        constants = model.constants(noise_eta=1.0, encoder_mode=encoder_mode, softmax_mode=softmax_mode)
        base = {
            "checkpoint": ckpt.name,
            "dataset": str(meta.get("name", "unknown")),
            "n_qubits": int(model.cfg.n_qubits),
            "depth": int(model.cfg.depth),
            "num_classes": int(model.cfg.num_classes),
            "L_feature": float(constants["L_feature"]),
            "L_encoder": float(constants["L_encoder"]),
            "C_meas": float(constants["C_meas"]),
            "C_readout": float(constants["C_readout"]),
            "encoder_mode": encoder_mode,
            "softmax_mode": softmax_mode,
            "robust_bound_at_r": float(robust_bound(constants, eval_radius)),
            "legacy_bound_at_r": float(legacy_robust_bound(constants, eval_radius)),
            "eval_radius_l2": eval_radius,
        }
        for tau in taus:
            rows.append({**base, "tau": float(tau),
                         "certified_radius": float(certified_radius(tau, constants))})
        print(f"{ckpt.name}: r*({taus[0]})={rows[-len(taus)]['certified_radius']:.6f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(csv_dir / "certified_radius.csv", index=False)

    # Wide pivot: one row per checkpoint, one r* column per tau.
    pivot = df.pivot_table(index=["dataset", "checkpoint", "n_qubits", "depth", "num_classes"],
                           columns="tau", values="certified_radius").reset_index()
    pivot.columns = [c if not isinstance(c, float) else f"r_star_tau_{c:g}" for c in pivot.columns]
    pivot.to_csv(csv_dir / "certified_radius_pivot.csv", index=False)

    # Grouped summary across seeds.
    grouped = df.groupby(["dataset", "n_qubits", "depth", "num_classes", "tau"]).agg(
        n_checkpoints=("checkpoint", "count"),
        certified_radius_mean=("certified_radius", "mean"),
        certified_radius_std=("certified_radius", "std"),
        certified_radius_min=("certified_radius", "min"),
        certified_radius_max=("certified_radius", "max"),
        L_feature_mean=("L_feature", "mean"),
    ).reset_index()
    grouped.to_csv(csv_dir / "certified_radius_grouped.csv", index=False)

    # LaTeX table for the paper.
    lines = [
        r"% Auto-generated by experiments/run_certified_radius.py",
        r"\begin{tabular}{l c c " + " ".join(["c"] * len(taus)) + "}",
        r"\toprule",
        r"Dataset & $m$ & $D$ & " + " & ".join([rf"$r^\star(\tau={t:g})$" for t in taus]) + r" \\",
        r"\midrule",
    ]
    for (dataset, q, d), g in grouped.groupby(["dataset", "n_qubits", "depth"]):
        cells = []
        for t in taus:
            gt = g[g["tau"] == t]
            if gt.empty:
                cells.append("--")
            else:
                mu = float(gt["certified_radius_mean"].iloc[0])
                sd = float(gt["certified_radius_std"].iloc[0]) if pd.notna(gt["certified_radius_std"].iloc[0]) else 0.0
                cells.append(f"${mu:.4f} \\pm {sd:.4f}$")
        lines.append(f"{dataset} & {q} & {d} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (latex_dir / "certified_radius_table.tex").write_text("\n".join(lines) + "\n")

    save_json({"taus": taus, "encoder_mode": encoder_mode, "softmax_mode": softmax_mode,
               "n_checkpoints": len(ckpts)}, ensure_dir(out / "manifests") / "certified_radius_config_used.json")
    print(f"Saved certified_radius.csv / _pivot.csv / _grouped.csv and latex/certified_radius_table.tex", flush=True)


if __name__ == "__main__":
    main()
