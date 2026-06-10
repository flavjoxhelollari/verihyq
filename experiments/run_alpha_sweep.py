"""Encoder-scale (alpha) sweep: the designer-facing experiment.

L_encoder scales with |alpha| (the angle scale folded into L_feature in the
reference implementation), so alpha is the one knob the certificate exposes
analytically. This script retrains a small model grid across alpha values
and reports, per alpha: test accuracy, the certified robustness bound at a
fixed radius, and the certified radius at a fixed tolerance. The output is
the accuracy-vs-certificate trade-off curve that instantiates the paper's
"screening layer" claim.

    PYTHONPATH=. python experiments/run_alpha_sweep.py --config configs/smoke.yaml --quick
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import torch

from verihyq.bounds import certified_radius, clip_bound, is_vacuous
from verihyq.certificates import robust_bound
from verihyq.data import make_loaders
from verihyq.models import checkpoint_payload, make_model_from_meta
from verihyq.training import evaluate, train_one_model
from verihyq.utils import ensure_dir, get_device, load_yaml, print_header, save_json, set_seed


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def main() -> None:
    parser = argparse.ArgumentParser(description="Encoder angle-scale sweep: certificate vs accuracy trade-off.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--alphas", type=str, default=None,
                        help="comma-separated alpha values; default from config alpha_sweep.alphas")
    parser.add_argument("--only_dataset", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    sweep_cfg = cfg.get("alpha_sweep", {})
    alphas = ([float(a) for a in args.alphas.split(",")] if args.alphas
              else [float(a) for a in _as_list(sweep_cfg.get("alphas", [0.25, 0.5, 1.0, 1.5707963]))])
    radius = float(sweep_cfg.get("radius_l2", cfg.get("verification", {}).get("radii_l2", [0.1])[0]))
    tau = float(sweep_cfg.get("tau_robust", cfg.get("verification", {}).get("tau_robust", 0.05)))
    encoder_mode = str(cfg.get("verification", {}).get("encoder_mode", "pure_state_tight"))
    softmax_mode = str(cfg.get("verification", {}).get("softmax_mode", "tight"))

    if args.quick:
        cfg["seed_list"] = _as_list(cfg.get("seed_list", [0]))[:1]
        cfg["training"]["epochs"] = min(int(cfg["training"].get("epochs", 2)), 2)
        cfg["model"]["n_qubits_list"] = _as_list(cfg["model"].get("n_qubits_list", [2]))[:1]
        cfg["model"]["depth_list"] = _as_list(cfg["model"].get("depth_list", [1]))[:1]
        alphas = alphas[: max(2, min(3, len(alphas)))]
    if args.only_dataset:
        cfg["datasets"] = [d for d in cfg["datasets"] if d["name"] == args.only_dataset]

    out = Path(cfg.get("output_dir", "outputs"))
    csv_dir = ensure_dir(out / "csv")
    ckpt_dir = ensure_dir(out / "checkpoints_alpha_sweep")
    manifest_dir = ensure_dir(out / "manifests")
    device = get_device(cfg.get("device", "auto"))
    save_json({"alphas": alphas, "radius_l2": radius, "tau_robust": tau,
               "encoder_mode": encoder_mode, "softmax_mode": softmax_mode},
              manifest_dir / "alpha_sweep_config_used.json")
    print_header(f"Alpha sweep on device={device}: alphas={alphas}")

    rows = []
    for dcfg in cfg["datasets"]:
        for seed in cfg.get("seed_list", [0]):
            set_seed(int(seed))
            train_loader, val_loader, test_loader, meta = make_loaders(cfg, dcfg, int(seed))
            q = int(_as_list(cfg["model"].get("n_qubits_list", [4]))[0])
            depth = int(_as_list(cfg["model"].get("depth_list", [2]))[0])
            for alpha in alphas:
                model_cfg = dict(cfg["model"])
                model_cfg["angle_scale"] = float(alpha)
                print_header(f"TRAIN alpha={alpha} dataset={dcfg['name']} seed={seed} q={q} d={depth}")
                model = make_model_from_meta(meta, model_cfg, q, depth).to(device)
                model, train_info = train_one_model(model, train_loader, val_loader, device, cfg, verbose=False)
                test_metrics = evaluate(model, test_loader, device)
                ckpt_path = ckpt_dir / f"{dcfg['name']}_seed{seed}_q{q}_d{depth}_alpha{alpha:.4f}.pt"
                torch.save(checkpoint_payload(model, meta, {**train_info, "alpha": float(alpha)}), ckpt_path)

                constants = model.constants(noise_eta=1.0, encoder_mode=encoder_mode, softmax_mode=softmax_mode)
                b_rob = robust_bound(constants, radius)
                rows.append({
                    "dataset": dcfg["name"], "seed": int(seed), "n_qubits": q, "depth": depth,
                    "num_classes": int(meta["num_classes"]), "alpha": float(alpha),
                    "test_acc": float(test_metrics["accuracy"]),
                    "test_macro_f1": float(test_metrics["macro_f1"]),
                    "L_feature": float(constants["L_feature"]),
                    "C_readout": float(constants["C_readout"]),
                    "radius_l2": radius,
                    "robust_bound": float(b_rob),
                    "robust_bound_clipped": clip_bound(b_rob),
                    "robust_vacuous": is_vacuous(b_rob),
                    "certified_radius": certified_radius(tau, constants),
                    "tau_robust": tau,
                    "checkpoint": str(ckpt_path),
                })
                pd.DataFrame(rows).to_csv(csv_dir / "alpha_sweep.csv", index=False)
                print(f"alpha={alpha:.4f} acc={test_metrics['accuracy']:.4f} "
                      f"bound={b_rob:.4f} r*={rows[-1]['certified_radius']:.5f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(csv_dir / "alpha_sweep.csv", index=False)

    # Figure: accuracy and certified radius vs alpha.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = ensure_dir(out / "figures")
        for dataset, g in df.groupby("dataset"):
            g = g.sort_values("alpha")
            fig, ax1 = plt.subplots(figsize=(6.2, 4.0))
            ax1.plot(g["alpha"], g["test_acc"], "o-", color="#1f6feb", label="test accuracy")
            ax1.set_xlabel(r"encoder angle scale $\alpha$")
            ax1.set_ylabel("test accuracy", color="#1f6feb")
            ax2 = ax1.twinx()
            ax2.plot(g["alpha"], g["certified_radius"], "s--", color="#cf222e", label=r"certified radius $r^\star$")
            ax2.set_ylabel(r"certified radius $r^\star(\tau)$", color="#cf222e")
            ax1.set_title(f"Accuracy vs certificate trade-off ({dataset})")
            fig.tight_layout()
            fig.savefig(fig_dir / f"alpha_sweep_{dataset}.png", dpi=180)
            plt.close(fig)
        print(f"Saved alpha-sweep figures under {fig_dir}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"figure generation skipped: {e}", flush=True)

    print(f"Saved {csv_dir / 'alpha_sweep.csv'}", flush=True)


if __name__ == "__main__":
    main()
