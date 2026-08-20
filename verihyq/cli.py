"""VeriHyQ command-line interface.

    python -m verihyq.cli check   --checkpoint ckpt.pt [spec flags] [--html out.html]
    python -m verihyq.cli radius  --checkpoints-dir outputs/checkpoints --tau 0.05
    python -m verihyq.cli recheck --certificates-dir outputs/certificates
    python -m verihyq.cli report  --audit-json audit.json --html report.html

`check` is the pre-deployment checker: it audits a frozen checkpoint against
declared tolerances, prints the verdict table, and writes the certificate
JSON plus a self-contained HTML report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _add_spec_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tau-robust", type=float, default=0.05)
    p.add_argument("--tau-stability", type=float, default=0.05)
    p.add_argument("--tau-reliability", type=float, default=0.05)
    p.add_argument("--radius", type=float, default=0.1, help="robustness l2 input radius")
    p.add_argument("--drift-frac", type=float, default=0.01, help="stability parameter drift fraction")
    p.add_argument("--input-lo", type=float, default=0.0, help="lower bound of the input coordinate domain")
    p.add_argument("--input-hi", type=float, default=1.0, help="upper bound of the input coordinate domain")
    p.add_argument("--p-ref", type=float, default=0.0, help="reference depolarizing rate")
    p.add_argument("--p-dep", type=float, default=0.01, help="deployed depolarizing rate")
    p.add_argument("--shots", type=int, default=4096)
    p.add_argument("--readout-error", type=float, default=0.0)
    p.add_argument("--beta", type=float, default=1e-3, help="failure budget of the Hoeffding shot bound")
    p.add_argument("--shot-bound-mode", choices=["hoeffding", "categorical"], default="hoeffding")
    p.add_argument("--encoder-mode", choices=["pure_state_tight", "legacy_sqrtd"], default="pure_state_tight")
    p.add_argument("--softmax-mode", choices=["tight", "legacy"], default="tight")
    p.add_argument("--constant-source", choices=["global", "local"], default="global",
                   help="feature-map Lipschitz source; 'local' needs --anchors and yields a local-scope robustness certificate")
    p.add_argument("--anchors", type=str, default=None,
                   help="path to a .pt tensor [N, ...] of input anchors (enables local constants / empirical tests)")
    p.add_argument("--empirical", action="store_true",
                   help="run empirical stress tests when anchors are supplied; verdicts never depend on this")
    p.add_argument("--device", type=str, default="auto")


def _spec_from_args(args) -> "ToleranceSpec":
    from .checker import ToleranceSpec

    return ToleranceSpec(
        tau_robust=args.tau_robust, tau_stability=args.tau_stability, tau_reliability=args.tau_reliability,
        radius_l2=args.radius, parameter_drift_frac=args.drift_frac,
        input_lo=args.input_lo, input_hi=args.input_hi,
        noise_p_ref=args.p_ref, noise_p_dep=args.p_dep, shots=args.shots,
        readout_error=args.readout_error, beta=args.beta, shot_bound_mode=args.shot_bound_mode,
        encoder_mode=args.encoder_mode, softmax_mode=args.softmax_mode,
        constant_source=getattr(args, "constant_source", "global"),
    )


def cmd_check(args) -> int:
    from .checker import audit_checkpoint, save_audit
    from .report import write_html_report

    spec = _spec_from_args(args)
    anchors = None
    anchors_path = getattr(args, "anchors", None)
    if anchors_path:
        from .manifest import load_anchor_tensor_file
        # Coarse safe load here; the audit API validates input_dim/domain after
        # reading the checkpoint metadata.
        anchors = load_anchor_tensor_file(anchors_path, strict_domain=False)
    result = audit_checkpoint(
        args.checkpoint, spec, device=args.device, anchors_x=anchors,
        empirical=bool(getattr(args, "empirical", False) and anchors is not None),
    )
    print(result.summary_table())
    out_dir = Path(args.out_dir)
    audit_path = save_audit(result, out_dir)
    print(f"\naudit JSON: {audit_path}")
    html_path = Path(args.html) if args.html else out_dir / (Path(args.checkpoint).stem + "_report.html")
    write_html_report(result, html_path)
    print(f"HTML report: {html_path}")
    return 0 if result.overall_verdict == "PASS" else (1 if result.overall_verdict == "WARN" else 2)


def cmd_radius(args) -> int:
    from .bounds import certified_radius
    from .models import load_checkpoint_model
    from .utils import get_device

    device = get_device(args.device)
    rows = []
    for ckpt in sorted(Path(args.checkpoints_dir).glob("*.pt")):
        model, _ = load_checkpoint_model(str(ckpt), device)
        constants = model.constants(noise_eta=1.0, encoder_mode=args.encoder_mode, softmax_mode=args.softmax_mode)
        rows.append({
            "checkpoint": ckpt.name,
            "n_qubits": model.cfg.n_qubits,
            "depth": model.cfg.depth,
            "num_classes": model.cfg.num_classes,
            "L_feature": constants["L_feature"],
            "C_readout": constants["C_readout"],
            "certified_radius": certified_radius(args.tau, constants),
        })
    if not rows:
        print(f"no checkpoints under {args.checkpoints_dir}", file=sys.stderr)
        return 2
    widths = {k: max(len(k), max(len(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k])) for r in rows)) for k in rows[0]}
    print("  ".join(k.ljust(widths[k]) for k in rows[0]))
    for r in rows:
        print("  ".join((f"{v:.6g}" if isinstance(v, float) else str(v)).ljust(widths[k]) for k, v in r.items()))
    if args.csv:
        import pandas as pd

        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"\nsaved {args.csv}")
    return 0


def cmd_recheck(args) -> int:
    from .kernel_check import check_directory

    summary = check_directory(args.certificates_dir)
    print(f"certificates: {summary['n_certificates']}  verified: {summary['n_verified']}  rejected: {summary['n_rejected']}")
    for r in summary["results"]:
        if r.get("verdict") == "REJECTED":
            print(f"REJECTED {r['path']}")
            for f in r.get("failures", []):
                print(f"    - {f}")
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2))
        print(f"saved {args.json}")
    return 0 if summary["all_verified"] else 2


def cmd_report(args) -> int:
    from .report import write_html_report_from_json

    out = write_html_report_from_json(args.audit_json, args.html)
    print(f"HTML report: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="verihyq", description="VeriHyQ pre-deployment certificate checker")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check", help="audit a frozen checkpoint against declared tolerances")
    pc.add_argument("--checkpoint", required=True)
    pc.add_argument("--out-dir", default="audits")
    pc.add_argument("--html", default=None)
    _add_spec_args(pc)
    pc.set_defaults(func=cmd_check)

    pr = sub.add_parser("radius", help="certified robustness radii for a directory of checkpoints")
    pr.add_argument("--checkpoints-dir", required=True)
    pr.add_argument("--tau", type=float, default=0.05)
    pr.add_argument("--csv", default=None)
    pr.add_argument("--device", type=str, default="auto")
    pr.add_argument("--encoder-mode", choices=["pure_state_tight", "legacy_sqrtd"], default="pure_state_tight")
    pr.add_argument("--softmax-mode", choices=["tight", "legacy"], default="tight")
    pr.set_defaults(func=cmd_radius)

    pk = sub.add_parser("recheck", help="re-check stored certificate arithmetic and verdict consistency")
    pk.add_argument("--certificates-dir", required=True)
    pk.add_argument("--json", default=None)
    pk.set_defaults(func=cmd_recheck)

    pp = sub.add_parser("report", help="render an HTML report from an audit JSON")
    pp.add_argument("--audit-json", required=True)
    pp.add_argument("--html", required=True)
    pp.set_defaults(func=cmd_report)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
