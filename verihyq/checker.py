"""Pre-deployment checker API.

This is the user-facing entry point of VeriHyQ as a tool: load a frozen
checkpoint, declare tolerances and a deployment envelope, and get back a
bundle of proof-backed certificates with PASS/WARN/FAIL verdicts, certified
robustness radii, vacuity flags, and a separate Python arithmetic trace re-check —
without retraining anything and without needing the training data.

    from verihyq.checker import ToleranceSpec, audit_checkpoint
    spec = ToleranceSpec(tau_robust=0.05, tau_stability=0.05, tau_reliability=0.05,
                         radius_l2=0.1, shots=4096, noise_p_dep=0.01)
    result = audit_checkpoint("ckpt.pt", spec)
    print(result.summary_table())

The certificate-only path needs only the checkpoint (constants are read from
the frozen weights). If `anchors_x` is provided, empirical stress tests
(PGD-TV, random search, stability/reliability TV) are attached for the
bound-vs-observed comparison; they never change the verdict.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .certificates import make_certificate
from .kernel_check import check_certificate
from .manifest import input_bounds_from_meta, validate_anchor_tensor
from .models import load_checkpoint_model
from .reliability import reliability_terms
from .utils import ensure_dir, get_device, save_json
from .verification import (
    perturb_model_parameters,
    stability_empirical_tv,
    verify_pure_reliability,
    verify_pure_robustness,
)

SPEC_VERSION = "verihyq-tolerance-spec-v1"


@dataclass
class ToleranceSpec:
    """Everything the auditor declares about the requested guarantee."""

    # Tolerances (TV).
    tau_robust: float = 0.05
    tau_stability: float = 0.05
    tau_reliability: float = 0.05
    # Robustness envelope.
    radius_l2: float = 0.1
    # Stability envelope: relative parameter drift used to realize the variant.
    parameter_drift_frac: float = 0.01
    # Input-domain envelope. Defaults match torchvision ToTensor inputs.
    input_lo: float = 0.0
    input_hi: float = 1.0
    # Reliability/deployment envelope.
    noise_p_ref: float = 0.0
    noise_p_dep: float = 0.01
    shots: int = 4096
    readout_error: float = 0.0
    beta: float = 1e-3  # failure budget of the high-probability shot bound
    shot_bound_mode: str = "hoeffding"  # 'hoeffding' | 'categorical'
    # Constant modes (see verihyq.bounds).
    encoder_mode: str = "pure_state_tight"
    softmax_mode: str = "tight"
    # Feature-map Lipschitz source: 'global' (analytic product of spectral
    # norms, always valid) or 'local' (certified IBP bound over the L2 ball of
    # radius `radius_l2` around the supplied anchors; requires anchors_x and
    # yields a local-scope certificate). See verihyq.local_lipschitz.
    constant_source: str = "global"
    # Misc.
    seed: int = 0
    spec_version: str = SPEC_VERSION

    def __post_init__(self) -> None:
        # Keep API/CLI behavior as strict as the UI. A certificate is meaningful
        # only for a well-formed tolerance and deployment envelope.
        for name in ("tau_robust", "tau_stability", "tau_reliability"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0,1], got {value}")
        if float(self.radius_l2) < 0.0:
            raise ValueError("radius_l2 must be non-negative")
        if float(self.parameter_drift_frac) < 0.0:
            raise ValueError("parameter_drift_frac must be non-negative")
        if not float(self.input_lo) < float(self.input_hi):
            raise ValueError("input_lo must be strictly smaller than input_hi")
        for name in ("noise_p_ref", "noise_p_dep", "readout_error"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0,1], got {value}")
        if int(self.shots) <= 0:
            raise ValueError("shots must be a positive integer")
        if not 0.0 < float(self.beta) < 1.0:
            raise ValueError("beta must lie strictly between 0 and 1")
        if self.shot_bound_mode not in {"hoeffding", "categorical"}:
            raise ValueError("shot_bound_mode must be 'hoeffding' or 'categorical'")
        if self.encoder_mode not in {"pure_state_tight", "legacy_sqrtd"}:
            raise ValueError("encoder_mode must be 'pure_state_tight' or 'legacy_sqrtd'")
        if self.softmax_mode not in {"tight", "legacy"}:
            raise ValueError("softmax_mode must be 'tight' or 'legacy'")
        if self.constant_source not in {"global", "local"}:
            raise ValueError("constant_source must be 'global' or 'local'")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditResult:
    checkpoint: str
    spec: Dict[str, Any]
    constants: Dict[str, Any]
    certificates: List[Dict[str, Any]]
    kernel_check: Dict[str, Any]
    overall_verdict: str
    runtime_sec: float
    empirical: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for c in self.certificates:
            rows.append({
                "property": c["property"],
                "bound": c["bound"],
                "bound_clipped": c["bound_clipped"],
                "tolerance": c["tolerance"],
                "verdict": c["status"],
                "vacuous": c["vacuous"],
                "confidence": c["confidence"],
                "certified_radius": c.get("certified_radius"),
                "dominant_term": c["dominant_term"],
                "empirical_tv": c.get("empirical_tv"),
                "kernel": c.get("kernel_verdict", "n/a"),
            })
        return rows

    def summary_table(self) -> str:
        rows = self.summary_rows()
        if not rows:
            return "(no certificates)"
        cols = ["property", "bound", "bound_clipped", "tolerance", "verdict", "vacuous",
                "confidence", "certified_radius", "dominant_term", "empirical_tv", "kernel"]

        def fmt(v: Any) -> str:
            if v is None:
                return "-"
            if isinstance(v, bool):
                return "yes" if v else "no"
            if isinstance(v, float):
                return f"{v:.6g}"
            return str(v)

        table = [cols] + [[fmt(r[c]) for c in cols] for r in rows]
        widths = [max(len(row[i]) for row in table) for i in range(len(cols))]
        lines = []
        for j, row in enumerate(table):
            lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
            if j == 0:
                lines.append("  ".join("-" * w for w in widths))
        lines.append("")
        lines.append(f"OVERALL: {self.overall_verdict}   (trace re-check: "
                     f"{'ALL VERIFIED' if self.kernel_check.get('all_verified') else 'REJECTIONS PRESENT'})")
        return "\n".join(lines)


_VERDICT_RANK = {"PASS": 0, "WARN": 1, "FAIL": 2}


def audit_checkpoint(
    ckpt_path: str,
    spec: ToleranceSpec,
    device: str | torch.device = "auto",
    anchors_x: Optional[torch.Tensor] = None,
    empirical: bool = True,
    pgd_steps: int = 20,
    pgd_restarts: int = 2,
    random_trials: int = 64,
    reliability_repeats: int = 8,
) -> AuditResult:
    """Audit one frozen checkpoint against a tolerance spec."""
    t0 = time.time()
    dev = get_device(device) if isinstance(device, str) else device
    model, ckpt = load_checkpoint_model(str(ckpt_path), dev)
    model.eval()

    meta = ckpt.get("dataset_meta", {}) or {}
    dataset = str(meta.get("name", "unknown"))
    # The formal local certificate is stated over the same input coordinate
    # domain used by the checkpoint.  Defaults are [0,1], but manifests/specs
    # may override this for normalized inputs.
    meta_lo, meta_hi = input_bounds_from_meta(meta, default_lo=spec.input_lo, default_hi=spec.input_hi)
    input_lo = float(spec.input_lo if spec.input_lo != 0.0 or "input_lo" not in meta else meta_lo)
    input_hi = float(spec.input_hi if spec.input_hi != 1.0 or "input_hi" not in meta else meta_hi)
    if input_lo >= input_hi:
        raise ValueError(f"invalid input domain [{input_lo}, {input_hi}]")

    if anchors_x is not None and anchors_x.numel() > 0:
        anchors_x = validate_anchor_tensor(
            anchors_x, input_dim=model.cfg.input_dim,
            input_lo=input_lo, input_hi=input_hi, strict_domain=True,
        )

    constants = model.constants(
        noise_eta=1.0,
        encoder_mode=spec.encoder_mode,
        softmax_mode=spec.softmax_mode,
    )
    # Optionally substitute a certified *local* feature-map Lipschitz constant.
    # This requires anchors and tightens only the robustness scope, which then
    # becomes anchor-local. Quantum-side constants are analytic and unchanged.
    cert_scope = "global"
    local_info: Dict[str, Any] = {}
    if str(spec.constant_source) == "local":
        if anchors_x is None or anchors_x.numel() == 0:
            raise ValueError(
                "constant_source='local' requires a non-empty anchors_x tensor; "
                "use constant_source='global' or provide anchors"
            )
        from .local_lipschitz import local_constants as _local_constants
        constants, lres = _local_constants(
            model, anchors_x.to(dev), spec.radius_l2,
            noise_eta=1.0, encoder_mode=spec.encoder_mode, softmax_mode=spec.softmax_mode,
            input_lo=input_lo, input_hi=input_hi,
        )
        cert_scope = "local"
        local_info = {"requested": True, "applied": True, **lres.to_dict()}
        local_info.pop("per_anchor_L", None)  # keep the summary compact
    constants["input_lo"] = input_lo
    constants["input_hi"] = input_hi
    seed = int(ckpt.get("train_info", {}).get("seed", spec.seed))

    # Realize the stability variant and its certified function-space budgets.
    pert_model, drift_terms = perturb_model_parameters(model, spec.parameter_drift_frac, seed=spec.seed + 17)
    rel_terms = reliability_terms(
        model, spec.noise_p_ref, spec.noise_p_dep, spec.shots,
        readout_error=spec.readout_error, beta=spec.beta, shot_bound_mode=spec.shot_bound_mode,
    )

    # Optional empirical stress tests (never change the verdict).
    emp: Dict[str, Any] = {}
    e_rob = e_stab = e_rel = None
    if empirical and anchors_x is not None and anchors_x.numel() > 0:
        ax = anchors_x.to(dev)
        vcfg = {"pgd_steps": pgd_steps, "pgd_restarts": pgd_restarts, "random_search_trials": random_trials,
                "reliability_noise_p_ref": spec.noise_p_ref, "reliability_noise_p_dep": spec.noise_p_dep,
                "reliability_shots_default": spec.shots, "reliability_repeats": reliability_repeats}
        rob_tv = verify_pure_robustness(model, ax, spec.radius_l2, vcfg)
        stab_tv = stability_empirical_tv(model, pert_model, ax)
        rel_tv = verify_pure_reliability(model, ax, vcfg)
        e_rob, e_stab, e_rel = (float(rob_tv.max()), float(stab_tv.max()), float(rel_tv.max()))
        emp = {
            "n_anchors": int(ax.shape[0]),
            "robustness_tv_max": e_rob, "robustness_tv_mean": float(rob_tv.mean()),
            "stability_tv_max": e_stab, "stability_tv_mean": float(stab_tv.mean()),
            "reliability_tv_max": e_rel, "reliability_tv_mean": float(rel_tv.mean()),
            "note": "empirical lower-bound evidence only; verdicts come from the certificates",
        }

    certs: List[Dict[str, Any]] = []
    for kind, tol, terms, etv in (
        ("robustness", spec.tau_robust, None, e_rob),
        ("stability", spec.tau_stability, drift_terms, e_stab),
        ("reliability", spec.tau_reliability, rel_terms, e_rel),
    ):
        cert = make_certificate(
            dataset=dataset, seed=seed, checkpoint=Path(ckpt_path).name,
            n_qubits=model.cfg.n_qubits, depth=model.cfg.depth, anchor_id=-1,
            radius_l2=spec.radius_l2, kind=kind, tolerance=tol,
            empirical_tv=etv, constants=constants, terms=terms,
            scope=(cert_scope if kind == "robustness" else "global"),
        ).to_dict()
        kv = check_certificate(cert)
        cert["kernel_verdict"] = kv.verdict
        cert["kernel_failures"] = kv.failures
        certs.append(cert)

    kernel_summary = {
        "n_certificates": len(certs),
        "n_verified": sum(1 for c in certs if c["kernel_verdict"] == "VERIFIED"),
        "all_verified": all(c["kernel_verdict"] == "VERIFIED" for c in certs),
    }
    overall = max((c["status"] for c in certs), key=lambda s: _VERDICT_RANK.get(s, 2))
    # A rejected derivation is not a usable certificate even if its stored
    # numeric bound would otherwise pass the user tolerance.
    if not kernel_summary["all_verified"]:
        overall = "FAIL"
    if local_info:
        emp = {**emp, "local_lipschitz": local_info}
    return AuditResult(
        checkpoint=str(ckpt_path),
        spec=spec.to_dict(),
        constants={k: v for k, v in constants.items()},
        certificates=certs,
        kernel_check=kernel_summary,
        overall_verdict=overall,
        runtime_sec=time.time() - t0,
        empirical=emp,
    )


def save_audit(result: AuditResult, out_dir: str | Path) -> Path:
    out = ensure_dir(out_dir)
    path = Path(out) / f"audit_{Path(result.checkpoint).stem}.json"
    save_json(result.to_dict(), path)
    return path
