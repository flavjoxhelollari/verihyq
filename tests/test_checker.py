from __future__ import annotations

from pathlib import Path

import pytest
import torch

from verihyq.checker import ToleranceSpec, audit_checkpoint
from verihyq.demo import create_demo_checkpoint, demo_anchors
from verihyq.kernel_check import check_certificate
from verihyq.manifest import ArtifactValidationError, load_checkpoint_payload
from verihyq.report import render_audit_html


class UnsafeThing:
    def __init__(self) -> None:
        self.value = 3


def _demo(tmp_path: Path) -> Path:
    return create_demo_checkpoint(tmp_path / "demo.pt")


def test_global_demo_audit_runs_and_rechecks(tmp_path: Path) -> None:
    ckpt = _demo(tmp_path)
    spec = ToleranceSpec(radius_l2=0.02, shots=512)
    result = audit_checkpoint(str(ckpt), spec, device="cpu", empirical=False)

    assert len(result.certificates) == 3
    assert result.kernel_check["all_verified"] is True
    assert {c["property"] for c in result.certificates} == {"robustness", "stability", "reliability"}
    assert all(c["kernel_verdict"] == "VERIFIED" for c in result.certificates)


def test_local_scope_requires_anchors(tmp_path: Path) -> None:
    ckpt = _demo(tmp_path)
    spec = ToleranceSpec(radius_l2=0.02, constant_source="local", shots=512)
    with pytest.raises(ValueError, match="requires a non-empty anchors_x"):
        audit_checkpoint(str(ckpt), spec, device="cpu", anchors_x=None, empirical=False)


def test_local_scope_is_explicit_and_rechecked(tmp_path: Path) -> None:
    ckpt = _demo(tmp_path)
    anchors = demo_anchors(8)
    spec = ToleranceSpec(radius_l2=0.02, constant_source="local", shots=512)
    result = audit_checkpoint(str(ckpt), spec, device="cpu", anchors_x=anchors, empirical=False)

    rob = next(c for c in result.certificates if c["property"] == "robustness")
    assert rob["scope"] == "local"
    assert rob["certified_radius"] <= spec.radius_l2 + 1e-12
    assert rob["kernel_verdict"] == "VERIFIED"
    assert result.empirical["local_lipschitz"]["applied"] is True


def test_corrupted_certificate_is_rejected(tmp_path: Path) -> None:
    ckpt = _demo(tmp_path)
    result = audit_checkpoint(str(ckpt), ToleranceSpec(shots=512), device="cpu", empirical=False)
    cert = dict(result.certificates[0])
    cert["bound"] = float(cert["bound"]) + 0.123
    verdict = check_certificate(cert)
    assert verdict.verdict == "REJECTED"
    assert any("stored bound" in f for f in verdict.failures)


def test_invalid_tolerance_spec_rejected() -> None:
    with pytest.raises(ValueError):
        ToleranceSpec(tau_robust=1.2)
    with pytest.raises(ValueError):
        ToleranceSpec(shots=0)
    with pytest.raises(ValueError):
        ToleranceSpec(input_lo=1.0, input_hi=0.0)


def test_html_report_is_self_contained(tmp_path: Path) -> None:
    ckpt = _demo(tmp_path)
    result = audit_checkpoint(str(ckpt), ToleranceSpec(shots=512), device="cpu", empirical=False)
    html = render_audit_html(result.to_dict())
    assert "VeriHyQ" in html
    assert "robustness" in html.lower()
    assert "<html" in html.lower()


def test_safe_loader_rejects_non_tensor_python_object(tmp_path: Path) -> None:
    bad = tmp_path / "unsafe.pt"
    torch.save({"state_dict": {"x": torch.tensor([1.0])}, "model_config": UnsafeThing()}, bad)
    with pytest.raises(ArtifactValidationError):
        load_checkpoint_payload(bad)
