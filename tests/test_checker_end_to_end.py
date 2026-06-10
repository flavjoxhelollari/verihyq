"""End-to-end: build a tiny model, save a checkpoint, run the audit API,
the CLI, the kernel re-check, and the HTML report."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from verihyq.checker import ToleranceSpec, audit_checkpoint, save_audit
from verihyq.kernel_check import check_directory
from verihyq.models import HybridQMLClassifier, ModelConfig, checkpoint_payload
from verihyq.report import write_html_report


@pytest.fixture(scope="module")
def ckpt_path(tmp_path_factory):
    torch.manual_seed(0)
    cfg = ModelConfig(input_dim=8, input_channels=1, image_size=8, n_qubits=2, depth=1,
                      hidden_dim=8, num_classes=2, angle_scale=1.0, architecture="mlp")
    model = HybridQMLClassifier(cfg)
    meta = {"name": "synthetic_test", "input_dim": 8, "num_classes": 2, "input_channels": 1, "image_size": 8}
    p = tmp_path_factory.mktemp("ckpt") / "synthetic_test_seed0_q2_d1.pt"
    torch.save(checkpoint_payload(model, meta, {"seed": 0}), p)
    return p


def test_audit_certificate_only(ckpt_path, tmp_path):
    spec = ToleranceSpec(tau_robust=0.05, radius_l2=0.1, shots=4096, noise_p_dep=0.01)
    res = audit_checkpoint(str(ckpt_path), spec, device="cpu", empirical=False)
    assert len(res.certificates) == 3
    assert res.kernel_check["all_verified"]
    assert res.overall_verdict in ("PASS", "WARN", "FAIL")
    table = res.summary_table()
    assert "OVERALL" in table

    audit_json = save_audit(res, tmp_path)
    assert audit_json.exists()
    # every certificate JSON re-verifies via the directory checker
    cert_dir = tmp_path / "certs"
    cert_dir.mkdir()
    for i, c in enumerate(res.certificates):
        (cert_dir / f"c{i}.json").write_text(json.dumps(c))
    summary = check_directory(str(cert_dir))
    assert summary["all_verified"]

    html = write_html_report(res, tmp_path / "report.html")
    text = html.read_text()
    assert "Overall verdict" in text and "proof trace" in text


def test_audit_with_empirical_anchors(ckpt_path):
    spec = ToleranceSpec(shots=64)
    x = torch.rand(3, 8)
    res = audit_checkpoint(str(ckpt_path), spec, device="cpu", anchors_x=x, empirical=True,
                           pgd_steps=2, pgd_restarts=1, random_trials=4, reliability_repeats=2)
    assert res.empirical["n_anchors"] == 3
    rob = next(c for c in res.certificates if c["property"] == "robustness")
    assert rob["empirical_tv"] is not None
    # bound must dominate the empirical attack value (soundness sanity)
    assert rob["bound"] >= rob["empirical_tv"] - 1e-6


def test_cli_check_and_recheck(ckpt_path, tmp_path):
    env_root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "audits"
    proc = subprocess.run(
        [sys.executable, "-m", "verihyq.cli", "check", "--checkpoint", str(ckpt_path),
         "--out-dir", str(out_dir), "--device", "cpu"],
        capture_output=True, text=True, cwd=env_root,
    )
    assert proc.returncode in (0, 1, 2), proc.stderr
    assert "OVERALL" in proc.stdout
    audits = list(out_dir.glob("audit_*.json"))
    assert audits and list(out_dir.glob("*_report.html"))
