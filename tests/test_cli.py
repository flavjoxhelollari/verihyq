from __future__ import annotations

from pathlib import Path

from verihyq.cli import main
from verihyq.demo import create_demo_checkpoint


def test_cli_check_smoke(tmp_path: Path) -> None:
    ckpt = create_demo_checkpoint(tmp_path / "demo.pt")
    out = tmp_path / "audit"
    rc = main([
        "check",
        "--checkpoint", str(ckpt),
        "--out-dir", str(out),
        "--shots", "512",
        "--radius", "0.02",
        "--tau-reliability", "0.2",
        "--device", "cpu",
    ])
    assert rc == 0
    assert list(out.glob("audit_*.json"))
    assert list(out.glob("*_report.html"))
