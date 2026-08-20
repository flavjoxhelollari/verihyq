from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def test_streamlit_landing_page_loads() -> None:
    app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app)).run(timeout=30)
    assert not at.exception
    assert any("VeriHyQ" in t.value for t in at.title) or "VeriHyQ" in str(at)
