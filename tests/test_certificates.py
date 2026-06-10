import pytest

from verihyq.bounds import assemble_constants
from verihyq.certificates import SCHEMA_VERSION, make_certificate, reliability_bound


def _constants():
    return assemble_constants(l_feature=1.0, n_qubits=2, num_classes=2, l_readout=1.0)


def test_schema_fields_present():
    cert = make_certificate("d", 0, "c.pt", 2, 1, 0, 0.1, "robustness", 0.05, None, _constants()).to_dict()
    for key in ("schema_version", "bound", "bound_clipped", "vacuous", "status", "confidence",
                "certified_radius", "dominant_term", "scope", "proof_trace", "terms", "notes"):
        assert key in cert
    assert cert["schema_version"] == SCHEMA_VERSION
    assert cert["proof_trace"]["schema"] == "verihyq-trace-v2"


def test_dominant_term_propagates_downstream_factors():
    c = _constants()
    # delta_noise small but amplified by C_meas*C_readout; delta_mr_tv larger raw but unamplified.
    terms = {"delta_noise": 0.01, "delta_mr_tv": 0.02}
    amplified = c["C_readout"] * c["C_meas"] * 0.01
    cert = make_certificate("d", 0, "c.pt", 2, 1, 0, 0.0, "reliability", 0.5, None, c, terms).to_dict()
    expected = "delta_noise" if amplified > 0.02 else "delta_mr_tv"
    assert cert["dominant_term"] == expected


def test_v1_term_alias_delta_mr():
    c = _constants()
    b1 = reliability_bound(c, {"delta_mr": 0.05})
    b2 = reliability_bound(c, {"delta_mr_tv": 0.05})
    assert b1 == pytest.approx(b2)


def test_probabilistic_confidence_recorded():
    c = _constants()
    cert = make_certificate("d", 0, "c.pt", 2, 1, 0, 0.0, "reliability", 0.5, None, c,
                            {"delta_z_shot": 0.1, "confidence": 0.999}).to_dict()
    assert cert["confidence"] == pytest.approx(0.999)
