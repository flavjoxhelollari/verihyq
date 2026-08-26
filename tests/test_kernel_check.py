import copy

from verihyq.bounds import assemble_constants
from verihyq.certificates import make_certificate
from verihyq.kernel_check import check_certificate, check_trace


def _cert(kind="robustness", terms=None, tol=0.5):
    c = assemble_constants(l_feature=1.2, n_qubits=3, num_classes=2, l_readout=0.8)
    return make_certificate(
        dataset="synthetic", seed=0, checkpoint="ckpt.pt", n_qubits=3, depth=1,
        anchor_id=0, radius_l2=0.1, kind=kind, tolerance=tol, empirical_tv=None,
        constants=c, terms=terms,
    ).to_dict()


def test_valid_certificates_verify():
    for kind, terms in (
        ("robustness", None),
        ("stability", {"delta_cl": 0.01, "delta_enc": 0.005, "delta_mr_tv": 0.002}),
        ("reliability", {"delta_noise": 0.02, "delta_z_shot": 0.03, "delta_mr_tv": 0.0, "confidence": 0.999}),
    ):
        cert = _cert(kind, terms)
        kv = check_certificate(cert)
        assert kv.verified, kv.failures


def test_tampered_bound_rejected():
    cert = _cert()
    cert["bound"] = cert["bound"] * 0.5  # forge a smaller bound
    kv = check_certificate(cert)
    assert not kv.verified
    assert any("stored bound" in f for f in kv.failures)


def test_tampered_step_arithmetic_rejected():
    cert = _cert()
    cert2 = copy.deepcopy(cert)
    cert2["proof_trace"]["steps"][2]["out"] *= 0.9
    kv = check_certificate(cert2)
    assert not kv.verified


def test_tampered_verdict_rejected():
    cert = _cert(tol=1e-6)  # bound >> tolerance -> FAIL
    assert cert["status"] == "FAIL"
    cert["status"] = "PASS"
    kv = check_certificate(cert)
    assert not kv.verified
    assert any("verdict" in f for f in kv.failures)


def test_negative_constant_rejected():
    cert = _cert()
    cert["proof_trace"]["steps"][0]["constant"] = -1.0
    kv = check_trace(cert["proof_trace"])
    assert not kv.verified


def test_eta_above_one_rejected():
    cert = _cert("reliability", {"delta_noise": 0.01, "eta_rel": 1.5})
    kv = check_certificate(cert)
    assert not kv.verified
    assert any("contraction" in f for f in kv.failures)


def test_illegal_tier_rejected():
    cert = _cert()
    cert["proof_trace"]["steps"][1]["tier_out"] = "tv"  # R-Enc must land at trace
    kv = check_trace(cert["proof_trace"])
    assert not kv.verified


def test_broken_chain_batch_rejected():
    """Twelve structurally broken traces must all be rejected for broken numeric chaining."""
    cert = _cert()
    for j in range(12):
        trace = copy.deepcopy(cert["proof_trace"])
        trace["steps"][1]["in"] += 0.001 * (j + 1)
        kv = check_trace(trace)
        assert not kv.verified
        assert any("does not chain" in f for f in kv.failures)


def test_wrong_terminal_tier_batch_rejected():
    """Twelve locally consistent traces ending before the TV tier must all be rejected."""
    cert = _cert()
    for _ in range(12):
        trace = copy.deepcopy(cert["proof_trace"])
        trace["steps"] = trace["steps"][:-1]
        last = trace["steps"][-1]
        trace["postcondition"] = {"tier": last["tier_out"], "bound": last["out"]}
        kv = check_trace(trace)
        assert not kv.verified
        assert any("must end at the tv tier" in f for f in kv.failures)
