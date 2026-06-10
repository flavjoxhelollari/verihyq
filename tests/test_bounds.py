import math

import pytest

from verihyq.bounds import (
    assemble_constants,
    categorical_shot_tv_upper,
    certified_radius,
    clip_bound,
    depolarizing_eta,
    encoder_trace_lipschitz,
    hoeffding_z_shot_l2,
    is_vacuous,
    legacy_robust_bound,
    reliability_chain,
    robustness_chain,
    softmax_tv_factor,
    stability_chain,
    z_expectation_extraction_factor,
)


def _constants(m=4, k=2, lf=1.3, lr=0.9, eta=1.0, **kw):
    return assemble_constants(l_feature=lf, n_qubits=m, num_classes=k, l_readout=lr, eta=eta, **kw)


def test_tight_constants_not_looser_than_legacy():
    for m in (1, 2, 4, 8):
        assert encoder_trace_lipschitz(m, mode="pure_state_tight") <= encoder_trace_lipschitz(m, mode="legacy_sqrtd")
    for k in (2, 3, 10):
        assert softmax_tv_factor(k, "tight") <= softmax_tv_factor(k, "legacy")
        assert softmax_tv_factor(k, "tight") == pytest.approx(0.5 * softmax_tv_factor(k, "legacy"))


def test_corrected_tight_chain_equals_legacy_numbers():
    """The headline numerical-equivalence fact: tight encoder + tight softmax
    + the C_meas = 2*sqrt(m) extraction factor reproduce the legacy paper
    chain exactly (for the angle encoder with d = m)."""
    for m in (2, 4, 6):
        for k in (2, 3, 10):
            c = _constants(m=m, k=k)
            b_new, _ = robustness_chain(c, 0.1)
            assert b_new == pytest.approx(legacy_robust_bound(c, 0.1), rel=1e-12)


def test_robustness_chain_formula_and_radius_inverse():
    c = _constants()
    r = 0.07
    b, trace = robustness_chain(c, r)
    expected = c["C_readout"] * c["C_meas"] * c["eta"] * c["L_encoder"] * c["L_feature"] * r
    assert b == pytest.approx(expected)
    # certified_radius inverts the chain
    rstar = certified_radius(b, c)
    assert rstar == pytest.approx(r)
    assert trace["postcondition"]["bound"] == pytest.approx(b)
    assert trace["steps"][-1]["tier_out"] == "tv"


def test_hoeffding_decreases_with_shots_and_beta():
    a = hoeffding_z_shot_l2(4, 1024)
    b = hoeffding_z_shot_l2(4, 4096)
    assert b < a
    assert hoeffding_z_shot_l2(4, 1024, beta=1e-2) < hoeffding_z_shot_l2(4, 1024, beta=1e-4)
    # exact formula
    m, n, beta = 4, 1024, 1e-3
    t = math.sqrt(2 * math.log(2 * m / beta) / n)
    assert a == pytest.approx(math.sqrt(m) * t)


def test_hoeffding_beats_categorical_at_realistic_budgets():
    m, shots = 4, 4096
    cat = categorical_shot_tv_upper(2 ** m, shots)
    hoe = hoeffding_z_shot_l2(m, shots)
    assert hoe < cat


def test_reliability_chain_tier_algebra():
    c = _constants(eta=1.0)
    terms = {"delta_noise": 0.02, "delta_z_shot": 0.05, "delta_mr_tv": 0.01, "eta_rel": 0.9}
    b, trace = reliability_chain(c, terms)
    expected = c["C_readout"] * (c["C_meas"] * 0.02 + 0.05) + 0.01
    assert b == pytest.approx(expected)
    # the TV-level term must NOT be multiplied by C_readout
    b2, _ = reliability_chain(c, {**terms, "delta_mr_tv": 0.02})
    assert b2 - b == pytest.approx(0.01)


def test_stability_chain_includes_encoder_factor():
    c = _constants()
    b, _ = stability_chain(c, {"delta_cl": 0.1})
    assert b == pytest.approx(c["C_readout"] * c["C_meas"] * c["eta"] * c["L_encoder"] * 0.1)


def test_clip_and_vacuity_and_eta():
    assert clip_bound(3.2) == 1.0
    assert clip_bound(0.4) == pytest.approx(0.4)
    assert is_vacuous(1.0) and not is_vacuous(0.999)
    assert depolarizing_eta(0.01, 3) == pytest.approx(0.99 ** 3)
