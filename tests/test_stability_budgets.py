"""The analytic stability budgets must upper-bound the realized function-space
drift on sampled inputs (soundness check of the budget construction)."""
import torch

from verihyq.models import HybridQMLClassifier, ModelConfig
from verihyq.verification import (
    _feature_drift_upper,
    _pqc_drift_trace_upper,
    perturb_model_parameters,
    stability_empirical_tv,
)
from verihyq.certificates import stability_bound


def _model(seed=0):
    torch.manual_seed(seed)
    cfg = ModelConfig(input_dim=6, input_channels=1, image_size=6, n_qubits=2, depth=1,
                      hidden_dim=6, num_classes=2, angle_scale=1.0)
    return HybridQMLClassifier(cfg)


def test_feature_budget_dominates_observed_drift():
    m = _model()
    m2, terms = perturb_model_parameters(m, 0.05, seed=1)
    x = torch.rand(64, 6)
    with torch.no_grad():
        drift = (m.feature(x) - m2.feature(x)).norm(dim=1).max().item()
    assert terms["delta_cl"] >= drift - 1e-6


def test_certificate_dominates_empirical_stability_tv():
    m = _model()
    m2, terms = perturb_model_parameters(m, 0.02, seed=2)
    x = torch.rand(32, 6)
    tv = stability_empirical_tv(m, m2, x).max().item()
    b = stability_bound(m.constants(), terms)
    assert b >= tv - 1e-6


def test_budgets_zero_when_unperturbed():
    m = _model()
    m2, terms = perturb_model_parameters(m, 0.0, seed=3)
    assert terms["delta_cl"] <= 1e-9
    assert terms["delta_enc"] <= 1e-9
    assert terms["delta_mr_tv"] <= 1e-9
