# Historical notes on the distributional checker

These notes describe version 2.0.0. See the [current changelog](CHANGELOG.md) for subsequent changes.

### New modules

| File | Purpose |
|------|---------|
| `verihyq/bounds.py` | Single source of truth for every analytic constant and the tiered derivation chain; machine-checkable proof traces (schema verihyq-trace-v2) |
| `verihyq/kernel_check.py` | Independent proof-checking kernel: re-evaluates chains with exact rational arithmetic; VERIFIED/REJECTED verdict on every certificate |
| `verihyq/checker.py` | Pre-deployment checker API: `audit_checkpoint(ckpt, spec)` → `AuditResult`; no training data required |
| `verihyq/report.py` | Self-contained HTML dashboard (no external assets): verdict cards, proof-trace tables, constant provenance |
| `verihyq/cli.py` | `verihyq check / radius / recheck / report` subcommands; installable via `pip install -e .` |
| `app/streamlit_app.py` | Optional interactive UI: upload checkpoint, sliders for tolerances/envelope, verdict cards, download JSON/HTML |
| `experiments/run_certified_radius.py` | Certified radius r*(τ) per checkpoint, CSV + LaTeX table |
| `experiments/run_alpha_sweep.py` | Encoder angle-scale sweep: accuracy vs certificate trade-off |
| `tests/` | 25 pytest tests (bounds, kernel, certificates, checker E2E, stability soundness) |

### Correctness fixes

**R-ZExpExtract (expectation extraction):**
The draft code omitted the factor C_meas = 2√m bridging trace-distance (density-operator tier) to
l2-distance (Z-expectation feature tier). The corrected sound chain is:

    B_rob = C_readout × C_meas × η × L_encoder × L_feature × r

For the reference encoder (d = m, pure-state-tight encoder, tight softmax):
`C_meas × (tight encoder / legacy encoder) × (tight softmax / legacy softmax) = 2√m × (1/√m) × (1/2) = 1`,
so the corrected tight numbers equal the legacy paper numbers. The step follows from the following bound.

> **Lemma A.1 (R-ZExpExtract).** For per-qubit Z Pauli observables and a
> state ρ ∈ D(ℂ^{2^m}), the Z-expectation map z : ρ ↦ (Tr(Z_i ρ))_{i=1}^m
> satisfies ‖z(ρ) − z(σ)‖₂ ≤ 2√m · D_tr(ρ, σ).

**Tier-correct stability budgets (v2):**
The draft code accumulated raw parameter norms as per-tier budgets. v2 replaces these with
certified analytic function-space budgets:
- `delta_cl` (angle tier): layer-walk bound on ‖angles(x) − angles~(x)‖₂
- `delta_enc` (trace tier): 0.5 × ‖Δθ‖₁ (rotation telescoping)
- `delta_mr_tv` (tv tier): softmax_factor × (‖ΔW‖₂ √m + ‖Δb‖₂)

**Tier-correct reliability/shot bound:**
The draft multiplied the TV-level shot term by C_readout. v2 uses the Hoeffding feature-tier
bound δ_z_shot = √m · √(2 ln(2m/β)/N) (confidence 1−β), placed at the feature tier before
the readout factor. The legacy categorical TV bound is kept for comparison.

### Certificate schema v2
Added: `bound_clipped`, `vacuous`, `confidence`, `certified_radius`, `scope`, `terms`,
`proof_trace` (verihyq-trace-v2 with per-step tier labels), `schema_version`.
The kernel re-checker verifies every stored certificate can be derived from its side-conditions.

