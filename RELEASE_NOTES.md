# VeriHyQ Checker v2.1.0 — GitHub-ready app pass

## Public-app fixes

- Reworked the Streamlit UI around three distinct trust properties instead of a single headline verdict.
- Added a deterministic synthetic demo so the hosted app is immediately usable.
- Added strict checkpoint/anchor upload limits and documented safe tensor-only loading.
- Disabled server-side path entry in hosted mode by default.
- Added explicit policy-tolerance vs claim-envelope separation.
- Added clear vacuity, local-scope, confidence, and proof-trace presentation.
- Reworded the Python derivation checker to avoid implying completed independent mechanization.
- Made empirical diagnostics visibly non-authoritative for formal verdicts.

## Backend fixes

- Added strict `ToleranceSpec` validation.
- `constant_source="local"` now requires anchors instead of silently falling back to a global claim.
- Rejected proof traces make the combined audit status fail closed.
- Integrated the paper-current `bounds_v3.py` and `local_lipschitz_fast.py` modules.

## Engineering

- 8 backend regression tests pass locally.
- Streamlit AppTest is included and runs in GitHub CI when Streamlit is installed.
- GitHub Actions workflow, Streamlit config, security notes, deployment guide, and package metadata added.
