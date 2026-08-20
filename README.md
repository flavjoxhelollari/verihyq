# VeriHyQ Checker

A pre-deployment certificate checker for frozen hybrid quantum–classical ML checkpoints.

VeriHyQ reports **three separate properties**:

- **Robustness:** same pipeline, nearby inputs.
- **Stability:** same input, nearby pipeline realization.
- **Reliability:** same input, deployed implementation versus a designated reference.

The checker does not retrain the model. It derives certificate bounds from the frozen checkpoint and a user-declared tolerance/envelope, stores a machine-readable proof trace, and runs a second Python arithmetic re-check over that trace.

> The Python re-checker is **not** a completed independently verified proof kernel or Isabelle/HOL mechanization. It checks derivation arithmetic and verdict consistency given the supplied side conditions.

## Run the web app

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. streamlit run app/streamlit_app.py
```

The app includes a tiny deterministic **synthetic demo checkpoint** so the workflow can be tested without uploading a model. The demo is not a paper result or benchmark.

## CLI

```bash
pip install -e .

verihyq check \
  --checkpoint /path/to/checkpoint.pt \
  --tau-robust 0.05 \
  --tau-stability 0.05 \
  --tau-reliability 0.05 \
  --radius 0.02 \
  --shots 4096
```

To request a certified local feature-map constant, provide anchors explicitly:

```bash
verihyq check \
  --checkpoint /path/to/checkpoint.pt \
  --constant-source local \
  --anchors /path/to/anchors.pt \
  --radius 0.02
```

Local certificates are scoped to the declared anchor neighborhoods. They can tighten the global feature-map constant, especially at smaller radii, but they do not automatically improve every checkpoint or radius.

## Safe artifact loading

Public checkpoint uploads are intentionally narrow. Legacy `.pt/.pth` files are loaded using `torch.load(..., weights_only=True)` and must match the supported VeriHyQ tensor/metadata schema. Arbitrary Python objects are rejected. Anchor files use the same safe loading path (or NumPy with `allow_pickle=False`).

Do not weaken this behavior in a public deployment.

## Certificate semantics

The user supplies two different things:

1. **Acceptance tolerance** `τ`: the maximum TV movement they are willing to accept.
2. **Claim envelope**: input radius, parameter drift, deployment noise, shot budget, readout error, and related scope assumptions.

The bound is derived; it is not entered by the user. Empirical PGD/random-search diagnostics, when enabled, are reported as observed lower-bound evidence only and never determine the formal verdict.

A raw TV upper bound `>= 1` is flagged as **vacuous**: valid as an upper bound, but uninformative because TV is itself at most one.

## Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Set the entrypoint to:

   ```text
   app/streamlit_app.py
   ```

4. No secrets are required for the checker itself.

For a public deployment, keep `VERIHYQ_ENABLE_LOCAL_PATHS` unset. The disk-path field is intentionally disabled unless this environment variable is explicitly set to `1` for local development.

## Repository structure

```text
app/streamlit_app.py       public UI
verihyq/checker.py         audit API
verihyq/certificates.py    certificate construction
verihyq/bounds.py          bound chains and proof traces
verihyq/kernel_check.py    Python arithmetic trace re-checker
verihyq/local_lipschitz.py certified local IBP feature-map bound
verihyq/manifest.py        safe checkpoint/anchor loading
verihyq/report.py          standalone HTML report
verihyq/cli.py             command-line interface
tests/                     regression and integrity tests
```

## Scope

VeriHyQ certifies distributional closeness under stated assumptions. It does **not** certify predictive accuracy, calibration, fairness, global optimality, quantum advantage, or hardware effects that have not been included in the declared deployment mismatch budget.
