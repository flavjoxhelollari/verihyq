# VeriHyQ

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://verihyq.streamlit.app/)

**Proof-backed pre-deployment auditing for hybrid quantum–classical ML pipelines.**

The [decision verification example](review/README.md) checks whether the predicted label is preserved over a supplied angle region. It includes the proof generator, independent checker, matched subdivision records and scripts for the verification and scaling figures.

The Streamlit app and CLI audit a frozen hybrid QML checkpoint without retraining it and report three distributional properties.

- **Robustness** compares nearby inputs to the same pipeline.
- **Stability** compares two pipeline variants on the same input.
- **Reliability** compares a deployment with its reference on the same input.

The compact web checker surfaces the overall verdict, certified robustness radius, all three certificates, a radius profile, local-bound provenance, and a separate arithmetic trace re-check. Detailed proof traces and constants remain inspectable below the fold.

![VeriHyQ checker passing an audit](assets/verihyq_checker_pass.png)

> **Trust boundary.** The Python trace re-checker recomputes derivation arithmetic and verdict consistency from the stored proof trace, given the supplied side conditions. It is not a completed machine-checked proof kernel or Isabelle/HOL mechanization.

## Live playground

Try it at **https://verihyq.streamlit.app/**. The hosted version uses a deterministic synthetic demo and does not accept visitor checkpoint uploads.

A controlled failure-state capture is also included at [`assets/verihyq_checker_fail.png`](assets/verihyq_checker_fail.png).

## Run locally

Use Python **3.11 or 3.12** for the checker environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. streamlit run app/streamlit_app.py
```

The app includes a deterministic synthetic demo, so it opens without downloading data or training a model.

## Streamlit Community Cloud

Deploy from:

- Repository: `flavjoxhelollari/verihyq`
- Branch: `main`
- Entry point: `app/streamlit_app.py`
- Python: **3.11** recommended

In **Advanced settings → Secrets**, add:

```toml
VERIHYQ_PUBLIC_DEMO = "1"
VERIHYQ_GITHUB_URL = "https://github.com/flavjoxhelollari/verihyq"
```

Do not deploy this Altair-5 UI on Python 3.14. Use Python 3.11/3.12 instead.

For a local hosted-style run:

```bash
VERIHYQ_PUBLIC_DEMO=1 \
VERIHYQ_GITHUB_URL="https://github.com/flavjoxhelollari/verihyq" \
PYTHONPATH=. streamlit run app/streamlit_app.py
```

Hosted demo mode disables arbitrary checkpoint uploads and server filesystem paths. To audit your own checkpoint, clone the repository and run locally.

## CLI

```bash
verihyq check --checkpoint /path/to/checkpoint.pt --tau-robust 0.05 --tau-stability 0.05 --tau-reliability 0.05 --radius 0.02 --shots 4096
```

For a certified local feature-map bound, provide anchors and select `local` as the constant source. Local certificates are scoped to the declared anchor neighborhoods. Empirical stress tests, when enabled, never determine the formal verdict.

## Safe artifact loading

Local `.pt/.pth` artifacts are loaded with `torch.load(..., weights_only=True)`, NumPy anchors use `allow_pickle=False`, and checkpoint schema/tensor shapes are validated before state loading. The hosted playground does not accept visitor model uploads.

## Scope

VeriHyQ certifies distributional closeness under explicit assumptions and declared budgets. A decision proof is conditional on the supplied numerical premises and the encoder mapping every admissible input into the certified region. It does **not** certify predictive accuracy, calibration, fairness, global optimality, quantum advantage, or hardware effects absent from the modeled deployment envelope.
