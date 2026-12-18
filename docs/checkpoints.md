# Distributional checkpoint audits

[Repository](../README.md) · [Decision proofs](../review/README.md) · [Security](../SECURITY.md)

Use this path to audit a frozen hybrid classifier without retraining it. The checker bounds total variation distance between two output distributions. The [decision example](../review/README.md) separately bounds the scores of rival labels.

| Property | Executions being compared |
|:--|:--|
| Robustness | One model on nearby inputs |
| Stability | Two model variants on the same input |
| Reliability | A deployment and a reference implementation on the same input |

## Run locally

Use Python 3.11 or 3.12. From the repository root, activate a virtual environment and install the package.

```sh
python -m pip install -e ".[app,test]"
python -m streamlit run app/streamlit_app.py
```

The [hosted demo](https://verihyq.streamlit.app/) uses a deterministic synthetic model. The screenshots show a [passing audit](../assets/verihyq_checker_pass.png) and a [failed tolerance check](../assets/verihyq_checker_fail.png).

## Try the command line

Create a local synthetic checkpoint, then write an audit JSON file and HTML report under `audits/`.

```sh
python -c "from verihyq.demo import create_demo_checkpoint as create; create('checkpoints/demo.pt')"
verihyq check --checkpoint checkpoints/demo.pt --device cpu --out-dir audits
```

The command returns 0 for PASS, 1 for WARN or 2 for FAIL. Inspect the report and any printed errors. A bound that exceeds a tolerance leaves the property unproved. A verified arithmetic trace can still produce that outcome.

To use a trained model, supply a compatible [VeriHyQ checkpoint](../verihyq/models.py) and choose the tolerances for your application.

```sh
verihyq check --checkpoint checkpoints/model.pt --radius 0.02 --shots 4096 \
  --tau-robust 0.05 --tau-stability 0.05 --tau-reliability 0.05
verihyq radius --checkpoints-dir checkpoints --tau 0.05 --csv radii.csv
verihyq report --audit-json audits/audit_demo.json --html demo.html
```

Run `verihyq check --help` for the full set of options. The CLI uses global constants. The Python API and the app also support a local feature bound when you supply anchors. Local results apply to the specified neighborhoods.

## Run the tests

```sh
python -m pytest -q
```

For synthetic training and verification, install the research dependencies and use the smoke configuration. This command replaces existing smoke outputs under `outputs_smoke/`.

```sh
python -m pip install -e ".[research]"
python experiments/run_smoke_suite.py --config configs/smoke.yaml
```

## Host the demo

In Streamlit Community Cloud use `app/streamlit_app.py` on the main branch with Python 3.11. Set these values in the app's secrets settings.

```toml
VERIHYQ_PUBLIC_DEMO = "1"
VERIHYQ_GITHUB_URL = "https://github.com/flavjoxhelollari/verihyq"
```

To simulate the hosted configuration locally, run the following command.

```sh
VERIHYQ_PUBLIC_DEMO=1 python -m streamlit run app/streamlit_app.py
```

Public demo mode disables checkpoint uploads and server path selection. Keep local checkpoints and hardware credentials out of the repository.
