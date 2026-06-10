# VeriHyQ Colab Suite

This is a modular Colab-ready experiment suite for the VeriHyQ formal verification project.

It includes the code needed for the revised paper:

1. pure robustness, pure stability, pure reliability, and honest integrated-drift branches;
2. multiclass support with top-1/top-2 boundary anchor selection;
3. calibration/evaluation anchor splitting, with `A_const` used for diagnostic local-constant estimation;
4. stability/reliability crossing experiments with both certificate and empirical pass/fail cells;
5. simulated reliability sweeps with finite-shot and readout-error terms;
6. Qiskit/Aer/IBM Runtime reliability deployment utilities with QPY artifact export;
7. paper figures and LaTeX table generation;
8. small offline synthetic smoke tests.

## Folder location in Colab

Copy or unzip this folder to:

```text
/content/drive/MyDrive/verihyq_colab_suite
```

Then run the cells in `COLAB_CELLS.md`, or use the commands below.

## Local smoke test

```bash
cd verihyq_colab_suite
pip install -r requirements_core.txt
PYTHONPATH=. python experiments/run_smoke_suite.py --config configs/smoke.yaml
```

Optional Qiskit smoke test:

```bash
pip install -U -r requirements_qiskit.txt
PYTHONPATH=. python experiments/run_smoke_suite.py --config configs/smoke.yaml --with_qiskit
```

## Main Colab Pro run

```bash
cd /content/drive/MyDrive/verihyq_colab_suite
PYTHONPATH=. python experiments/train_models.py --config configs/colab_pro.yaml --resume
PYTHONPATH=. python experiments/run_verification.py --config configs/colab_pro.yaml
PYTHONPATH=. python experiments/run_stability_reliability_crossing.py --config configs/colab_pro.yaml
PYTHONPATH=. python experiments/run_reliability_sweep.py --config configs/colab_pro.yaml --resume
PYTHONPATH=. python plotting/make_all_figures.py --config configs/colab_pro.yaml
```

## IBM/Qiskit pilot

Run the Aer/Statevector semantic-equivalence pilot first:

```bash
PYTHONPATH=. python experiments/run_qiskit_reliability.py \
  --config configs/ibm_pilot.yaml \
  --mode aer_ideal \
  --max_anchors 3 \
  --shots 1024
```

For real hardware, set `IBM_QUANTUM_TOKEN` in the runtime, then run:

```bash
PYTHONPATH=. python experiments/run_qiskit_reliability.py \
  --config configs/ibm_pilot.yaml \
  --mode hardware \
  --max_anchors 2 \
  --shots 1024
```

If you want a specific backend, add:

```bash
--backend_name BACKEND_NAME
```

## Output locations

Smoke outputs:

```text
outputs_smoke/
```

Main outputs:

```text
/content/drive/MyDrive/verihyq_runs/main_outputs/
```

Important CSV files:

```text
csv/training_summary.csv
csv/verification_target_summary.csv
csv/verification_anchor_summary.csv
csv/stability_reliability_crossing.csv
csv/stability_reliability_crossing_pivot.csv
csv/stability_reliability_crossing_empirical_pivot.csv
csv/stability_reliability_crossing_cell_summary.csv
csv/reliability_sweep.csv
csv/reliability_sweep_grouped.csv
csv/qiskit_reliability.csv
```

Important figures:

```text
figures/integrated_vs_isolated_<dataset>.png
figures/robustness_tightness_scatter_<dataset>.png
figures/crossing_pass_fail_heatmap_<dataset>.png
figures/crossing_reliability_<dataset>.png
figures/reliability_sweep_<dataset>.png
```

## Methodological notes

- Robustness: same checkpoint, nearby input, same implementation.
- Stability: same input, perturbed checkpoint/pipeline variant, no deployment-noise change.
- Reliability: same input and reference checkpoint, changed implementation/execution condition.
- Integrated drift: combined stress test. It is no longer floored by the max isolated branch, so amplification greater than one is empirical, not tautological.
- In `aer_ideal` mode, `delta_semantic_equivalence` validates PyTorch-to-Qiskit translation. It is not hardware compile fidelity.
- `delta_compile_exact` is populated only when a backend target is provided.
- The finite-shot reliability certificate is intentionally conservative; compare `shot_term`, empirical TV, and certificate upper bounds in the output CSV before writing claims.
