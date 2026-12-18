# Distributional experiments in Colab

For the decision verification tables and figures, use the [standalone CPU notebook](https://colab.research.google.com/github/flavjoxhelollari/verihyq/blob/main/examples/VeriHyQ.ipynb). The steps below are for fresh training and distributional experiments in Drive.

Upload or unzip the repository into this Drive folder.

```text
/content/drive/MyDrive/verihyq_colab_suite
```

Use a GPU runtime for the main run: **Runtime → Change runtime type → T4/A100 GPU**.

## 0. Mount Drive and enter project folder

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/verihyq_colab_suite
```

## 1. Install core dependencies

```python
%run colab_cells/01_install_core.py
```

After this cell, check that the working directory printed as:

```text
/content/drive/MyDrive/verihyq_colab_suite
```

## 2. Smoke tests first

Run these before the real experiments. They use synthetic data only.

```python
%run colab_cells/03_smoke_train.py
```

```python
%run colab_cells/04_smoke_verify.py
```

```python
%run colab_cells/05_smoke_crossing.py
```

```python
%run colab_cells/06_smoke_reliability_sweep.py
```

```python
%run colab_cells/07_smoke_figures.py
```

Expected smoke outputs:

```text
outputs_smoke/csv/verification_target_summary.csv
outputs_smoke/csv/stability_reliability_crossing.csv
outputs_smoke/csv/stability_reliability_crossing_cell_summary.csv
outputs_smoke/csv/reliability_sweep_grouped.csv
outputs_smoke/figures/robustness_tightness_scatter_synthetic_binary.png
outputs_smoke/figures/crossing_pass_fail_heatmap_synthetic_binary.png
```

## 3. Optional Qiskit smoke test

```python
%run colab_cells/02_install_qiskit.py
```

If Colab asks for a runtime restart after installing Qiskit, restart the runtime, then rerun cells 0 and 1 before continuing.

```python
%run colab_cells/08_smoke_qiskit_aer.py
```

In `aer_ideal` mode, the output column `delta_semantic_equivalence` checks PyTorch-to-Qiskit semantic equivalence. It is not hardware compile fidelity.

## 4. Train and audit new checkpoints

```python
%run colab_cells/20_main_train.py
```

```python
%run colab_cells/21_main_verify.py
```

```python
%run colab_cells/22_main_crossing.py
```

```python
%run colab_cells/23_main_reliability_sweep.py
```

```python
%run colab_cells/24_main_figures.py
```

Main outputs are written to:

```text
/content/drive/MyDrive/verihyq_runs/main_outputs/
```

## 5. IBM pilot after checkpoints exist

Install Qiskit if you have not already:

```python
%run colab_cells/02_install_qiskit.py
```

Run the Aer/Statevector pilot first:

```python
%run colab_cells/31_ibm_aer_pilot.py
```

**Optional hardware submission.** Review the [pilot configuration](configs/ibm_pilot.yaml) and your account budget before proceeding. Cell 30 reads the token from the environment or a hidden prompt. Keep the token out of notebook source. Cell 32 submits real jobs that may consume device time.

```python
%run colab_cells/30_set_ibm_token_template.py
```

```python
%run colab_cells/32_ibm_hardware_pilot.py
```

## 6. Manual command equivalents

```bash
cd /content/drive/MyDrive/verihyq_colab_suite
PYTHONPATH=. python experiments/train_models.py --config configs/colab_pro.yaml --resume
PYTHONPATH=. python experiments/run_verification.py --config configs/colab_pro.yaml
PYTHONPATH=. python experiments/run_stability_reliability_crossing.py --config configs/colab_pro.yaml
PYTHONPATH=. python experiments/run_reliability_sweep.py --config configs/colab_pro.yaml --resume
PYTHONPATH=. python plotting/make_all_figures.py --config configs/colab_pro.yaml
```

