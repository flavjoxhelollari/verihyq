<div align="center">

# VeriHyQ

**Formal Verification of Trustworthiness in Hybrid Quantum–Classical Machine Learning**

[![Tests](https://github.com/flavjoxhelollari/verihyq/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/flavjoxhelollari/verihyq/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/flavjoxhelollari/verihyq/blob/main/examples/VeriHyQ.ipynb)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://verihyq.streamlit.app/)

[Reproduce the results](#reproduce-the-results) · [Proof example](review/README.md) · [Data and methods](docs/reproduction.md) · [Checkpoint audits](docs/checkpoints.md) · [Citation](#citation)

</div>

**Can any admissible edit change a classifier's prediction?** VeriHyQ bounds the score gap between the predicted class and every rival. If all lower bounds are positive, the label is preserved throughout the input region. An independent checker replays the derivation from its recorded premises.

The distinction between inputs and angles matters. A reversing angle can lie inside the encoder bounds even when no valid image reaches it. VeriHyQ reports verified predictions, confirmed input counterexamples and unresolved cases separately.

[![The VeriHyQ proof rules, seven-stage hybrid classifier, automated checker and distributional guarantees](assets/overview_of_verihyq.png)](review/figures/overview_of_verihyq.pdf)

## Reproduce the results

[Run the notebook in Colab](https://colab.research.google.com/github/flavjoxhelollari/verihyq/blob/main/examples/VeriHyQ.ipynb) or use Python 3.11 or 3.12 on a CPU. This example runs without a checkpoint download, GPU, IBM account or training job.

```bash
git clone https://github.com/flavjoxhelollari/verihyq.git
cd verihyq
python -m venv .venv
source .venv/bin/activate
python -m pip install -r review/requirements.txt
python review/reproduce.py
```

The command checks a two-qubit proof, tests rejection of corrupted traces and reconstructs the comparisons from archived outcomes. Open `reproduction/matched.csv` for the main tables and `reproduction/paired.csv` for the paired differences and confidence intervals. The same directory contains the figures, example proof and input hashes.

## What does the trained circuit add?

Circuit and Fidelity use the same frozen models, images and encoder regions. Fidelity uses the starting score gap, the observable spectrum and the maximum encoded distance. Circuit also uses the trained observable to bound how the gap varies.

**Correct and certified predictions out of 400** at a pixel ℓ₂ radius of 0.5. Each comparison uses 80 images and five checkpoints. Bold indicates the larger count at each evaluation budget, including ties.

| Encoder | Task | Fidelity, one bound | Circuit, one bound | Fidelity, cap 4,096 | Circuit, cap 4,096 |
|:--|:--|--:|--:|--:|--:|
| Learned | MNIST 3 vs 8 | 42 | **110** | **187** | **187** |
| Learned | Fashion-MNIST top vs shirt | 37 | **84** | 153 | **158** |
| PCA | MNIST 3 vs 8 | 190 | **290** | 292 | **318** |
| PCA | Fashion-MNIST top vs shirt | 174 | **265** | 256 | **278** |

On learned MNIST, the single-bound gain is 17 percentage points. Subdivision closes that gap. Among 388 correct predictions, Circuit certifies 187, valid image edits reverse 59 and 142 remain open. The comparison measures verification coverage for fixed classifiers. It does not establish a predictive advantage or a runtime speedup.

| Matched subdivision | Scaling with circuit width |
|:--:|:--:|
| [![Certified cases across evaluation budgets](assets/pca_subdivision.png)](review/figures/pca_subdivision.pdf) | [![Certified accuracy from four to twelve qubits at radii 0.1 and 0.5](assets/scaling_by_radius.png)](review/figures/scaling_by_radius.pdf) |
| [Paired outcomes](review/subdivision.csv) | [Counts and denominators](review/scaling.csv) |

## Repository guide

| Goal | Start here |
|:--|:--|
| Build a proof or replay one independently | [Decision verifier and checker](review/README.md) |
| Recompute tables, intervals and figures | [Reproduction guide](docs/reproduction.md) · [Notebook](examples/VeriHyQ.ipynb) |
| Audit a frozen checkpoint for distributional robustness, stability and reliability | [Local CLI and Streamlit](docs/checkpoints.md) · [Demo](https://verihyq.streamlit.app/) |
| Train or run distributional experiments | [Colab instructions](COLAB_CELLS.md) · [Experiments](experiments/) · [Configurations](configs/) |
| Inspect the implementation and tests | [Python package](verihyq/) · [Test suite](tests/) · [Decision tests](review/checks.py) |

The decision checker assumes valid encoder bounds and simulator constants. Label preservation can hold for an incorrect prediction. The public records support the comparisons above. The original training checkpoints, image indices, full proof archive and raw IBM counts are outside this repository. See [scope and provenance](docs/reproduction.md#scope-and-provenance) for the exact boundary.

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software. Include the output of `git rev-parse HEAD` so readers can identify the code revision you used.
