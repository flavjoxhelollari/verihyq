# Decision verification for hybrid classifiers

The example takes an enclosure of the encoding angles and tests whether the reference class outscores every rival throughout that region. An independent checker replays a decision trace or a subdivision proof. The existing Streamlit application and CLI evaluate distributional bounds separately.

## Quick start

Run these commands from the repository root with Python 3.11 or 3.12. A clean virtual environment is recommended. No checkpoint download or IBM account is needed.

```sh
cd review
python -m pip install -r requirements.txt
python checks.py
python example.py
python verihyq_decision_checker.py example_trace.json
```

The example maps a two-dimensional input to four times its displacement from the center. An input radius of 0.275 gives an angle radius of 1.1. The direct Circuit bound is inconclusive. Subdivision gives a proof with 12 leaves. The checker prints `Verified Certified` for the saved JSON. In this example the fidelity bound is already positive at the anchor. The comparison illustrates that either method can be useful on an individual input.

## What is checked

- `verihyq_decision.py` computes score bounds for product rotations, a fixed circuit and an affine readout of Pauli Z expectations. Its G, P and C families represent geometry, the earlier circuit rules and the full circuit rules. Use `split_rule="widest"` for widest-coordinate subdivision. The default branching heuristic is influence based.
- `fidelity.py` supplies the single-rival fidelity lower bound for a symmetric box intersected with a ball. For the initial asymmetric box use the maximum of the two half-widths in each coordinate. Pass `evaluator=fidelity_evaluator` to `split_verify` for a separate fidelity search.
- `verihyq_decision_checker.py` recomputes the allowances recorded in Circuit proofs using rational and interval arithmetic. It checks the rival list, claimed bounds, coverage of the root region and validity of the subdivision. Simulator outputs, derivative bounds and the enclosure are imported premises. The checker does not reconstruct a trained model from a trace or validate a raw input enclosure independently.
- `Verified` records a consistent derivation. Only a `Certified` verdict proves strict separation from every rival. The mathematical test requires a positive margin. The experiments counted lower margins above 1e-8. This tolerance does not bound the error in supplied constants.
- An angle witness refutes the claim over the angle region. An input counterexample requires a valid input in the perturbation ball. An exhausted budget leaves the result unresolved.

## Figures

[Classifier and verification framework](figures/overview_of_verihyq.pdf) · [Proof rules](figures/relational_proof_architecture.pdf) · [Subdivision by evaluation budget](figures/pca_subdivision.pdf) · [Scaling by radius](figures/scaling_by_radius.pdf)

## Regenerate the figures

```sh
python overview.py
python proof_diagram.py
python figures.py
```

The overview script copies the original framework PDF unchanged. The other two scripts render the proof diagram and the two results figures. The results figures use the following records.

| File | Contents | What can be reproduced |
|---|---|---|
| `subdivision.csv` | Paired search outcomes for learned and PCA encoders at input radius 0.5. Each task and encoder has 400 cases and two methods. | All counts in the matched subdivision figure at caps of 1, 64, 256, 1024 and 4096. |
| `scaling.csv` | Aggregate counts from the PCA radius table for four to twelve qubits under a 256-box cap. | Certified accuracy curves at radii 0.1 and 0.5, with the additional radii preserved in the CSV. |

The two binary tasks are MNIST 3 versus 8 and Fashion-MNIST T-shirt/top versus shirt. A case pairs one image with one checkpoint. In the subdivision CSV the case index is local to a task and encoder. C denotes Circuit and F denotes Fidelity. The completed field is the evaluation count at proof completion and is empty for other outcomes. The summary requires a correct prediction, an explicit certified outcome and completion within the cap. The upper bound excludes initially incorrect predictions and cases where either search found a reversing angle.

The scaling CSV gives numerators and denominators, with 400 cases per task for four through ten qubits and 240 at twelve. The scaling figure uses matrix-free circuit bounds. The dense example above is intended for small circuits.

These records reproduce the plotted comparisons. Training checkpoints, original image indices, device counts and full experiment traces are outside this directory. Replotting the data does not rerun training, the hardware experiments or the original model searches.
